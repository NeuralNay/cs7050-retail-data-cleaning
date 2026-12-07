import argparse
import json
import random
import sqlite3
import time
from collections import Counter
from datetime import datetime
from pathlib import Path

import pandas as pd

OUT = Path("retail_output")
MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
ACTIONS = ["KEEP", "REPAIR", "REVIEW"]
FIELDS = ["Country", "InvoiceDate", "Quantity", "UnitPrice",
          "InvoiceNo", "StockCode"]
SYSTEM = (
    "Clean a retail record. A valid record stays KEEP. "
    "Correct a clear country typo or normalize an unambiguous "
    "date to YYYY-MM-DD HH:MM:SS with REPAIR. "
    "Use REVIEW for missing quantity or ambiguous dates. "
    'Return JSON only with keys action and fixes. '
    'Use an empty fixes object for KEEP and REVIEW. '
    'Keys in fixes must be original field names.'
)
OUT.mkdir(exist_ok=True)


def dump(path, value):
    path.write_text(json.dumps(value, indent=2), encoding="utf-8")


def decision(action, fixes=None):
    return {"action": action, "fixes": fixes or {}}


def prepare():

# Load the UCI Online Retail workbook and choose the fields for this experiment.
    
    data = pd.read_excel(CLI.workbook, usecols=FIELDS)
    data = data.dropna(subset=FIELDS).copy()
    data = data[data["Country"].isin(
        ["United Kingdom", "France", "Germany"]
    )]
    data["InvoiceNo"] = data["InvoiceNo"].astype(str)
    data = data[~data["InvoiceNo"].str.startswith("C")]
    data = data[(data.Quantity > 0) & (data.UnitPrice > 0)]
    groups = list(data.InvoiceNo.unique())
    rng = random.Random(42)
    rng.shuffle(groups)
    bounds = [0, len(groups)*6//10, len(groups)*8//10, len(groups)]
    for i, (split, size) in enumerate(
        [("train", 2000), ("val", 500), ("test", 1000)]
    ):
        pool = data[data.InvoiceNo.isin(groups[bounds[i]:bounds[i+1]])]
        rows = pool.sample(size, random_state=42).to_dict("records")
        cases = []
        for j, row in enumerate(rows):
            row["StockCode"] = str(row["StockCode"])
            date = pd.Timestamp(row["InvoiceDate"])
            clean = date.strftime("%Y-%m-%d %H:%M:%S")
            row["InvoiceDate"] = clean
            kind = ["clean", "typo", "format", "ambiguous", "missing"][j % 5]
            gold = decision("KEEP")
            if kind == "typo":
                country = row["Country"]
                row["Country"] = {
                    "United Kingdom": "Untied Kingdom",
                    "France": "Frnace", "Germany": "Germnay"
                }[country]
                gold = decision("REPAIR", {"Country": country})
            elif kind == "format":
                row["InvoiceDate"] = date.strftime("%d %b %Y %H:%M:%S")
                gold = decision("REPAIR", {"InvoiceDate": clean})
            elif kind == "ambiguous":
                row["InvoiceDate"] = "04/05/" + date.strftime("%Y %H:%M:%S")
                gold = decision("REVIEW")
            elif kind == "missing":
                row["Quantity"] = None
                gold = decision("REVIEW")
            cases.append({"id": f"{split}-{j:04d}", "kind": kind,
                          "record": row, "gold": gold})
        dump(OUT / f"{split}.json", cases)
        print("Labeled cases:", split, len(cases), Counter(c["kind"] for c in cases))


def read(split):
    return json.loads((OUT / f"{split}.json").read_text(encoding="utf-8"))


def rules(record):
    if record["Quantity"] is None or "/" in record["InvoiceDate"]:
        return decision("REVIEW")
    fixes = {}
    aliases = {"Untied Kingdom": "United Kingdom",
               "Frnace": "France", "Germnay": "Germany"}
    if record["Country"] in aliases:
        fixes["Country"] = aliases[record["Country"]]
    try:
        date = datetime.strptime(record["InvoiceDate"], "%d %b %Y %H:%M:%S")
        fixes["InvoiceDate"] = date.strftime("%Y-%m-%d %H:%M:%S")
    except ValueError:
        pass

    # Pass in a retail record and get a KEEP, REPAIR, or REVIEW decision.     
        
    return decision("REPAIR", fixes) if fixes else decision("KEEP")


def messages(case):
    return [{"role": "system", "content": SYSTEM},
            {"role": "user", "content": json.dumps(case["record"])}]


def load_model():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer
    if not torch.cuda.is_available():
        raise RuntimeError("Start the standard GPU server for this step.")
    token = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL, torch_dtype=torch.float16
    ).to("cuda")
    model.config.use_cache = False
    return token, model


def train():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import Trainer, TrainingArguments, set_seed

    set_seed(42)
    torch.cuda.reset_peak_memory_stats()
    started = time.monotonic()
    token, model = load_model()
    model = get_peft_model(model, LoraConfig(
        r=4, lora_alpha=8, lora_dropout=0.05,
        target_modules=["q_proj", "v_proj"], task_type="CAUSAL_LM"
    ))

    def encode(case):
        prompt = token.apply_chat_template(
            messages(case), tokenize=False, add_generation_prompt=True
        )
        prefix = token.encode(prompt, add_special_tokens=False)
        answer = token.encode(
            json.dumps(case["gold"]) + token.eos_token,
            add_special_tokens=False
        )
        ids = prefix + answer
        if len(ids) > 512:
            raise ValueError("Training record exceeds the 512-token limit.")
        return {"input_ids": ids, "labels": [-100]*len(prefix) + answer}

    def collate(batch):
        width = max(len(row["input_ids"]) for row in batch)
        inputs, masks, labels = [], [], []
        for row in batch:
            size = len(row["input_ids"])
            pad = width - size
            inputs.append(row["input_ids"] + [token.pad_token_id]*pad)
            masks.append([1]*size + [0]*pad)
            labels.append(row["labels"] + [-100]*pad)
        return {k: torch.tensor(v) for k, v in
                zip(["input_ids", "attention_mask", "labels"],
                    [inputs, masks, labels])}

    work = OUT / "checkpoints"
    args = TrainingArguments(
        output_dir=str(work), per_device_train_batch_size=1,
        gradient_accumulation_steps=8, num_train_epochs=1,
        learning_rate=0.0002, save_strategy="steps", save_steps=50,
        save_total_limit=2, logging_steps=10, report_to=[],
        remove_unused_columns=False,
        fp16=True, optim="adamw_torch"
    )
    trainer = Trainer(model=model, args=args, data_collator=collate,
                      train_dataset=[encode(c) for c in read("train")])
    trainer.train(resume_from_checkpoint=True if CLI.resume else None)
    trainer.save_model(str(OUT / "adapter"))
    token.save_pretrained(OUT / "adapter")
    dump(OUT / "train_log.json", {
        "device": torch.cuda.get_device_name(0),
        "wall_seconds": round(time.monotonic() - started, 1),
        "peak_cuda_mib": round(torch.cuda.max_memory_allocated()/2**20, 1),
        "history": trainer.state.log_history
    })


def parse(text):
    try:
        obj = json.loads(text.strip())
        if (isinstance(obj, dict) and obj.get("action") in ACTIONS
                and isinstance(obj.get("fixes"), dict)
                and set(obj["fixes"]).issubset(FIELDS)
                and (bool(obj["fixes"]) == (obj["action"] == "REPAIR"))):
            return obj
    except ValueError:
        pass
    return decision("INVALID")


def evaluate():
    import torch
    from peft import PeftModel
    cases = read(CLI.split)
    if CLI.limit:
        cases = cases[:CLI.limit]
    token, model = load_model()
    if CLI.method == "lora":
        model = PeftModel.from_pretrained(model, OUT / "adapter")
    model.eval()
    suffix = f"_smoke{CLI.limit}" if CLI.limit else ""
    path = OUT / f"{CLI.method}_{CLI.split}{suffix}.json"
    partial = path.with_suffix(".partial.json")
    previous = json.loads(partial.read_text()) if CLI.resume and partial.exists() else {}
    result = previous.get("rows", [])
    if [row["id"] for row in result] != [case["id"] for case in cases[:len(result)]]:
        raise ValueError("Checkpoint does not match the selected cases.")
    t0 = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    for i, case in enumerate(cases[len(result):], len(result) + 1):
        prompt = token.apply_chat_template(
            messages(case), tokenize=False, add_generation_prompt=True
        )
        inputs = token(prompt, return_tensors="pt",
                       add_special_tokens=False).to("cuda")
        if inputs.input_ids.shape[1] > 512:
            raise ValueError("Prompt exceeds the 512-token input limit.")
        with torch.inference_mode():
            output = model.generate(**inputs, max_new_tokens=80,
                                    do_sample=False)
        generated = output[0, inputs.input_ids.shape[1]:]
        text = token.decode(generated, skip_special_tokens=True)
        result.append({"id": case["id"], "prediction": parse(text),
                       "raw": text})
        if i % 25 == 0 or i == len(cases):
            print("Evaluation progress:", CLI.method, CLI.split, i, "/", len(cases), flush=True)
            tmp = partial.with_suffix(".tmp")
            dump(tmp, {"rows": result, "wall_seconds": (
                previous.get("wall_seconds", 0) + time.monotonic() - t0
            )})
            tmp.replace(partial)
    dump(path, {
        "wall_seconds": round(previous.get("wall_seconds", 0) + time.monotonic() - t0, 1),
        "peak_cuda_mib": round(torch.cuda.max_memory_allocated()/2**20, 1),
        "rows": result
    })
    partial.unlink(missing_ok=True)


def report():
    split = CLI.split
    cases = read(split)
    by_id = {c["id"]: c for c in cases}
    rows = []
    metrics = []
    for method in ["rules", "base", "lora"]:
        if method == "rules":
            predictions = {c["id"]: rules(c["record"]) for c in cases}
        else:
            log = json.loads((OUT / f"{method}_{split}.json").read_text())
            predictions = {p["id"]: p["prediction"] for p in log["rows"]}
            if set(predictions) != set(by_id):
                raise ValueError("Evaluation case IDs differ.")
            print("Evaluation results:", method, "Run time (seconds)", log["wall_seconds"],
                  "Peak GPU (MiB)", log["peak_cuda_mib"])
        pairs = [(c, predictions[c["id"]]) for c in cases]

        def rate(check, select=lambda c: True):
            subset = [(c, p) for c, p in pairs if select(c)]
            return sum(check(c, p) for c, p in subset) / len(subset)

        def f1(action):
            tp = sum(c["gold"]["action"] == action == p["action"]
                     for c, p in pairs)
            gold = sum(c["gold"]["action"] == action for c, _ in pairs)
            predicted = sum(p["action"] == action for _, p in pairs)
            return 2*tp/(gold+predicted)

        compare = [
            ("Action accuracy", rate(lambda c,p: p["action"] == c["gold"]["action"])),
            ("Action macro F1", sum(f1(a) for a in ACTIONS)/3),
            ("Exact repair", rate(lambda c,p: p == c["gold"],
                                  lambda c: c["gold"]["action"] == "REPAIR")),
            ("Invalid response", rate(lambda c,p: p["action"] == "INVALID")),
            ("Automated decision", rate(lambda c,p: p["action"] in ("KEEP", "REPAIR"))),
            ("Clean incorrectly repaired", rate(lambda c,p: p["action"] == "REPAIR",
                                                lambda c: c["kind"] == "clean")),
            ("Ambiguous incorrectly repaired", rate(lambda c,p: p["action"] == "REPAIR",
                                                    lambda c: c["kind"] == "ambiguous")),
            ("Ambiguous correctly reviewed", rate(lambda c,p: p["action"] == "REVIEW",
                                                   lambda c: c["kind"] == "ambiguous")),
        ]
        for name, value in compare:
            metrics.append({"method": method, "metric": name, "rate": value})
            print(f"Score {method:5s} {name:33s} {value:.1%}")
        for case, pred in pairs:
            rows.append((case["id"], method, pred["action"],
                         int(pred == case["gold"]), json.dumps(pred)))
    with sqlite3.connect(OUT / f"retail_{split}.sqlite") as db:
        db.executescript("""
        DROP TABLE IF EXISTS fact_decision;
        DROP TABLE IF EXISTS dim_case;
        DROP TABLE IF EXISTS dim_method;
        CREATE TABLE dim_case (
          case_id TEXT PRIMARY KEY, invoice TEXT, country TEXT,
          kind TEXT, gold_action TEXT, input_json TEXT, gold_json TEXT
        );
        CREATE TABLE dim_method (method TEXT PRIMARY KEY);
        CREATE TABLE fact_decision (
          case_id TEXT REFERENCES dim_case, method TEXT REFERENCES dim_method,
          predicted_action TEXT, exact_response INTEGER, prediction_json TEXT,
          PRIMARY KEY (case_id, method)
        );
        """)
        db.executemany("INSERT INTO dim_case VALUES (?,?,?,?,?,?,?)", [
            (c["id"], c["record"]["InvoiceNo"], c["record"]["Country"],
             c["kind"], c["gold"]["action"], json.dumps(c["record"]),
             json.dumps(c["gold"])) for c in cases
        ])
        db.executemany("INSERT INTO dim_method VALUES (?)",
                       [(m,) for m in ["rules", "base", "lora"]])
        db.executemany("INSERT INTO fact_decision VALUES (?,?,?,?,?)", rows)
        totals = db.execute("""
          SELECT method, COUNT(*) FROM fact_decision GROUP BY method
        """).fetchall()
        assert len(totals) == 3 and all(n == len(cases) for _, n in totals)
        print("Decisions by method:", totals)
        print("Exact responses by method and case type:")
        print(db.execute("""
          SELECT f.method, c.kind, COUNT(*),
                 ROUND(100.0 * AVG(f.exact_response), 1) AS exact_pct
          FROM fact_decision f JOIN dim_case c USING (case_id)
          GROUP BY f.method, c.kind ORDER BY c.kind, f.method
        """).fetchall())

    frame = pd.DataFrame(metrics)
    frame.to_csv(OUT / f"metrics_{split}.csv", index=False)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    chart = frame.pivot(index="metric", columns="method", values="rate")
    ax = chart.plot.barh(figsize=(9, 5))
    ax.set_xlim(0, 1)
    ax.set_xlabel("Share of cases")
    ax.set_title(f"Retail cleaning results by method ({split})")
    plt.tight_layout()
    plt.savefig(OUT / f"metrics_{split}.png", dpi=160)
    plt.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["prepare", "train", "evaluate", "report"])
    ap.add_argument("--workbook", default="Online Retail.xlsx")
    ap.add_argument("--split", choices=["val", "test"], default="val")
    ap.add_argument("--method", choices=["base", "lora"], default="base")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--resume", action="store_true")
    CLI = ap.parse_args()
    globals()[CLI.step]()
