Can the Fix Be Trusted?
This project compares cleaning rules, untuned Qwen, and rank-4 LoRA for cleaning retail data.

Prepare the data in NRP JupyterLab.
Download and extract Online Retail.xlsx from:
https://archive.ics.uci.edu/dataset/352/online+retail

Place Online Retail.xlsx, retail_project.py, and Retail_ETL.ipynb in the same folder. Open a terminal there and run each command separately.
python -m pip install --user openpyxl matplotlib
python retail_project.py prepare

Run validation and training.
Select GPU - 1x standard, then return to the same folder in the terminal.

python retail_project.py evaluate --split val --limit 5
python retail_project.py evaluate --split val --method base
python retail_project.py train
python retail_project.py evaluate --split val --method lora
python retail_project.py report --split val
If a test or validation run stops after saving partial results, rerun the same command with --resume.

Run the final test and create the results.

python retail_project.py evaluate --split test --method base
python retail_project.py evaluate --split test --method lora
python retail_project.py report --split test

Open Retail_ETL.ipynb and run the cells.
In Labeled case examples, show one KEEP, REPAIR, and REVIEW example.
In Held-out test results, show the scores, graph, and Decisions by method.
The final scores, graph, and database are saved in retail_output as metrics_test.csv, metrics_test.png, and retail_test.sqlite.

Dataset citation
Chen, D. (2015). Online Retail [Data set]. UCI Machine Learning Repository. https://doi.org/10.24432/C5BW33