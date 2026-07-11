# Kaggle Submission Workflow

This guide provides a step-by-step workflow for generating a `submission.csv` file for the Kaggle competition using the scripts in this repository.

The process involves three main steps:
1.  **Get Proof:** Download the `evolution_proof.json` file from your completed EvoAgent run.
2.  **Extract Best Strategy:** Use a script to find the highest-performing strategy from the proof file and save it.
3.  **Generate Submission:** Run inference on the test set using the best strategy to create the final `submission.csv`.

---

## Step 1: Get Your `evolution_proof.json`

After you have completed an EvoAgent run (e.g., using `modal run run_modal.py::main`), all the results are stored in a Modal volume. The `evolution_proof.json` file, which contains a record of all strategies and their performance, is the key artifact you need.

Use the following command to download this file to your project's root directory:

```bash
modal run run_modal.py::get_proof
```

After this command completes, you should have a file named `evolution_proof.json` in your project folder.

---

## Step 2: Extract the Best Strategy

The `history.jsonl` file inside the downloaded `runs/exp_self` directory contains a full record of every strategy from your run. For submission, you need to find the single best one (i.e., the one with the highest `dev_accuracy`).

The `extract_best_strategy.py` script automates this process. Run it from your terminal:

```bash
python extract_best_strategy.py
```

This command will:
- Read `runs/exp_self/history.jsonl` by default.
- Find the strategy with the highest `dev_accuracy`.
- Save this single strategy to a new file named `best_strategy.json`.

You can customize the input and output filenames if needed:
```bash
python extract_best_strategy.py --history-file /path/to/your/history.jsonl --output-file my_best_strategy.json
```

---

## Step 3: Generate the Submission CSV

Now that you have your `best_strategy.json`, you can use it to run inference on the official test set and generate the `submission.csv` file.

The `submit.py` script handles this. It loads your strategy, processes the test set, runs the model, and formats the output correctly.

```bash
python submit.py --strategy-path best_strategy.json --output-file submission.csv
```

This will create `submission.csv` in your project root, which is ready to be uploaded to the Kaggle competition.

**Note:** The `submit.py` script will also generate a `submission_details.json` file. This is a debug file containing the full model output and parsed program for each test item, which can be useful for error analysis.
