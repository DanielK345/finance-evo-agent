# EvoAgent + Retrieve-Solve-Check for Vietnamese FinQA

A small model reads a page of a financial report and writes a DSL program that answers the question; an executor
then runs the program. The project comes from the Project Evo assignment (VietAI Advanced-NLP06, `assignment03`)
and keeps the EvoAgent structure: executor, reflector, proposer, harness.

The improvement is **Retrieve-Solve-Check (RSC)**, a new way to answer a question inside the executor. It does not
change the model weights and needs no fine-tuning.

Two metrics: **EA** (the executed value is right, tolerance 1e-4) and **PA** (the program is right).

## Results

All 584 dev questions of ViNumQA:

| Setup | Model | EA | PA | Tokens in / out per question |
|---|---|---:|---:|---|
| EvoAgent, seed strategy | Qwen3.5-4B-AWQ | 66.61 | 60.45 | 3,780 / 663 |
| EvoAgent, seed strategy (lenient parser) | Qwen3-4B-Instruct-2507 | 65.24 | 55.99 | 3,891 / 262 |
| RSC, greedy | Qwen3-4B-Instruct-2507 | 75.34 | 67.81 | 4,162 / 258 |
| **RSC, with voting** | Qwen3-4B-Instruct-2507 | **77.40** | **69.01** | 9,946 / 703 |

- RSC with voting beats the EvoAgent seed strategy by about 11 EA points (McNemar p < 0.001).
- About the "lenient parser" row: Qwen3-4B-Instruct writes the wrong think tags for the seed strategy, so the
  original parser reads none of its answers (EA 0). The number in the table reads the `Program syntax` field
  wherever it appears in the output.
- Another RSC measurement gave 77.74 / 69.52. Run-to-run noise is about ±1.5 EA points.
- The baseline is the **seed** strategy, not evolved. The RSC setup was chosen on this same dev set, so the dev
  numbers are slightly optimistic.

### ViNumQA test set (494 questions)

The test set has no gold answers, so **EA/PA cannot be computed locally**; a score exists only after uploading
`submission.csv` to Kaggle. Statistics of one RSC run with voting (Qwen3-4B-Instruct-2507, seed strategy, not evolved):

| Measure | Value |
|---|---|
| Questions whose program ran to a value | 484 / 494 (the other 10 are written as `0.0`) |
| Questions rescued by the repair step | 30 |
| Questions that needed only 2 generations (greedy + 1 sample) | 395 (80%) |
| Generations per question | 2.65 |
| Tokens in / out per question | 10,340 / 745 |
| Modal cost (A10G) | about $0.37 |

### English FinQA (with gold answers)

Same model and RSC setup, with the kNN examples taken from the FinQA train split. The numbers were recomputed by
replaying the saved outputs of an earlier run through the current solver. This is **not** the Kaggle test set, and
the FinQA data is not in this repo.

| Split | RSC greedy (EA / PA) | RSC with voting (EA / PA) | Generations per question |
|---|---|---|---:|
| dev, 883 questions | 69.76 / 61.27 | 71.46 / 62.74 | 2.62 |
| test, 1147 questions | 70.53 / 63.21 | **71.75 / 64.08** | 2.58 |

## How it works

```mermaid
flowchart TB
    subgraph EVO["EvoAgent evolution loop (unchanged)"]
        P["Proposer"] --> S["Strategy"]
        S --> E["Executor"]
        E --> R["Reflector: analyses wrong answers"]
        R --> P
    end
    subgraph RSC["Inside the executor, when solver.kind = rsc"]
        K["1. Retrieve: 3 nearest train questions (BM25)"] --> G["2. Solve: short analysis, then a program"]
        G --> C{"3. Check: does it run?"}
        C -- no --> F["Rewrite once, told why it was rejected"]
        C -- yes --> V["4. Draw 1 more answer"]
        F --> V
        V -- "same value" --> D["Stop"]
        V -- "different" --> M["Draw 3 more, majority vote over 5"]
    end
    E -.-> K
```

1. **Retrieve.** Find the 3 most similar train questions and show them as examples (question, program, answer).
   The question being answered never retrieves itself. Only the train split is used.
2. **Solve.** The system prompt holds the DSL rules and worked examples; the model writes a few lines of analysis
   and then one `program` block.
3. **Check.** A program that does not run is rewritten once; the model is told why it was rejected.
4. **Vote.** Draw one more answer at temperature 0.7. If it executes to the same value as the greedy answer, stop;
   otherwise draw three more and take a majority vote on the executed value. On average about 2.5 generations per
   question.

### Turning RSC on with a Strategy

| Strategy | Constructor | Meaning |
|---|---|---|
| Original EvoAgent (default) | `make_seed_strategy()` | `solver.kind = "direct"`, one generation from `prompt_template` |
| RSC | `make_rsc_strategy(samples=1)` | `solver.kind = "rsc"`; `samples=5` turns voting on |

Fields of `Strategy.solver`: `kind`, `repair`, `samples`, `early_stop`, `sample_temperature`, `max_new_tokens`.
kNN is switched with `Strategy.retrieval_config` (`enabled`, `top_k`). Old strategy files without `solver` still
load.

When an RSC strategy is evolved, the proposer keeps kNN and the solver as they are and only changes the **extra
instruction** (`prompt_template`). Evolve with `samples=1` to save tokens and turn voting on only for the final
predictions.

## Setup

Python 3.10-3.12. The local machine is for editing code, running tests and graders; inference runs on Modal
(A10G GPU).

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1        # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
modal setup
modal secret create huggingface HF_TOKEN=hf_...
```

Never commit `.env`, tokens, weights, run outputs, or proof/submission files. `run_modal.py` does not put `.env`
into the image. On Windows, set `$env:PYTHONIOENCODING = "utf-8"` if the `modal` command fails with a `charmap`
error.

## Running

### Local checks (no GPU)

```powershell
python -m pytest -q tests
python graders/grade_stage1_executor.py
python main.py --help
```

### Proofs for the graders

```powershell
modal run run_modal.py::sandbox                  # sandbox_proof.json (stage 0)
modal run run_modal.py::smoke                    # smoke_proof.json
modal run --detach run_modal.py::main            # evolve the original EvoAgent
modal run run_modal.py::get_proof                # evolution_proof.json (stage 4)
```

### Evolving with RSC

```powershell
modal run --detach run_modal.py::main --seed-strategy rsc     # writes to /runs/exp_rsc
modal volume get evoagent-runs exp_rsc ./runs
```

`run_modal.py::main` **deletes the matching old run directory on the volume** (`exp_self` or `exp_rsc`) before
it starts.

### Predicting the test set (Kaggle)

```powershell
python -c "from src.strategy.helpers import make_rsc_strategy; open('rsc_seed.json','w',encoding='utf-8').write(make_rsc_strategy().to_json())"
modal volume put evoagent-runs rsc_seed.json rsc_seed.json
modal run run_modal.py::submit --strategy-path rsc_seed.json --vote
```

For an evolved strategy, pass its path on the volume, for example `--strategy-path exp_rsc/iter_003_strategy.json`.
The model is chosen by strategy kind; change it with `--model`. CSV format:
[docs/SUBMISSION_FORMAT.md](docs/SUBMISSION_FORMAT.md). A run also writes `<output>_summary.json` with the
statistics shown in the test-set table above.

### Comparing on dev

```powershell
modal run run_modal.py::bench --run-id v1                        # EvoAgent seed and RSC on Qwen3
modal run run_modal.py::bench --run-id v1_35 --model QuantTrio/Qwen3.5-4B-AWQ --arms evoagent_seed
```

Results go to `runs/evoagent_rsc/<run-id>/report.md`. On an A10G the full comparison takes about 25 minutes.

## Repository layout

| Path | Role |
|---|---|
| `src/executor/` | scores a strategy; `rsc.py`, `rsc_prompt.py`, `retrieval.py` are RSC |
| `src/evaluator/` | runs the DSL; `metrics.py` computes the EA/PA used by RSC and the bench |
| `src/strategy/` | `Strategy`, `SolverConfig`, evolution history |
| `src/reflector/`, `src/proposer/`, `src/harness/` | the evolution loop |
| `src/model/` | SGLang |
| `src/bench.py` | comparison on dev |
| `main.py`, `submit.py`, `run_modal.py` | CLI, submission builder, Modal app |
| `graders/`, `tests/` | assignment graders, tests |

The `accuracy` that EvoAgent records uses its own grader (it also counts programs that match as strings), so it
differs slightly from EA.

## What was tried and not kept

| Experiment | Result on dev |
|---|---|
| ACE-style playbook (rules distilled from wrong answers) | EA 75.52 -> 69.79 on 384 questions outside the selection gate (Qwen3.5) |
| Case memory (notes attached to kNN examples) | no statistically significant difference |
| Shortened system prompt (590 instead of 2,314 tokens) | 3.25 EA points worse with voting (p = 0.018) |
| `think` mode | EA 54.89 vs 68.21 on 368 questions, much slower (Qwen3.5) |
| LoRA SFT on English FinQA, oracle evidence | EA 69.18 |

Contribution of each RSC step: the short analysis +18.7 EA and kNN +8 EA (measured on Qwen3.5), repair about +1,
voting +2.4 (Qwen3). The code for these experiments lives on the local branches `feat/evoace`, `feat/ace-lite` and
`feat/rsc`, which are not pushed.

## Not done yet

- RSC has not been evolved, and the original EvoAgent has not been measured **after** evolution.
- `main --seed-strategy rsc` has not been run on Modal.
- Nothing has been submitted to Kaggle, so there is no score on the ViNumQA test set.
- Graders: stages 1 and 2 pass. Stage 3 fails one pre-existing test (the proposer picks 2 examples, the grader
  expects 3). Stage 0, stage 4 and smoke need proof files from Modal.

## Credits

The kNN example format and the program-repair step are ported from
[Agentic-Context-Engineering-for-Financial-Question-Answering-with-Small-Language-Models](https://github.com/ThanhDatVN/Agentic-Context-Engineering-for-Financial-Question-Answering-with-Small-Language-Models)
(MIT, Copyright (c) 2025 hoangbuituananh).

More docs: [DSL syntax](docs/DSL_SYNTAX.md), [data description](data_description.md),
[Kaggle phase 3](docs/PHASE3_KAGGLE.md), [ThinkFlic submission](docs/THINKFLIC_SUBMISSION.md).
