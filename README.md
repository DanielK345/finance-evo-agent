# 🚀 Project Evo (The Alpha-Quant Initiative)

**FROM:** Lead AI Engineering Team  
**TO:** Newly Onboarded Developer  
**SUBJECT:** Welcome to Project Evo  

Welcome to the team! We are thrilled to have you here. 

Right now, our biggest bottleneck as a firm is reading dense Vietnamese financial reports. We need to extract key metrics and write mathematical programs to solve financial equations automatically. Standard AI prompting isn't accurate enough for this. We need a system that can evolve.

We have built the skeleton for **EvoAgent**—a self-improving AI loop designed to optimize its own prompt system by reflecting on its own errors and rewriting its logic. 

## Quick Start

The assignment is a folder inside the `Advanced-NLP06` repository. Use Git's
**sparse checkout** to download only `assignment03` and ignore the other assignments:

```bash
git clone --depth 1 --filter=blob:none --sparse https://github.com/vietai-courses/Advanced-NLP06.git
cd Advanced-NLP06
git sparse-checkout set assignment03
cd assignment03
```

Create an isolated Python environment (Python 3.10–3.12 is recommended):

**macOS/Linux**

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

**Windows PowerShell**

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Confirm that the local CLI is available:

```bash
python main.py --help
```

The local environment is intended for editing, lightweight checks, and graders.
Full model inference uses Modal because the SGLang/CUDA stack requires a suitable
NVIDIA GPU. Continue with **Phase 1: Booting the Lab** below to configure Modal
and your Hugging Face token.

> [!IMPORTANT]
> Never commit access tokens, `.env` files, virtual environments, downloaded model
> weights, run outputs, or generated proof/submission artifacts. Store `HF_TOKEN`
> in your shell environment and in a Modal secret as described below.

However, the core logic engine is currently empty. We have left the boilerplate structure intact so you don't have to start from scratch, but you will find `TODO` blocks where the actual AI orchestration needs to go.

**Your Onboarding Mission:**
You have exactly two weeks to complete this build. Your mission is split into two milestones:

1. **The Baseline (6 Points):** Rebuild the core evolution loop, get it running end-to-end, and hit our baseline score of 40% accuracy on the Dev set. 
2. **The Global Leaderboard (4 Points):** 40% is just passing. The remaining 4 points are allocated to the developers who achieve the highest accuracy on the hidden Test Set. Track token and compute usage, prevent runaway generations, and document major model/API usage in your final report.

The technical briefing from the engineering team is attached below.

---

## 🧠 Architecture

This repository holds two systems. They share the model, the DSL executor and the data (see `data_description.md` for the dataset and the DSL).

| System | What evolves | Entry points | Role |
|---|---|---|---|
| **EvoAgent** | One prompt strategy: instructions, reasoning format, few-shot examples | `main.py`, `run_modal.py` | Base loop, checked by the Stage 0–4 graders |
| **EvoACE** | The strategy (outer loop) **and** a playbook of short rules retrieved per question (inner loop) | `ace_main.py`, `run_modal_ace.py` | Phase 3 system, built on EvoAgent |

Neither system trains model weights. Only the text the model reads changes.

### 1. EvoAgent: the base loop

```mermaid
flowchart LR
    SEED(["Seed strategy"]) --> PARENT
    subgraph LOOP["One iteration, repeated T times (src/harness)"]
        PARENT["Pick parent<br/>select_parent_strategy"] --> PROPOSE["Rewrite strategy<br/>propose_self"]
        PROPOSE --> SMOKE{"Smoke test<br/>run_smoke_test"}
        SMOKE -- "fails: retry, max 3" --> PROPOSE
        SMOKE -- "passes" --> EVAL["Score on train + dev<br/>executor.evaluate"]
        EVAL --> REFLECT["Reflect on train failures<br/>reflect_self"]
        REFLECT --> PARENT
    end
    EVAL --> HIST[("history.jsonl")]
    HIST --> BEST(["Best dev strategy<br/>used for the test set"])
```

Each iteration does five things:

1. **Pick a parent** (AFO). By default this is the best strategy so far.
2. **Rewrite.** Qwen writes new instructions. A training example from the weakest question type is added as a few-shot example.
3. **Smoke test.** The new strategy runs on 5 questions. It is rejected if no program can be extracted or if the output comes close to the token cap.
4. **Score.** Every program is executed and its result is compared with the gold answer, on both train and dev.
5. **Reflect.** Qwen reads the train failures and returns JSON with the failure patterns and a hypothesis.

### 2. EvoACE: two loops

The **outer loop** is EvoAgent applied to a *scaffold*: the fixed part of the prompt. Inside each outer iteration, an **inner ACE loop** runs over a slice of the training set and builds a *playbook*: at most 30 one-sentence rules such as "When asked for a growth rate, use `subtract(new, old), divide(#0, old)`". For each question, only the rules relevant to it are retrieved.

```mermaid
flowchart TB
    subgraph OUTER["Outer loop: EvoAgent over scaffolds (src/ace/evoace.py)"]
        direction LR
        P["Pick parent scaffold<br/>AFO best"] --> R["Rewrite scaffold<br/>Qwen, propose_self"]
        R --> S{"Smoke test<br/>5 train questions"}
        S -- "fails: retry, max 3" --> R
        S -- "passes" --> W["Warm start<br/>parent playbook,<br/>proven rules move into the scaffold"]
    end

    subgraph INNER["Inner loop: one ACE pass over a train slice (src/ace/loop.py)"]
        direction LR
        G["Generate<br/>Qwen + retrieved rules"] --> X["Execute and diagnose<br/>EA, PA, error type"]
        X -- "failure" --> RF["Reflector<br/>DeepSeek writes one rule"]
        RF --> Q{"Quality gate,<br/>then Verify-Iterate"}
        Q -- "rule fixes its own question" --> C["Curator<br/>quota, A/B test, dedup"]
        C --> PB[("Playbook<br/>max 30 rules")]
        PB --> G
        PB -.-> M["Maintenance every 60 questions<br/>lift, tiers, ablation, checkpoints"]
    end

    W --> G
    M --> D{"Dev: selected playbook<br/>vs empty playbook<br/>paired McNemar test"}
    D --> OR["Outer reflection<br/>DeepSeek, train signals only"]
    OR --> H[("history.jsonl")]
    H --> P
    D --> BEST(["best/: scaffold + playbook<br/>used for submission.csv"])
```

**Outer loop.** This is the same loop as EvoAgent, with two additions:
- A new scaffold starts from its parent's playbook.
- Rules can move between the two layers:
  - *Promotion:* a rule that stayed in Tier 1 over two outer iterations and is retrieved often moves into the scaffold.
  - *Demotion:* a scaffold change that helps one question cluster but hurts others becomes a candidate rule.

**Inner loop.** The loop works on mini-batches of 16 training questions:
1. Up to 7 rules are retrieved per question. The score combines semantic similarity, BM25 on Vietnamese syllables, the rule's measured value, and how recent it is.
2. Qwen writes a program, which is then executed.
3. Every failure is diagnosed by rules (wrong number, wrong operation, missing step, …).
4. The reflector writes one general rule for the failure.
5. The rule must pass static checks: DSL syntax, no question-specific numbers or company names, no `×100`, no duplicates.
6. The rule must then fix its own question within 3 rounds (Verify-Iterate).
7. The curator applies a per-cluster quota, an A/B test on other failures, and deduplication.

**Maintenance and selection.** Every 60 questions (by default), the loop measures each rule's lift on held-out training questions. It then promotes stable rules to Tier 1, drops harmful ones, and re-scores dev.
- **Checkpoints:** every checkpoint starts as the *empty* playbook with the control's score. A playbook is therefore handed back only if it beats the control.
- **Which checkpoint is used:** by default, the one with the best EA whose PA is no more than 0.02 below the control.

**Data rules:**
- Gold programs and reflection use **train** only.
- **Dev** is used only for selection, and every dev number is reported next to the empty-playbook control.
- **Test** is predicted once.

| Role | Who | Runs on |
|---|---|---|
| Generator and scaffold proposer | Qwen3.5-4B-AWQ on SGLang | Modal GPU (A10G) |
| Reflector (inner rules, demotion, outer reflection) | DeepSeek `deepseek-flash` via API (`reflector.backend=qwen` switches back to Qwen) | DeepSeek API |
| Diagnosis, quality gate, curator, retrieval | Deterministic Python | Same Modal container |
| Executor and metrics (EA, PA, outcome classes) | `src/evaluator` | Same Modal container |

The run variants share one code path and differ only in config:

| Variant | Outer loop | Inner loop | Config |
|---|---|---|---|
| `control` | none | none (empty playbook) | `configs/control_vi.yaml` |
| `B` | none (frozen scaffold) | yes | `configs/ace_vi.yaml`, `configs/ace_vi_smoke.yaml` |
| `A` | yes | yes | `configs/evoace_vi.yaml`, `configs/evoace_vi_budget.yaml` |

### 3. What one prompt looks like

```text
system     role · DSL rules · scaffold instruction · promoted rules · few-shot examples   <- same for every question (prefix cache)
user       recall question: which rules apply?
assistant  the rules retrieved for this question
user       context · question · output rule ("PROGRAM: ...")
```

### 4. Running on Modal

```mermaid
flowchart LR
    subgraph LOCAL["Your machine"]
        ENV[".env<br/>DEEPSEEK_API_KEY"]
        CLI["run_modal_ace.py<br/>ace_smoke · ace_train · ace_eval"]
        OUT[("runs/evoace/run_id/<br/>reports and traces")]
    end
    subgraph MODAL["Modal"]
        TRAIN["train: one container per seed<br/>A10G, SGLang Qwen<br/>4 h cap, resumes from volume"]
        VOL[("Volume evoagent-runs<br/>/runs/evoace/run_id/seed_n")]
        HF[("Volume evoace-hf-cache<br/>model and embedder weights")]
    end
    DS["DeepSeek API"]
    CLI --> TRAIN
    ENV -- "API keys only, as a secret" --> TRAIN
    TRAIN <--> DS
    HF --> TRAIN
    TRAIN -- "commit every 4 batches" --> VOL
    VOL -- "ace_report · ace_get" --> OUT
```

- `.env` is never copied into the image.
- A container that dies or times out resumes from the volume, both on retry and when the same command is run again.

Every run writes the following evidence:
- `report.md`: dev results vs control with McNemar p, inner-loop yield per stage, the final playbook, rejection reasons, and cost;
- `evoace_proof.json`;
- `evolution_proof.json`, in this repo's original proof format;
- per-question results and per-step traces (`steps.jsonl`, `curator.jsonl`, `reflector_calls.jsonl`).

Step-by-step commands are in [`docs/innovations/EVOACE_RUN_GUIDE.md`](docs/innovations/EVOACE_RUN_GUIDE.md), and the design rationale is in [`docs/innovations/EVOAGENT_ACE_COMBINED.md`](docs/innovations/EVOAGENT_ACE_COMBINED.md).

## 📂 Codebase map

| Path | Contents |
|---|---|
| `src/sandbox.py` | **[Stage 0]** zero-shot baseline (`run_sandbox_prediction`) |
| `src/executor/` | **[Stage 1]** `evaluate()`, `TokenBudget`, prompt building |
| `src/reflector/` (re-exported by `src/self_reflector.py`) | **[Stage 2]** `reflect_self()` |
| `src/proposer/` (re-exported by `src/self_proposer.py`) | **[Stage 3]** `propose_self()`, DSL validation, dynamic few-shot |
| `src/harness/` | **[Stage 4]** `run_evoagent()`, `run_smoke_test()`, `select_parent_strategy()` |
| `src/model/` | SGLang inference for Qwen |
| `src/evaluator/` | DSL executor; EA, PA, outcome classes and plan families (`metrics.py`) |
| `src/strategy/` | Strategy dataclasses, the seed and Vietnamese ACE scaffolds, `StrategyHistory` |
| `src/analysis/` | Learning curve |
| `src/ace/` | EvoACE modules (listed below) |
| `configs/` | EvoACE presets: `ace_vi_fake` (offline, fake model), `ace_vi_smoke`, `ace_vi` (B), `evoace_vi` (A), `evoace_vi_budget`, `control_vi` |
| `main.py`, `run_modal.py`, `submit.py` | EvoAgent CLI, Modal app and submission |
| `ace_main.py`, `run_modal_ace.py` | EvoACE CLI and Modal app |
| `graders/`, `tests/` | Stage graders; unit and end-to-end tests (`pytest tests`) |

The EvoACE modules in `src/ace/`:

| Module | Role |
|---|---|
| `evoace.py` | Outer loop |
| `loop.py` | Inner pass |
| `playbook.py` | Playbook |
| `retrieval.py` | Rule retrieval |
| `reflector.py` | Reflector (DeepSeek, OpenAI, Qwen, or fake) |
| `gate.py` | Quality gate |
| `curator.py` | Curator |
| `diagnosis.py` | Failure diagnosis |
| `clusters_vi.json` | Vietnamese question clusters |
| `runner.py` | Batched generation with a prompt-hash cache |
| `report.py` | Evidence reports and the McNemar test |
| `config.py` | YAML configuration |

---

## ⚙️ Phase 1: Booting the Lab

Before you build the AI, get your environment running.

### 1. Install Dependencies:
```bash
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Set Up Modal (Recommended Cloud GPU Path)

We recommend running the milestone jobs on Modal because it gives you a consistent cloud GPU environment, avoids needing a local NVIDIA GPU with 16GB+ VRAM, and keeps long-running proof artifacts in a persistent volume that matches the grading workflow.

1. Go to <https://modal.com/> and create an account.
2. After installing the project requirements, run:
   ```bash
   modal setup
   ```
3. Optional billing note: adding a credit card may unlock free Modal credits, commonly around $30/month. Track your usage in the Modal dashboard and stop jobs you no longer need so you do not accidentally overuse credits or create charges.

### 3. Authenticate HuggingFace and Modal Secret: (Required for dataset and model weights)
```bash
export HF_TOKEN="hf_your-token"  # On Windows PowerShell: $env:HF_TOKEN="hf_..."
modal secret create huggingface HF_TOKEN=hf_your-token
```

---

## 🎯 Phase 2: The Milestone Graders (Your 6 Points)

*Do not try to build the whole system at once. Complete each stage by filling in the TODO blocks, then run the corresponding auto-grader to claim your dopamine hit and secure your points.*

If you lose your place, use this quick-access checklist to catch anything you missed:

- [ ] Modal setup: `modal setup`
- [ ] HuggingFace secret: `modal secret create huggingface HF_TOKEN=hf_your-token`
- [ ] Stage 0 Modal sandbox: `modal run run_modal.py::sandbox`
- [ ] Stage 0 grader: `python graders/grade_stage0.py`
- [ ] Stage 1 grader: `python graders/grade_stage1_executor.py`
- [ ] Stage 2 grader: `python graders/grade_stage2_reflector.py`
- [ ] Stage 3 grader: `python graders/grade_stage3_proposer.py`
- [ ] Stage 4 smoke proof: `modal run run_modal.py::smoke`
- [ ] Stage 4 smoke grader: `python graders/grade_smoke_proof.py`
- [ ] Stage 4 confidence run: `modal run --detach run_modal.py::test`
- [ ] Stage 4 full proof run: `modal run --detach run_modal.py::main`
- [ ] Stage 4 download proof: `modal run run_modal.py::get_proof`
- [ ] Stage 4 final grader: `python graders/grade_stage4_harness.py`

### Stage 0: "The Sandbox" (The Baseline)
- **Purpose**: Understand the raw, un-optimized zero-shot performance of the LLM.
- **Mission**: Implement run_sandbox_prediction() inside `src/sandbox.py`.
- **How to run**: Run `modal run run_modal.py::sandbox` to execute the sandbox on Modal. It will run your zero-shot prediction on the first training example and automatically evaluate your baseline zero-shot accuracy on 50 dev examples, saving the results in the local `sandbox_proof.json` file.
- **Unlock**: `python graders/grade_stage0.py` (checks your sandbox code implementation and validates `sandbox_proof.json`).

### Stage 1: The Execution Engine & Token Vault
- **Purpose**: Track token consumption so you don't go bankrupt in the Crucible.
- **Mission**: Implement TokenBudget tracker and evaluate() loop inside src/executor.py.
- **Unlock**: `python graders/grade_stage1_executor.py`

### Stage 2: The Critic (Self-Reflection)
- **Purpose**: Force the LLM to output structured JSON categorizing its mistakes (e.g., wrong unit, DSL errors).
- **Mission**: Implement progressive context decay and JSON coercion inside src/self_reflector.py.
- **Unlock**: `python graders/grade_stage2_reflector.py`

### Stage 3: The Architect & Dynamic Few-Shot
- **Purpose**: Use Stage 2's failures to dynamically inject targeted few-shot examples into the new prompt.
- **Mission**: Implement _is_valid_dsl_program() and dynamic few-shot extraction in src/self_proposer.py.
- **Unlock**: `python graders/grade_stage3_proposer.py`

### Stage 4: AFO Orchestration & Smoke Testing
- **Purpose**: Tie it all together using Best-Parent (AFO) selection so the AI doesn't regress.
- **Mission**: Implement run_smoke_test(), select_parent_strategy(), and run_evoagent() in src/harness.py.
- **Modal sanity check**: Run `modal run run_modal.py::smoke` after implementing `run_smoke_test()`. A successful run writes `smoke_proof.json` locally.
- **Smoke proof grader**: `python graders/grade_smoke_proof.py` validates `smoke_proof.json`.
- **Recommended confidence run**: Run `modal run --detach run_modal.py::test` first. This is a smaller Modal evolution run that catches integration issues before you spend time on the full run.
- **Full proof run**: Run `modal run --detach run_modal.py::main` when you are confident. This is the run that generates `evolution_proof.json` in the Modal volume.
- **Download proof**: After `::main` finishes, run `modal run run_modal.py::get_proof`.
- **Unlock**: `python graders/grade_stage4_harness.py` (checks your harness code implementation and validates `evolution_proof.json`; requires best dev accuracy >= 54%).
- **Final submission**: Follow `docs/THINKFLIC_SUBMISSION.md` for the ThinkFlic folder structure, report, evidence files, and video link.

---

## 🏆 Phase 3: The Global Kaggle Challenge

If your Stage 4 grader passes, congratulations! You have successfully built a working, self-evolving AI, and you have officially locked in your 6 baseline points 🎉. Take a moment to celebrate 🎊🎊🎊.

But... 54% accuracy is just the beginning. The final 4 points of this project are reserved for the leaderboard. 

For this final phase, the training wheels come off. 

Your goal is to optimize your EvoAgent to achieve the highest possible accuracy on the hidden Kaggle Test Set.

How you improve the system from here is entirely up to your team's creativity and engineering skills. 

👉 **[Read `docs/PHASE3_KAGGLE.md` for Kaggle rules and scoring, then `docs/THINKFLIC_SUBMISSION.md` for the final assessment package.]**

This repository's Phase 3 system is **EvoACE** (see [Architecture, section 2](#2-evoace-two-loops)). To run it, follow [`docs/innovations/EVOACE_RUN_GUIDE.md`](docs/innovations/EVOACE_RUN_GUIDE.md).
