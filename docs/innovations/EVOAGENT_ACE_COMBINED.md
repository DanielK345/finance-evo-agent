# EvoAgent × ACE: core differences, a combined design, and running it on Modal

This note compares the architecture in this repo (EvoAgent, see
`docs/AGENT_ARCHITECTURE_AND_OPTIMIZATION.md` and `src/`) with the proposal in
`docs/innovations/ACE_ARCH.md`. It then describes how the two can be combined
for this dataset and how to run the result on Modal.

---

## 0. Summary

- **They learn different things.** EvoAgent evolves one global prompt (a
  `Strategy`: instruction text, CoT format and few-shot examples) and picks the
  best version by dev accuracy. ACE keeps the prompt fixed and grows a
  *playbook* of at most 30 short rules. It retrieves up to 7 of them for each
  question and admits a rule only after testing it.
- **They work at different speeds.** EvoAgent runs about 5 iterations, each a
  batched evaluation of the whole strategy. ACE runs once per training question
  (600 steps) and calls the reflector on every failure.
- **They complement each other.** ACE's own numbers attribute about 5 EA points
  to the system prompt and harness, and only 1.5–1.9 to the playbook. That
  first part is the job EvoAgent automates. The playbook holds conditional
  lessons that one global prompt cannot carry.
- **Proposed combination: a two-speed loop.** EvoAgent is the outer loop and
  evolves the scaffold. ACE is the inner loop and curates a playbook under the
  current scaffold. Signals flow both ways: broadly useful rules are
  *promoted* into the scaffold, and failures that no local rule fixed go to
  the outer proposer.
- **ACE needs porting before it fits this repo.** Our data is Vietnamese, has
  no oracle evidence, uses no `const_*`, `greater` or `exp`, and has an
  unlabeled test split. Section 4.4 lists every adaptation.
- **Modal setup.** Keep SGLang and the existing image. Run each training run as
  one GPU container holding the orchestrator and the engine, with mini-batched
  ACE steps and concurrent reflector calls. Fan out seeds with `.starmap()`.
  Checkpoint to the `evoagent-runs` volume after every mini-batch.

---

## 1. Terminology (the two documents reuse the same words)

| Term | EvoAgent (this repo) | ACE proposal | Name used in this note |
|---|---|---|---|
| Strategy | The whole evolvable prompt object (`src/strategy/models.py::Strategy`) | "Parent strategy": the plan family of a gold program (RATIO, PCT_CHANGE, …); `new_strategy`: one rule's text | **scaffold** (EvoAgent), **plan family**, **rule / bullet** |
| Parent | The strategy AFO picks to mutate | The plan family | **AFO parent** |
| Reflector | Aggregate failure analysis, which returns a hypothesis (written by the Qwen generator itself) | Writes one general rule from one failure (hosted LLM) | **outer reflector / inner reflector** |
| Few-shot | Part of the strategy; used for every split | Training only, for questions with 3 or more steps | unchanged |
| Accuracy | One number (value match, falling back to a string match) | EA and PA kept separate | **EA / PA** |

---

## 2. Core differences

| Dimension | EvoAgent (this repo) | ACE proposal |
|---|---|---|
| What evolves | The whole `Strategy`: instruction phrasing, `cot_format`, few-shot list | A playbook of up to 30 bullets with per-bullet stats; the system prompt is fixed |
| Scope of a change | Global: one prompt serves every question | Local: up to 7 bullets retrieved per question |
| Update cadence | Once per iteration (T = 5 in `run_modal.py::run`); each iteration evaluates 200 train + 240 dev questions | Once per training question (600 steps), with maintenance every 60 steps |
| Learning signal | Failures from one evaluation, shown 5 → 3 → 1 across iterations (progressive decay) | One failed question, a rule-based diagnosis, cluster hints and up to 3 similar solved cases |
| Meta-agent | The same Qwen model (thinking mode, then guided JSON) | A hosted, stronger LLM as Reflector; a deterministic Python Curator |
| How a change is accepted | Smoke test on 5 examples (a program can be extracted; output stays below 90% of the token cap). Every strategy is then evaluated, and AFO selects parents after the fact. | Gated before admission: static quality gate, re-run of the failing question (up to 3 rounds), 40-question A/B, dedup, cluster quota. Lift and ablation are measured afterwards. |
| Error taxonomy | `classify_question_type`: the first op found in the gold program (addition / subtraction / …) | 4 outcome classes (EA × PA), 9 diagnoses, 12 plan families, 16 clusters |
| Metric | `abs(pred − gold) ≤ 1e-4`, falling back to a normalized string match | EA (`round(x, 5)`) and PA (canonical program) kept separate, plus plan accuracy |
| Generation | `QuantTrio/Qwen3.5-4B-AWQ` on SGLang. The seed uses CoT (`<think>` + JSON, 4,096-token cap), and the proposer copies the parent's `cot_format`, so every strategy in a run keeps CoT. An LLM `repair_program` pass fixes invalid DSL. | Qwen3-8B on vLLM; thinking off; 1,024-token cap; output in a ```` ```plaintext ```` block |
| Data assumed | FinQA-VN: 2,986 / 584 / 494; full page (`pre_text` + table + `post_text`); no `gold_inds` | English FinQA: 6,251 / 883 / 1,147; oracle evidence from `gold_inds` |
| Final artifact | `iter_XXX_strategy.json` → `submit.py` | System prompt + playbook + retriever; inference makes no API calls |
| Cost profile | GPU only; meta tokens run on the same Qwen | GPU + API; reference run: 1,641 Reflector calls, 3.86 M tokens, about $12–20 |

The differences that matter most when designing the combination:

1. **Granularity.** A single global prompt cannot hold a rule such as "when
   the question asks for the share of a total that is not in the table, sum the
   parts first" without that rule also showing up on the 60% of questions it
   does not apply to. ACE's retrieval scopes rules to the questions they fit.
   EvoAgent cannot express that. In return, ACE cannot change the scaffold,
   which its own data shows is where most of the gain came from.
2. **Acceptance discipline.** EvoAgent accepts every proposal that passes the
   smoke test and relies on `afo-mode best` to ignore regressions. ACE tests
   each change for cause and effect before admitting it: does the rule fix its
   own case, and does it help a held-out set more than it hurts? EvoAgent has
   no equivalent; a proposal changes several things at once and is judged only
   by the total.
3. **Signal quality.** EvoAgent's reflector sees a handful of failures,
   labelled by a coarse op type, and writes free-form hypotheses with the same
   4B model that is failing. ACE adds a deterministic diagnosis (sign,
   magnitude, missed or extra step, wrong aggregate, …), uses a stronger model
   and constrains the output contract tightly.
4. **Evaluation hygiene.** ACE separates the roles: reflect on train, select on
   dev, run test once. Until recently, `src/harness/main.py` called
   `reflect_self(strategy, dev_result, …)`, so dev failures drove the
   proposals and dev accuracy then picked the winner. It now reflects on the
   train result, but dev accuracies from runs before that fix are optimistic.
5. **Data assumptions.** ACE's reference results (67.74 EA on test) were
   obtained on English FinQA with oracle evidence. They are not a target for
   this dataset. Section 4.4 covers the porting.

---

## 3. Why the two complement each other

ACE's own error and gain analysis points to the combination:

- **About 5 dev EA points came from the system prompt and harness, 1.5–1.9 from
  the playbook.** Improving the scaffold is the larger lever, and it is the
  part EvoAgent automates. In ACE it was tuned by hand.
- **55% of ACE's failures are a wrong plan family.** "A few rules cannot cover
  12 plan families." Plan selection is a global behaviour, which suits the
  scaffold (instructions, patterns, few-shot) better than a capped playbook.
- **ACE's yield is low** (5% of verify attempts passed; 3 rules survived).
  Rules that do survive are high-precision, local fixes, which is exactly what
  EvoAgent lacks. Its proposals are low-precision global rewrites.
- **EvoAgent stalls when the scaffold is already good** (`SUCCESS_RECIPES.md`:
  "the best strategy was always iteration 0"). A rewrite of the whole prompt is
  a large, noisy step. Adding one gated rule is a small, measured step.

The natural split is therefore by speed and scope:

| | Outer loop (EvoAgent) | Inner loop (ACE) |
|---|---|---|
| Changes | Instruction, CoT format, few-shot set, promoted rules | Retrieved bullets |
| Applies to | Every question | Questions that retrieve the bullet |
| Steps per run | 3–5 | Hundreds |
| Accepted by | Dev EA after a full evaluation (AFO) | Verify, gate, A/B and dedup before admission |
| Best at | Plan selection, output format, global conventions | Recurring local error patterns |

---

## 4. Combined architecture ("EvoACE")

### 4.1 Loop

```mermaid
flowchart TD
    subgraph OUTER["Outer loop: EvoAgent (slow, T = 3–5)"]
        P["AFO parent<br/>propose new scaffold"] --> SM{"Smoke test"}
        SM -->|"fail, retry up to 3"| P
        SM -->|"pass"| IN["Inner ACE pass on train slice t<br/>playbook inherited from parent"]
        IN --> DEV["Dev eval (selection only):<br/>scaffold + playbook, and<br/>scaffold + empty playbook (control)"]
        DEV --> RF["Outer reflection on TRAIN signals:<br/>diagnoses, plan accuracy, unfixed failures,<br/>rule rejections, bullet lift"]
        RF --> PR["Promote / demote:<br/>proven bullets into the scaffold"]
        PR --> P
    end
    subgraph INNER["Inner loop: ACE (fast, per mini-batch)"]
        G["Retrieve up to 7 bullets, generate"] --> X["Execute, EA / PA, outcome class"]
        X -->|"EA fail"| D["Diagnose, Reflector,<br/>verify up to 3 rounds"]
        D --> C["Curator: quota, gate,<br/>A/B, dedup"]
        C --> PB[("Playbook")]
        PB --> G
    end
    IN -. runs .-> G
```

Pseudocode:

```python
for t in range(T):
    if t == 0:
        scaffold, playbook = seed_scaffold(), Playbook.empty()
    else:
        parent = select_parent_strategy(history, afo_mode)          # AFO over (scaffold, playbook) pairs
        scaffold = propose_until_smoke_passes(parent, outer_reflection)
        playbook = parent.playbook.copy()                           # warm start
    ace_stats = ace_pass(scaffold, playbook, train_slice(t))        # inner loop, train only
    dev = evaluate(scaffold, playbook, dev_split)                   # selection only
    dev_ctrl = evaluate(scaffold, Playbook.empty(), dev_split)      # control, same scaffold
    outer_reflection = reflect_outer(scaffold, ace_stats)           # train-derived signals only
    history.append(scaffold, playbook, dev, dev_ctrl, ace_stats)
```

### 4.2 What flows between the loops

**Down (outer → inner):** the scaffold, which stays frozen during an inner pass;
the parent's playbook as a warm start; the train slice for this iteration.

**Up (inner → outer)**, which replaces today's "5 → 3 → 1 dev failures" input
to the reflector:

- the distribution of diagnoses and plan accuracy per plan family;
- per-cluster EA on the train slice;
- **unfixed failures**: failed questions for which no rule passed
  verification in 3 rounds. They point to global problems such as format,
  plan choice or context reading, which belong to the scaffold;
- rejected rules with their stage and reason (gate, verify, A/B, dedup);
- Tier-1 bullets with their smoothed lift.

**Promotion and demotion:**

- *Promote*: a Tier-1 bullet whose lift held across 2 or more outer iterations
  and that is retrieved for a large share of questions is a global rule in
  disguise. Move it into a new scaffold field, `promoted_rules`, rendered right
  after the fixed DSL block, and drop it from the playbook to free capacity.
  The next dev evaluation checks the move; if it regresses, AFO falls back to
  the parent.
- *Demote*: when a proposed scaffold change raises EA in one cluster and lowers
  it in others (per-cluster deltas on train), offer it to the inner curator as
  a candidate bullet instead of keeping it global.

### 4.3 Prompt layout

Put fixed text first so SGLang's radix prefix cache is shared across every
prompt, and put per-question text last:

```text
[system]    _SYSTEM_MESSAGE + _DSL_BLOCK + scaffold.promoted_rules   ← shared prefix
[user]      "Before the question, recall the strategies you learned?"   (only if bullets)
[assistant] "<up to 7 retrieved bullets>. The rules in my system prompt take priority."
[user]      scaffold.instruction + few-shot block + Bối cảnh + Câu hỏi + output-format rule
```

This needs `QwenInference.format_prompt` to accept a list of messages; today it
takes only a system and a user message.

**CoT and cost.** The inner loop generates many times per step (verify rounds
and both A/B arms). The seed's CoT format has a 4,096-token cap against 256 for
direct `PROGRAM:` output, so every one of those generations costs more GPU
time. Measure the real output lengths on a smoke run. Keep
`cot_format` as an outer-loop setting, and measure the inner loop with direct
output first.

### 4.4 Porting ACE to this dataset

| ACE assumption | This repo (measured) | Adaptation |
|---|---|---|
| Oracle evidence from `gold_inds` | No `gold_inds` in any split. Context is the full page: median 3,232 chars on train (p90 5,147, max 11,450) | Drop `build_oracle_context` and use the repo's `context`. Keep `max_model_len` at 16,384. Expect more `wrong_value` failures caused by distractor numbers, so the "Table Reading Rules" section matters more than in ACE. |
| English questions; BGE-base-en-v1.5; English BM25 | Vietnamese questions; about half the pages are translated US filings, half MASVN | Use a multilingual embedder (e.g. `BAAI/bge-m3` or `intfloat/multilingual-e5-base`). For BM25, tokenize lowercased syllables plus syllable bigrams, because Vietnamese words span several space-separated syllables. **Write bullet triggers in Vietnamese** so BM25 can match them. |
| DSL with `exp`, `greater`, `const_*` | None appears in any gold program. Constants are plain literals: `divide(#4, 2)`, `subtract(#0, 1)`, `divide(#0, 100)` | Drop the COMPARE family and the constant checks. The quality gate must accept small literals (1–12, 100, 1000, …) as constants and as `divide` denominators. The bad pattern becomes `multiply(#N, 100)`. |
| Inconsistent ×100 convention | `exe_ans` is always a decimal ratio | Simpler here: it stays a hard rule in the scaffold, so don't spend playbook slots on it. |
| `clusters.json` (16 clusters, English regexes) | Not in the repo | Rebuild it. Plan family comes from the gold program's shape, which is language-agnostic. Add Vietnamese keyword regexes (`tăng trưởng`, `phần trăm`, `tỷ lệ`, `tỷ trọng`, `trung bình`, `tổng`, `chênh lệch`, `cao nhất/thấp nhất`, …). |
| Leakage gate: Corp / Inc / LLC suffixes | Vietnamese company forms and tickers | Add `CTCP`, `Công ty`, `Tập đoàn`, `Ngân hàng`, and all-caps 3-letter tickers. |
| 600 questions stratified 140/170/170/100/20 by steps 1/2/3/4/5+ | Train by steps: 1,700 / 1,050 / 151 / 42 / 43 | For example 220/200/100/40/40: all of the 4-step bucket, most of 5+. Test skews simpler (35.8% multi-step), so weight 1–2 steps. |
| Labeled test, run once | Kaggle test is unlabeled (494) | Dev (584) is the only selection set. Never reflect on dev. |
| EA = `round(x, 5)` equality | Kaggle scores `predicted_value`; the repo uses `abs ≤ 1e-4` | Keep one evaluator. Set its EA tolerance to the Kaggle rule; PA is diagnostic only. |

### 4.5 Where it goes in the repo

| Piece | Location | Change |
|---|---|---|
| One evaluator | `src/evaluator/` | Add `canonical_program`, `pa_match` and `outcome()` (correct / lucky_guess / exec_mismatch / wrong_reasoning). Keep `evaluate_program`, which already handles the Vietnamese table quirks, as the executor. |
| Generator | `src/model/main.py` | `format_prompt(messages=…)`. Forward `repetition_penalty`: `generate_text` accepts it but never puts it into `sampling_params`. |
| Prompt | `src/executor/prompts.py` | `build_prompt(…, bullets=None)`; move the fixed blocks into the system message. |
| Evaluation | `src/executor/main.py` | Retrieve bullets per question; record EA, PA, outcome and bullet ids. Key the cache by prompt hash, not by `(strategy_id, question_id)`. |
| Scaffold | `src/strategy/models.py` | Use the existing but unused `RetrievalConfig` for bullet retrieval settings (add fields with defaults so old JSON still loads). Store the playbook path and version in `metadata.extra`; add `promoted_rules`. |
| ACE core | new `src/ace/` | `playbook.py`, `retrieval.py`, `diagnosis.py`, `clusters.py` + `clusters_vi.json`, `reflector.py` (API or local backend), `curator.py`, `loop.py` |
| Outer loop | `src/harness/main.py` | Run the inner pass between the smoke test and the dev eval; reflect on train; add promotion and demotion. |
| Token accounting | `src/executor/models.py::TokenBudget` | Add API calls and tokens, and yield per stage (proposed → gate → verify → A/B → admitted). |
| Modal | new `run_modal_ace.py` | Leave `run_modal.py` unchanged so the Stage 0–4 graders keep working. |
| Submission | `format_submission.py` (Path B) | The eval function writes `{id, predicted_value}`; `submit.py` only understands a bare strategy. |

### 4.6 Leakage and selection rules

- Cluster ids, diagnoses, counterfactual cases and training-only few-shot use
  gold programs. They exist **only** inside the inner loop on train.
- The outer reflector reads train-derived signals only. Dev is used for
  checkpoint and AFO selection; test is used once.
- Every dev result is reported next to its empty-playbook control on the same
  scaffold.
- **Noise floor.** At EA ≈ 0.65 on 584 dev questions the standard error is
  about 2.0 points, larger than ACE's whole playbook gain (1.5–1.9). Compare
  systems with paired per-question tests (McNemar) on the same dev questions,
  and use 3 seeds, before claiming a gain.

### 4.7 Simpler variants (build these first)

- **B, sequential.** Run EvoAgent, freeze the best scaffold, then run ACE on
  top of it. This is ACE's own setting (a strong prompt with rules on top) and
  the cheapest way to measure whether a playbook helps on this data at all.
- **C, cherry-pick without a playbook.** Bring ACE's discipline into today's
  loop:
  1. reflect on train failures, not dev;
  2. feed the rule-based diagnosis into the reflector in place of the op-type
     label;
  3. use PA and outcome classes, and never pick few-shot examples from lucky
     guesses;
  4. before accepting a proposal, verify it on the failures it targets plus a
     small A/B, in addition to the smoke test;
  5. port ACE's system-prompt content (7 rules, 5 patterns, worked examples)
     into a Vietnamese scaffold candidate, using this dataset's conventions.

  Given ACE's "5 points from the prompt" finding, C may give the best return on
  effort.

Full EvoACE (A) is worth building only if B beats its empty-playbook control by
more than the seed-to-seed spread.

---

## 5. Running on Modal

### 5.1 Current setup

`run_modal.py` builds on `lmsysorg/sglang:v0.5.13`, mounts the repo at
`/evoagent` and the volume `evoagent-runs` at `/runs`. It runs `main.py` as a
subprocess in a single A10G function (6 h timeout) with
`QuantTrio/Qwen3.5-4B-AWQ` and `gpu_memory_utilization=0.7`. The model engine
and the meta-agent share one in-process SGLang engine.

### 5.2 Target topology

```mermaid
flowchart LR
    subgraph LOCAL["Local machine"]
        CLI["modal run --detach<br/>run_modal_ace.py::ace_train"]
        FMT["format_submission.py"]
    end
    subgraph MODAL["Modal"]
        T1["train(seed 42)<br/>GPU: SGLang + orchestrator"]
        T2["train(seed 43)"]
        T3["train(seed 44)"]
        EV["evaluate_split(dev / test)<br/>GPU"]
        V[("Volume evoagent-runs<br/>playbooks, logs, history,<br/>checkpoints, prompt cache")]
        HF[("Volume hf-cache<br/>model + embedder weights")]
    end
    API["Hosted Reflector API<br/>(training only, optional)"]
    CLI --> T1 & T2 & T3
    T1 & T2 & T3 <--> V
    T1 & T2 & T3 -.-> API
    T1 & T2 & T3 --- HF
    EV <--> V
    V -->|"modal volume get"| FMT
```

Design choices:

- **One container per training run, orchestrator in-process.** The current
  `QwenInference` already runs the engine in-process, and the curator logic is
  sequential and stateful. Splitting the generator into a separate `@app.cls`
  service would add network hops and serialization without removing idle GPU
  time, because a warm container is billed while it waits either way.
- **Parallelism across runs, not inside a run.** ACE asks for 3 or more seeds,
  and the outer loop can evaluate several candidate scaffolds. Both are
  independent jobs: use `train.starmap(...)`, one GPU each, each writing to its
  own directory.
- **Keep SGLang.** Don't add vLLM. SGLang already covers what the ACE
  generator needs: greedy decoding, repetition penalty and JSON-schema
  constrained decoding. It is also the stack the image and graders use.

### 5.3 Model and GPU

| Purpose | Model | GPU |
|---|---|---|
| Development and debugging runs | `QuantTrio/Qwen3.5-4B-AWQ` (current) | A10G (current) |
| ACE-comparable runs | An 8B Qwen in BF16, about 16 GB of weights | L40S (48 GB) or A100-40GB. On an A10G, 16 GB of BF16 weights leave too little KV cache for batches of 16k-token prompts. |
| 8B on A10G | An AWQ / 4-bit 8B checkpoint | A10G |

- The competition caps open-weight models on Modal at **9B**. That cap also
  applies to a self-hosted reflector.
- Compare systems only on the same GPU type and precision (an ACE principle).
  Record both in a `manifest.json`.
- Put an embedder such as `bge-m3` (about 0.6B) on the same GPU with SGLang's
  memory fraction left at 0.7, or run it on CPU. Embed every train, dev and
  test question once and cache the vectors on the volume. With at most 30
  bullets, embedding new bullets costs almost nothing.

### 5.4 Keeping the ACE loop efficient on the GPU

ACE's prototype was strictly sequential (about 17 s per step; the GPU idles
during API calls). To use the GPU efficiently:

1. **Mini-batch the inner loop** with configurable B (default 16–32; B = 1
   reproduces ACE exactly). Per mini-batch:
   - one `generate_batch` call for the batch;
   - reflector calls for all failures run concurrently;
   - one `generate_batch` call per verify round, covering all candidates;
   - one `generate_batch` call for the A/B of every candidate that reaches
     stage S3, with both arms in the same call;
   - the curator then admits rules **sequentially**, in a fixed order, and
     runs dedup against rules admitted earlier in the same batch.

   The trade-off: questions in a batch don't see rules added by earlier
   questions in that same batch.
2. **Cache generator outputs by `hash(prompt, sampling params)`**, stored in
   SQLite on the volume. The "without" arm of every A/B and most of the lift
   measurements become cache hits. The existing `PredictionCache` keys by
   `(strategy_id, question_id)`, which breaks once bullets vary per question.
3. **Run reflector calls concurrently** in a thread pool (I/O-bound; about 8
   workers, with retry and backoff). Keep every SGLang call on one thread.
4. **Share prefixes.** Use the prompt layout in 4.3 so the radix cache covers
   the long fixed system block.
5. **Batch maintenance.** Run the dev evaluation (584 questions) and the lift
   runs (each bullet removed, on 100 questions) as one call. With B > 1, every
   60 steps can become every ~100.

### 5.5 State, checkpoints, resume

Layout of each run on the volume:

```text
/runs/<run_id>/seed_<k>/
  manifest.json          # commit, config, data hashes, model id, GPU type, seed
  config.yaml            # resolved config (every ACE value configurable)
  history.jsonl          # outer loop: scaffold + playbook ref + dev / dev_ctrl metrics
  ace/<t>/playbook.md, playbook_meta.json
  ace/<t>/steps.jsonl    # per question: outcome, diagnosis, bullets, tokens
  ace/<t>/curator.jsonl  # every candidate: stage reached, reason
  checkpoints/{composite,ea,pa}/
  gen_cache.sqlite
```

- Write after every mini-batch. Call `runs.commit()` every N batches and at
  every outer-iteration boundary.
- On start, if the logs exist, restore the playbook, metadata and RNG state and
  skip ids that were already processed. This is the same idea as the harness's
  `history.jsonl` auto-resume.
- Set `retries=modal.Retries(max_retries=1)` on the training function. With
  resume logic in place, a restart after a crash or timeout continues the run
  instead of starting over.

### 5.6 Skeleton `run_modal_ace.py`

The implemented app is `run_modal_ace.py` at the repo root; section 8 lists its commands.
The skeleton below is the original sketch.

```python
import modal

app = modal.App("evoace")

image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.13")
    .dockerfile_commands("ENTRYPOINT []")
    .run_commands(
        "ln -sf /usr/bin/python3 /usr/bin/python",
        "pip3 install 'datasets>=2.18.0' 'pydantic>=2.5.0' 'sentence-transformers>=2.7.0' "
        "'huggingface-hub>=0.22.0' rank_bm25 openai",
        # + the torchao patch line from run_modal.py
    )
    .env({"HF_HOME": "/hf-cache"})
    .add_local_dir(".", remote_path="/evoagent",
                   ignore=[".venv", "runs", ".git", "__pycache__", "graders", "*.pdf"])
)
runs = modal.Volume.from_name("evoagent-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("evoace-hf-cache", create_if_missing=True)

COMMON = dict(
    image=image, gpu="L40S", cpu=8, memory=32768,
    volumes={"/runs": runs, "/hf-cache": hf_cache},
    secrets=[modal.Secret.from_name("huggingface"),
             modal.Secret.from_name("openai")],   # only if the Reflector uses an API
)


@app.function(timeout=24 * 3600, retries=modal.Retries(max_retries=1), **COMMON)
def train(run_id: str, seed: int, scaffold_path: str | None, config: str) -> str:
    import sys
    sys.path.insert(0, "/evoagent")
    from src.ace.loop import run_evoace                   # new module
    out = f"/runs/{run_id}/seed_{seed}"
    run_evoace(out_dir=out, seed=seed, scaffold_path=scaffold_path,
               config=config, commit=runs.commit)       # resumes if out_dir has state
    runs.commit()
    return out


@app.function(timeout=3 * 3600, **COMMON)
def evaluate_split(run_dir: str, checkpoint: str, split: str) -> str:
    import sys
    sys.path.insert(0, "/evoagent")
    from src.ace.loop import evaluate_checkpoint
    path = evaluate_checkpoint(run_dir, checkpoint, split)  # writes {id, predicted_value} for test
    runs.commit()
    return path


@app.local_entrypoint()
def ace_train(run_id: str = "evoace", seeds: str = "42,43,44",
              scaffold_path: str = "", config: str = "configs/ace_vi.yaml"):
    jobs = [(run_id, int(s), scaffold_path or None, config) for s in seeds.split(",")]
    for out in train.starmap(jobs):
        print("finished:", out)


@app.local_entrypoint()
def ace_eval(run_dir: str, checkpoint: str = "composite", split: str = "dev"):
    print(evaluate_split.remote(run_dir, checkpoint, split))
```

Commands:

```bash
modal secret create openai OPENAI_API_KEY=...          # only for an API Reflector
modal run run_modal_ace.py::ace_train --run-id smoke --seeds 42 --config configs/ace_vi_smoke.yaml
modal run --detach run_modal_ace.py::ace_train --run-id evoace_v1 --seeds 42,43,44
modal run run_modal_ace.py::ace_eval --run-dir /runs/evoace_v1/seed_42 --split dev
modal run run_modal_ace.py::ace_eval --run-dir /runs/evoace_v1/seed_42 --split test
modal volume get evoagent-runs evoace_v1/seed_42/test_predictions.json ./
python format_submission.py --predictions test_predictions.json --output-file submission.csv
```

### 5.7 What drives cost and time

Estimate from a smoke run instead of guessing:

- **GPU** ≈ Σ over runs of (wall hours × GPU rate). Wall time per inner step
  depends on B, the CoT setting and cache hit rate. Log seconds per step from
  the first 50-question run and extrapolate to 600 × T × seeds.
- **Reflector API** ≈ calls × tokens per call × price. In ACE's reference run a
  call averaged about 2,350 tokens (3.86 M tokens / 1,641 calls), with about
  2 calls per training step. Calls scale with the number of EA failures in the
  train slice and the number of verify rounds. A cheaper model (ACE names
  GPT-4o-mini as an option) is a reasonable choice for development runs.
- **Biggest levers:** direct output in the inner loop, the prompt-hash cache,
  fewer maintenance passes, and running the full T × seeds sweep only after
  variant B has shown a gain.

### 5.8 Competition rules (`docs/PHASE3_KAGGLE.md`)

- A hosted Reflector is allowed as a documented, reproducible part of the
  pipeline. Log every call, its tokens and its cost. Final inference is
  API-free.
- Open-weight models on Modal: at most 9B.
- The playbook trains on train only; dev selects; the test split is unlabeled
  and is only predicted, once.
- Keep the commit hash, config, playbook files and manifest for auditability.

---

## 6. Rollout plan

| # | Step | Done when |
|---|---|---|
| 0 | Fix the current harness (**done**) | `reflect_self` reflects on the **train** result and gets `progressive=` by keyword. Before the fix, `progressive_reflections` landed in the `max_retries` slot, so coercion got 1 attempt and `--no-progressive-reflections` was ignored. |
| 1 | One evaluator | EA, PA and outcome classes in `src/evaluator/`. Gold programs reproduce `exe_ans` on train and dev, with mismatches counted and listed. |
| 2 | Controls on all 584 dev questions | Per-question logs for (a) the best EvoAgent strategy and (b) an ACE-style scaffold ported to Vietnamese, both with an empty playbook |
| 3 | Variant C quick wins | Each change A/B-tested on dev against step 2's control (paired test) |
| 4 | Variant B, minimal | Frozen scaffold; diagnosis, Reflector, gate and verify on a 50-question Modal run; the playbook changes and every rejection is logged with its stage |
| 5 | Variant B, full | A/B, dedup, quota and maintenance added; 600 questions × 3 seeds via `.starmap`; resume tested by killing a run mid-way |
| 6 | Decision gate | Continue only if B beats its empty-playbook control by more than the seed spread (paired) |
| 7 | Full EvoACE (A) | Playbook inheritance plus promotion and demotion; compared with B at equal GPU and API budget |
| 8 | Final | Select on dev, predict test once, `format_submission.py`, store the manifest |

---

## 7. Risks and open decisions

**Risks**

- **The gain may sit inside the noise.** ACE's playbook gain (+1.5–1.9 EA) is
  below the ~2-point standard error of a single dev run here. Use paired tests
  and several seeds.
- **The full-page context changes the error mix.** Without oracle evidence,
  more failures come from picking the wrong number. A rule of the form
  "When X, use op(a, b)" fixes plan errors better than reading errors.
- **A self-hosted reflector may produce few rules.** Even with GPT-4o, 95% of
  ACE's verify attempts failed. A 4B–8B reflector will likely do worse.
- **Many interacting mechanisms.** Quota, gate, A/B, dedup, tiers, lift,
  promotion: build the core first and ablate every addition.
- **Mini-batching departs from ACE's semantics.** Keep B = 1 available to
  check results against the reference behaviour.

**Decisions to make**

1. **Reflector backend:** a hosted API (better rules, adds API cost, must be
   disclosed) or the self-hosted Qwen (free on the same GPU, weaker rules).
   *Decided:* DeepSeek API (`deepseek-flash`, non-thinking) is the default;
   see 8.3.
2. **Generator size:** stay on the 4B AWQ on A10G, or move to an 8B on
   L40S/A100. This changes the GPU cost and makes earlier results
   incomparable.
3. **Scope:** stop after variant C if it captures most of the gain, or build
   B and then A.

---

## 8. Implementation status and how to run

### 8.1 Status against the rollout plan

| # | Step | Status |
|---|---|---|
| 0 | Fix the harness | Done |
| 1 | One evaluator | Done. `src/evaluator/metrics.py` (EA, PA, outcome classes, plan family). With the executor's `%` and `(79)` fixes, gold programs reproduce `exe_ans` on 2,983 / 2,986 train and 584 / 584 dev rows (`scripts/check_gold.py`). The 3 train mismatches are skipped by the inner loop. |
| 2 | Controls | Code ready: `configs/control_vi.yaml`. Not yet run on Modal. |
| 3 | Variant C quick wins | Not built as a separate variant. The Vietnamese ACE scaffold (`make_ace_scaffold_vi`) and the system-message layout are the main quick wins and are in every variant. |
| 4 | Variant B, minimal | Code ready: `ace_smoke` / `configs/ace_vi_smoke.yaml`. Not yet run on Modal. |
| 5 | Variant B, full | Code ready: `configs/ace_vi.yaml`, 3 seeds via `ace_train`. Resume tested offline (killed mid-run, restarted, same result). |
| 6 | Decision gate | `aggregate_seeds` computes it (mean ΔEA > seed std and > 0); `ace_report` prints it. |
| 7 | Full EvoACE (A) | Code ready: `configs/evoace_vi.yaml`. |
| 8 | Final | `ace_eval --split test` writes `test_predictions.json` and `submission.csv`. |

All of steps 2–8 run end to end offline with a fake model (`configs/ace_vi_fake.yaml`). **No Qwen or Modal run has been made yet**, so there are no accuracy numbers.

### 8.2 Code map

| File | Role |
|---|---|
| `src/ace/config.py` | YAML config with dotted overrides; unknown keys are errors |
| `src/ace/clusters.py`, `clusters_vi.json` | 14 Vietnamese clusters (keyword regex + gold plan family) |
| `src/ace/diagnosis.py` | Rule-based failure diagnosis → playbook section |
| `src/ace/playbook.py`, `retrieval.py` | Playbook (5 sections, ≤ 30 bullets, tiers, lift EMA); hybrid retrieval (semantic + syllable BM25 + value + freshness) |
| `src/ace/runner.py` | Batched generation with a prompt-hash JSONL cache |
| `src/ace/gate.py`, `reflector.py`, `curator.py` | Quality gate, reflector (deepseek / openai / qwen / fake), curator stages S0–S4 |
| `src/ace/dotenv.py`, `.env.example` | Loads API keys from `.env` (gitignored) |
| `src/ace/loop.py` | Inner pass: mini-batches, Verify-Iterate, maintenance, checkpoints, early stop, resume |
| `src/ace/evoace.py` | Outer loop: variants `control` / `B` / `A`, proposals, promotion and demotion, evidence |
| `src/ace/report.py` | Exact McNemar, standard error, `report.md`, multi-seed aggregate |
| `ace_main.py` | Local CLI: `train`, `eval`, `aggregate` |
| `run_modal_ace.py` | Modal app; `run_modal.py` is unchanged |

### 8.3 Running

A step-by-step guide in Vietnamese, from account setup to the Kaggle submission, is in
[EVOACE_RUN_GUIDE.md](EVOACE_RUN_GUIDE.md).

Offline, no GPU (checks wiring, traces and evidence; the numbers mean nothing):

```bash
python ace_main.py train --config configs/ace_vi_fake.yaml --out runs/evoace/fake/seed_42
python ace_main.py eval --run-dir runs/evoace/fake/seed_42 --split dev
pytest tests/test_evoace.py tests/test_modal_ace.py
```

**Reflector.** The reflector is the DeepSeek API: model `deepseek-flash`,
thinking mode off, JSON output. It writes the inner rules, the demotion rules
and the outer reflection. The generator and the scaffold proposer stay on
Qwen.

To set it up, copy `.env.example` to `.env` and fill in `DEEPSEEK_API_KEY`.
`ace_main.py` and `run_modal_ace.py` read that file. `run_modal_ace.py` sends
only the API keys to Modal, as an ephemeral secret, and `.env` is never copied
into the image. A missing key stops the run before any GPU starts.

Other choices:

- `--overrides "reflector.api_model=deepseek-v4-pro"` for the larger model.
- `"reflector.thinking=enabled"` to turn on reasoning.
- `"reflector.backend=qwen"` to go back to the local Qwen reflector.

Costs in `report.md` use DeepSeek's peak prices, so they are an upper bound.
Off-peak prices are half.

On Modal (secret `huggingface` as for `run_modal.py`):

```bash
modal run run_modal_ace.py::ace_check                     # CPU, fake model: image + data + evidence
modal run run_modal_ace.py::ace_smoke                     # step 4: variant B, 64 train / 120 dev, one A10G
modal run --detach run_modal_ace.py::ace_train --run-id control_v1 --seeds 42 --config configs/control_vi.yaml
modal run --detach run_modal_ace.py::ace_train --run-id b_v1 --seeds 42,43,44 --config configs/ace_vi.yaml
modal run --detach run_modal_ace.py::ace_train --run-id a_v1 --seeds 42,43,44 --config configs/evoace_vi.yaml
modal run run_modal_ace.py::ace_report --run-id b_v1      # report.md per seed + aggregate + decision gate
modal run run_modal_ace.py::ace_get --run-id b_v1         # every trace -> runs/evoace/b_v1/
modal run run_modal_ace.py::ace_eval --run-id a_v1 --seed 42 --split test   # submission.csv
```

- `--overrides "outer.T=2;data.train_slice=200"` changes config keys.
- Starting the same `--run-id` again resumes every seed; `--fresh` deletes them first.
- `EVOACE_GPU=A100` changes the GPU.
- `EVOACE_API_SECRET=<secret name>` attaches a Modal secret created in the dashboard, instead of the keys from `.env`.
- `ace_report --export-proof` copies the best seed's `evolution_proof.json` to the repo root, like `run_modal.py::get_proof`.

### 8.4 Evidence written by every run

`/runs/evoace/<run_id>/seed_<seed>/` on the `evoagent-runs` volume:

- `manifest.json`: commit, config hash, data hashes, model, GPU, resumes, cumulative wall time.
- `config.yaml`, `run.log`.
- `history.jsonl` and `iter_XXX_strategy.json`, in the same format as the plain harness.
- `iter_XXX_eval_{dev,dev_ctrl,train}.json`:
  - per-question EA, PA, outcome, plan family, bullet ids and raw output;
  - dev always sits next to its empty-playbook control.
- `iter_XXX_reflection.json`.
- `ace/iter_XXX/` holds the inner traces:
  - `steps.jsonl`: one line per question;
  - `curator.jsonl`: every candidate rule with the stage that admitted or rejected it;
  - `reflector_calls.jsonl`;
  - `maintenance.jsonl`;
  - `checkpoints/`, `playbook.md`;
  - `outer_events.json`: proposal, promotion and demotion.
- `best/`: the scaffold and playbook used for dev and test predictions.
- `evoace_proof.json` and `report.md`, which is also printed at the end of the run:
  - dev vs control with McNemar p;
  - inner-loop yield per stage;
  - the final playbook;
  - top rejection reasons;
  - cost.
- `evolution_proof.json` in the original repo's format. Its baseline is the iteration-0 scaffold with an empty playbook.

### 8.5 Where the implementation differs from the plan

- **Separate outer loop.** The outer loop is `src/ace/evoace.py`. It reuses `propose_self`, `select_parent_strategy` and `StrategyHistory` and leaves `src/harness/main.py` unchanged, so the Stage 0–4 graders and `run_modal.py` behave as before.
- **Lift and A/B questions.** Lift and the A/B fallback use a held-out train subset outside the slice (`maintenance.lift_split: holdout`), not dev. This keeps dev a pure selection set (4.6).
- **Generator cache.** The cache is an append-only JSONL file (`gen_cache.jsonl`), not SQLite. Appends never rewrite earlier lines, so a file that was committed part-way is still valid, and a resumed run keeps every committed entry.
- **Cost accounting.** Tokens and yield are counted in the runner and reflector stats and reported in `report.md`, not in `TokenBudget`.
- **Embedder.** The default is `paraphrase-multilingual-MiniLM-L12-v2` on CPU, chosen to leave GPU memory to SGLang. `bge-m3` can be set with `retrieval.embedder=sentence-transformers:BAAI/bge-m3`.
- **Executor fix.** The executor now reads `20%` as 0.2 and the cells `(79)` and `$ -1046 ( 1046 )` as negative numbers. This also changes the plain harness: gold reproduction went from 2,906 to 2,983 of 2,986 on train.
