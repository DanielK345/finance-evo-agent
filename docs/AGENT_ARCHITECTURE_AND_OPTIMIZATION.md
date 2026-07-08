# EvoAgent Architecture and Optimization Guide

This document summarizes how the assignment agent is designed, what each TODO
stage needs to implement, and practical strategies for improving accuracy and
runtime efficiency.

## 1. System Goal

EvoAgent is a self-improving prompt-optimization loop for Vietnamese financial
question answering. Given a passage, an optional table, and a question, the
model must output a FinQA-style mathematical DSL program such as:

```text
subtract(108.50, 100), divide(#0, 100)
```

The generated program is then executed against the table and compared with the
gold execution answer. The core agent does not fine-tune model weights. It
improves by repeatedly proposing, evaluating, reflecting on, and mutating
prompting strategies.

## 2. High-Level Architecture

The agent is organized as an iterative loop:

1. Seed or select a parent strategy.
2. Propose a new strategy.
3. Smoke-test the strategy for valid extraction and bounded output length.
4. Evaluate the strategy on train and dev data.
5. Reflect on failure patterns.
6. Save strategy, metrics, and reflection to resumable history.
7. Repeat until the iteration budget or early-stop accuracy is reached.

```text
data.py -> Strategy -> executor.evaluate()
                    -> self_reflector.reflect_self()
                    -> harness.select_parent_strategy()
                    -> self_proposer.propose_self()
                    -> harness.run_smoke_test()
                    -> executor.evaluate()
                    -> StrategyHistory
```

The inference model has two roles:

- Task solver: generate DSL programs for examples in train/dev/test.
- Meta-agent: analyze failures and propose improved strategies.

The same `QwenInference` wrapper is used for both roles, but the decoding
settings and prompts should be different. Task solving should usually be short,
deterministic, and extraction-friendly. Meta-agent calls can use thinking mode
and guided JSON because they are lower volume.

## 3. Important Data Contracts

### Dataset Rows

`src/data.py` loads local JSON files and returns HuggingFace `Dataset` objects.
Each flattened row contains:

- `id`: source example id.
- `context`: joined pre-text, table text, and post-text.
- `question`: Vietnamese financial question.
- `answer`: gold DSL program.
- `exe_ans`: gold executed numeric answer as text.
- `table`: original table as `list[list[str]]`.

### Strategy

`src/strategy.py` defines the prompt object evolved by the agent:

- `id`: UUID.
- `prompt_template`: instruction text or a template using `{passage}`,
  `{question}`, `{few_shot_block}`, and `{cot_instruction}`.
- `cot_format`: `none`, `stepbystep`, or `chain`.
- `few_shot_examples`: static or dynamically selected demonstrations.
- `retrieval_config`: currently available but not central to the scaffold.
- `metadata`: iteration, parent id, accuracy, and token costs.

### EvalResult and QuestionResult

`src/executor.py` stores evaluation output:

- `QuestionResult`: one prediction, raw output, extracted program, correctness,
  token counts, question type, gold value, and predicted value.
- `EvalResult`: aggregate accuracy, per-type accuracy, token totals, and all
  per-question records.

The reflector depends on rich `per_question` records, especially incorrect
examples.

### Reflection

`Reflection` stores:

- `accuracy_by_type`
- `top_failures`
- `hypothesis`
- `summary`
- `raw_response`

The proposer uses the latest or parent reflection to focus strategy changes.

## 4. Module Responsibilities

### `src/data.py`

Loads `data/train.json`, `data/dev.json`, and `data/test.json`; formats each
example into the unified row schema above. This file is infrastructure and is
already implemented.

### `src/model.py`

Wraps SGLang inference for Qwen. Key methods:

- `load()`: initialize SGLang engine and tokenizer.
- `format_prompt()`: apply chat template with optional Qwen thinking mode.
- `generate_batch()`: run batched task inference and extract programs.
- `generate_text()`: run single meta-agent generation, optionally guided by a
  JSON schema.
- `extract_answer()`: robustly extract DSL from `PROGRAM:`, JSON, labels, or
  free-form text.

Use `enable_thinking=False` for normal direct program generation unless a
strategy intentionally requires CoT. Use `enable_thinking=True` for reflection
and proposal.

### `src/evaluator.py`

Executes DSL programs. Supported operations include:

- `add`
- `subtract`
- `multiply`
- `divide`
- `abs`
- `table_max`
- `table_min`
- `table_sum`
- `table_average`

Programs are multi-step comma-separated function calls. Later steps reference
earlier results with `#0`, `#1`, etc.

### `src/sandbox.py` - Stage 0

Purpose: establish a zero-shot baseline and prove that model inference and
answer extraction work.

Implement `run_sandbox_prediction()`:

1. Load one train and one dev example with `load_data_splits(train_size=1,
   dev_size=1)`.
2. Build the simple zero-shot Vietnamese prompt from the README.
3. Format it through `model.format_prompt(..., enable_thinking=True)`.
4. Generate with `max_new_tokens=512`, `temperature=0.0`.
5. Return `(raw_model_response, gold_program)`.

`run_sandbox_accuracy_check()` is already implemented and evaluates zero-shot
accuracy on a dev subset.

### `src/executor.py` - Stage 1

Purpose: turn a strategy into prompts, run model inference, score predictions,
and track token usage.

Implement `TokenBudget`:

- `add_eval(result)`: add `result.total_input_tokens` and
  `result.total_output_tokens`.
- `add_meta(tokens)`: add reflection/proposal token usage.
- `qwen_total`: return input plus output tokens.

Implement `evaluate()`:

1. Parse each dataset row with `_parse_row()`.
2. Build the user message with `build_prompt(strategy, passage, question)`.
3. Format with `model.format_prompt()`.
4. Use `enable_thinking = strategy.cot_format != CoTFormat.NONE`.
5. Generate all prompts with `model.generate_batch()`.
6. Extract each predicted program from `GenerationResult.predicted_answer`.
7. Execute gold and predicted programs with `evaluate_program()`.
8. Mark correct if numeric values match within `1e-4`; fall back to normalized
   exact DSL string match if execution fails.
9. Aggregate total accuracy, per-type accuracy, token totals, elapsed time, and
   `QuestionResult` records.

This is the core scoring path. Keep it deterministic and simple.

### `src/self_reflector.py` - Stage 2

Purpose: analyze evaluation failures and produce structured improvement
hypotheses.

Implement progressive context decay in `_build_reflect_message()`:

- Iteration `<= 1`: include 5 failures.
- Iteration `== 2`: include 3 failures.
- Iteration `>= 3`: include 1 failure and shorten passage/output snippets.
- If progressive mode is disabled: include 5 failures.

Implement `reflect_self()`:

1. Build the reflection prompt from strategy and `EvalResult`.
2. Format the first prompt with `_SYSTEM_REFLECT` and thinking enabled.
3. Generate a concise free-form analysis.
4. Remove `<think>...</think>` if present.
5. Send a second prompt asking the model to coerce the analysis into
   `ReflectionSchema`.
6. Use `guided_json=ReflectionSchema.model_json_schema()`.
7. Parse with Pydantic and return a `Reflection`.
8. Estimate and return meta-token usage using `model.count_tokens()` over
   prompts and outputs.

Reflection should be short. Long reflections consume context and often cause
the proposer to overfit or drift.

### `src/self_proposer.py` - Stage 3

Purpose: use history and reflections to create the next prompting strategy.

Implement `_is_valid_dsl_program(program)`:

- Reject empty strings.
- Reject raw equations or operators such as `=`, `+`, `*`, `/`.
- Allow `-` only as part of numeric literals.
- Require at least one known DSL operation or a valid step reference.
- Reject suspicious nested calls if possible, because the DSL requires flat
  steps using `#0`, `#1`, etc.
- Optionally call `extract_answer()` first when validating raw model text.

Implement `propose_self()`:

1. Build the history message, optionally with a selected parent strategy id.
2. Generate a free-form proposal with thinking enabled.
3. Strip thinking text.
4. Coerce into `ProposerSchema` with guided JSON.
5. Choose the weakest category from the latest or parent reflection.
6. Select up to 2 training examples whose gold program matches that category.
7. Validate each gold/few-shot program with `_is_valid_dsl_program()`.
8. Generate short verified few-shot reasoning with
   `generate_few_shot_reasoning()`.
9. Build and return a new `Strategy` with:
   - new UUID,
   - concise `instruction_phrasing`,
   - valid `CoTFormat`,
   - selected few-shot examples,
   - `RetrievalConfig(enabled=False)` unless retrieval is explicitly added,
   - metadata with iteration and parent id.
10. Return estimated meta-token usage.

Prefer strategy mutations that change one or two meaningful things at a time:
output format, percentage handling, table-number extraction, or few-shot mix.

### `src/harness.py` - Stage 4

Purpose: orchestrate the full EvoAgent run.

Implement `select_parent_strategy()`:

- `none`: latest strategy.
- `best`: highest dev accuracy so far.
- `original`: first strategy.
- `probabilistic`: sample among best, original, and latest using the configured
  probabilities.
- Fall back gracefully when history is empty or some candidates are unavailable.

Implement `run_smoke_test()`:

1. Select up to 5 train examples.
2. Temporarily set `model.max_new_tokens`:
   - direct strategy: 256
   - CoT strategy: 4096
3. Evaluate the subset.
4. Pass only if at least one prediction extracts a program.
5. Fail if average output tokens exceed 90 percent of the token cap.
6. Restore the original `max_new_tokens` in a `finally` block.

Implement `run_evoagent()`:

1. Create output directory and load or resume `history.jsonl`.
2. For iteration 0, use `make_seed_strategy()`.
3. For later iterations:
   - select parent using AFO,
   - call `propose_self()`,
   - smoke-test the proposal,
   - retry proposal up to 3 times before falling back to a conservative parent
     mutation or latest valid strategy.
4. Set model token cap based on `cot_format`.
5. Pick train subset:
   - first `train_size` rows normally,
   - or `select_curriculum_dataset()` when curriculum is enabled.
6. Evaluate train and dev.
7. Update strategy metadata with train/dev accuracy and qwen/meta token costs.
8. Append strategy and save JSON artifacts.
9. Reflect unless this is the final iteration.
10. Save reflection artifacts and append to history.
11. Print leaderboard, respect early stopping, and return history.

The harness is also responsible for never losing progress. Append completed
records early and rewrite metadata after evaluation.

## 5. DSL Rules the Agent Must Preserve

The prompt builder injects a DSL block, but strategies and few-shot examples
must still respect these rules:

- Use only DSL functions, not raw arithmetic equations.
- Keep calls flat: `subtract(...), divide(#0, ...)`, not
  `divide(subtract(...), ...)`.
- Use `#0`, `#1`, etc. to reference previous step outputs.
- For percentage questions, final output should be a decimal ratio, not
  multiplied by 100.
- For simple difference/comparison questions without percentage wording, use
  subtraction only.
- Prefer direct numeric extraction from the table when the question asks for a
  specific year/value.
- Use `table_*` operations only for aggregation across a row or column.

## 6. Performance Improvement Strategies

### Start With Direct Output

For this task, direct `PROGRAM:` output is often more reliable than long CoT.
Long reasoning increases truncation risk, leaks extra text, and makes extraction
harder. Use `cot_format=none` as the default unless the current failure pattern
clearly needs short reasoning.

### Make Output Format Boring

The most extraction-friendly strategy says exactly:

```text
PROGRAM: <flat DSL program>
```

Avoid markdown code blocks, verbose explanations after the program, and multiple
candidate answers.

### Optimize One Error Class Per Iteration

Good reflections should identify a specific weakness:

- percentage vs decimal ratio,
- subtract-only vs subtract-then-divide confusion,
- wrong year or wrong table row,
- table aggregation misuse,
- nested function syntax,
- hallucinated numbers.

The proposer should then mutate the strategy toward that weakness instead of
rewriting the entire prompt every time.

### Use Dynamic Few-Shot Examples Sparingly

One or two targeted few-shot examples are usually enough. Too many examples
consume context, increase prompt truncation, and can confuse the model when
they cover unrelated operations.

Recommended few-shot selection:

- Choose examples from the weakest category.
- Prefer short passages with unambiguous numbers.
- Include one example for the current failure mode and one general arithmetic
  example.
- Verify each few-shot answer with `_is_valid_dsl_program()`.

### Prefer Stable AFO Parent Selection

The best strategy should remain a strong anchor. Recommended modes:

- During baseline build: `best`
- During exploration: `probabilistic`
- When prompts drift or regress: `original`

The probabilistic AFO mix prevents local drift while still allowing new
mutations from the latest strategy.

### Control Token Length Aggressively

Accuracy can collapse when completions hit the token cap. Use:

- direct generation: 256 to 512 tokens,
- short CoT: 1024 to 2048 tokens,
- full CoT: 4096 only for debugging or carefully constrained JSON output.

Smoke tests should reject strategies whose average output is near the cap.

### Score by Execution, Not Text Only

Different DSL programs can compute the same value. Evaluation should prefer
numeric execution equality and use exact normalized string equality only as a
fallback.

### Analyze Per-Type Accuracy

The executor classifies questions by operation in the gold program:

- addition
- subtraction
- multiplication
- division
- table_op
- other

Use these categories to decide whether to add examples, change instructions, or
adjust CoT. For example, low division accuracy often means ratio/percentage
semantics need clearer instructions.

## 7. Recommended Implementation Order

1. Stage 0: implement sandbox prediction and verify model calls.
2. Stage 1: implement `TokenBudget` and `evaluate()`; run the stage grader.
3. Stage 2: implement reflection with progressive context and guided JSON.
4. Stage 3: implement DSL validation and strategy proposal.
5. Stage 4: implement parent selection, smoke testing, and the full loop.
6. Run a small confidence loop before spending Modal time on the full proof.
7. Use `src.analysis` reports to inspect learning curves and failure modes.

## 8. Common Failure Modes and Fixes

| Symptom | Likely Cause | Fix |
| --- | --- | --- |
| `predicted_answer` is `None` | Output lacks clear program label or JSON key | Force `PROGRAM:` direct output or exact `"Program syntax"` JSON key |
| Many outputs hit max tokens | CoT is too verbose or loops | Switch to `cot_format=none`, lower cap, add concise output instruction |
| Correct formula but wrong scale | Percent answers multiplied by 100 | Emphasize decimal ratios and add percentage few-shot |
| Nested DSL functions | Model writes natural math expression | Add flat-program rule and examples using `#0` references |
| Wrong number from table | Prompt overuses `table_*` functions | Tell model to directly copy specific row/year values |
| Dev improves then regresses | Mutating from weak latest strategy | Use `best` or probabilistic AFO |
| Reflection/proposal JSON fails | Free-form text too long or malformed | Use guided JSON, retries, and Pydantic validation |

## 9. Suggested Final-Phase Experiments

After all graders pass, try controlled experiments:

- Compare direct `PROGRAM:` vs short JSON output.
- Sweep `max_new_tokens` for direct generation: 128, 256, 512.
- Run AFO modes `best` and `probabilistic` with the same seed.
- Build separate strategies for percentage-heavy and table-heavy examples.
- Add a lightweight validation-and-repair pass that asks the model to rewrite
  invalid nested programs into flat DSL.
- Cache per-example predictions during local experiments to avoid re-running
  unchanged strategies.
- Track token usage per strategy and prefer strategies with better
  accuracy-per-token when dev accuracy ties.

## 10. What Success Looks Like

A healthy run should show:

- seed strategy evaluates successfully,
- smoke tests catch malformed or runaway strategies,
- `history.jsonl` grows every iteration,
- dev accuracy trends upward or at least keeps returning to the best parent,
- reflections name concrete failure modes,
- proposed strategies remain concise,
- qwen and meta-token totals are visible in strategy metadata,
- saved artifacts in `runs/...` are sufficient to resume and debug.

The agent is strongest when it behaves less like a prompt generator and more
like a controlled scientific loop: small mutation, measured result, concrete
failure analysis, and another small mutation.
