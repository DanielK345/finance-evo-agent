# Prompt Construction and Qwen Inference Flow

This document explains how `src/strategy.py`, `src/executor.py`, and
`src/model.py` work together to turn a dataset row into a Qwen model prediction.

## 1. The Big Picture

For each question, the system builds a prompt in layers:

1. A `Strategy` stores the evolving prompt recipe.
2. `executor.build_few_shot_block()` formats any examples inside the strategy.
3. `executor.build_prompt()` combines the strategy instructions, few-shot
   examples, current passage, current question, DSL rules, and output-format
   rules into one user message.
4. `QwenInference.format_prompt()` wraps that user message with the fixed system
   message using Qwen's chat template.
5. `QwenInference.generate_batch()` sends a list of formatted prompts to SGLang.
6. `model.extract_answer()` extracts the DSL program from Qwen's raw response.
7. `executor.evaluate()` compares the extracted program with the gold answer.

The shortest version:

```text
Strategy + row(context, question)
  -> build_prompt()
  -> model.format_prompt(system, user)
  -> model.generate_batch()
  -> extract_answer(raw_output)
  -> evaluate predicted DSL
```

## 2. Strategy: The Prompt Recipe

`src/strategy.py` defines the objects that describe a complete prompting
strategy.

### `CoTFormat`

```python
class CoTFormat(str, Enum):
    NONE = "none"
    STEPBYSTEP = "stepbystep"
    CHAIN = "chain"
```

This controls whether the model should answer directly or produce reasoning
before the final answer.

- `none`: direct program output, usually `PROGRAM: ...`.
- `stepbystep`: short reasoning before answer.
- `chain`: fuller chain-of-thought style reasoning.

In the current prompt builder, both `stepbystep` and `chain` trigger the CoT
output format: a short `<think>...</think>` block followed by JSON.

### `FewShotExample`

```python
@dataclass
class FewShotExample:
    passage: str
    question: str
    answer: str
    reasoning: Optional[str] = None
```

Each example is a demonstration packed into the prompt. It can be simple:

```text
Passage -> Question -> Program
```

or include reasoning. If `reasoning` contains a full `</think>` tag, the prompt
builder treats it as a complete CoT-style example.

### `Strategy`

```python
@dataclass
class Strategy:
    id: str
    prompt_template: str
    cot_format: CoTFormat
    few_shot_examples: list[FewShotExample]
    retrieval_config: RetrievalConfig
    metadata: StrategyMetadata
```

The important fields for prompt construction are:

- `prompt_template`: main instruction text.
- `cot_format`: output/reasoning mode.
- `few_shot_examples`: examples inserted before the current question.

`Strategy.__post_init__()` protects the template from accidental Python
formatting errors. It preserves valid placeholders:

```text
{passage}
{question}
{few_shot_block}
{cot_instruction}
```

and escapes unrelated single curly braces so later `.format(...)` calls do not
crash.

## 3. Seed Strategy

`make_seed_strategy()` creates the initial baseline strategy. It uses:

- a Vietnamese financial-analysis instruction,
- two hand-written few-shot examples,
- `cot_format=CoTFormat.NONE`,
- `RetrievalConfig(enabled=False)`.

Its template contains placeholders:

```text
{few_shot_block}
Context:
{passage}

Question: {question}
```

During prompt construction, those placeholders are replaced with the actual
few-shot examples and the current dataset row.

## 4. Few-Shot Block Construction

`executor.build_few_shot_block(examples)` turns strategy examples into text.

If there are no examples, it returns:

```python
""
```

If examples exist, it builds a block like:

```text
Below are some examples:

Example 1:
Passage: ...
Question: ...
Program: multiply(11228, 1.03)
Explanation: ...

Example 2:
Passage: ...
Question: ...
Program: add(600, 1200)
Explanation: ...

---
Now solve the question below:
```

There are two formatting paths:

- Full CoT example: if `ex.reasoning` contains `</think>`, it inserts the full
  reasoning output as the answer.
- Simple example: otherwise it inserts `Program: <answer>` and optional
  explanation text.

This block is later inserted into the main strategy prompt.

## 5. User Prompt Construction

`executor.build_prompt(strategy, passage, question)` builds the user-facing
message for one example.

### Step 1: Build Few-Shot Text

```python
few_shot_block = build_few_shot_block(strategy.few_shot_examples)
```

### Step 2: Apply the Strategy Template

There are two modes.

If the strategy template contains `{passage}`, the code treats it as a legacy
Python format template:

```python
user_message = strategy.prompt_template.format(
    passage=passage,
    question=question,
    few_shot_block=few_shot_block,
    cot_instruction="",
)
```

This lets a strategy fully control where the passage, question, and few-shot
examples appear.

If the template does not contain `{passage}`, the code uses structured
scaffolding:

```text
<strategy.prompt_template>

<few_shot_block>

Context:
<passage>

Question: <question>
```

This mode is useful for proposed strategies where the model only generated a
general instruction phrase instead of a full template.

### Step 3: Always Add DSL Rules

After the strategy-specific content, `build_prompt()` always appends
`_DSL_BLOCK`.

This block tells the model:

- use flat DSL function calls,
- do not nest functions,
- use `#0`, `#1`, etc. for intermediate results,
- keep table operations to two arguments,
- output percentage answers as decimal ratios,
- avoid adding divide steps for simple difference questions,
- prefer direct numeric values when a specific table value is needed.

This part is fixed scaffold. Strategies can change instruction phrasing and
examples, but the DSL rules are always injected.

### Step 4: Add Output Format Rules

The final part depends on `strategy.cot_format`.

If `cot_format != CoTFormat.NONE`, the prompt asks for:

```text
<think>short reasoning</think>
{
  "Reasoning": "...",
  "Program syntax": "...",
  "Numerical result": "..."
}
```

This gives the extractor a predictable JSON key: `"Program syntax"`.

If `cot_format == CoTFormat.NONE`, the prompt asks for a single direct line:

```text
PROGRAM: subtract(108.50, 100), divide(#0, 100)
```

This is usually cheaper and easier to parse.

## 6. System Message

The executor also defines a fixed system message:

```python
_SYSTEM_MESSAGE = (
    "You are an AI assistant specialized in Vietnamese financial analysis. "
    "Your task is to write a mathematical-function program to answer the "
    "question from the provided text and table."
)
```

The exact text in the source is Vietnamese. Its role is stable: tell Qwen it is
a financial QA assistant whose output should be a mathematical program.

`build_prompt()` only returns the user message. The system message is attached
later by `model.format_prompt()`.

## 7. Formatting for Qwen

`src/model.py` handles the actual model interface.

Before inference, the model must be loaded:

```python
model = QwenInference(...)
model.load()
```

`load()` initializes:

- an SGLang engine for model execution,
- a Hugging Face tokenizer for chat formatting and token counting.

For each user prompt, the executor should call:

```python
formatted_prompt = model.format_prompt(
    system_message=_SYSTEM_MESSAGE,
    user_message=user_message,
    enable_thinking=(strategy.cot_format != CoTFormat.NONE),
)
```

`format_prompt()` creates Qwen's ChatML-style prompt through:

```python
self._tokenizer.apply_chat_template(...)
```

The `enable_thinking` flag matters:

- `False`: Qwen receives the no-thinking/direct-answer style prompt.
- `True`: Qwen may emit thinking text, useful for CoT strategies.

The formatted prompt is now a plain string ready for SGLang.

## 8. Batched Inference

`executor.evaluate()` is intended to build many prompts, then call:

```python
results = model.generate_batch(
    prompts,
    cot_format=(strategy.cot_format != CoTFormat.NONE),
)
```

`generate_batch()` does the following:

1. Checks that the model is loaded.
2. Chooses sampling settings.
3. Sets `max_new_tokens` from `model.max_new_tokens`.
4. Truncates overly long prompts to fit `max_model_len`.
5. Sends all prompts to SGLang:

   ```python
   outputs = self._llm.generate(truncated, sampling_params)
   ```

6. For each raw output, extracts the DSL program:

   ```python
   predicted = extract_answer(raw_text)
   ```

7. Returns `GenerationResult` objects:

   ```python
   GenerationResult(
       raw_output=raw_text,
       predicted_answer=predicted,
       input_tokens=...,
       output_tokens=...,
   )
   ```

SGLang handles the efficient GPU execution and batching. The rest of the
codebase receives structured Python results.

## 9. Answer Extraction

`model.extract_answer()` makes the prompt format useful. It tries to recover a
DSL program from model text.

It handles:

- CoT responses with `</think>`,
- JSON containing `"Program syntax"` or similar keys,
- direct `PROGRAM: ...` answers,
- labels like `Program:` or `Answer:`,
- markdown code blocks,
- multi-line program fragments.

For direct mode, the happy path is:

```text
PROGRAM: subtract(108.50, 100), divide(#0, 100)
```

For CoT mode, the happy path is:

```text
</think>
{
  "Reasoning": "...",
  "Program syntax": "subtract(108.50, 100), divide(#0, 100)",
  "Numerical result": "0.085"
}
```

In both cases, `predicted_answer` should become:

```text
subtract(108.50, 100), divide(#0, 100)
```

## 10. Evaluation Flow

The current `evaluate()` function is still a TODO in the scaffold, but its
intended prompt/inference flow is:

```python
prompts = []

for row in dataset:
    passage, question, gold, q_type, table, exe_ans = _parse_row(row, idx)[0]
    user_message = build_prompt(strategy, passage, question)
    formatted_prompt = model.format_prompt(
        system_message=_SYSTEM_MESSAGE,
        user_message=user_message,
        enable_thinking=(strategy.cot_format != CoTFormat.NONE),
    )
    prompts.append(formatted_prompt)

generations = model.generate_batch(
    prompts,
    cot_format=(strategy.cot_format != CoTFormat.NONE),
)
```

Then each `GenerationResult.predicted_answer` is executed by
`evaluator.evaluate_program()` and compared with the gold program/execution
answer.

## 11. Concrete Example

Suppose the dataset row contains:

```python
passage = "Revenue in 2020 was 11228. Revenue is projected to grow 3% in 2021."
question = "Compute projected revenue for 2021."
```

The seed strategy has two few-shot examples and `cot_format=none`.

`build_prompt()` produces a user message shaped like:

```text
You are a financial analyst. Solve the financial problem by writing a program.

Below are some examples:

Example 1:
Passage: ...
Question: ...
Program: multiply(11228, 1.03)
Explanation: ...

Example 2:
Passage: ...
Question: ...
Program: add(600, 1200)
Explanation: ...

---
Now solve the question below:

Context:
Revenue in 2020 was 11228. Revenue is projected to grow 3% in 2021.

Question: Compute projected revenue for 2021.

DSL RULES:
...

Only return one program line starting with PROGRAM:
Example: PROGRAM: subtract(108.50, 100), divide(#0, 100)
```

`format_prompt()` wraps it with the system message in Qwen chat format.

Qwen might return:

```text
PROGRAM: multiply(11228, 1.03)
```

`extract_answer()` stores:

```text
multiply(11228, 1.03)
```

Then `evaluate_program()` computes:

```text
11228 * 1.03 = 11564.84
```

That numeric value can be compared with the gold answer.

## 12. Practical Notes

- Direct `PROGRAM:` mode is the easiest to parse and cheapest to run.
- CoT mode gives the model more space to reason, but increases token cost and
  truncation risk.
- The DSL rules are always appended, so strategy templates should not waste too
  much space repeating them.
- Few-shot examples are powerful, but too many examples can push the real
  passage/question out of the context budget.
- The prompt builder currently defines `_COT_INSTRUCTIONS`, but `build_prompt()`
  passes `cot_instruction=""` in legacy formatting and handles CoT with a later
  output-format block. In practice, the final CoT behavior comes from the
  `strategy.cot_format != CoTFormat.NONE` branch.

