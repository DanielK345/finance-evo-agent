# Recipes for Success: A Guide to High-Accuracy EvoAgent Performance

This document summarizes the key strategies that resulted in achieving major accuracy milestones and outlines potential paths for future improvement.

---

## Milestone 1: Achieving >0.63 Dev Accuracy

The breakthrough to over 0.63 accuracy was the result of a methodical, iterative approach that combined robust prompt engineering with a stabilized self-evolution loop.

### The Big Picture: Overall Improvement Strategy

-   **Systematic Prompt Scaffolding:** The most critical change was abandoning a single, fully-evolvable prompt template. The final, successful prompt structure is a rigid scaffold that separates concerns:
    1.  **Evolvable Instruction:** A high-level, one-sentence instruction that the agent can mutate.
    2.  **Fixed DSL Rules:** A static, comprehensive block defining the DSL syntax and critical rules (e.g., for percentages, table lookups). This prevents the agent from "forgetting" core principles.
    3.  **Few-Shot Examples:** High-quality examples to guide in-context learning.
    4.  **Fixed Output Format:** A final, non-negotiable instruction on how to format the output (`<think>` then JSON), preventing parsing errors.

-   **High-Quality Chain-of-Thought (CoT):** Early attempts to enable CoT failed because the output format was too loose. The final version succeeded by enforcing a strict, structured output: a `<think>` block for reasoning, immediately followed by a clean, 3-key JSON object (`"Reasoning"`, `"Program syntax"`, `"Numerical result"`). This gives the model the freedom to reason while ensuring its final output is always machine-parsable.

-   **Complex, Realistic Few-Shot Examples:** Instead of many simple examples, the final strategy uses a few complex, realistic financial scenarios. These examples were specifically crafted to teach the model how to overcome its most common weaknesses, such as:
    -   Ignoring distractor numbers in a passage.
    -   Executing multi-step calculations (e.g., growth rates, averages).
    -   Correctly using both table functions and direct number extraction.

-   **Stabilized Self-Evolution:** The agent's evolution was initially chaotic. It was stabilized by implementing "guardrails" that encourage incremental improvement over radical, high-risk changes. This included fixing token limits, running smoke tests on new proposals, and using a curriculum to help the agent learn progressively.

-   **Post-Hoc DSL Repair:** The `repair_program` function in `model.py` acts as a safety net, using a targeted LLM call to fix minor but common DSL syntax errors. This salvages many predictions that would otherwise fail, providing a significant accuracy boost.

### Main Challenges & Solutions

| Challenge | Initial Symptom (from Agent Hypotheses) | Solution |
| :--- | :--- | :--- |
| **Output Parsing Failures** | "Structural conflict" between the request for free-form thinking and a strict JSON output. | The final prompt scaffold (see above) completely resolved this by clearly defining where the thinking happens (`<think>...</think>`) and where the machine-readable output begins (the JSON block). |
| **Incorrect Number Extraction** | "Lacks clear instructions on how to determine the context of a number," leading the model to grab the wrong values from text. | The fixed DSL rules in the prompt were rewritten to explicitly command the model to "READ THE QUESTION CAREFULLY" and use context (years, units) to select the right numbers. This was reinforced with complex few-shot examples that include distractor numbers. |
| **Stalled Evolution** | The best strategy was always `iteration 0`; the agent was not making productive improvements. | This was fixed by implementing curriculum learning (`select_curriculum_dataset`) and, crucially, fixing the `max_new_tokens` bug for CoT strategies in the smoke test. |
| **CoT Instability** | Accuracy collapsed when CoT was enabled. | The root cause was the `max_new_tokens` bug. Once fixed, CoT was successfully enabled using the robust `<think>`/JSON output format, which proved far more reliable than earlier attempts. |

### Code Implementation Details

The successful outcome required implementing several `TODO` items and fixing key logic bugs.

-   **`executor.py`: TokenBudget `TODO`s:** The `add_eval`, `add_meta`, and `qwen_total` methods were fully implemented to correctly sum token counts from evaluation results and meta-agent calls, providing accurate cost tracking.

-   **`harness.py`: Parent Selection & Smoke Test `TODO`s:**
    -   `select_parent_strategy`: The AFO (Always-From-Original) logic was implemented for all modes (`none`, `best`, `original`, `probabilistic`), allowing for more sophisticated control over the evolution's mutation strategy.
    -   `run_smoke_test`: This function was implemented to run a new strategy on a small data sample. It checks for two critical failure modes: (1) that the model can generate a parsable program, and (2) that the average output token count is not dangerously close to the `max_new_tokens` limit, which would indicate response truncation.

-   **`harness.py`: Critical `max_new_tokens` Bug Fix:** The logic for setting the token limit was corrected to check `strategy.cot_format != CoTFormat.NONE`. The previous check was incorrect and caused CoT-enabled strategies to be given only 256 tokens. This was far too low and the primary reason CoT failed. As documented in `docs/DATA_DESCRIPTION.md`, a limit of `4096` is required to accommodate the full reasoning chain.

-   **`executor.py`: Standardized Prompt Scaffolding:** The `build_prompt` function was completely rewritten to implement the stable scaffold described in `docs/DATA_DESCRIPTION.md`. It now deterministically assembles the prompt from four parts: the evolvable instruction, the fixed DSL rules, the few-shot examples, and the fixed output format instructions.

---

## Path Forward: Suggestions for Further Improvement

The latest failure report shows that while the agent's output *format* is now stable, the *quality* of its reasoning inside the `<think>` block can still be improved. The agent's own hypotheses suggest it sometimes gets lost in "free thinking" instead of following a structured problem-solving process. The following improvements target this specific weakness.

### 1. Guided Chain-of-Thought (CoT)

Instead of a single, unstructured `<think>...</think>` block, we can guide the model's reasoning by adding sub-headings to the reasoning template in the few-shot examples. This would force the model to follow a more logical, less "free-form" path.

**Example Implementation:**
Modify the `reasoning` in all few-shot examples in `strategy.py` to follow a template like this:

```
<think>
**1. Identify Key Numbers:** Extract relevant values from the passage, noting their context (e.g., "Doanh thu 2023: 15.000 tỷ", "Doanh thu 2022: 14.500 tỷ").
**2. Formulate Plan:** Describe the mathematical steps needed (e.g., "First, subtract 2022 revenue from 2023 revenue. Then, divide the result by the 2022 revenue.").
**3. Construct Program:** Translate the plan into a DSL program.
</think>
{ ... JSON output ... }
```

### 2. Refine Curriculum for Weak Question Types

The report shows that `multiplication` and `subtraction` are now the weakest categories. This might indicate that the curriculum in `harness.py` is not providing enough exposure to these question types in the early, "easy" iterations.

**Example Implementation:**
Adjust the `select_curriculum_dataset` function in `src/harness.py` to ensure a more balanced mix of operation types in the `easy_questions` pool for iterations 0-1. This can be done by sampling from each category rather than just taking the top N shortest questions.

### 3. Improve Meta-Agent Self-Awareness

The meta-agent's hypotheses are focused on prompt structure but not on the *content* of the reasoning. We can improve the meta-prompt in `self_proposer.py` to make the agent more self-aware of its own reasoning quality.

**Example Implementation:**
In `_build_propose_message` within `src/self_proposer.py`, add a new instruction to the system prompt for the meta-agent: "In your new hypothesis, specifically consider how to make the `<think>` block more focused and efficient. Propose changes that will improve the logical flow of the reasoning steps."
