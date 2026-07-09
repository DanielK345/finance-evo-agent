# Strategy: DIRECT PROGRAM ANCHOR

## Strategy Name

`strategy-direct-program-anchor`

## Summary of Improvements

This update strengthens EvoAgent by enforcing a strict direct program output strategy for the financial QA DSL. The goal is to reduce ambiguity in model responses, improve answer extraction reliability, and increase dev accuracy through clearer, deterministic output guidance.

## What Changed

1. `src/strategy.py`
   - Updated the seed strategy prompt template to explicitly require a single line of output starting with `PROGRAM:`.
   - Added a hard anchor in the seed strategy instructions: no additional explanation, no comments, and no markdown.

2. `src/executor.py`
   - Tightened the direct-output anchoring for `CoTFormat.NONE` strategies.
   - The prompt now requires exactly one line beginning with `PROGRAM:` and forbids any extra text beyond the DSL program.

3. `src/self_proposer.py`
   - Added normalization logic for newly proposed strategies when `CoTFormat.NONE` is used.
   - The proposer now wraps new instruction phrasing with the direct-program anchor if the strategy is intended to produce direct DSL output.
   - This makes proposed strategies more consistent and reduces the risk of the meta-agent generating verbose or partially formatted outputs.

## Why This Helps

- The existing pipeline strongly relies on program extraction from raw model text.
- When the model returns extra reasoning, markdown, or soft phrasing, `extract_answer()` can fail or misparse outputs.
- A strict `PROGRAM:` anchor is easier for both the model and the extraction logic to follow.
- This approach is aligned with the dataset and DSL docs, emphasizing a flat program answer rather than verbose chain-of-thought.

## Files Changed

- `src/strategy.py`
- `src/executor.py`
- `src/self_proposer.py`

## Branch

Renamed branch to: `strategy-direct-program-anchor`

## Expected Effect

- More consistent direct program responses on iteration 0 and proposed mutations.
- Better signal for evaluation and less noise for extraction.
- A stronger baseline for future strategy tuning and reflection.
