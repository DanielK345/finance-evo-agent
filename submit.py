"""
submit.py — Generate test set predictions for Kaggle submission.

Usage:
    python submit.py \
        --strategy-path ./runs/exp_self/iter_003_strategy.json \
        --output-file ./submission.csv
"""

import argparse
import csv
import json
import logging
import sys
from pathlib import Path

# Ensure the root of the workspace is in the import path
sys.path.insert(0, str(Path(__file__).parent.resolve()))

from src.data import load_dataset
from src.executor.prompts import _SYSTEM_MESSAGE, build_prompt
from src.executor.rsc import solve
from src.evaluator.main import evaluate_program
from src.model.main import QwenInference
from src.model.helpers import extract_answer
from src.strategy.models import Strategy, CoTFormat
from format_submission import clean_prediction_value

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
logger = logging.getLogger(__name__)


def _format_table(table: list[list[str]]) -> str:
    """Format a 2D list of strings into a markdown table."""
    if not table or not table[0]:
        return ""

    header = table[0]
    num_columns = len(header)

    lines = []
    lines.append("| " + " | ".join(header) + " |")
    lines.append("|" + "---|" * num_columns)

    for row_data in table[1:]:
        # Pad row if it's shorter than header to avoid table rendering issues
        padded_row = row_data + [""] * (num_columns - len(row_data))
        lines.append("| " + " | ".join(padded_row) + " |")

    return "\n".join(lines)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="EvoAgent: Generate Kaggle test set submission using the best evolved strategy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--strategy-path",
        type=str,
        required=True,
        help="Path to the strategy JSON file to use for generating prompts.",
    )
    parser.add_argument(
        "--output-file",
        type=str,
        default="submission.csv",
        help="Path where the output submission.csv will be saved.",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="Limit the number of test questions to process (useful for quick checks).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="HuggingFace model ID or local path. Default: Qwen3-4B-Instruct-2507 for an rsc strategy, "
             "else QuantTrio/Qwen3.5-4B-AWQ.",
    )
    parser.add_argument(
        "--vote",
        action="store_true",
        help="rsc only: adaptive self-consistency vote over 5 answers for the final predictions.",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=4096,
        help="Maximum tokens to generate per completion.",
    )
    parser.add_argument(
        "--max-model-len",
        type=int,
        default=16384,
        help="Maximum model context length for SGLang.",
    )
    parser.add_argument(
        "--no-4bit",
        action="store_true",
        default=False,
        help="Disable 4-bit quantization.",
    )
    parser.add_argument(
        "--gpu-memory-utilization",
        type=float,
        default=0.90,
        help="Fraction of GPU memory to use for SGLang.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    strategy_path = Path(args.strategy_path)
    output_file = Path(args.output_file)

    if not strategy_path.exists():
        logger.error("Strategy file not found: %s", strategy_path)
        sys.exit(1)

    logger.info("Loading strategy from %s...", strategy_path)
    try:
        strategy = Strategy.from_json(strategy_path.read_text(encoding="utf-8"))
    except Exception as e:
        logger.error("Failed to load strategy: %s", e)
        sys.exit(1)

    if args.vote:
        if strategy.solver.kind != "rsc":
            logger.error("--vote needs an rsc strategy.")
            sys.exit(1)
        strategy.solver.samples, strategy.solver.early_stop = 5, 1
    if args.model is None:
        args.model = "Qwen/Qwen3-4B-Instruct-2507" if strategy.solver.kind == "rsc" else "QuantTrio/Qwen3.5-4B-AWQ"

    logger.info("Loading test dataset splits...")
    try:
        ds = load_dataset()
        test_dataset = ds["test"]
        if args.limit is not None:
            logger.info("Limiting test dataset to first %d examples.", args.limit)
            test_dataset = test_dataset.select(range(min(args.limit, len(test_dataset))))
    except Exception as e:
        logger.error("Failed to load dataset: %s", e)
        sys.exit(1)

    logger.info("Initializing QwenInference with model '%s'...", args.model)
    model = QwenInference(
        model_name_or_path=args.model,
        max_new_tokens=args.max_new_tokens,
        temperature=0.0,  # Greedy for determinism
        use_4bit=not args.no_4bit,
        gpu_memory_utilization=args.gpu_memory_utilization,
        max_model_len=args.max_model_len,
    )
    model.load()

    logger.info("Generating prompts for %d test questions...", len(test_dataset))
    from tqdm import tqdm
    prompts = []
    test_items = []
    use_rsc = strategy.solver.kind == "rsc"
    for row in tqdm(test_dataset, desc="Generating prompts", ascii=True):
        # The loaded rows are flat (context, question): read them as evaluate() does.
        question = row.get("question") or ""
        if not use_rsc:
            formatted_prompt = model.format_prompt(
                system_message=_SYSTEM_MESSAGE,
                user_message=build_prompt(strategy, row.get("context") or "", question),
                enable_thinking=(strategy.cot_format != CoTFormat.NONE),
            )
            prompts.append(formatted_prompt)
        test_items.append({"row": row, "question": question})

    logger.info("Running inference on test set...")
    if use_rsc:
        solved = solve(strategy, [item["row"] for item in test_items], model)
        answers = [(s.raw_output, s.program, s.value) for s in solved]
        # Test has no gold answers: this is what can be said about the run.
        n = len(solved) or 1
        summary = {
            "model": args.model, "questions": len(solved), "vote": bool(args.vote),
            "with_value": sum(s.value is not None for s in solved),
            "repaired": sum("=== SỬA ===" in s.raw_output for s in solved),
            "stopped_after_one_sample": sum(s.calls == 2 for s in solved) if args.vote else None,
            "calls_per_question": round(sum(s.calls for s in solved) / n, 2),
            "tokens_in_per_question": round(sum(s.input_tokens for s in solved) / n),
            "tokens_out_per_question": round(sum(s.output_tokens for s in solved) / n),
        }
        summary_file = output_file.parent / f"{output_file.stem}_summary.json"
        summary_file.parent.mkdir(parents=True, exist_ok=True)
        summary_file.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        logger.info("RSC summary: %s", json.dumps(summary, ensure_ascii=False))
    else:
        model.max_new_tokens = 4096 if strategy.cot_format != CoTFormat.NONE else 256
        raw_outputs = model.generate_batch(prompts, cot_format=(strategy.cot_format != CoTFormat.NONE))
        answers = []
        for item, out in zip(test_items, raw_outputs):
            try:
                value = evaluate_program(out.predicted_answer, item["row"]["table"])
            except Exception:
                value = None
            answers.append((out.raw_output, out.predicted_answer, value))

    logger.info("Parsing programs and generating submission file at %s...", output_file)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    
    debug_file = output_file.parent / f"{output_file.stem}_details.json"
    debug_records = []

    with output_file.open(mode="w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "Usage", "predicted_value"])

        for item, (raw_text, pred_program, pred_val) in zip(test_items, answers):
            row = item["row"]
            question = item["question"]
            pred_val = clean_prediction_value(pred_val)

            usage = "Public"
            writer.writerow([row["id"], usage, pred_val])
            
            debug_records.append({
                "id": row["id"],
                "question": question,
                "raw_output": raw_text,
                "program": pred_program,
                "predicted_value": pred_val
            })

    logger.info("Saving debug details to %s...", debug_file)
    with debug_file.open(mode="w", encoding="utf-8") as df:
        json.dump(debug_records, df, ensure_ascii=False, indent=2)

    logger.info("Test set submission successfully generated! Total predictions: %d", len(test_dataset))


if __name__ == "__main__":
    main()
