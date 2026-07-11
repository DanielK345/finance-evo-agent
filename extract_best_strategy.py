"""
extract_best_strategy.py - A utility to extract the best-performing strategy
from a history.jsonl file.
"""

import argparse
import json
from pathlib import Path

def main():
    """
    Main function to find and save the best strategy.
    """
    parser = argparse.ArgumentParser(
        description="Extract the best performing strategy from a history.jsonl file."
    )
    parser.add_argument(
        "--history-file",
        type=Path,
        default=Path("runs/exp_self/history.jsonl"),
        help="Path to the history.jsonl file from an EvoAgent run.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("best_strategy.json"),
        help="Path to save the extracted best strategy JSON file.",
    )
    args = parser.parse_args()

    if not args.history_file.exists():
        print(f"Error: History file not found at '{args.history_file}'. "
              "Please run 'modal run run_modal.py::get_proof' first to download the runs/exp_self directory.")
        return

    print(f"Loading history file from '{args.history_file}'...")
    strategies = []
    with args.history_file.open("r", encoding="utf-8") as f:
        for line in f:
            try:
                record = json.loads(line)
                if record.get("record_type") == "strategy":
                    strategies.append(record["data"])
            except json.JSONDecodeError:
                print(f"Warning: Skipping malformed JSON line: {line.strip()}")

    if not strategies:
        print("Error: No 'strategy' records found in the history file.")
        return

    # Find the strategy with the highest dev_accuracy, skipping any without a score
    best_strategy = max(
        (s for s in strategies if s.get("metadata", {}).get("dev_accuracy") is not None),
        key=lambda s: s["metadata"]["dev_accuracy"],
        default=None
    )

    if not best_strategy:
        print("Error: Could not find a best strategy with a 'dev_accuracy' score.")
        return

    best_dev_acc = best_strategy["metadata"]["dev_accuracy"]
    best_id = best_strategy["id"]
    print(f"Found best strategy (ID: {best_id[:8]}) with dev accuracy: {best_dev_acc:.4f}")

    # Save the best strategy to the output file
    print(f"Saving best strategy to '{args.output_file}'...")
    with args.output_file.open("w", encoding="utf-8") as f:
        json.dump(best_strategy, f, ensure_ascii=False, indent=2)

    print("\nExtraction complete. You can now use this file to generate a submission.")

if __name__ == "__main__":
    main()
