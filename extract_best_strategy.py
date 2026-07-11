"""
extract_best_strategy.py - A utility to extract the best-performing strategy
from an evolution_proof.json file.
"""

import argparse
import json
from pathlib import Path

def main():
    """
    Main function to find and save the best strategy.
    """
    parser = argparse.ArgumentParser(
        description="Extract the best performing strategy from an evolution_proof.json file."
    )
    parser.add_argument(
        "--proof-file",
        type=Path,
        default=Path("evolution_proof.json"),
        help="Path to the evolution_proof.json file.",
    )
    parser.add_argument(
        "--output-file",
        type=Path,
        default=Path("best_strategy.json"),
        help="Path to save the extracted best strategy JSON file.",
    )
    args = parser.parse_args()

    if not args.proof_file.exists():
        print(f"Error: Proof file not found at '{args.proof_file}'. "
              "Please run 'modal run run_modal.py::get_proof' first.")
        return

    print(f"Loading proof file from '{args.proof_file}'...")
    with args.proof_file.open("r", encoding="utf-8") as f:
        proof_data = json.load(f)

    strategies = proof_data.get("strategies")
    if not strategies:
        print("Error: No 'strategies' found in the proof file.")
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
