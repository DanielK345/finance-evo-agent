"""
check_gold.py — Rollout step 1: do gold programs reproduce `exe_ans`?

Usage:
    python scripts/check_gold.py                    # train + dev, prints a summary
    python scripts/check_gold.py --out runs/gold_check.json

Mismatches are listed, not fixed: the inner ACE loop skips training questions
whose gold program does not reproduce its answer (they would teach wrong rules).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.data import _load_json_split  # noqa: E402
from src.evaluator.metrics import DEFAULT_EA_TOLERANCE, check_gold  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data-dir", default=str(Path(__file__).resolve().parent.parent / "data"))
    parser.add_argument("--splits", default="train,dev")
    parser.add_argument("--tol", type=float, default=DEFAULT_EA_TOLERANCE)
    parser.add_argument("--out", default=None, help="Optional JSON report path.")
    parser.add_argument("--show", type=int, default=10, help="Mismatches to print per split.")
    args = parser.parse_args()

    report = {}
    for split in args.splits.split(","):
        rows = _load_json_split(Path(args.data_dir) / f"{split}.json")
        res = check_gold(rows, tol=args.tol)
        report[split] = res
        print(
            f"[{split}] gold reproduces exe_ans: {res['reproduced']}/{res['total']} "
            f"(exec_fail={res['exec_fail']}, mismatch={res['mismatch']})"
        )
        print(f"[{split}] plan families: {res['plan_families']}")
        for m in res["mismatches"][: args.show]:
            print(f"    {m['id']}: {m['program']}  exe_ans={m['exe_ans']}  value={m['value']}")

    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"Report written to {args.out}")


if __name__ == "__main__":
    main()
