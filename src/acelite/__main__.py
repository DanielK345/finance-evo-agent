"""CLI: python -m src.acelite train|eval|compare."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from .config import load_config, parse_overrides

ROOT = Path(__file__).resolve().parents[2]


def load_dotenv(path: Path = ROOT / ".env") -> None:
    """KEY=VALUE lines into os.environ; existing variables win; values are never printed."""
    if not path.is_file():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip().removeprefix("export ")
        if line and not line.startswith("#") and "=" in line:
            key, value = line.split("=", 1)
            value = value.strip().strip("'\"")
            if value and not os.environ.get(key.strip()):
                os.environ[key.strip()] = value


def main(argv=None) -> None:
    for stream in (sys.stdout, sys.stderr):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    load_dotenv()
    parser = argparse.ArgumentParser(prog="python -m src.acelite")
    sub = parser.add_subparsers(dest="cmd", required=True)
    tr = sub.add_parser("train", help="Run the ACE-lite loop (resumes if --out has state).")
    tr.add_argument("--config", default="configs/acelite.yaml")
    tr.add_argument("--out", required=True)
    tr.add_argument("--set", action="append", default=[], help="override, e.g. train.questions=32")
    ev = sub.add_parser("eval", help="Evaluate a finished run on dev or test.")
    ev.add_argument("--run-dir", required=True)
    ev.add_argument("--split", default="test", choices=["dev", "test"])
    ev.add_argument("--limit", type=int, default=0)
    ev.add_argument("--empty", action="store_true", help="evaluate the empty playbook (control)")
    co = sub.add_parser("compare", help="Compare generator settings on dev with no playbook.")
    co.add_argument("--config", default="configs/compare_generator.yaml")
    co.add_argument("--out", required=True)
    co.add_argument("--limit", type=int, default=0)
    args = parser.parse_args(argv)
    if args.cmd == "train":
        from .train import train_run

        train_run(load_config(args.config, parse_overrides(args.set)), args.out)
    elif args.cmd == "compare":
        from .compare import compare_run

        print("\n" + compare_run(args.config, args.out, limit=args.limit))
    else:
        from .evaluate import evaluate_run

        print(json.dumps(evaluate_run(args.run_dir, args.split, args.limit, args.empty), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
