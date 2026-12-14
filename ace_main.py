"""
ace_main.py — CLI for EvoACE (docs/innovations/EVOAGENT_ACE_COMBINED.md).

Runs locally (Linux GPU with SGLang, or anywhere with the offline fake model)
and is what run_modal_ace.py calls inside the Modal container.

    # Offline wiring check (no GPU, fake model):
    python ace_main.py train --config configs/ace_vi_fake.yaml --out runs/evoace_fake/seed_42

    # Real runs (GPU):
    python ace_main.py train --config configs/ace_vi_smoke.yaml --out runs/evoace_smoke/seed_42
    python ace_main.py train --config configs/evoace_vi.yaml --out runs/evoace_a/seed_42 --set outer.T=3
    python ace_main.py eval  --run-dir runs/evoace_smoke/seed_42 --split dev
    python ace_main.py eval  --run-dir runs/evoace_smoke/seed_42 --split test
    python ace_main.py aggregate --run-root runs/evoace_v1
"""

from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore", message="resource_tracker")
for _stream in (sys.stdout, sys.stderr):  # Vietnamese reports on a cp1252 Windows console
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def main() -> None:
    from src.ace.dotenv import load_dotenv

    load_dotenv()  # DEEPSEEK_API_KEY etc. from .env at the repo root; existing env vars win
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    tr = sub.add_parser("train", help="Run control / variant B / variant A (resumes if --out has state).")
    tr.add_argument("--config", required=True)
    tr.add_argument("--out", required=True)
    tr.add_argument("--seed", type=int, default=None)
    tr.add_argument("--scaffold", default=None, help="Strategy JSON to use as the (seed) scaffold.")
    tr.add_argument("--set", action="append", default=[], metavar="KEY=VALUE", help="Override a config value, e.g. schedule.batch_size=8")

    ev = sub.add_parser("eval", help="Evaluate a finished run's checkpoint on dev or test (test writes submission.csv).")
    ev.add_argument("--run-dir", required=True)
    ev.add_argument("--checkpoint", default="best")
    ev.add_argument("--split", choices=["dev", "test"], default="dev")
    ev.add_argument("--limit", type=int, default=None)

    ag = sub.add_parser("aggregate", help="Mean ± std over seed_* runs and the decision gate.")
    ag.add_argument("--run-root", required=True)

    args = parser.parse_args()
    if args.cmd == "train":
        from src.ace.config import parse_override, set_dotted
        from src.ace.evoace import run_evoace

        overrides: dict = {}
        for item in args.set:
            set_dotted(overrides, *parse_override(item))
        proof = run_evoace(args.out, seed=args.seed, scaffold_path=args.scaffold, config=args.config, overrides=overrides)
        best = proof.get("best", {})
        print(f"EvoACE finished: best iteration {best.get('iteration')}, dev EA {best.get('dev_ea')}, "
              f"control EA {best.get('ctrl_ea')}. Evidence: {Path(args.out) / 'evoace_proof.json'}")
    elif args.cmd == "eval":
        from src.ace.evoace import evaluate_checkpoint

        print(evaluate_checkpoint(args.run_dir, args.checkpoint, args.split, args.limit))
    else:
        from src.ace.report import aggregate_seeds

        agg = aggregate_seeds(Path(args.run_root))
        out = Path(args.run_root) / "aggregate.json"
        out.write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(agg, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
