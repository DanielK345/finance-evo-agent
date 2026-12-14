"""
EvoACE on Modal: an EvoAgent outer loop over scaffolds, with an ACE playbook
loop inside each iteration (docs/innovations/EVOAGENT_ACE_COMBINED.md).

run_modal.py (the plain EvoAgent harness) is unchanged; this app shares its
image and its `evoagent-runs` volume. Every run writes to
/runs/evoace/<run_id>/seed_<seed>/ and commits the volume after every
checkpoint, so a killed or timed-out container resumes where it stopped when
the same run_id and seed are started again.

    # 0. wiring check on CPU with the offline fake model (no GPU)
    modal run run_modal_ace.py::ace_check
    # 1. control ladder on dev (which generator settings to build on)
    modal run run_modal_ace.py::ace_ladder
    # 1b. small real run on one GPU (Qwen3.5-4B-AWQ, variant B)
    modal run run_modal_ace.py::ace_smoke
    # 2. full runs, one container per seed, survive a closed laptop
    modal run --detach run_modal_ace.py::ace_train --run-id evoace_v1 --seeds 42,43,44
    modal run --detach run_modal_ace.py::ace_train --run-id control_v1 --seeds 42,43,44 --config configs/control_vi.yaml
    # 3. evidence
    modal run run_modal_ace.py::ace_report --run-id evoace_v1      # prints report.md per seed + aggregate
    modal run run_modal_ace.py::ace_get --run-id evoace_v1         # downloads every trace to runs/evoace/
    modal run run_modal_ace.py::ace_eval --run-id evoace_v1 --seed 42 --split test   # submission.csv

The reflector is DeepSeek (deepseek-flash) by default. Put DEEPSEEK_API_KEY in
.env at the repo root (see .env.example): this file reads it on your machine and
sends only the API keys to Modal as an ephemeral secret. .env is never copied
into the image.

Environment knobs, read on your machine when the app is built:
    EVOACE_GPU=A100              GPU type (default A10G)
    EVOACE_MAX_HOURS=8           per-container time limit of a training run (default 4)
    EVOACE_API_SECRET=<name>     also attach a Modal secret created in the dashboard
                                 (instead of, or in addition to, .env)
"""

import json
import os
import subprocess
from pathlib import Path

import modal

if modal.is_local():
    # Only on your machine: read .env before the knobs below.
    import sys as _sys

    for _stream in (_sys.stdout, _sys.stderr):  # Vietnamese reports on a cp1252 Windows console
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from src.ace.dotenv import load_dotenv

    load_dotenv(Path(__file__).resolve().parent / ".env")

APP_NAME = "evoace-student"
RUNS_VOLUME = "evoagent-runs"
REMOTE_ROOT = "/runs/evoace"
LOCAL_ROOT = Path("runs") / "evoace"
GPU = os.environ.get("EVOACE_GPU", "A10G")
# Hard cap per container: one hung run cannot drain the credits. A run that hits it
# resumes from the volume (once automatically, then whenever the command is repeated).
MAX_HOURS = float(os.environ.get("EVOACE_MAX_HOURS", "4"))
API_KEY_VARS = ("DEEPSEEK_API_KEY", "OPENAI_API_KEY")
API_SECRET_NAME = os.environ.get("EVOACE_API_SECRET", "")  # also baked into the image env below

app = modal.App(APP_NAME)

image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.13")
    .dockerfile_commands("ENTRYPOINT []")
    .run_commands(
        "ln -sf /usr/bin/python3 /usr/bin/python",
        "pip3 install 'datasets>=2.18.0' 'pydantic>=2.5.0' "
        "'sentence-transformers>=2.7.0' 'matplotlib>=3.8.0' 'scipy>=1.12.0' "
        "'huggingface-hub>=0.22.0' 'pyyaml>=6.0'",
        "python3 -c \"import pathlib; p = pathlib.Path('/usr/local/lib/python3.12/dist-packages/torchao/quantization/quant_api.py'); content = p.read_text(encoding='utf-8'); content = content.replace('\\\\.', '\\\\\\\\.'); p.write_text(content, encoding='utf-8')\"",
    )
    # Model weights and the multilingual embedder are cached on a volume, not re-downloaded per container.
    .env({"HF_HOME": "/hf-cache", "TOKENIZERS_PARALLELISM": "false", "PYTHONIOENCODING": "utf-8",
          "EVOACE_API_SECRET": API_SECRET_NAME})
    .add_local_dir(
        ".",
        remote_path="/evoagent",
        ignore=[".venv", "runs", ".git", "__pycache__", ".pytest_cache", "*.pdf", "graders", "linux_venv*",
                "temp_download", "submission*.csv", ".env", ".env.*"],  # never bake keys into the image
    )
)

runs = modal.Volume.from_name(RUNS_VOLUME, create_if_missing=True)
hf_cache = modal.Volume.from_name("evoace-hf-cache", create_if_missing=True)

# Modal imports this file again inside the container and requires the SAME list of
# dependencies there. So the number of secrets must never depend on where it runs:
# the key secret is always attached, and is simply empty on the remote side.
secrets = [
    modal.Secret.from_name("huggingface"),
    modal.Secret.from_dict({k: os.environ[k] for k in API_KEY_VARS if os.environ.get(k)} if modal.is_local() else {}),
]
if API_SECRET_NAME:
    secrets.append(modal.Secret.from_name(API_SECRET_NAME))

VOLUMES = {"/runs": runs, "/hf-cache": hf_cache}


# ---------------------------------------------------------------------------
# Remote side
# ---------------------------------------------------------------------------

def _enter_repo() -> None:
    import sys

    os.chdir("/evoagent")
    if "/evoagent" not in sys.path:
        sys.path.insert(0, "/evoagent")


def _run_dir(run_id: str, seed: int) -> str:
    return f"{REMOTE_ROOT}/{run_id}/seed_{seed}"


def _parse_overrides(text: str) -> dict:
    """'outer.T=3;data.train_slice=200' -> nested dict (values parsed as YAML). JSON objects are accepted too."""
    from src.ace.config import parse_override, set_dotted

    text = (text or "").strip()
    if not text:
        return {}
    if text.startswith("{"):
        return json.loads(text)
    out: dict = {}
    for part in text.split(";"):
        if part.strip():
            key, value = parse_override(part)
            set_dotted(out, key, value)
    return out


def _read(path: Path) -> str:
    return path.read_text(encoding="utf-8") if path.exists() else ""


def _train(run_id: str, seed: int, config: str, scaffold: str, overrides: str, git_commit: str,
           cache_models: bool = True) -> dict:
    import traceback

    _enter_repo()
    out = Path(_run_dir(run_id, seed))
    from src.ace.evoace import run_evoace

    print(f"EvoACE run {run_id} seed {seed} | config {config} | overrides {overrides or '-'} | commit {git_commit or '?'}")
    try:
        run_evoace(str(out), seed=seed, scaffold_path=scaffold or None, config=config,
                   overrides=_parse_overrides(overrides), commit=runs.commit, git_commit=git_commit or None)
        status = "success"
        error = ""
    except Exception:
        status = "failed"
        error = traceback.format_exc()
        print(error)
        (out / "error.txt").parent.mkdir(parents=True, exist_ok=True)
        (out / "error.txt").write_text(error, encoding="utf-8")
    finally:
        runs.commit()
        if cache_models:
            try:
                hf_cache.commit()
            except Exception as exc:  # another seed may be committing the same weights
                print(f"hf-cache commit skipped: {exc}")
    result = {
        "run_id": run_id, "seed": seed, "status": status, "run_dir": str(out),
        "report": _read(out / "report.md"),
        "evoace_proof": _read(out / "evoace_proof.json"),
        "evolution_proof": _read(out / "evolution_proof.json"),
        "manifest": _read(out / "manifest.json"),
        "error": error[-4000:],
    }
    if status != "success":
        # Raise so modal.Retries restarts the container; the next attempt resumes from the volume.
        raise RuntimeError(f"EvoACE run {run_id}/seed_{seed} failed:\n{error[-2000:]}")
    return result


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=int(MAX_HOURS * 3600), secrets=secrets, volumes=VOLUMES,
              retries=modal.Retries(max_retries=1, initial_delay=10.0))
def train(run_id: str, seed: int = 42, config: str = "configs/evoace_vi.yaml", scaffold: str = "",
          overrides: str = "", git_commit: str = "") -> dict:
    """
    One EvoACE run (one seed) on a GPU. Resumes from /runs/evoace/<run_id>/seed_<seed>
    if it has state, which is also what a retry after a crash or timeout does.
    """
    return _train(run_id, seed, config, scaffold, overrides, git_commit)


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={"/runs": runs})
def check(seed: int = 42, git_commit: str = "") -> dict:
    """Pipeline check on CPU with the offline fake model: image, data, traces and evidence, no GPU."""
    return _train("check", seed, "configs/ace_vi_fake.yaml", "", "", git_commit, cache_models=False)


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=7200, secrets=secrets, volumes=VOLUMES)
def evaluate_split(run_id: str, seed: int = 42, split: str = "test", checkpoint: str = "best", limit: int = 0) -> dict:
    """Score a finished run's checkpoint on dev (with the paired control) or write test predictions."""
    _enter_repo()
    from src.ace.evoace import evaluate_checkpoint

    run_dir = Path(_run_dir(run_id, seed))
    if not (run_dir / "best" / "scaffold.json").exists():
        raise FileNotFoundError(f"{run_dir}/best/scaffold.json not found: has the run finished?")
    path = Path(evaluate_checkpoint(str(run_dir), checkpoint=checkpoint, split=split, limit=limit or None,
                                    commit=runs.commit))
    files = {path.name: _read(path)}
    if split == "test":
        files["submission.csv"] = _read(run_dir / "submission.csv")
        files["test_predictions_details.json"] = _read(run_dir / "test_predictions_details.json")
    runs.commit()
    return {"run_dir": str(run_dir), "files": files}


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=int(MAX_HOURS * 3600), secrets=secrets, volumes=VOLUMES)
def ladder(run_id: str, config: str = "configs/ladder_dev.yaml", limit: int = 0, probe: int = 16,
           max_minutes: float = 60.0, git_commit: str = "") -> dict:
    """Control ladder on dev (src/ace/ladder.py). No retries: rerun the command to resume from the volume."""
    _enter_repo()
    from src.ace.ladder import run_ladder

    try:
        res = run_ladder(f"{REMOTE_ROOT}/{run_id}", config=config, limit=limit, probe=probe, max_minutes=max_minutes,
                         commit=runs.commit, git_commit=git_commit)
    finally:
        runs.commit()
        try:
            hf_cache.commit()
        except Exception as exc:
            print(f"hf-cache commit skipped: {exc}")
    return res


@app.function(image=image, cpu=2, memory=4096, timeout=600, volumes={"/runs": runs})
def collect(run_id: str) -> dict:
    """Reports of every seed of a run, plus the multi-seed aggregate and decision gate."""
    _enter_repo()
    from src.ace.report import aggregate_seeds

    root = Path(REMOTE_ROOT) / run_id
    if not root.exists():
        raise FileNotFoundError(f"{root} does not exist on volume {RUNS_VOLUME}.")
    seeds = {}
    for d in sorted(root.glob("seed_*")):
        seeds[d.name] = {
            "report": _read(d / "report.md"),
            "evoace_proof": _read(d / "evoace_proof.json"),
            "evolution_proof": _read(d / "evolution_proof.json"),
            "manifest": _read(d / "manifest.json"),
            "error": _read(d / "error.txt"),
            "log_tail": _read(d / "run.log")[-3000:],
        }
    agg = aggregate_seeds(root) if any(s["evoace_proof"] for s in seeds.values()) else {}
    if agg:
        (root / "aggregate.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
        runs.commit()
    return {"seeds": seeds, "aggregate": agg}


# ---------------------------------------------------------------------------
# Local side
# ---------------------------------------------------------------------------

def _git_commit() -> str:
    try:
        sha = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return ""


def _save_local(run_id: str, seed_dir: str, files: dict) -> Path:
    local = LOCAL_ROOT / run_id / seed_dir
    local.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        if text:
            (local / name).write_text(text, encoding="utf-8")
    return local


def _show(result: dict) -> None:
    seed_dir = f"seed_{result['seed']}"
    local = _save_local(result["run_id"], seed_dir, {
        "report.md": result.get("report", ""),
        "evoace_proof.json": result.get("evoace_proof", ""),
        "evolution_proof.json": result.get("evolution_proof", ""),
        "manifest.json": result.get("manifest", ""),
    })
    print("=" * 78)
    print(f"{result['run_id']} / {seed_dir}: {result['status']}  (volume: {result['run_dir']})")
    print("=" * 78)
    print(result.get("report") or result.get("error") or "(no report)")
    print(f"Saved locally: {local}/report.md, evoace_proof.json, evolution_proof.json, manifest.json")


def _preflight(config: str, overrides: str) -> None:
    """Stop before starting a GPU container if the reflector's API key is missing here."""
    from src.ace.config import load_config
    from src.ace.reflector import check_api_key, reflector_model_name

    cfg = load_config(config, _parse_overrides(overrides))
    if cfg.run.variant == "control":
        return
    if cfg.reflector.backend in ("deepseek", "openai") and os.environ.get("EVOACE_API_SECRET"):
        print(f"Reflector: {cfg.reflector.backend} ({reflector_model_name(cfg.reflector)}), key from Modal secret "
              f"{os.environ['EVOACE_API_SECRET']}")
        return
    check_api_key(cfg.reflector)
    print(f"Reflector: {cfg.reflector.backend} ({reflector_model_name(cfg.reflector, cfg.model.name)})")


def _wipe(run_id: str, seeds: list[int]) -> None:
    """Delete seed directories on the volume before a fresh start (never inside a retried function)."""
    for s in seeds:
        path = f"evoace/{run_id}/seed_{s}"
        try:
            runs.remove_file(path, recursive=True)
            print(f"--fresh: removed {RUNS_VOLUME}:/{path}")
        except Exception:
            pass  # nothing there yet


def _export_proof(run_id: str, seed_dir: str) -> None:
    """Copy one seed's evolution_proof.json to the repo root, like run_modal.py::get_proof."""
    src = LOCAL_ROOT / run_id / seed_dir / "evolution_proof.json"
    if src.exists():
        Path("evolution_proof.json").write_text(src.read_text(encoding="utf-8"), encoding="utf-8")
        print(f"Copied {src} -> ./evolution_proof.json")
    else:
        print(f"{src} not found; nothing exported.")


@app.local_entrypoint()
def ace_check(seed: int = 42):
    """Wiring check on CPU with the fake model; prints the report and saves it under runs/evoace/check/."""
    _wipe("check", [seed])
    _show(check.remote(seed, _git_commit()))


@app.local_entrypoint()
def ace_smoke(seed: int = 42, overrides: str = ""):
    """Small real run on one GPU: variant B, ~64 train questions, 120 dev questions."""
    _preflight("configs/ace_vi_smoke.yaml", overrides)
    _wipe("smoke", [seed])
    _show(train.remote("smoke", seed, "configs/ace_vi_smoke.yaml", "", overrides, _git_commit()))


@app.local_entrypoint()
def ace_ladder(run_id: str = "ladder_dev", config: str = "configs/ladder_dev.yaml", limit: int = 0,
               probe: int = 16, max_minutes: float = 60.0):
    """
    Control configurations on dev, one change per rung, no training and no reflector.
    Set EVOACE_MAX_HOURS to cap the container; max_minutes stops new chunks before that.
    """
    res = ladder.remote(run_id, config, limit, probe, max_minutes, _git_commit())
    local = _save_local(run_id, "", {"report.md": res["report"],
                                     "ladder.json": json.dumps({k: v for k, v in res.items() if k != "report"},
                                                               ensure_ascii=False, indent=2)})
    print(res["report"])
    print(f"Saved {local / 'report.md'}; per-question predictions: modal run run_modal_ace.py::ace_get --run-id {run_id}")


@app.local_entrypoint()
def ace_train(run_id: str, seeds: str = "42", config: str = "configs/evoace_vi.yaml", scaffold: str = "",
              overrides: str = "", fresh: bool = False, export_proof: bool = False):
    """
    One container per seed. --overrides "outer.T=3;data.train_slice=200" changes config keys.
    Starting the same --run-id again resumes every seed; --fresh deletes them first.
    """
    seed_list = [int(s) for s in seeds.replace(" ", "").split(",") if s]
    commit = _git_commit()
    print(f"EvoACE {run_id}: seeds {seed_list}, config {config}, GPU {GPU}, commit {commit or '?'}")
    _preflight(config, overrides)
    if fresh:
        _wipe(run_id, seed_list)
    args = [(run_id, s, config, scaffold, overrides, commit) for s in seed_list]
    results = list(train.starmap(args, return_exceptions=True))
    ok = []
    for s, r in zip(seed_list, results):
        if isinstance(r, BaseException):
            print(f"seed {s} FAILED after retries: {r}")
        else:
            _show(r)
            ok.append(r)
    if len(ok) > 1:
        ace_report_print(run_id)
    if export_proof and ok:
        best = max(ok, key=lambda r: json.loads(r["evolution_proof"] or "{}").get("best_dev_accuracy") or 0)
        _export_proof(run_id, f"seed_{best['seed']}")


def ace_report_print(run_id: str) -> dict:
    res = collect.remote(run_id)
    for seed_dir, d in res["seeds"].items():
        _save_local(run_id, seed_dir, {"report.md": d["report"], "evoace_proof.json": d["evoace_proof"],
                                       "evolution_proof.json": d["evolution_proof"], "manifest.json": d["manifest"]})
        print("=" * 78)
        print(f"{run_id} / {seed_dir}")
        print("=" * 78)
        if d["report"]:
            print(d["report"])
        else:
            print("(no report yet: still running or failed)")
            if d["error"]:
                print("error.txt:\n" + d["error"][-2000:])
            print("run.log tail:\n" + d["log_tail"])
    agg = res["aggregate"]
    if agg:
        (LOCAL_ROOT / run_id).mkdir(parents=True, exist_ok=True)
        (LOCAL_ROOT / run_id / "aggregate.json").write_text(json.dumps(agg, ensure_ascii=False, indent=2), encoding="utf-8")
        print("=" * 78)
        print(f"Aggregate over {agg.get('n')} seed(s) {agg.get('seeds')}")
        for key in ("dev_ea", "ctrl_ea", "delta_ea", "dev_pa"):
            if key in agg:
                print(f"  {key:>8}: {100 * agg[key]['mean']:.2f} ± {100 * agg[key]['std']:.2f}")
        if "decision_gate_pass" in agg:
            print(f"  decision gate (mean ΔEA > seed std and > 0): {'PASS' if agg['decision_gate_pass'] else 'FAIL'}")
    return res


@app.local_entrypoint()
def ace_report(run_id: str, export_proof: bool = False, seed: int = 0):
    """Print report.md of every seed (or the log tail of unfinished ones) and the aggregate; save them locally."""
    res = ace_report_print(run_id)
    if export_proof:
        seed_dir = f"seed_{seed}" if seed else max(
            (k for k, d in res["seeds"].items() if d["evolution_proof"]),
            key=lambda k: json.loads(res["seeds"][k]["evolution_proof"]).get("best_dev_accuracy") or 0, default="")
        if seed_dir:
            _export_proof(run_id, seed_dir)


@app.local_entrypoint()
def ace_get(run_id: str, include_cache: bool = False):
    """Download every trace of a run from the volume to runs/evoace/<run_id>/ (gen_cache.jsonl only with --include-cache)."""
    from modal.volume import FileEntryType

    prefix = f"evoace/{run_id}"
    n = 0
    for entry in runs.listdir(prefix, recursive=True):
        if entry.type != FileEntryType.FILE:
            continue
        rel = entry.path.lstrip("/")
        if not include_cache and rel.endswith("gen_cache.jsonl"):
            continue
        dest = Path("runs") / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as f:
            for chunk in runs.read_file(rel):
                f.write(chunk)
        n += 1
    print(f"Downloaded {n} files to {LOCAL_ROOT / run_id}")


@app.local_entrypoint()
def ace_eval(run_id: str, seed: int = 42, split: str = "test", checkpoint: str = "best", limit: int = 0):
    """dev: EA/PA with the paired empty-playbook control. test: test_predictions.json + submission.csv."""
    res = evaluate_split.remote(run_id, seed, split, checkpoint, limit)
    local = _save_local(run_id, f"seed_{seed}", res["files"])
    for name in res["files"]:
        print(f"Saved {local / name}")
    if split == "dev":
        d = json.loads(next(v for k, v in res["files"].items() if k.startswith("dev_eval")))
        print(f"dev EA {d.get('ea')}  PA {d.get('pa')}  control EA {d.get('control_ea')}  "
              f"McNemar {d.get('mcnemar_vs_control')}")
