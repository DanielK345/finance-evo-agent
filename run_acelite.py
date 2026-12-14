"""
ACE-lite on Modal. Runs live on the `evoagent-runs` volume under /runs/acelite/<run_id>
and commit after every batch, so a stopped container resumes with the same command.

    modal run run_acelite.py::check                          # CPU, fake model and reflector
    modal run run_acelite.py::compare --run-id gen_v1        # generator settings on dev, no playbook
    modal run run_acelite.py::train --run-id lite_smoke --config configs/acelite_smoke.yaml
    modal run --detach run_acelite.py::train --run-id lite_v1
    modal run run_acelite.py::evaluate --run-id lite_v1 --split test   # submission.csv
    modal run run_acelite.py::get --run-id lite_v1           # download every trace to runs/acelite/

DEEPSEEK_API_KEY comes from .env at the repo root; only the key is sent to Modal,
as an ephemeral secret. Knobs: EVOACE_GPU (A10G), EVOACE_MAX_HOURS (4).
"""

import json
import os
from pathlib import Path

import modal

if modal.is_local():
    import sys as _sys

    for _stream in (_sys.stdout, _sys.stderr):
        try:
            _stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    _sys.path.insert(0, str(Path(__file__).resolve().parent))
    from src.acelite.__main__ import load_dotenv

    load_dotenv()

GPU = os.environ.get("EVOACE_GPU", "A10G")
MAX_HOURS = float(os.environ.get("EVOACE_MAX_HOURS", "4"))
REMOTE_ROOT = "/runs/acelite"

app = modal.App("acelite")
image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.13")
    .dockerfile_commands("ENTRYPOINT []")
    .run_commands(
        "ln -sf /usr/bin/python3 /usr/bin/python",
        "pip3 install 'pyyaml>=6.0'",
        "python3 -c \"import pathlib; p = pathlib.Path('/usr/local/lib/python3.12/dist-packages/torchao/quantization/quant_api.py'); content = p.read_text(encoding='utf-8'); content = content.replace('\\\\.', '\\\\\\\\.'); p.write_text(content, encoding='utf-8')\"",
    )
    .env({"HF_HOME": "/hf-cache", "TOKENIZERS_PARALLELISM": "false", "PYTHONIOENCODING": "utf-8"})
    .add_local_dir("src", remote_path="/app/src", ignore=["__pycache__"])
    .add_local_dir("configs", remote_path="/app/configs")
    .add_local_dir("data", remote_path="/app/data")
)
if Path("finqa").is_dir():                       # English FinQA (train/dev/test with gold), for benchmarks
    image = image.add_local_dir("finqa", remote_path="/app/finqa")
runs = modal.Volume.from_name("evoagent-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("evoace-hf-cache", create_if_missing=True)
# The list of secrets must be the same on both sides: the key secret is always attached.
secrets = [
    modal.Secret.from_name("huggingface"),
    modal.Secret.from_dict({"DEEPSEEK_API_KEY": os.environ["DEEPSEEK_API_KEY"]}
                           if modal.is_local() and os.environ.get("DEEPSEEK_API_KEY") else {}),
]
VOLUMES = {"/runs": runs, "/hf-cache": hf_cache}


def _enter() -> None:
    import sys

    os.chdir("/app")
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")


def _train(run_id: str, config: str, overrides: str) -> str:
    _enter()
    from src.acelite.config import load_config, parse_overrides
    from src.acelite.train import train_run

    cfg = load_config(config, parse_overrides(overrides.split(";")))
    out = f"{REMOTE_ROOT}/{run_id}"
    try:
        train_run(cfg, out, commit=runs.commit)
    finally:
        runs.commit()
        if cfg.model.backend == "sglang":
            try:
                hf_cache.commit()
            except Exception as exc:
                print(f"hf-cache commit skipped: {exc}")
    return Path(out, "report.md").read_text(encoding="utf-8")


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=int(MAX_HOURS * 3600), secrets=secrets,
              volumes=VOLUMES)
def train_remote(run_id: str, config: str, overrides: str) -> str:
    return _train(run_id, config, overrides)


@app.function(image=image, cpu=4, memory=8192, timeout=1800, volumes={"/runs": runs})
def check_remote() -> str:
    return _train("check", "configs/acelite_fake.yaml", "")


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=7200, secrets=secrets, volumes=VOLUMES)
def evaluate_remote(run_id: str, split: str, limit: int, empty: bool) -> dict:
    _enter()
    from src.acelite.evaluate import evaluate_run

    run = Path(REMOTE_ROOT, run_id)
    result = evaluate_run(str(run), split, limit, empty, commit=runs.commit)
    if split == "test":
        result["submission.csv"] = (run / "submission.csv").read_text(encoding="utf-8")
    return result


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=int(MAX_HOURS * 3600), secrets=secrets,
              volumes=VOLUMES)
def compare_remote(run_id: str, config: str, limit: int) -> str:
    _enter()
    from src.acelite.compare import compare_run

    try:
        return compare_run(config, f"{REMOTE_ROOT}/{run_id}", commit=runs.commit, limit=limit)
    finally:
        runs.commit()


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=int(MAX_HOURS * 3600), secrets=secrets,
              volumes=VOLUMES)
def sft_eval_remote(run_id: str, limit: int) -> str:
    _enter()
    from huggingface_hub import snapshot_download

    from src.acelite.model import SGLangModel
    from src.acelite.sft_eval import ADAPTER_REPO, BASE_MODEL, run_sft_eval

    adapter = snapshot_download(ADAPTER_REPO, allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
    model = SGLangModel(BASE_MODEL, 0.7, 8192, loras={"sft": adapter})
    try:
        return run_sft_eval(f"{REMOTE_ROOT}/{run_id}", model, limit, commit=runs.commit)
    finally:
        runs.commit()
        try:
            hf_cache.commit()
        except Exception as exc:
            print(f"hf-cache commit skipped: {exc}")


def _save(run_id: str, name: str, text: str) -> None:
    path = Path("runs", "acelite", run_id, name)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")
    print(f"Saved {path}")


@app.local_entrypoint()
def check():
    """Wiring check on CPU with the fake model."""
    try:
        runs.remove_file("acelite/check", recursive=True)
    except Exception:
        pass
    _save("check", "report.md", check_remote.remote())


@app.local_entrypoint()
def train(run_id: str, config: str = "configs/acelite.yaml", overrides: str = ""):
    """--overrides "train.questions=200;generator.reasoning=think". The same run id resumes."""
    from src.acelite.config import load_config, parse_overrides

    cfg = load_config(config, parse_overrides(overrides.split(";")))
    if cfg.reflector.backend == "deepseek" and not os.environ.get("DEEPSEEK_API_KEY"):
        raise RuntimeError("DEEPSEEK_API_KEY is missing: put it in .env at the repo root.")
    _save(run_id, "report.md", train_remote.remote(run_id, config, overrides))


@app.local_entrypoint()
def evaluate(run_id: str, split: str = "test", limit: int = 0, empty: bool = False):
    result = evaluate_remote.remote(run_id, split, limit, empty)
    csv_text = result.pop("submission.csv", None)
    if csv_text:
        _save(run_id, "submission.csv", csv_text)
    print(json.dumps(result, ensure_ascii=False, indent=2))


@app.local_entrypoint()
def compare(run_id: str, config: str = "configs/compare_generator.yaml", limit: int = 0):
    """Generator settings on dev with no playbook."""
    _save(run_id, "report.md", compare_remote.remote(run_id, config, limit))


@app.function(image=image, gpu=GPU, cpu=4, memory=32768, timeout=int(MAX_HOURS * 3600), secrets=secrets,
              volumes=VOLUMES)
def sft_bench_remote(run_id: str, samples: int, limit: int) -> str:
    _enter()
    from huggingface_hub import snapshot_download

    from src.acelite.model import SGLangModel
    from src.acelite.sft_eval import ADAPTER_REPO, BASE_MODEL, run_sft_bench

    adapter = snapshot_download(ADAPTER_REPO, allow_patterns=["adapter_config.json", "adapter_model.safetensors"])
    model = SGLangModel(BASE_MODEL, 0.7, 8192, loras={"sft": adapter})
    try:
        return run_sft_bench(f"{REMOTE_ROOT}/{run_id}", model, samples=samples, limit=limit, commit=runs.commit,
                             data_root=Path("/app"))
    finally:
        runs.commit()


@app.local_entrypoint()
def sft_bench(run_id: str = "sft_bench", samples: int = 5, limit: int = 0):
    """checkpoint-80 with repair and self-consistency on ViNumQA dev and FinQA dev (oracle, full) and test."""
    _save(run_id, "report.md", sft_bench_remote.remote(run_id, samples, limit))


@app.local_entrypoint()
def sft_eval(run_id: str = "sft_eval", limit: int = 0):
    """The FinQA SFT LoRA (src/acelite/sft_eval.py) on ViNumQA dev: base, sft, sft + repair."""
    _save(run_id, "report.md", sft_eval_remote.remote(run_id, limit))


@app.local_entrypoint()
def get(run_id: str, include_cache: bool = False):
    """Download a run from the volume to runs/acelite/<run_id>/."""
    from modal.volume import FileEntryType

    n = 0
    for entry in runs.listdir(f"acelite/{run_id}", recursive=True):
        rel = entry.path.lstrip("/")
        if entry.type != FileEntryType.FILE or (rel.endswith("gen_cache.jsonl") and not include_cache):
            continue
        dest = Path("runs") / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        with open(dest, "wb") as fh:
            for chunk in runs.read_file(rel):
                fh.write(chunk)
        n += 1
    print(f"Downloaded {n} files to runs/acelite/{run_id}")
