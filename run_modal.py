import modal

app = modal.App("evoagent-student")

image = (
    modal.Image.from_registry("lmsysorg/sglang:v0.5.13")
    .dockerfile_commands("ENTRYPOINT []")
    .run_commands(
        "ln -sf /usr/bin/python3 /usr/bin/python",
        "pip3 install 'datasets>=2.18.0' 'pydantic>=2.5.0' "
        "'sentence-transformers>=2.7.0' 'matplotlib>=3.8.0' 'scipy>=1.12.0' "
        "'huggingface-hub>=0.22.0'",
        "python3 -c \"import pathlib; p = pathlib.Path('/usr/local/lib/python3.12/dist-packages/torchao/quantization/quant_api.py'); content = p.read_text(encoding='utf-8'); content = content.replace('\\\\.', '\\\\\\\\.'); p.write_text(content, encoding='utf-8')\"",
    )
    .add_local_dir(
        ".",
        remote_path="/evoagent",
        ignore=[".venv", "runs", ".git", "__pycache__", ".pytest_cache", "*.pdf", "graders", "linux_venv*",
                ".env", ".env.*", "finqa", "kaggle"]        # secrets and local data stay out of the image
    )
)

volume = modal.Volume.from_name("evoagent-runs", create_if_missing=True)
hf_cache = modal.Volume.from_name("evoace-hf-cache", create_if_missing=True)

@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=16384,
    timeout=21600,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/runs": volume},
)
def run(seed_strategy: str = "baseline"):
    """Self-optimization: Qwen guides itself. seed_strategy="rsc" evolves Retrieve-Solve-Check in /runs/exp_rsc."""
    import os
    import subprocess
    import shutil
    rsc = seed_strategy == "rsc"
    out_dir = "/runs/exp_rsc" if rsc else "/runs/exp_self"
    model_name = "Qwen/Qwen3-4B-Instruct-2507" if rsc else "QuantTrio/Qwen3.5-4B-AWQ"
    shutil.rmtree(out_dir, ignore_errors=True)
    os.chdir("/evoagent")
    
    try:
        result = subprocess.run(
            [
                "python", "main.py",
                "--T", "5",
                "--dataset", "local_financial_qa",
                "--output-dir", out_dir,
                "--seed-strategy", seed_strategy,
                "--train-size", "200",
                "--dev-size", "240",
                "--model", model_name,
                "--gpu-memory-utilization", "0.7",
                "--progressive-reflections",
                "--use-curriculum",
                "--afo-mode", "best",
            ],
            check=False,
            capture_output=True,
            text=True,
        )
        
        if result.returncode != 0:
            print(f"ERROR: main.py failed with return code {result.returncode}")
            print(f"STDOUT:\n{result.stdout}")
            print(f"STDERR:\n{result.stderr}")
            raise RuntimeError(f"main.py execution failed with code {result.returncode}")
        else:
            print("main.py completed successfully")
            print(f"STDOUT:\n{result.stdout}")
            
    except Exception as e:
        print(f"ERROR during main.py execution: {e}")
        import traceback
        traceback.print_exc()
        raise
    
    # Generate evolution_proof.json
    import sys
    sys.path.insert(0, "/evoagent")
    from src.strategy.main import StrategyHistory
    from pathlib import Path
    import json
    
    history_path = Path(out_dir) / "history.jsonl"
    if history_path.exists():
        history = StrategyHistory(history_path)
        history.load()
        best_strategy = history.best_strategy()
        best_acc = best_strategy.metadata.dev_accuracy if best_strategy else 0.0
        
        proof_data = {
            "status": "success",
            "best_iteration": best_strategy.metadata.iteration if best_strategy else None,
            "best_dev_accuracy": best_acc,
            "baseline_accuracy": 0.42,
            "history": [
                {
                    "iteration": s.metadata.iteration,
                    "dev_accuracy": s.metadata.dev_accuracy
                }
                for s in history.strategies
            ]
        }
        proof_path = Path(out_dir) / "evolution_proof.json"
        with open(proof_path, "w", encoding="utf-8") as f:
            json.dump(proof_data, f, ensure_ascii=False, indent=2)
        print(f"Generated evolution proof in volume: {proof_path}")
    else:
        print("Error: history.jsonl not found. Cannot generate evolution proof.")
        
    volume.commit()

@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=16384,
    timeout=3600,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/runs": volume},
)
def run_test():
    """Fast test run of the self-evolution loop to verify correctness."""
    import os
    import subprocess
    import shutil
    shutil.rmtree("/runs/exp_test", ignore_errors=True)
    os.chdir("/evoagent")
    result = subprocess.run(
        [
            "python", "main.py",
            "--T", "5",
            "--dataset", "local_financial_qa",
            "--output-dir", "/runs/exp_test",
            "--train-size", "32",
            "--dev-size", "32",
            "--model", "QuantTrio/Qwen3.5-4B-AWQ",
            "--gpu-memory-utilization", "0.7",
            "--skip-analysis",
        ],
        check=False,
        capture_output=True,
        text=True,
    )
    print("run_test stdout:\n", result.stdout)
    print("run_test stderr:\n", result.stderr)
    if result.returncode != 0:
        print(f"run_test failed with return code {result.returncode}")
        raise RuntimeError("Modal run_test failed. See logs above.")
    volume.commit()


@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=32768,
    timeout=600,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/runs": volume},
)
def run_sandbox():
    """Run Stage 0: Sandbox zero-shot baseline."""
    import sys
    sys.path.insert(0, "/evoagent")
    from src.sandbox import run_sandbox_accuracy_check, get_model
    from pathlib import Path
    import json
    
    # 1. Evaluate baseline accuracy on 50 dev examples
    model = get_model("QuantTrio/Qwen3.5-4B-AWQ")
    eval_res = run_sandbox_accuracy_check(model, dev_size=50)
    
    result = {
        "status": "success",
        "baseline_accuracy": eval_res.get("accuracy", 0.0),
        "num_correct": eval_res.get("num_correct", 0),
        "num_examples": eval_res.get("num_examples", 0),
        "message": f"Sandbox ran successfully on Modal. Baseline Accuracy: {eval_res.get('accuracy', 0.0)*100:.2f}% ({eval_res.get('num_correct')}/{eval_res.get('num_examples')})",
        "samples": eval_res.get("samples", []),
    }
    
    # Save to persistent Modal volume
    try:
        proof_path = Path("/runs/sandbox_proof.json")
        with open(proof_path, "w", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
        print(f"Generated sandbox proof in volume: {proof_path}")
    except Exception as e:
        print(f"Error saving sandbox proof to volume: {e}")
        
    volume.commit()
    return result


@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=16384,
    timeout=1200,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/runs": volume},
)
def run_smoke():
    """Run the Stage 4 pre-flight smoke test."""
    import os
    import subprocess
    from pathlib import Path
    import json

    os.chdir("/evoagent")
    proc = subprocess.run(
        [
            "python", "main.py",
            "--smoke-test",
            "--dataset", "local_financial_qa",
            "--model", "QuantTrio/Qwen3.5-4B-AWQ",
            "--gpu-memory-utilization", "0.7",
        ],
        check=False,
        text=True,
        capture_output=True,
    )
    passed = proc.returncode == 0
    result = {
        "status": "success" if passed else "failed",
        "smoke_test_passed": passed,
        "returncode": proc.returncode,
        "message": "Modal smoke test passed." if passed else "Modal smoke test failed.",
        "stdout_tail": proc.stdout[-4000:],
        "stderr_tail": proc.stderr[-4000:],
    }
    proof_path = Path("/runs/smoke_proof.json")
    proof_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Generated smoke proof in volume: {proof_path}")
    volume.commit()
    return result


@app.local_entrypoint()
def main(seed_strategy: str = "baseline"):
    """Run the full evolution loop and wait for completion."""
    print("Starting evolution run on Modal...")
    try:
        run.remote(seed_strategy)
        print("Evolution run completed successfully!")
    except Exception as e:
        print(f"Error during evolution run: {e}")
        import traceback
        traceback.print_exc()
        raise


@app.local_entrypoint()
def test():
    """Run a quick test on Modal."""
    print("Starting test run on Modal...")
    run_test.remote()
    print("Test run completed!")


@app.local_entrypoint()
def sandbox():
    print("Running sandbox prediction on Modal...")
    result = run_sandbox.remote()
    
    import json
    with open("sandbox_proof.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("Successfully saved sandbox_proof.json locally!")


@app.local_entrypoint()
def get_proof():
    """Download the evolution proof and results from the Modal volume to your local directory."""
    import os
    import subprocess
    from pathlib import Path
    import shutil
    
    print("Downloading evolution results from Modal volume...")
    try:
        subprocess.run(["modal", "volume", "get", "evoagent-runs", "exp_self", "./runs", "--force"], check=True)
    except Exception as e:
        print(f"Error executing 'modal volume get': {e}")
        print("Please ensure modal CLI is authenticated and correct volume name is used.")
        return
        
    proof_src = Path("runs/exp_self/evolution_proof.json")
    if proof_src.exists():
        shutil.copy(proof_src, "evolution_proof.json")
        print("Successfully retrieved and saved local 'evolution_proof.json'!")
    else:
        print("Error: runs/exp_self/evolution_proof.json does not exist. Did you run 'modal run run_modal.py::main' successfully first?")


@app.local_entrypoint()
def smoke():
    print("Running Stage 4 smoke test on Modal...")
    result = run_smoke.remote()

    import json
    with open("smoke_proof.json", "w", encoding="utf-8") as f:
        json.dump(result, f, ensure_ascii=False, indent=2)
    print("Successfully saved smoke_proof.json locally!")

    if not result.get("smoke_test_passed"):
        raise RuntimeError(result.get("message", "Modal smoke test failed."))




@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=16384,
    timeout=3600,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/runs": volume},
)
def run_submit(strategy_volume_path: str, output_file: str = "/runs/submission.csv", limit: int = None,
               model: str = "", vote: bool = False):
    """Generate Kaggle test submission from a strategy."""
    import os
    import subprocess
    import sys
    from pathlib import Path

    # Normalize the path to be relative to /runs, handling various user inputs
    if strategy_volume_path.startswith("/runs/"):
        strategy_volume_path = strategy_volume_path[len("/runs/"):]
    elif strategy_volume_path.startswith("runs/"):
        strategy_volume_path = strategy_volume_path[len("runs/"):]
    strategy_path = f"/runs/{strategy_volume_path}"
    print(f"Checking for strategy file: {strategy_path}")
    strategy_file = Path(strategy_path)
    if not strategy_file.is_file():
        print(f"ERROR: Strategy file not found at '{strategy_path}'.")
        
        parent_dir = strategy_file.parent
        if parent_dir.exists():
            print(f"Contents of parent directory '{parent_dir}':")
            try:
                contents = list(parent_dir.iterdir())
                if contents:
                    for item in contents:
                        print(f"  - {item.name}")
                else:
                    print("  (empty)")
            except Exception as e:
                print(f"  Could not list contents: {e}")
        else:
            print(f"Parent directory '{parent_dir}' does not exist.")

        sys.exit(1)

    print("Strategy file found. Proceeding with submission script.")
    os.chdir("/evoagent")

    # Set environment to disable progress bars from libraries like datasets
    env = os.environ.copy()
    env["HF_DATASETS_DISABLE_PROGRESS_BARS"] = "1"

    cmd = [
        "python", "submit.py",
        "--strategy-path", strategy_path,
        "--output-file", output_file,
        "--gpu-memory-utilization", "0.7",
    ]
    if model:
        cmd.extend(["--model", model])
    if vote:
        cmd.append("--vote")
    if limit is not None:
        cmd.extend(["--limit", str(limit)])
    subprocess.run(
        cmd,
        check=True,
        env=env,
    )
    volume.commit()


@app.local_entrypoint()
def submit(strategy_path: str, output_file: str = "submission.csv", limit: int = None, model: str = "",
           vote: bool = False):
    import os
    import subprocess
    import shutil
    from pathlib import Path

    if not output_file.startswith("/"):
        remote_output = f"/runs/{output_file}"
    else:
        remote_output = output_file

    print(f"Generating test set predictions on Modal via strategy: {strategy_path}...")
    run_submit.remote(strategy_path, remote_output, limit, model, vote)

    # 1. Determine volume-relative path and local output path
    if remote_output.startswith("/runs/"):
        volume_rel_path = remote_output[len("/runs/"):]
    else:
        volume_rel_path = remote_output.lstrip("/")

    if output_file.startswith("/runs/"):
        local_output = Path(output_file).name
    else:
        local_output = output_file

    local_output_path = Path(local_output).resolve()
    local_dir = local_output_path.parent
    local_dir.mkdir(parents=True, exist_ok=True)

    temp_dir = Path("temp_download")
    temp_dir.mkdir(exist_ok=True)

    # Download CSV file
    print(f"Downloading submission CSV: {volume_rel_path} -> {local_output_path}")
    try:
        subprocess.run(["modal", "volume", "get", "evoagent-runs", volume_rel_path, str(temp_dir), "--force"], check=True)
        downloaded_file = temp_dir / Path(volume_rel_path).name
        if downloaded_file.exists():
            if local_output_path.exists():
                os.remove(local_output_path)
            shutil.move(str(downloaded_file), str(local_output_path))
            print(f"Successfully downloaded and saved local submission to '{local_output}'!")
        else:
            print(f"Warning: Could not find downloaded file at {downloaded_file}")
    except Exception as e:
        print(f"Error downloading submission file from volume: {e}")

    # Download details JSON file
    remote_path_obj = Path(remote_output)
    remote_debug_path = remote_path_obj.parent / f"{remote_path_obj.stem}_details.json"
    
    if str(remote_debug_path).startswith("/runs/"):
        volume_debug_rel_path = str(remote_debug_path)[len("/runs/"):]
    else:
        volume_debug_rel_path = str(remote_debug_path).lstrip("/")

    local_debug_path = local_dir / f"{local_output_path.stem}_details.json"
    print(f"Downloading debug details JSON: {volume_debug_rel_path} -> {local_debug_path}")
    try:
        subprocess.run(["modal", "volume", "get", "evoagent-runs", volume_debug_rel_path, str(temp_dir), "--force"], check=True)
        downloaded_debug = temp_dir / Path(volume_debug_rel_path).name
        if downloaded_debug.exists():
            if local_debug_path.exists():
                os.remove(local_debug_path)
            shutil.move(str(downloaded_debug), str(local_debug_path))
            print(f"Successfully downloaded and saved local debug details to '{local_debug_path}'!")
        else:
            print(f"Warning: Could not find downloaded debug file at {downloaded_debug}")
    except Exception as e:
        print(f"Error downloading debug file from volume: {e}")

    # Cleanup temp directory
    shutil.rmtree(temp_dir, ignore_errors=True)


@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=32768,
    timeout=3600,
    secrets=[modal.Secret.from_name("huggingface")],
    volumes={"/runs": volume, "/hf-cache": hf_cache},
)
def run_bench(run_id: str, model_name: str, limit: int = 0, arms: str = "") -> str:
    """EvoAgent seed strategy vs Retrieve-Solve-Check on dev (src/bench.py)."""
    import os
    import sys

    os.environ["HF_HOME"] = "/hf-cache"
    os.chdir("/evoagent")
    sys.path.insert(0, "/evoagent")
    from src.bench import ARMS, run_bench as bench_dev
    from src.model.main import QwenInference

    model = QwenInference(model_name_or_path=model_name, max_new_tokens=4096, temperature=0.0,
                          gpu_memory_utilization=0.7, max_model_len=16384)
    model.load()
    try:
        return bench_dev(f"/runs/evoagent_rsc/{run_id}", model, limit, arms=arms.split(",") if arms else ARMS,
                         commit=volume.commit)
    finally:
        volume.commit()
        try:
            hf_cache.commit()
        except Exception as exc:
            print(f"hf-cache commit skipped: {exc}")


@app.local_entrypoint()
def bench(run_id: str = "bench_v1", model: str = "Qwen/Qwen3-4B-Instruct-2507", limit: int = 0, arms: str = ""):
    from pathlib import Path

    report = run_bench.remote(run_id, model, limit, arms)
    path = Path("runs", "evoagent_rsc", run_id, "report.md")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(report, encoding="utf-8")
    print(f"Saved {path}")

