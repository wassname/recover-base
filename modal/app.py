"""Run an OLMo 3 7B base-recovery script on a Modal GPU with outputs and HF cache on a Volume.

    modal volume put recover-base outputs/olmo/data-dedup40m /outputs/olmo/data-dedup40m
    modal run --detach modal/app.py --h200 --cmd "python -u scripts/olmo/run_scout.py ..."
"""
import os
import subprocess
import threading
from pathlib import Path

import modal

image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("torch==2.8.0", index_url="https://download.pytorch.org/whl/cu128")
    .pip_install("transformers==4.57.1", "peft==0.17.1", "numpy==2.5.5", "pyarrow==25.0.1",
                 "tokenizers==0.22.2", "safetensors==0.8.0", "huggingface-hub==0.36.2")
    .add_local_dir(Path(__file__).parent.parent/"scripts", "/work/scripts", copy=False)
)
app = modal.App("recover-base", image=image)
cache = modal.Volume.from_name("recover-base", create_if_missing=True)
MODELS = {"Qwen/Qwen3-4B": "1cfa9a7208912126459214e8b04321603b3df60c",
          "Qwen/Qwen3-4B-Base": "906bfd4b4dc7f14ee4320094d8b41684abff8539",
          "allenai/Olmo-3-1025-7B": "a81bae42db3975be1671e27b9c9a56da1a9f980f",
          "allenai/Olmo-3-7B-Instruct": "6e5971d9eba42665f5bd5a0fcf047f299ce1dccc"}
OLMO_STAGES = ["373bad25002f1624757a73235c5ca844c6375c25", "c3c800dc900f3fecc112e8cd6b2a13edabc096e1"]  # Olmo-3-1025-7B ends of stage 1 and 2


def _run(cmd: str) -> int:
    os.environ.update(HF_HOME="/cache/hf", TOKENIZERS_PARALLELISM="false", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
    from huggingface_hub import snapshot_download
    for repo, rev in [*MODELS.items(), *[("allenai/Olmo-3-1025-7B", r) for r in OLMO_STAGES]]:
        snapshot_download(repo, revision=rev)
    Path("/cache/outputs").mkdir(exist_ok=True)
    if not Path("/work/outputs").exists():
        os.symlink("/cache/outputs", "/work/outputs")
    subprocess.run("nvidia-smi --query-gpu=name --format=csv,noheader", shell=True, check=True)
    done = threading.Event()
    def commit_every_10_min():
        while not done.wait(600):
            cache.commit()
    threading.Thread(target=commit_every_10_min, daemon=True).start()
    try:
        return subprocess.run(cmd, shell=True, cwd="/work", env={**os.environ, "HF_HUB_OFFLINE": "1"}).returncode
    finally:
        done.set(); cache.commit()


@app.function(gpu=["H100", "A100-80GB"], volumes={"/cache": cache}, timeout=10*60*60)
def run(cmd: str) -> int:
    return _run(cmd)


@app.function(gpu="H100", volumes={"/cache": cache}, timeout=10*60*60, memory=81920)
def run_bigmem(cmd: str) -> int:  # ~80 GB RAM, e.g. K-FAC eigenvectors held on CPU
    return _run(cmd)


@app.function(gpu="H200", volumes={"/cache": cache}, timeout=10*60*60, memory=98304)
def run_h200(cmd: str) -> int:  # 141 GB GPU for full fine-tuning; checkpoints on local disk (CKPT_ROOT), not the Volume
    os.environ["CKPT_ROOT"] = "/tmp/ckpt"
    return _run(cmd)


@app.local_entrypoint()
def main(cmd: str, bigmem: bool = False, h200: bool = False, timeout_seconds: int = 0):
    runner = run_h200 if h200 else run_bigmem if bigmem else run
    if timeout_seconds: runner = runner.with_options(timeout=timeout_seconds, retries=0)
    code = runner.remote(cmd)
    print("exit code", code)
    assert code == 0
