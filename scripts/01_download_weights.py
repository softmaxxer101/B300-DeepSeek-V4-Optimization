import os
import time
from pathlib import Path
import modal

app = modal.App("deepseek-v4-nvfp4-cpu-downloader")

download_image = (
    modal.Image.debian_slim(python_version="3.12")
    .pip_install("huggingface-hub>=0.30.0", "hf-transfer>=0.1.9")
    .env({"HF_HUB_ENABLE_HF_TRANSFER": "1"})
)

weights_vol = modal.Volume.from_name("deepseek-v4-nvfp4-weights", create_if_missing=True)
_secrets = [modal.Secret.from_dict({"HF_TOKEN": os.environ["HF_TOKEN"]})] if os.environ.get("HF_TOKEN") else []

@app.function(
    image=download_image,
    cpu=4.0,
    memory=16384,          # 16 GiB RAM, ZERO GPU ($0.0053/min)
    timeout=2400,          # 40-min hard kill switch
    scaledown_window=5,
    max_containers=1,
    secrets=_secrets,
    volumes={"/weights": weights_vol},
)
def download_model():
    from huggingface_hub import snapshot_download

    target_dir = Path("/weights/DeepSeek-V4-Flash-NVFP4")
    target_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print("Downloading nvidia/DeepSeek-V4-Flash-NVFP4 (~157 GB) on CPU-only container ($0.00 GPU)...")
    snapshot_download(
        repo_id="nvidia/DeepSeek-V4-Flash-NVFP4",
        local_dir=str(target_dir),
        token=os.environ.get("HF_TOKEN") or None,
        max_workers=8,
    )

    assert (target_dir / "config.json").is_file(), "Missing config.json!"
    assert (target_dir / "hf_quant_config.json").is_file(), "Missing hf_quant_config.json!"
    shards = list(target_dir.glob("*.safetensors"))
    total_gib = sum(f.stat().st_size for f in target_dir.rglob("*") if f.is_file()) / (1024**3)
    print(f"Verified {len(shards)} safetensors shards, total size = {total_gib:.2f} GiB.")
    assert len(shards) >= 40 and total_gib > 120.0, f"Incomplete download ({len(shards)} shards, {total_gib:.2f} GiB)!"

    weights_vol.commit()
    mins = (time.time() - t0) / 60.0
    print(f"COMMITTED in {mins:.2f} min. Est. CPU cost: ${mins * 0.0053:.3f} ($0.00 GPU).")

@app.local_entrypoint()
def main():
    download_model.remote()
