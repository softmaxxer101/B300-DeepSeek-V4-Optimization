import modal

MODEL_ID = "nvidia/DeepSeek-V4-Flash-NVFP4"
SERVED_MODEL_NAME = "DeepSeek-V4-Flash-NVFP4"
WEIGHTS_MOUNT = "/weights"
WEIGHTS_DIR = "/weights/DeepSeek-V4-Flash-NVFP4"
ARTIFACTS_MOUNT = "/artifacts"

weights_vol = modal.Volume.from_name("deepseek-v4-nvfp4-weights", create_if_missing=True)
artifacts_vol = modal.Volume.from_name("b300-exp-artifacts", create_if_missing=True)

NSIGHT_SETUP_CMD = r"""
set -e
for tool in nsys ncu; do
  if ! command -v "$tool" >/dev/null 2>&1; then
    FOUND=$(find /opt/nvidia /usr/local/cuda* -maxdepth 5 -type f -name "$tool" 2>/dev/null | head -n 1 || true)
    if [ -n "$FOUND" ]; then
      ln -sf "$FOUND" "/usr/local/bin/$tool"
    fi
  fi
done

if ! command -v nsys >/dev/null 2>&1 || ! command -v ncu >/dev/null 2>&1; then
  export DEBIAN_FRONTEND=noninteractive
  apt-get update -qq
  if ! command -v nsys >/dev/null 2>&1; then
    NSYS_PKG=$(apt-cache pkgnames nsight-systems-cli 2>/dev/null | sort -V | tail -n 1 || true)
    apt-get install -y -qq --no-install-recommends ${NSYS_PKG:-nsight-systems-cli} || true
  fi
  if ! command -v ncu >/dev/null 2>&1; then
    NCU_PKG=$(apt-cache pkgnames nsight-compute-20 2>/dev/null | sort -V | tail -n 1 || true)
    apt-get install -y -qq --no-install-recommends ${NCU_PKG:-nsight-compute} || true
  fi
  rm -rf /var/lib/apt/lists/*
  for tool in nsys ncu; do
    if ! command -v "$tool" >/dev/null 2>&1; then
      FOUND=$(find /opt/nvidia /usr/local/cuda* -maxdepth 5 -type f -name "$tool" 2>/dev/null | head -n 1 || true)
      if [ -n "$FOUND" ]; then
        ln -sf "$FOUND" "/usr/local/bin/$tool"
      fi
    fi
  done
fi

nsys --version
ncu --version
"""

DYNAMO_IMAGE = (
    modal.Image.from_registry("nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:1.7.0")
    .entrypoint([])  # Prevents NGC entrypoint wrapper interference on Modal
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "DYN_FILE_KV": "/tmp/dynamo_kv",
        }
    )
    .run_commands(
        "python3 -c 'import tensorrt_llm; print(\"TRT-LLM:\", tensorrt_llm.__version__)'",
        "pip install --no-cache-dir --upgrade aiperf matplotlib plotly pandas pyyaml",
        "aiperf --version && aiperf plot --help >/dev/null",
        NSIGHT_SETUP_CMD,
    )
    # Keep local mounts last so script tweaks never invalidate the NGC image cache
    .add_local_dir("configs", remote_path="/app/configs")
    .add_local_python_source("scripts")
)
