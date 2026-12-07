import modal

MODEL_ID = "nvidia/DeepSeek-V4-Flash-NVFP4"
SERVED_MODEL_NAME = "DeepSeek-V4-Flash-NVFP4"
WEIGHTS_MOUNT = "/weights"
WEIGHTS_DIR = "/weights/DeepSeek-V4-Flash-NVFP4"
ARTIFACTS_MOUNT = "/artifacts"

weights_vol = modal.Volume.from_name("deepseek-v4-nvfp4-weights", create_if_missing=True)
artifacts_vol = modal.Volume.from_name("b300-exp-artifacts", create_if_missing=True)

NSIGHT_SETUP_CMD = (
    "bash -ec '"
    'for t in nsys ncu; do '
    '  if ! command -v "$t" >/dev/null 2>&1; then '
    '    F=$(find /opt/nvidia /usr/local/cuda* -maxdepth 5 -type f -name "$t" 2>/dev/null | head -n 1 || true); '
    '    [ -n "$F" ] && ln -sf "$F" "/usr/local/bin/$t"; '
    '  fi; '
    'done; '
    'if ! command -v nsys >/dev/null 2>&1 || ! command -v ncu >/dev/null 2>&1; then '
    '  export DEBIAN_FRONTEND=noninteractive; '
    '  apt-get update -qq; '
    '  if ! command -v nsys >/dev/null 2>&1; then '
    '    NP=$(apt-cache pkgnames nsight-systems-cli 2>/dev/null | sort -V | tail -n 1 || true); '
    '    apt-get install -y -qq --no-install-recommends "${NP:-nsight-systems-cli}" || true; '
    '  fi; '
    '  if ! command -v ncu >/dev/null 2>&1; then '
    '    CP=$(apt-cache pkgnames nsight-compute-20 2>/dev/null | sort -V | tail -n 1 || true); '
    '    apt-get install -y -qq --no-install-recommends "${CP:-nsight-compute}" || true; '
    '  fi; '
    '  rm -rf /var/lib/apt/lists/*; '
    '  for t in nsys ncu; do '
    '    if ! command -v "$t" >/dev/null 2>&1; then '
    '      F=$(find /opt/nvidia /usr/local/cuda* -maxdepth 5 -type f -name "$t" 2>/dev/null | head -n 1 || true); '
    '      [ -n "$F" ] && ln -sf "$F" "/usr/local/bin/$t"; '
    '    fi; '
    '  done; '
    'fi; '
    'nsys --version; '
    'ncu --version'
    "'"
)

DYNAMO_IMAGE = (
    modal.Image.from_registry("nvcr.io/nvidia/ai-dynamo/tensorrtllm-runtime:1.7.0")
    .entrypoint([])
    .env(
        {
            "HF_HUB_ENABLE_HF_TRANSFER": "1",
            "TOKENIZERS_PARALLELISM": "false",
            "DYN_FILE_KV": "/tmp/dynamo_kv",
        }
    )
    .run_commands(
        "python3 -c 'import importlib.metadata; print(\"TRT-LLM:\", importlib.metadata.version(\"tensorrt-llm\"))'",
        "pip install --no-cache-dir --upgrade aiperf matplotlib plotly pandas pyyaml",
        "aiperf --version && aiperf plot --help >/dev/null",
        "bash -ec 'export DEBIAN_FRONTEND=noninteractive; apt-get update -qq && apt-get install -y -qq --no-install-recommends libnss3 libatk1.0-0 libatk-bridge2.0-0 libcups2 libdrm2 libxkbcommon0 libxcomposite1 libxdamage1 libxfixes3 libxrandr2 libgbm1 libpango-1.0-0 libcairo2 fonts-liberation && (apt-get install -y -qq --no-install-recommends libasound2t64 || apt-get install -y -qq --no-install-recommends libasound2) && rm -rf /var/lib/apt/lists/* && plotly_get_chrome -y'",
        NSIGHT_SETUP_CMD,
    )
    .add_local_dir("configs", remote_path="/app/configs")
    .add_local_python_source("scripts")
)
