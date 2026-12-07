import json
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import modal
from scripts.common import (
    ARTIFACTS_MOUNT,
    DYNAMO_IMAGE,
    SERVED_MODEL_NAME,
    WEIGHTS_DIR,
    WEIGHTS_MOUNT,
    artifacts_vol,
    weights_vol,
)

app = modal.App("b300-exp2-stepB-dynamo-nsys")

def _post_completion(prompt: str, max_tokens: int):
    req = urllib.request.Request(
        "http://127.0.0.1:8000/v1/completions",
        data=json.dumps({
            "model": SERVED_MODEL_NAME,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "min_tokens": max_tokens,
            "ignore_eos": True,
            "temperature": 0.0,
        }).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        assert r.status == 200, f"HTTP {r.status}"
        return json.loads(r.read().decode("utf-8"))

@app.function(
    image=DYNAMO_IMAGE,
    gpu="B300",
    cpu=8.0,
    memory=65536,
    timeout=1200,          # 20-min hard kill switch
    scaledown_window=5,
    max_containers=1,
    volumes={WEIGHTS_MOUNT: weights_vol, ARTIFACTS_MOUNT: artifacts_vol},
)
def run_exp2_stepB_nsys():
    from transformers import AutoTokenizer

    caps_path = Path(ARTIFACTS_MOUNT) / "exp2_stepA_smoke" / "profiler_capabilities.json"
    assert caps_path.is_file(), "Run Phase 5 (03_b300_profiler_smoke.py) first!"
    caps = json.loads(caps_path.read_text())

    out_dir = Path(ARTIFACTS_MOUNT) / "exp2_stepB_dynamo_nsys"
    out_dir.mkdir(parents=True, exist_ok=True)
    os.makedirs("/tmp/dynamo_kv", exist_ok=True)

    nsys_base = str(out_dir / "dynamo_deepseek_v4_8k_timeline")
    kineto_path = str(out_dir / "dynamo_kineto_trace.json")

    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            # Iterations 0..4 = warmup (excluded); 5..24 = 4 prefill + 16 decode steps captured cleanly
            "TLLM_PROFILE_START_STOP": "5-24",
            "TLLM_LLMAPI_ENABLE_NVTX": "1",
            "TLLM_PROFILE_RECORD_GC": "1",
            "TLLM_TORCH_PROFILE_TRACE": kineto_path,
            "TRTLLM_HEURISTIC_NMIN": "1024",
        }
    )

    fe_cmd = ["python3", "-m", "dynamo.frontend", "--http-port", "8000", "--discovery-backend", "file"]
    nsys_wk_cmd = [
        "nsys", "profile",
        "-o", nsys_base,
        "-f", "true",
        "-t", "cuda,nvtx,osrt,python-gil",
        "-c", "cudaProfilerApi",
        "--capture-range-end", "stop",
        "--cuda-graph-trace", "node",
        "--trace-fork-before-exec=true",
    ]
    if caps.get("nsys_gpu_metrics_ok"):
        nsys_wk_cmd += ["--gpu-metrics-device=all"]
    nsys_wk_cmd += [
        "python3", "-m", "dynamo.trtllm",
        "--model-path", WEIGHTS_DIR,
        "--served-model-name", SERVED_MODEL_NAME,
        "--extra-engine-args", "/app/configs/exp1_block128_topk512_gvr.yaml",
        "--discovery-backend", "file",
    ]

    fe_fh = open(out_dir / "frontend.log", "w", buffering=1)
    wk_fh = open(out_dir / "trtllm_nsys.log", "w", buffering=1)
    dmon_fh = open(out_dir / "nvidia_smi_dmon.log", "w", buffering=1)
    p_fe = p_nsys = dmon = None

    try:
        print("Launching Dynamo Frontend + nsys-wrapped dynamo.trtllm...")
        p_fe = subprocess.Popen(fe_cmd, env=env, stdout=fe_fh, stderr=subprocess.STDOUT)
        time.sleep(3)
        p_nsys = subprocess.Popen(nsys_wk_cmd, env=env, stdout=wk_fh, stderr=subprocess.STDOUT)

        # Wait for /v1/models readiness
        t0 = time.time()
        ready = False
        while time.time() - t0 < 480:
            if p_nsys.poll() is not None:
                raise RuntimeError(f"nsys-wrapped worker exited early ({p_nsys.returncode}).\n{(out_dir / 'trtllm_nsys.log').read_text()[-3000:]}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                    if r.status == 200 and SERVED_MODEL_NAME in r.read().decode("utf-8", errors="ignore"):
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(5)
        assert ready, "Dynamo + TRT-LLM under nsys timed out during startup!"

        # Build exact 8K-token prompt locally (offline)
        tok = AutoTokenizer.from_pretrained(WEIGHTS_DIR, trust_remote_code=True, local_files_only=True)
        prompt_8k = tok.decode([1000 + (i % 4000) for i in range(8192)], skip_special_tokens=True)

        dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "pucvmt", "-d", "1"], stdout=dmon_fh)

        # Warmup: 1 request generating 5 tokens -> burns iterations 0..4 (excluded from trace)
        print("Warmup (iterations 0..4, excluded from nsys)...")
        _post_completion("Warmup sentence for CUDA graph init.", 5)

        # Profiled window (iterations 5..24): 4 pure prefill steps + 16 decode steps at 8K context
        print("Capturing 4 pure prefill steps (ISL=8K, OSL=1)...")
        for i in range(4):
            _post_completion(f"[Req {i}] " + prompt_8k, 1)

        print("Capturing 16 decode steps (ISL=8K, OSL=16)...")
        _post_completion("[Decode] " + prompt_8k, 16)
        time.sleep(2)

    finally:
        if dmon and dmon.poll() is None:
            dmon.terminate()
        if p_fe and p_fe.poll() is None:
            p_fe.send_signal(signal.SIGTERM)
        # Gracefully stop nsys with SIGINT so .nsys-rep finalizes cleanly without corruption
        if p_nsys and p_nsys.poll() is None:
            p_nsys.send_signal(signal.SIGINT)
            try:
                p_nsys.wait(timeout=90)
            except subprocess.TimeoutExpired:
                p_nsys.terminate()
                p_nsys.wait(timeout=30)
        fe_fh.close()
        wk_fh.close()
        dmon_fh.close()

    nsys_rep = f"{nsys_base}.nsys-rep"
    assert Path(nsys_rep).is_file(), f"nsys failed to produce {nsys_rep}!"

    for rep in ("cuda_gpu_kern_sum", "cuda_api_sum", "cuda_gpu_mem_time_sum", "nvtx_sum"):
        res = subprocess.run(
            ["nsys", "stats", "--report", rep, "--format", "csv", nsys_rep],
            capture_output=True, text=True, check=False,
        )
        (out_dir / f"{rep}.csv").write_text(res.stdout)

    an = subprocess.run(["nsys", "analyze", "-r", "all", nsys_rep], capture_output=True, text=True, check=False)
    (out_dir / "nsys_analyze.txt").write_text(an.stdout + "\n" + an.stderr)

    kern_lines = [ln for ln in (out_dir / "cuda_gpu_kern_sum.csv").read_text().splitlines() if ln.strip()]
    assert len(kern_lines) >= 3, "cuda_gpu_kern_sum.csv has < 3 lines — GPU kernels were NOT captured!"
    print(f"Exp 2 Step B VERIFIED: captured {len(kern_lines) - 1} distinct GPU kernels from live Dynamo + TRT-LLM.")

    mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print("Post-unload GPU HBM:", mem.stdout.strip())
    artifacts_vol.commit()

@app.local_entrypoint()
def main():
    run_exp2_stepB_nsys.remote()
