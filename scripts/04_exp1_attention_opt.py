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

app = modal.App("b300-exp1-attention-opt")

# Exact matrices matching Pic 1 with zero duplicated work:
PREFILL_FULL = [
    (2048, 1, 6), (2048, 4, 12),
    (8192, 1, 6), (8192, 4, 12),
    (16384, 1, 4), (16384, 4, 8),
    (32768, 1, 4), (32768, 4, 8),
]
DECODE_FULL = [
    (2048, 1, 4), (2048, 8, 16), (2048, 32, 32),
    (8192, 1, 4), (8192, 8, 16), (8192, 32, 32),
    (32768, 1, 4), (32768, 8, 16), (32768, 32, 32),
]
DECODE_TOPK = [
    (8192, 1, 4), (8192, 8, 16), (8192, 32, 32),
    (32768, 1, 4), (32768, 8, 16), (32768, 32, 32),
]

# Split into 3 budget-checkpointed stages (every config commits to Volume immediately after finishing)
STAGES = {
    "stage1": [
        # Exp 1B (block 128 vs 256) + Exp 1C (Full 2K/8K/16K/32K Prefill & 2K/8K/32K Decode) + Exp 1A Radix K=512
        ("block128_topk512_radix", "/app/configs/exp1_block128_topk512_radix.yaml", False, PREFILL_FULL, DECODE_FULL),
        ("block256_topk512_radix", "/app/configs/exp1_block256_topk512_radix.yaml", False, PREFILL_FULL, DECODE_FULL),
    ],
    "stage2": [
        # Exp 1A: GVR K=512 + Radix/GVR K=1024
        ("block128_topk512_gvr",   "/app/configs/exp1_block128_topk512_gvr.yaml",   True,  [], DECODE_FULL),
        ("block128_topk1024_radix","/app/configs/exp1_block128_topk1024_radix.yaml",False, [], DECODE_TOPK),
        ("block128_topk1024_gvr",  "/app/configs/exp1_block128_topk1024_gvr.yaml",  True,  [], DECODE_TOPK),
    ],
    "stage3": [
        # Exp 1A: Radix/GVR K=2048
        ("block128_topk2048_radix","/app/configs/exp1_block128_topk2048_radix.yaml",False, [], DECODE_TOPK),
        ("block128_topk2048_gvr",  "/app/configs/exp1_block128_topk2048_gvr.yaml",  True,  [], DECODE_TOPK),
    ],
}

def _wait_and_warmup(procs, fe_log: Path, wk_log: Path, max_wait_s: int = 420):
    t0 = time.time()
    while time.time() - t0 < max_wait_s:
        for name, p in procs:
            if p.poll() is not None:
                raise RuntimeError(
                    f"{name} crashed (exit {p.returncode}).\n"
                    f"--- FRONTEND ---\n{fe_log.read_text()[-1500:]}\n"
                    f"--- TRTLLM ---\n{wk_log.read_text()[-3000:]}"
                )
        try:
            with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=3) as r:
                body = r.read().decode("utf-8", errors="ignore")
                if r.status == 200 and SERVED_MODEL_NAME in body:
                    print(f"Dynamo + TRT-LLM ready in {time.time() - t0:.1f}s! Running completions warmup...")
                    req = urllib.request.Request(
                        "http://127.0.0.1:8000/v1/completions",
                        data=json.dumps({
                            "model": SERVED_MODEL_NAME,
                            "prompt": "Warmup:",
                            "max_tokens": 4,
                            "temperature": 0.0,
                        }).encode(),
                        headers={"Content-Type": "application/json"},
                    )
                    with urllib.request.urlopen(req, timeout=60) as wr:
                        assert wr.status == 200
                    return
        except Exception:
            pass
        time.sleep(5)
    raise TimeoutError("Server did not become ready within 420s")

def _run_single_config(cfg_name: str, yaml_path: str, is_gvr: bool, prefill_pts: list, decode_pts: list):
    out_root = Path(ARTIFACTS_MOUNT) / f"exp1_{cfg_name}"
    out_root.mkdir(parents=True, exist_ok=True)
    os.makedirs("/tmp/dynamo_kv", exist_ok=True)
    # Clear stale file-discovery state between configs inside the same container
    for f in Path("/tmp/dynamo_kv").glob("*"):
        if f.is_file():
            f.unlink()

    fe_log = out_root / "frontend.log"
    wk_log = out_root / "trtllm.log"

    env = os.environ.copy()
    env.update({"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"})
    if is_gvr:
        # Critical: 4x compressed 32K = 8192 < default 12288; lowering to 1024 forces GVR activation
        env["TRTLLM_HEURISTIC_NMIN"] = "1024"

    fe_cmd = ["python3", "-m", "dynamo.frontend", "--http-port", "8000", "--discovery-backend", "file"]
    wk_cmd = [
        "python3", "-m", "dynamo.trtllm",
        "--model-path", WEIGHTS_DIR,
        "--served-model-name", SERVED_MODEL_NAME,
        "--extra-engine-args", yaml_path,
        "--discovery-backend", "file",
    ]

    procs = []
    fe_fh = open(fe_log, "w", buffering=1)
    wk_fh = open(wk_log, "w", buffering=1)
    dmon_fh = open(out_root / "nvidia_smi_dmon.log", "w", buffering=1)
    dmon = None

    try:
        print(f"\n=== Booting Dynamo + TRT-LLM [{cfg_name}] (GVR={is_gvr}) ===")
        procs.append(("frontend", subprocess.Popen(fe_cmd, env=env, stdout=fe_fh, stderr=subprocess.STDOUT)))
        time.sleep(3)
        procs.append(("trtllm", subprocess.Popen(wk_cmd, env=env, stdout=wk_fh, stderr=subprocess.STDOUT)))

        _wait_and_warmup(procs, fe_log, wk_log)
        dmon = subprocess.Popen(["nvidia-smi", "dmon", "-s", "pucvmt", "-d", "1"], stdout=dmon_fh)

        def _bench(tag: str, isl: int, osl: int, conc: int, reqs: int):
            cmd = [
                "aiperf", "profile",
                "--model", SERVED_MODEL_NAME,
                "--tokenizer", WEIGHTS_DIR,
                "--tokenizer-trust-remote-code",
                "--url", "http://127.0.0.1:8000",
                "--endpoint-type", "completions",
                "--streaming",
                "--use-legacy-max-tokens",
                "--use-server-token-count",
                "--synthetic-input-tokens-mean", str(isl),
                "--synthetic-input-tokens-stddev", "0",
                "--output-tokens-mean", str(osl),
                "--output-tokens-stddev", "0",
                "--extra-inputs", "ignore_eos:true",
                "--extra-inputs", "temperature:0",
                "--concurrency", str(conc),
                "--request-count", str(reqs),
                "--random-seed", "42",
                "--artifact-dir", str(out_root / tag),
            ]
            if osl == 1:
                cmd += ["--extra-inputs", "max_tokens:1"]
            else:
                cmd += ["--extra-inputs", f"min_tokens:{osl}", "--extra-inputs", f"max_tokens:{osl}"]
            print(f"[{cfg_name}] {tag}: ISL={isl} OSL={osl} c={conc} n={reqs}")
            subprocess.run(cmd, env=env, check=True)

        for isl, conc, reqs in prefill_pts:
            _bench(f"prefill_isl{isl}_c{conc}", isl, 1, conc, reqs)

        for isl, conc, reqs in decode_pts:
            _bench(f"decode_isl{isl}_osl256_c{conc}", isl, 256, conc, reqs)

        subprocess.run(
            ["aiperf", "plot", str(out_root), "--theme", "dark", "--output", str(out_root / "plots")],
            env=env, check=True,
        )
        print(f"=== [{cfg_name}] COMPLETE ===")

    finally:
        if dmon and dmon.poll() is None:
            dmon.terminate()
        for _, p in reversed(procs):
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        deadline = time.time() + 20
        for _, p in reversed(procs):
            if p.poll() is None:
                try:
                    p.wait(timeout=max(1.0, deadline - time.time()))
                except subprocess.TimeoutExpired:
                    p.kill()
        time.sleep(3)
        mem = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, check=False,
        )
        print(f"[{cfg_name}] Post-unload GPU HBM: {mem.stdout.strip()}")
        fe_fh.close()
        wk_fh.close()
        dmon_fh.close()
        artifacts_vol.commit()

@app.function(
    image=DYNAMO_IMAGE,
    gpu="B300",
    cpu=8.0,
    memory=65536,          # 64 GiB RAM
    timeout=2100,          # 35-min hard kill switch
    scaledown_window=5,    # Immediate teardown after exit
    max_containers=1,
    volumes={WEIGHTS_MOUNT: weights_vol, ARTIFACTS_MOUNT: artifacts_vol},
)
def run_exp1_stage(stage: str):
    assert stage in STAGES, f"Unknown stage '{stage}'. Choose from {list(STAGES)}"
    for cfg_name, yaml_path, is_gvr, prefill_pts, decode_pts in STAGES[stage]:
        _run_single_config(cfg_name, yaml_path, is_gvr, prefill_pts, decode_pts)

@app.local_entrypoint()
def main(stage: str = "stage1"):
    run_exp1_stage.remote(stage)
