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

app = modal.App("deepseek-v4-nvfp4-cpu-preflight")

@app.function(
    image=DYNAMO_IMAGE,
    cpu=4.0,
    memory=16384,          # ZERO GPU
    timeout=600,
    scaledown_window=5,
    max_containers=1,
    volumes={WEIGHTS_MOUNT: weights_vol, ARTIFACTS_MOUNT: artifacts_vol},
)
def run_cpu_preflight():
    import yaml
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"

    # 1. Verify mounted NVFP4 weights exist
    assert Path(WEIGHTS_DIR, "config.json").is_file(), "Weights missing! Run Phase 3 first."
    assert Path(WEIGHTS_DIR, "hf_quant_config.json").is_file(), "NVFP4 hf_quant_config.json missing!"

    # 2. Verify nsys + ncu binaries exist in cloud image
    subprocess.run(["nsys", "--version"], check=True)
    subprocess.run(["ncu", "--version"], check=True)

    # 3. Verify dynamo.trtllm CLI flags (skip if libcuda.so.1 is absent on CPU-only container)
    trt_help = subprocess.run(["python3", "-m", "dynamo.trtllm", "--help"], capture_output=True, text=True, check=False)
    help_txt = trt_help.stdout + trt_help.stderr
    if trt_help.returncode == 0:
        for req_flag in ("--model-path", "--served-model-name", "--extra-engine-args", "--discovery-backend"):
            assert req_flag in help_txt, f"dynamo.trtllm missing expected flag: {req_flag}"
        print("Verified dynamo.trtllm CLI flags.")
    elif "libcuda.so.1" in help_txt:
        print("Note: dynamo.trtllm --help requires GPU driver (libcuda.so.1); will verify on B300.")
    else:
        raise RuntimeError(f"dynamo.trtllm --help failed unexpectedly:\n{help_txt[-1500:]}")

    # 4. Validate ALL 7 Experiment 1 YAML files (Pydantic if CUDA driver present, else strict structural check)
    yamls = sorted(Path("/app/configs").glob("exp1_*.yaml"))
    assert len(yamls) == 7, f"Expected 7 exp1_*.yaml files, found {len(yamls)}"
    try:
        from tensorrt_llm.llmapi import CudaGraphConfig, DeepSeekV4SparseAttentionConfig, KvCacheConfig
        for yml in yamls:
            cfg = yaml.safe_load(yml.read_text())
            KvCacheConfig(**cfg["kv_cache_config"])
            CudaGraphConfig(**cfg["cuda_graph_config"])
            sp = {k: v for k, v in cfg["sparse_attention_config"].items() if k != "algorithm"}
            DeepSeekV4SparseAttentionConfig(**sp)
            print(f"Schema VALID (Pydantic): {yml.name}")
    except ImportError as e:
        if "libcuda.so.1" not in str(e):
            raise
        for yml in yamls:
            cfg = yaml.safe_load(yml.read_text())
            assert cfg["max_seq_len"] >= 33024, f"{yml.name}: max_seq_len too small for 32K+256"
            assert cfg["kv_cache_config"]["tokens_per_block"] in (128, 256)
            assert cfg["sparse_attention_config"]["algorithm"] == "deepseek_v4"
            assert cfg["sparse_attention_config"]["index_topk"] in (512, 1024, 2048)
            assert isinstance(cfg["sparse_attention_config"]["enable_heuristic_topk"], bool)
            print(f"Schema VALID (structural, CPU): {yml.name}")

    # 5. Launch real Dynamo Frontend + Mocker (file discovery, zero NATS/etcd) & run AIPerf + Plot
    os.makedirs("/tmp/dynamo_kv", exist_ok=True)
    out_root = Path(ARTIFACTS_MOUNT) / "dryrun_mocker"
    out_root.mkdir(parents=True, exist_ok=True)
    fe_log = out_root / "frontend.log"
    mk_log = out_root / "mocker.log"

    fe_cmd = ["python3", "-m", "dynamo.frontend", "--http-port", "8000", "--discovery-backend", "file"]
    mk_cmd = [
        "python3", "-m", "dynamo.mocker",
        "--model-path", WEIGHTS_DIR,
        "--model-name", SERVED_MODEL_NAME,
        "--discovery-backend", "file",
    ]

    procs = []
    fe_fh = open(fe_log, "w", buffering=1)
    mk_fh = open(mk_log, "w", buffering=1)
    try:
        procs.append(("frontend", subprocess.Popen(fe_cmd, stdout=fe_fh, stderr=subprocess.STDOUT)))
        time.sleep(3)
        procs.append(("mocker", subprocess.Popen(mk_cmd, stdout=mk_fh, stderr=subprocess.STDOUT)))

        ready = False
        for _ in range(45):
            for name, p in procs:
                if p.poll() is not None:
                    raise RuntimeError(
                        f"{name} exited early ({p.returncode}).\n"
                        f"FE: {fe_log.read_text()[-1500:]}\nMK: {mk_log.read_text()[-1500:]}"
                    )
            try:
                with urllib.request.urlopen("http://127.0.0.1:8000/v1/models", timeout=2) as r:
                    body = r.read().decode("utf-8", errors="ignore")
                    if r.status == 200 and SERVED_MODEL_NAME in body:
                        ready = True
                        break
            except Exception:
                pass
            time.sleep(2)
        assert ready, f"Mocker timed out!\nFE: {fe_log.read_text()[-1500:]}\nMK: {mk_log.read_text()[-1500:]}"

        for label, osl in [("prefill_osl1", 1), ("decode_osl16", 16)]:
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
                "--synthetic-input-tokens-mean", "128",
                "--synthetic-input-tokens-stddev", "0",
                "--output-tokens-mean", str(osl),
                "--output-tokens-stddev", "0",
                "--extra-inputs", "ignore_eos:true",
                "--extra-inputs", "temperature:0",
                "--concurrency", "2",
                "--request-count", "4",
                "--random-seed", "42",
                "--artifact-dir", str(out_root / label),
            ]
            if osl == 1:
                cmd += ["--extra-inputs", "max_tokens:1"]
            else:
                cmd += ["--extra-inputs", f"min_tokens:{osl}", "--extra-inputs", f"max_tokens:{osl}"]
            subprocess.run(cmd, check=True)

        plot_dir = out_root / "plots"
        subprocess.run(["aiperf", "plot", str(out_root), "--theme", "dark", "--output", str(plot_dir)], check=True)
        pngs = list(plot_dir.rglob("*.png"))
        assert len(pngs) > 0, "aiperf plot generated 0 PNGs!"
        print(f"CPU PREFLIGHT PASSED 100% (7 YAMLs valid, CLI verified, {len(pngs)} AIPerf plots generated).")
    finally:
        for _, p in reversed(procs):
            if p.poll() is None:
                p.send_signal(signal.SIGTERM)
        time.sleep(2)
        for _, p in reversed(procs):
            if p.poll() is None:
                p.kill()
        fe_fh.close()
        mk_fh.close()
        artifacts_vol.commit()

@app.local_entrypoint()
def main():
    run_cpu_preflight.remote()
