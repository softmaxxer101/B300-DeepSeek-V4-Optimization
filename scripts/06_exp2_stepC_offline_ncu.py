import csv
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import modal
from scripts.common import (
    ARTIFACTS_MOUNT,
    DYNAMO_IMAGE,
    WEIGHTS_DIR,
    WEIGHTS_MOUNT,
    artifacts_vol,
    weights_vol,
)

app = modal.App("b300-exp2-stepC-offline-ncu")

OFFLINE_DRIVER = r'''
import argparse, gc, torch
from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import DeepSeekV4SparseAttentionConfig, KvCacheConfig

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    args = p.parse_args()

    llm = LLM(
        model=args.model,
        tensor_parallel_size=1,
        max_batch_size=4,
        max_seq_len=16384,
        max_num_tokens=16384,
        kv_cache_config=KvCacheConfig(
            tokens_per_block=128,
            free_gpu_memory_fraction=0.85,
            enable_block_reuse=False,
        ),
        sparse_attention_config=DeepSeekV4SparseAttentionConfig(
            window_size=128,
            index_topk=512,
            enable_heuristic_topk=True,
            compress_ratios=[0, 0, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 128, 4, 0],
        ),
        cuda_graph_config=None,  # Disabled strictly for ncu kernel replay pass (Pic 3 Step C)
    )

    prompt_ids = [1000 + (i % 4000) for i in range(8192)]
    # Warmup: iterations 0..4 (excluded by TLLM_PROFILE_START_STOP=5-7)
    _ = llm.generate(
        [{"prompt_token_ids": prompt_ids[:128]}],
        SamplingParams(max_tokens=5, min_tokens=5, ignore_eos=True, temperature=0.0),
    )
    # Profiled window: 1 prefill step + 2 decode steps (iterations 5..7)
    _ = llm.generate(
        [{"prompt_token_ids": prompt_ids}],
        SamplingParams(max_tokens=2, min_tokens=2, ignore_eos=True, temperature=0.0),
    )

    del llm
    gc.collect()
    torch.cuda.empty_cache()

if __name__ == "__main__":
    main()
'''

def _extract_top4_kernel_regex(kern_csv: Path) -> str:
    tokens = []
    with open(kern_csv, newline="") as fh:
        for row in csv.DictReader(fh):
            name = (row.get("Name") or "").strip()
            if not name:
                continue
            base = name.split("(")[0].split("<")[0].split("::")[-1].strip()
            if len(base) >= 4 and base not in tokens:
                tokens.append(re.escape(base))
            if len(tokens) >= 4:
                break
    assert tokens, f"No kernels found in {kern_csv}!"
    return "(" + "|".join(tokens) + ")"

@app.function(
    image=modal.Image.debian_slim(python_version="3.12"),
    cpu=1.0,
    memory=512,
    timeout=60,
    scaledown_window=5,
    volumes={ARTIFACTS_MOUNT: artifacts_vol},
)
def check_ncu_gate() -> bool:
    caps_path = Path(ARTIFACTS_MOUNT) / "exp2_stepA_smoke" / "profiler_capabilities.json"
    assert caps_path.is_file(), "Run Phase 5 (03_b300_profiler_smoke.py) first!"
    caps = json.loads(caps_path.read_text())
    return bool(caps.get("ncu_ok", False))

@app.function(
    image=DYNAMO_IMAGE,
    gpu="B300",
    cpu=8.0,
    memory=65536,
    timeout=1500,          # 25-min hard kill switch
    scaledown_window=5,
    max_containers=1,
    volumes={WEIGHTS_MOUNT: weights_vol, ARTIFACTS_MOUNT: artifacts_vol},
)
def run_exp2_stepC_ncu():
    kern_csv = Path(ARTIFACTS_MOUNT) / "exp2_stepB_dynamo_nsys" / "cuda_gpu_kern_sum.csv"
    assert kern_csv.is_file(), "Run Phase 7A (05_exp2_stepB_dynamo_nsys.py) first!"
    top4_regex = _extract_top4_kernel_regex(kern_csv)

    out_dir = Path(ARTIFACTS_MOUNT) / "exp2_stepC_offline_ncu"
    out_dir.mkdir(parents=True, exist_ok=True)
    driver_py = "/tmp/ncu_offline_driver.py"
    Path(driver_py).write_text(OFFLINE_DRIVER)

    env = os.environ.copy()
    env.update(
        {
            "HF_HUB_OFFLINE": "1",
            "TRANSFORMERS_OFFLINE": "1",
            "TLLM_PROFILE_START_STOP": "5-7",  # Strictly 1 prefill + 2 decode steps
            "TRTLLM_HEURISTIC_NMIN": "1024",
        }
    )

    ncu_rep = str(out_dir / "deepseek_v4_nvfp4_roofline")
    ncu_cmd = [
        "ncu",
        "--target-processes", "all",
        "--profile-from-start", "off", "--clock-control", "none",
        "--set", "roofline",
        "--replay-mode", "kernel",
        "--kernel-name-base", "demangled",
        "--kernel-name", f"regex:{top4_regex}",
        "--launch-skip", "2",
        "--launch-count", "12",  # Captures >=2 launches across all top-4 kernels in a single model load
        "--force-overwrite",
        "-o", ncu_rep,
        "--csv",
        "python3", driver_py, "--model", WEIGHTS_DIR,
    ]
    print("Running scoped offline ncu Roofline on top-4 kernels:", top4_regex)
    res = subprocess.run(ncu_cmd, env=env, capture_output=True, text=True, check=False)
    (out_dir / "ncu_roofline.csv").write_text(res.stdout)
    (out_dir / "target_kernels.txt").write_text(top4_regex + "\n")
    if res.stderr:
        (out_dir / "ncu_stderr.log").write_text(res.stderr)

    assert res.returncode == 0 and "Metric Name" in res.stdout, (
        f"ncu failed (exit {res.returncode}). Check {out_dir}/ncu_stderr.log."
    )
    mem = subprocess.run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader"], capture_output=True, text=True)
    print("Exp 2 Step C (ncu Roofline) VERIFIED! Post-unload GPU HBM:", mem.stdout.strip())
    artifacts_vol.commit()

@app.local_entrypoint()
def main():
    if not check_ncu_gate.remote():
        print("Phase 5 reported ERR_NVGPUCTRPERM (ncu_ok=False). Skipping B300 boot ($0.00 spent) — run Phase 8 analytical roofline instead.")
        return
    run_exp2_stepC_ncu.remote()
