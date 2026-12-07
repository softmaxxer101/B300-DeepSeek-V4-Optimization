"""Computes achieved B300 HBM3e bandwidth, FLOP/s, launch overhead, and bottleneck class from local ./results/."""
import json
from pathlib import Path
import pandas as pd

# NVIDIA B300 SXM6 single-GPU reference ceilings
B300_HBM_BW_TBS = 8.0        # TB/s HBM3e peak bandwidth
B300_FP4_PEAK_TFLOPS = 15000.0
B300_FP8_PEAK_TFLOPS = 7500.0
ACTIVE_PARAMS_B = 13.0       # DeepSeek-V4-Flash active params/token
ACTIVE_BYTES_PER_DECODE_STEP = 8.2e9  # ~13B active params in NVFP4 MoE + FP8 dense (~0.63 B/param avg)

res_root = Path("results")
nsys_dir = res_root / "exp2_stepB_dynamo_nsys"
out_md = res_root / "EXPERIMENT_SUMMARY.md"

lines = ["# B300 DeepSeek-V4-Flash-NVFP4 — Automated Analysis Summary\n"]

# 1. Summarize Exp 2 Step B nsys kernel + API launch overhead
kern_csv = nsys_dir / "cuda_gpu_kern_sum.csv"
api_csv = nsys_dir / "cuda_api_sum.csv"
if kern_csv.is_file():
    df_k = pd.read_csv(kern_csv)
    lines.append("## Experiment 2 — Top 10 GPU Kernels (`nsys` Step B)\n")
    lines.append(df_k.head(10).to_markdown(index=False))
    lines.append("\n")

if api_csv.is_file():
    df_a = pd.read_csv(api_csv)
    launch_rows = df_a[df_a["Name"].astype(str).str.contains("Launch", case=False, na=False)]
    launch_pct = launch_rows["Time (%)"].sum() if "Time (%)" in launch_rows else 0.0
    sync_rows = df_a[df_a["Name"].astype(str).str.contains("Synchronize", case=False, na=False)]
    sync_pct = sync_rows["Time (%)"].sum() if "Time (%)" in sync_rows else 0.0
    lines.append(f"- **CUDA Launch API Share:** `{launch_pct:.2f}%` (>10% indicates scheduling/launch-bound)\n")
    lines.append(f"- **CUDA Sync API Share:** `{sync_pct:.2f}%`\n")

# 2. Analytical Roofline from Exp 1 AIPerf single-stream decode ITL
lines.append("\n## Experiment 1 — Analytical B300 Decode Roofline (from AIPerf ITL)\n")
rows = []
for exp_dir in sorted(res_root.glob("exp1_*")):
    for prof_json in sorted(exp_dir.rglob("profile_export_aiperf.json")):
        data = json.loads(prof_json.read_text())
        itl = (data.get("inter_token_latency") or {}).get("avg")
        ttft = (data.get("time_to_first_token") or {}).get("avg")
        tps = (data.get("output_token_throughput") or {}).get("avg")
        ach_bw_tbs = (ACTIVE_BYTES_PER_DECODE_STEP / (itl / 1000.0)) / 1e12 if itl and itl > 0 else None
        ach_tflops = (2 * ACTIVE_PARAMS_B * 1e9 / (itl / 1000.0)) / 1e12 if itl and itl > 0 else None
        rows.append({
            "Config": exp_dir.name.replace("exp1_", ""),
            "Run": prof_json.parent.name,
            "TTFT_ms": round(ttft, 2) if ttft else None,
            "ITL_ms": round(itl, 2) if itl else None,
            "Out_Tok_s": round(tps, 1) if tps else None,
            "Est_BW_TB_s": round(ach_bw_tbs, 2) if ach_bw_tbs else None,
            "BW_Util_%": round(100 * ach_bw_tbs / B300_HBM_BW_TBS, 1) if ach_bw_tbs else None,
            "Est_TFLOPS": round(ach_tflops, 2) if ach_tflops else None,
        })
if rows:
    lines.append(pd.DataFrame(rows).to_markdown(index=False))
    lines.append("\n")

out_md.write_text("\n".join(lines))
print(f"Wrote {out_md} ({len(rows)} AIPerf benchmark rows summarized).")
