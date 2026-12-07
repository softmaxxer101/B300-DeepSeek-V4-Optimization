import json
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import modal
from scripts.common import ARTIFACTS_MOUNT, DYNAMO_IMAGE, artifacts_vol

app = modal.App("b300-exp2-stepA-smoke")

@app.function(
    image=DYNAMO_IMAGE,
    gpu="B300",
    cpu=4.0,
    memory=16384,
    timeout=300,           # 5-min hard kill switch
    scaledown_window=5,
    max_containers=1,
    volumes={ARTIFACTS_MOUNT: artifacts_vol},
)
def verify_b300_profilers():
    out_dir = Path(ARTIFACTS_MOUNT) / "exp2_stepA_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    probe_py = "/tmp/gemm_probe.py"
    Path(probe_py).write_text(
        "import torch\n"
        "p = torch.cuda.get_device_properties(0)\n"
        "print(f'GPU: {p.name} | CC: {p.major}.{p.minor} | VRAM: {p.total_memory/1e9:.1f} GB')\n"
        "a = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)\n"
        "b = torch.randn(4096, 4096, device='cuda', dtype=torch.bfloat16)\n"
        "c = a @ b\n"
        "torch.cuda.synchronize()\n"
        "torch.cuda.cudart().cudaProfilerStart()\n"
        "for _ in range(3): c = a @ b\n"
        "torch.cuda.synchronize()\n"
        "torch.cuda.cudart().cudaProfilerStop()\n"
        "print('GEMM OK:', c.shape)\n"
    )

    report = {
        "nsys_path": shutil.which("nsys"),
        "ncu_path": shutil.which("ncu"),
        "nsys_basic_ok": False,
        "nsys_gpu_metrics_ok": False,
        "ncu_ok": False,
        "ncu_sample": "",
        "ncu_err": "",
    }

    # 1. Basic nsys CUDA/NVTX/OSRT + cudaProfilerApi + CUDA Graph node tracing
    r1 = subprocess.run(
        [
            "nsys", "profile",
            "--trace=cuda,nvtx,osrt",
            "-c", "cudaProfilerApi",
            "--cuda-graph-trace", "node",
            "--trace-fork-before-exec=true",
            "-o", "/tmp/smoke_nsys", "-f", "true",
            "python3", probe_py,
        ],
        capture_output=True, text=True,
    )
    if r1.returncode == 0 and Path("/tmp/smoke_nsys.nsys-rep").is_file():
        st = subprocess.run(
            ["nsys", "stats", "--report", "cuda_gpu_kern_sum", "--format", "csv", "/tmp/smoke_nsys.nsys-rep"],
            capture_output=True, text=True,
        )
        report["nsys_basic_ok"] = (st.returncode == 0 and len(st.stdout.strip().splitlines()) >= 2)
    assert report["nsys_basic_ok"], f"Basic nsys failed!\n{r1.stdout}\n{r1.stderr}\nSTATS:\n{st.stdout}\n{st.stderr}"

    # 2. Exact Pic 2 Command 1: nsys --gpu-metrics-device=all
    r2 = subprocess.run(
        [
            "nsys", "profile",
            "--trace=cuda,nvtx,osrt",
            "--gpu-metrics-device=all",
            "-o", "/tmp/smoke_nsys_pmu", "-f", "true",
            "python3", probe_py,
        ],
        capture_output=True, text=True,
    )
    report["nsys_gpu_metrics_ok"] = (r2.returncode == 0 and "ERR_NVGPUCTRPERM" not in (r2.stdout + r2.stderr))

    # 3. Exact Pic 2 Command 2: ncu throughput counters (1 launch)
    r3 = subprocess.run(
        [
            "ncu",
            "--target-processes", "all",
            "--profile-from-start", "off", "--clock-control", "none",
            "--metrics", "sm__throughput.avg.pct_of_peak_sustained_elapsed,dram__throughput.avg.pct_of_peak_sustained_elapsed",
            "--launch-count", "1",
            "--csv",
            "python3", probe_py,
        ],
        capture_output=True, text=True,
    )
    combined = r3.stdout + "\n" + r3.stderr
    report["ncu_ok"] = (
        r3.returncode == 0
        and "ERR_NVGPUCTRPERM" not in combined
        and "sm__throughput.avg.pct_of_peak_sustained_elapsed" in r3.stdout
    )
    if report["ncu_ok"]:
        report["ncu_sample"] = r3.stdout[-800:]
    else:
        report["ncu_err"] = combined[-1200:]

    (out_dir / "profiler_capabilities.json").write_text(json.dumps(report, indent=2))
    artifacts_vol.commit()
    print(json.dumps(report, indent=2))

@app.local_entrypoint()
def main():
    verify_b300_profilers.remote()
