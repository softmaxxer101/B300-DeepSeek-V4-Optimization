# B300 DeepSeek-V4 Inference Optimization

\<p align="center">
&#x20; \<strong>Optimizing DeepSeek-V4-Flash-NVFP4 inference on NVIDIA Blackwell B300\</strong>
\</p>

\<p align="center">
&#x20; \<img src="[https://img.shields.io/badge/GPU-NVIDIA%20B300-76B900?logo=nvidia&logoColor=white](https://img.shields.io/badge/GPU-NVIDIA%20B300-76B900?logo=nvidia\&logoColor=white)" />
&#x20; \<img src="[https://img.shields.io/badge/Model-DeepSeek--V4--Flash--NVFP4-blue](https://img.shields.io/badge/Model-DeepSeek--V4--Flash--NVFP4-blue)" />
&#x20; \<img src="[https://img.shields.io/badge/Runtime-TensorRT--LLM-76B900](https://img.shields.io/badge/Runtime-TensorRT--LLM-76B900)" />
&#x20; \<img src="[https://img.shields.io/badge/Focus-Inference%20Optimization-orange](https://img.shields.io/badge/Focus-Inference%20Optimization-orange)" />
\</p>

An experimental investigation into inference performance, attention optimization, KV-cache configurations, and GPU kernel behavior while serving **DeepSeek-V4-Flash-NVFP4** on a single NVIDIA Blackwell B300 GPU.

This project explores how runtime configurations, workload characteristics, and low-level GPU execution influence inference throughput, latency, and hardware utilization.

**Research blog:** [Squeezing out performance from DeepSeek-V4-Flash-NVFP4 on a single NVIDIA B300](new-b300-deepseek-blog.pdf)

---

## Overview

Modern LLM inference is not just about model size or raw GPU compute. Performance depends on how efficiently the runtime schedules requests, manages KV-cache memory, executes attention kernels, and utilizes GPU resources.

This project investigates these bottlenecks through controlled experiments on NVIDIA Blackwell B300 using TensorRT-LLM.

The experiments focus on:

- **Attention optimization:** Comparing sparse attention configurations and decode-time Top-K strategies.
- **KV-cache optimization:** Evaluating different KV-cache block sizes.
- **Prefill and decode performance:** Separating the two phases to understand their distinct bottlenecks.
- **Context-length scaling:** Measuring the impact of increasing input sequence lengths.
- **Concurrency scaling:** Understanding the trade-off between aggregate throughput and request-level latency.
- **GPU kernel profiling:** Identifying execution overheads and computational bottlenecks using NVIDIA profiling tools.

## Hardware & Software Stack

| Component            | Configuration           |
| -------------------- | ----------------------- |
| GPU                  | NVIDIA Blackwell B300   |
| Model                | DeepSeek-V4-Flash-NVFP4 |
| Inference runtime    | TensorRT-LLM            |
| Benchmarking         | NVIDIA Dynamo AIPerf    |
| GPU profiling        | NVIDIA Nsight Systems   |
| Kernel profiling     | NVIDIA Nsight Compute   |
| Supporting framework | PyTorch                 |

## Experimental Methodology

The investigation was organized around controlled workload and runtime configuration changes.

### 1. Attention Optimization

Investigated different decode-time attention strategies:

- Blackwell Guess-Verify-Refine (GVR).
- Default Top-K selection.
- Different `index_topk` configurations: 512, 1024, and 2048.

The objective was to understand whether GVR consistently improves decode performance and how Top-K selection affects prefill and decode differently.

### 2. KV-Cache Block Size

Compared two KV-cache configurations:

| Configuration | Tokens per block |
| ------------- | ---------------: |
| Block 128     |              128 |
| Block 256     |              256 |

The experiment investigates how block granularity affects attention performance, memory behavior, and overall inference efficiency.

### 3. Context-Length Scaling

Evaluated different input sequence lengths:

- 2K tokens
- 8K tokens
- 16K tokens
- 32K tokens

This helps characterize how longer contexts influence TTFT, decode throughput, and attention execution costs.

### 4. Concurrency Scaling

Evaluated multiple concurrent request configurations:

- Concurrency 1
- Concurrency 8
- Concurrency 32

The goal was to identify how request concurrency changes aggregate decode throughput and request-level latency.

### 5. Isolated Prefill and Decode

Prefill and decode were investigated separately to avoid treating inference as a single performance metric.

- **Prefill:** Evaluated prompt processing performance.
- **Decode:** Evaluated autoregressive token generation performance.

This distinction is important because an optimization that benefits one phase may introduce overhead in the other.

### 6. GPU Kernel Profiling

Used NVIDIA Nsight Systems and Nsight Compute to investigate low-level execution behavior.

Profiling covered:

- GPU kernel execution.
- CUDA synchronization overhead.
- CUDA Graph launch overhead.
- Attention and quantized GEMM execution.
- Normalization, positional encoding, and FP8 quantization paths.
- CPU-side synchronization and launch overhead.

---

## Key Experimental Findings

The following findings summarize the measured workloads from the experiments.

### Finding 1: Concurrency increases throughput, but latency rises significantly

Increasing concurrency improved aggregate decode throughput, but TTFT increased substantially.

| Concurrency | Decode throughput |       TTFT |
| ----------- | ----------------: | ---------: |
| 1           |         167 tok/s |    25.7 ms |
| 8           |         803 tok/s |   543.7 ms |
| 32          |       1,529 tok/s | 1,761.6 ms |

**Observation:** Higher concurrency improves aggregate GPU utilization and throughput, but comes with a substantial request-latency trade-off.

### Finding 2: Longer contexts reduce decode throughput

At concurrency 8, increasing input sequence length from 2K to 32K resulted in:

| Metric            | 2K context | 32K context |
| ----------------- | ---------: | ----------: |
| Decode throughput |  891 tok/s |   503 tok/s |
| TTFT              |     234 ms |    1,543 ms |

**Observation:** Longer contexts increase prefill costs and reduce decode throughput. Context length is therefore an important variable when evaluating inference performance.

### Finding 3: GVR does not improve every workload

GVR was evaluated against the default Top-K approach.

Measured changes:

| Workload        | Prefill change | Decode change |
| --------------- | -------------: | ------------: |
| Configuration 1 |          -3.1% |        +10.9% |
| Configuration 2 |          -4.4% |         +8.4% |
| Configuration 3 |              — |         -0.4% |

**Observation:** GVR can improve decode performance, but the gains are workload-dependent. It is not a universally beneficial optimization.

### Finding 4: Increasing Top-K affects prefill and decode differently

At `index_topk=1024`, the measured changes were:

| Metric                    | Performance change |
| ------------------------- | -----------------: |
| Prefill – configuration 1 |             +21.5% |
| Prefill – configuration 2 |             +19.0% |
| Decode – configuration 1  |              -1.7% |
| Decode – configuration 2  |             +11.6% |

**Observation:** Increasing Top-K can benefit prefill while producing mixed decode results. Optimization decisions should account for the inference phase rather than relying on a single aggregate metric.

### Finding 5: Larger KV-cache blocks are not always better

Comparing 256-token blocks against 128-token blocks:

| Metric  | Configuration 1 | Configuration 2 |
| ------- | --------------: | --------------: |
| Prefill |           -4.9% |           -2.4% |
| Decode  |           +3.8% |           -2.1% |

**Observation:** A larger block size does not guarantee better performance. Its impact depends on workload characteristics and the execution phase.

---

## GPU Profiling Insights

Nsight Systems profiling highlighted significant CUDA execution overhead.

Two notable measurements were:

| Operation              | Observed share |
| ---------------------- | -------------: |
| `cudaEventSynchronize` |          58.9% |
| `cudaGraphLaunch`      |          19.9% |

These measurements motivated further investigation into synchronization and launch overhead, rather than focusing exclusively on GPU arithmetic throughput.

The profiling work also examined quantized execution paths, attention kernels, and fused normalization and positional-encoding operations.

---

## Repository Structure

```text
B300-DeepSeek-V4-Optimization/
│
├── results/                    # Benchmark results and analysis
│
├── scripts/                    # Experiment and analysis scripts
│
├── new-b300-deepseek-blog.pdf  # Research blog and findings
│
├── pyproject.toml              # Python project configuration
├── uv.lock                     # Dependency lockfile
├── .python-version             # Python version configuration
└── README.md
```

## Getting Started

### Prerequisites

- Python 3.12 or newer
- [uv](https://docs.astral.sh/uv/)
- NVIDIA B300 GPU for reproducing the hardware experiments
- Compatible NVIDIA drivers and CUDA environment
- TensorRT-LLM and the required model/runtime environment

### Clone the repository

```bash
git clone https://github.com/softmaxxer101/B300-DeepSeek-V4-Optimization.git

cd B300-DeepSeek-V4-Optimization
```

### Install Python dependencies

```bash
uv sync
```

The project dependencies are defined in `pyproject.toml`, with `uv.lock` providing the locked environment.

### Explore the experiments

```bash
ls scripts/
ls results/
```

Refer to the research blog and individual experiment scripts for the corresponding configurations and benchmark workflows.

**Note:** Reproducing the original performance measurements requires a compatible B300 environment and the corresponding TensorRT-LLM runtime configuration. Results may vary across software versions and hardware environments.

---

## Technology Stack

- NVIDIA Blackwell B300
- DeepSeek-V4-Flash-NVFP4
- TensorRT-LLM
- NVIDIA Dynamo AIPerf
- NVIDIA Nsight Systems
- NVIDIA Nsight Compute
- PyTorch
- Python
- uv

## Authors & Collaboration

**Alisha Roy Choudhary** · **Atif**

Collaborative research and experimentation focused on understanding and optimizing large-scale LLM inference on NVIDIA Blackwell architecture.

## Research Takeaway

The central takeaway from these experiments is that **inference optimization is workload-dependent**.

Higher concurrency can increase aggregate throughput while hurting latency. Larger KV-cache blocks do not necessarily improve performance. GVR and Top-K optimizations can produce different outcomes across prefill and decode.

Understanding these trade-offs requires more than benchmark numbers: it requires examining the execution path, GPU kernels, synchronization behavior, and memory-management decisions behind those numbers.

---

\<p align="center">   \<strong>Exploring the systems side of LLM inference, one benchmark at a time.\</strong> \</p>
