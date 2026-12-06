# `stator`

Pure-native **C++20 + CUDA C++ / PTX / CUTLASS (`sm_121a`)** multi-model inference engine for NVIDIA Blackwell platforms — starting with **NVIDIA DGX Spark (`GB10`, 121.69 GiB coherent unified LPDDR5X, native hardware FP8 `e4m3` / NVFP4 `e2m1` / BF16)** and designed for clean `TP=2` scaling over ConnectX-7 RoCE.

- **Zero Python, zero PyTorch, zero GC in the serving hot path** (`stator-serve`, `stator-bench`).
- **Two-model-family runtime:** `Qwen4` (`Qwen4-35B-A3B-FP8` active bring-up, `mtp.layers.0`, `10M` N-gram PLE demand-paged `mmap`) and `Inkling2` scaffold.
- **IEEE-strict verification:** Bit-exact `3x golden-dump`, G0 rows-exact verification (`R = 1..8`), Mode B zero-bias rejection sampling, two-tier RAM + `O_DIRECT` NVMe SSD prefix cache, and OpenAI + Prometheus API compatibility.

---

## Performance Benchmarks (`NVIDIA DGX Spark GB10 / sm_121a`)

![stator benchmark summary](docs/assets/stator-bench.png)

> Measured end-to-end over streamed HTTP (`localeval speed`, `thinking=off`, `gen=128`, `reps=3`, `NVIDIA GB10`, CUDA `13.0.88`, `2398–2437 MHz`, `43–48 °C`).

| Release | Tier / Mode | Prefill 128 | Prefill 1K | Prefill 4K | Marginal Prefill | Decode `c=1` (4K) | Peak Decode | Batch `c=4` Agg | Notes |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`v0.1.0`** | BF16 + Block-128 FP8 (IEEE-strict eager, `--spec off`) | `21 tok/s` (`5.94 s` TTFT) | `84 tok/s` (`12.02 s`) | `116 tok/s` (`35.35 s`) | `133–145 tok/s` | `11.5 tok/s` | `16.0 tok/s` | `4.5 tok/s` | Pure scalar/GEMV MVP baseline (`cuda_graphs=off`); `unanimis` `1f6f7636` |

### GB10 (`sm_121a`) Hardware Microbench (`stator-bench microbench`)

| Primitive | Allocation / Shape | Measured Throughput |
|---|---|---:|
| Device-to-Device Copy | `cudaMalloc` (read+write) | `241.30 GB/s` |
| Device-to-Device Copy | `cudaMallocManaged` (read+write) | `166.55 GB/s` |
| BF16 GEMV (`cuBLASLt`) | `cudaMalloc` (`m=16384, k=32768`) | `239.56 GB/s` |
| BF16 GEMV (`cuBLASLt`) | `cudaMallocManaged` (`m=16384, k=32768`) | `161.57 GB/s` |
| BF16 Square GEMM (`cuBLASLt`) | `n=2048` / `n=8192` | `99.26` / `93.94 TFLOPS` |
| FP8 `e4m3` GEMM (`cuBLASLt`) | `n=2048` / `n=8192` | `181.93` / `213.30 TFLOPS` |

---

## Verification & Quality (`v0.1.0`)

- **Build:** `Release` + `-DSTATOR_WERROR=ON` (`sm_121a`, `-j4`): **0 compiler warnings, 0 `nvcc` warnings**.
- **Test Suite (`ctest`):** **13/13 PASS** (`test_cache`, `test_cuda_runtime`, `test_format`, `test_kernels_common`, `test_registry`, `test_server_contract`, `test_tokenizer`, `prop_cache_tokenizer`, `prop_format_oom`, `prop_qwen4_kernels`, `test_qwen4_forward`, `test_qwen4_kernels`, `test_qwen4_state`).
- **Golden `KL21` Parity (`Qwen4-35B-A3B-FP8`):**
  - `3x stator-bench golden-dump` logprob rows: **0 byte diff** across 3 runs.
  - `hf-short-top20` (`n=501`): **`mean_kl21 = 0.074985`**, `top1 = 91.42%`, `top5 = 85.71%`, `conf_miss = 3/312`, `nonfinite = 0` — **30% tighter than HF FP32-vs-BF16 self-noise** (`0.106548`, rebaselined G2 threshold `0.213097`; `count=0.003254`, `code=0.000554`, `science=0.002645`, `story=0.012526`, `chat_short=0.223598`, `tool_use=0.154286`).
  - `hf-long-top20` (`long_architecture`, `n=407`): **`mean_kl21 = 0.019548`**, `top1 = 92.63%`, `top5 = 92.04%`, `conf_miss = 1/159`, `nonfinite = 0`.
- **Memory Footprint (`Qwen4-35B-A3B-FP8`):** `36.12 GiB` wired slab (`cudaMalloc`) + `19.07 GiB` unwired PLE `mmap` + `8 GiB` paged KV pool -> **`40 GiB` OS RAM remaining free** (`0` swap) on 121.69 GiB GB10.

---

## Build & Run

```bash
./scripts/check_kernel_prefixes.sh
./scripts/spark_sync_build.sh   # builds Release -DSTATOR_WERROR=ON (-j4 via fleetq) & runs ctest

./build/stator-serve \
  --model /mnt/models/stator/qwen4-35b-a3b-fp8.dynamo \
  --tokenizer-dir /mnt/models/stator/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b \
  --host 0.0.0.0 --port 8091 \
  --max-model-len 32768 --max-batch 16 --kv-budget-gb 8
```

See [docs/plans/2026-12-05-stator-architecture.md](docs/plans/2026-12-05-stator-architecture.md), [docs/plans/2026-12-05-gb10-roofline-and-roadmap.md](docs/plans/2026-12-05-gb10-roofline-and-roadmap.md), and [STATE.md](STATE.md) for full architecture and roadmap details.
