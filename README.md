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
| **`v0.2.0`** | BF16 + Block-128 FP8 (SM121 TC Prefill + CUDA Graphs + HeadScreen, `--spec off`) | `35 tok/s` (`3.71 s`) | `147 tok/s` (`6.62 s`) | **`251 tok/s`** (`16.36 s`) | `292–320 tok/s` | `8.4 tok/s`† | **`33.6 tok/s`** | `7.4 tok/s` | `cuda_graphs=on`, `2.16x` 4K prefill; `unanimis` `9e06bb9f` |
| **`v0.2.0`** | BF16 + Block-128 FP8 (SM121 TC + CUDA Graphs + `mtp.layers.0`, `--spec mtp`) | `29 tok/s` (`4.28 s`) | `168 tok/s` (`5.94 s`) | `238 tok/s` (`17.19 s`) | **`275–530 tok/s`** | `7.7 tok/s`† | `22.1 tok/s` | `5.3 tok/s` | `0`-bit `T=0` parity, **96.0% GSM8K-25** (`24/25`), **46.0% MTP accept** (`2774/6030`); `unanimis` `9a7a1080` / `37255eac` |
| **`v0.3.0`** | BF16 + Calibrated **NVFP4 (`e2m1`+`e4m3`)** + Batched Graphs + `--prefault-unwired` (`--spec off`) | **`186 tok/s`** (`0.67 s`) | **`330 tok/s`** (`3.03 s`) | **`335 tok/s`** (`12.23 s`) | `337–372 tok/s` | `23.4 tok/s` (`22.9` @ 32K) | `29.3 tok/s` (`44.8` max) | **`24.1 tok/s`** (`14.3` @ `c=16`) | `82–84 GiB` free RAM, PLE `0.36 s` total, `314 tok/s` prefill @ 33.8K; `unanimis` `b6128676` / `f5832cb9` / `00ead8e0` |
| **`v0.3.0`** | BF16 + Calibrated **NVFP4** + `mtp.layers.0` (`--spec mtp`, `--prefault-unwired`) | `180 tok/s` (`0.70 s`) | `330 tok/s` (`3.03 s`) | `333 tok/s` (`12.30 s`) | `334–374 tok/s` | `27.2 tok/s` (`29.5` @ 126t) | `43.1 tok/s` (`43.6` max) | `17.4 tok/s` | `0`-bit `T=0` parity, **92.0% GSM8K-25** (`23/25`, `154.0 s` wall = `5.27x` faster), **46.1% MTP accept** (`3326/7222`), `32.3` inc. decode; `unanimis` `f0320d8a` / `7d42a2e0` |
| **`v0.4.0`** | **NVFP4 + Roofline Kernels** + Prewarmed Batched TC/MMA + `BM=32` (`--spec off`) | `241 tok/s` (`0.51 s`) | `804 tok/s` (`1.25 s`) | `879 tok/s` (`4.67 s`) | `906–1197 tok/s` | `29.5 tok/s` (`28.6` @ 32K) | `33.3 tok/s` | `39.9 tok/s` (`24.8` @ `c=16`) | `732 tok/s` prefill @ `33.8K`, `4.07x` kernel speedup in `nsys`; `unanimis` `cd471754` / `56080e8b` / `ad430316` |
| **`v0.4.0`** | **NVFP4 + Roofline Kernels** + `mtp.layers.0` (`--spec mtp`) | `235 tok/s` (`0.53 s`) | `781 tok/s` (`1.29 s`) | `855 tok/s` (`4.80 s`) | `883–1158 tok/s` | `31.7 tok/s` (`33.8` @ 1K) | `46.2 tok/s` (`51.8` max) | `25.6 tok/s` | `0`-bit `T=0` parity, **92.0% GSM8K-25** (`23/25`, `118.6 s` wall = `6.84x` faster vs `v0.2`), **45.2% MTP accept** (`3195/7061`), `36.5` inc. decode; `unanimis` `605d4158` / `af4e34f3` |
| **`v0.5.0`** | **SM121 Native FP4/FP8 PTX** + `R=1` SMEM/Fused Kernels + `BK=64` Adaptive `BM=16/32/64` + Batched `HeadScreen` (`--spec off`) | **`298 tok/s`** (`0.42 s`) | **`958 tok/s`** (`1.04 s`) | **`1,009 tok/s`** (`4.06 s`) | **`1,026–1,396 tok/s`** | `34.8 tok/s` (`36.9` @ 128, `34.4` @ 32K) | `39.9 tok/s` (`40.9` max) | `51.6 tok/s` (`61.0` @ `c=16`) | `818 tok/s` prefill @ `33.9K`, `256.7 GB/s` BF16 GEMV, `2.46x` `c=16` (`c=16` sampler fix + burst admission); `unanimis` `5b9d5160` / `a5db06bf` / `b8939120` |
| **`v0.5.0`** | **SM121 Native FP4/FP8 PTX** + `mtp.layers.0` (`--spec mtp`) | `290 tok/s` (`0.43 s`) | `945 tok/s` (`1.06 s`) | `985 tok/s` (`4.16 s`) | `1,000–1,380 tok/s` | `36.6 tok/s` (`39.5` @ 124t, `41.8` max) | `58.3 tok/s` (`64.3` max) | `30.7 tok/s` | `0`-bit `T=0` parity, **92.0% GSM8K-25** (`23/25`, `98.5 s` wall), `45.1%` MTP accept (`3146/6982`), `44.1` inc. decode; `unanimis` `9b4da96f` / `c768ee01` |
| **`v0.6.0`** | **FP8-Dense (`FP8_PerRow` + `cuBLASLt` `213 TFLOPS`)** + Grouped-GEMV/BM=32 MoE + Vec `float2`/`uint4` GDN/KV/Norm (`--spec off`) | **`309 tok/s`** (`0.40 s`) | `885 tok/s` (`1.13 s`) | `945 tok/s` (`4.34 s`) | `966–1,202 tok/s` | **`49.2 tok/s`** (`53.4` @ 124t, `48.6` @ 32K) | `58.9 tok/s` (`60.8` max) | **`57.8 tok/s`** (`73.9` @ `c=16`, `92.7` eng-64) | `+44.7%` `c=1` decode vs `v0.5.0` (`12.84x` `c=4` vs `v0.1`), `774 tok/s` prefill @ `33.9K`, `83–86 GiB` free RAM; `unanimis` `5197ba99` / `9924507d` / `7cf428a1` |
| **`v0.6.0`** | **FP8-Dense + NVFP4** + `mtp.layers.0` (`--spec mtp`) | `301 tok/s` (`0.41 s`) | `911 tok/s` (`1.08 s`) | `906 tok/s` (`4.52 s`) | `905–1,281 tok/s` | `40.5 tok/s` (`45.9` @ 981t) | `78.4 tok/s` (`84.8` max) | `34.0 tok/s` | `0`-bit `T=0` parity (`96/96`), **96.0% GSM8K-25** (`24/25`, `76.2 s` wall), `46.0%` MTP accept (`2887/6282`), `49.4` inc. decode; `unanimis` `c899dbdd` / `eaf41739` |
| **`v0.7.0`** | **Verify `HeadScreen` + Fused Verdict** + `float2` `__ldcs`/`__stcs` GDN + SMEM `R=2..8` FP8/BF16/NVFP4 + Sibling-FP8 Quant Reuse (`--spec off`, opt-in `STATOR_V07_HW_FP4_MMA=1`) | `308 tok/s` (`0.40 s`) | `888 tok/s` (`1.13 s`) | `946 tok/s` (`4.33 s`) | `969–1,195 tok/s` | `48.8 tok/s` (`53.0` @ 124t, `48.2` @ 32K) | `60.4 tok/s` | `57.2 tok/s` (**`74.6`** @ `c=16`) | `3.01x` `c=16` vs `v0.4.0`, `777 tok/s` prefill @ `33.9K`, `83–85 GiB` free RAM; `unanimis` `714e37d4` / `c9c90f4e` / `1c0f3ef2` |
| **`v0.7.0`** | **Fast MTP** (Verify `HeadScreen`, NVFP4 Draft Argmax, Deferred `j=K`, `K=3` + Vec GDN/MoE, `--spec mtp`) | `300 tok/s` (`0.41 s`) | `850 tok/s` (`1.18 s`) | `913 tok/s` (`4.49 s`) | `935–1,141 tok/s` | **`57.2 tok/s`** (**`67.3`** @ 123t, **`65.4`** @ 1K) | **`99.0 tok/s`** (**`113.5`** max) | **`40.3 tok/s`** | `0`-bit `T=0` parity (`228t -> 128t`), **90.0% GSM8K-50** (`45/50`, `23/25` 2nd half, **`76.4` inc. dec**, `6d66ccc6`; opt-in `mxf4nvf4`: `52.6 s` `GSM8K-25` `88%`, `411c3e92`), **`47.9%` MTP accept** (`932/1944`); `unanimis` `df89b48a` |

† `v0.2.0` diagnostic finding (`stator_ple_gather_seconds = 977.81 s`, ~88% of server wall time, `11.19–11.43 W` GPU draw): random-access CPU page faults against the `19.074 GiB` unwired PLE `mmap` over `/mnt/models` NFS bottlenecked median decode when wired FP8 weights + restacked expert buffers occupied ~82 GiB (`38–39 GiB` remaining free), while warm-page stretches reached `33.6 tok/s`. Phase 3 (`v0.3.0`) resolves this directly with pre-stacked `NVFP4` (`~20.5 GiB` wired), keeping the full PLE table resident in local OS page cache with `--prefault-unwired`.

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

## Verification & Quality (`v0.7.0`)

- **Build:** `Release` + `-DSTATOR_WERROR=ON` (`sm_121a`, `-j4`, CUDA `13.0.88`): **0 compiler warnings, 0 `nvcc` warnings**.
- **Test Suites:**
  - **`ctest`:** **22/22 PASS** (`49.72 s` on `spark1` — common `7`, property `8` incl. `prop_nvfp4_kernels` `P0–P10` empirical `m16n8k64` `mxf4nvf4.block_scale` 0-ULP probe + Qwen4 `D=2048` FP64 oracle + runtime opt-in/multi-arch guard, `prop_mtp_parity` `24/24` incl. deferred `j=K` bit-exact equivalence, `prop_qwen4_kernels` `77/77`, and `qwen4` `7` incl. `test_qwen4_kernels` `319/319`, `test_qwen4_cuda_graph` `522/522` with Verify `HeadScreen` & NVFP4 draft argmax, `test_qwen4_nvfp4` `286/286`, and `test_qwen4_forward` `317/317`).
  - `./scripts/check_kernel_prefixes.sh`: OK. `cuobjdump` SASS audit: `0` `tcgen05`/`UTMA` ops (`133` `OMMA`/`QMMA` ops for opt-in `STATOR_V07_HW_FP4_MMA=1`; `0` stack/local spills across updated exact decode & HeadScreen kernels).
- **Golden `KL21` & Speculative Parity (`Qwen4-35B-A3B-NVFP4-FP8D`, default W4A16 BF16):**
  - `hf-short-top20` (`n=501`): **`mean_kl21 = 0.146047`**, `top1 = 85.03%`, `top5 = 79.68%`, `conf_miss = 7/312`, `nonfinite = 0` -> PASS (`count=0.006359`, `code=0.001508`, `science=0.012507`, `story=0.030727`). *(Opt-in `STATOR_V07_HW_FP4_MMA=1` `mxf4nvf4`: `0.155003`, `top1 = 86.03%`.)*
  - `hf-long-top20` (`long_architecture`, `n=407`): **`mean_kl21 = 0.050749`**, `max_kl21 = 1.632703`, `top1 = 86.49%`, `top5 = 85.70%`, **`conf_miss = 0/159`**, `nonfinite = 0` -> PASS. *(Opt-in `mxf4nvf4`: `0.052075`, `4/159`.)*
  - **Live `T=0` `off == mtp`:** 0-bit-diff character-for-character identical completion across short (`96/96` tokens) and long (`228` prompt -> `128` completion tokens).
  - **Accuracy (`localeval quality`):** **`GSM8K-50` = `0.900` (`45/50`, `23/25` on `[25..50]`, `gsm8k_flexible`, `0` errors, `136.8 s` wall, **`76.4 tok/s` inc. decode**, `unanimis` `6d66ccc6`)**; opt-in `STATOR_V07_HW_FP4_MMA=1`: `0.880` (`44/50` / `22/25`, `52.6 s` for `n=25` / `74.4 tok/s`, `5741db94` / `411c3e92`).
- **Memory & Thermal Envelope (`spark1` GB10):** `83–85 GiB` OS RAM available during `stator-serve` (`--kv-budget-gb 24`, `0` swap), GPU `2398–2411 MHz`, `11.15–12.98 W`, `44–57 °C`, cumulative PLE gather `0.120–0.334 s`. Note: `mxf4nvf4.block_scale` is kept opt-in via `STATOR_V07_HW_FP4_MMA=1` because default W4A16 BF16 yields strictly better `KL21` (`0.146 / 0.051`, `0/159` conf miss) and `GSM8K-50` (`0.900` vs `0.880`) in exchange for only ~`1.7%` `4K` prefill difference on `I=512`.

---

## Build & Run

```bash
./scripts/check_kernel_prefixes.sh
./scripts/spark_sync_build.sh   # builds Release -DSTATOR_WERROR=ON (-j4 via fleetq) & runs 22/22 ctest

# Offline calibrated NVFP4 + FP8-Dense repack (single-pass streaming, pre-stacked [E,...] experts)
PYTHONPATH=. uv run --with numpy --with blake3 --with xxhash \
  python tools/packers/qwen4/requant_nvfp4.py --calibrated --include-mtp --fp8-dense \
  /mnt/models/stator/qwen4-35b-a3b-fp8.dynamo -o /mnt/models/stator/qwen4-35b-a3b-nvfp4-fp8d.stator

./build/stator-serve \
  --model /mnt/models/stator/qwen4-35b-a3b-nvfp4-fp8d.stator \
  --tokenizer-dir /mnt/models/stator/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b-nvfp4-fp8d \
  --prefault-unwired --kv-budget-gb 24 --max-model-len 65536 --max-batch 16 \
  --ssd-cache-dir /path/to/ssd-cache --spec mtp --host 0.0.0.0 --port 8091
```

See [docs/plans/2026-12-05-stator-architecture.md](docs/plans/2026-12-05-stator-architecture.md), [docs/plans/2026-12-05-gb10-roofline-and-roadmap.md](docs/plans/2026-12-05-gb10-roofline-and-roadmap.md), and [STATE.md](STATE.md) for full architecture and roadmap details.
