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
| **`v0.7.0`** | **Fast MTP** (Verify `HeadScreen`, NVFP4 Draft Argmax, Deferred `j=K`, `K=3` + Vec GDN/MoE, `--spec mtp`) | `300 tok/s` (`0.41 s`) | `850 tok/s` (`1.18 s`) | `913 tok/s` (`4.49 s`) | `935–1,141 tok/s` | `57.2 tok/s` (`67.3` @ 123t, `65.4` @ 1K) | `99.0 tok/s` (`113.5` max) | `40.3 tok/s` | `0`-bit `T=0` parity (`228t -> 128t`), **90.0% GSM8K-50** (`45/50`, `23/25` 2nd half, `76.4` inc. dec, `6d66ccc6`; opt-in `mxf4nvf4`: `52.6 s` `GSM8K-25` `88%`, `411c3e92`), **`47.9%` MTP accept** (`932/1944`); `unanimis` `df89b48a` |
| **`v0.8.0`** | **Full-NVFP4 Dense/MTP** (`weight_tier=3`, `20.24 GiB` wired) + **W4A8** (`>=32` rows) + **2-Tier Exact NVFP4 `HeadScreen`** (`--spec off`) | `250 tok/s` (`0.49 s`) | `828 tok/s` (`1.21 s`) | `912 tok/s` (`4.50 s`) | `943–1,219 tok/s` | **`60.8 tok/s`** (**`67.1`** @ 122t, **`65.6`** @ 1K, **`59.9`** @ 32K) | `80.5 tok/s` | **`58.5 tok/s`** (`63.5` @ `c=16`) | `+24–27%` `c=1` `--spec off` across `122t–33.9K` vs `v0.7.0`, `3.5x` prefill vs `W4A8` OFF, `752 tok/s` @ `33.9K`, `52 GiB` avail @ `32K`; `unanimis` `c0ffce78` / `0e359856` / `f3a4d079` |
| **`v0.8.0`** | **Full-NVFP4 Dense/MTP** + **MTP Auto-Batch** (`c>=2`) + **2-Tier Exact NVFP4 `HeadScreen`** (`--spec mtp`) | `259 tok/s` (`0.48 s`) | `808 tok/s` (`1.24 s`) | `856 tok/s` (`4.79 s`) | `872–1,149 tok/s` | **`65.0 tok/s`** (**`70.2`** @ 1K, **`67.8`** @ 123t) | **`101.3 tok/s`** (**`188.0`** max) | **`58.6 tok/s`** | `0`-bit `T=0` parity (`c=1` & `c=4`), **`+45.4%` `c=4`** vs `v0.7.0`, **98.0% GSM8K-50** (`49/50`, **`81.5`** inc. dec, `589d9858`), `47.6%` MTP accept (`645/1355`); `unanimis` `76eac042` |
| **`v0.9.0`** | **NVFP4 `vec16` + Quarter-Dequant (`wf[8]`)** + `bf16_gemv_pair` + `nvfp4_gemv_multi` + **Persistent `HeadScreen`** (`--spec off`) | `268 tok/s` (`0.47 s`) | `860 tok/s` (`1.14 s`) | `912 tok/s` (`4.50 s`) | `930–1,274 tok/s` | **`68.4 tok/s`** (**`75.6`** @ 126t, **`74.8`** @ 1K, **`67.9`** @ 32K srv) | `98.5 tok/s` (`147.9` max) | **`62.1 tok/s`** (`61.6` @ `c=16`) | `+12.5–14.0%` `c=1` `--spec off` (`78.96` warm 256t), `752 tok/s` @ `33.9K`, `53–55 GiB` avail RAM (`--kv-budget-gb 14`); `unanimis` `7a6cf0f1` / `17b6ada1` |
| **`v0.9.0`** | **NVFP4 `vec16` + Quarter-Dequant + Sliding-Window Draft Shortlist (`7.45x`)** + **Adaptive `K=2` MTP** + Commit Graph (`--spec mtp`) | **`340 tok/s`** (`0.38 s`) | `856 tok/s` (`1.15 s`) | `876 tok/s` (`4.68 s`) | `882–1,108 tok/s` | **`74.3 tok/s`** (**`99.8`** @ 1K, **`92.2`** @ 128t) | **`131.4 tok/s`** (**`187.4`** max) | **`60.7 tok/s`** | **`+42.2%` @ 1K / `+36.0%` @ 128t** vs `v0.8.0` (`100.25` warm 256t avg / `117.63` math), **`96.0%` GSM8K-50** (`48/50`, `112.7` inc. dec, `176.3 s` wall, **`74.4%` MTP accept**, `06b4b56e`), `0`-bit `T=0` parity (`c=1` & `c=4`); `unanimis` `04b0a2bc` |
| **`v0.10.0`** | **W4A8 MoE Prefill** + **`m16n8k16` TC QSA** + `prefill_chunk=2048` + Multi-GEMV Decode + Grouped-GEMV Prefetch + Dirty-Only Page-Table Sync (`--spec off`) | `305 tok/s` (`0.42 s`) | **`917 tok/s`** (`1.09 s`) | **`1,084 tok/s`** (`3.79 s`) | `1,150–1,296 tok/s` | `69.8 tok/s` (`76.1` @ 1K, `78.1` srv @ 127t, `67.9` @ 32K srv / `71.0` cli) | `95.1 tok/s` @ 1K (`81.9` @ 4K; `127t` SSE spread `181.1` / `118.2` cli) | **`64.2 tok/s`** (**`62.8`** @ `c=16`) | **`+18.9%` 4K prefill** (`1,084` vs `912`), **`+13.8%` 32K prefill** (`856` tok/s / `39.66 s` vs `752` / `45.14 s`), `55 GiB` avail RAM (`--kv-budget-gb 14`); `unanimis` `fb25d0c4` / `2df5e11c` |
| **`v0.10.0`** | **W4A8 MoE Prefill** + **TC QSA** + `prefill_chunk=2048` + **Lockstep-Free Async MTP** (`--spec mtp`) | `289 tok/s` (`0.43 s`) | **`921 tok/s`** (`1.06 s`) | **`1,041 tok/s`** (`3.94 s`) | `1,084–1,349 tok/s` | **`81.4 tok/s`** (`82.0` srv, `90.9` srv @ 1K / `89.1` cli, `88.1` srv @ 126t / `175.3` cli SSE spread) | `120.1 tok/s` @ 1K (`97.8` @ 4K; `126t` `282.9` SSE) | **`65.1 tok/s`** (`+7.2%` vs `60.7`) | **`+9.6%` 4K decode & `+18.8%` 4K prefill**, **`96.0%` GSM8K-50** (`48/50`, **`112.8` inc. dec**, **`161.1 s` wall** = `-15.2 s` vs `v0.9.0`), `0` errors; `unanimis` `8a5e036e` / `02a0278a` |
| **`v0.11.0`** | **`<=8`-Row V16 Slicing** + **`grouped_gemv_v16`** + **`R=1` MoE (`L=8`/Union Skip)** + **Fused `hc_up_mix`** + **Sparse QSA TC** + **`cuBLASLt` Autotune (`rows>=128`)** (`--spec off`) | `301 tok/s` (`0.41 s`) | **`984 tok/s`** (`1.02 s`) | **`1,217 tok/s`** (`3.37 s`) | `1,319–1,446 tok/s` | **`71.3 tok/s` srv** (`70.8` cli; `77.6` srv @ 1K; **`79.5` srv @ 125t**; **`69.2` srv @ 32K**) | `126.9 tok/s` @ 1K (`83.6` @ 4K, `142.0` @ 125t) | **`65.6 tok/s`** (**`73.5` @ `c=16`**, `+17.0%`) | **`+12.3%` 4K prefill** (`1,217` vs `1,084`), **`+12.1%` 32K prefill** (`960` / `35.31 s` vs `856` / `39.66 s`), `stator-bench` `c=16` **`119.4`** (`+23.7%`), `52–59 GiB` avail RAM (`--kv-budget-gb 14`); `unanimis` `feba8e8c` / `7f5ebe4e` |
| **`v0.11.0`** | **`<=8`-Row V16 + Sparse QSA TC + 256T GDN + `0.995x` Lt Tune + Fast `W4A8`** + `mtp.layers.0` (`--spec mtp`) | `299 tok/s` (`0.42 s`) | **`947 tok/s`** (`1.06 s`) | **`1,156 tok/s`** (`3.55 s`) | `1,247–1,369 tok/s` | **`82.9 tok/s`** (`80.3` srv; **`92.2` srv @ 1K**; **`93.6` srv @ 126t**) | **`126.5 tok/s` @ 126t** (`118.8` @ 1K, **`113.6` @ 4K**) | `64.8 tok/s` (`24.7` per-stream) | **`+11.0%` 4K prefill & `+6.2%` 126t srv decode**, **`94.0%` GSM8K-50** (`47/50`, **`113.7` inc. dec**, **`160.9 s` wall**), `0`-bit `T=0` `c=1` (`4/4`) & `c=4` (`4/4`) parity; `unanimis` `04daf249` / `44676710` |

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

## Verification & Quality (`v0.11.0`)

- **Build:** `Release` + `-DSTATOR_WERROR=ON` (`sm_121a`, `-j4`, CUDA `13.0.88`): **0 compiler warnings, 0 `nvcc` warnings**.
- **Test Suites:**
  - **`ctest`:** **22/22 PASS** on `spark2` (`61.9 s` — incl. `prop_qwen4_prefill` `336` checks w/ new `P9` sparse QSA TC & `P10` FP8 autotune threshold/tie-break property tests, `prop_nvfp4_kernels` `874` checks, `prop_qwen4_kernels` `87` checks, `prop_batch_longctx`, and `prop_mtp_parity`).
  - **`compute-sanitizer --tool memcheck`:** **0 errors** on `prop_qwen4_prefill` (`336` checks) & `test_qwen4_prefill_mma` (`300` checks) post-final-edit, and **0 errors** across all 10 CUDA suites (`test_qwen4_nvfp4` `308`, `test_qwen4_prefill_mma`, `test_qwen4_cuda_graph`, `test_qwen4_kernels` `331`, `test_qwen4_batch_decode` `618`, `prop_nvfp4_kernels` `874`, `prop_qwen4_prefill`, `prop_qwen4_kernels` `87`, `prop_batch_longctx`, `prop_mtp_parity`) on the pre-margin-tweak build (`0.97f -> 0.995f`).
  - `./scripts/check_kernel_prefixes.sh`: OK. `cuobjdump` audits: **`0` `tcgen05`/`UTMA`** SASS & **`LOCAL: 0`** on `qw4_fp8row_mma.cu.o` post-final-edit (and **`0` `.ftz`** PTX in `qw4_head_screen.cu.o`, **`0` `ULEA+UIADD3.64`** in `qw4_nvfp4_exact.cu.o`, and **`LOCAL: 0`** across all 7 hot `.cu.o` pre-margin-tweak).
- **Golden `KL21` & Speculative Parity (`Qwen4-35B-A3B-NVFP4-Full`, `weight_tier=3`):**
  - `hf-short-top20` (`n=501`): `mean_kl21 = 0.229254`, `top1 = 82.04%`, `top5 = 72.14%`, `conf_miss = 8/312`, `nonfinite = 0` (`PASS`).
  - `hf-long-top20` (`long_architecture`, `n=407`): `mean_kl21 = 0.122955`, `max_kl21 = 3.179548`, `top1 = 82.31%`, `top5 = 78.23%`, `conf_miss = 4/159`, `nonfinite = 0` (`PASS`).
  - **Live `T=0` `off == mtp`:** **`4/4`** exact HTTP match at `c=1` (`spec off == spec mtp`), **`4/4`** exact HTTP match at `c=4` (`spec off == spec mtp` with auto-batch ON AND `4/4` with `STATOR_NO_V08_MTP_AUTO_BATCH=1` vs `off c=1`).
  - **Accuracy (`localeval quality`):** **`GSM8K-50` = `0.940` (`47/50` `gsm8k_flexible`, `0` truncated, `0` errors, **`160.9 s` wall**, **`113.7 tok/s` inc. decode**, `unanimis` `44676710`)**.
- **Memory & Thermal Envelope (`spark2` GB10):** `52–59 GiB` OS RAM available during `stator-serve` (`20.241 GiB` wired + `19.074 GiB` unwired PLE, `--kv-budget-gb 14`, `earlyoom` active), GPU `2398–2405 MHz`, `47–60 °C`, `12.73–16.24 W` idle/post-call draw. `v0.11.0` rollback flags: `STATOR_NO_V11_B16_GEMV=1`, `STATOR_NO_V11_GROUPED_V16=1`, `STATOR_NO_V11_R1_MOE_TUNING=1`, `STATOR_NO_V11_W4A8_FAST=1`, `STATOR_NO_V11_HC_FUSE=1`, `STATOR_NO_V11_ATTN_MULTI=1`, `STATOR_NO_V11_QSA_SPARSE_TC=1`, `STATOR_NO_V11_FP8_AUTOTUNE=1`, `STATOR_NO_V11_GDN_FAST=1`.

---

## Build & Run

```bash
./scripts/check_kernel_prefixes.sh
./scripts/spark_sync_build.sh   # builds Release -DSTATOR_WERROR=ON (-j4 via fleetq) & runs 22/22 ctest

# Offline calibrated Full-NVFP4 repack (trunk dense/HC/shared + MTP + pre-stacked routed experts; index_qk in FP8_PerRow)
PYTHONPATH=. uv run --with numpy --with blake3 --with xxhash \
  python tools/packers/qwen4/requant_nvfp4.py --calibrated --include-mtp --nvfp4-dense --nvfp4-mtp \
  /mnt/models/stator/qwen4-35b-a3b-nvfp4.stator -o /mnt/models/stator/qwen4-35b-a3b-nvfp4-full.stator

./build/stator-serve \
  --model /mnt/models/stator/qwen4-35b-a3b-nvfp4-full.stator \
  --tokenizer-dir /mnt/models/stator/Qwen4-35B-A3B-FP8 \
  --served-model-name qwen4-35b-a3b-nvfp4-full \
  --prefault-unwired --kv-budget-gb 24 --max-model-len 65536 --max-batch 16 \
  --ssd-cache-dir /path/to/ssd-cache --spec mtp --host 0.0.0.0 --port 8091
```

See [docs/plans/2026-12-05-stator-architecture.md](docs/plans/2026-12-05-stator-architecture.md), [docs/plans/2026-12-05-gb10-roofline-and-roadmap.md](docs/plans/2026-12-05-gb10-roofline-and-roadmap.md), and [STATE.md](STATE.md) for full architecture and roadmap details.
