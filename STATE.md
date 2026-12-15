# `stator` — Working State

**Updated:** 2026-12-15 (`v0.23.0` shipped — `TP=1` verified on `spark2` + `2× GB10 TP=2` ConnectX-7 RoCEv2 verified live on `spark1 + spark2`)

## Current Focus
- **`v0.23.0` shipped & verified** on `main` (`dd53e0a` + docs/chart): native `libibverbs` dual-HCA ConnectX-7 RoCEv2 collective (`RoceCollective`), `Qwen4-35B-A3B` `TP=2` sharding + vocab-parallel `lm_head` + CUDA-Graph lockstep rank-0/rank-1 runtime (`10.51–10.74 GiB/rank` wired, coexisting with standing `spark1-vllm` `34 GB` & `spark2-vllm` `38 GB`), plus opt-in `STATOR_V23_TREE_SPEC=1` and `STATOR_V23_W4A4_DENSE=1`.
- **Headline `v0.23.0` `2× GB10 TP=2` RoCEv2 (`spark1` Rank 0 + `spark2` Rank 1, `rocep1s0f0,roceP2p1s0f0`):**
  - **RoCEv2 Microbench (`fleetq #18866`):** `4 KB` CUDA-Graph AllReduce **`13.10 / 13.17 µs`** (`12.24 µs` min); `16 MB` dual-HCA striped **`9.785 GB/s`**.
  - **Short/Medium Prefill (`--spec off` / `--spec mtp`):** `124t` **`1,582 tok/s` (`0.08 s` TTFT, `+118%` vs `TP=1`)** / **`1,482 tok/s` (`0.08 s`, `+122%`)**; `1,004t` **`3,892 tok/s` (`0.26 s`, `+33%`)** / `3,518 tok/s`; raw `stator-bench` `4K` **`6,192.1 / 6,198.7 tok/s`** (`off`) & **`6,168.1 / 6,143.8`** (`mtp`), `1K` **`5,545.0`** (`off`).
  - **Decode `c=1` (`--spec mtp`):** raw `stator-bench` **`303.3` (`128`)**, **`280.4 / 305.6` (`1K`, `+15.7%` vs `TP=1` `264.2`)**, **`302.5 / 295.1` (`4K`, `+30.5%` vs `TP=1` `231.8`)**, **`287.1 / 271.4` (`32K`, `+17.2%` vs `TP=1` `244.9`)**; `localeval` `126t` **`174.8`** (**`241.0` peak**, `283.6` max), `32K` **`113.7`** (**`206.6` peak**, `293.1` max), `1K` `111.1`, `4K` `95.3`; live `T=0` `code_refactor` **`184.2 tok/s` (`1.92x`)** (`off` `95.8–100.4`, `+7–8%` raw vs `TP=1`).
  - **Batch (`--spec off` / `--spec mtp`):** `localeval` `4s` = **`165.7`** (`+28.0%`) / **`162.5`** (`+23.2%`), **`16s` = `244.9` (`+49.9%` vs `TP=1` `163.4`) / `245.1` (`+46.9%` vs `TP=1` `166.9`)**; raw `c=16` `--spec mtp` **`375.5 / 364.7`** (`128`, `+60.1%` vs `v0.22.0`), **`320.4 / 333.2`** (`1K`, `+79.7%` vs `v0.22.0`), **`196.2 / 198.1`** (`4K`).
  - **Quality & Parity:** `TP=2 KL21` (`n=501 / 407`, `--top-k 20`): **`short 0.208399` (`<= 0.215`)**, **`long 0.117944` (`<= 0.130`)**, `0` nonfinite; `TP=2` `GSM8K-50` = **`0.940` (`47/50`, `0` err, `0.15 s` TTFT, `134.5` inc. dec)**; `TP=2` & `TP=1` `T=0` HTTP `off == mtp`: **`4/4`** exact (`0` byte diff).
- **Headline `v0.23.0` `TP=1` (`spark2` GB10):**
  - `--spec off`: `4K` **`5,644 tok/s`** (`0.73 s`), **`32K` (`33,843t`) `5,787 tok/s` (`5.85 s` TTFT, `5.82 s` rep2)**; `KL21` `short 0.213674` / `long 0.115128` (identical to `v0.22.0`).
  - `--spec mtp`: `126t` **`177.8 tok/s`** (`246.9` peak), `4K` **`5,582 tok/s`** (`+7.6%` vs `v0.22.0`), `32K` **`5,692 tok/s`**, decode `107.9` (`176.4` peak); `T=0` `code_refactor` **`182.9 tok/s` (`1.98x`)**.

## Completed & Key Decisions (`v0.23.0`)
- **Landed Default (`--tp 2`, live rollback `STATOR_NO_V23_TP2_GRAPHS=1`):**
  1. **Dual-HCA RoCEv2 Collective (`src/cuda/collective_roce*`):** Registered RDMA buffers, 4-HCA dual-rail striping, `%globaltimer` forward-delta watchdog accumulator (workaround for NVIDIA host wall-clock re-sync), `__stcg`/`__ldcv` + `tid==0` `__threadfence_system()` + `st.release.sys` (avoiding GB10 `.STRONG.SYS` `2,414 µs` penalty), and CUDA-Graph-safe `record_broadcast`/`record_allreduce` (`13.10 µs` 4 KB AllReduce, `9.785 GB/s` 16 MB).
  2. **Qwen4 `TP=2` Engine & CLI (`qwen4_tp*`, `qw4_tp_exact.cu`, `bundle_mmap::release_wired()`, `qwen4_graph.cpp`):** Shards attention/GDN/MLP/MoE weights across 2 ranks, releases full `20.24 GiB` staging slab after sharding (`10.51–10.74 GiB/rank` wired), vocab-parallel `lm_head` + `broadcast_bytes`, and headless Rank 1 lockstep worker loop.
- **Gated Opt-In Features (Default OFF per ABBA Evidence):**
  1. **`TREE_SPEC` (`STATOR_V23_TREE_SPEC=1`, `STATOR_NO_V23_TREE_SPEC=1`):** Confidence-adaptive speculative token-tree verifier (`R <= 8`). Improved `GSM8K-50` to **`0.960` (`48/50`)** (`223/223` real-35B `prop_mtp_parity`), but paired ABBA showed `-8.3%..-16.3%` HTTP decode regression on single GB10 due to extra tree branching/verify overhead; kept opt-in (`8c0e95c`).
  2. **`W4A4_DENSE` (`STATOR_V23_W4A4_DENSE=1`, `STATOR_NO_V23_W4A4_DENSE=1`):** `sm_121a` `mxf4nvf4` `W4A4` dense prefill GEMM (`171.1 TFLOPS` prequant, `KL21` `0.0202` `T=2` / `0.0528` `T=1`, `24/24` `prop_nvfp4_dense_mma`). Stacked with `MXF4_TERMS=1` gave `+2.86%` at `4K`, but standalone ABBA lost `-1.97%` (`T=1` unfuses `gdn_rmsnorm_gated_fp8_v21`) and `-4.88%` (`T=2` slower than FP8); kept opt-in (`dd53e0a`).
- **Verification & Telemetry (`spark1` + `spark2`):**
  - Clean Release (`-DSTATOR_WERROR=ON -j4`, `sm_121a`, CUDA `13.0.88`) on both Sparks (`#18929`, `#18930`): `0` warnings; `./scripts/check_kernel_prefixes.sh`: OK.
  - **`ctest`: `27/27 PASS` (`136.83 s`)**; **`prop_qwen4_tp2`: `455/455 PASS`**; **`prop_mtp_parity --gpu`: `223/223 PASS`**; `cuobjdump`: `REG <= 122`, `STACK:0 LOCAL:0`, `0` `tcgen05`/TMEM; `compute-sanitizer` `memcheck` `0` errors & `racecheck` `0` hazards across all `v23` suites + 2-Spark RoCEv2 (`#18843`).
  - Live `TP=2` memory/telemetry (`--kv-budget-gb 14`, standing `vllm` services UP): `spark1` `47.9–48.7 GiB` free, `spark2` `49.6–50.2 GiB` free, `earlyoom active`, `42–66 °C`, `10.72–15.45 W`, `2392–2411 MHz`.
  - `localeval` `unanimis` runs: `e56f15f3` (`v23-tp1-off`), `f05e8189` (`v23-tp1-mtp`), `82f77e78` (`v23-tp2-off`), `481e0c17` (`v23-tp2-mtp`), `fc5e4dba` (`v23-tp2-mtp-gsm8k50`), `184738a5` (`v23-tree-spec gsm8k50 = 0.960`).
- **Prior Baseline:** `v0.22.0` (`627d8eb`).

## Next Steps
- **Reduce `TP=2` per-step RoCE latency overhead for `c=1` HTTP `4K–32K`:** `TP=2` lifted raw prefill (`6,199 tok/s` 4K), raw `c=1` MTP decode (`+15.7%..+30.5%`, `305.6 tok/s`), short HTTP prefill (`+118%..+122%`, `0.08 s` TTFT), and `c=16` HTTP (`+46.9%..+49.9%`, `245.1 tok/s`), while HTTP `c=1` `--spec off` decode (`90–120 tok/s`) is limited by `2` AllReduces × `40` layers (`80` × `~13.1 µs` = `~1.05 ms`/step RoCE barrier floor) + HTTP rank-0 scheduling. Next gains come from coalescing/fusing layer AllReduces where residual/norm structure permits, pipelining draft/verify communication, or multi-token EAGLE/DFlash drafting to amortize per-step AllReduce latency over higher `eff tok/step`.
