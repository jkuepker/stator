# `stator` — Working State

**Updated:** 2026-12-28 (`NemoChonk-Nano-95B-A7B-Preview` Wave 3+4 live-verified on BOTH **`1× GB10 TP=1`** (`4K prefill 3,297 / marg 4,143`, `16K 3,103`, `MTP3 75.9 / GSM8K 76.8`, `C=4 105.9 tok/s`, `off 55.4`, `0.960` GSM8K-25, `3/3` 0-bit parity) and **`2× GB10 TP=2`** (`4K prefill 4,757 / marg 5,508`, `16K 4,307`, `MTP3 125.7 / 117.1–118.9 / peak 273.6 / GSM8K 127.5`, `C=4 169.9 tok/s`, `off 89.5`, `0.960` GSM8K-25, `3/3` 0-bit parity) — beating `tonyd2wild` `E32` on decode, prefill, and `C=4` concurrency!)

## Current Focus
- **`NemoChonk-Nano-95B-A7B-Preview` (`ModelFamily::NemoChonk = 5`, `nc_*`) — Wave 3+4 (Tensor Core Prefill, 2-Bit Screened MTP `lm_head`, Occupancy-Tuned INT4 GEMV, Ragged Batched Prefill + Continuous Batching):**
  - **Implemented Optimizations (`TP=1` & `TP=2`):**
    1. **Grouped MoE Prefill `kBM=128, kBN=128, kBK=32` (`nc_dsa_moe.hpp`, `nc_prefill_mma.cu`, `nc_backend.cpp`, `nc_graph.cpp`):** BF16 `inter`/`part` (`190 MiB` at `R=2048`, `381 MiB` at `R=4096`), single-pass Stage-2 MMA, `2`-stage `cp.async` A + register-prefetched MXFP4 B with integer E2M1->BF16 (`40 KiB` SMEM, `REG:128 STACK:0 LOCAL:0`, `2 CTAs/SM`), `default_prefill_chunk=4096` + `moe_cap=448 MiB`, eliminating the `3.7×` MoE weight re-reads found by `nsys` (`4K` MoE S1+S2 cut from `~1,521 ms → ~210 ms`).
    2. **Tensor Core DSA MQA & Chunkwise WY GDP Prefill (`nc_dsa_gdp_prefill.{hpp,cu}`, `prop_nc_prefill.cu`):** `nc_dsa_mqa_prefill_mma` (`m16n8k16` Flash-MQA-16/8, 1 CTA/tok, hardware `cvt.rn.f16x2.e4m3x2`, `9.7×` faster than SIMT `kHG=2`: `500.6 → 51.8 ms`) + `nc_gdp_householder_prefill_wy` (3-stage CUDA-Graph-safe `BT=16` WY prefill with TF32 `m16n8k8` prep + FP32 `(I+L)^{-1}` + BF16 `m16n8k16` scan, `3.0×` faster: `365.2 → 121.6 ms`). Rollbacks: `STATOR_NO_NC_DSA_PREFILL_MMA=1`, `STATOR_NO_NC_GDP_PREFILL_WY=1`.
    3. **2-Bit Symmetric MTP Draft `lm_head` Screener + Occupancy-Tuned INT4-g32 Decode GEMV (`nc_linear.{hpp,exact.cu}`, `nc_weights.{hpp,cpp}`):** Load-time 2-bit `output_q2` + `launch_nc_lmhead_screen_int4_draft` (`0.84 ms` screen + `0.15 ms` exact INT4-g32 top-512 rescore = `0.99 ms` vs `2.07 ms` full INT4 `lm_head`, `2.1×` faster per draft, `100%` recall in tests; rollback `STATOR_NO_NC_MTP_HEAD_SCREEN=1`). Hoisted INT4 nibble unpack (`nc_u4_to_f32` zero `I2F`), bank-conflict-free XOR-swizzled SMEM `s_x`, and INT4 `rw<=2` cap fixing `M=1` `REG:214 → REG:82` (`6 CTAs/SM`).
    4. **CUDA-Graphed Continuous Batching + Ragged Batched Prefill (`nc_graph.cpp`):** `execute_trunk_batch_step` (`step_kind=3`) + `cb_prefill_batch` (`TpCmdKind::CbAdmitBatch`, packs simultaneous incoming prompts into ragged `<=4096`-token prefill chunks) + TP=2 lockstep `CbAdmit/CbAdmitBatch/CbSingleMtp/CbBatchDecode/CbRelease` + fixed `requests_running_` counter across single-seq MTP exits. Rollback: `STATOR_NO_NC_CONT_BATCH=1`.
  - **Build, Static & GPU Gates (`spark1` `#21312` + `spark2` `#21311`, `-DSTATOR_WERROR=ON -j4`, `earlyoom active`):**
    - `0` host / `0` `nvcc` warnings on both Sparks; `./scripts/check_kernel_prefixes.sh` OK (`^nc_`).
    - `cuobjdump` on `libstator_model_nemochonk.a` (both Sparks): **`tcgen05=0`**, **`stack_local_bad=0` (`ALL_STACK_0_LOCAL_0`)**.
    - **`5/5` (`100%`) `ctest -R nc_` PASS on both Sparks** (`5.22–5.69s`): `prop_nc_kernels`, `prop_nc_prefill` (fixed `DevBuf` `logical_size_` bug), `test_nc_config_weights`, `test_nc_forward` (incl. `TP=1` & `TP=2` loopback `C=4` continuous-batching + `cb_prefill_batch` + `requests_running==0` regression tests), `test_nc_kernels`.
  - **Live `1× GB10 TP=1` Wave 4 Verification (`spark1`, `--kv-dtype fp8 --max-batch 4 --max-model-len 65536`, `fleetq #21312`, standing `spark1-architect` UP, `27–28 GiB` avail, `0 B` swap, `2392–2418 MHz`, `42–60°C`, `83 GiB` post-stop):**
    - **Live `T=0` Greedy Parity (`E32 --spec off` vs `E32 --spec mtp --spec-k 3`):** **`3/3` EXACT 0-BIT MATCH**.
    - **`E32 --spec off`** (`a398d6bb`, `fp_c2f215c4f3a7`): Prefill **`1K 2,050 (marg 4,004) / 4K 3,297 (max 3,313, srv 3,382, marg 4,143) / 16K 3,103`** (`2.3–2.4×` Wave 2, beats tonyd2wild `3,208` at 4K!); Decode **`54.6 / 55.4 / 54.6 / 54.0 tok/s`** (srv `55.7`, beats tonyd2wild `52.3`); **`C=4` aggregate `98.2 tok/s`** (`TTFT 1.08s`).
    - **`E32 --spec mtp -k 3`** (`515c20c2`, `3a1ece4c`, `fp_c2f215c4f3a7`): Prefill `1K 1,950 (marg 4,068) / 4K 3,172 (marg 4,012) / 16K 2,998`; Decode **`75.9` (128t, up to `78.9`, peak `127.0`) / `66.2` / `69.2` / `64.8 tok/s`** (note `14.4%` spread at 16K from nonce acceptance variance); **`C=4` aggregate `105.9 tok/s`** (`TTFT 1.16s`, `34.6/stream`, **`+16.6%` above tonyd2wild `90.8`**!); GSM8K-25 **`0.960`** (`24/25`, `0` trunc, `0` err, `69.1s`, **`76.8 tok/s`**, beats tonyd2wild `71.5`).
  - **Live `2× GB10 TP=2` RoCEv2 Wave 4 Verification (`spark1` + `spark2`, 4-HCA ConnectX-7, `--kv-dtype fp8 --max-batch 4 --max-model-len 65536`, `fleetq #21313`, standing `spark1-architect` + `spark2-coder` UP, `54 / 28 GiB` avail, `0 B` swap, `2398–2411 MHz`, `39–60°C`, `83 / 57 GiB` post-stop, load `68–71s`):**
    - **Live `T=0` Greedy Parity (`E32 --spec off` vs `E32 --spec mtp --spec-k 3`):** **`3/3` EXACT 0-BIT MATCH**.
    - **`E32 --spec off`** (`ffbbe7c9`, `fp_f2cd1a32c46b`): Prefill **`1K 3,372 (marg 5,722) / 4K 4,757 (max 4,774, srv 4,891, marg 5,508) / 16K 4,307`** (`1.85–1.86×` Wave 2!); Decode **`89.5 / 88.8 / 86.6 / 84.9 tok/s`**; **`C=4` aggregate `160.4 tok/s`** (`TTFT 0.92s`, `56.1/stream`).
    - **`E32 --spec mtp -k 3`** (`fe9208dc`, `ee8df266`, `fp_f2cd1a32c46b`): Prefill `1K 3,168 (marg 5,644) / 4K 4,526 (marg 5,279) / 16K 4,100`; Decode **`125.7 / 110.2 / 117.1 / 118.9 tok/s`** (peak **`273.6 tok/s`**, `11%` spread at 1K/16K from nonce acceptance variance); **`C=4` aggregate `169.9 tok/s`** (`TTFT 0.77s`, `56.9/stream`); GSM8K-25 **`0.960`** (`24/25`, `0` trunc, `0` err, **`39.3s`**, **`127.5 tok/s`**).
  - **Prior Wave 2 (`9eeeeab`, `7f7baef`) — `E32` Hybrid Trunk Quantization + Fused MTP Graph:**
  - **Implemented Enhancements (ported from `tonyd2wild/Mistral5-NemoChonk-Nano-DGX-Spark`, `TP=1` & `TP=2`):**
    1. **IEEE-strict `sm_121a` MSE-clipped asymmetric INT4-g32 kernels (`src/models/nemochonk/kernels/nc_linear.{hpp,exact.cu}`):** Warp-per-group 7-step MSE clip search (`{1.00, 0.96, 0.92, 0.88, 0.84, 0.80, 0.76}` using stored BF16 scale, packed `uint4` + `meta_u32 = bf16(scale) | (zp << 16)`), vectorized `nc_int4_dequant_bf16`, rows-exact G0 `R=1..16` INT4-g32 GEMV (`nc_gemv_exact` + pipelined `nc_gemv_exact_w4`), and mixed-quant `INT4+FP8+BF16` partitioning inside `launch_nc_gemv`.
    2. **Zero-bloat load-time `E32` & `FP8` trunk quantization (`src/models/nemochonk/nc_weights.{hpp,cpp}`, `nc_graph.{hpp,cpp}`):** Default `STATOR_NC_TRUNK_QUANT=e32` (`e32|fp8|bf16`; rollbacks `STATOR_NO_NC_TRUNK_QUANT=1` / `STATOR_NO_NC_TRUNK_FP8=1`). Exact `E32` map: INT4-g32 on GDP `wq/wk/wv/wo_gate/wo`, Dense `w1/w2`, Shared `w1/w2` (trunk+MTP), `mtp.lin`, row-sharded `lm_head`; per-row FP8 on DSA `wq/wk/wv/wo`, `idx_wq_b/wk`, MoE latent `down/up`; BF16/F32 kept for router, decay/beta, conv1d, embed, norms, biases, wide-res logits, routed MXFP4. Streamed in `<= 64 MiB` GPU row strips (zero dead BF16 copies); prefill `M>16` reuses one `dequant_buf` -> `nc_bf16_gemm_lt` (`lm_head` always uses chunked `launch_nc_gemv`). `build_fp` / `system_fingerprint` salted by weight tier (`e32+mxfp4_g32` / `fp8+mxfp4_g32` / `bf16+mxfp4_g32`).
    3. **Fused single-CUDA-graph MTP (`src/models/nemochonk/nc_graph.cpp`):** Captures full `run_mtp_step` (depth-0 catch-up + all `k_eff` device-chained drafts) into one `cudaGraphExec_t` (`step_kind=2`, eager fallback across `index_topk` dense→sparse boundary; rollback `STATOR_NO_NC_MTP_GRAPH=1`), plus fixed dead `STATOR_NO_NC_MTP_CHAIN=1` rollback and added `STATOR_NC_PROFILE=1` phase timing. All new flags cross-checked in TP=2 peer handshake.
  - **Build, Static & GPU Gates (`spark1` `#21265` + `spark2` `#21266`, `-DSTATOR_WERROR=ON -j4`, `earlyoom active`):**
    - `0` host / `0` `nvcc` warnings on both Sparks; `./scripts/check_kernel_prefixes.sh` OK (`^nc_`).
    - `cuobjdump` on `libstator_model_nemochonk.a` (both Sparks): **`tcgen05=0`**, **`stack_local_bad=0` (`ALL_STACK_0_LOCAL_0`)** (fixed initial `STACK:8/16` in 3 legacy INT4 GEMV instantiations via `#pragma unroll 1` + `__launch_bounds__(kGvThreads, 1)`).
    - **`67/67` `ctest` PASS on both Sparks** (`66 passed, 1 skipped` `prop_qwen4_dflash_parity`, `0 failed`): `prop_nc_kernels` (`13/13`), `test_nc_config_weights` (`1,673/1,673`), `test_nc_forward` (`201/201`, incl. `Bf16`/`Fp8`/`E32` golden, `chunk=4`/`chunk=24` parity, CUDA Graph == eager, fused MTP graph == eager == no-chain, `TP1 vs TP2 e32 cos=0.999962`), `test_nc_kernels` (`62/62`, incl. INT4 quant/dequant 0-bit & MSE-opt, G0 `R=1..16` 0-bit, W4==legacy 0-bit, mixed `INT4+FP8+BF16` == separate 0-bit).
  - **Live `2× GB10 TP=2` RoCEv2 Verification (`spark1` + `spark2`, 4-HCA ConnectX-7, `--kv-dtype fp8 --max-batch 4 --max-model-len 65536`, `fleetq #21270`, standing `spark1-architect` + `spark2-coder` kept UP):**
    - **Memory & Thermals:** `E32` live avail `spark1 55 GiB` / `spark2 29 GiB` (`+2–3 GiB/rank` headroom vs BF16's `52–53 / 26–27 GiB`; `0B / 36Ki` swap; returned to `83 / 57 GiB` after stop), `FP8` `54 / 27 GiB`, load+quantize `73s`, `2392–2411 MHz`, `41–45°C`.
    - **Live `T=0` Greedy Parity (`E32 --spec off` vs `E32 --spec mtp --spec-k 3`, 3 prompts × 128 tok):** **`3/3` EXACT 0-BIT MATCH**.
    - **Official `localeval speed` (`128 / 1K / 4K / 16K`, `gen=128`, `reps=3`) & `quality` (`gsm8k:25 --pin-gsm8k --structured none --max-tokens 8192`):**
      - **BF16 v1 `--spec off`** (`672beccd`): Prefill `1K 2,656 (marg 3,904) / 4K 2,611 / 16K 2,359`; Decode **`44.8 / 44.2 / 44.0 / 43.7 tok/s`**.
      - **BF16 v1 `--spec mtp -k 3`** (`00636e86`, `c83d198d`): Prefill `1K 2,325 (marg 3,833) / 4K 2,429 / 16K 2,235`; Decode **`55.9 / 57.0 / 56.0 / 57.4 tok/s`** (peak `74.3–88.1` / `101.5`); GSM8K-25 **`0.960`** (`24/25`, `58.6s`, `64.5 tok/s`, accept `50.8%` / `2.52 tok/step`).
      - **FP8 `--spec mtp -k 3`** (`6f418582`, `98ec6981`, `fp_da9508b8f7c9`): Prefill `1K 2,384 (marg 3,547) / 4K 2,376 / 16K 2,206`; Decode **`90.1 / 94.3 / 83.4 / 93.3 tok/s`** (`+49% to +65%` vs BF16 MTP3; peak `124.6–164.1` / `198.4`); GSM8K-25 **`0.960`** (`24/25`, `0` trunc, `0` err, `41.0s`, `101.1 tok/s`, accept `50.6%` / `2.51 tok/step`).
      - **E32 `--spec off`** (`d5e7eb6c`, `fp_f2cd1a32c46b`): Prefill `1K 2,551 (marg 3,604) / 4K 2,576 / 16K 2,316`; Decode **`89.4 / 88.7 / 86.6 / 84.9 tok/s`** (**`1.94× – 2.01×`** vs BF16 off, `< 0.5%` spread, zero prefill regression).
      - **E32 `--spec mtp -k 3` (new default)** (`5c20139d`, `b8a15ced`, `fp_f2cd1a32c46b`): Prefill `1K 2,408 (marg 3,498) / 4K 2,424 / 16K 2,210`; Decode **`115.5 / 92.6 / 108.0 / 102.7 tok/s`** (**`1.62× – 2.07×`** vs BF16 MTP3; peak `143.3–198.1` / **`250.0 tok/s`**; note `13–18%` MTP rep spread from nonce acceptance variance); GSM8K-25 **`0.960`** (`24/25`, `0` trunc, `0` err, **`35.0s`**, **`120.0 tok/s`**, accept `49.3%` / `2.47 tok/step`).
    - **Staged 95B Bundles:** `spark1:/mnt/models/stator/nemochonk-95b/{tp1.stator (55.68 GiB), rank0.stator (28.04 GiB), tekken.json}` and `spark2:/home/nvidia/code/stator/.worktrees/nc-models/{rank1.stator (28.04 GiB), tekken.json}` (`spark2` uses local NVMe because `spark2:/mnt/models` NFS is wedged).
  - **Live `1× GB10 TP=1` Verification (`spark1`, `--kv-dtype fp8 --max-batch 4 --max-model-len 65536`, `fleetq #21275`, standing `spark1-architect` kept UP, `2392–2398 MHz`, `41–44°C`, `0 B` swap, load `146–151s`):**
    - **Memory Savings:** `E32` leaves **`29–30 GiB` avail** (`+6 GiB` vs BF16's `23–24 GiB`; `FP8` `27 GiB`), returning to `83 GiB` after stop.
    - **Live `T=0` Greedy Parity (`E32 --spec off` vs `E32 --spec mtp --spec-k 3`, 3 prompts × 128 tok):** **`3/3` EXACT 0-BIT MATCH**.
    - **Official `localeval speed` (`128 / 1K / 4K / 16K`, `gen=128`, `reps=3`) & `quality` (`gsm8k:25 --pin-gsm8k --structured none --max-tokens 8192`):**
      - **BF16 `--spec off`** (`e4f471b1`, `fp_7ab375630881`): Prefill `1K 1,562 (marg 2,429) / 4K 1,485 / 16K 1,359`; Decode **`24.6 / 24.5 / 24.4 / 24.3 tok/s`** (`< 0.5%` spread).
      - **BF16 `--spec mtp -k 3`** (`4911f01d`, `fp_7ab375630881`): Prefill `1K 1,448 (marg 2,354) / 4K 1,408 / 16K 1,294`; Decode **`32.7 / 32.5 / 32.3 / 31.0 tok/s`** (peak `37.0–47.5` / `58.0`).
      - **FP8 `--spec mtp -k 3`** (`cb138382`, `fp_9a38bd5c8578`): Prefill `1K 1,416 (marg 2,279) / 4K 1,381 / 16K 1,261`; Decode **`52.6 / 53.7 / 45.7 / 48.8 tok/s`** (`+41% to +65%` vs BF16 MTP3; peak `62.4–76.2` / `89.2`).
      - **E32 `--spec off`** (`0828f483`, `fp_c2f215c4f3a7`): Prefill `1K 1,537 (marg 2,375) / 4K 1,456 / 16K 1,330`; Decode **`55.0 / 54.5 / 53.7 / 53.2 tok/s`** (**`2.19× – 2.24×`** vs BF16 off; beats tonyd2wild vLLM `E32` `52.3 tok/s` non-spec).
      - **E32 `--spec mtp -k 3` (default)** (`6f9a03a0`, `48b32f81`, `fp_c2f215c4f3a7`): Prefill `1K 1,452 (marg 2,282) / 4K 1,393 / 16K 1,267`; Decode **`66.5 / 62.9 / 66.8 / 60.2 tok/s`** (**`1.94× – 2.07×`** vs BF16 MTP3; peak `98.9–112.5` / `117.2`); GSM8K-25 **`0.960`** (`24/25`, `0` trunc, `0` err, `59.3s`, **`71.2 tok/s`**, accept `3,049 / 6,168` = `49.4%` / `2.48 tok/step`).
  - **Next NemoChonk Optimization Wave (Wave 3):**
    1. FP8/INT4 Tensor Core prefill (biggest remaining gap: `1.3–1.5K` `TP=1` / `2.2–2.6K` `TP=2` BF16 cuBLASLt vs tonyd2wild vLLM `3.2–3.3K` & `spark.cu` `~8.9K`).
    2. Mode B (`T > 0`) speculative rejection sampling for MTP (Mistral recommends `T=1.0`; currently MTP is greedy-only).
    3. Multi-sequence continuous batching (`max_batch > 1`) + radix/SSD prefix cache integration.
    4. Optional: EAGLE-3 drafter support (tonyd2wild's newer `spark.cu` path).
- **Engine Parity & Armature Sync (`4cc4895`, `af108c2`, `77325e8`, `479361e`, `d1a8a6b`):**
  - Updated `AGENTS.md` Spark standing roles (`spark1-architect` / `spark2-coder`) and pushed `main` (`4cc4895`).
  - Bumped `third_party/armature` `3d71ff1 -> 42f8fbb` (Wave 4 `SsdStore` parity, `af108c2`), verified clean `-DSTATOR_WERROR=ON` + `67/67` `ctest` on both Sparks.
  - Fixed `Qwen4` `--no-cuda-graphs` (`77325e8`, `479361e`, `d1a8a6b`): `Qwen4Engine::Impl::graphs_on()`, `Qwen4BatchDecodeRunner::run_step(..., allow_graphs)`, `/server_info` `cuda_graphs_on`, plus GPU property test `prop_batch_allow_graphs_flag`.
  - Reconciled `Muse-Glimmer` `enable_thinking=false` (confirmed fixed in `armature` `muse_glimmer_template.cpp`, live `#20488` + Track 1 8/8 pass).

## Prior Milestone: `Muse-Glimmer-1.5-30B-NVFP4` Wave G11–G13 (`main @ 52c6030`)
- **`Muse-Glimmer-1.5-30B-NVFP4` (`ModelFamily::MuseGlimmer`, `mg_*`) Wave G11 + G12 + G13 live 2-node `TP=2` verified (`spark1` + `spark2`, 4-HCA RoCEv2, `fleetq #20847 / #20848`):**
  - **Live 2-Node `TP=2` Results (`4-HCA`, `earlyoom active`, `67 / 40 GiB` avail during run, `2392–2450 MHz, 41–64°C`):**
    1. **Real 4-HCA ConnectX-7 RoCEv2 CTA-Cap Sweep (`#20847`, `res_norm_bf16_R32_d6656_T1_rz64` graph):** **`cap=4: 65.81 µs`** (`6.473 GB/s`, `4 KB 12.34 µs`, `16 MB 21.70 GB/s`, `verify=PASS`) | `cap=6: 66.45 µs` | `cap=8: 67.46 µs` | `cap=48: 69.02 µs` — confirms `ST_ROCE_BF16_STAGE_MAX_CTAS=4` saves **`-3.21 µs/AR` (`-0.334 ms/step` across `104` ARs)** over real ConnectX-7 hardware.
    2. **Live `T=0` Greedy Parity (`#20848`, 3 prompts × 128 tok, `STATOR_NO_MG_TREE_ATTN_MMA=1`):** `--spec dflash` (all Wave G11+G12+G13 ON) vs `--spec off` (`22.2 tok/s → 53.5/72.4/99.6 tok/s`): **`3/3` exact 0-bit match**. (`g12_attn_fast=1` vs strict `g12_attn_fast=0`: `0/3`, expected 1-ulp BF16 tiebreak from fast-math `ex2.approx`.)
    3. **Live `TP=2` Prefill (`localeval speed`, `1K–32K`, `reps=2`):**
       - **Default (`chunk=2048`, unanimis `6a0ee0bd-41a5-42a9-8c9d-41e623421425`, vs Wave G10 `d81e2754`):** `1K 3,070` (`+1.5%`, TTFT `0.33s`) | `4K 3,699` (**`+3.2%`**, marg `3,969`, `+4.1%`) | `8K 3,733` (`+0.2%`, peak `3,819`) | **`16K 3,799`** (**`+2.0%`**, marg `3,870`, `+3.9%`, TTFT `4.30s`) | **`32K 3,683`** (**`+3.0%`**, marg `3,578`, `+3.9%`, TTFT **`9.03s` vs `9.31s`**, `-0.28s`). *(Note: `< 10%` flagged noise by `localeval compare`, though 4K–32K rep spread is `< 0.5%`.)*
       - **Opt-in `STATOR_MG_G12_PREFILL_CHUNK=4096` (unanimis `e1946da1-47f0-470b-ac15-62fc70f98666`):** `4K 3,703` (marg **`4,136`**, `+8.5%`), `8K 3,795`, `16K 3,775`, `32K 3,603` (`1K 2,828` slower) — kept opt-in.
    4. **Live `TP=2` BetterBench (`--decode --greedy --passes 10`, cold nonce, `80` runs each):**
       - **Promoted default (`g13_adap_r16=0`, fixed `R=32`):** **`84.0 tok/s`** combined | **`update p50 51.8–52.0 ms`** (**`-2.1 ms/step` = `4.0%` faster step cadence vs Wave G10's `54.0–54.1 ms`!**) | **TTFT p50 `203 ms`** (vs Wave G10 `219–226 ms`). Categories: `file_edit 113.9 (5.82)`, `json 100.4 (5.00)`, `summarization 97.7 (5.17)`, `math 92.0 (4.89)`, `code 82.4 (4.17)`, `chat 70.7 (3.74)`, `prose 70.5 (3.66)`, `reasoning 62.6 (3.25)`.
       - **Demoted to opt-in (`g13_adap_r16=1`):** `79.6 tok/s` (`-4.4 tok/s`, update p50 `50.3–50.7 ms` only `-1.4 ms` faster while losing `-0.4 to -0.68 tok/upd`). Flipped `STATOR_MG_G13_ADAPTIVE_R16=1` to opt-in (default OFF) with calibrated `50.6/52.0 ms` defaults.
  - **Wave G12 (Prefill Speed — `ab4de2d`, `154651b`, `f744cb1`, `d725c95`, `25506ab`, `4b34aaa`, `9e71e3d`):**
    1. **`kGKt=2` multi-k-tile `cp.async` MXF4 GEMM (`mg_prefill_mxf4.{hpp,cu}`):** Double-buffered `kGKt=2` K-tile staging in `mg_nvfp4_mxf4_gemm_kernel` (0-bit identical). GB10 measured (`fleetq #20796`, quiet GPU `2398 MHz, 52°C`): `q/gate_proj TP1 M=2048` **`190.5 TFLOPS`** (`0.586 ms`, `2.17×` vs cuBLASLt), `mlp gate/up TP2 M=2048` **`175.3 TFLOPS`** (`1.553 ms`, `2.41×`), `down_proj TP2 M=2048` **`170.0 TFLOPS`** (`1.601 ms`, `2.13×`), `o_proj TP2 M=512` **`148.2 TFLOPS`** (`0.094 ms`, `3.54×`).
    2. **Fast-math MUFU GQA Prefill Attention + Fused `attn_gate` (`mg_prefill_attn.hpp`, NEW `mg_prefill_attn_mma.cu`, `mg_graph.cpp`):** Separate `_mma.cu` compilation unit (`--use_fast_math`, keeping `mg_prefill_attn.cu` IEEE-strict) using SM121 `ex2.approx.ftz.f32` + `rcp.approx.ftz.f32` and optional fused `gate_bf16` sigmoid epilogue. GB10 measured (`#20796`): `swa_mma` `T=1024 hist=0` **`0.326 → 0.256 ms` (`1.27×`)**, `T=2048 hist=2048` **`1.439 → 1.145 ms` (`1.26×`)**; `full_mma` `T=2048 pos0=0` **`0.945 → 0.750 ms` (`1.26×`)**; `0` bad elements / `8.39M`, max diff `0.00391` ungated / `0.00781` gated.
    3. **Fused prefill `qkvg` & `gate_up_swiglu` (`mg_prefill_mxf4.{hpp,cu}`, `mg_graph.cpp`) — OPT-IN (default OFF):** 0-bit-verified kernels (`STACK:0 LOCAL:0`, `gate_up` clamped to `kCfg64`/`kCfg32`, `kMgMxf4NumKernels=77`) kept in tree behind `STATOR_MG_G12_PREFILL_QKVG=1` and `STATOR_MG_G12_PREFILL_GATE_UP=1` because they currently use `kGKt=1`, making `qkvg` `0.87×` slower (`1.262 ms` vs `1.095 ms` at `M=2048`) than `4×` `kGKt=2` `mg_nvfp4_prefill_mxf4_gemm`.
    4. **Prefill chunk tuning (`mg_graph.cpp`):** `STATOR_MG_G12_PREFILL_CHUNK=N` (clamped `[16, 4096]`, e.g., `4096` for `mb=2048` microbatches).
  - **Wave G13 (Decode Speed — `5c3bfc0`, `33ba870`, `25506ab`, `4b34aaa`):**
    1. **DFlash-2 `T=2` `auto_cfg` recalibration + fused `conv1_rmsnorm+mxf4_quant` (`mg_dflash_mxf4.{hpp,cu}`, `mg_dflash.cpp`):** Recalibrated `mg_df_mxf4_auto_cfg` at `T=2` (`cfg 1` for `q|k|v` and `o_proj`; GB10 `#20796`/`#20815`: `q|k|v` `0.3006` vs `0.3088 ms` / `0.2994` vs `0.3289 ms`, `o_proj` `0.2025` vs `0.2085 ms`), plus fused `mg_df_dyn_conv_side1_rmsnorm_mxf4_quant` (`kConvBatch=8`, inline `__ldg(p.nw+c)`, `kMgDfMxf4NumKernels=33`, max regs `115`, `STACK:0 LOCAL:0`, `105/105` checks).
    2. **Deterministic entropy-adaptive `R=16/32` tree budget selector (`mg_tree_spec.{hpp,cpp}`, `mg_graph.cpp`) — OPT-IN (default OFF):** `mg_select_adaptive_tree_budget` (`STATOR_MG_G13_ADAPTIVE_R16=1`, measured defaults `50.6/52.0 ms`, `T24`/`T25` pass) demoted to opt-in after live 10-pass BetterBench showed `-4.4 tok/s` (`79.6` vs `84.0 tok/s`) because `R=16` saves only `~1.4 ms` vs `R=32` while cutting acceptance.
  - **Wave G12 + G13 Gates (`spark1` + `spark2`, `-DSTATOR_WERROR=ON -j4`, `earlyoom active`, `85 GiB` avail):**
    - `0` host / `0` `nvcc` warnings across all 284 targets; `./scripts/check_kernel_prefixes.sh` OK; `cuobjdump` **`tcgen05_count=0`**, **`bad_stack_local=0`** (`STACK:0 LOCAL:0` across ALL `mg_*` and `st_roce_*` kernels).
    - **`25/25 ctest -R "mg_|collective_roce"` PASS** (default G12+G13 ON) + **`11/11` PASS** with all G12+G13 rollback flags OFF.
    - Cross-model review (`local-reviewer`) **APPROVE** (`0` P0/P1).
  - **Wave G12 + G13 Flags (latched once at init, cross-checked in `tp_check_peer` word 10 bits 12..16):**
    - Default ON (rollbacks): `STATOR_NO_MG_G12_PREFILL_ATTN_FAST=1`, `STATOR_NO_MG_G12_PREFILL_ATTN_GATE_FUSE=1`, `STATOR_NO_MG_G13_DF_T2_CFG=1`, `STATOR_NO_MG_G13_DF_CONV1_QUANT=1`.
    - Opt-in / tuning (default OFF): `STATOR_MG_G12_PREFILL_CHUNK=<16..4096>`, `STATOR_MG_G12_PREFILL_QKVG=1`, `STATOR_MG_G12_PREFILL_GATE_UP=1`, `STATOR_MG_G13_ADAPTIVE_R16=1` (kill switch `STATOR_NO_MG_G13_ADAPTIVE_R16=1`), `STATOR_MG_G13_R16_MS`, `STATOR_MG_G13_R32_MS`.
  - **Wave G11 Changes (`ff51638` + `5ce10b8` + `08a58b6` + `cada739`):**
    1. **Verify quantizer `rows_zero` + `pad32` + `256x3` + `uint4` zero-fill (`mg_prefill_mxf4.{hpp,cu}`, `mg_graph.cpp`):** Cuts `R=32` quantizer grids from `128 → 33` CTAs (`<1` wave on 48 SMs), vectorizes E2M1 zero-fill to 16 B `uint4`, and adds a `<T, 256, 3>` bucket (`REG:62/66`) for `Il=9984` (`nblk=624`). GB10 measured (`fleetq #20751`, `2392 MHz, 42°C`): `mgp (R=32, K=9984, 52×/step)` **`15.72 → 10.21 µs` (`1.54×`, `-0.287 ms/step`) at `T=1`** and **`26.64 → 14.35 µs` (`1.86×`, `-0.639 ms/step`) at `T=2`**; `x (R=32, K=6656)` `10.24 → 8.19 µs` (`1.25×` `T=1`) / `18.44 → 12.29 µs` (`1.50×` `T=2`).
    2. **Last-layer `final_norm` MXF4 quant fusion (`mg_graph.cpp`):** Fuses the final layer's `final_norm` MXF4 quantization directly into layer 51's `allreduce_o_res_norm` (with `x_discard = w4a4_sure(w->lm_head)`) and reuses it in `enqueue_head_greedy`, eliminating 1 standalone `mg_nvfp4_mxf4_quant_kernel` launch + `[R, 6656]` BF16 round-trip per step.
    3. **DFlash-2 side-0 conv + MXF4 quant fusion & 1-pass `mg_df_mxf4_quant_kernel` (`mg_dflash_mxf4.{hpp,cu}`, `mg_dflash.cpp`):** Eliminates 10 standalone `mg_df_mxf4_quant_kernel` launches + 10 `[16, 6656]` BF16 DRAM round-trips per step (`REG:108 STACK:0 LOCAL:0`) and upgrades `mg_df_mxf4_quant_kernel` (`k <= 12288`) to 1-pass register-resident (`kBPT=1/2/3`, `REG:40–72`). GB10 measured: `10×/step` conv0+quant **`47.6 → 35.0 µs` (`1.36×` `T=1`)** and **`55.2 → 43.0 µs` (`1.28×` `T=2`)**.
    4. **RoCE BF16 stage CTA cap (`default=4`) + combine latency hiding (`collective_roce.{hpp,cpp}`, `collective_roce_exact.cu`):** Runtime-cached `STATOR_ROCE_BF16_STAGE_MAX_CTAS=<1..48>` (default `ST_ROCE_BF16_STAGE_MAX_CTAS=4u`), plus preloading `local` (`p.src`) before `tid==0` `.sys` probes in `st_roce_combine_res_norm*_multi_exact` and `__ldg` / batch-0 `next_w` prefetch across `block_sum256` (`REG:77 STACK:0 LOCAL:0`). GB10 loopback sweep (`res_norm_bf16_R32_d6656_T1_rz64` graph, `104×/step`): `cap=48: 325.7 µs` | `cap=13: 312.3 µs` | `cap=8: 300.5 µs` | `cap=6: 293.5 µs` | **`cap=4: 290.4 µs`** (`-35.2 µs` vs uncapped, `-10.1 µs` vs `cap=8`) | `cap=2: 292.3 µs` | `cap=1: 309.4 µs`.
  - **Wave G11 Gates (`spark1` `fleetq #20750 / #20751 / #20752`, `-DSTATOR_WERROR=ON -j4`, `earlyoom active`, `83 GiB` avail):**
    - `0` host / `0` `nvcc` warnings; `./scripts/check_kernel_prefixes.sh` OK; `cuobjdump` **`tcgen05_count=0`**, **`bad_stack_local=0`** across ALL `mg_*` and `st_roce_*` kernels.
    - **`25/25 ctest -R "mg_|collective_roce"` PASS** (default G11 ON) + **`9/9` PASS** with all G11 rollback flags OFF (`STATOR_NO_MG_G11_QUANT_PAD=1 STATOR_NO_MG_G11_HEAD_QUANT_FUSE=1 STATOR_NO_MG_G11_DF_CONV0_QUANT=1 STATOR_NO_ROCE_G11_STAGE_CAP=1`).
    - Cross-model review (`sonnet`) **APPROVE** (`0` P0/P1; all P2s resolved in `08a58b6`).
  - **Wave G11 Rollback Flags (all latched once at init):** `STATOR_NO_MG_G11_QUANT_PAD=1` (restores `rows_zero=rows_padded`), `STATOR_NO_MG_G11_HEAD_QUANT_FUSE=1`, `STATOR_NO_MG_G11_DF_CONV0_QUANT=1`, `STATOR_NO_ROCE_G11_STAGE_CAP=1` (restores `48` uncapped), `STATOR_ROCE_BF16_STAGE_MAX_CTAS=<1..48>`. *(Note: 0-bit identical internal kernel improvements — `pad32` CTA packing, `256x3` quant bucket, `uint4` zero-fill, 1-pass `mg_df_mxf4_quant_kernel`, and RoCE combine `local`/`__ldg`/`next_w` preloads — are always active without separate flags.)*
- **`Muse-Glimmer-1.5-30B-NVFP4` Wave G1–G10 verified baseline (`main @ 7e22283`):**
  - **Headline Progression (`TP=2`, Standalone BetterBench `5 passes/cat`, greedy, cold nonce, `--decode`):**
    - Wave 3 baseline: **`57.1 tok/s`** | upd p99 `69.2 ms` | TTFT p50 `424 ms`
    - Wave A+B (`BF16 AR`, fused `qkvg`/`gate_up_swiglu`/`lm_head`): **`61.1 tok/s`** | upd p99 `66.7 ms` | TTFT p50 `219 ms`
    - Wave C (`Tree Verify R<=32`, batched MXF4 ingest, `fc` K-shard): **`63.4 tok/s`** | upd p99 `72.3 ms` | TTFT p50 `222 ms`
    - Wave D+E (`tree_nodes=31`, 4-HCA, `T=1` prefill, `7c4fa52`): **`64.7 tok/s`** (`65.5` peak) | upd p99 `72.0 ms` | TTFT p50 `226 ms`
    - Session start (pre-G8): **`79.04 tok/s`** (`g8c_bt1_ht1` `83.02 tok/s`, `p50=59.04 ms`)
    - Wave G8a+G8b (`TpDraftBundleWire`, `TcpControl::sendrecv_small`, rank-1 skip pack, `GateUpSwiglu` `BNW=32`): `79.50 tok/s` (`p50=59.75 ms`, jitter `p99-p10` cut `3×` `6.34 → 2.16 ms`)
    - Wave G9b+G9c (`rdma_ctl=1` RC Verbs control QP + `V6` `CGKT=4 CS32=3 BM32_CTA=0xFF` CTA ring, `81e3537`): **`87.79 tok/s`** (`wtok/upd=4.63`, `gap p10=53.76 / p50=54.57 / p99=56.06 ms`, `GPU BUSY 99.19%`)
    - **Wave G10 (`53896e8` + `477387d` + `7e22283` defaults: fused `|xo|` absmax, BF16 L2 prefetch, `pad32 + rows_zero`, `T=2` `auto_cfg`, batched `conv1_rmsnorm`, sync-free 8-slot `upload_tree` ring, float `propose()`):**
      - **`g10_pure_v6_bt2` (`4ea98f4`, identical flags/kernels to `7e22283` default):** **`89.80 tok/s`** (`wtok/upd=4.60`, `gap p10=53.09 / p50=53.98 / p99=55.58 ms`, **`NSYS_G10 GPU BUSY = 99.84%`**; `summarization 143.6 [6.45]`, `file_edit 128.3 [6.36]`, `math 98.4 [5.26]`, `json 90.9 [4.76]`, `code 85.4 [4.51]`, `reasoning 69.1 [3.68]`, `chat 67.9 [3.56]`, `prose 63.6 [3.44]`).
      - **`g10_final_default` (`7e22283`, zero tuning env vars):** **`81.65 tok/s`** (`wtok/upd=4.28`, `gap p10=53.24 / p50=54.14 / p99=56.11 ms`) — identical step latency (`54.14 vs 53.98 ms`, 0.3%), showing `±4 tok/s` cold-nonce 5-pass `--quick` acceptance variance (3-run `bt2` range: `81.65 / 87.79 / 89.80 tok/s`, mean `86.4 tok/s`).
  - **Quality, Parity & Prefill Gates (Default Binary, `main @ 7e22283`, `fleetq #20506`):**
    - **GSM8K `n=50`:** **`49/50 = 0.980`** (`0` truncated, `0` errors, `138.9 tok/s` incidental decode).
    - **`T=0` Parity (`--spec off` vs `--spec on`, 3 prompts × 128 tok):** `STATOR_NO_MG_TREE_ATTN_MMA=1` (`tree_attn_mma=0`): **`3/3` exact bit-identical match**; default `tree_attn_mma=1`: `0/3` (expected few-ulp `hist_len`-dependent tiling divergence).
    - **`localeval speed` (`1K–32K` prefill, unanimis `d81e2754-12ad-41f2-b8f6-4bf8021b0ea8`):** `1K 3,024` (TTFT `0.34s`, `107.9 tok/s` decode) | `4K 3,583 (marg 3,814)` | `8K 3,724 (marg 3,876)` | `16K 3,724 (marg 3,726)` | `32K 3,577 (marg 3,445, TTFT 9.31s)`.
    - **GB10 Actual Hardware Ceiling (`#20489`):** `cudaMemcpy D2D 512 MiB` = `221.1 GB/s`; read-only `uint4` = `228.6 GB/s`; isolated `V6` kernels hit **`91–101%`** (`mlp_down 223–231`, `gate_up 215.4`, `o_proj 213.6`, `qkvg 209.6`, `lm_head 201.7 GB/s`).
  - **Build, Static & GPU Gates (`spark1` + `spark2`, `-DSTATOR_WERROR=ON -j4`):**
    - `0` host / `0` `nvcc` warnings; `./scripts/check_kernel_prefixes.sh` OK; `cuobjdump` **`tcgen05_count=0`**, **ALL `mg_*` & `st_roce_*` `STACK:0 LOCAL:0`** (incl. batched `mg_df_conv1_rmsnorm_kernel` `REG:143` and `st_roce_combine_res_norm_mxf4_multi_exact` `REG:77–78`).
    - **`25/25 ctest -R "mg_|collective_roce"` PASS** (incl. G10b fused-absmax/`pad32`/`rows_zero` and G10c `T=2` `auto_cfg`/conv1/window tests).
    - **Opus cross-review fixes (`636a813`):** gated `want_mxf4_{body,head}` on `w4a16`, fixed float `zmax` in `propose()` to exclude `tid >= m.V`, added `overlap()` checks in `mg_df_dyn_conv_side1_rmsnorm_exact`, synced comments.
  - **Promoted Wave G10 Defaults & Full Pre-G10 Rollback:**
    - Defaults ON: `tree_nodes=32`, `verify_mxf4_terms=1`, `roce_quant_fuse=1`, `adaptive_tree32=1`, `df_mxf4_body=1`, `df_mxf4_head=1`, `df_mxf4_terms=2`, `df_mxf4_head_terms=2`, `rdma_ctl=1`, `CGKT=4 CS32=3 BM32_CTA=0xFF`, `kRocePadRowsPerCta=32` + `rows_zero=(R+63)&~63`.
    - Rollback to pre-G10 config: `STATOR_MG_ADAPTIVE_TREE32=0 STATOR_MG_TREE_NODES=64 STATOR_MG_DF_MXF4_BODY=0 STATOR_MG_DF_MXF4_HEAD=0 STATOR_MG_DF_MXF4_TERMS=1 STATOR_MG_ROCE_QUANT_FUSE=0`.
    - Additional kill switches: `STATOR_NO_MG_{ADAPTIVE_TREE32,ROCE_QUANT_FUSE,DF_MXF4_BODY,DF_MXF4_HEAD,W4A16_MMA,TREE_ATTN_MMA}=1`, `STATOR_NO_ROCE_RDMA_CTL=1`.
  - **Wave D–G Reverted / Rejected Losers:**
    - **`STATOR_MG_DF_HEAD_SCREEN=1` (D3a/G9a, `S=256` SVD):** `39.69 tok/s` (`wtok/upd 2.27`, full-rank `lm_head`).
    - **`V1_warp00` (`-DMGV_BM32_CTA=0x00`, G9c):** regressed `mlp_down` `0.189 → 0.242 ms` (`154 GB/s`).
    - **`GateUpSwiglu` `BNW=32` w/ `CGKT=2` (G8b):** `426.1 us` live (fixed by `CGKT=4` `128 B/row` → `376.6 us`).
    - **`STATOR_MG_FP8_AR=1` (G10a):** `80.86 tok/s` at `R=32` (`55.33 ms`) / `76.44 tok/s` at `R=64` (`60.88 ms`) — `+0.76–1.15 ms/st` slower than BF16 AR post-`rdma_ctl`.
    - **`STATOR_MG_COMB31_V2=1` vs `adaptive_tree32=1` (G10a):** `79.22 tok/s` (`wtok/upd 4.20`) vs `87.79–89.80 tok/s` (`4.60–4.63`).
    - **`MG_W4F_M32_2CTA` / `SCALE_STREAM=1`:** no net gain / regressed.
    - **Wave G13 `STATOR_MG_G13_ADAPTIVE_R16=1` (entropy-adaptive `R=16/32`):** Live `TP=2` 10-pass BetterBench regressed `84.0 → 79.6 tok/s` (`-4.4 tok/s`) because `R=16` saved only `~1.4 ms` (`52.0 → 50.6 ms`) while dropping `tok/update` by `0.4–0.68`. Kept in tree as **opt-in (default OFF)** with calibrated `50.6/52.0 ms` defaults.
    - **Wave G12 `kGKt=1` `mg_nvfp4_prefill_mxf4_qkvg` / `gate_up_swiglu`:** `0.87×` slower at `M=2048` (`1.262 ms` vs `1.095 ms` for `4×` `kGKt=2` `mg_nvfp4_prefill_mxf4_gemm`). Kept in tree as **opt-in (default OFF)** behind `STATOR_MG_G12_PREFILL_{QKVG,GATE_UP}=1` until upgraded to `kGKt=2`.
    - **D3c `kM32` `MIN_BLOCKS=2` (`c7571c4`), D2/E1 `smart_tree` (`cd1e50a`), `R=45..64` default (`7c4fa52`):** reverted / opt-in.
  - **Known operational / minor notes:**
    - `spark2` `/mnt/models` NFS mount (`10.100.152.9`) remains wedged; `spark2` uses `.worktrees/mg-models` (15 GB local copy).
    - `/server_info` accurately emits `"tp_size":2` (`73a81da`).
    - `enable_thinking=false` is fixed and verified in `armature` (`muse_glimmer_template.cpp`, live `fleetq #20488` + Track 1 8/8 pass).
    - **Next steps (Phase 3 — Wave G14):**
      1. Offline `2.5–3 bpw EXL3` DFlash-2 drafter compression (`-3.0 to -4.5 ms/step`, targeting `~47–48 ms/step` / `93–102+ tok/s`) + upgrade `mg_nvfp4_prefill_mxf4_{qkvg,gate_up_swiglu}` to `kGKt=2`.
      2. Profile `chunk=2048` prefill on GB10 (RoCE AR overlap vs GEMM/attention share) to unlock further `4K–32K` prefill headroom beyond `3,800 tok/s`.

## Prior Milestone: `v0.25.0` Stage 1 `Qwen4-35B-A3B-DFlash2` (`spark1` + `spark2`, `2× GB10 TP=2` RoCEv2):
  - **Clean Standalone Zero-Override BetterBench (`--spec dflash --dflash-prec nvfp4 --spec-k 7`, `5 passes/cat`, greedy, cold nonce):**
    - **Combined decode: `163.4 tok/s`**, **update p99: `29.3 ms`**, **TTFT p50: `66 ms`** (up **`+8.4%` / `+12.6 tok/s`** over Wave 3's `150.8 tok/s`; `-2.7%` vs `v0.24.0` MTP `167.9 tok/s`, `25.3 ms` p99, `66 ms` TTFT).
    - **Category Breakdown vs `v0.24.0` (`MTP`):**
      - `math`: **`209.9`** vs `176.0` (**`+19.3%`**, `4.08 tok/upd`)
      - `file_edit`: **`195.2`** vs `183.7` (**`+6.3%`**, `4.22 tok/upd`)
      - `json`: **`193.7`** vs `197.9` (`-2.1%`, `3.95 tok/upd`)
      - `code`: **`183.6`** vs `166.6` (**`+10.2%`**, `3.42 tok/upd`)
      - `summarization`: **`154.9`** vs `183.9` (`-15.8%`, `3.05 tok/upd`)
      - `reasoning`: **`134.2`** vs `158.4` (`-15.3%`, `2.27 tok/upd`)
      - `chat`: **`125.0`** vs `142.6` (`-12.3%`, `2.30 tok/upd`)
      - `prose`: **`116.1`** vs `132.1` (`-12.1%`, `1.96 tok/upd`)
    - `/metrics`: `8,840` drafts, `25,127` proposed, `16,311` accepted (`64.9%`, `2.845 tok/step`); suffix bypass `2,659` proposed / `1,433` accepted (`53.9%`); `stator_ple_gather_seconds = 0.316473 s` across `8,929` steps (`0.035 ms/step`); `spark1` `57 GiB` avail, `spark2` `min_avail = 54 GiB`.
  - **Live `TP=2` `verify_dflash_parity.py` (`T=0`, `max_tokens=128`, 5 prompts × 2 endpoints):** **`10/10 PASS` (0-bit-diff `off == dflash`)**, `off = 51.92 tok/s`, `dflash = 133.69 tok/s` (**`2.57×`** speedup; `drafts=332`, `proposed=1,262`, `accepted=935`, `74.1%`, mean `3.82 tok/step`; peak `chat/math = 248.47 tok/s`, `4.37×`, `92.4%`, `7.06 tok/step`; suffix bypass `241` proposed / `156` accepted).
  - **Build, Static & GPU Gates (`spark1` + `spark2` Release `-DSTATOR_WERROR=ON` `-j4`):**
    - `0` host / `0` `nvcc` warnings on both Sparks; `./scripts/check_kernel_prefixes.sh` OK; `cuobjdump` shows `tcgen05_count=0` and `STACK:0 LOCAL:0` (`max numRegs=92`) across all `27` `qw4_df_*`/`qw4_dfm_*` kernels.
    - `test_qwen4_dflash_kernels` `245/245`; `test_qwen4_dflash_loader` `1,445/1,445`; `prop_qwen4_dflash_kernels --gpu` `C1..C10` + `G1..G13` PASS; `prop_qwen4_dflash_ring --trials 1000` (`P1..P9c`) PASS; `prop_qwen4_dflash_parity --gpu` `61/61`; `prop_qwen4_tp2` `786/786` & `test_qwen4_forward` `317/317` (solo reruns after `31/33` parallel `ctest -L "common|qwen4|property" -j2`).
  - **Deferred Gates:** Full `TP=2 KL21` (`short <= 0.215`, `long <= 0.130`) and `localeval GSM8K-50` were not re-run on `v0.25.0` (target weights/verify path unchanged from `v0.24.0`; live `T=0` parity verified `10/10` exact).

## Completed & Key Decisions (`v0.25.0`)
- **Stage 1 `DFlash2 NVFP4` + `TP=2` Stack (rollback flags `STATOR_NO_V25_*=1`):**
  1. **Wave 1 (`7017809`):** Native `sm_121a` `Qwen4-35B-A3B-Dflash2` (`NVFP4` / `FP8` / `BF16` loader, `tp=2` drafter sharding, GPU ring/verify graphs).
  2. **Wave 2–3 (`GRAPHS`, `SUFFIX`, `HEADSCREEN`, `NVFP4_HEAD`, `HEAD_GRAPH`, `ADAPTIVE_K`, `FAST_LMHEAD`, `FUSE`, `COALESCED_MMA`):** Register-only `qw4_df_sincosf_bits_exact`, `qw4_df_lm_head_s1_fast_kernel` (`NVFP4_G16` / `FP8_PerRow` / `BF16`), fused `qw4_df_dyn_conv_rmsnorm_exact`, `qw4_dfm_coalesced_nvfp4_kernel`, `NVFP4_G16` draft head + DFlash2 head CUDA Graph (`kDFlashHeadStepKind=7`), and zero-copy `sc.df_top_pack` gather (`propose_body 5.18 ms -> 1.54 ms`, total DFlash overhead `~3.4 ms/step`).
  3. **Wave 4 (`SUFFIX_GATE`, `REWARD_K`):** Relaxed suffix gate (`kSuffixStrongMinMatch = 3`, `kSuffixStrongMinCont = 3`) and reward-optimal 5-tier verify `k` (`DFlashRewardCalib` EMA calibration, `kDFlashRewardBaseMs = 11.2`, `kDFlashRewardRowMs = 2.15`, `kDFlashRewardBuckets = {1,2,3,5,7}`): drafts full `k_req=7` (zero pre-draft demotion stutters) and trims `prop.k` before `wire.k` broadcast (`+8.4%` BetterBench `150.8 -> 163.4 tok/s`).
  - **Active `v0.25.0` rollback flags (`11`):** `STATOR_NO_V25_DFLASH_GRAPHS`, `STATOR_NO_V25_DFLASH_SUFFIX`, `STATOR_NO_V25_DFLASH_HEADSCREEN`, `STATOR_NO_V25_DFLASH_NVFP4_HEAD`, `STATOR_NO_V25_DFLASH_HEAD_GRAPH`, `STATOR_NO_V25_DFLASH_ADAPTIVE_K`, `STATOR_NO_V25_DFLASH_FAST_LMHEAD`, `STATOR_NO_V25_DFLASH_FUSE`, `STATOR_NO_V25_DFLASH_COALESCED_MMA`, `STATOR_NO_V25_DFLASH_SUFFIX_GATE`, `STATOR_NO_V25_DFLASH_REWARD_K`.

## Qwen4 SoloSpec (Phase 1 + Phase 2 pilot, merged alongside DFlash2)
- `SpecMode::SoloSpec = 6` (`DFlash = 5`): self-speculative LoRA block-diffusion drafter + tree verify; `0`-bit `T=0` parity with plain decode.
- Pilot `r=256` / SVD `r=128`: `tau = 2.36-2.40` on unseen prompts.
- `localeval` `1024`-ctx: `off = 91.4` / `mtp = 120.1` / `solospec r=128 B=8 N=8 = 27.5 tok/s` (pilot; not yet a decode win).
- unanimis: `93730fce-18c9-4000-80e6-b5ebee5be827`. Plan: [docs/plans/2026-12-16-qwen4-solospec.md](docs/plans/2026-12-16-qwen4-solospec.md).

## Reverted Losers
- **`qw4_df_lm_head_s1_fp4_v2_kernel` (Wave 4 Lane B):** Compiled clean (`G14a`: `localSizeBytes=0, numRegs=80, staticSmem=42016 B`), but `G14` measured `1.131 ms` vs Wave-2 `qw4_df_lm_head_s1_fast_kernel` `1.053 ms` (`0.93×` over `143 MB/rank` NVFP4 shard). Reverted before commit.

## Prior Verified Baselines (`v0.24.0`, `32ee84b`)
- **RoCEv2 Microbench (`2-HCA` default):** `4 KB` AR `12.67 µs`; `16 MB` 4-slot pipeline `20.158 GB/s`.
- **BetterBench (`TP=2 --spec mtp`):** Combined decode **`167.9 tok/s`**, upd p99 `25.3 ms`, TTFT p50 `66 ms`.
- **Live HTTP `localeval` (`v24-tp2-off` / `v24-tp2-mtp`):** `4K/32K` prefill `6,727` (`0.61 s`) / `7,001 tok/s` (`4.84 s`), `1K` MTP `217.0 tok/s`, `GSM8K-50 = 0.960` (`48/50`), `TP=2 KL21` `short 0.202923 / long 0.110569`.
- **Active `v0.24.0` rollbacks:** `STATOR_NO_V24_{ROCE_FAST,TP2_HEADSCREEN,MXF4_TP2,MXF4_1K,MOE_EXACT_TP2}`.

## Next Steps
- **Breaking past `167.9 tok/s` overall (closing the `chat`/`prose`/`reasoning` gap vs `MTP`):**
  - DFlash2 already beats `MTP` on high-acceptance domains (`math +19.3%` @ `209.9`, `code +10.2%` @ `183.6`, `file_edit +6.3%` @ `195.2`), while low-acceptance prose/chat/reasoning (`1.96–2.30 tok/update`) pays the `~3.4 ms` DFlash head/block+verify overhead on top of `~11.2 ms` base verify vs 1-step `mtp.layers.0`.
  - **Stage 2 / High-leverage avenues:** `solospec` speculative adapter / task-trained DGX Spark drafter with higher acceptance on chat/prose/reasoning, tree verification on DFlash2 (`R > 7` branch paths), or further overlapping DFlash block compute with RoCE / PLE gather.

---

## Active Branch (`dsv41-opt`)

**Updated:** 2026-12-17 (`DeepSeek-V4.1-Flash-1214` native `TP=2` bring-up on `main` @ `db75d79` + Wave 1–2C optimization stack on `dsv41-opt` @ `13fb14b` + chart `docs/assets/dsv41-bench.png`)

## Current Focus (`DeepSeek-V4.1-Flash-1214` on `2× DGX Spark GB10 TP=2`)
- **Ground-up native `deepseek_v41` engine built & live-verified** (`main` @ `db75d79` + `dsv41-opt` @ `13fb14b`): pure C++20 + CUDA `sm_121a` (`0` warnings under `-DSTATOR_WERROR=ON`, `0` `tcgen05`/TMEM, `1050/1050` GB10 GPU test checks passing across all 6 suites), real `2× 86.08 GiB` `TP=2` `.stator` bundles on `/mnt/models/stator/dsv41-1214/{rank0,rank1}.stator`, local-NVMe Engram on both Sparks.
- **BetterBench Comparison (`2× GB10 TP=2`, `thinking=off`, `localeval` verified):**
  - **Mia TensorFold `TP=2` target (`unanimis: ff04770b`):** Prefill `1K/4K/16K/32K = 1,885 / 2,577 / 2,966 / 2,975 tok/s` (`11.19s` TTFT @ 32K); Decode `128t/4K/32K = 76.6 / 65.0 / 58.6`, `c=2/c=4 = 86.4 / 99.6`; GSM8K `0.800`, IFEval `0.880`; `13 / 11 GiB` free RAM.
  - **`stator v1` Bring-Up (`db75d79`, `unanimis: 36d08bfe / 3ef8c7c2`):**
    - Prefill: `629 / 853 / 869 / 889 tok/s` (`38.57s` TTFT @ 32K).
    - Decode: `34.2 / 12.0 / 12.4`, `c=2/c=4 = 12.4 / 12.3` (`max_num_seqs=1`).
    - **Quality:** **GSM8K `0.920` (23/25)**, **IFEval `0.960` (24/25)**, 4-way parallel DSML tool calling PASS (`93.0%` DSpark accept, `106/114`), **`17 / 17 GiB` free RAM**, `0` swap.
  - **`stator` Wave 1–2C (`f6cd26b` live on `spark1+spark2`, `unanimis: 72b68c83 / 12f490c1`):**
    - **Quality (ZERO regression — FP8 `m16n8k32` + Wave 2A/2B/2C verified lossless!):** **GSM8K `0.960` (`24/25`, `+16pt` vs TensorFold!)**, **IFEval `0.960` (`24/25`, `+8pt` vs TensorFold!)**, `0` errors, `0` truncated, 4-way parallel DSML tools PASS (`93.0%` accept).
    - **Prefill (`2.24×` vs `v1`):** `1K 1,253` (marg `2,168`), `4K 1,812` (marg `2,115`), `16K 1,951` (marg `1,992`), **`32K 1,992 tok/s` (`16.73s` TTFT, marg `2,035`)** — *measured BEFORE `plain_linear` L2-swizzle `13fb14b`!*
    - **Decode (`2.5×` vs `v1` at 16K–32K):** `128t 23.9`, `4K 20.9`, `16K 31.2` (peak `46.5`), **`32K 30.9` (peak `47.5`, max `67.3`)**; **`c=2 21.3` / `c=4 24.7` (`c=4` TTFT `32.86s -> 2.25s`, `14.6×`!)**, **`18 / 18 GiB` free RAM**, `max_num_seqs=4` @ `1M` ctx, `cuda_graphs_on=true` (`28 / 29,163` = 99.9% hit rate), `engram_wait` down to `0–44 ms`.
    - **GB10 Microbench (`f6cd26b`):** `exl3_grouped_linear` `wo_a` **`269.8 GB/s` (98.8% peak)**, FP8 `m16n8k32` **`74.21 TFLOPS`**, 4K MoE routed `58.2 -> 37.1 ms` (`1.57×`), `csa2_attention` 4K `17.1 ms`, `csa2_lightning_indexer` 32K `0.27 ms` (`R=1`) / `1.57 ms` (`R=112`).
- **Chart rendered & verified:** [docs/assets/dsv41-bench.png](docs/assets/dsv41-bench.png) from [docs/assets/dsv41_bench_stats.json](docs/assets/dsv41_bench_stats.json).

## Completed & Key Decisions
- **Wave 1 (`4e4d6de`, `f983310`, `46c5590`, `2fc4463`, `aca0b98`):** 128-col coalesced EXL3 GEMV + fused `postrot` + fused MoE `w1+w3+swiglu+prerot`; widened `64×128` `sm_121a` FP8 `m16n8k32` MMA; MQA-32 Tensor Core CSA2 prefill; 48-SM Tensor Core + exact 256-bin radix top-512 indexer; HW `cvt.rn.f16x2.e4m3x2`; critical CED+DSpark Layer-11 encoder-tap stash bug fix (+ 0-bit property test); `STATOR_DS41_PROFILE=1` exclusive-time profiler; `ds_draft`/`ds_commit` CUDA graphs; 24-thread `pread`+dedup NVMe Engram; on-demand KV growth (`max_num_seqs=4` @ `1M` ctx with TP=2 consensus & `--kv-budget-gb` cap); multi-stream batched decode (`c=2..4`).
- **Wave 2A–2C + L2 Swizzle (`4a58d76`, `f8b96b3`, `683e74f`, `7624c62`, `f6cd26b`, `13fb14b`):** Fused MoE `prerot+FP8` + BF16 fused-postrot `w1/w3/w2` scratch cut (`~62 GB`/4K chunk); BF16 MoE AllGather (`cast_f32_to_bf16`, 50% RoCE cut); fused `exl3_grouped_linear` `wo_a`; serpentine L2-swizzled `plain_linear_gemm` + `ldmatrix.x4` (Engram WKV `127 ms -> ~20 ms`, landed on `13fb14b`, not yet rebuilt into the live binary).
- **Parallel-session isolation:** Kept all DeepSeek-V4.1 work in isolated `.worktrees/dsv41-opt` (branch `dsv41-opt`) while another session worked on `qwen4` solospec on `main` (`7017809`). Note: hung external jobs `fleetq #19500` (~7h) and `#19587` (~75m) blocked `spark1+spark2` overnight from ~00:00 to 08:25 AM, limiting live TP=2 runs to 1 Wave 1–2C sweep (`#19591`) before 9 AM.

## Open Questions / Blockers
1. **Exact live `[ds41-prof r0]` breakdown for Wave 3 (to beat TensorFold's `2,975` prefill / `65–77` decode / `99.6` C4):**
   - **4K Prefill (`2,067 ms` -> target `< 1,000 ms` = `4,000+ tok/s`):** `engram_gpu = 262–549 ms` (rebuild `13fb14b` L2-swizzle -> `~40 ms`!), `moe_routed = 455 ms`, `csa2_attn = 310–337 ms`, **`mhc = 295 ms`** (optimize `mhc_fn_proj` `[4096, 20480] x [20480, 24]` with Tensor Cores / fused pass!), **`moe_route = 154 ms`** (Tensor Core router!), `attn_exl3 = 182 ms`, `roce_ag = 98 ms`.
   - **Decode (`~55–68 ms/step` `graph_replay`, `~1.8–2.5` tok/step avg -> target `~25–30 ms/step` = `80–120+ tok/s`):** Profile inside `graph_replay` (`STATOR_NO_DS41_CUDA_GRAPHS=1 STATOR_DS41_PROFILE=1` for 16 steps) to separate `moe_routed` vs `attn_exl3` vs `head` vs `ds_draft` vs `roce_ag` latency, and push `moe_routed` decode from `140 GB/s` toward `220+ GB/s` (matches `wo_a`'s `270 GB/s`!).

## Next Steps
1. Rebuild `dsv41-opt` (`13fb14b`, activating L2-swizzle `plain_linear_gemm`, immediately jumping prefill to `~2,500–2,800+ tok/s`) on `spark1` & `spark2`, plus capture a 16-step non-graph `[ds41-prof]` decode breakdown.
2. Wave 3: Tensor Core `mhc_fn_proj` (`295 ms -> ~40 ms`) + Tensor Core `moe_route` (`154 ms -> ~15 ms`) -> **`3,800–4,500+ tok/s` prefill**; push `moe_routed` decode BW `140 -> 220+ GB/s` & capture `c=2..4` batched decode in CUDA graphs -> **`80–120+ tok/s` decode & `130–160+ tok/s` C4**.
3. Rebase/merge `dsv41-opt` cleanly onto `main` (`7017809+`), run full final `localeval` (`speed` + `mmlu,gsm8k,ifeval`), re-render `docs/assets/dsv41-bench.png`, and clean up `.worktrees/dsv41-opt` and `.worktrees/dsv41-run`.

---
*(Prior Qwen4 `v0.24.0` baseline preserved in git history at `db75d79`.)*
