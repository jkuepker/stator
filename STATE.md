# `stator` — Working State

**Updated:** 2026-12-19 (`Muse-Glimmer-1.5-30B-NVFP4` Wave D + Wave E-A + Wave E-C shipped on `main @ 7c4fa52`)

## Current Focus
- **`Muse-Glimmer-1.5-30B-NVFP4` (`ModelFamily::MuseGlimmer`, `mg_*`) Wave A–E shipped & verified** on `main @ 7c4fa52` (`spark1` Rank 0 + `spark2` Rank 1, `2× GB10 TP=2` RoCEv2):
  - **Headline Progression (`TP=2` unless noted):**
    - **Standalone BetterBench (`5 passes/cat`, greedy, cold nonce, `--decode`):**
      - Wave 3 baseline: **`57.1 tok/s`** | upd p99 `69.2 ms` | TTFT p50 **`424 ms`** (`8,513` drafts, `3.16 tok/step`)
      - Wave A+B (`BF16 AR`, fused `qkvg`/`gate_up_swiglu`/`lm_head`, fused DFlash head): **`61.1 tok/s` (`+7.0%`)** | upd p99 **`66.7 ms`** | TTFT p50 **`219 ms` (`1.94×` faster)**
      - Wave C (`Tree Verify R<=32`, `uint2` coalesced scales, dual-`m16`, batched MXF4 ingest, `fc` K-shard, fused norm+quant): **`63.4 tok/s` (`+11.0%`)** | upd p99 `72.3 ms` | TTFT p50 **`222 ms`** | `7,165` drafts (`18.9%`, `3.75 tok/step`)
      - **Wave E-A (`flat32`, 2-HCA, `roce_fuse` + `df_fused_conv` + `tree_qk_rope/gate` + `uint2` drafter scales, `a362845`):** **`65.5 tok/s` (`+14.7%` vs Wave 3)** | upd p99 **`69.7 ms`** | TTFT p50 **`220 ms`** (`file_edit 89.5`, `json 76.5`, `summarization 76.0`, `math 74.3`, `code 69.4`, `chat 52.7`, `reasoning 48.1`, `prose 46.8`)
      - **Wave D+E final (`tree_nodes=31` default, 4-HCA, `T=1` prefill default, `7c4fa52`):** **`64.7 tok/s`** | upd p99 `72.0 ms` | TTFT p50 `226 ms` | **`5,091` drafts (`-40.2%` vs Wave 3), `14,794/74,241` (`19.9%`, `3.91 tok/step`)**, suffix bypass `1,710/2,864` (`59.7%`) | `GB10 2398 MHz, 11–12 W idle` (`file_edit 86.4`, `json 72.6`, `math 68.5`, `code 67.8`, `summarization 64.6 [CV 41.2%]`, `prose 55.0`, `chat 54.0`, `reasoning 50.8`).
      - **Note vs `90 tok/s` goal:** BetterBench peaked at **`65.5 tok/s`** (fixed 5-prompt dev set peaked **`73.45 tok/s`**, `rep 125.26`, `json 95.27`, `code 86.49`). `R=31` sits at the 48-SM GB10 W4A16 compute/DRAM knee (`verify 54.8 ms`, `R=45: 66.0 ms`, `R=64: 78.6 ms` for only `+0.05..+0.26 tok/step`). Breaking `90 tok/s` requires either native `sm_121a` `mxf4nvf4` W4A4 verify (`4×` Tensor Core FLOPS) or a higher-acceptance target-aligned drafter.
    - **Prefill (`localeval speed`, uncached prompt tok/s):**
      - `TP=1` baseline (`20261219-002729`, unanimis `6989c7df`): `1K 845 (marg 2,171)` | `4K 1,013 (1,086)` | `16K 996 (990)`
      - `TP=1` Wave A+B `T=2` (`20261219-034707`): `1K 1,485 (3,119)` | `4K 1,650 (1,710)` | `16K 1,759 (1,800)`
      - `TP=1` Wave A+B `T=1` (`20261219-035023`): `1K 1,533 (3,055)` | `4K 2,103 (2,403)` | `16K 2,325 (2,411)` (`+133.5%` / `+143.4%` marg!)
      - `TP=2` Wave C `T=2` default (`20261219-052324`, unanimis `c58bf18e`): `1K 2,359` | `4K 2,524` | `16K 2,655` | `32K 2,593`
      - `TP=2` Wave C `T=1` (`20261219-052605`, unanimis `1644e3f2`): `1K 2,749` | `4K 3,213` | `16K 3,186` | `32K 3,066` (TTFT `10.87 s`)
      - **`TP=2` Wave D+E `T=1` default + 2-stream overlap + fused SwiGLU/attn_gate + 4-HCA (`20261219-170518`, unanimis `ba487e9a`):** **`1K 2,892` (marg `8,533`, srv `7,157`)** | **`4K 3,278` (marg `3,429`, srv `5,121`)** | **`16K 3,641` (marg `3,781`, srv `4,068` — `3.66×` vs TP=1 base, `+37.1%` vs Wave C default!)** | **`32K 3,505` (srv `3,661`, TTFT `9.51 s`)**. (`prefill_overlap=1` A/B: `T=2 8K +8.6% / 32K +7.9%`, `T=1 8K +10.5% / 32K +11.8%`; **`T=1` GSM8K `n=50 = 49/50 (0.980), empty=0`**, tying `T=2`!).
  - **Wave E-C `R` Sweep (`5 prompts × 256 tok`, `STATOR_MG_PROFILE=1`):**
    - `n31_4hca` (`R=31`, 4-HCA): **`70.65 tok/s`** (`26.7%`, `4.74 tok/step`, `draft 8.72`, `verify 54.78 ms`) — `rep 125.26`, `json 95.27`, `code 86.49`, `math 67.92`, `chat 38.46`
    - `n31` (`R=31`, 2-HCA): `68.24 tok/s` (`26.7%`, `4.74 tok/step`, `verify 54.99 ms`)
    - `n45` (`R=45`, `comb64`): `61.70 tok/s` (`27.1%`, `4.79 tok/step`, `verify 65.97 ms`)
    - `n64` (`R=64`, `comb64`): `55.66 tok/s` (`28.6%`, `5.00 tok/step`, `verify 78.59 ms`)
    - `n60` (`R=60`, `comb64`): `54.49 tok/s` (`28.5%`, `4.98 tok/step`, `verify 78.71 ms`)
  - **Live `T=0` `verify_dflash_parity.py` (`10/10 PASS`, `0-bit-diff`, `max_tokens=128`, 5 prompts × 2 endpoints):**
    - **Wave E-C `TP=2` `comb64 R<=64` (`#20152`, `STATOR_NO_MG_LMHEAD_R1_GEMV=1`):** `10/10 PASS` (`off 21.57`, `dflash 48.80 tok/s`, `4.45 tok/step`, `chat/math 102.21 tok/s`).
    - **Wave E-A `TP=2` chain-preserving `smart32` (`#20152`):** `10/10 PASS` (`off 21.60`, `dflash 61.05 tok/s`, `4.27 tok/step`, `chat/math 115.94 tok/s`).
    - **Wave D `TP=2` full (`#20152`):** `10/10 PASS` (`off 21.67`, `dflash 34.55 tok/s` before `df_head_screen`/`smart_tree` flipped opt-in).
    - **Wave C `TP=2` Tree Verify `R<=32` (`#20134`):** `off = 21.80 tok/s`, `dflash = 62.44 tok/s` (`2.86×`, `4.18 tok/step`, `22.9%`); peaks `chat/math 116.20`, `completions/code 102.91`.
  - **Build, Static & GPU Gates (`spark2` + `spark1`, `-DSTATOR_WERROR=ON -j4`):**
    - `0` host / `0` `nvcc` warnings; `./scripts/check_kernel_prefixes.sh` OK; `cuobjdump` **`tcgen05_count=0`**, **ALL `mg_*` AND ALL `st_roce_*` kernels `STACK:0 LOCAL:0`** (Wave E2 `#pragma unroll 1` also eliminated pre-existing `STACK:8` on both legacy F32 RoCE kernels!).
    - **19/19 `ctest` suites PASS** (`test_collective_roce`, `prop_collective_roce`, `prop_mg_{decode_fused,dflash,engine,kernels,prefill_attn,prefill_mxf4,tree_spec}`, `test_mg_{decode_fused,dflash,dflash_screen,dflash_tree,forward,kernels,prefill_attn,prefill_mxf4,tree_attn_exact,tree_spec}`).
    - Microbenches: `mg_prefill_mxf4` fused gate+quant **`1.80×–3.10×`** (`SwiGLU T=1 0.4069 vs 0.7625 ms`, `attn_gate T=1 0.0266 vs 0.0826 ms`); `kM64` single-pass `R=64` vs `32+rest`: **`1.28×–1.33×`** on `lm_head` (`3.80 vs 5.04 ms`), `1.14×–1.16×` on projections.
  - **Active `MuseGlimmer` env flags:**
    - Rollbacks: `STATOR_NO_MG_{CUDA_GRAPHS,TP2_GRAPHS,DFLASH_GRAPHS,W4A16_MMA,MXF4_PREFILL,GQA_PREFILL_ATTN,DECODE_FUSED,FUSED_LMHEAD,DFLASH_FUSED,DF_FUSED_HEAD,BF16_AR,DF_MXF4_INGEST,DF_SHARD_FC,PREFILL_FUSED_QUANT,LMHEAD_R1_GEMV,TREE_VERIFY,ROCE_FUSE,PREFILL_OVERLAP,DF_FUSED_CONV}=1`
    - Tuning/opt-in: `STATOR_MG_MXF4_TERMS=1|2` (default **`1`**, `GSM8K 49/50 = 0.980`), `STATOR_MG_TREE_NODES=1..64` (default **`31`**), `STATOR_MG_SMART_TREE=1` (opt-in; `flat32` beat `smart32` `+4.95 tok/s`), `STATOR_MG_DF_HEAD_SCREEN=1` (opt-in; `S=256` SVD drops acceptance on full-rank `lm_head`), `STATOR_MG_DFLASH_FUSED_MLP=1` (opt-in), `STATOR_MG_PROFILE=1`.
  - **Wave D+E Reverted Losers / Opt-Ins:**
    - **D3c `kM32` q-streamed `MIN_BLOCKS=2`:** reverted (`c7571c4`) — spilled `STACK:8` on 3 `kM32` kernels and regressed `R=32` (`mlp_down 0.215 → 0.2816 ms`, `lm_head 2.45 → 2.48 ms`).
    - **D3a `S=256` SVD drafter `lm_head` screen:** flipped opt-in (`a0912d8`) — fast (`1.01 vs 2.57 ms`, `2.53×`), but real `Muse-Glimmer-1.5` `lm_head` is full-rank so acceptance dropped `4.92 → 1.97 tok/step` (`70.95 → 30.45 tok/s`).
    - **D2/E1 `smart_tree` best-first selector:** flipped opt-in (`cd1e50a`) — original truncated main chain (`4.92 → 3.88 tok/step`); chain-preserving E1 recovered to `4.54 tok/step` (`67.50 tok/s`) but `flat32` `#1+#2` comb still beat it (`4.81 tok/step`, `72.45 tok/s`) because DFlash-2 is a parallel-block drafter.
    - **`STATOR_MG_TREE_NODES=45/60/64` default:** kept supported (`comb64` + single-pass `kM64`), default set back to **`31`** (`7c4fa52`) because `R=45..64` hits the 48-SM W4A16 compute wall (`verify 54.8 → 78.6 ms` for only `+0.26 tok/step`).
  - **Known operational / minor notes:**
    - `spark2` `/mnt/models` NFS mount (`10.100.152.9`) remains wedged (`SPARK2_NFS_HUNG`, `lease_expired=3802`) and needs an admin remount.
    - `/server_info` now accurately emits `"tp_size":2` (`73a81da`).
    - For strict `T=0` `spec-off == spec-on` bitwise parity under `lm_head`, pass `STATOR_NO_MG_LMHEAD_R1_GEMV=1` (exact GEMV vs MMA head accumulate in different orders on near-ties).
    - `enable_thinking=false` is currently ignored by `Muse-Glimmer-1.5` (`muse_glimmer_template.cpp`); fixing it would cut non-thinking latency `3.5–5×`.
    - `o_proj`/`mlp_down` stay on `mg_nvfp4_w4a16_r16_mma` (beat `single_mma` `1.24×`/`1.04×` at `R=16`).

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
