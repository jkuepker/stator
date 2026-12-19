# `stator` — Working State

**Updated:** 2026-12-19 (`Muse-Glimmer-1.5-30B-NVFP4` Intelligence Bench vs `Qwen4-35B` + Wave A/B/C Prefill/Decode/Tree-Verify Push on `main @ bd31b92`)

## Current Focus
- **`Muse-Glimmer-1.5-30B-NVFP4` (`ModelFamily::MuseGlimmer`, `mg_*`) Wave A+B+C shipped & verified** on `main @ bd31b92` (`spark1` Rank 0 + `spark2` Rank 1, `2× GB10 TP=2` RoCEv2):
  - **Headline Overnight Progression (`TP=2` unless noted):**
    - **Standalone Zero-Override BetterBench (`5 passes/cat`, greedy, cold nonce):**
      - Wave 3 baseline: **`57.1 tok/s`** | upd p99 `69.2 ms` | TTFT p50 **`424 ms`** (`8,513` drafts, `3.16 tok/step`)
      - Wave A+B (`BF16 AR`, fused `qkvg`/`gate_up_swiglu`/`lm_head`, fused DFlash head): **`61.1 tok/s` (`+7.0%`)** | upd p99 **`66.7 ms`** | TTFT p50 **`219 ms` (`1.94×` faster)**
      - **Wave C (`Tree Verify R<=32`, `uint2` coalesced scales, dual-`m16`, batched MXF4 ingest, `fc` K-shard, fused norm+quant):** **`63.4 tok/s` (`+11.0%` vs Wave 3)** | upd p99 `72.3 ms` | TTFT p50 **`222 ms` (`1.91×` faster)** | **`7,165` drafts (`-15.8%`), `19,714/104,522` (`18.9%`, `3.75 tok/step`)** | `GB10 2424 MHz, 50.32 W, 66 C`.
      - **Wave C Category Breakdown (`decode med`, `tok/upd`, `TTFT p50`):**
        - `file_edit`: **`76.2 tok/s`** (`5.19 tok/upd`, `229.5 ms`)
        - `summarization`: **`74.0 tok/s`** (`4.74 tok/upd`, `182.0 ms`)
        - `json`: **`72.0 tok/s`** (`4.78 tok/upd`, `227.1 ms`) *(+13.9% vs Wave 3)*
        - `code`: **`69.2 tok/s`** (`4.17 tok/upd`, `227.5 ms`)
        - `math`: **`68.9 tok/s`** (`4.72 tok/upd`, `220.9 ms`)
        - `chat`: **`49.0 tok/s`** (`3.31 tok/upd`, `167.4 ms`) *(+14.2% vs Wave 3)*
        - `reasoning`: **`48.1 tok/s`** (`2.90 tok/upd`, `224.9 ms`) *(+19.4% vs Wave A+B)*
        - `prose`: **`48.1 tok/s`** (`2.91 tok/upd`, `220.9 ms`) *(+19.7% vs Wave 3)*
    - **Prefill (`localeval speed`, uncached prompt tok/s):**
      - `TP=1` baseline (`20261219-002729`, unanimis `6989c7df`): `1K 845 (marg 2,171)` | `4K 1,013 (1,086)` | `16K 996 (990)`
      - `TP=1` Wave A+B `T=2` (`20261219-034707`): `1K 1,485 (3,119)` | `4K 1,650 (1,710)` | `16K 1,759 (1,800)`
      - `TP=1` Wave A+B `T=1` (`20261219-035023`): `1K 1,533 (3,055)` | `4K 2,103 (2,403)` | `16K 2,325 (2,411)` (`+133.5%` / `+143.4%` marg!)
      - `TP=2` Wave C `T=2` default (`20261219-052324`, unanimis `c58bf18e`): `1K 2,359` | `4K 2,524` | `16K 2,655` | `32K 2,593` (`118t` dec `173.9 tok/s`, peak `585.5–746.4`)
      - **`TP=2` Wave C `T=1` MXF4 (`20261219-052605`, unanimis `1644e3f2`):** **`1K 2,749` (marg `7,087`, srv `6,439`)** | **`4K 3,213` (marg `3,404`, srv `4,150`)** | **`16K 3,186` (marg `3,174`, srv `3,458` — `3.20×` vs TP=1 base!)** | **`32K 3,066` (srv `3,203`, TTFT `10.87 s`)** | `119t` dec `104.6 tok/s` (peak `220.0`).
  - **Live `T=0` `verify_dflash_parity.py` (`10/10 PASS`, `0-bit-diff`, `max_tokens=128`, 5 prompts × 2 endpoints):**
    - **Wave C `TP=2` Tree Verify `R<=32` (`#20134`, `STATOR_NO_MG_LMHEAD_R1_GEMV=1`):** `off = 21.80 tok/s`, **`dflash = 62.44 tok/s` (`2.86×` vs `off`, `4.18 tok/step`, `22.9%` accept)**; peaks **`chat/math 116.20 tok/s` (`5.34×`, `8.00 tok/step`)**, **`completions/code 102.91 tok/s` (`4.72×`, `7.11 tok/step`)**, `chat/chat 41.07 tok/s` (`+13.7%` vs Linear).
    - **Wave C `TP=2` Linear `R=16` A/B (`#20134`, `STATOR_NO_MG_TREE_VERIFY=1`):** `off = 21.82 tok/s`, `dflash = 60.23 tok/s` (`2.76×`, `3.75 tok/step`, `19.3%`).
    - **Wave A+B `TP=2` zero-override (`#20126`):** `off = 21.35 tok/s`, `dflash = 59.73 tok/s` (`2.80×`, `3.70 tok/step`); `chat/math 110.13 tok/s`.
    - **Wave 3 `TP=2` baseline (`#20064`):** `off = 20.58 tok/s`, `dflash = 51.69 tok/s` (`2.51×`, `3.68 tok/step`).
    - **Wave 3 `TP=1` (`#20056`):** `off = 10.88 tok/s`, `dflash = 30.19 tok/s` (`2.77×` vs `off`, `2.69×` vs pre-Wave-3 `11.24 tok/s`).
  - **`STATOR_MG_PROFILE=1` Step Breakdown (`TP=2`, `#20135`):**
    - Linear `R=16`: `draft 9.0 + verify 48.3 + commit 0.10 + ingest 0.85 = 58.3 ms/step` (`3.75 tok/step`)
    - Tree `R<=32`: `draft 8.7 + verify 53.5 + commit 0.13 + ingest 0.81 = 63.1 ms/step` (`+8.2%` time for **`+11.5%` accept** -> `4.18 tok/step`!)
  - **Head-to-Head Intelligence Benchmark (`Muse-Glimmer-1.5-30B-NVFP4` vs `Qwen4-35B-A3B-NVFP4`, `spark1 TP=1`, `#20093`):**
    - Report: [docs/plans/2026-12-19-mg15-vs-qwen4-intelligence.md](docs/plans/2026-12-19-mg15-vs-qwen4-intelligence.md) | unanimis `2609e800-f563-4d60-9205-e8cc276f0b85`.
    - **Thinking ON tie:** HumanEval `1.000 vs 1.000` (`n=25`), BBH `0.963 vs 0.963` (`n=27`, Qwen4 used `3.5×` fewer tokens: `108 vs 384`).
    - **GSM8K flexible (`n=50`):** `0.980 vs 0.960` (noise). **Caveat:** `Muse-Glimmer-1.5` ignored `--thinking off` (always emitted reasoning), truncating `15/50` IFEval responses at `2048` tok (`0.820 vs 0.880`, noise) and explaining the `kb` gap vs non-thinking Qwen4 (`bbh 0.963 vs 0.222`, `mmlu 0.956 vs 0.719`).
  - **Key Microbenches & Static/GPU Gates (`spark1` `#20132` + `spark2` `#20104/#20105/#20129/#20130/#20131/#20133`, `-DSTATOR_WERROR=ON -j4`):**
    - `0` host / `0` `nvcc` warnings; `./scripts/check_kernel_prefixes.sh` OK; `cuobjdump` **`tcgen05_count=0`**, **`non_zero_local_or_stack=0`**.
    - `mg_prefill_mxf4` (`T=1`, `186–189 TFLOPS`): `10.55×` (`q/gate M=128`), `4.27×` (`mlp M=512`), `3.63×` (`down M=512`), `2.62×` (`TP=2 M=2048`).
    - `mg_prefill_attn_gqa`: `3.3×–5.52×` (`full T=128 hist=16384: 4.370 → 0.792 ms`).
    - `mg_decode_fused_mma` (`TP=2 R=32` dual-`m16` vs `2×16-row`): `qkvg 0.0767 ms` (`1.90×`, `221.5 GB/s`), `gate_up_swiglu 0.3624 ms` (`1.92×`, `209.2 GB/s`), `lm_head+argmax 2.4517 ms` (`1.64×`, `154.4 GB/s`).
    - Suites ALL PASS: `test_mg_kernels 100/100`, `prop_mg_kernels`, `test_mg_forward 331/331`, `test_mg_dflash 894/894`, `prop_mg_dflash 50/50`, `test_mg_prefill_mxf4 89/89` (`33` kernels, max regs `122`), `prop_mg_prefill_mxf4 C1,C2,G1..G6`, `test_mg_prefill_attn`, `prop_mg_prefill_attn C0,G1,G2`, `test_mg_decode_fused 33/33`, `prop_mg_decode_fused C0b,C0,F1..F5`, `test_mg_tree_spec 55/55`, `prop_mg_tree_spec T1..T5,G1..G3` (`6` kernels, max regs `65`).
  - **Active `MuseGlimmer` env flags:**
    - Rollbacks: `STATOR_NO_MG_{CUDA_GRAPHS,TP2_GRAPHS,DFLASH_GRAPHS,W4A16_MMA,MXF4_PREFILL,GQA_PREFILL_ATTN,DECODE_FUSED,FUSED_LMHEAD,DFLASH_FUSED,DF_FUSED_HEAD,BF16_AR,DF_MXF4_INGEST,DF_SHARD_FC,PREFILL_FUSED_QUANT,LMHEAD_R1_GEMV,TREE_VERIFY}=1`
    - Tuning/opt-in: `STATOR_MG_MXF4_TERMS=1|2` (default `2`), `STATOR_MG_DFLASH_FUSED_MLP=1` (opt-in; unfused `739.8` beat fused `756.8 µs`), `STATOR_MG_PROFILE=1`.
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
