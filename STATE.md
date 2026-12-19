# `stator` — Working State

**Updated:** 2026-12-18 (`Muse-Glimmer-1.5-30B-NVFP4` + `DFlash-2` + `TP=2` + `W4A16 m16n8k16` MMA integrated & verified on `main @ a7a6bbb`)

## Current Focus
- **`Muse-Glimmer-1.5-30B-NVFP4` (`ModelFamily::MuseGlimmer`, `mg_*`) + `DFlash-2` (`--spec-k 15`) + `TP=2` RoCEv2 shipped & verified** on `main @ a7a6bbb` (`spark1` Rank 0 + `spark2` Rank 1, `2× GB10`):
  - **Clean Standalone Zero-Override `TP=2` BetterBench (`--spec dflash --dflash-prec nvfp4 --spec-k 15`, `5 passes/cat`, greedy, cold nonce, `#20064`):**
    - **Combined decode: `57.1 tok/s`**, **update p99: `69.2 ms`** (`p50 64.3–65.8 ms`), **TTFT p50: `424 ms`** (`GB10 2450 MHz, 47.10 W, 65 C`).
    - **Category Breakdown (`decode med`, `tok/upd`, `TTFT p50`):**
      - `file_edit`: **`78.7 tok/s`** (`4.60 tok/upd`, `421.8 ms`)
      - `summarization`: **`66.4 tok/s`** (`4.31 tok/upd`, `407.6 ms`)
      - `json`: **`63.2 tok/s`** (`3.79 tok/upd`, `427.4 ms`)
      - `code`: **`62.5 tok/s`** (`3.48 tok/upd`, `424.6 ms`)
      - `math`: **`61.3 tok/s`** (`4.14 tok/upd`, `369.0 ms`)
      - `chat`: **`42.9 tok/s`** (`2.74 tok/upd`, `374.6 ms`)
      - `reasoning`: **`41.7 tok/s`** (`2.29 tok/upd`, `431.4 ms`)
      - `prose`: **`40.2 tok/s`** (`2.63 tok/upd`, `421.5 ms`)
    - `/metrics`: `8,513` drafts, `124,506` proposed, `18,421` accepted (`14.8%`, `3.16 tok/step`); suffix bypass `2,361/3,873` (`61.0%`). Note: `37/40` runs hit `max_tokens` (reasoning share `92–100%`).
  - **Live `T=0` `verify_dflash_parity.py` (`10/10 PASS`, `0-bit-diff`, `max_tokens=128`, 5 prompts × 2 endpoints):**
    - **`TP=2` (`#20064`):** `off = 20.58 tok/s` (`1.89×` `TP=1`), **`dflash = 51.69 tok/s` (`2.51×` vs `off`, `1.71×` `TP=1`)**; `drafts=347`, `proposed=4,839`, `accepted=930` (`19.2%`, `mean=3.68 tok/step`); suffix bypass `98/242`. Peaks: `chat/math = 88.22 tok/s` (`4.27×`, `6.74 tok/step`), `completions/code = 83.91 tok/s` (`4.08×`, `6.40 tok/step`). RAM avail with both `TP=2` servers loaded: `spark1 59 GiB`, `spark2 56 GiB`.
    - **`TP=1` (`#20056`, Wave 3):** `off = 10.88 tok/s`, **`dflash = 30.19 tok/s` (`2.77×` vs `off`, `2.69×` vs pre-Wave-3 `11.24 tok/s`)**; `drafts=342`, `proposed=4,823`, `accepted=936` (`19.4%`, `mean=3.74 tok/step`); suffix bypass `101/239`. Peaks: `chat/math = 49.70 tok/s` (`4.56×`), `completions/code = 47.77 tok/s` (`4.39×`). `GB10 2450 MHz, 54.82 W, 68 C`.
  - **Wave 3 `mg_nvfp4_w4a16_r16_mma` Microbench (`#20054`, `R=16`, F32 out vs `mg_nvfp4_gemv_exact`):**
    - `[6656, 6656]`: **`0.0747 ms` (`342.2 GB/s`)** vs `0.4547 ms` (`56.2 GB/s`) → **`6.09×`**
    - `[19968, 6656]`: **`0.3679 ms` (`207.2 GB/s`)** vs `1.3747 ms` (`55.5 GB/s`) → **`3.74×`**
    - `[202048, 6656]` (`lm_head`): **`4.3257 ms` (`177.9 GB/s`)** vs `13.5164 ms` (`56.9 GB/s`) → **`3.12×`**
    - *(At `R=1`, `exact gemv` is slightly faster: `lm_head` `3.4128` vs `4.1324 ms` → `off` dipped `12.49 → 10.88 tok/s` on `TP=1`.)*
  - **Build, Static & GPU Gates (`spark1` `#20054` + `spark2` `#20058`, Release `-DSTATOR_WERROR=ON -j4`):**
    - `0` host / `0` `nvcc` warnings on both Sparks; `./scripts/check_kernel_prefixes.sh` OK; `cuobjdump` `tcgen05_count=0`, `STACK:0 LOCAL:0` (`32` target kernels max regs `128`; `10` DFlash kernels max regs `72`).
    - `test_mg_kernels 100/100`; `prop_mg_kernels C0..C6 + G1..G9` PASS; `test_mg_forward 331/331` (`gpu vs ref max |d| = 0.01544`, `prefill(mma) 0.01327`); `test_mg_dflash 800/800`; `prop_mg_dflash 50/50`; `test_pack_muse_glimmer 19/19`.
  - **Active `MuseGlimmer` rollback flags:** `STATOR_NO_MG_CUDA_GRAPHS`, `STATOR_NO_MG_TP2_GRAPHS`, `STATOR_NO_MG_DFLASH_GRAPHS`, `STATOR_NO_MG_W4A16_MMA`.
  - **Known operational / minor notes:**
    - `spark2` `/mnt/models` NFS mount (`10.100.152.9`) is still wedged (`SPARK2_NFS_HUNG`, `lease_expired=3802`) and needs an admin remount.
    - `/server_info` currently reports `tp_size=1` even when launched with `--tp 2` (cosmetic metadata bug).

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
