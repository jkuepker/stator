# `stator` — Working State

**Updated:** 2026-12-20 (`Muse-Glimmer-1.5-30B-NVFP4` Wave G1–G10 complete & defaults promoted on `main @ 7e22283`)

## Current Focus
- **`Muse-Glimmer-1.5-30B-NVFP4` (`ModelFamily::MuseGlimmer`, `mg_*`) Wave G1–G10 complete & defaults promoted** on `main @ 7e22283` (`spark1` Rank 0 + `spark2` Rank 1, `2× GB10 TP=2` 4-HCA RoCEv2, `rdma_ctl=1`, `r3_pipe=1`):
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
    - **D3c `kM32` `MIN_BLOCKS=2` (`c7571c4`), D2/E1 `smart_tree` (`cd1e50a`), `R=45..64` default (`7c4fa52`):** reverted / opt-in.
  - **Known operational / minor notes:**
    - `spark2` `/mnt/models` NFS mount (`10.100.152.9`) remains wedged; `spark2` uses `.worktrees/mg-models` (15 GB local copy).
    - `/server_info` accurately emits `"tp_size":2` (`73a81da`).
    - `enable_thinking=false` is still ignored by `Muse-Glimmer-1.5` (`muse_glimmer_template.cpp`).
    - **Next steps:** 20-pass `--passes 20` BetterBench to tighten acceptance CI; fusing `mg_nvfp4_mxf4_quant_kernel` (`0.376 ms/st`) or sweeping `ST_ROCE_BF16_STAGE_MAX_CTAS` if chasing the last `~0.5–1.0 ms/st`.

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
