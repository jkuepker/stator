# `stator` — Working State

**Updated:** 2026-12-16 (`v0.24.0` shipped — `TP=2` RoCE+`HcWrite` fusion, 4-slot pipelined `20.16 GB/s` RoCE, sharded `HeadScreen` + NVFP4 draft, & `MXF4` `d_ff=256`)

## Current Focus
- **`v0.24.0` shipped & verified** on `main` (`32ee84b` + docs/chart): eliminated the 4 primary `TP=2` & `1K` bottlenecks found in `v0.23.0` (`20.16 GB/s` 16 MB RoCE `2.09×` over `v23`, `12.67 µs` 4 KB AR, fused `uint4` RoCE+`HcWrite`, sharded FP8 `HeadScreen` + NVFP4 MTP draft top-2 + shortlist split, `K=256` `mxf4nvf4` `down_ares_bm64_v22` + `1K` `MXF4` window, and `L=32 MOE_EXACT_V2` at `d_ff=256`).
- **Headline `v0.24.0` `2× GB10 TP=2` RoCEv2 (`spark1` Rank 0 + `spark2` Rank 1, `rocep1s0f0,roceP2p1s0f0`):**
  - **RoCEv2 Microbench (`--bench-tp2`):** `4 KB` CUDA-Graph AllReduce **`12.67 µs`** (`13.18 µs` eager); `16 MB` 4-slot pipelined dual-HCA **`20.158 GB/s` (`0.832 ms`, `2.09×` `v23`)** (`3-HCA` `rocep1s0f0,roceP2p1s0f0,rocep1s0f1` measured `16.89 GB/s` / `12.99 µs` -> `2-HCA` kept default).
  - **Raw `stator-bench speed` (`--spec off` / `--spec mtp`):**
    - Prefill (`off` / `mtp`): `128` **`2,161.2`** / `2,100.6`, `1K` **`6,258.7`** / `6,193.0`, **`4K` `7,335.4` / `7,365.9 tok/s` (`+18.8%` vs `v23`)**, **`32K` `7,151.9` (`4.58 s` TTFT!) / `7,157.4 tok/s` (`+24.8%` / `-1.14 s` vs `v23`)**.
    - Decode `c=1` (`mtp`, `eff=6.80–7.18`): `128` **`352.8`**, **`1K` `360.7` (`+18.0%` vs `v23`)**, **`4K` `325.4` (`+7.6%`)**, **`32K` `332.6` (`+15.8%`)** (`off`: `110.2 / 112.8 / 102.7 / 95.7 tok/s`).
    - Batch (`c=4` / `c=16`, `128`): `c=4 mtp` `237.6`, `c=16 off` `355.4`, `c=16 mtp` `353.1` (`276.3 @ 1K`, `146.6 @ 4K off`).
  - **Live HTTP `localeval` (`spark1:8091` + `spark2`, standing `vllm` UP):**
    - `v24-tp2-off` (`unanimis: ea8c4088`): `124t` **`1,616 tok/s` (`0.08 s`)**, `1,002t` **`4,324` (`0.23 s`, `marg 5,664`)**, **`4,100t` `6,727` (`0.61 s`, `+21.7%` vs `v23`, `marg 8,153`)**, **`33,890t` `7,001` (`4.84 s` TTFT, `+23.1%` / `-1.12 s`)**; decode `121.6 / 102.3 / 102.7 / 131.1 tok/s`; streams `1/4/16 = 93.4 / 177.7 / 252.7`.
    - `v24-tp2-mtp` (`unanimis: aa26c66d`): `122t` `1,454` (`0.09 s`) / `178.3` dec (`peak 261.0`), **`1,004t` `4,575` (`0.23 s`, `+30.0%`) / `217.0` dec (`+95.3%` vs `v23`, `peak 660.5`, `max 1,026.2`)**, `4,101t` `5,717` / **`119.3` dec (`+25.2%`)**, **`33,891t` `6,910` (`4.91 s`) / `122.8` dec**; streams `1/4/16 = 105.0 / 173.9 / 252.4`.
    - **Quality & Parity:** **`TP=2` `GSM8K-50` = `0.960` (`48/50`, `0` err, `0.16 s` TTFT, `185.2 tok/s` inc. decode, `93.2 s` wall, `unanimis: 54e5d735`)**; `TP=2 KL21` **`short 0.202923` (`<= 0.215`) / `long 0.110569` (`<= 0.130`)**, `0` nonfinite; **`T=0` `off == mtp`: `4/4`** exact on both `TP=2` and `TP=1`.
- **Headline `v0.24.0` `TP=1` (`1K MXF4` window):** `STATOR_NO_V24_MXF4_1K=1` A/B @ `1024`: **`4,062.9` vs `3,791.3` (`+7.2%` burst)** / `4,015.3` vs `3,827.8` (`+4.9%` sust); `KL21` `long 0.115128` / `short 0.222624`; `localeval` `v24-tp1-off` (`9066bd04`) / `v24-tp1-mtp` (`578dcfb5`).

## Completed & Key Decisions (`v0.24.0`)
- **Landed Optimizations (live `STATOR_NO_V24_*=1` rollbacks):**
  1. **`ROCE_FAST` (`STATOR_NO_V24_ROCE_FAST`):** Fused `CollectiveBackend::all_reduce_bf16_hc_write` (`st_roce_allreduce_bf16_hc_write_exact` `<= 64 KiB` & multi-CTA `st_roce_combine_hc_write_multi_exact`), `uint4`-vectorized `st_roce_hc_combine` (cutting `4K` prefill from `6,478 -> 7,335` raw / `6,727` HTTP), `kRoceSlots=4` (`4×4 MiB`) lookahead-1 multi-CTA (`<= 48` CTAs) pipeline hitting **`20.16 GB/s`** (`2.09×` `v23`), active-HCA polling + selective inline SQ completion signaling (`12.67 µs` 4 KB AR), `kRoceMaxHcas=4`, and strict **`tid == 0`-only `.sys` fence rule** (avoiding GB10's `~2.44 ms` 512-thread `fence.acq_rel.sys` C2C drain penalty).
  2. **`TP2_HEADSCREEN` (`STATOR_NO_V24_TP2_HEADSCREEN`):** Per-rank FP8 `HeadScreen` + NVFP4 `draft_head` built over `I.Vl`, batched `qw4_head_screen_batch` logit export (`Mode A`), and sharded NVFP4 `top2` margin + exact `(head_rows, tail_rows)` shortlist split (`qw4_tp_draft_top2_allreduce`).
  3. **`MXF4_TP2`, `MXF4_1K`, & `MOE_EXACT_TP2` (`STATOR_NO_V24_{MXF4_TP2,MXF4_1K,MOE_EXACT_TP2}`):** Generalized `mxf4nvf4` `down_ares_bm64_v22<T, K>` (`23.5 / 32.8 KiB` SMEM) and `w4a8_down_ares_bm64<K>` to `K=256` (`TP=2`), enabled `V22` `MXF4` on `rows in [512, 1024]`, and unlocked `L=32` `MOE_EXACT_V2` routed `gate_up` for `TP=2` (`d_ff=256`).
- **Prior Baseline:** `v0.23.0` (`dd53e0a` / `e404ddb`).

## Next Steps
- **Closing toward `2x` end-to-end `c=1` `4K–32K` decode & `32K` prefill:**
  - `32K` prefill now hits **`7,001–7,157 tok/s`** (`4.58–4.91 s` TTFT) and `1K` MTP decode hits **`217.0` HTTP / `360.7` raw** (`325–353` raw across `128..32K`), while `c=1 --spec off` HTTP decode (`102–131 tok/s`) remains bounded by `~80` sequential RoCEv2 RTT barriers (`~1 ms/step` network floor) plus CPU rank-0 scheduling/TCP step broadcast overhead, and `4K–32K` MTP HTTP decode (`119–123` vs `325–333` raw) reflects prompt-lookup cold prompts and single-layer `mtp.layers.0` acceptance. Next high-leverage avenues: RDMA/pinned-doorbell step-command broadcast (removing per-step TCP socket wakeup latency between Rank 0 & Rank 1) and speculative multi-token drafting (`EAGLE`/`DFlash` or tree verify tuned for `TP=2`).
