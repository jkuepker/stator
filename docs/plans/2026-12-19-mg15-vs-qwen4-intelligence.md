# Head-to-Head Intelligence Benchmark: `Muse-Glimmer-1.5-30B-NVFP4` vs `Qwen4-35B-A3B-NVFP4`

- **Date:** `2026-12-19`
- **Host:** `spark1` (`spark-4e77`, DGX Spark GB10, `TP=1`, `fleetq #20093`)
- **Engine:** `stator` (`main`, Release `-DSTATOR_WERROR=ON`, `max_model_len=65536`, `kv_budget_gb=4`)
  - **Model A (`Muse-Glimmer-1.5-30B-NVFP4`):** `muse-glimmer-1.5-30b-nvfp4.stator` + `DFlash-2` assistant (`nvfp4`, `spec-k=15`), `60 GiB` avail RAM after load
  - **Model B (`Qwen4-35B-A3B-NVFP4`):** `qwen4-35b-a3b-nvfp4-full.stator` + `mtp`, `50 GiB` avail RAM after load
- **Harness:** `localeval` (`/opt/code/deepeval`, `--structured none --judge none`, `humaneval` with `--allow-exec`, `gsm8k` with `--pin-gsm8k`)

---

## Key Takeaway

When both models **think** (`--thinking on`), they are **dead even on coding and hard reasoning**:
- **HumanEval (`n=25`):** `Muse-Glimmer-1.5` **`1.000`** vs `Qwen4-35B-A3B` **`1.000`** (tie)
- **BBH (`n=27`):** `Muse-Glimmer-1.5` **`0.963`** vs `Qwen4-35B-A3B` **`0.963`** (tie — `Qwen4` used **`3.5×` fewer output tokens**: mean `108` vs `384`)
- **GSM8K flexible (`n=50`):** `Muse-Glimmer-1.5` **`0.980`** vs `Qwen4-35B-A3B` **`0.960`** (`Δ = -0.020`, `2·SE = ±0.068`, noise)

The large apparent gap on `kb` (`bbh`/`mmlu`) with `--thinking off` is a **thinking-mode confound**: `Muse-Glimmer-1.5` ignored `--thinking off` (emitting reasoning on every single reply in `gsm8k`, `ifeval`, `bbh`, and `mmlu`), whereas `Qwen4-35B-A3B` respected `--thinking off` and emitted short direct answers (mean `15` tokens on `mmlu`). Because `Muse-Glimmer-1.5` kept thinking under the `2048`-token cap, it truncated `15/50` `ifeval` responses (scored `0`, mean `1315` tok vs `Qwen4`'s `1/50`, mean `408` tok).

---

## Paired `localeval compare` Results (`A = Muse-Glimmer-1.5`, `B = Qwen4-35B-A3B`, `Δ = B − A`)

### 1. Standard Suite (`--thinking off --max-tokens 2048 --limit 50`)
- `mg15-std`: `20261219-013005-adhoc-mg15-std` (`/opt/code/deepeval/results/20261219-013005-adhoc-mg15-std/result.json`, unanimis `d60ecb36-51a2-4515-8ada-891563b6e630`)
- `qwen4-std`: `20261219-032232-adhoc-qwen4-std` (`/opt/code/deepeval/results/20261219-032232-adhoc-qwen4-std/result.json`, unanimis `ed40a5ab-94ac-463a-9349-baee847f1836`)

| Benchmark | `Muse-Glimmer-1.5` (A) | `Qwen4-35B-A3B` (B) | Δ (`B−A`) | `2·SE` | Verdict |
|---|---:|---:|---:|---:|---|
| `humaneval` | `0.880` (`n=50`) | **`0.980`** (`n=50`) | `+0.100` | `±0.100` | noise |
| `gsm8k_flexible` | **`0.980`** (`n=50`) | `0.960` (`n=50`) | `-0.020` | `±0.068` | noise |
| `gsm8k_bare_number` | **`0.980`** (`n=50`) | `0.000` (`n=50`) | `-0.980` | `±0.040` | worse *(format metric)* |
| `ifeval` | `0.820` (`n=50`) | **`0.880`** (`n=50`) | `+0.060` | `±0.142` | noise *(MG 15/50 truncated)* |

### 2. Knowledge & Reasoning (`--thinking off --max-tokens 2048 --limit 2/task`)
- `mg15-kb`: `20261219-023540-adhoc-mg15-kb` (`/opt/code/deepeval/results/20261219-023540-adhoc-mg15-kb/result.json`, unanimis `1dd06537-8692-467a-bc4b-6449d99ddc5e`)
- `qwen4-kb`: `20261219-032737-adhoc-qwen4-kb` (`/opt/code/deepeval/results/20261219-032737-adhoc-qwen4-kb/result.json`, unanimis `7a915859-29cd-40be-8943-3f23ba70b693`)

| Benchmark | `Muse-Glimmer-1.5` (A, *still thinking*) | `Qwen4-35B-A3B` (B, *direct answer*) | Δ (`B−A`) | `2·SE` | Verdict |
|---|---:|---:|---:|---:|---|
| `bbh` | **`0.963`** (`n=54`, mean `464` tok) | `0.222` (`n=54`, mean `145` tok) | `-0.741` | `±0.124` | worse *(thinking confound)* |
| `mmlu` | **`0.956`** (`n=114`, mean `312` tok) | `0.719` (`n=114`, mean `15` tok) | `-0.237` | `±0.092` | worse *(thinking confound)* |

### 3. Thinking-ON Coding (`--thinking on --max-tokens 4096 --limit 25`)
- `mg15-think-he`: `20261219-031046-adhoc-mg15-think-he` (`/opt/code/deepeval/results/20261219-031046-adhoc-mg15-think-he/result.json`, unanimis `7e068d4c-830c-4228-a4c5-e54a6e2dea34`)
- `qwen4-think-he`: `20261219-033042-adhoc-qwen4-think-he` (`/opt/code/deepeval/results/20261219-033042-adhoc-qwen4-think-he/result.json`, unanimis `361da0ff-9b76-49a4-bf6c-f671cb16794c`)

| Benchmark | `Muse-Glimmer-1.5` (A) | `Qwen4-35B-A3B` (B) | Δ (`B−A`) | `2·SE` | Verdict |
|---|---:|---:|---:|---:|---|
| `humaneval` | **`1.000`** (`n=25`) | **`1.000`** (`n=25`) | `+0.000` | `±0.000` | noise (tie) |

### 4. Thinking-ON Reasoning (`--thinking on --max-tokens 4096 --limit 1/task`)
- `mg15-think-bbh`: `20261219-031709-adhoc-mg15-think-bbh` (`/opt/code/deepeval/results/20261219-031709-adhoc-mg15-think-bbh/result.json`, unanimis `9f0a3bff-a01a-454d-9f91-a4e7dee97ebc`)
- `qwen4-think-bbh`: `20261219-033131-adhoc-qwen4-think-bbh` (`/opt/code/deepeval/results/20261219-033131-adhoc-qwen4-think-bbh/result.json`, unanimis `a8a75f0f-c9d6-4bd8-b83e-f72419eb9db1`)

| Benchmark | `Muse-Glimmer-1.5` (A) | `Qwen4-35B-A3B` (B) | Δ (`B−A`) | `2·SE` | Verdict |
|---|---:|---:|---:|---:|---|
| `bbh` | **`0.963`** (`n=27`, mean `384` tok) | **`0.963`** (`n=27`, mean `108` tok) | `+0.000` | `±0.103` | noise (tie) |

---

## Baseline `TP=1` Speed Sweep (`mg15-tp1-baseline`, pre-Wave-A+B)

- Run ID: `20261219-002729-adhoc-mg15-tp1-baseline` (`/opt/code/deepeval/results/20261219-002729-adhoc-mg15-tp1-baseline/result.json`, unanimis `6989c7df-bcd9-496e-b542-08996701a47c`)

| Prompt tok | TTFT (s) | Prefill tok/s (range) | Marginal prefill | Decode tok/s (range) |
|---:|---:|---:|---:|---:|
| `119` | `0.80` | `150` (`140–150`)* | — | `85.8` (`59.5–96.2`) |
| `1,035` | `1.22` | `845` (`844–847`) | `2,171` | `29.6` (`28.3–29.8`) |
| `4,092` | `4.04` | `1,013` (`1,011–1,015`) | `1,086` | `18.4` (`17.8–20.7`) |
| `16,370` | `16.44` | `996` (`995–997`) | `990` | `17.4` (`16.8–18.0`) |

*\*`< 1024` uncached tokens reflects request overhead; decode spread was noisy at `128` (`42.7%`) and `4096` (`15.9%`).*

## Practical Note on Wall-Clock Efficiency
`mg15-std` took `1,051 s` (HumanEval), `346 s` (GSM8K), and `2,527 s` (IFEval) on `TP=1` vs `Qwen4`'s `59 s`, `50 s`, and `190 s` — driven by both `Muse-Glimmer`'s dense 30B bandwidth requirement and its always-on reasoning tokens (`3.5–5×` longer outputs). Fixing `enable_thinking=false` in `muse_glimmer_template.cpp` is a good follow-up if non-thinking fast responses are desired.
