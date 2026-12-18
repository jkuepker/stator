# Muse-Glimmer-1.5-30B-NVFP4 (+ DFlash-2) Authoritative Math & Integration Contract

- **Date:** `2026-12-18`
- **Source checkpoints:**
  - Target: `meta-models/Muse-Glimmer-1.5-30B-NVFP4` (`17.43 GB` total, `~15.6 GB` text-only)
  - Drafter: `meta-models/Muse-Glimmer-1.5-30B-NVFP4-assistant` (`DFlash2DraftModel`, `1.87 GB`, pre-quantized `W4A16_NVFP4`)
- **Reference implementation:** `transformers` `src/transformers/models/muse_glimmer/modeling_muse_glimmer.py` and `meta-models/muse-inference/tokenizers/glimmer_1_5/`.
- **Family enum / prefix:** `ModelFamily::MuseGlimmer = 4`, `TokenizerKind::MuseGlimmerHfJson = 5`, kernel prefix **`mg_*`**, directory `src/models/muse_glimmer/`.

---

## 1. Text-Only v1 Geometry (skip `model.vision_*`)

| Constant | Value | Notes |
|---|---:|---|
| `L` (`num_hidden_layers`) | `52` | `[SWA, SWA, SWA, Full]` × 13 |
| `H` (`hidden_size`) | `6656` | divisible by 128 and 16 |
| `I` (`intermediate_size`) | `19968` | SwiGLU, `3 × H`; `TP=2` shards to `9984` / rank |
| `Hq` (`num_attention_heads`) | `32` | `TP=2`: `16` / rank |
| `Hkv` (`num_key_value_heads`) | `2` | GQA `16:1`; `TP=2`: **`1` / rank** |
| `Dh` (`head_dim`) | `128` | full head dim RoPE on SWA layers |
| `V` (`vocab_size`) | `202048` | `tie_word_embeddings = false`; `TP=2`: `[0, 101024)` / `[101024, 202048)` |
| `sliding_window` | `2048` | active on `l % 4 != 3` (`39` layers) |
| `max_position_embeddings` | `1048576` | 1M+ native context |
| `rope_theta` | `500000.0f` | NeoX `rotate_half` on `l % 4 != 3`; **NoPE** (`0`) on `l % 4 == 3` (`13` full layers) |
| `rms_norm_eps` | `1e-5f` | `embed_norm`, `input_layernorm`, `pre_feedforward_layernorm`, QK norm, final `norm` |
| `post_norm_eps` | **`1e-8f`** | `post_attention_layernorm`, `post_feedforward_layernorm` (**NOT `1e-5`!**) |
| `qk_scale_factor` | `3.87f` | applied to `Q` after weightless QK RMSNorm (on top of `1/sqrt(128)`) |
| `output_multiplier` | `0.19611613513818404f` | `1 / sqrt(6656 / 256)` — applied **before** softcap |
| `final_logit_softcapping` | `20.0f` | `logits = 20.0f * tanh(logits * output_multiplier / 20.0f)` |

---

## 2. Exact Tensor Schemas (`Muse-Glimmer-1.5-30B-NVFP4`)

Skipped (text-only v1): `model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`.

| Tensor | Dtype / Shape (HF) | Layout / Notes |
|---|---|---|
| `model.language_model.embed_tokens.{weight,weight_scale,weight_scale_2}` | `U8 [202048, 3328]`, `F8_E4M3 [202048, 416]`, `F32 [1]` | `NVFP4_G16` |
| `lm_head.{weight,weight_scale,weight_scale_2}` | `U8 [202048, 3328]`, `F8_E4M3 [202048, 416]`, `F32 [1]` | `NVFP4_G16` |
| `model.language_model.norm.weight` | `BF16 [6656]` | **Standard RMSNorm (`x * w`, NOT `1 + w`!)** |
| `layers.{l}.input_layernorm.weight` | `BF16 [6656]` | **Centered RMSNorm (`x * (1 + w)`), `eps = 1e-5`** |
| `layers.{l}.post_attention_layernorm.weight` | `BF16 [6656]` | **Centered RMSNorm (`x * (1 + w)`), `eps = 1e-8`** |
| `layers.{l}.pre_feedforward_layernorm.weight` | `BF16 [6656]` | **Centered RMSNorm (`x * (1 + w)`), `eps = 1e-5`** |
| `layers.{l}.post_feedforward_layernorm.weight` | `BF16 [6656]` | **Centered RMSNorm (`x * (1 + w)`), `eps = 1e-8`** |
| `layers.{l}.self_attn.q_proj.{weight,weight_scale,weight_scale_2}` | `U8 [4096, 3328]`, `F8_E4M3 [4096, 416]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.self_attn.gate_proj.{weight,weight_scale,weight_scale_2}` | `U8 [4096, 3328]`, `F8_E4M3 [4096, 416]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.self_attn.k_proj.{weight,weight_scale,weight_scale_2}` | `U8 [256, 3328]`, `F8_E4M3 [256, 416]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.self_attn.v_proj.{weight,weight_scale,weight_scale_2}` | `U8 [256, 3328]`, `F8_E4M3 [256, 416]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.self_attn.o_proj.{weight,weight_scale,weight_scale_2}` | `U8 [6656, 2048]`, `F8_E4M3 [6656, 256]`, `F32 [1]` | `NVFP4_G16` |
| `layers.{l}.mlp.{gate,up}_proj.{weight,weight_scale,weight_scale_2,input_scale}` | `U8 [19968, 3328]`, `F8_E4M3 [19968, 416]`, `F32 []`, `F32 []` | `NVFP4_G16` (optional `W4A4` via `input_scale`) |
| `layers.{l}.mlp.down_proj.{weight,weight_scale,weight_scale_2,input_scale}` | `U8 [6656, 9984]`, `F8_E4M3 [6656, 1248]`, `F32 []`, `F32 []` | `NVFP4_G16` (optional `W4A4` via `input_scale`) |

**ModelOpt NVFP4 dequantization checklist (MUST verify against real shard statistics in Wave 1!):**
- Low nibble = even column (`k`), high nibble = odd column (`k + 1`), E2M1 sign-magnitude LUT `{0, 0.5, 1, 1.5, 2, 3, 4, 6, -0, -0.5, -1, -1.5, -2, -3, -4, -6}`.
- Standard ModelOpt convention: `w_fp32 = e2m1 * fp8_e4m3(weight_scale[row, k/16]) * weight_scale_2` (verify magnitude during pack with `--verify-nvfp4-dequant`: decoded weight std should be `~0.01..0.05`, NOT `100+` or `1e-5`!).
- Note `weight_scale_2` may be shape `[1]` or scalar `[]` in safetensors; handle both. Store `weight_scale_2` in `StatorTensorDesc::scalar_scale` and store `input_scale` (if present) in bundle `json_meta["input_scales"][tensor_name]`.

---

## 3. Target Forward Pass Math (Strict Exact Decode/Verify)

1. **Embedding:**
   - `h = dequant_nvfp4(embed_tokens[tok])`
   - **Target model ONLY:** `h = RMSNorm_noscale(h, eps=1e-5f)` (`MuseGlimmerTextNormedEmbedding`).
   - **DFlash-2 drafter:** uses RAW `embed_tokens[tok]` **WITHOUT** `embed_norm`.
2. **Per layer `l = 0..51`:**
   - `x = CenteredRMSNorm(h, input_layernorm, eps=1e-5f)` — `(x * rsqrt(mean(x^2) + eps)) * (1.0f + w)` in FP32, cast to BF16.
   - `Q = q_proj(x)` `[Hq, 128]`, `K = k_proj(x)` `[Hkv, 128]`, `V = v_proj(x)` `[Hkv, 128]`, `G = gate_proj(x)` `[Hq, 128]`.
   - Weightless QK RMSNorm (`eps = 1e-5f`): `Q = RMSNorm_noscale(Q, 1e-5f) * 3.87f`, `K = RMSNorm_noscale(K, 1e-5f)`.
   - If `l % 4 != 3` (SWA layer): apply NeoX `rotate_half` RoPE (`theta = 500000.0f`) to `Q, K`.
   - If `l % 4 == 3` (Full layer): **NoPE** (do NOT apply RoPE).
   - Attention (`scale = 1.0f / sqrtf(128.0f)`, GQA 16:1):
     - `l % 4 != 3`: causal sliding window `[max(0, pos - 2047), pos]` (window size `2048` inclusive).
     - `l % 4 == 3`: causal full `[0, pos]` over paged KV pool.
   - Gated output: `attn_out = attn_out * sigmoid(G)` (FP32 sigmoid -> BF16).
   - `attn_out = o_proj(attn_out)` (`TP=2`: AllReduce).
   - `h = h + CenteredRMSNorm(attn_out, post_attention_layernorm, eps=1e-8f)`.
   - `x = CenteredRMSNorm(h, pre_feedforward_layernorm, eps=1e-5f)`.
   - `mlp_out = down_proj(silu(gate_proj(x)) * up_proj(x))` (`TP=2`: AllReduce).
   - `h = h + CenteredRMSNorm(mlp_out, post_feedforward_layernorm, eps=1e-8f)`.
   - *(Wave 2 tap export hook)*: if `l` is in `{1, 13, 25, 37, 49}`, capture `h` (post-layer residual output, matching HuggingFace `hidden_states` convention — verify exact tap index during Wave 2 against `modeling_dflash2` / `muse-inference`!).
3. **Final norm, LM head, softcap:**
   - `h = StandardRMSNorm(h, model.language_model.norm, eps=1e-5f)` (`x * w`, **NOT `1 + w`**!).
   - `logits = lm_head(h)` (`TP=2`: vocab-sharded `[0, 101024)` / `[101024, 202048)`).
   - `logits = 20.0f * tanh(logits * 0.19611613513818404f / 20.0f)`.
   - *(Note: `T = 0` argmax is strictly monotonic under `20 * tanh(x * mult / 20)`, so `TP=2` argmax is identical on pre-softcap logits, while `T > 0` sampling and `eval_prompt_logprobs` MUST apply exact `output_multiplier` + softcap first.)*

---

## 4. Tokenizer, Chat Template & Reasoning/Tool Parser (`glimmer_1_5`)

- Pre-tokenizer: `Split` (o200k-style regex, matching `src/tokenizer/pretok_o200k.cpp` — verify against `tokenizer.json`!) + `ByteLevel(add_prefix_space=false, use_regex=false)`. `ignore_merges = true`. `post_processor`: prepends `<|begin_of_text|>` (`200000`).
- Special IDs:
  - `bos_token_id = 200000` (`<|begin_of_text|>`)
  - `eos_token_id = 200001` (`<|end_of_text|>`)
  - `eom_token_id = 200007` (`<|eom|>`)
  - `eot_token_id = 200008` (`<|eot|>`)
  - `pad_token_id = 200018` (`<|finetune_right_pad|>`)
  - `start_token_id = 200022` (`<|start|>`)
  - `message_token_id = 200023` (`<|message|>`)
  - `dflash_mask_token_id = 201818`
  - Stop IDs: `{200001, 200008}` (`<|end_of_text|>`, `<|eot|>`).
- Assistant output channels:
  - `<|start|>assistant to=self<|message|>...<|eom|>` -> `DeltaChannel::Reasoning`
  - `<|start|>assistant to=commentary<|message|>...<|eom|>` -> `DeltaChannel::Content`
  - `<|start|>assistant to=user<|message|>...<|eot|>` -> `DeltaChannel::Content`
  - `<|start|>assistant to=<tool_name><|message|><atem:function_calls>...</atem:function_calls><|eom|/|eot|>` -> tool call / content channel.

---

## 5. DFlash-2 Drafter (`Muse-Glimmer-1.5-30B-NVFP4-assistant`, Wave 2)

- `5` layers, `H = 6656`, `I = 19968`, `Hq = 32`, `Hkv = 8` (`TP=2`: `16 Q / 4 KV`), `Dh = 128`, `rms_norm_eps = 1e-5`, `rope_theta = 500000.0`, `sliding_window = 2048`, `is_causal = false`.
- `block_size = 16` (`max_draft_k = 15`), `mask_token_id = 201818`, `target_layer_ids = [1, 13, 25, 37, 49]`.
- `conv_kernel_size = 2`, `conv_group_size = 16`, `selector_rank = 256`, `selector_top_k = 16`.
- Pre-quantized `W4A16_NVFP4`: `fc`, `layers.{l}.self_attn.{q,k,v,o}_proj`, `layers.{l}.mlp.{gate,up,down}_proj`.
- BF16: `hidden_norm`, `norm`, `layers.{l}.{input,post_attention}_layernorm`, `layers.{l}.self_attn.{q,k}_norm`, `layers.{l}.{attention,mlp}_conv.{base_kernel,kernel_projection.weight}`, `candidate_selector.{hidden_projection.weight,predecessor_codebook,successor_codebook}`.
- No `embed_tokens` / `lm_head` in assistant checkpoint: reuses target's **raw (un-normed)** `embed_tokens` and target's `lm_head`.

---

## 6. Build & Safety Rules (Reminder)

- `SM121` (`sm_121a`) only — **ZERO `tcgen05` / TMEM**.
- Strict IEEE math on `*_exact.cu` (no `--use_fast_math`, no `__expf`/`__tanhf`).
- Fast math only on `*_mma.cu` / `*_prefill.cu` / `*_screen.cu`.
- Kernel prefixes: `mg_*` under `src/models/muse_glimmer/kernels/`.
- Release build with `-DSTATOR_WERROR=ON` (`-j4` on Sparks): **0 host warnings, 0 nvcc warnings**.
- Every bug fixed gets a property test under `tests/property/` or `tools/tests/`.
