"""Qwen4 `.stator` v2 packer + tiny fixture synthesis + PLE hashing + FP8 block-128 properties.

Ported from the dynamo `test_qwen4_packer.py` (contract §1.2-§1.4, §5.6, §7.1) with STATOR01 / DYNAMO01 compat
cases and seeded property tests (optionally also hypothesis with `derandomize=True`).  torch-free.

Real-checkpoint tests run only when `QWEN4_MODEL_DIR` points at a `Qwen4-35B-A3B-FP8` checkout.
"""

from __future__ import annotations

import hashlib
import json
import os
import random
import shutil
import struct
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from tools.common import stator_format as df  # noqa: E402
from tools.common.dtypes import bf16_u16_to_f32, f32_to_bf16_u16, f32_to_fp8_e4m3, fp8_e4m3_to_f32  # noqa: E402
from tools.eval import qwen4_tiny as qt  # noqa: E402
from tools.packers.qwen4 import pack_qwen4 as pq  # noqa: E402
from tools.packers.qwen4 import ple_pack  # noqa: E402

try:  # hypothesis is optional: seeded loops below always run
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_HYPOTHESIS = False

_REAL = os.environ.get("QWEN4_MODEL_DIR")
REAL_DIR = Path(_REAL) if _REAL else None
needs_real_index = pytest.mark.skipif(
    REAL_DIR is None or not (REAL_DIR / "model.safetensors.index.json").exists(),
    reason="QWEN4_MODEL_DIR (Qwen4-35B-A3B-FP8 index) not set / present")
needs_real_shards = pytest.mark.skipif(
    REAL_DIR is None or not (REAL_DIR / "model-00001-of-00033.safetensors").exists(),
    reason="QWEN4_MODEL_DIR (Qwen4-35B-A3B-FP8 shards) not set / present")


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


HAS_HASHES = _has("xxhash") and _has("blake3")


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("qwen4_tiny")
    qt.write_tiny_fixture(d, golden=False)
    return d


@pytest.fixture(scope="module")
def packed(tiny, tmp_path_factory) -> tuple[Path, df.StatorHeader, dict]:
    out = tmp_path_factory.mktemp("qwen4_pack") / "tiny.stator"
    header, rep = pq.pack(tiny, out, checksums=None, fingerprint=None)
    return out, header, rep


def _src(tiny: Path) -> pq.Checkpoint:
    return pq.scan_checkpoint(tiny)


# ---------------------------------------------------------------------------
# Tiny synthesis
# ---------------------------------------------------------------------------
def test_tiny_is_deterministic(tmp_path):
    a, b, c = tmp_path / "a", tmp_path / "b", tmp_path / "c"
    qt.write_tiny_fixture(a, seed=3, golden=False)
    qt.write_tiny_fixture(b, seed=3, golden=False)
    qt.write_tiny_fixture(c, seed=4, golden=False)
    for f in ("config.json", "model.safetensors.index.json", "model-00001-of-00002.safetensors",
              "model-00002-of-00002.safetensors", "golden/prompts.json"):
        assert _sha(a / f) == _sha(b / f), f
    assert _sha(a / "model-00002-of-00002.safetensors") != _sha(c / "model-00002-of-00002.safetensors")


def test_tiny_layout_matches_contract(tiny):
    ck = _src(tiny)
    tc = ck.text_config
    assert tc["layer_types"] == ["linear_attention"] * 3 + ["full_attention"]
    assert tc["hc_count"] == 4 and tc["ple_layer_ids"] == [2] and tc["output_gate_type"] == "sigmoid"
    assert "model.language_model.norm.weight" not in ck.tensors
    assert any(n.startswith("model.visual.") for n in ck.tensors)
    for n, t in ck.tensors.items():
        if n.startswith("model.visual."):
            continue
        assert (t.dtype, t.shape) == pq.infer_tensor_spec(n, tc), n
    # files split: PLE shards land in both files; the index total equals the payload bytes
    files = {ck.weight_map[n] for n in ck.tensors if ple_pack.PLE_SHARD_RE.match(n)}
    assert len(files) == 2
    assert ck.total_size == sum(t.nbytes for t in ck.tensors.values())
    # experts: FP8 E4M3 + F32 [N/128, K/128] multiplicative scales; both block axes exercised
    e = ck.tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight"]
    assert (e.dtype, e.shape) == ("F8_E4M3", (256, 128))
    assert ck.tensors["model.language_model.layers.0.mlp.experts.0.gate_proj.weight_scale_inv"].shape == (2, 1)
    assert ck.tensors["model.language_model.layers.0.mlp.experts.0.down_proj.weight_scale_inv"].shape == (1, 2)
    # shared expert + router + norms BF16
    for n in ("model.language_model.layers.0.mlp.gate.weight", "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
              "model.language_model.layers.3.self_attn.q_norm.weight", "mtp.pre_fc_norm_hidden.weight"):
        assert ck.tensors[n].dtype == "BF16"


def _bf16_vals(t: pq.SrcTensor) -> np.ndarray:
    return bf16_u16_to_f32(np.frombuffer(pq.Payload.of(t).read(), dtype="<u2"))


def test_tiny_norms_are_raw_not_folded(tiny):
    ck = _src(tiny)
    for n in ("model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
              "model.language_model.layers.3.self_attn.k_norm.weight",
              "model.language_model.layers.1.ple.norm_key.weight", "mtp.pre_fc_norm_embedding.weight"):
        w = _bf16_vals(ck.tensors[n])
        assert abs(float(w.mean())) < 0.1, n  # zero-centred raw w (`1 + w` convention)
        one_plus = (1.0 + w.astype(np.float64)).astype(np.float32)
        assert np.any(bf16_u16_to_f32(f32_to_bf16_u16(one_plus)) != one_plus), "(1+w) must not be BF16-exact"
    g = _bf16_vals(ck.tensors["model.language_model.layers.0.linear_attn.norm.weight"])
    assert 0.8 < float(g.mean()) < 1.2  # RMSNormGated: plain w


def test_tiny_ple_buffers_and_table(tiny):
    ck = _src(tiny)
    geom = ple_pack.PleGeometry.from_text_config(ck.text_config)
    lp = geom.layer_prefix() + "ple.ple_embedding."
    get = lambda n: np.frombuffer(pq.Payload.of(ck.tensors[lp + n]).read(), dtype="<i8")
    assert ck.tensors[lp + "layer_multipliers"].dtype == "I64"
    ple_pack.assert_ple_buffers(geom, get("layer_multipliers"), get("ngram_heads_offsets"), get("ngram_heads_vocab_sizes"))
    assert list(geom.primes[:4]) == [101, 103, 107, 109]
    raw = pq.Payload.of(ck.tensors[lp + "ngram_embedding.weight_scale"]).read()
    assert ple_pack.decode_weight_scale(raw) == 0.005126953125
    shards = ple_pack.collect_ple_shards(ck.tensors)
    (ss,) = shards.values()
    codes = np.concatenate([np.frombuffer(pq.Payload.of(ck.tensors[n]).read(), dtype=np.uint8) for n in ss.names])
    assert codes.size == geom.table_bytes
    finite = {c for c in range(256) if (c & 0x7F) != 0x7F}
    assert set(np.unique(codes).tolist()) == finite  # all 254 finite E4M3 codes, no NaN
    assert ple_pack.fp8_nan_count(codes) == 0


# ---------------------------------------------------------------------------
# PLE helpers
# ---------------------------------------------------------------------------
def test_ple_shards_sorted_numerically():
    pre = "model.language_model.layers.1.ple.ple_embedding.ngram_embedding"
    names = [f"{pre}.shard_{i}.weight" for i in (10, 2, 0, 1, 11, 3, 4, 5, 6, 7, 8, 9)]
    (ss,) = ple_pack.collect_ple_shards(names).values()
    assert ss.names == [f"{pre}.shard_{i}.weight" for i in range(12)]
    assert ss.table_name == pre + ".weight"
    with pytest.raises(ValueError):
        ple_pack.collect_ple_shards(names[:2] + names[3:])  # gap


def test_ple_scale_assertion():
    assert ple_pack.decode_weight_scale(struct.pack("<H", 0x3BA8)) == 0.005126953125
    with pytest.raises(AssertionError):
        ple_pack.decode_weight_scale(struct.pack("<H", 0x3BA9))


def test_35b_ple_constants_from_formulas():
    g = ple_pack.PleGeometry(vocab_size=248320, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=10_000_000,
                             make_divisible_by=512, split_ngram_parts=128, embed_dim=2048, eos_token_id=248044)
    assert g.multipliers == ple_pack.QWEN4_35B_MULTIPLIERS
    assert g.primes == ple_pack.QWEN4_35B_PRIMES and g.offsets == ple_pack.QWEN4_35B_OFFSETS
    assert g.total_rows == 160_003_086 and g.padded_rows == 160_003_584 and g.shard_rows == 1_250_028
    assert g.table_bytes == pq.QWEN4_35B.unwired == 16384 * 1_250_028


# --- PLE n-gram hashing: splitmix64 multipliers, n-th primes, offsets (seeded properties) -------------------
def _splitmix_np(v: int) -> int:
    """Independent splitmix64 (numpy uint64 arrays wrap silently)."""
    z = np.array([v & ple_pack.MASK64], dtype=np.uint64) + np.uint64(ple_pack.GAMMA)
    z = (z ^ (z >> np.uint64(30))) * np.uint64(ple_pack.SPLITMIX_M1)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(ple_pack.SPLITMIX_M2)
    return int((z ^ (z >> np.uint64(31)))[0])


def _sieve(limit: int) -> list[int]:
    flags = bytearray([1]) * (limit + 1)
    flags[0:2] = b"\x00\x00"
    for i in range(2, int(limit ** 0.5) + 1):
        if flags[i]:
            flags[i * i::i] = bytearray(len(flags[i * i::i]))
    return [i for i, f in enumerate(flags) if f]


_PRIMES = _sieve(20_000)


def _rand_geom(rng: random.Random, ple_layer_index: int = 0) -> ple_pack.PleGeometry:
    ngram = rng.choice([2, 3, 4])
    hpn = rng.choice([1, 2, 4, 8])
    vocab = rng.choice([512, 4096, 248320])
    parts = rng.choice([1, 2, 4, 8])
    return ple_pack.PleGeometry(
        vocab_size=vocab, ngram_size=ngram, heads_per_ngram=hpn, ngram_vocab_size_base=rng.randint(50, 3000),
        make_divisible_by=rng.choice([8, 64]), split_ngram_parts=parts,
        embed_dim=(ngram - 1) * hpn * rng.choice([2, 4, 8]), eos_token_id=vocab - 1,
        seed=rng.choice([ple_pack.DEFAULT_PLE_SEED, rng.randrange(2 ** 32)]), ple_layer_index=ple_layer_index,
        ple_layer_id=rng.randint(0, 5))


def _check_multipliers(seed: int) -> None:
    rng = random.Random(seed)
    g = _rand_geom(rng, ple_layer_index=rng.randint(0, 2))
    mult = g.multipliers
    assert len(mult) == g.ngram_size
    base = g.seed + ple_pack.PRIME_1 * g.ple_layer_index
    half = (((1 << 63) - 1) // g.vocab_size) // 2
    for i, m in enumerate(mult):
        exp = 2 * (_splitmix_np((base + ple_pack.GAMMA * (i + 1)) & ple_pack.MASK64) % half) + 1
        assert m == exp and m % 2 == 1 and m > 0
        assert (g.vocab_size - 1) * m < 2 ** 63  # id * mult never wraps int64
    assert ple_pack.splitmix64(seed) == _splitmix_np(seed)
    assert ple_pack.compute_multipliers(g.seed, g.ple_layer_index, g.ngram_size, g.vocab_size) == list(mult)


@pytest.mark.parametrize("seed", range(30))
def test_ple_multipliers_property(seed):
    _check_multipliers(seed)


def test_ple_multiplier_overflow_guard():
    with pytest.raises(ValueError):
        ple_pack.compute_multipliers(1, 0, 3, 1 << 63)


def _check_primes_offsets(seed: int) -> None:
    rng = random.Random(seed)
    layer_index = rng.randint(0, 2)
    g = _rand_geom(rng, ple_layer_index=layer_index)
    n = g.num_heads
    cand = [p for p in _PRIMES if p >= g.ngram_vocab_size_base]
    exp = cand[layer_index * n: layer_index * n + n]
    assert list(g.primes) == exp  # consecutive primes >= base, offset by the layer's heads
    for h in (0, n // 2, n - 1):
        assert ple_pack.find_nth_prime_after(g.ngram_vocab_size_base - 1, layer_index * n + h + 1) == g.primes[h]
    assert g.offsets[0] == 0
    assert all(g.offsets[i + 1] - g.offsets[i] == g.primes[i] for i in range(n - 1))
    assert g.total_rows == sum(g.primes) == g.offsets[-1] + g.primes[-1]
    assert g.padded_rows % g.make_divisible_by == 0
    assert g.total_rows <= g.padded_rows < g.total_rows + g.make_divisible_by
    assert g.shard_rows * g.split_ngram_parts == g.padded_rows
    assert g.table_bytes == g.padded_rows * g.head_dim
    js = g.as_json()
    assert js["primes"] == list(g.primes) and js["offsets"] == list(g.offsets) and js["multipliers"] == list(g.multipliers)


@pytest.mark.parametrize("seed", range(30))
def test_ple_primes_and_offsets_property(seed):
    _check_primes_offsets(seed)


def test_is_prime_matches_sieve():
    ps = set(_PRIMES)
    assert all(ple_pack.is_prime(v) == (v in ps) for v in range(-3, 5000))
    assert ple_pack.find_nth_prime_after(0, 1) == 2 and ple_pack.find_nth_prime_after(100, 1) == 101
    with pytest.raises(ValueError):
        ple_pack.find_nth_prime_after(10, 0)


def _ple_manual(ids, geom, ctx=None):
    """Literal transcription of contract §5.2-5.3 with Python ints (independent of the numpy implementation)."""
    eos = geom.eos_token_id
    h = list(ctx if ctx is not None else [eos] * (geom.ngram_size - 1)) + list(ids)
    off = geom.ngram_size - 1
    out = []
    for i in range(len(ids)):
        t = i + off
        prev = [u for u in range(t) if h[u] == eos]
        seg = 1 + max(prev) if prev else 0
        sh = [h[t - s] if (t - seg >= s and t - s >= 0) else eos for s in range(geom.ngram_size)]
        row = []
        for n in range(2, geom.ngram_size + 1):
            mixed = 0
            for s in range(n):
                mixed ^= sh[s] * geom.multipliers[s]
            for j in range(geom.heads_per_ngram):
                hh = geom.heads_per_ngram * (n - 2) + j
                row.append(mixed % geom.primes[hh] + geom.offsets[hh])
        out.append(row)
    return np.array(out, dtype=np.int64)


def _check_row_ids(seed: int) -> None:
    rng = random.Random(seed)
    g = _rand_geom(rng)
    eos = g.eos_token_id
    ids = [eos if rng.random() < 0.2 else rng.randrange(g.vocab_size) for _ in range(rng.randint(1, 24))]
    rows = ple_pack.ple_row_ids(ids, g)
    assert rows.shape == (len(ids), g.num_heads) and rows.dtype == np.int64
    assert np.array_equal(rows, _ple_manual(ids, g))
    offs, primes = np.array(g.offsets), np.array(g.primes)
    assert np.all(rows >= offs) and np.all(rows < offs + primes)  # head h only addresses its own row range
    assert rows.max() < g.total_rows
    nctx = g.ngram_size - 1
    hist = [eos] * nctx + ids
    cut = rng.randint(1, len(ids))
    tail = ple_pack.ple_row_ids(ids[cut:], g, ctx=hist[cut:cut + nctx])  # decode-time carry-over
    assert np.array_equal(tail, rows[cut:])
    sh = ple_pack.shifted_history(ids, g.ngram_size, eos)
    assert sh.shape == (g.ngram_size, len(ids)) and np.array_equal(sh[0], np.array(ids))
    with pytest.raises(ValueError):
        ple_pack.ple_row_ids([g.vocab_size], g)


@pytest.mark.parametrize("seed", range(30))
def test_ple_row_ids_property(seed):
    _check_row_ids(seed)


def test_ple_decode_weight_scale_property():
    rng = random.Random(0)
    for _ in range(200):
        bits = (rng.randrange(1, 255) << 7) | rng.randrange(128)  # positive finite normal bf16
        raw = struct.pack("<H", bits)
        val = ple_pack.decode_weight_scale(raw, expect_bits=None)
        assert val == float(np.array([bits << 16], dtype=np.uint32).view(np.float32)[0]) and val > 0
    for bad in (0x0000, 0x8000, 0xBBA8, 0x7F80, 0x7FC0):  # zero, -0, negative, inf, nan
        with pytest.raises(AssertionError):
            ple_pack.decode_weight_scale(struct.pack("<H", bad), expect_bits=None)
    with pytest.raises(ValueError):
        ple_pack.decode_weight_scale(b"\x00\x00\x00", expect_bits=None)


# --- FP8 block-128 quantization roundtrip (torch-free: tiny-fixture quantizer + dtypes LUT) ------------------
def _check_fp8_block128(seed: int) -> None:
    rng = np.random.Generator(np.random.PCG64(seed))
    n, k = 128 * int(rng.integers(1, 3)), 128 * int(rng.integers(1, 4))
    w = (rng.standard_normal((n, k)) * float(10.0 ** rng.uniform(-3, 1))).astype(np.float32)
    q, s = qt._fp8_block128(w, rng)
    assert q.dtype == "F8_E4M3" and q.shape == (n, k) and s.dtype == "F32" and s.shape == (n // 128, k // 128)
    codes, scale = q.data, s.data
    assert codes.dtype == np.uint8 and scale.dtype == np.float32 and np.all(scale > 0)
    assert not np.any((codes & 0x7F) == 0x7F)  # no E4M3 NaN codes
    s_el = np.repeat(np.repeat(scale, 128, axis=0), 128, axis=1)
    deq = fp8_e4m3_to_f32(codes) * s_el  # exactly the packer / reference dequant: e4m3 * S[n/128, k/128]
    # RNE E4M3: normal range rel. error <= 2^-4, subnormal range abs. error <= 2^-10 (in scaled units)
    err = np.abs(deq.astype(np.float64) - w.astype(np.float64))
    bound = s_el.astype(np.float64) * (np.abs(w.astype(np.float64)) / s_el / 16.0 + 2.0 ** -10) * (1.0 + 1e-5)
    assert np.all(err <= bound)
    # no saturation: scaled magnitudes stay below 448 by construction (scale >= amax / 448)
    assert np.all(np.abs(w) / s_el <= 448.0 * (1 + 1e-6))
    # re-quantizing the dequantized values at the same scale reproduces the codes exactly (idempotent)
    again = f32_to_fp8_e4m3((deq / s_el).astype(np.float32))
    assert np.array_equal(again, codes)


@pytest.mark.parametrize("seed", range(20))
def test_fp8_block128_quantization_roundtrip_property(seed):
    _check_fp8_block128(seed)


def test_fp8_e4m3_all_finite_codes_roundtrip():
    codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    assert np.array_equal(f32_to_fp8_e4m3(fp8_e4m3_to_f32(codes)), codes)
    assert float(np.abs(fp8_e4m3_to_f32(codes)).max()) == 448.0
    assert ple_pack.fp8_nan_count(np.arange(256, dtype=np.uint8)) == 2  # 0x7F and 0xFF
    assert int(f32_to_fp8_e4m3(np.array([np.nan], dtype=np.float32))[0]) == 0x7F
    assert int(f32_to_fp8_e4m3(np.array([1e9], dtype=np.float32))[0]) == 126  # saturates at +448


# ---------------------------------------------------------------------------
# Pack + round trip
# ---------------------------------------------------------------------------
def test_pack_header_and_slabs(packed):
    path, header, rep = packed
    h = df.read_bundle_header(path)
    assert h.format_version == 2 and h.model_family == df.ModelFamily.QWEN4
    assert h.magic == df.STATOR_MAGIC and h.is_stator_magic
    assert h.tokenizer_kind == df.TokenizerKind.QWEN4_TIKTOKEN
    assert h.dims.is_zero()
    assert h.data_offset % df.STATOR_PAGE_ALIGN == 0 and h.data_bytes % df.STATOR_PAGE_ALIGN == 0
    assert h.unwired_data_offset == h.data_offset + h.data_bytes
    assert h.unwired_data_offset % df.STATOR_PAGE_ALIGN == 0 and h.unwired_data_bytes % df.STATOR_PAGE_ALIGN == 0
    assert h.total_file_bytes == path.stat().st_size == h.unwired_data_offset + h.unwired_data_bytes
    raw = path.read_bytes()
    assert raw[:8] == b"STATOR01"
    assert raw[361:4096] == b"\x00" * (4096 - 361)
    meta = df.read_json_meta(path, h)
    assert meta["schema"] == pq.BUNDLE_SCHEMA_V2 and meta["family"] == "qwen4"
    assert meta["family_config_version"] == 1 and meta["tokenizer"]["kind"] == "qwen4_tiktoken"
    assert meta["quant"]["norms"] == "bf16_raw_w" and meta["quant"]["ple_scale"] == 0.005126953125
    assert meta["dims"]["hc_count"] == 4 and meta["ple"]["primes"][0] == 101


def _ptr(meta, pointer: str):
    """Resolve an RFC 6901 JSON pointer like the C++ `JsonMeta` (`/dims/hidden_size`)."""
    cur = meta
    for part in pointer.lstrip("/").split("/"):
        cur = cur[int(part)] if isinstance(cur, list) else cur[part]
    return cur


def test_metadata_keys_parsed_by_cpp_loader(tiny, packed):
    """The packer emits exactly the JSON pointers `qwen4_config.cpp` / `json_meta.cpp` read; never rename them."""
    path, h, _ = packed
    meta = df.read_json_meta(path, h)
    ck = _src(tiny)
    tc = ck.text_config
    required = ["/schema", "/family", "/family_config_version", "/tokenizer/kind", "/tokenizer/vocab_size",
                "/tokenizer/im_end_id", "/mtp/included", "/ple/seed", "/ple/layer", "/ple/padded_rows",
                "/ple/multipliers/0", "/ple/multipliers/2", "/ple/primes/0", "/ple/primes/15", "/ple/offsets/0",
                "/ple/offsets/15"]
    dims = ["hidden_size", "vocab_size", "num_hidden_layers", "layer_types", "hc_count", "hc_lowrank",
            "num_attention_heads", "num_key_value_heads", "head_dim", "partial_rotary_factor", "rope_parameters",
            "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim", "linear_value_head_dim",
            "linear_conv_kernel_dim", "num_experts", "num_experts_per_tok", "moe_intermediate_size",
            "shared_expert_intermediate_size", "norm_topk_prob", "indexer_n_heads", "indexer_kv_heads",
            "indexer_head_dim", "indexer_budget", "indexer_compress_ratio", "ple_layer_ids", "ple_embed_dim",
            "ple_conv_kernel_size", "ngram_size", "heads_per_ngram", "ngram_vocab_size_base",
            "make_ngram_vocab_size_divisible_by", "split_ngram_parts", "rms_norm_eps", "eos_token_id",
            "mtp_num_hidden_layers",
            # qwen4_config.cpp: `output_gate_type` is a required read (get_string); the others are optional reads
            "output_gate_type", "full_attention_interval", "tie_word_embeddings", "bos_token_id"]
    for p in required + [f"/dims/{k}" for k in dims]:
        _ptr(meta, p)  # KeyError / IndexError == missing pointer
    assert meta["family"] == "qwen4" and meta["family_config_version"] == 1
    assert meta["mtp"]["included"] is True and meta["tokenizer"]["vocab_size"] == tc["vocab_size"]
    assert meta["dims"]["layer_types"] == tc["layer_types"] and meta["dims"]["rope_parameters"] == tc["rope_parameters"]
    assert meta["dims"]["eos_token_id"] == tc["eos_token_id"] and meta["dims"]["norm_topk_prob"] is True
    geom = ple_pack.PleGeometry.from_text_config(tc)
    assert meta["ple"]["layer"] == geom.ple_layer_id and meta["ple"]["padded_rows"] == geom.padded_rows
    assert meta["ple"]["multipliers"] == list(geom.multipliers) and meta["ple"]["unwired"] is True
    assert meta["ple"]["seed"] == geom.seed
    assert meta["mtp"]["layer_types"] == ["full_attention"]


def test_pack_roundtrip_every_tensor(tiny, packed):
    path, h, rep = packed
    ck = _src(tiny)
    descs = df.read_tensor_table(path)
    by = {d.name: d for d in descs}
    assert len(by) == len(descs)
    geom = ple_pack.PleGeometry.from_text_config(ck.text_config)
    table_name = geom.layer_prefix() + ple_pack.PLE_TABLE_SUFFIX
    covered: set[str] = set()
    for d in descs:
        assert d.data_offset % 128 == 0 and (d.aux_bytes == 0 or d.aux_offset % 128 == 0)
        slab = h.unwired_data_bytes if d.tensor_flags & df.TensorFlags.UNWIRED else h.data_bytes
        assert d.data_offset + d.byte_length <= slab
        got = df.read_tensor_payload(path, h, d)
        if d.name == table_name:
            assert d.quant_kind == df.QuantKind.FP8_EMBEDDING and d.dtype == df.DTypeId.FP8_E4M3
            assert d.tensor_flags == df.TensorFlags.UNWIRED and d.aux_bytes == 0
            assert d.scalar_scale == np.float32(0.005126953125)
            assert tuple(d.shape) == (geom.padded_rows, geom.head_dim)
            (ss,) = ple_pack.collect_ple_shards(ck.tensors).values()
            assert got == b"".join(pq.Payload.of(ck.tensors[n]).read() for n in ss.names)
            covered.update(ss.names)
            continue
        src = ck.tensors[d.name]
        assert got == pq.Payload.of(src).read(), d.name
        covered.add(d.name)
        is_mtp = d.name.startswith("mtp.")
        assert bool(d.tensor_flags & df.TensorFlags.MTP_MODULE) == is_mtp
        assert not d.tensor_flags & df.TensorFlags.UNWIRED
        if ".mlp.experts." in d.name:
            assert d.quant_kind == df.QuantKind.FP8_BLOCK128 and d.dtype == df.DTypeId.FP8_E4M3 and d.group_size == 128
            sname = d.name[: -len(".weight")] + ".weight_scale_inv"
            assert df.read_tensor_payload(path, h, d, aux=True) == pq.Payload.of(ck.tensors[sname]).read()
            covered.add(sname)
        else:
            assert d.quant_kind == df.QuantKind.NONE and d.aux_bytes == 0
            exp_dt = {"BF16": df.DTypeId.BF16, "I64": df.DTypeId.U64}[src.dtype]
            assert d.dtype == exp_dt and tuple(d.shape) == src.shape
    skipped = {n for n in ck.tensors if n.startswith("model.visual.")}
    assert skipped and not skipped & set(by)
    assert covered | skipped == set(ck.tensors)  # every source tensor accounted for exactly once


def test_norm_weights_verbatim_not_folded(tiny, packed):
    path, h, _ = packed
    ck = _src(tiny)
    descs = {d.name: d for d in df.read_tensor_table(path)}
    n = "model.language_model.layers.3.self_attn.q_norm.weight"
    d = descs[n]
    assert d.dtype == df.DTypeId.BF16 and d.quant_kind == df.QuantKind.NONE
    assert df.read_tensor_payload(path, h, d) == pq.Payload.of(ck.tensors[n]).read()


def test_mtp_tensors_trail_the_wired_slab(packed):
    path, h, rep = packed
    descs = df.read_tensor_table(path)
    mtp = [d for d in descs if d.tensor_flags & df.TensorFlags.MTP_MODULE]
    trunk = [d for d in descs if not d.tensor_flags & (df.TensorFlags.MTP_MODULE | df.TensorFlags.UNWIRED)]
    assert mtp and trunk
    start = min(d.data_offset for d in mtp)
    assert start >= max(max(d.data_offset + d.byte_length, d.aux_offset + d.aux_bytes) for d in trunk)
    meta = df.read_json_meta(path)
    assert meta["mtp"]["included"] and meta["mtp"]["wired_offset"] == start == rep["slab_bytes"]["mtp_wired_offset"]
    assert rep["raw_bytes"]["wired_mtp"] == sum(d.byte_length + d.aux_bytes for d in mtp)


def test_byte_report_accounts_all_source_bytes(tiny, packed):
    _, _, rep = packed
    ck = _src(tiny)
    rb = rep["raw_bytes"]
    total = sum(t.nbytes for t in ck.tensors.values())
    assert rb["wired_trunk"] + rb["wired_mtp"] + rb["unwired"] + rb["skipped_visual"] == total == ck.total_size
    idx = pq.index_byte_report(tiny)
    for k in ("wired_trunk", "wired_mtp", "unwired", "skipped_visual"):
        assert idx["raw_bytes"][k] == rb[k], k
    geom = ple_pack.PleGeometry.from_text_config(ck.text_config)
    assert rb["unwired"] == geom.table_bytes == rep["slab_bytes"]["unwired_cursor"]


def test_no_mtp(tiny, tmp_path):
    out = tmp_path / "nomtp.stator"
    _, rep = pq.pack(tiny, out, include_mtp=False, checksums=None, fingerprint=None)
    descs = df.read_tensor_table(out)
    assert not any(d.tensor_flags & df.TensorFlags.MTP_MODULE for d in descs)
    assert not any(d.name.startswith("mtp.") for d in descs)
    assert rep["raw_bytes"]["wired_mtp"] == 0 and rep["raw_bytes"]["excluded_mtp"] > 0
    assert df.read_json_meta(out)["mtp"]["included"] is False


def test_streaming_writer_byte_identical_to_reference_writer(packed, tmp_path):
    path, h, _ = packed
    descs = df.read_tensor_table(path, h)
    meta = df.read_json_meta(path, h)
    # Rebuild identical TensorInputs (in-memory bytes) and feed the canonical writer.
    tensors = []
    for d in descs:
        aux = df.read_tensor_payload(path, h, d, aux=True) if d.aux_bytes else None
        tensors.append(df.TensorInput(
            name=d.name, dtype=d.dtype, quant_kind=d.quant_kind, shape=tuple(d.shape),
            data=df.read_tensor_payload(path, h, d), aux=aux, layout_flags=d.layout_flags, group_size=d.group_size,
            scalar_scale=d.scalar_scale, tensor_flags=d.tensor_flags, checksum_xxh64=d.checksum_xxh64))
    ref = tmp_path / "ref.stator"
    df.write_v2_bundle(ref, tensors, model_family=df.ModelFamily.QWEN4, tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN,
                       metadata_json=meta, model_fp=h.model_fp, source_sha256=h.source_sha256)
    assert _sha(ref) == _sha(path)
    # and the streaming writer itself on in-memory payloads (checksums carried through when hashing is off)
    again = tmp_path / "again.stator"
    pq.write_bundle_streaming(again, tensors, metadata_json=meta, source_sha256=h.source_sha256,
                              checksums=False, fingerprint=False)
    a = again.read_bytes()
    b = path.read_bytes()
    assert a[:88] == b[:88] and a[120:] == b[120:]  # identical except model_fp (zeros when fingerprint=False)


def test_legacy_dynamo01_magic_option_and_compat(tiny, packed, tmp_path):
    path, h, _ = packed
    legacy = tmp_path / "legacy.dynamo"
    header, _ = pq.pack(tiny, legacy, checksums=None, fingerprint=None, magic=df.DYNAMO_MAGIC)
    assert header.magic == df.DYNAMO_MAGIC and not header.is_stator_magic
    a, b = path.read_bytes(), legacy.read_bytes()
    assert a[:8] == b"STATOR01" and b[:8] == b"DYNAMO01"
    assert a[8:] == b[8:]  # identical layout / payloads / metadata / checksums: only the magic differs
    hl = df.read_bundle_header(legacy)  # DYNAMO01 v2 stays readable
    assert hl.is_v2 and hl.family == df.ModelFamily.QWEN4 and hl.magic == b"DYNAMO01"
    assert df.read_tensor_table(legacy, hl) == df.read_tensor_table(path, h)
    assert df.read_json_meta(legacy, hl) == df.read_json_meta(path, h)
    assert hl.pack() == b[:4096]  # unpack keeps the original magic: header re-packs byte-identically
    # streaming writer honours `magic` directly too
    direct = tmp_path / "direct.stator"
    pq.write_bundle_streaming(direct, [df.TensorInput("a", df.DTypeId.U8, df.QuantKind.NONE, (2,), b"zz")],
                              checksums=False, fingerprint=False)
    assert direct.read_bytes()[:8] == b"STATOR01"


def test_hash_slots_are_zero_when_libs_missing(packed):
    path, h, _ = packed
    if _has("blake3"):
        pytest.skip("blake3 installed; model_fp covered by test_checksums_and_model_fp")
    assert h.model_fp == b"\x00" * 32
    if not _has("xxhash"):
        assert all(d.checksum_xxh64 == 0 for d in df.read_tensor_table(path, h))


@pytest.mark.skipif(not HAS_HASHES, reason="xxhash/blake3 not installed")
def test_checksums_and_model_fp(packed):
    import blake3
    import xxhash

    path, h, _ = packed
    descs = df.read_tensor_table(path, h)
    for d in descs:
        assert d.checksum_xxh64 == xxhash.xxh64(df.read_tensor_payload(path, h, d), seed=0).intdigest(), d.name
    raw = path.read_bytes()
    table = raw[h.table_offset:h.table_offset + h.table_bytes]
    js = raw[h.json_meta_offset:h.json_meta_offset + h.json_meta_bytes]
    assert h.model_fp == blake3.blake3(table + js).digest() != b"\x00" * 32


def test_pack_is_reproducible(tiny, packed, tmp_path):
    path, _, _ = packed
    out = tmp_path / "again.stator"
    pq.pack(tiny, out, checksums=None, fingerprint=None)
    assert _sha(out) == _sha(path)


def _copy_fixture(tiny: Path, dst: Path) -> Path:
    shutil.copytree(tiny, dst)
    return dst


def _rewrite_tensor(fx: Path, name: str, mutate) -> None:
    ck = pq.scan_checkpoint(fx)
    t = ck.tensors[name]
    with open(t.path, "r+b") as f:
        f.seek(t.offset)
        buf = bytearray(f.read(t.nbytes))
        mutate(buf)
        f.seek(t.offset)
        f.write(bytes(buf))


def test_fp8_nan_code_rejected(tiny, tmp_path):
    fx = _copy_fixture(tiny, tmp_path / "fx")
    _rewrite_tensor(fx, "model.language_model.layers.2.mlp.experts.5.up_proj.weight", lambda b: b.__setitem__(17, 0x7F))
    with pytest.raises(AssertionError, match="NaN"):
        pq.pack(fx, tmp_path / "x.stator", checksums=False, fingerprint=False)
    assert not (tmp_path / "x.stator").exists() and not (tmp_path / "x.stator.part").exists()


def test_bad_ple_buffer_rejected(tiny, tmp_path):
    fx = _copy_fixture(tiny, tmp_path / "fx")
    _rewrite_tensor(fx, "model.language_model.layers.1.ple.ple_embedding.layer_multipliers",
                    lambda b: b.__setitem__(0, b[0] ^ 2))
    with pytest.raises(AssertionError, match="layer_multipliers"):
        pq.build_plan(fx)


def test_unclassified_tensor_rejected(tiny, tmp_path):
    fx = _copy_fixture(tiny, tmp_path / "fx")
    extra = {"model.language_model.layers.0.mystery.weight": qt.RawTensor("BF16", (4,), np.zeros(4, np.uint16))}
    qt.write_safetensors(fx / "model-00003-of-00002.safetensors", extra)
    idx = json.loads((fx / "model.safetensors.index.json").read_text())
    idx["weight_map"]["model.language_model.layers.0.mystery.weight"] = "model-00003-of-00002.safetensors"
    (fx / "model.safetensors.index.json").write_text(json.dumps(idx))
    with pytest.raises(AssertionError, match="unclassified"):
        pq.build_plan(fx)


def test_infer_spec_rejects_wrong_layer_kind(tiny):
    tc = _src(tiny).text_config
    with pytest.raises(KeyError):
        pq.infer_tensor_spec("model.language_model.layers.0.self_attn.q_proj.weight", tc)  # layer 0 is GDN
    with pytest.raises(KeyError):
        pq.infer_tensor_spec("model.language_model.layers.3.linear_attn.A_log", tc)
    with pytest.raises(KeyError):
        pq.infer_tensor_spec("model.language_model.layers.0.mlp.experts.8.up_proj.weight", tc)  # E = 8
    with pytest.raises(KeyError):
        pq.infer_tensor_spec("model.language_model.layers.2.ple.key_proj.weight", tc)  # PLE lives on layer 1


def test_cli_dry_run_and_pack(tiny, tmp_path, capsys):
    rj = tmp_path / "rep.json"
    assert pq.main([str(tiny), "--dry-run", "--report-json", str(rj)]) == 0
    assert "wired_trunk" in capsys.readouterr().out and json.loads(rj.read_text())["raw_bytes"]["unwired"] > 0
    assert pq.main([str(tiny), "--index-only"]) == 0
    out = tmp_path / "cli.stator"
    assert pq.main([str(tiny), "-o", str(out), "--allow-missing-hashes"]) == 0
    hdr = df.read_bundle_header(out)
    assert hdr.format_version == 2 and hdr.magic == b"STATOR01"
    old = tmp_path / "cli.dynamo"
    assert pq.main([str(tiny), "-o", str(old), "--allow-missing-hashes", "--magic", "DYNAMO01"]) == 0
    assert df.read_bundle_header(old).magic == b"DYNAMO01"
    assert old.read_bytes()[8:] == out.read_bytes()[8:]


# ---------------------------------------------------------------------------
# Real 35B checkpoint byte budget (skips unless QWEN4_MODEL_DIR is set, e.g. CI has no weights)
# ---------------------------------------------------------------------------
@needs_real_index
def test_real_35b_index_only_byte_budget():
    rep = pq.index_byte_report(REAL_DIR)
    assert rep["raw_bytes"]["wired_trunk"] == 37_870_823_962
    assert rep["raw_bytes"]["wired_mtp"] == 912_139_776
    assert rep["raw_bytes"]["unwired"] == 20_480_458_752
    assert rep["raw_bytes"]["skipped_visual"] == 893_142_496 and rep["visual_count"] == 333
    assert rep["source_total_size"] == 60_156_564_986 and rep["source_keys"] == 64_361
    assert pq.verify_35b_report(rep) == []


@needs_real_shards
def test_real_35b_header_byte_budget_and_layout():
    plan = pq.build_plan(REAL_DIR)
    rep = pq.byte_report(plan)
    assert pq.verify_35b_report(rep) == []
    rb, sb, nt = rep["raw_bytes"], rep["slab_bytes"], rep["tensors"]
    assert (rb["wired_trunk"], rb["wired_mtp"], rb["unwired"]) == (37_870_823_962, 912_139_776, 20_480_458_752)
    assert rb["wired_total"] == 38_782_963_738 and rb["skipped_visual"] == 893_142_496
    assert sb["unwired_slab"] == sb["unwired_cursor"] == 20_480_458_752  # 16384 * 1,250,028: no padding
    assert sb["wired_slab"] % df.STATOR_PAGE_ALIGN == 0 and sb["wired_slab"] >= rb["wired_total"]
    assert sb["mtp_wired_offset"] >= sb["trunk_wired_end"]
    assert nt["fp8_block128"] == 31_488 and nt["ple_table"] == 1 and nt["skipped_visual"] == 333
    assert nt["source_keys_mtp"] == 1_565 and nt["source_keys_ple_table"] == 128
    assert nt["source_keys_trunk"] + nt["source_keys_mtp"] + nt["source_keys_ple_table"] + 333 == 64_361
    assert plan.ple_scalar_scale == 0.005126953125
    table = next(p.tensor for p in plan.tensors if p.category == pq.CAT_PLE_TABLE)
    assert tuple(table.shape) == (160_003_584, 128) and table.tensor_flags == df.TensorFlags.UNWIRED
    shard_idx = [int(ple_pack.PLE_SHARD_RE.match(n).group("idx"))
                 for n in next(p.source_names for p in plan.tensors if p.category == pq.CAT_PLE_TABLE)]
    assert shard_idx == list(range(128))
    no_mtp = pq.byte_report(pq.build_plan(plan.checkpoint, include_mtp=False))
    assert no_mtp["raw_bytes"]["wired_mtp"] == 0 and no_mtp["raw_bytes"]["excluded_mtp"] == 912_139_776
    assert no_mtp["raw_bytes"]["wired_trunk"] == 37_870_823_962
    assert pq.verify_35b_report(no_mtp, mtp_included=False) == []


@needs_real_shards
def test_real_35b_ple_buffers_match_formulas():
    ck = pq.scan_checkpoint(REAL_DIR)
    geom = ple_pack.PleGeometry.from_text_config(ck.text_config)
    lp = geom.layer_prefix() + "ple.ple_embedding."
    get = lambda n: np.frombuffer(pq.Payload.of(ck.tensors[lp + n]).read(), dtype="<i8").tolist()
    assert tuple(get("layer_multipliers")) == ple_pack.QWEN4_35B_MULTIPLIERS == geom.multipliers
    assert tuple(get("ngram_heads_vocab_sizes")) == ple_pack.QWEN4_35B_PRIMES == geom.primes
    assert tuple(get("ngram_heads_offsets")) == ple_pack.QWEN4_35B_OFFSETS == geom.offsets
    assert ple_pack.decode_weight_scale(pq.Payload.of(ck.tensors[lp + "ngram_embedding.weight_scale"]).read()) == 0.005126953125


# ---------------------------------------------------------------------------
# hypothesis variants (optional; seeded + derandomized)
# ---------------------------------------------------------------------------
if HAS_HYPOTHESIS:
    _SET = settings(derandomize=True, database=None, max_examples=25, deadline=None)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_ple_multipliers(seed):
        _check_multipliers(seed)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_ple_primes_and_offsets(seed):
        _check_primes_offsets(seed)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_ple_row_ids(seed):
        _check_row_ids(seed)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_fp8_block128_roundtrip(seed):
        _check_fp8_block128(seed)
