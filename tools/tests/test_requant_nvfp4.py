"""Qwen4 FP8 -> NVFP4 streaming re-quantizer (`tools/packers/qwen4/requant_nvfp4.py`).

Covers: E2M1 codec (LUT, nibble order, RNE ties, sign), two-level NVFP4 quantization properties (exact
reconstruction formula, error bounds, calibrated <= RTN under L1, all-zero experts, no E4M3 NaN scales), the aux
layout (E4M3 [E,N,K/16] | pad16 | F32 [E]), full tiny-fixture bundle round trips (STATOR01 + DYNAMO01 inputs,
with / without MTP, multi-chunk PLE streaming, bit-identical verbatim tensors, bit-exact NVFP4 stacks), checksums,
and a tracemalloc peak-RAM proof that the repacker streams (peak independent of bundle size) + the 35B budget.

Seeded property loops always run; `hypothesis` variants (derandomized) run when it is installed.  torch-free.
"""

from __future__ import annotations

import hashlib
import json
import random
import tracemalloc
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from tools.common import dtypes as dt  # noqa: E402
from tools.common import stator_format as df  # noqa: E402
from tools.eval import qwen4_tiny as qt  # noqa: E402
from tools.packers.qwen4 import pack_qwen4 as pq  # noqa: E402
from tools.packers.qwen4 import ple_pack  # noqa: E402
from tools.packers.qwen4 import requant_nvfp4 as rq  # noqa: E402

try:  # hypothesis is optional: seeded loops below always run
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_HYPOTHESIS = False


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


HAS_HASHES = _has("xxhash") and _has("blake3")
CHUNK = 4096  # small copy chunk: forces multi-chunk streaming of every verbatim tensor on the tiny fixture
GIT = "test-sha"  # pinned packer.git_sha -> outputs are comparable byte-for-byte


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _l1(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.sum(np.abs(a.astype(np.float64) - b.astype(np.float64))))


def _rel_l2(w: np.ndarray, w_hat: np.ndarray) -> float:
    w64 = w.astype(np.float64)
    den = float(np.linalg.norm(w64))
    return float(np.linalg.norm(w64 - w_hat.astype(np.float64))) / den if den > 0 else 0.0


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("qwen4_tiny_nvfp4")
    qt.write_tiny_fixture(d, golden=False)
    return d


@pytest.fixture(scope="module")
def src_stator(tiny, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("qwen4_fp8") / "tiny-fp8.stator"
    pq.pack(tiny, out, checksums=None, fingerprint=None)
    return out


@pytest.fixture(scope="module")
def src_dynamo(tiny, tmp_path_factory) -> Path:
    out = tmp_path_factory.mktemp("qwen4_fp8_legacy") / "tiny-fp8.dynamo"
    pq.pack(tiny, out, checksums=None, fingerprint=None, magic=df.DYNAMO_MAGIC)
    return out


@pytest.fixture(scope="module")
def nvfp4(src_stator, tmp_path_factory):
    out = tmp_path_factory.mktemp("qwen4_nvfp4") / "tiny-nvfp4.stator"
    header, rep = rq.requant_bundle(src_stator, out, chunk_bytes=CHUNK, git_sha=GIT)
    return out, header, rep


@pytest.fixture(scope="module")
def nvfp4_nomtp(src_stator, tmp_path_factory):
    out = tmp_path_factory.mktemp("qwen4_nvfp4_nomtp") / "tiny-nvfp4-nomtp.stator"
    header, rep = rq.requant_bundle(src_stator, out, include_mtp=False, chunk_bytes=CHUNK, git_sha=GIT)
    return out, header, rep


@pytest.fixture(scope="module")
def nvfp4_fp8d(src_dynamo, tmp_path_factory):
    out = tmp_path_factory.mktemp("qwen4_nvfp4_fp8d") / "tiny-nvfp4-fp8d.stator"
    header, rep = rq.requant_bundle(src_dynamo, out, fp8_dense=True, chunk_bytes=CHUNK, git_sha=GIT)
    return out, header, rep


# ---------------------------------------------------------------------------
# 1. E2M1 codec
# ---------------------------------------------------------------------------
def test_e2m1_lut_values():
    assert dt.E2M1_POS.tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    codes = np.arange(16, dtype=np.uint8)
    vals = dt.fp4_e2m1_to_f32(codes)
    assert vals[:8].tolist() == [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
    assert vals[8:].tolist() == [-0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]
    # every representable value encodes back to its own code (code 8 == -0.0 canonicalizes to 0)
    enc = dt.f32_to_fp4_e2m1(vals)
    assert enc.tolist() == [0, 1, 2, 3, 4, 5, 6, 7, 0, 9, 10, 11, 12, 13, 14, 15]


def test_e2m1_rne_ties_sign_and_saturation():
    ties = np.array([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0], dtype=np.float32)
    # ties go to the even code: 0.25->0(0) 0.75->2(1.0) 1.25->2(1.0) 1.75->4(2.0) 2.5->4(2.0) 3.5->6(4.0) 5->6(4.0)
    assert dt.f32_to_fp4_e2m1(ties).tolist() == [0, 2, 2, 4, 4, 6, 6]
    assert dt.f32_to_fp4_e2m1(-ties).tolist() == [8, 10, 10, 12, 12, 14, 14]
    assert int(dt.f32_to_fp4_e2m1(np.array([-0.0], np.float32))[0]) == 0  # -0.0 -> +0 code
    assert int(dt.f32_to_fp4_e2m1(np.array([-1.0], np.float32))[0]) == 10
    assert dt.f32_to_fp4_e2m1(np.array([7.0, 1e30, -1e30], np.float32)).tolist() == [7, 7, 15]  # saturate at 6


def _nearest_e2m1_mag_ref(a: float) -> int:
    """Brute-force reference: nearest magnitude code, ties -> even code index (RNE on the 3-bit code)."""
    d = [abs(a - float(v)) for v in dt.E2M1_POS]
    best = min(d)
    idx = [i for i, v in enumerate(d) if v == best]
    return idx[0] if len(idx) == 1 else next(i for i in idx if i % 2 == 0)


def test_e2m1_encode_matches_bruteforce_rne():
    rng = np.random.Generator(np.random.PCG64(1))
    xs = np.concatenate([rng.uniform(-7, 7, 4000), np.arange(-28, 29) / 4.0]).astype(np.float32)
    got = dt.f32_to_fp4_e2m1(xs)
    for x, g in zip(xs.tolist(), got.tolist()):
        assert (g & 7) == _nearest_e2m1_mag_ref(abs(x)), x
        assert (g >> 3) == (1 if x < 0 else 0), x  # sign bit for every negative non-zero input


def test_e2m1_nibble_pack_unpack():
    allb = np.arange(256, dtype=np.uint8).reshape(16, 16)
    codes = dt.unpack_e2m1_pairs(allb)
    assert codes.shape == (16, 32)
    assert np.array_equal(codes[:, 0::2], allb & 0x0F) and np.array_equal(codes[:, 1::2], allb >> 4)  # low = even k
    assert np.array_equal(dt.pack_e2m1_pairs(codes), allb)
    assert dt.pack_e2m1_pairs(np.array([[1, 15]], np.uint8)).tolist() == [[0xF1]]
    with pytest.raises(ValueError):
        dt.pack_e2m1_pairs(np.zeros((1, 3), np.uint8))


# ---------------------------------------------------------------------------
# 1b. Two-level NVFP4 quantization properties
# ---------------------------------------------------------------------------
def _block_sd(sc: np.ndarray, gs: np.float32) -> np.ndarray:
    return np.repeat(dt.fp8_e4m3_to_f32(sc) * np.float32(gs), rq.NVFP4_GROUP, axis=1)


def _check_quant(seed: int) -> None:
    rng = np.random.Generator(np.random.PCG64(seed))
    n = int(rng.integers(1, 40))
    k = 16 * int(rng.integers(1, 12))
    scale = float(10.0 ** rng.uniform(-4, 2))
    kind = int(rng.integers(0, 3))
    if kind == 0:
        w = rng.standard_normal((n, k)) * scale
    elif kind == 1:  # heavy tails / outliers
        w = rng.standard_t(3, (n, k)) * scale
    else:  # mixed-magnitude rows + exact zeros
        w = rng.standard_normal((n, k)) * scale * (10.0 ** rng.uniform(-3, 0, (n, 1)))
        w[rng.random((n, k)) < 0.1] = 0.0
    w = w.astype(np.float32)

    packed, sc, gs = rq.quantize_expert_nvfp4(w)
    assert packed.dtype == np.uint8 and packed.shape == (n, k // 2)
    assert sc.dtype == np.uint8 and sc.shape == (n, k // 16)
    assert isinstance(gs, np.float32)
    assert not np.any((sc & 0x7F) == 0x7F)  # zero E4M3 NaN codes
    assert not np.any(sc & 0x80)            # block scales are non-negative
    amax = float(np.max(np.abs(w)))
    assert gs == (np.float32(amax / 2688.0) if amax > 0 else np.float32(1.0))
    # bit-identical to the shared dtypes reference quantizer
    p_ref, s_ref, g_ref = dt.quantize_nvfp4(w, fouroversix_mae=True)
    assert np.array_equal(packed, p_ref) and np.array_equal(sc, s_ref) and gs == g_ref

    # exact reconstruction formula: s_tensor * (e4m3(s_block) * e2m1(q)), one F32 rounding
    w_hat = rq.dequantize_expert_nvfp4(packed, sc, gs)
    codes = dt.unpack_e2m1_pairs(packed)
    manual = np.float32(gs) * (dt.fp8_e4m3_to_f32(np.repeat(sc, 16, axis=1)) * dt.fp4_e2m1_to_f32(codes))
    assert np.array_equal(w_hat, manual.astype(np.float32))
    assert np.array_equal(w_hat, dt.dequant_nvfp4(packed, sc, float(gs)))

    # per-element bound: grid half-gap <= 1 * sd inside [-6 sd, 6 sd], saturation outside
    sd = _block_sd(sc, gs).astype(np.float64)
    err = np.abs(w.astype(np.float64) - w_hat.astype(np.float64))
    bound = np.maximum(sd, np.abs(w.astype(np.float64)) - 6.0 * sd) * (1 + 1e-5) + 1e-30
    assert np.all(err <= bound)
    if kind == 0 and n * k >= 256:
        assert _rel_l2(w, w_hat) < 0.2

    # calibrated (4-over-6 by L1) <= plain bmax/6 RTN under the selection metric (L1); refine <= calibrated
    p6, s6, g6 = rq.quantize_expert_nvfp4(w, calibrated=False)
    pr, sr, gr = rq.quantize_expert_nvfp4(w, refine=True)
    assert g6 == gs == gr
    e_cal = _l1(w, w_hat)
    e_rtn = _l1(w, rq.dequantize_expert_nvfp4(p6, s6, g6))
    e_ref = _l1(w, rq.dequantize_expert_nvfp4(pr, sr, gr))
    assert e_cal <= e_rtn * (1 + 1e-5) + 1e-30
    assert e_ref <= e_cal * (1 + 1e-5) + 1e-30
    assert not np.any((sr & 0x7F) == 0x7F)


@pytest.mark.parametrize("seed", range(25))
def test_nvfp4_quantize_property(seed):
    _check_quant(seed)


def test_nvfp4_all_zero_expert():
    w = np.zeros((8, 64), np.float32)
    for kw in ({}, {"calibrated": False}, {"refine": True}):
        packed, sc, gs = rq.quantize_expert_nvfp4(w, **kw)
        assert gs == np.float32(1.0) and not packed.any() and not sc.any()
        assert not rq.dequantize_expert_nvfp4(packed, sc, gs).any()
    # zero rows inside a non-zero expert stay exactly zero
    w[3] = np.linspace(-1, 1, 64, dtype=np.float32)
    packed, sc, gs = rq.quantize_expert_nvfp4(w)
    w_hat = rq.dequantize_expert_nvfp4(packed, sc, gs)
    assert not w_hat[[0, 1, 2, 4, 5, 6, 7]].any() and gs == np.float32(1.0 / 2688.0)


def test_nvfp4_exact_grid_values_roundtrip():
    """Weights already on the two-level grid (gs = amax/2688 = 2^-12 exactly) reconstruct bit-exactly."""
    rng = np.random.Generator(np.random.PCG64(7))
    codes = rng.integers(0, 16, size=(4, 64)).astype(np.uint8)
    codes[:, 0::16] = 7    # every block holds a +6 -> bmax / 6 == its E4M3 block scale exactly
    codes[1, 16] = 15      # ... or a -6
    block_s = np.array([[448.0, 64.0, 12.0, 1.0], [0.5, 448.0, 3.5, 96.0],
                        [2.0, 2.0, 2.0, 2.0], [0.125, 7.0, 240.0, 0.0625]], np.float32)  # all exact E4M3
    w = dt.fp4_e2m1_to_f32(codes) * np.repeat(block_s, 16, axis=1) * np.float32(2.0 ** -12)
    assert float(np.max(np.abs(w))) == 6 * 448 * 2.0 ** -12  # amax / 2688 == 2^-12
    packed, sc, gs = rq.quantize_expert_nvfp4(w)
    assert gs == np.float32(2.0 ** -12)
    assert np.array_equal(dt.fp8_e4m3_to_f32(sc), block_s)
    assert np.array_equal(rq.dequantize_expert_nvfp4(packed, sc, gs), w)


def test_nvfp4_quantize_rejects_bad_input():
    with pytest.raises(ValueError):
        rq.quantize_expert_nvfp4(np.zeros((4, 24), np.float32))
    with pytest.raises(ValueError):
        rq.quantize_expert_nvfp4(np.zeros((64,), np.float32))
    bad = np.zeros((2, 16), np.float32)
    bad[1, 3] = np.nan
    with pytest.raises(ValueError):
        rq.quantize_expert_nvfp4(bad)
    with pytest.raises(ValueError):
        rq.dequantize_expert_nvfp4(np.zeros((2, 8), np.uint8), np.full((2, 1), 0x7F, np.uint8), 1.0)
    with pytest.raises(ValueError):
        rq.dequantize_expert_nvfp4(np.zeros((2, 8), np.uint8), np.zeros((2, 2), np.uint8), 1.0)


def test_dequantize_stacked_per_expert_scales():
    rng = np.random.Generator(np.random.PCG64(3))
    E, N, K = 3, 5, 32
    ws = [(rng.standard_normal((N, K)) * (e + 1)).astype(np.float32) for e in range(E)]
    q = [rq.quantize_expert_nvfp4(w) for w in ws]
    packed = np.stack([p for p, _, _ in q])
    blocks = np.stack([s for _, s, _ in q])
    ts = np.array([g for _, _, g in q], np.float32)
    stacked = rq.dequantize_expert_nvfp4(packed, blocks, ts)
    for e in range(E):
        assert np.array_equal(stacked[e], rq.dequantize_expert_nvfp4(*q[e]))
    with pytest.raises(ValueError):
        rq.dequantize_expert_nvfp4(packed, blocks, ts[:2])


# ---------------------------------------------------------------------------
# 2. Aux layout
# ---------------------------------------------------------------------------
@pytest.mark.parametrize("E,N,K", [(3, 5, 16), (1, 1, 16), (2, 4, 32), (4, 3, 48), (7, 3, 80), (8, 256, 128)])
def test_aux_layout_roundtrip(E, N, K):
    rng = np.random.Generator(np.random.PCG64(E * 1000 + N * 10 + K))
    finite = np.array([c for c in range(128) if c != 0x7F], np.uint8)
    blocks = rng.choice(finite, size=(E, N, K // 16)).astype(np.uint8)
    ts = rng.uniform(1e-6, 1.0, E).astype(np.float32)
    aux = rq.pack_nvfp4_aux(blocks, ts)
    sb = E * N * (K // 16)
    off = df.align_up(sb, 16)
    assert len(aux) == rq.nvfp4_aux_bytes(E, N, K) == off + 4 * E
    assert rq.nvfp4_block_scale_bytes(E, N, K) == sb and rq.nvfp4_tensor_scale_offset(E, N, K) == off
    assert off % 16 == 0 and off - sb < 16
    assert aux[:sb] == blocks.tobytes() and aux[sb:off] == b"\x00" * (off - sb)
    assert aux[off:] == ts.astype("<f4").tobytes()
    b2, t2 = rq.unpack_nvfp4_aux(aux, E, N, K)
    assert np.array_equal(b2, blocks) and np.array_equal(t2, ts)
    assert rq.nvfp4_data_bytes(E, N, K) == E * N * K // 2
    with pytest.raises(ValueError):
        rq.unpack_nvfp4_aux(aux + b"\x00", E, N, K)


def test_aux_padding_cases():
    assert rq.nvfp4_aux_bytes(3, 5, 16) == 16 + 12   # 15 B scales -> 1 B pad
    assert rq.nvfp4_aux_bytes(1, 1, 16) == 16 + 4    # 1 B scales -> 15 B pad
    assert rq.nvfp4_aux_bytes(2, 4, 32) == 16 + 8    # already aligned
    assert rq.nvfp4_aux_bytes(256, 512, 2048) == 256 * 512 * 128 + 1024
    with pytest.raises(ValueError):
        rq.nvfp4_aux_bytes(1, 1, 24)
    with pytest.raises(ValueError):
        rq.pack_nvfp4_aux(np.full((1, 1, 1), 0xFF, np.uint8), np.ones(1, np.float32))
    with pytest.raises(ValueError):
        rq.pack_nvfp4_aux(np.zeros((2, 1, 1), np.uint8), np.ones(3, np.float32))


def test_tensor_name_helpers():
    for mtp in (False, True):
        for layer in (0, 7, 39):
            for proj in rq.NVFP4_PROJS:
                n = rq.nvfp4_expert_tensor_name(layer, proj, mtp=mtp)
                assert n.endswith(".mlp.experts." + proj + ".nvfp4") and len(n.encode()) < df.STATOR_NAME_MAX
                assert n.startswith("mtp.layers." if mtp else "model.language_model.layers.")
                assert rq.parse_nvfp4_expert_tensor_name(n) == (mtp, layer, proj)
    assert rq.nvfp4_expert_tensor_name(3, "gate_proj") == "model.language_model.layers.3.mlp.experts.gate_proj.nvfp4"
    assert rq.nvfp4_expert_tensor_name(0, "down_proj", mtp=True) == "mtp.layers.0.mlp.experts.down_proj.nvfp4"
    assert rq.parse_nvfp4_expert_tensor_name("model.language_model.layers.3.mlp.experts.0.gate_proj.weight") is None
    assert rq.source_expert_tensor_name(2, 5, "up_proj") == "model.language_model.layers.2.mlp.experts.5.up_proj.weight"
    with pytest.raises(ValueError):
        rq.nvfp4_expert_tensor_name(0, "w1")


# ---------------------------------------------------------------------------
# 3. Bundle round trip on the tiny fixture
# ---------------------------------------------------------------------------
def _descs(path: Path) -> tuple[df.StatorHeader, dict[str, df.StatorTensorDesc]]:
    h = df.read_bundle_header(path)
    return h, {d.name: d for d in df.read_tensor_table(path, h)}


def _src_experts(src_descs: dict[str, df.StatorTensorDesc]) -> dict[tuple[bool, int, str], list[df.StatorTensorDesc]]:
    groups: dict[tuple[bool, int, str], dict[int, df.StatorTensorDesc]] = {}
    for n, d in src_descs.items():
        m = rq._SRC_EXPERT_RE.match(n)
        if m:
            groups.setdefault((m.group("root") == "mtp.", int(m.group("l")), m.group("proj")), {})[int(m.group("e"))] = d
    return {k: [v[e] for e in range(len(v))] for k, v in groups.items()}


def test_nvfp4_header(nvfp4, src_stator):
    path, header, rep = nvfp4
    h = df.read_bundle_header(path)
    hs = df.read_bundle_header(src_stator)
    assert h.magic == b"STATOR01" and h.is_stator_magic and h.format_version == 2
    assert h.weight_tier == 1 == rq.WEIGHT_TIER_NVFP4_G16 and h.family == df.ModelFamily.QWEN4
    assert h.tokenizer_kind == hs.tokenizer_kind == df.TokenizerKind.QWEN4_TIKTOKEN
    assert h.source_sha256 == hs.source_sha256 and h.dims.raw == hs.dims.raw
    assert h.data_offset % df.STATOR_PAGE_ALIGN == 0 and h.data_bytes % df.STATOR_PAGE_ALIGN == 0
    assert h.unwired_data_offset == h.data_offset + h.data_bytes
    assert h.unwired_data_offset % df.STATOR_PAGE_ALIGN == 0 and h.unwired_data_bytes % df.STATOR_PAGE_ALIGN == 0
    assert h.total_file_bytes == path.stat().st_size == h.unwired_data_offset + h.unwired_data_bytes
    assert h.pack() == path.read_bytes()[:4096] and header.pack() == h.pack()
    assert not (path.parent / (path.name + ".part")).exists()
    # NVFP4 shrinks the routed experts 2x (+ 1/16 scale overhead) -> smaller wired slab
    assert h.data_bytes < hs.data_bytes and h.unwired_data_bytes == hs.unwired_data_bytes


def test_nvfp4_stacked_tensors_layout_and_bit_exact(nvfp4, src_stator):
    path, h, rep = nvfp4
    _, out = _descs(path)
    hs, src = _descs(src_stator)
    groups = _src_experts(src)
    tc = df.read_json_meta(src_stator)["dims"]
    E, I, D = tc["num_experts"], tc["moe_intermediate_size"], tc["hidden_size"]
    assert len(groups) == 3 * (len(tc["layer_types"]) + tc["mtp_num_hidden_layers"])
    raw = path.read_bytes()
    with open(src_stator, "rb") as sf:
        for (is_mtp, layer, proj), srcs in sorted(groups.items()):
            name = rq.nvfp4_expert_tensor_name(layer, proj, mtp=is_mtp)
            d = out[name]
            N, K = (D, I) if proj == "down_proj" else (I, D)
            assert len(srcs) == E and tuple(srcs[0].shape) == (N, K)
            assert d.dtype == df.DTypeId.FP4_E2M1_PACKED == 11 and d.quant_kind == df.QuantKind.NVFP4_G16 == 1
            assert d.group_size == 16 and d.layout_flags == df.TensorLayoutFlags.ROW_MAJOR
            assert tuple(d.shape) == (E, N, K) and len(d.shape) == 3
            assert d.byte_length == E * N * (K // 2)
            assert d.aux_bytes == df.align_up(E * N * (K // 16), 16) + E * 4
            assert d.data_offset % 128 == 0 and d.aux_offset % 128 == 0
            assert d.aux_offset == df.align_up(d.data_offset + d.byte_length, 128)  # zero-copy contiguous
            assert d.tensor_flags == (df.TensorFlags.MTP_MODULE if is_mtp else df.TensorFlags.NONE)
            assert d.scalar_scale == 1.0
            data = raw[h.data_offset + d.data_offset:h.data_offset + d.data_offset + d.byte_length]
            aux = raw[h.data_offset + d.aux_offset:h.data_offset + d.aux_offset + d.aux_bytes]
            assert data == df.read_tensor_payload(path, h, d) and aux == df.read_tensor_payload(path, h, d, aux=True)
            packed = np.frombuffer(data, np.uint8).reshape(E, N, K // 2)
            blocks, ts = rq.unpack_nvfp4_aux(aux, E, N, K)
            assert not np.any((blocks & 0x7F) == 0x7F)
            stacked = rq.dequantize_expert_nvfp4(packed, blocks, ts)
            for e, sd in enumerate(srcs):
                w = rq.read_source_expert(sf, hs, sd)  # FP8_Block128 dequant of the source expert
                codes = np.frombuffer(df.read_tensor_payload(src_stator, hs, sd), np.uint8).reshape(N, K)
                sinv = np.frombuffer(df.read_tensor_payload(src_stator, hs, sd, aux=True), "<f4").reshape(N // 128, K // 128)
                ref_w = dt.fp8_e4m3_to_f32(codes) * np.kron(sinv, np.ones((128, 128), np.float32)).astype(np.float32)
                assert np.array_equal(w, ref_w)
                p_e, s_e, g_e = rq.quantize_expert_nvfp4(w)
                assert np.array_equal(packed[e], p_e) and np.array_equal(blocks[e], s_e) and ts[e] == g_e
                amax = float(np.max(np.abs(w)))
                assert ts[e] == np.float32(amax / 2688.0)
                assert _rel_l2(w, stacked[e]) < 0.2  # close numerical match (NVFP4 noise only)
    # no per-expert tensors survive
    assert not any(rq._SRC_EXPERT_RE.match(n) for n in out)
    assert rep["tensors"]["nvfp4_stacked"] == len(groups) and rep["stream"]["nvfp4_tensors"] == len(groups)
    assert rep["stream"]["experts_quantized"] == len(groups) * E


def test_verbatim_tensors_bit_identical(nvfp4, src_stator, tiny):
    path, h, _ = nvfp4
    _, out = _descs(path)
    hs, src = _descs(src_stator)
    stacked = {rq.nvfp4_expert_tensor_name(l, p, mtp=m) for (m, l, p) in _src_experts(src)}
    verbatim = {n for n in src if not rq._SRC_EXPERT_RE.match(n)}
    assert set(out) == verbatim | stacked
    kinds = set()
    for n in verbatim:
        a, b = src[n], out[n]
        assert (a.dtype, a.quant_kind, tuple(a.shape), a.layout_flags, a.group_size, a.tensor_flags,
                a.byte_length, a.aux_bytes) == (b.dtype, b.quant_kind, tuple(b.shape), b.layout_flags, b.group_size,
                                                b.tensor_flags, b.byte_length, b.aux_bytes), n
        assert np.float32(a.scalar_scale) == np.float32(b.scalar_scale)
        assert b.data_offset % 128 == 0
        assert df.read_tensor_payload(path, h, b) == df.read_tensor_payload(src_stator, hs, a), n
        if a.aux_bytes:
            assert df.read_tensor_payload(path, h, b, aux=True) == df.read_tensor_payload(src_stator, hs, a, aux=True)
        kinds.add(b.dtype)
        if n.startswith("mtp."):
            assert b.tensor_flags & df.TensorFlags.MTP_MODULE
    assert {df.DTypeId.BF16, df.DTypeId.U64, df.DTypeId.FP8_E4M3} <= kinds
    # spot-check every dense family named in the contract is present and equals the HF source bytes
    ck = pq.scan_checkpoint(tiny)
    for n in ("model.language_model.embed_tokens.weight", "lm_head.weight",
              "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
              "model.language_model.layers.3.self_attn.q_proj.weight",
              "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
              "model.language_model.layers.2.mlp.shared_expert.down_proj.weight",
              "model.language_model.layers.1.mlp.gate.weight", "mtp.fc_hidden.weight",
              "mtp.layers.0.mlp.shared_expert.up_proj.weight",
              "model.language_model.layers.1.ple.ple_embedding.layer_multipliers"):
        assert df.read_tensor_payload(path, h, out[n]) == pq.Payload.of(ck.tensors[n]).read(), n


def test_unwired_ple_table_multi_chunk_streaming(nvfp4, src_stator, tiny):
    path, h, rep = nvfp4
    _, out = _descs(path)
    ck = pq.scan_checkpoint(tiny)
    geom = ple_pack.PleGeometry.from_text_config(ck.text_config)
    name = geom.layer_prefix() + ple_pack.PLE_TABLE_SUFFIX
    d = out[name]
    assert d.tensor_flags == df.TensorFlags.UNWIRED and d.quant_kind == df.QuantKind.FP8_EMBEDDING
    assert d.dtype == df.DTypeId.FP8_E4M3 and d.aux_bytes == 0
    assert d.scalar_scale == np.float32(0.005126953125)
    assert (h.unwired_data_offset + d.data_offset) % df.STATOR_PAGE_ALIGN == 0
    assert tuple(d.shape) == (geom.padded_rows, geom.head_dim)
    got = df.read_tensor_payload(path, h, d)
    (ss,) = ple_pack.collect_ple_shards(ck.tensors).values()
    assert got == b"".join(pq.Payload.of(ck.tensors[n]).read() for n in ss.names)
    assert [x for x in out.values() if x.tensor_flags & df.TensorFlags.UNWIRED] == [d]
    s = rep["stream"]
    assert d.byte_length > CHUNK and s["ple_bytes"] == d.byte_length
    assert s["ple_chunks"] == -(-d.byte_length // CHUNK) > 1 and s["max_chunk_bytes"] <= CHUNK
    assert s["copy_buffer_bytes"] <= CHUNK


def test_mtp_trails_wired_slab_and_meta(nvfp4, src_stator):
    path, h, rep = nvfp4
    descs = df.read_tensor_table(path, h)
    mtp = [d for d in descs if d.tensor_flags & df.TensorFlags.MTP_MODULE]
    trunk = [d for d in descs if not d.tensor_flags & (df.TensorFlags.MTP_MODULE | df.TensorFlags.UNWIRED)]
    assert mtp and trunk and all(d.name.startswith("mtp.") for d in mtp)
    start = min(d.data_offset for d in mtp)
    assert start >= max(max(d.data_offset + d.byte_length, d.aux_offset + d.aux_bytes) for d in trunk)
    meta = df.read_json_meta(path, h)
    assert meta["mtp"]["included"] is True and meta["mtp"]["tensors"] == len(mtp)
    assert meta["mtp"]["wired_offset"] == start == rep["slab_bytes"]["mtp_wired_offset"]
    end = max(max(d.data_offset + d.byte_length, d.aux_offset + d.aux_bytes) for d in mtp)
    assert meta["mtp"]["wired_bytes"] == end - start
    assert sum(1 for d in mtp if d.name.endswith(".nvfp4")) == 3
    rb = meta["bytes"]["raw"]
    assert rb["wired_mtp"] == sum(d.byte_length + d.aux_bytes for d in mtp)
    assert rb["wired_trunk"] == sum(d.byte_length + d.aux_bytes for d in trunk)
    assert rb["wired_total"] == rb["wired_trunk"] + rb["wired_mtp"]
    unw = [d for d in descs if d.tensor_flags & df.TensorFlags.UNWIRED]
    assert rb["unwired"] == sum(d.byte_length for d in unw)


def test_metadata_preserved_and_quant_updated(nvfp4, src_stator):
    path, h, rep = nvfp4
    meta = df.read_json_meta(path, h)
    sm = df.read_json_meta(src_stator)
    for k in ("schema", "family", "family_config_version", "dims", "tokenizer", "ple", "source",
              "served_model_name", "checksums"):
        assert meta[k] == sm[k], k
    assert meta["mtp"]["layer_types"] == sm["mtp"]["layer_types"]
    q = meta["quant"]
    assert q["routed_moe"] == "nvfp4_g16" and q["mtp_routed_moe"] == "nvfp4_g16"
    assert q["nvfp4_stacked"] is True and q["nvfp4_group_size"] == 16
    assert q["nvfp4_expert_tensor_suffix"] == ".nvfp4"
    assert q["nvfp4_aux_layout"] == "e4m3_block16_aligned16_f32_per_expert"
    assert q["nvfp4_source_routed_moe"] == "fp8_block128"
    for k in ("dense", "ple_ngram", "ple_scale", "norms", "a_log_dt_bias", "i64_buffers_stored_as"):
        assert q[k] == sm["quant"][k], k
    assert meta["packer"]["tool"] == "tools/packers/qwen4/requant_nvfp4.py" and meta["packer"]["git_sha"] == GIT
    assert meta["packer"]["source_tool"] == "tools/packers/qwen4/pack_qwen4.py"
    assert meta["bytes"]["requant"]["nvfp4_data_bytes"] == rep["requant"]["nvfp4_data_bytes"]
    assert meta["bytes"]["raw"]["skipped_visual"] == sm["bytes"]["raw"]["skipped_visual"]
    # source FP8 experts (data + scale_inv) vs NVFP4 (data + aux): ~ (1/2 + 1/16) of the FP8 bytes
    rq_ = rep["requant"]
    ratio = (rq_["nvfp4_data_bytes"] + rq_["nvfp4_aux_bytes"]) / rq_["source_routed_bytes"]
    assert 0.55 < ratio < 0.57


def test_nomtp(nvfp4_nomtp, nvfp4):
    path, h, rep = nvfp4_nomtp
    descs = df.read_tensor_table(path, h)
    assert not any(d.tensor_flags & df.TensorFlags.MTP_MODULE for d in descs)
    assert not any(d.name.startswith("mtp.") for d in descs)
    meta = df.read_json_meta(path, h)
    assert meta["mtp"]["included"] is False and meta["mtp"]["tensors"] == 0 and meta["mtp"]["wired_offset"] is None
    assert rep["raw_bytes"]["wired_mtp"] == 0 and rep["raw_bytes"]["excluded_mtp"] > 0
    assert meta["bytes"]["raw"]["excluded_mtp"] == rep["raw_bytes"]["excluded_mtp"]
    # trunk + unwired payloads identical to the with-MTP output
    fpath, fh, _ = nvfp4
    full = {d.name: d for d in df.read_tensor_table(fpath, fh)}
    for d in descs:
        f = full[d.name]
        assert df.read_tensor_payload(path, h, d) == df.read_tensor_payload(fpath, fh, f), d.name
        if d.aux_bytes:
            assert df.read_tensor_payload(path, h, d, aux=True) == df.read_tensor_payload(fpath, fh, f, aux=True)
    assert len(descs) == len(full) - sum(1 for n in full if n.startswith("mtp."))


def test_dynamo01_input_and_output_magic(nvfp4, src_dynamo, tmp_path):
    path, h, _ = nvfp4
    assert df.read_bundle_header(src_dynamo).magic == b"DYNAMO01"
    a = tmp_path / "from-dynamo.stator"
    ha, _ = rq.requant_bundle(src_dynamo, a, chunk_bytes=CHUNK, git_sha=GIT)
    assert ha.magic == b"STATOR01"
    assert _sha(a) == _sha(path)  # identical output regardless of the input magic
    legacy = tmp_path / "legacy.dynamo"
    hl, _ = rq.requant_bundle(src_dynamo, legacy, chunk_bytes=CHUNK, git_sha=GIT, magic=df.DYNAMO_MAGIC)
    assert hl.magic == b"DYNAMO01" and not hl.is_stator_magic
    x, y = a.read_bytes(), legacy.read_bytes()
    assert y[:8] == b"DYNAMO01" and x[8:] == y[8:]
    assert df.read_bundle_header(legacy).weight_tier == 1


def test_nomtp_from_dynamo(src_dynamo, nvfp4_nomtp, tmp_path):
    out = tmp_path / "nomtp-dyn.stator"
    rq.requant_bundle(src_dynamo, out, include_mtp=False, chunk_bytes=CHUNK, git_sha=GIT)
    assert _sha(out) == _sha(nvfp4_nomtp[0])


def test_output_independent_of_chunk_size_and_reproducible(nvfp4, src_stator, tmp_path):
    path, _, _ = nvfp4
    big = tmp_path / "bigchunk.stator"
    _, rep = rq.requant_bundle(src_stator, big, git_sha=GIT)  # default 16 MiB chunk
    assert _sha(big) == _sha(path)
    assert rep["stream"]["chunk_bytes"] == rq.DEFAULT_CHUNK_BYTES


def test_streaming_writer_matches_reference_writer(nvfp4, tmp_path):
    """The one-pass streaming layout is byte-identical to `stator_format.write_v2_bundle`."""
    path, h, _ = nvfp4
    descs = df.read_tensor_table(path, h)
    meta = df.read_json_meta(path, h)
    tensors = [df.TensorInput(
        name=d.name, dtype=d.dtype, quant_kind=d.quant_kind, shape=tuple(d.shape),
        data=df.read_tensor_payload(path, h, d), aux=df.read_tensor_payload(path, h, d, aux=True) if d.aux_bytes else None,
        layout_flags=d.layout_flags, group_size=d.group_size, scalar_scale=d.scalar_scale,
        tensor_flags=d.tensor_flags, checksum_xxh64=d.checksum_xxh64) for d in descs]
    ref = tmp_path / "ref.stator"
    df.write_v2_bundle(ref, tensors, model_family=df.ModelFamily.QWEN4, tokenizer_kind=h.tokenizer_kind,
                       weight_tier=1, metadata_json=meta, model_fp=h.model_fp, source_sha256=h.source_sha256)
    assert _sha(ref) == _sha(path)


def test_calibration_options(src_stator, nvfp4, tmp_path):
    path, h, _ = nvfp4
    rtn = tmp_path / "rtn.stator"
    rq.requant_bundle(src_stator, rtn, calibrated=False, chunk_bytes=CHUNK, git_sha=GIT)
    ref = tmp_path / "refine.stator"
    rq.requant_bundle(src_stator, ref, refine=True, chunk_bytes=CHUNK, git_sha=GIT)
    hs, src = _descs(src_stator)
    assert df.read_json_meta(rtn)["quant"]["nvfp4_calibration"] == "rtn_bmax_div_6"
    assert df.read_json_meta(ref)["quant"]["nvfp4_calibration"] == "fouroversix_mae+e4m3_pm1_l1_refine"
    errs = {}
    with open(src_stator, "rb") as sf:
        for label, p in (("rtn", rtn), ("cal", path), ("ref", ref)):
            hp, out = _descs(p)
            tot = 0.0
            for (m, l, pr), srcs in _src_experts(src).items():
                d = out[rq.nvfp4_expert_tensor_name(l, pr, mtp=m)]
                E, N, K = d.shape
                packed = np.frombuffer(df.read_tensor_payload(p, hp, d), np.uint8).reshape(E, N, K // 2)
                blocks, ts = rq.unpack_nvfp4_aux(df.read_tensor_payload(p, hp, d, aux=True), E, N, K)
                w_hat = rq.dequantize_expert_nvfp4(packed, blocks, ts)
                tot += sum(_l1(rq.read_source_expert(sf, hs, sd), w_hat[e]) for e, sd in enumerate(srcs))
            errs[label] = tot
    assert errs["ref"] <= errs["cal"] * (1 + 1e-6) and errs["cal"] < errs["rtn"]


def test_rejects_non_qwen4_and_already_nvfp4(nvfp4, tmp_path):
    path, _, _ = nvfp4
    with pytest.raises(ValueError, match="already NVFP4"):
        rq.requant_bundle(path, tmp_path / "twice.stator", chunk_bytes=CHUNK)
    v1 = tmp_path / "v1.stator"
    df.write_v1_bundle(v1, [df.TensorInput("a", df.DTypeId.U8, df.QuantKind.NONE, (2,), b"zz")])
    with pytest.raises(ValueError, match="v2"):
        rq.requant_bundle(v1, tmp_path / "x.stator")
    inkling = tmp_path / "ink.stator"
    df.write_v2_bundle(inkling, [df.TensorInput("a", df.DTypeId.U8, df.QuantKind.NONE, (2,), b"zz")],
                       model_family=df.ModelFamily.INKLING2, tokenizer_kind=df.TokenizerKind.INKLING_TIKTOKEN_O200K)
    with pytest.raises(ValueError, match="Qwen4"):
        rq.requant_bundle(inkling, tmp_path / "y.stator")
    assert not (tmp_path / "y.stator").exists() and not (tmp_path / "y.stator.part").exists()


def test_rejects_missing_expert(tmp_path):
    p = _synthetic_bundle(tmp_path / "gap.stator", layers=1, E=3, drop=("model.language_model.layers.0.mlp.experts.1.up_proj.weight",))
    with pytest.raises(AssertionError, match="contiguous|num_experts"):
        rq.requant_bundle(p, tmp_path / "gap-out.stator")
    assert not (tmp_path / "gap-out.stator.part").exists()


def test_rejects_fp8_nan_in_source_expert(tmp_path):
    p = _synthetic_bundle(tmp_path / "nan.stator", layers=1, E=2)
    h, descs = _descs(p)
    d = descs["model.language_model.layers.0.mlp.experts.1.down_proj.weight"]
    with open(p, "r+b") as f:
        f.seek(h.data_offset + d.data_offset + 5)
        f.write(b"\xff")
    with pytest.raises(AssertionError, match="NaN"):
        rq.requant_bundle(p, tmp_path / "nan-out.stator")
    assert not (tmp_path / "nan-out.stator").exists() and not (tmp_path / "nan-out.stator.part").exists()


def test_hash_slots_when_libs_missing(nvfp4, src_stator):
    path, h, _ = nvfp4
    if HAS_HASHES:
        pytest.skip("xxhash/blake3 installed; covered by test_checksums_and_model_fp")
    if not _has("blake3"):
        assert h.model_fp == b"\x00" * 32
    if not _has("xxhash"):
        _, out = _descs(path)
        _, src = _descs(src_stator)
        for n, d in out.items():
            assert d.checksum_xxh64 == (0 if n.endswith(".nvfp4") else src[n].checksum_xxh64)


@pytest.mark.skipif(not HAS_HASHES, reason="xxhash/blake3 not installed")
def test_checksums_and_model_fp(nvfp4, src_stator):
    import blake3
    import xxhash

    path, h, _ = nvfp4
    descs = df.read_tensor_table(path, h)
    _, src = _descs(src_stator)
    for d in descs:
        assert d.checksum_xxh64 == xxhash.xxh64(df.read_tensor_payload(path, h, d), seed=0).intdigest(), d.name
        if d.name in src:
            assert d.checksum_xxh64 == src[d.name].checksum_xxh64
    raw = path.read_bytes()
    table = raw[h.table_offset:h.table_offset + h.table_bytes]
    js = raw[h.json_meta_offset:h.json_meta_offset + h.json_meta_bytes]
    assert h.model_fp == blake3.blake3(table + js).digest() != b"\x00" * 32


def test_cli(src_stator, nvfp4, tmp_path, capsys):
    path, _, _ = nvfp4
    rj = tmp_path / "rep.json"
    assert rq.main([str(src_stator), "--dry-run", "--report-json", str(rj)]) == 0
    rep = json.loads(rj.read_text())
    assert rep["tensors"]["nvfp4_stacked"] == 15 and "wired_trunk" in capsys.readouterr().out
    out = tmp_path / "cli.stator"
    assert rq.main([str(src_stator), "-o", str(out), "--allow-missing-hashes", "--chunk-bytes", str(CHUNK)]) == 0
    h = df.read_bundle_header(out)
    assert h.weight_tier == 1 and h.magic == b"STATOR01"
    # identical except the packer.git_sha string inside the JSON (and therefore model_fp / offsets may shift)
    ma, mb = df.read_json_meta(out), df.read_json_meta(path)
    ma["packer"].pop("git_sha")
    mb["packer"].pop("git_sha")
    assert ma == mb
    old = tmp_path / "cli.dynamo"
    assert rq.main([str(src_stator), "-o", str(old), "--allow-missing-hashes", "--magic", "DYNAMO01", "--no-include-mtp"]) == 0
    hd = df.read_bundle_header(old)
    assert hd.magic == b"DYNAMO01" and df.read_json_meta(old)["mtp"]["included"] is False
    assert rq.main(["--budget-35b", str(src_stator)]) == 0
    assert "wired_total" in capsys.readouterr().out


# ---------------------------------------------------------------------------
# Synthetic bundles (RAM proof, BF16-source experts, failure injection)
# ---------------------------------------------------------------------------
def _synthetic_bundle(path: Path, *, layers: int, E: int = 4, D: int = 256, I: int = 256, ple_rows: int = 1024,
                      expert_dtype: str = "fp8", seed: int = 0, drop: tuple[str, ...] = ()) -> Path:
    """Qwen4-shaped v2 bundle: per-expert FP8_Block128 (or BF16) experts + BF16 dense + unwired FP8 PLE table."""
    rng = np.random.Generator(np.random.PCG64(seed))
    finite = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], np.uint8)
    tensors: list[df.TensorInput] = []
    for li in range(layers):
        p = f"model.language_model.layers.{li}."
        tensors.append(df.TensorInput(p + "mlp.gate.weight", df.DTypeId.BF16, df.QuantKind.NONE, (E, D),
                                      dt.f32_to_bf16_u16(rng.standard_normal((E, D)).astype(np.float32)).tobytes()))
        for e in range(E):
            for proj, (N, K) in (("gate_proj", (I, D)), ("up_proj", (I, D)), ("down_proj", (D, I))):
                name = f"{p}mlp.experts.{e}.{proj}.weight"
                if name in drop:
                    continue
                if expert_dtype == "fp8":
                    codes = rng.choice(finite[:126], size=(N, K)).astype(np.uint8)  # magnitudes 0..0x7D
                    codes |= (rng.random((N, K)) < 0.5).astype(np.uint8) << 7      # random sign, never NaN
                    sinv = rng.uniform(1e-4, 1e-2, (N // 128, K // 128)).astype(np.float32)
                    tensors.append(df.TensorInput(name, df.DTypeId.FP8_E4M3, df.QuantKind.FP8_BLOCK128, (N, K),
                                                  codes.tobytes(), aux=sinv.tobytes(), group_size=128))
                else:
                    w = (rng.standard_normal((N, K)) / np.sqrt(K)).astype(np.float32)
                    tensors.append(df.TensorInput(name, df.DTypeId.BF16, df.QuantKind.NONE, (N, K),
                                                  dt.f32_to_bf16_u16(w).tobytes()))
    tensors.append(df.TensorInput("lm_head.weight", df.DTypeId.BF16, df.QuantKind.NONE, (64, D),
                                  dt.f32_to_bf16_u16(rng.standard_normal((64, D)).astype(np.float32)).tobytes()))
    tensors.append(df.TensorInput(
        "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.weight", df.DTypeId.FP8_E4M3,
        df.QuantKind.FP8_EMBEDDING, (ple_rows, 128), rng.choice(finite, size=(ple_rows, 128)).astype(np.uint8).tobytes(),
        scalar_scale=0.005126953125, tensor_flags=df.TensorFlags.UNWIRED))
    meta = {"schema": pq.BUNDLE_SCHEMA_V2, "family": "qwen4", "family_config_version": 1,
            "dims": {"num_experts": E, "hidden_size": D, "moe_intermediate_size": I, "num_hidden_layers": layers},
            "tokenizer": {"kind": "qwen4_tiktoken"}, "quant": {"routed_moe": "fp8_block128"}, "ple": None,
            "mtp": {"included": False, "tensors": 0, "wired_offset": None, "wired_bytes": 0, "layer_types": []}}
    df.write_v2_bundle(path, tensors, model_family=df.ModelFamily.QWEN4,
                       tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN, metadata_json=meta)
    return path


def _peak_requant(src: Path, out: Path, chunk: int) -> tuple[int, dict]:
    tracemalloc.start()
    try:
        tracemalloc.reset_peak()
        _, rep = rq.requant_bundle(src, out, chunk_bytes=chunk, checksums=None, fingerprint=None, git_sha=GIT)
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return peak, rep


def test_peak_host_ram_streams_independent_of_bundle_size(tmp_path):
    chunk = 64 * 1024
    small = _synthetic_bundle(tmp_path / "small.stator", layers=2, ple_rows=2048)
    big = _synthetic_bundle(tmp_path / "big.stator", layers=12, ple_rows=48 * 1024)  # 6 MiB unwired table
    rq.requant_bundle(small, tmp_path / "warm.stator", chunk_bytes=chunk, git_sha=GIT)  # warm imports / caches
    p_small, r_small = _peak_requant(small, tmp_path / "small-out.stator", chunk)
    p_big, r_big = _peak_requant(big, tmp_path / "big-out.stator", chunk)
    big_bytes = big.stat().st_size
    assert big_bytes > 6 * small.stat().st_size and big_bytes > 10 * 2**20
    # peak scales with one expert + one chunk, not with the file (6x larger bundle, ~same peak)
    assert p_big < 64 * 2**20 and p_small < 64 * 2**20
    assert p_big < big_bytes / 2
    assert p_big <= 1.5 * p_small + 2 * 2**20
    assert r_big["stream"]["ple_chunks"] == -(-48 * 1024 * 128 // chunk) and r_big["stream"]["max_chunk_bytes"] <= chunk
    n_descs = len(df.read_tensor_table(big))
    assert p_big <= rq.estimate_peak_host_ram(r_big["stream"]["max_expert_elems"], chunk, n_descs)
    # outputs are still exact
    hb, out = _descs(tmp_path / "big-out.stator")
    hs, src = _descs(big)
    d = out["model.language_model.layers.11.mlp.experts.down_proj.nvfp4"]
    E, N, K = d.shape
    blocks, ts = rq.unpack_nvfp4_aux(df.read_tensor_payload(tmp_path / "big-out.stator", hb, d, aux=True), E, N, K)
    with open(big, "rb") as f:
        w = rq.read_source_expert(f, hs, src["model.language_model.layers.11.mlp.experts.3.down_proj.weight"])
    p3, s3, g3 = rq.quantize_expert_nvfp4(w)
    packed = np.frombuffer(df.read_tensor_payload(tmp_path / "big-out.stator", hb, d), np.uint8).reshape(E, N, K // 2)
    assert np.array_equal(packed[3], p3) and np.array_equal(blocks[3], s3) and ts[3] == g3


def test_bf16_source_experts(tmp_path):
    src = _synthetic_bundle(tmp_path / "bf16.stator", layers=2, E=3, expert_dtype="bf16", seed=5)
    out = tmp_path / "bf16-nvfp4.stator"
    h, rep = rq.requant_bundle(src, out, chunk_bytes=CHUNK, git_sha=GIT)
    hs, sd = _descs(src)
    ho, od = _descs(out)
    assert rep["tensors"]["nvfp4_stacked"] == 6 and rep["tensors"]["mtp"] == 0
    meta = df.read_json_meta(out)
    assert meta["ple"] is None and meta["mtp"]["included"] is False and meta["quant"]["nvfp4_source_routed_moe"] == "fp8_block128"
    for li in range(2):
        for proj in rq.NVFP4_PROJS:
            d = od[rq.nvfp4_expert_tensor_name(li, proj)]
            E, N, K = d.shape
            packed = np.frombuffer(df.read_tensor_payload(out, ho, d), np.uint8).reshape(E, N, K // 2)
            blocks, ts = rq.unpack_nvfp4_aux(df.read_tensor_payload(out, ho, d, aux=True), E, N, K)
            for e in range(E):
                s = sd[rq.source_expert_tensor_name(li, e, proj)]
                w = dt.bf16_u16_to_f32(np.frombuffer(df.read_tensor_payload(src, hs, s), "<u2")).reshape(N, K)
                p_e, s_e, g_e = rq.quantize_expert_nvfp4(w)
                assert np.array_equal(packed[e], p_e) and np.array_equal(blocks[e], s_e) and ts[e] == g_e
                assert _rel_l2(w, rq.dequantize_expert_nvfp4(p_e, s_e, g_e)) < 0.2


def test_single_expert_scalar_scale(tmp_path):
    src = _synthetic_bundle(tmp_path / "e1.stator", layers=1, E=1)
    out = tmp_path / "e1-nvfp4.stator"
    rq.requant_bundle(src, out, chunk_bytes=CHUNK, git_sha=GIT)
    h, od = _descs(out)
    for proj in rq.NVFP4_PROJS:
        d = od[rq.nvfp4_expert_tensor_name(0, proj)]
        _, ts = rq.unpack_nvfp4_aux(df.read_tensor_payload(out, h, d, aux=True), *d.shape)
        assert d.shape[0] == 1 and np.float32(d.scalar_scale) == ts[0] != np.float32(1.0)


# ---------------------------------------------------------------------------
# 4. 35B theoretical budget
# ---------------------------------------------------------------------------
def test_35b_nvfp4_byte_budget():
    b = rq.qwen4_35b_nvfp4_budget()
    E, I, D, L = 256, 512, 2048, 41
    assert b["routed_fp8_bytes"] == L * 3 * E * I * D + L * 3 * E * (I // 128) * (D // 128) * 4
    assert L * 3 * E * I * D == 33_017_561_088  # 33.02 GB FP8 routed experts (decimal GB)
    assert b["routed_nvfp4_data_bytes"] == L * 3 * E * I * D // 2 == 16_508_780_544
    assert b["routed_nvfp4_aux_bytes"] == L * 3 * (E * I * D // 16 + 4 * E) == 2_063_723_520
    assert b["dense_trunk_bytes"] + b["dense_mtp_bytes"] == 5_757_341_722  # ~5.76 GB verbatim BF16 dense
    assert b["wired_trunk"] == 23_770_221_082 and b["wired_mtp"] == 559_624_704
    assert b["wired_total"] == 24_329_845_786
    assert abs(b["wired_total"] / 1e9 - 24.33) < 0.01 and abs(b["wired_trunk"] / 1e9 - 23.77) < 0.01
    assert abs(b["wired_total"] / 2**30 - 22.66) < 0.01
    assert b["wired_total"] < pq.QWEN4_35B.wired_trunk + pq.QWEN4_35B.wired_mtp  # strictly smaller than FP8
    assert b["unwired"] == pq.QWEN4_35B.unwired == 20_480_458_752  # PLE copied verbatim
    assert b["nvfp4_stacked_tensors"] == 123
    assert b["peak_host_ram_estimate"] < 6 * 2**30 and b["peak_host_ram_estimate"] < 512 * 2**20
    # one stacked tensor on the 35B: 128 MiB NVFP4 + 16 MiB E4M3 scales (+1 KiB F32)
    assert rq.nvfp4_data_bytes(E, I, D) == 128 * 2**20 and rq.nvfp4_aux_bytes(E, I, D) == 16 * 2**20 + 1024
    assert rq.nvfp4_data_bytes(E, D, I) == rq.nvfp4_data_bytes(E, I, D)


# ---------------------------------------------------------------------------
# hypothesis variants (optional; seeded + derandomized)
# ---------------------------------------------------------------------------
def _check_aux_random(seed: int) -> None:
    r = random.Random(seed)
    E, N, K = r.randint(1, 9), r.randint(1, 9), 16 * r.randint(1, 6)
    rng = np.random.Generator(np.random.PCG64(seed))
    blocks = rng.integers(0, 0x7F, size=(E, N, K // 16)).astype(np.uint8)
    ts = rng.uniform(1e-8, 10, E).astype(np.float32)
    b2, t2 = rq.unpack_nvfp4_aux(rq.pack_nvfp4_aux(blocks, ts), E, N, K)
    assert np.array_equal(b2, blocks) and np.array_equal(t2, ts)


@pytest.mark.parametrize("seed", range(20))
def test_aux_random_property(seed):
    _check_aux_random(seed)


if HAS_HYPOTHESIS:
    _SET = settings(derandomize=True, database=None, max_examples=25, deadline=None)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_nvfp4_quantize(seed):
        _check_quant(seed)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_aux_roundtrip(seed):
        _check_aux_random(seed)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_fp8_per_row_quantize(seed):
        _check_fp8_per_row(seed)


# ---------------------------------------------------------------------------
# 5. `--fp8-dense` (QuantKind::FP8_PerRow, weight_tier = 2)
# ---------------------------------------------------------------------------
def _check_fp8_per_row(seed: int) -> None:
    rng = np.random.Generator(np.random.PCG64(seed))
    n = int(rng.integers(1, 48))
    k = int(rng.integers(1, 128))
    scale = float(10.0 ** rng.uniform(-4, 2))
    kind = int(rng.integers(0, 4))
    if kind == 0:
        w = rng.standard_normal((n, k)) * scale
    elif kind == 1:
        w = rng.standard_t(3, (n, k)) * scale
    elif kind == 2:
        w = rng.standard_normal((n, k)) * scale * (10.0 ** rng.uniform(-3, 0, (n, 1)))
        w[rng.random((n, k)) < 0.15] = 0.0
    else:
        w = rng.standard_normal((n, k)) * scale
        w[0] = 0.0  # exact zero row
        if n > 1:
            w[1] = 1e-35  # subnormal / below 1e-30 floor
    w = w.astype(np.float32)

    q, row_scale = rq.quantize_dense_fp8_per_row(w)
    assert q.dtype == np.uint8 and q.shape == (n, k)
    assert row_scale.dtype == np.float32 and row_scale.shape == (n,)
    assert not np.any((q & 0x7F) == 0x7F)  # zero E4M3 NaN codes
    assert np.all(np.isfinite(row_scale)) and np.all(row_scale >= np.float32(1.0e-30))

    amax = np.max(np.abs(w), axis=1)
    expect_scale = np.maximum((amax.astype(np.float64) / 448.0).astype(np.float32), np.float32(1.0e-30))
    assert np.array_equal(row_scale, expect_scale)

    w_hat = rq.dequantize_dense_fp8_per_row(q, row_scale)
    assert np.array_equal(w_hat, (dt.fp8_e4m3_to_f32(q) * row_scale[:, None]).astype(np.float32))
    if kind == 0 and n * k >= 64:
        assert _rel_l2(w, w_hat) < 0.04
    if kind == 3:
        assert row_scale[0] == np.float32(1.0e-30) and not q[0].any() and not w_hat[0].any()


@pytest.mark.parametrize("seed", range(25))
def test_fp8_per_row_quantize_property(seed):
    _check_fp8_per_row(seed)


def test_fp8_per_row_rejects_bad_input():
    with pytest.raises(ValueError):
        rq.quantize_dense_fp8_per_row(np.zeros((16,), np.float32))
    with pytest.raises(ValueError):
        rq.quantize_dense_fp8_per_row(np.zeros((0, 8), np.float32))
    bad = np.ones((2, 8), np.float32)
    bad[0, 3] = np.inf
    with pytest.raises(ValueError):
        rq.quantize_dense_fp8_per_row(bad)
    with pytest.raises(ValueError):
        rq.dequantize_dense_fp8_per_row(np.full((2, 4), 0x7F, np.uint8), np.ones(2, np.float32))
    with pytest.raises(ValueError):
        rq.dequantize_dense_fp8_per_row(np.zeros((2, 4), np.uint8), np.ones(3, np.float32))


def test_fp8_dense_tensor_name_filter():
    yes = [
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
        "model.language_model.layers.12.linear_attn.in_proj_z.weight",
        "model.language_model.layers.29.linear_attn.out_proj.weight",
        "model.language_model.layers.3.self_attn.q_proj.weight",
        "model.language_model.layers.3.self_attn.k_proj.weight",
        "model.language_model.layers.3.self_attn.v_proj.weight",
        "model.language_model.layers.3.self_attn.o_proj.weight",
        "model.language_model.layers.3.self_attn.indexer.index_qk_proj.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.0.attn_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_down.weight",
        "model.language_model.layers.39.mlp_hyper_connection.input_mix_weight_up.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_down.weight",
        "model.language_model.hyper_connection_mixer.input_mix_weight_up.weight",
    ]
    no = [
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.hyper_connection_mixer.hc_norm.weight",
        "model.language_model.layers.0.attn_hyper_connection.hc_norm.weight",
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.0.mlp_hyper_connection.block_inject_weight.weight",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        "model.language_model.layers.0.linear_attn.conv1d.weight",
        "model.language_model.layers.0.linear_attn.A_log",
        "model.language_model.layers.0.linear_attn.dt_bias",
        "model.language_model.layers.0.linear_attn.norm.weight",
        "model.language_model.layers.3.self_attn.q_norm.weight",
        "model.language_model.layers.3.self_attn.k_norm.weight",
        "model.language_model.layers.3.self_attn.indexer.q_layernorm.weight",
        "model.language_model.layers.3.self_attn.indexer.k_layernorm.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.1.ple.key_proj.weight",
        "model.language_model.layers.1.ple.value_proj.weight",
        "model.language_model.layers.1.ple.ple_embedding.ngram_embedding.weight",
        "mtp.fc_embedding.weight",
        "mtp.fc_hidden.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_up.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.self_attn.indexer.index_qk_proj.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
        "mtp.layers.0.mlp_hyper_connection.input_mix_weight_up.weight",
    ]
    for name in yes:
        assert rq.is_trunk_fp8_dense_tensor(name), f"should match: {name}"
    for name in no:
        assert not rq.is_trunk_fp8_dense_tensor(name), f"must NOT match: {name}"


def test_fp8_dense_bundle_roundtrip_and_descriptors(nvfp4_fp8d, nvfp4, src_dynamo):
    path, h, rep = nvfp4_fp8d
    nv_path, nv_h, _ = nvfp4
    hs, src = _descs(src_dynamo)
    _, out = _descs(path)
    _, nv_out = _descs(nv_path)

    # Header & metadata
    assert h.magic == b"STATOR01" and h.format_version == 2
    assert h.weight_tier == 2 == rq.WEIGHT_TIER_NVFP4_FP8D
    assert h.data_bytes < nv_h.data_bytes and h.unwired_data_bytes == nv_h.unwired_data_bytes
    meta = df.read_json_meta(path, h)
    assert meta["quant"]["weight_tier"] == 2
    assert meta["quant"]["dense"] == "fp8_per_row"
    assert meta["quant"]["fp8_dense"] is True
    assert meta["packer"]["weight_tier"] == 2

    # Tiny fixture: 3 GDN layers * 7 + 1 full attn layer * 9 + 1 trunk mixer * 2 = 32 converted tensors
    expected_fp8d = {n for n in src if rq.is_trunk_fp8_dense_tensor(n)}
    assert len(expected_fp8d) == 32 == rep["tensors"]["fp8_dense"] == rep["stream"]["fp8_dense_tensors"]
    assert meta["quant"]["fp8_dense_tensors"] == 32
    assert set(out) == set(nv_out)

    for n in sorted(expected_fp8d):
        sd, od = src[n], out[n]
        N, K = sd.shape
        assert od.dtype == df.DTypeId.FP8_E4M3 == 8
        assert od.quant_kind == df.QuantKind.FP8_PerRow == 4
        assert od.group_size == 0 and od.layout_flags == df.TensorLayoutFlags.ROW_MAJOR
        assert tuple(od.shape) == (N, K) and od.byte_length == N * K and od.aux_bytes == 4 * N
        assert od.data_offset % 128 == 0 and od.aux_offset % 128 == 0 and od.aux_offset % 4 == 0
        assert od.tensor_flags == df.TensorFlags.NONE
        src_bf16 = dt.bf16_u16_to_f32(np.frombuffer(df.read_tensor_payload(src_dynamo, hs, sd), "<u2")).reshape(N, K)
        q_got = np.frombuffer(df.read_tensor_payload(path, h, od), np.uint8).reshape(N, K)
        s_got = np.frombuffer(df.read_tensor_payload(path, h, od, aux=True), "<f4").reshape(N)
        q_ref, s_ref = rq.quantize_dense_fp8_per_row(src_bf16)
        assert np.array_equal(q_got, q_ref) and np.array_equal(s_got, s_ref)
        assert _rel_l2(src_bf16, rq.dequantize_dense_fp8_per_row(q_got, s_got)) < 0.04

    # Every non-target tensor (incl. mtp.*, shared_expert.*, lm_head, embed_tokens, in_proj_{a,b}, block_inject,
    # norms, conv1d, A_log, dt_bias, ple.*) is preserved verbatim (bit-identical to source); NVFP4 stacks unchanged.
    for n, od in out.items():
        if n in expected_fp8d:
            continue
        if n.endswith(rq.NVFP4_EXPERT_SUFFIX):
            nd = nv_out[n]
            assert df.read_tensor_payload(path, h, od) == df.read_tensor_payload(nv_path, nv_h, nd)
            assert df.read_tensor_payload(path, h, od, aux=True) == df.read_tensor_payload(nv_path, nv_h, nd, aux=True)
            continue
        sd = src[n]
        assert (od.dtype, od.quant_kind, tuple(od.shape), od.byte_length, od.aux_bytes, od.tensor_flags) == (
            sd.dtype, sd.quant_kind, tuple(sd.shape), sd.byte_length, sd.aux_bytes, sd.tensor_flags), n
        assert df.read_tensor_payload(path, h, od) == df.read_tensor_payload(src_dynamo, hs, sd), n
        if sd.aux_bytes:
            assert df.read_tensor_payload(path, h, od, aux=True) == df.read_tensor_payload(src_dynamo, hs, sd, aux=True)

    # Specifically confirm critical preserved families are NOT converted
    for must_stay_bf16 in (
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.mlp.shared_expert.gate_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.up_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert.down_proj.weight",
        "model.language_model.layers.0.mlp.shared_expert_gate.weight",
        "model.language_model.layers.0.linear_attn.in_proj_a.weight",
        "model.language_model.layers.0.linear_attn.in_proj_b.weight",
        "model.language_model.layers.0.attn_hyper_connection.block_inject_weight.weight",
        "mtp.hyper_connection_mixer.input_mix_weight_down.weight",
        "mtp.layers.0.self_attn.q_proj.weight",
        "mtp.layers.0.attn_hyper_connection.input_mix_weight_down.weight",
    ):
        assert out[must_stay_bf16].dtype == df.DTypeId.BF16
        assert out[must_stay_bf16].quant_kind == df.QuantKind.NONE
        assert out[must_stay_bf16].aux_bytes == 0


def test_fp8_dense_default_untouched_and_reproducible(nvfp4_fp8d, nvfp4, src_dynamo, src_stator, tmp_path):
    fp8d_path, h, _ = nvfp4_fp8d
    # Re-running default mode (fp8_dense=False) is bit-identical to nvfp4
    dflt = tmp_path / "default.stator"
    hd, _ = rq.requant_bundle(src_stator, dflt, chunk_bytes=CHUNK, git_sha=GIT)
    assert hd.weight_tier == 1 and _sha(dflt) == _sha(nvfp4[0])
    # fp8_dense=True is independent of chunk_bytes and input magic (STATOR01 vs DYNAMO01)
    big = tmp_path / "fp8d-big.stator"
    rq.requant_bundle(src_stator, big, fp8_dense=True, git_sha=GIT)
    assert _sha(big) == _sha(fp8d_path)
    # Matches reference stator_format.write_v2_bundle byte-for-byte
    descs = df.read_tensor_table(fp8d_path, h)
    meta = df.read_json_meta(fp8d_path, h)
    tensors = [df.TensorInput(
        name=d.name, dtype=d.dtype, quant_kind=d.quant_kind, shape=tuple(d.shape),
        data=df.read_tensor_payload(fp8d_path, h, d),
        aux=df.read_tensor_payload(fp8d_path, h, d, aux=True) if d.aux_bytes else None,
        layout_flags=d.layout_flags, group_size=d.group_size, scalar_scale=d.scalar_scale,
        tensor_flags=d.tensor_flags, checksum_xxh64=d.checksum_xxh64) for d in descs]
    ref = tmp_path / "fp8d-ref.stator"
    df.write_v2_bundle(ref, tensors, model_family=df.ModelFamily.QWEN4, tokenizer_kind=h.tokenizer_kind,
                       weight_tier=2, metadata_json=meta, model_fp=h.model_fp, source_sha256=h.source_sha256)
    assert _sha(ref) == _sha(fp8d_path)
    # Already weight_tier = 2 bundle is rejected
    with pytest.raises(ValueError, match="already NVFP4"):
        rq.requant_bundle(fp8d_path, tmp_path / "twice2.stator", fp8_dense=True)


def test_fp8_dense_from_fp8_block128_and_bf16_synthetic_dynamo(tmp_path):
    """Synthetic multi-layer `.dynamo` bundle mixing FP8_Block128 and BF16 dense sources + MTP + shared_expert."""
    rng = np.random.Generator(np.random.PCG64(42))
    finite = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], np.uint8)
    E, D, I, r = 2, 256, 256, 128

    def mk_bf16(name: str, shape: tuple[int, ...]) -> tuple[df.TensorInput, np.ndarray]:
        w = (rng.standard_normal(shape) / np.sqrt(shape[-1])).astype(np.float32)
        u16 = dt.f32_to_bf16_u16(w)
        return df.TensorInput(name, df.DTypeId.BF16, df.QuantKind.NONE, shape, u16.tobytes()), dt.bf16_u16_to_f32(u16)

    def mk_fp8_b128(name: str, N: int, K: int) -> tuple[df.TensorInput, np.ndarray]:
        codes = rng.choice(finite[:126], size=(N, K)).astype(np.uint8)
        codes |= (rng.random((N, K)) < 0.5).astype(np.uint8) << 7
        sinv = rng.uniform(1e-4, 1e-2, (N // 128, K // 128)).astype(np.float32)
        ti = df.TensorInput(name, df.DTypeId.FP8_E4M3, df.QuantKind.FP8_BLOCK128, (N, K),
                            codes.tobytes(), aux=sinv.tobytes(), group_size=128)
        return ti, rq.dequantize_fp8_block128(codes, sinv)

    tensors: list[df.TensorInput] = []
    ref_f32: dict[str, np.ndarray] = {}

    # Trunk layer 0 (GDN): FP8_Block128 dense targets + BF16 preserved tensors
    for nm, (N, K) in (
        ("model.language_model.layers.0.linear_attn.in_proj_qkv.weight", (512, D)),
        ("model.language_model.layers.0.linear_attn.in_proj_z.weight", (256, D)),
        ("model.language_model.layers.0.linear_attn.out_proj.weight", (D, 256)),
        ("model.language_model.layers.0.attn_hyper_connection.input_mix_weight_down.weight", (r, 2 * D)),
    ):
        ti, wf = mk_fp8_b128(nm, N, K)
        tensors.append(ti)
        ref_f32[nm] = wf

    # Trunk layer 1 (Full Attn) + mixer: BF16 dense targets
    for nm, (N, K) in (
        ("model.language_model.layers.1.self_attn.q_proj.weight", (512, D)),
        ("model.language_model.layers.1.self_attn.k_proj.weight", (256, D)),
        ("model.language_model.layers.1.self_attn.v_proj.weight", (256, D)),
        ("model.language_model.layers.1.self_attn.o_proj.weight", (D, 256)),
        ("model.language_model.layers.1.self_attn.indexer.index_qk_proj.weight", (256, D)),
        ("model.language_model.layers.1.mlp_hyper_connection.input_mix_weight_up.weight", (2 * D, r)),
        ("model.language_model.hyper_connection_mixer.input_mix_weight_down.weight", (r, 2 * D)),
        ("model.language_model.hyper_connection_mixer.input_mix_weight_up.weight", (2 * D, r)),
    ):
        ti, wf = mk_bf16(nm, (N, K))
        tensors.append(ti)
        ref_f32[nm] = wf

    # Preserved verbatim tensors (shared_expert, lm_head, in_proj_a/b, mtp.*)
    preserved_names = [
        ("lm_head.weight", (64, D), df.TensorFlags.NONE),
        ("model.language_model.layers.0.mlp.shared_expert.gate_proj.weight", (128, D), df.TensorFlags.NONE),
        ("model.language_model.layers.0.linear_attn.in_proj_a.weight", (8, D), df.TensorFlags.NONE),
        ("mtp.layers.0.self_attn.q_proj.weight", (256, D), df.TensorFlags.MTP_MODULE),
        ("mtp.hyper_connection_mixer.input_mix_weight_down.weight", (r, 2 * D), df.TensorFlags.MTP_MODULE),
    ]
    for nm, sh, flg in preserved_names:
        ti, _ = mk_bf16(nm, sh)
        ti.tensor_flags = flg
        tensors.append(ti)

    # Routed experts for layers 0 & 1
    for li in (0, 1):
        for e in range(E):
            for proj, (N, K) in (("gate_proj", (I, D)), ("up_proj", (I, D)), ("down_proj", (D, I))):
                ti, _ = mk_fp8_b128(f"model.language_model.layers.{li}.mlp.experts.{e}.{proj}.weight", N, K)
                tensors.append(ti)

    src_path = tmp_path / "synth-mixed.dynamo"
    meta = {"schema": pq.BUNDLE_SCHEMA_V2, "family": "qwen4", "family_config_version": 1,
            "dims": {"num_experts": E, "hidden_size": D, "moe_intermediate_size": I, "num_hidden_layers": 2},
            "tokenizer": {"kind": "qwen4_tiktoken"}, "quant": {"dense": "bf16", "routed_moe": "fp8_block128"},
            "ple": None, "mtp": {"included": True, "tensors": 2, "wired_offset": None, "wired_bytes": 0, "layer_types": ["full_attention"]}}
    df.write_v2_bundle(src_path, tensors, model_family=df.ModelFamily.QWEN4,
                       tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN, metadata_json=meta, magic=df.DYNAMO_MAGIC)

    out_small = tmp_path / "synth-fp8d-small.stator"
    out_big = tmp_path / "synth-fp8d-big.stator"
    h, rep = rq.requant_bundle(src_path, out_small, fp8_dense=True, chunk_bytes=CHUNK, git_sha=GIT)
    rq.requant_bundle(src_path, out_big, fp8_dense=True, git_sha=GIT)
    assert _sha(out_small) == _sha(out_big)  # chunk-independent across both FP8_Block128 and BF16 sources
    assert h.weight_tier == 2 and rep["tensors"]["fp8_dense"] == len(ref_f32)

    hs, sdescs = _descs(src_path)
    _, odescs = _descs(out_small)
    for nm, wf in ref_f32.items():
        od = odescs[nm]
        N, K = wf.shape
        assert od.dtype == df.DTypeId.FP8_E4M3 and od.quant_kind == df.QuantKind.FP8_PerRow
        assert od.group_size == 0 and od.byte_length == N * K and od.aux_bytes == 4 * N
        q_got = np.frombuffer(df.read_tensor_payload(out_small, h, od), np.uint8).reshape(N, K)
        s_got = np.frombuffer(df.read_tensor_payload(out_small, h, od, aux=True), "<f4").reshape(N)
        q_ref, s_ref = rq.quantize_dense_fp8_per_row(wf)
        assert np.array_equal(q_got, q_ref) and np.array_equal(s_got, s_ref)
        assert _rel_l2(wf, rq.dequantize_dense_fp8_per_row(q_got, s_got)) < 0.04

    for nm, _, _ in preserved_names:
        assert odescs[nm].dtype == df.DTypeId.BF16 and odescs[nm].quant_kind == df.QuantKind.NONE
        assert df.read_tensor_payload(out_small, h, odescs[nm]) == df.read_tensor_payload(src_path, hs, sdescs[nm])

    # NaN in FP8_Block128 dense source must fail cleanly with no .part leftover
    bad_src = tmp_path / "synth-bad-nan.dynamo"
    bad_src.write_bytes(src_path.read_bytes())
    hb, bdescs = _descs(bad_src)
    d_qkv = bdescs["model.language_model.layers.0.linear_attn.in_proj_qkv.weight"]
    with open(bad_src, "r+b") as f:
        f.seek(hb.data_offset + d_qkv.data_offset + 7)
        f.write(b"\x7f")
    with pytest.raises(AssertionError, match="NaN"):
        rq.requant_bundle(bad_src, tmp_path / "bad-out.stator", fp8_dense=True, chunk_bytes=CHUNK)
    assert not (tmp_path / "bad-out.stator").exists() and not (tmp_path / "bad-out.stator.part").exists()


def test_cli_fp8_dense(src_dynamo, nvfp4_fp8d, tmp_path, capsys):
    rj = tmp_path / "fp8d-rep.json"
    assert rq.main([str(src_dynamo), "--fp8-dense", "--dry-run", "--report-json", str(rj)]) == 0
    rep = json.loads(rj.read_text())
    assert rep["tensors"]["fp8_dense"] == 32 and rep["requant"]["fp8_dense_data_bytes"] > 0
    out = tmp_path / "cli-fp8d.stator"
    assert rq.main([str(src_dynamo), "-o", str(out), "--fp8-dense", "--allow-missing-hashes", "--chunk-bytes", str(CHUNK)]) == 0
    h = df.read_bundle_header(out)
    assert h.weight_tier == 2 and h.magic == b"STATOR01"
    ma, mb = df.read_json_meta(out), df.read_json_meta(nvfp4_fp8d[0])
    ma["packer"].pop("git_sha")
    mb["packer"].pop("git_sha")
    assert ma == mb


@pytest.mark.skipif(not HAS_HASHES, reason="xxhash/blake3 not installed")
def test_fp8_dense_checksums_and_model_fp(nvfp4_fp8d):
    import blake3
    import xxhash

    path, h, _ = nvfp4_fp8d
    descs = df.read_tensor_table(path, h)
    for d in descs:
        assert d.checksum_xxh64 == xxhash.xxh64(df.read_tensor_payload(path, h, d), seed=0).intdigest(), d.name
    raw = path.read_bytes()
    table = raw[h.table_offset:h.table_offset + h.table_bytes]
    js = raw[h.json_meta_offset:h.json_meta_offset + h.json_meta_bytes]
    assert h.model_fp == blake3.blake3(table + js).digest() != b"\x00" * 32
