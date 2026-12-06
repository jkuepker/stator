"""Qwen4 HF-eager reference (`tools/eval/qwen4_reference.py`) vs `docs/plans/2026-12-04-qwen4-math-contracts.md`.

Needs torch (+ numpy); skipped cleanly otherwise.  The real-checkpoint tests run only when `QWEN4_MODEL_DIR`
is set.  GDN replay equivalence (chunk vs recurrent vs prefix-state carry) is covered by seeded property tests
(and hypothesis with `derandomize=True` when importable).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from tools.common.dtypes import FP8_E4M3_TABLE  # noqa: E402
from tools.eval import qwen4_reference as qr  # noqa: E402
from tools.eval import qwen4_tiny as qt  # noqa: E402
from tools.eval import verify_golden as vg  # noqa: E402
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
F64 = torch.float64


def bf16(x: torch.Tensor) -> torch.Tensor:
    return x.to(torch.bfloat16).to(torch.float32)


@pytest.fixture(scope="module")
def tiny(tmp_path_factory) -> Path:
    d = tmp_path_factory.mktemp("qwen4_tiny_ref")
    qt.write_tiny_fixture(d, golden=False)
    return d


@pytest.fixture(scope="module")
def weights(tiny):
    return qr.SafetensorsWeights(tiny)


@pytest.fixture(scope="module")
def prompts(tiny):
    return json.loads((tiny / "golden" / "prompts.json").read_text())


# ---------------------------------------------------------------------------
# §2 norms
# ---------------------------------------------------------------------------
def test_rmsnorm_one_plus_w_in_fp32_not_folded():
    g = torch.Generator().manual_seed(0)
    x = bf16(torch.randn(5, 64, generator=g) * 3)
    w = bf16(torch.randn(64, generator=g) * 0.1)
    assert not torch.equal(bf16(1.0 + w), 1.0 + w)  # folding would lose bits
    y = qr.rms_norm_1pw(x, w, qr.Numerics("bf16"), 1e-6)
    xd = x.to(F64)
    ref = xd / torch.sqrt((xd * xd).mean(-1, keepdim=True) + 1e-6) * (1.0 + w.to(F64))
    assert torch.equal(y, bf16(ref.to(torch.float32)))  # one rounding at the end
    folded = bf16(x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * bf16(1.0 + w))
    assert not torch.equal(y, folded)


def test_rmsnorm_grouped_vs_global():
    nm = qr.Numerics("fp64")
    x = torch.randn(3, 4 * 16, dtype=F64)
    x[:, 16:32] *= 100.0  # one loud stream
    w = torch.zeros(64, dtype=F64)
    yg = qr.rms_norm_1pw(x, w, nm, 1e-6, group=16)
    for s in range(4):
        seg = yg[:, 16 * s:16 * (s + 1)]
        assert torch.allclose(seg.pow(2).mean(-1), torch.ones(3, dtype=F64), atol=1e-9)
    yglob = qr.rms_norm_1pw(x, w, nm, 1e-6, group=None)
    assert torch.allclose(yglob.pow(2).mean(-1), torch.ones(3, dtype=F64), atol=1e-9)
    assert not torch.allclose(yg, yglob)
    zero = qr.rms_norm_1pw(torch.zeros(2, 16, dtype=F64), torch.zeros(16, dtype=F64), nm, 1e-6)
    assert torch.equal(zero, torch.zeros(2, 16, dtype=F64))


def test_rmsnorm_gated_plain_w_sigmoid_three_roundings():
    g = torch.Generator().manual_seed(1)
    o, z = bf16(torch.randn(4, 2, 32, generator=g)), bf16(torch.randn(4, 2, 32, generator=g) * 2)
    w = bf16(1.0 + 0.05 * torch.randn(32, generator=g))
    y = qr.rms_norm_gated(o, z, w, qr.Numerics("bf16"), 1e-6)
    n = bf16(o * torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + 1e-6))
    m = bf16(w * n)
    assert torch.equal(y, bf16(m * torch.sigmoid(z)))
    assert not torch.equal(y, bf16(m * torch.nn.functional.silu(z)))  # sigmoid, not SiLU
    assert not torch.equal(y, bf16(bf16(n * (1.0 + w)) * torch.sigmoid(z)))  # plain w, not 1+w


# ---------------------------------------------------------------------------
# §3 hyper-connections (independent per-token FP64 loop implementation)
# ---------------------------------------------------------------------------
def _hc_loop(X, wn, Wdn, Wup, Winj, hc, eps=1e-6):
    T, _, D = X.shape
    xin = torch.empty(T, D, dtype=F64)
    inj = torch.empty(T, hc, dtype=F64)
    for t in range(T):
        N = torch.empty(hc * D, dtype=F64)
        for s in range(hc):
            v = X[t, s]
            N[s * D:(s + 1) * D] = v / math.sqrt(float((v * v).mean()) + eps) * (1.0 + wn[s * D:(s + 1) * D])
        d = Wdn @ N / hc
        a = d * torch.sigmoid(d)
        M = torch.sigmoid(Wup @ a)
        xin[t] = sum((M[s * D:(s + 1) * D] * N[s * D:(s + 1) * D]) for s in range(hc)) / hc
        inj[t] = 2.0 * torch.sigmoid((Winj @ N) / hc)
    return xin, inj


def test_hc_read_write_matches_loop_oracle(weights, tiny):
    ref = qr.Qwen4Reference(weights, mode="fp64")
    p = "model.language_model.layers.2.attn_hyper_connection."
    hc, D = ref.cfg.hc_count, ref.cfg.hidden_size
    X = torch.randn(5, hc, D, dtype=F64, generator=torch.Generator().manual_seed(2))
    x_in, inj = ref.hc_read(X, p)
    o_x, o_inj = _hc_loop(X, ref.W(p + "hc_norm.weight"), ref.W(p + "input_mix_weight_down.weight"),
                          ref.W(p + "input_mix_weight_up.weight"), ref.W(p + "block_inject_weight.weight"), hc)
    assert torch.allclose(x_in, o_x, atol=1e-10) and torch.allclose(inj, o_inj, atol=1e-12)
    assert bool(((inj > 0) & (inj < 2)).all())
    y = torch.randn(5, D, dtype=F64)
    Xn = ref.hc_write(X, y, inj)
    for s in range(hc):  # every stream receives the same y scaled by its own inj_s
        assert torch.allclose(Xn[:, s] - X[:, s], y * inj[:, s:s + 1], atol=1e-12)


def test_hc_identical_streams_init(weights):
    ref = qr.Qwen4Reference(weights, mode="bf16")
    e = ref.nm.t(weights.rows(pq.LM + "embed_tokens.weight", np.array([3, 9])))
    X = e[:, None, :].repeat(1, 4, 1)
    assert all(torch.equal(X[:, 0], X[:, s]) for s in range(4))


# ---------------------------------------------------------------------------
# §4 Gated DeltaNet
# ---------------------------------------------------------------------------
def _gdn_inputs(T, H=3, dk=8, dv=6, seed=0):
    g = torch.Generator().manual_seed(seed)
    q = qr.l2norm(torch.randn(T, H, dk, generator=g, dtype=F64)) * dk ** -0.5
    k = qr.l2norm(torch.randn(T, H, dk, generator=g, dtype=F64))
    v = torch.randn(T, H, dv, generator=g, dtype=F64)
    gg = -torch.rand(T, H, generator=g, dtype=F64) * 2.0
    gg[T // 2:, 0] = -60.0  # A_log extreme: state wiped (g << 0)
    beta = torch.sigmoid(torch.randn(T, H, generator=g, dtype=F64))
    return q, k, v, gg, beta


@pytest.mark.parametrize("T", [1, 5, 63, 64, 65, 130])
def test_gdn_chunk_equals_recurrent(T):
    q, k, v, g, b = _gdn_inputs(T)
    o_r, S_r = qr.gdn_recurrent(q, k, v, g, b)
    o_c, S_c = qr.gdn_chunk(q, k, v, g, b)
    assert torch.allclose(o_r, o_c, atol=1e-9, rtol=1e-9)
    assert torch.allclose(S_r, S_c, atol=1e-9, rtol=1e-9)


def test_gdn_recurrent_closed_form_and_carry():
    q, k, v, g, b = _gdn_inputs(9)
    H, dk, dv = 3, 8, 6
    S = torch.zeros(H, dk, dv, dtype=F64)
    for t in range(9):
        for h in range(H):
            kk = k[t, h][:, None]
            S[h] = (torch.eye(dk, dtype=F64) - b[t, h] * kk @ kk.T) @ (math.exp(g[t, h]) * S[h]) + b[t, h] * kk @ v[t, h][None, :]
    _, S_r = qr.gdn_recurrent(q, k, v, g, b)
    assert torch.allclose(S, S_r, atol=1e-12)
    # prefix state carried into a continuation == one-shot (chunk-grid resume semantics)
    o1, S1 = qr.gdn_recurrent(q[:4], k[:4], v[:4], g[:4], b[:4])
    o2, S2 = qr.gdn_recurrent(q[4:], k[4:], v[4:], g[4:], b[4:], state=S1)
    o_all, S_all = qr.gdn_recurrent(q, k, v, g, b)
    assert torch.equal(torch.cat([o1, o2]), o_all) and torch.equal(S2, S_all)
    _, Sc = qr.gdn_chunk(q[4:], k[4:], v[4:], g[4:], b[4:], state=S1)
    assert torch.allclose(Sc, S_all, atol=1e-12)


def _check_gdn_replay(seed: int) -> None:
    """Replay equivalence: one-shot == prefix + state-carried continuation, for both cores, at any split point."""
    rng = np.random.default_rng(seed)
    T = int(rng.integers(2, 141))
    cut = int(rng.integers(1, T))
    H, dk, dv = int(rng.integers(1, 4)), int(rng.choice([4, 8])), int(rng.choice([4, 6]))
    q, k, v, g, b = _gdn_inputs(T, H=H, dk=dk, dv=dv, seed=seed)
    o_all, S_all = qr.gdn_recurrent(q, k, v, g, b)
    # recurrent: identical op sequence -> bit-exact replay
    o1, S1 = qr.gdn_recurrent(q[:cut], k[:cut], v[:cut], g[:cut], b[:cut])
    o2, S2 = qr.gdn_recurrent(q[cut:], k[cut:], v[cut:], g[cut:], b[cut:], state=S1)
    assert torch.equal(torch.cat([o1, o2]), o_all) and torch.equal(S2, S_all)
    # chunked core, one-shot and resumed from the recurrent prefix state (chunk-grid-independent)
    oc, Sc = qr.gdn_chunk(q, k, v, g, b)
    assert torch.allclose(oc, o_all, atol=1e-8, rtol=1e-8) and torch.allclose(Sc, S_all, atol=1e-8, rtol=1e-8)
    oc2, Sc2 = qr.gdn_chunk(q[cut:], k[cut:], v[cut:], g[cut:], b[cut:], state=S1)
    assert torch.allclose(oc2, o2, atol=1e-8, rtol=1e-8) and torch.allclose(Sc2, S_all, atol=1e-8, rtol=1e-8)
    # prefix of the chunked one-shot output equals the prefix-only run (causality)
    assert torch.allclose(oc[:cut], o1, atol=1e-8, rtol=1e-8)


@pytest.mark.parametrize("seed", range(12))
def test_gdn_replay_equivalence_property(seed):
    _check_gdn_replay(seed)


def test_gdn_layer_head_map_and_impls(weights, prompts):
    rc = qr.Qwen4Reference(weights, mode="fp64", gdn="chunk")
    rr = qr.Qwen4Reference(weights, mode="fp64", gdn="recurrent")
    x = torch.randn(20, rc.cfg.hidden_size, dtype=F64, generator=torch.Generator().manual_seed(3))
    p = "model.language_model.layers.0.linear_attn."
    dc, dr = {}, {}
    assert torch.allclose(rc.gdn_layer(x, p, dc), rr.gdn_layer(x, p, dr), atol=1e-9)
    assert dc[p + "state"].shape == (rc.cfg.lin_v_heads, rc.cfg.lin_k_dim, rc.cfg.lin_v_dim)


# ---------------------------------------------------------------------------
# §6.2 RoPE, §6.5 QSA selection
# ---------------------------------------------------------------------------
def test_rope_partial_neox_and_fp32_theta():
    nm = qr.Numerics("fp32")
    pos = torch.tensor([0, 1, 2 ** 16, 2 ** 20 - 1])
    cos, sin = qr.rope_cos_sin(pos, 64, 1e7, nm)
    inv = 1.0 / (1e7 ** (torch.arange(0, 64, 2, dtype=torch.int64).float() / 64))
    theta = pos.float()[:, None] * inv[None]  # single FP32 multiply
    assert torch.equal(cos[:, :32], theta.cos()) and torch.equal(cos[:, 32:], theta.cos())
    x = torch.randn(4, 2, 256)
    y = qr.apply_rope(x, cos, sin, nm)
    assert torch.equal(y[..., 64:], x[..., 64:])  # dims 64..255 pass through
    assert torch.equal(y[0], x[0])  # p = 0 identity
    d = 5
    exp = x[..., d] * cos[:, None, d] - x[..., d + 32] * sin[:, None, d]
    assert torch.allclose(y[..., d], exp, atol=1e-6)
    cb, _ = qr.rope_cos_sin(pos, 64, 1e7, qr.Numerics("bf16"))
    assert torch.equal(cb, bf16(cos))


def _visible_sets(vis):
    return [set(torch.nonzero(vis[t]).flatten().tolist()) for t in range(vis.shape[0])]


@pytest.mark.parametrize("budget,ratio", [(8, 4), (12, 4), (16, 2)])
def test_qsa_dense_sparse_boundary(budget, ratio):
    T = budget + 6 * ratio
    G = T // ratio
    scores = torch.randn(T, G, generator=torch.Generator().manual_seed(budget))
    vis, sel = qr.qsa_select(scores, T, budget, ratio)
    t_dense = budget + ratio - 2
    for t in range(T):
        vs = _visible_sets(vis)[t]
        assert max(vs) <= t  # causal
        if t <= t_dense:
            assert vs == set(range(t + 1)), t  # dense == plain causal attention
        else:
            assert len(vs) == budget + (t + 1) % ratio, t
    # first sparse row really drops something
    assert len(_visible_sets(vis)[t_dense + 1]) < t_dense + 2


def test_qsa_35b_boundary_2050_2051():
    T, r, B = 2060, 4, 2048
    scores = torch.rand(T, T // r, generator=torch.Generator().manual_seed(0))
    vis, _ = qr.qsa_select(scores, T, B, r)
    cnt = vis.sum(-1)
    assert int(cnt[2050]) == 2051 and bool(vis[2050, :2051].all())
    assert int(cnt[2051]) == 2048 + (2052 % 4) == 2048
    assert int(cnt[2054]) == 2048 + 3


def test_qsa_self_exclusion_ties_and_tail():
    T, B, r = 16, 8, 4  # nsel = 2 groups
    G = T // r
    scores = torch.zeros(T, G)
    scores[:, 0], scores[:, 1], scores[:, 2] = 5.0, 5.0, 1.0  # tie between g=0 and g=1 at the top
    vis, sel = qr.qsa_select(scores, T, B, r)
    # t = 11: cg = 3 > 2 -> sparse; (t+1) % 4 == 0 -> t is in group 2, which loses -> t cannot see itself
    assert sel[11].tolist() == [True, True, False, False]
    assert not bool(vis[11, 11]) and int(vis[11].sum()) == 8
    # ties -> lower g: make g=1 and g=2 tie for the second slot
    s2 = torch.zeros(T, G)
    s2[:, 0], s2[:, 1], s2[:, 2] = 9.0, 3.0, 3.0
    _, sel2 = qr.qsa_select(s2, T, B, r)
    assert sel2[11].tolist() == [True, True, False, False]
    # tail tokens of the incomplete group are always visible (t = 13: group 3 tail = 12, 13)
    assert bool(vis[13, 12]) and bool(vis[13, 13])
    # candidates beyond cg(t) are never selected
    assert not bool(sel[10, 3])


# ---------------------------------------------------------------------------
# §7 FP8 block-128 dequant + MoE routing
# ---------------------------------------------------------------------------
def test_fp8_block128_dequant_multiplicative():
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 256, size=(256, 384)).astype(np.uint8)
    codes[(codes & 0x7F) == 0x7F] = 0
    S = rng.uniform(1e-4, 1e-3, size=(2, 3)).astype(np.float32)
    W = qr.dequant_block128(FP8_E4M3_TABLE[codes], S)
    for n in (0, 127, 128, 255):
        for k in (0, 127, 128, 383):
            assert W[n, k] == np.float32(FP8_E4M3_TABLE[codes[n, k]] * S[n // 128, k // 128])
    t = torch.from_numpy(codes.view(np.uint8)).view(torch.float8_e4m3fn).to(torch.float32).numpy()
    assert np.array_equal(t, FP8_E4M3_TABLE[codes])  # LUT == torch E4M3fn decode


def test_expert_weights_from_checkpoint(weights):
    n = "model.language_model.layers.1.mlp.experts.3.down_proj.weight"
    W = weights.expert(n)
    codes = weights.get(n)
    S = weights.get(n[:-len(".weight")] + ".weight_scale_inv")
    assert W.shape == (128, 256) and S.shape == (1, 2)
    assert np.array_equal(W[:, :128], codes[:, :128] * S[0, 0]) and np.array_equal(W[:, 128:], codes[:, 128:] * S[0, 1])


def test_router_tie_break_and_moe_sum_modes(weights):
    ref_h = qr.Qwen4Reference(weights, mode="bf16", moe_sum="hf")
    ref_f = qr.Qwen4Reference(weights, mode="bf16", moe_sum="fp32")
    x = bf16(torch.randn(16, ref_h.cfg.hidden_size, generator=torch.Generator().manual_seed(4)))
    dh, df_ = {}, {}
    p = "model.language_model.layers.0.mlp."
    yh, yf = ref_h.moe(x, p, dh), ref_f.moe(x, p, df_)
    assert torch.equal(dh[p + "router.ids"], df_[p + "router.ids"])
    ids = dh[p + "router.ids"]
    assert ids.shape == (16, ref_h.cfg.top_k) and all(len(set(r.tolist())) == ref_h.cfg.top_k for r in ids)
    w = dh[p + "router.w"]
    assert torch.equal(w, bf16(w)) and bool((w[:, :-1] >= w[:, 1:]).all())
    assert torch.allclose(yh, yf, atol=0.05, rtol=0.02)
    # exact ties -> lower expert id (zero router weight => all-equal probabilities picks ids 0..k-1)
    zero = qr.Qwen4Reference(weights, mode="bf16")
    orig = zero.W
    zero.W = lambda n: torch.zeros_like(orig(n)) if n.endswith("mlp.gate.weight") else orig(n)  # type: ignore[method-assign]
    dz = {}
    zero.moe(x, p, dz)
    assert dz[p + "router.ids"].tolist() == [[0, 1]] * 16


# ---------------------------------------------------------------------------
# §5 PLE
# ---------------------------------------------------------------------------
def _ple_manual(ids, geom, ctx=None):
    """Literal transcription of contract §5.2-5.3 with Python ints."""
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


def test_ple_row_ids_eos_segmentation_and_carry():
    g35 = ple_pack.PleGeometry(vocab_size=248320, ngram_size=3, heads_per_ngram=8, ngram_vocab_size_base=10_000_000,
                               make_divisible_by=512, split_ngram_parts=128, embed_dim=2048, eos_token_id=248044)
    eos = 248044
    ids = [5, 7, eos, 9, 11, 248319, 0, eos, eos, 3]
    rows = ple_pack.ple_row_ids(ids, g35)
    assert np.array_equal(rows, _ple_manual(ids, g35))
    assert rows.min() >= 0 and rows.max() < g35.total_rows
    sh = ple_pack.shifted_history(ids, 3, eos)
    assert sh[:, 0].tolist() == [5, eos, eos]          # first token: bigram (5, EOS)
    assert sh[:, 2].tolist() == [eos, 7, 5]            # EOS at t does not cut its own shifts
    assert sh[:, 3].tolist() == [9, eos, eos]          # segment restarts after EOS
    # decode-time ctx carry-over == full recompute
    hist = [eos, eos] + ids
    for cut in range(1, len(ids)):
        tail = ple_pack.ple_row_ids(ids[cut:], g35, ctx=hist[cut:cut + 2])
        assert np.array_equal(tail, rows[cut:]), cut


def test_ple_dequant_all_254_codes_bit_exact():
    codes = np.array([c for c in range(256) if (c & 0x7F) != 0x7F], dtype=np.uint8)
    got = ple_pack.dequant_rows(codes, 0.005126953125)
    hf = (torch.from_numpy(codes).view(torch.float8_e4m3fn).to(torch.bfloat16)
          * torch.tensor([0.005126953125], dtype=torch.bfloat16)).to(torch.float32).numpy()
    assert np.array_equal(got, hf)  # rA(e4m3 * 0x3BA8) == HF BF16 multiply, bit for bit
    assert float(np.abs(got).max()) <= 448 * 0.005126953125 + 1e-6


def test_ple_rows_gather_across_shard_boundary(weights):
    ref = qr.Qwen4Reference(weights, mode="bf16")
    g = ref.cfg.ple
    rows = np.array([[0, g.shard_rows - 1, g.shard_rows, g.padded_rows - 1]])
    codes = weights.ple_rows(g.layer_prefix(), rows)
    ck = pq.scan_checkpoint(weights.ck.model_dir)
    (ss,) = ple_pack.collect_ple_shards(ck.tensors).values()
    table = np.concatenate([np.frombuffer(pq.Payload.of(ck.tensors[n]).read(), np.uint8) for n in ss.names])
    table = table.reshape(g.padded_rows, g.head_dim)
    assert np.array_equal(codes[0], FP8_E4M3_TABLE[table[rows[0]]])


# ---------------------------------------------------------------------------
# Config load-time assertions
# ---------------------------------------------------------------------------
def test_config_invariants(tiny):
    cfg = json.loads((tiny / "config.json").read_text())
    c = qr.parse_config(cfg)
    assert c.full_layers == [3] and c.dense_t_max == 10 and c.rotary_dim == 8 and c.ple.ple_layer_id == 1
    for key, val, msg in (("output_gate_type", "silu", "sigmoid"), ("indexer_budget", 7, "budget"),
                          ("tie_word_embeddings", True, "tie_word"), ("layer_types", ["linear_attention"] * 4, "interval")):
        bad = copy.deepcopy(cfg)
        bad["text_config"][key] = val
        with pytest.raises(AssertionError, match=msg):
            qr.parse_config(bad)
    bad = copy.deepcopy(cfg)
    del bad["text_config"]["output_gate_type"]
    with pytest.raises(AssertionError, match="missing"):
        qr.parse_config(bad)
    with pytest.raises(AssertionError, match="35B"):
        qr.parse_config(cfg, strict_35b=True)


@pytest.mark.skipif(REAL_DIR is None or not (REAL_DIR / "config.json").exists(),
                    reason="QWEN4_MODEL_DIR (Qwen4-35B-A3B-FP8 config) not set / present")
def test_real_35b_config_invariants():
    c = qr.parse_config(json.loads((REAL_DIR / "config.json").read_text()))
    assert c.dense_t_max == 2050 and c.rotary_dim == 64 and c.ple.ple_layer_id == 1
    assert c.full_layers == list(range(3, 40, 4)) and c.mtp_layer_types == ["full_attention"]


# ---------------------------------------------------------------------------
# Full forward: determinism, precision, bundle == checkpoint, MTP
# ---------------------------------------------------------------------------
def test_forward_deterministic_and_dumps(weights, prompts):
    ids = prompts[0]["ids"]
    r1 = qr.Qwen4Reference(weights, mode="bf16").forward(ids, collect=True)
    r2 = qr.Qwen4Reference(weights, mode="bf16").forward(ids, collect=True)
    assert torch.equal(r1.logits, r2.logits) and r1.dumps.keys() == r2.dumps.keys()
    assert all(torch.equal(r1.dumps[k], r2.dumps[k]) for k in r1.dumps)
    assert r1.logits.shape == (len(ids), 512) and bool(torch.isfinite(r1.logits).all())
    lp = "model.language_model.layers."
    assert lp + "1.ple.rows" in r1.dumps and lp + "3.self_attn.qsa.selected" in r1.dumps
    assert lp + "0.linear_attn.state" in r1.dumps and lp + "2.mlp.router.ids" in r1.dumps
    # BF16 activations are exactly representable at every dumped HC read / write point
    for k in (lp + "0.attn.x_in", lp + "3.X_out", "final.h"):
        assert torch.equal(r1.dumps[k], bf16(r1.dumps[k])), k
    vis = r1.dumps[lp + "3.self_attn.qsa.visible"]
    T = len(ids)
    assert all(int(vis[t].sum()) == t + 1 for t in range(11)) and int(vis[11].sum()) == 8
    assert all(int(vis[t].sum()) == 8 + (t + 1) % 4 for t in range(11, T))


def test_bf16_vs_fp64_agreement(weights, prompts):
    ids = prompts[0]["ids"]
    lb = qr.Qwen4Reference(weights, mode="bf16").forward(ids).logits.to(F64)
    l64 = qr.Qwen4Reference(weights, mode="fp64").forward(ids).logits
    assert l64.dtype == F64
    top1 = (lb.argmax(-1) == l64.argmax(-1)).double().mean().item()
    assert top1 >= 0.85, top1
    rel = ((lb - l64).norm() / l64.norm()).item()
    assert rel < 0.05, rel
    l32 = qr.Qwen4Reference(weights, mode="fp32").forward(ids).logits.to(F64)
    assert ((l32 - l64).norm() / l64.norm()).item() < 1e-4


def test_streaming_topk_matches_full_logits(weights, prompts):
    ref = qr.Qwen4Reference(weights, mode="bf16")
    ids = prompts[0]["ids"]
    full = ref.forward(ids)
    tid, tlp = qr.topk_logprobs(full.logits, 20)
    old = weights.lm_head_topk
    weights.lm_head_topk = lambda h, k: old(h, k, block_rows=100)  # force many vocab blocks + cross-block merges
    try:
        s = ref.forward(ids, topk=20)
    finally:
        del weights.lm_head_topk
    assert s.logits is None and np.array_equal(s.topk[0], tid)
    assert np.allclose(s.topk[1], tlp, atol=1e-5, rtol=0)


def test_attention_query_blocking_invariant(weights, prompts):
    ref = qr.Qwen4Reference(weights, mode="fp64")
    x = torch.randn(30, ref.cfg.hidden_size, dtype=F64, generator=torch.Generator().manual_seed(5))
    p = "model.language_model.layers.3.self_attn."
    pos = torch.arange(30)
    d1, d2 = {}, {}
    a = ref.attn_layer(x, p, pos, d1, block_q=7)
    b = ref.attn_layer(x, p, pos, d2, block_q=512)
    assert torch.allclose(a, b, atol=1e-12, rtol=0)
    assert torch.equal(d1[p + "qsa.visible"], d2[p + "qsa.visible"])
    assert torch.equal(d1[p + "qsa.selected"], d2[p + "qsa.selected"])


def test_attention_and_moe_options_close(weights, prompts):
    ids = prompts[1]["ids"]
    a = qr.Qwen4Reference(weights, mode="bf16").forward(ids).logits
    b = qr.Qwen4Reference(weights, mode="bf16", attn="fp32", moe_sum="fp32", gdn="recurrent").forward(ids).logits
    assert ((a - b).norm() / a.norm()).item() < 0.05


@pytest.mark.parametrize("magic", [b"STATOR01", b"DYNAMO01"], ids=["STATOR01", "DYNAMO01"])
def test_bundle_forward_bitwise_equals_checkpoint(weights, tiny, prompts, tmp_path, magic):
    out = tmp_path / "tiny.stator"
    pq.pack(tiny, out, checksums=None, fingerprint=None, magic=magic)
    bw = qr.BundleWeights(out)
    assert bw.header.magic == magic
    ids = prompts[0]["ids"]
    for mode in ("bf16", "fp64"):
        a = qr.Qwen4Reference(weights, mode=mode).forward(ids, collect=True)
        b = qr.Qwen4Reference(bw, mode=mode).forward(ids, collect=True)
        assert torch.equal(a.logits, b.logits), mode
        assert a.dumps.keys() == b.dumps.keys() and all(torch.equal(a.dumps[k], b.dumps[k]) for k in a.dumps)
        ma = qr.Qwen4Reference(weights, mode=mode).mtp_forward(a.streams, ids)
        mb = qr.Qwen4Reference(bw, mode=mode).mtp_forward(b.streams, ids)
        assert torch.equal(ma.logits, mb.logits)


def test_mtp_forward_shapes_and_global_norm(weights, prompts):
    ref = qr.Qwen4Reference(weights, mode="bf16")
    ids = prompts[1]["ids"]
    res = ref.forward(ids)
    m = ref.mtp_forward(res.streams, ids, collect=True)
    assert m.logits.shape == (len(ids) - 1, 512) and bool(torch.isfinite(m.logits).all())
    assert "mtp.layers.0.self_attn.qsa.selected" in m.dumps and "mtp.layers.0.mlp.router.ids" in m.dumps
    # the MTP hidden-state norm is ONE RMS over all hc*D (not grouped per stream)
    nm = ref.nm
    X = res.streams[:-1].reshape(len(ids) - 1, -1)
    w = ref.W("mtp.pre_fc_norm_hidden.weight")
    glob = qr.rms_norm_1pw(X, w, nm, 1e-6, group=None)
    grp = qr.rms_norm_1pw(X, w, nm, 1e-6, group=ref.cfg.hidden_size)
    assert not torch.equal(glob, grp)


def test_ple_load_assertions(tiny, tmp_path):
    import shutil

    fx = tmp_path / "fx"
    shutil.copytree(tiny, fx)
    ck = pq.scan_checkpoint(fx)
    t = ck.tensors["model.language_model.layers.1.ple.ple_embedding.ngram_heads_offsets"]
    with open(t.path, "r+b") as f:
        f.seek(t.offset + 8)
        f.write(np.int64(12345).tobytes())
    with pytest.raises(AssertionError, match="ngram_heads_offsets"):
        qr.Qwen4Reference(qr.SafetensorsWeights(fx))


# ---------------------------------------------------------------------------
# Golden format + self-noise
# ---------------------------------------------------------------------------
def test_golden_dump_roundtrips_through_verify_golden(weights, prompts, tmp_path):
    ref = qr.Qwen4Reference(weights, mode="bf16")
    logits = [ref.forward(p["ids"]).logits for p in prompts]
    gp = qr.write_golden(tmp_path / "golden" / "tiny-top20.safetensors", prompts, logits, {"mode": "bf16"})
    dp = qr.write_logits_dump(tmp_path / "dump.safetensors", logits)
    total, per = vg.evaluate_offline_dump(gp, dp)
    s = total.summary()
    assert s["n"] == sum(len(p["ids"]) for p in prompts) and s["top1_pct"] == 100.0
    assert s["mean_kl21"] < 1e-9 and s["nonfinite"] == 0 and [p.name for p in per] == [p["name"] for p in prompts]
    t, meta = vg._read_safetensors_raw(gp)
    assert t["topk_ids_0"].shape == (len(prompts[0]["ids"]), 20) and t["topk_ids_0"].dtype == np.int32
    assert t["topk_logprobs_0"].dtype == np.float32 and np.all(np.diff(t["topk_logprobs_0"], axis=1) <= 0)
    assert np.array_equal(t["ids_0"], np.asarray(prompts[0]["ids"], dtype=np.int32))
    assert json.loads(meta["prompts"])[0]["name"] == prompts[0]["name"]
    assert meta["format"] == "stator.golden/top20-v1"
    # passes the G2 gate machinery when the golden is pointed at explicitly
    ok, reasons = vg.check_gate(s, "g2", "short")
    assert ok, reasons


def test_self_noise_report(weights, prompts):
    res = qr.self_noise(weights, prompts[1:])
    noise = res["self_noise_kl21"]
    assert math.isfinite(noise) and noise > 0.0
    assert res["max_abs_logit_diff"] > 0.0
    for tier, stated in qr.STATED_G2.items():
        assert res["rebaselined_g2"][tier] == max(stated, 2 * noise)


def test_tiny_goldens_deterministic(tmp_path):
    a = qt.write_tiny_fixture(tmp_path / "a", seq_len=20)
    b = qt.write_tiny_fixture(tmp_path / "b", seq_len=20)
    for key in ("top20_bf16", "top20_fp64", "dumps_bf16", "dumps_fp64", "mtp_top20_bf16"):
        assert hashlib.sha256(a.paths[key].read_bytes()).digest() == hashlib.sha256(b.paths[key].read_bytes()).digest(), key
    t, _ = vg._read_safetensors_raw(a.paths["mtp_top20_bf16"])
    assert t["topk_ids_0"].shape == (19, 20)


def test_reference_cli_golden_and_noise(tiny, tmp_path, capsys):
    pp = tiny / "golden" / "prompts.json"
    out = tmp_path / "g.safetensors"
    assert qr.main(["golden", str(tiny), "--prompts", str(pp), "--out", str(out)]) == 0
    assert out.exists()
    js = tmp_path / "noise.json"
    assert qr.main(["self-noise", str(tiny), "--prompts", str(pp), "--json-out", str(js)]) == 0
    assert json.loads(js.read_text())["self_noise_kl21"] > 0
    assert qr.main(["check-config", str(tiny)]) == 0


# ---------------------------------------------------------------------------
# Chat / tokenizer fixtures (needs the checkpoint tokenizer files + tiktoken; QWEN4_MODEL_DIR)
# ---------------------------------------------------------------------------
@pytest.mark.skipif(REAL_DIR is None or not (REAL_DIR / "encoding_qwen4.py").exists(),
                    reason="QWEN4_MODEL_DIR (Qwen4 checkpoint tokenizer files) not set / present")
def test_chat_fixture_dump(tmp_path):
    pytest.importorskip("tiktoken")
    from tools.eval import qwen4_dump_chat_fixtures as cf

    paths = cf.dump_fixtures(REAL_DIR, tmp_path)
    chat = json.loads(paths["chat"].read_text())
    cases = {c["name"]: c for c in chat["cases"]}
    assert cases["readme_high"]["ids"] == cf.README_HIGH_IDS
    assert cases["default_effort_none_none"]["ids"] == cases["effort_high"]["ids"]
    assert cases["enable_thinking_false"]["ids"] == cases["effort_off"]["ids"]
    assert cases["effort_off"]["ids"][-2:] == [248068, 248069]           # <think></think>
    assert cases["effort_high"]["ids"][-1] == 248068 and cases["effort_high"]["ids"][-2] == 198  # no newline after <think>
    assert "error" in cases["conflict_thinking_false_high"]
    # system + effort: recorded as two system turns (effort turn first)
    s = cases["system_plus_effort_high"]["string"]
    assert s.startswith("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n<|im_start|>system\nYou are")
    # tools attach to msgs[0] (the inserted effort turn) and use XML tool-call format
    assert "Reasoning effort is set to high.\n\n# Tools" in cases["tools_no_system"]["string"]
    rt = cases["tool_round_trip"]
    # 3 calls + the `<tool_call>\n<function={function-name}>` example in the tools block
    assert rt["string"].count("<tool_call>\n<function=") == 4 and "<tool_response>" not in rt["string"]
    assert rt["ids"].count(248058) == rt["ids"].count(248059) >= 4  # 3 calls + the tools-block example
    assert rt["string"].index("{\"temp\": 3") < rt["string"].index("{\"temp\": 7}") < rt["string"].index("result 1")
    inj = cases["data_injection_literals"]
    assert inj["ids"].count(248045) == 3 and inj["ids"].count(248068) == 1  # literal text never becomes control ids
    spec = json.loads(paths["special"].read_text())
    assert spec["errors"] == [] and len(spec["specials"]) == 33 and spec["checks"]["n_vocab"] == 248320
    parsed = json.loads(paths["parse"].read_text())["cases"]
    tc = next(c for c in parsed if c["name"] == "tool_calls")["parsed"]
    assert [c["name"] for c in tc["tool_calls"]] == ["get_weather", "get_weather", "search"]
    assert tc["tool_calls"][2]["arguments"] == {"query": "qwen4 n-gram", "top_k": 3}


def test_committed_special_and_parse_fixtures_are_consistent():
    """The committed (checkpoint-independent) fixtures stay in sync with the dump script's contract tables."""
    from tools.eval import qwen4_dump_chat_fixtures as cf

    gdir = qr.DEFAULT_GOLDEN_DIR
    sp, pf = gdir / "special_tokens.json", gdir / "parse_fixtures.json"
    if not (sp.exists() and pf.exists()):
        pytest.skip("committed qwen4 golden fixtures not present")
    spec = json.loads(sp.read_text())
    assert spec["errors"] == [] and len(spec["specials"]) == len(cf.CONTRACT_SPECIALS) == 33
    for row in spec["specials"]:
        content, special = cf.CONTRACT_SPECIALS[row["id"]]
        assert (row["content"], row["special"]) == (content, special)
        assert row["id"] not in row["data_mode_ids"]  # data mode never produces the control id
    assert spec["checks"]["n_vocab"] == cf.N_VOCAB and spec["control_ids"]["think"] == 248068
    parsed = json.loads(pf.read_text())["cases"]
    assert [c["name"] for c in parsed] == ["reasoning_and_content", "empty_reasoning", "tool_calls"]
    assert all(c["ids"][0] == 248068 and c["ids"][-2:] == [248046, 198] for c in parsed)


# ---------------------------------------------------------------------------
# hypothesis variants (optional; seeded + derandomized)
# ---------------------------------------------------------------------------
if HAS_HYPOTHESIS:
    @settings(derandomize=True, database=None, max_examples=10, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=2 ** 31 - 1))
    def test_hyp_gdn_replay_equivalence(seed):
        _check_gdn_replay(seed)
