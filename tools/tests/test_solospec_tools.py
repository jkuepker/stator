# tools/tests/test_solospec_tools.py — Property & unit tests for SoloSpec training/export tooling.
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

# Ensure tools/ is importable when invoked from repo root or worktree root.
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.solospec.loss_and_routing import (  # noqa: E402
    block_shared_moe_route_np,
    compute_active_mask_np,
    svd_compress_lora_pair,
    write_peft_solospec_adapter,
)


def test_active_mask_invariants() -> None:
    rng = np.random.default_rng(20261216)
    eos_ids = {248044, 248046}
    for _ in range(100):
        N, B = int(rng.integers(1, 8)), int(rng.integers(2, 32))
        targets = rng.integers(0, 50, size=(N, B), dtype=np.int64)
        drafts = targets.copy()
        for b in range(N):
            # Force random first rejection or EOS
            mode = int(rng.integers(0, 4))
            if mode == 0:
                targets[b, 0] = 248044
            elif mode == 1:
                j = int(rng.integers(1, B))
                drafts[b, j] = (targets[b, j] + 1) % 50
            elif mode == 2:
                j = int(rng.integers(1, B))
                targets[b, j] = 248046
        active = compute_active_mask_np(drafts, targets, eos_ids)
        assert active.shape == (N, B)
        for b in range(N):
            assert not active[b, 0], "pending position 0 must never be active"
            if int(targets[b, 0]) in eos_ids:
                assert not active[b].any(), "EOS anchor must produce empty active mask"
                continue
            # Must be a contiguous prefix starting at j = 1.
            seen_false = False
            for j in range(1, B):
                if active[b, j]:
                    assert not seen_false, "active mask must be contiguous from j=1"
                else:
                    seen_false = True


def test_block_shared_moe_properties() -> None:
    rng = np.random.default_rng(77)
    for _ in range(100):
        rows = int(rng.integers(1, 33))
        E = int(rng.integers(8, 257))
        ke = int(rng.integers(min(6, E), min(16, E) + 1))
        logits = rng.normal(0.0, 2.0, size=(rows, E)).astype(np.float32)
        logits -= logits.max(axis=1, keepdims=True)
        probs = np.exp(logits)
        probs /= probs.sum(axis=1, keepdims=True)

        shared, weights = block_shared_moe_route_np(probs, k_e=ke, eta=0.8)
        assert shared.shape == (ke,)
        assert np.all(shared[1:] > shared[:-1]), "shared experts must be strictly ascending unique"
        assert int(np.argmax(probs[0])) in shared, "row 0 top-1 must be reserved"
        if rows >= 2:
            assert int(np.argmax(probs[1])) in shared, "row 1 top-1 must be reserved"
        assert weights.shape == (rows, ke)
        assert np.all(weights >= 0.0)
        assert np.allclose(weights.sum(axis=1), 1.0, atol=1e-5)


def test_svd_compress_exact_low_rank() -> None:
    rng = np.random.default_rng(999)
    for r_old, r_new in [(32, 16), (64, 32), (16, 16)]:
        N, K = 128, 96
        # Exact rank-r_new matrix embedded in r_old factors => SVD compression must be lossless!
        U = rng.normal(0.0, 0.2, size=(N, r_new)).astype(np.float32)
        V = rng.normal(0.0, 0.2, size=(r_new, K)).astype(np.float32)
        pad_b = np.zeros((N, r_old - r_new), dtype=np.float32)
        pad_a = np.zeros((r_old - r_new, K), dtype=np.float32)
        B = np.concatenate([U, pad_b], axis=1)
        A = np.concatenate([V, pad_a], axis=0)
        alpha = 2.0 * r_old

        A2, B2, alpha2 = svd_compress_lora_pair(A, B, r_new, alpha)
        assert A2.shape == (r_new, K) and B2.shape == (N, r_new)
        orig = (alpha / r_old) * (B @ A)
        comp = (alpha2 / r_new) * (B2 @ A2)
        assert np.allclose(orig, comp, atol=1e-4), f"max diff={np.abs(orig - comp).max()}"


def test_peft_adapter_export_format(tmp_path: Path) -> None:
    tensors = {
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight": np.zeros((8, 64), dtype=np.float32),
        "base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_B.weight": np.zeros((128, 8), dtype=np.float32),
    }
    write_peft_solospec_adapter(tmp_path, tensors, rank=8, lora_alpha=16.0)
    raw = (tmp_path / "adapter_model.safetensors").read_bytes()
    hlen = int.from_bytes(raw[:8], "little")
    hdr = json.loads(raw[8 : 8 + hlen].decode("utf-8"))
    assert hdr["base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight"]["dtype"] == "BF16"
    assert hdr["base_model.model.model.layers.0.linear_attn.in_proj_qkv.lora_A.weight"]["shape"] == [8, 64]
    acfg = json.loads((tmp_path / "adapter_config.json").read_text())
    scfg = json.loads((tmp_path / "solospec_config.json").read_text())
    assert acfg["r"] == 8 and acfg["lora_alpha"] == 16.0
    assert scfg["block_size"] == 16 and scfg["zero_draft_ple"] is True


def test_fp8_block128_dequant_nonsquare() -> None:
    """Property/regression test for FP8 block-128 dequant on non-square (N>K, N<K, non-multiple-128) shapes."""
    try:
        import torch
    except ImportError:
        return
    from tools.eval.qwen4_reference import dequant_block128
    from tools.solospec.train_qwen4 import _dequant_fp8_block128_gpu

    rng = np.random.default_rng(77)
    for N, K in [(128, 256), (256, 128), (192, 320), (512, 2048), (2048, 512)]:
        nb, kb = -(-N // 128), -(-K // 128)
        wf = rng.normal(0.0, 1.0, size=(N, K)).astype(np.float32)
        w_fp8 = torch.from_numpy(wf).to(torch.float8_e4m3fn)
        s = rng.uniform(0.01, 2.0, size=(nb, kb)).astype(np.float32)
        ref = dequant_block128(w_fp8.to(torch.float32).numpy(), s)
        got = _dequant_fp8_block128_gpu(w_fp8, torch.from_numpy(s)).to(torch.float32).numpy()
        ref_bf16 = torch.from_numpy(ref).to(torch.bfloat16).to(torch.float32).numpy()
        assert got.shape == (N, K)
        assert np.array_equal(got, ref_bf16), f"mismatch on shape {(N, K)}"
