# tools/solospec/loss_and_routing.py — Exact SoloSpec training loss (EL + position-decayed CE),
# block-shared MoE routing (Paper App. A.3, Eq. 9), soft-token prediction carry, and SVD LoRA export
# matching stator's C++ Qwen4SoloSpecAdapter format bit-for-bit.
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except ImportError:  # pragma: no cover - allow pure-NumPy tests without torch
    torch = None  # type: ignore
    F = None  # type: ignore


def el_loss_torch(draft_logits: "torch.Tensor", verify_logits: "torch.Tensor", active: "torch.Tensor") -> "torch.Tensor":
    """Paper Eq. (5) / NVlabs SoloSpec loss.py:
        a_k  = sum_v min(q_k(v), p_k(v)) = 1 - TV(q_k, p_k)
        E[L] = sum_j prod_{k <= j} a_k
        L_EL = mean over non-empty blocks of (1 - E[L] / n)
    draft_logits, verify_logits: [B, L, V]; active: [B, L] bool.
    """
    rows = active.nonzero(as_tuple=True)
    if rows[0].numel() == 0:
        return draft_logits.sum() * 0.0
    log_q = F.log_softmax(draft_logits[rows].float(), dim=-1)
    log_p = F.log_softmax(verify_logits[rows].float().detach(), dim=-1)
    accept = torch.logsumexp(torch.minimum(log_q, log_p), dim=-1).exp().clamp(0.0, 1.0)
    a = torch.ones(active.shape, dtype=accept.dtype, device=accept.device)
    a[rows] = accept
    expected_len = (torch.cumprod(a, dim=1) * active).sum(dim=1)
    n = active.sum(dim=1)
    has_rows = n > 0
    return (1.0 - expected_len[has_rows] / n[has_rows]).sum() / has_rows.sum().clamp_min(1)


def ce_loss_torch(
    draft_logits: "torch.Tensor",
    targets: "torch.Tensor",
    active: "torch.Tensor",
    position_decay: float = 0.1,
) -> "torch.Tensor":
    """Position-decayed cross-entropy against verifier greedy targets on active positions."""
    rows = active.nonzero(as_tuple=True)
    if rows[0].numel() == 0:
        return draft_logits.sum() * 0.0
    weights = torch.exp(-position_decay * rows[1].float())
    ce = F.cross_entropy(draft_logits[rows].float(), targets[rows], reduction="none")
    return (ce * weights).sum() / weights.sum().clamp_min(1e-9)


def solospec_loss_torch(
    draft_logits: "torch.Tensor",
    verify_logits: "torch.Tensor",
    targets: "torch.Tensor",
    active: "torch.Tensor",
    el_weight: float = 2.7,
    ce_weight: float = 0.3,
    position_decay: float = 0.1,
) -> Tuple["torch.Tensor", Dict[str, float]]:
    l_el = el_loss_torch(draft_logits, verify_logits, active)
    l_ce = ce_loss_torch(draft_logits, targets, active, position_decay)
    total = el_weight * l_el + ce_weight * l_ce
    return total, {"loss": float(total.detach()), "el_loss": float(l_el.detach()), "ce_loss": float(l_ce.detach())}


def compute_active_mask_np(draft_preds: np.ndarray, target_ids: np.ndarray, eos_ids: Iterable[int]) -> np.ndarray:
    """Compute SoloSpec active mask: accepted prefix + first rejected position (stopping at EOS).
    Position 0 is the pending anchor token and is always inactive (draft decisions are positions 1..B-1).
    draft_preds, target_ids: [N, B] int64.
    """
    eos_set = set(int(x) for x in eos_ids)
    N, B = target_ids.shape
    active = np.zeros((N, B), dtype=bool)
    for b in range(N):
        if int(target_ids[b, 0]) in eos_set:
            continue
        for j in range(1, B):
            active[b, j] = True
            if int(target_ids[b, j]) in eos_set:
                break
            if int(draft_preds[b, j]) != int(target_ids[b, j]):
                break
    return active


def block_shared_moe_route_np(
    router_probs: np.ndarray,
    k_e: int = 8,
    eta: float = 0.8,
    router_bias: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Exact NumPy mirror of C++ `solospec_detail::compute_block_shared_moe_cpu` (Paper App. A.3, Eq. 9).
    router_probs: [rows, E] float32 softmax probabilities.
    Returns (shared_experts [k_e] int32 sorted, weights [rows, k_e] float32 summing to 1).
    """
    probs = np.asarray(router_probs, dtype=np.float32)
    rows, E = probs.shape
    assert 1 <= rows <= 32 and 1 <= k_e <= E

    if rows == 1:
        nu = np.array([1.0], dtype=np.float32)
    else:
        nu = np.zeros(rows, dtype=np.float32)
        for r in range(1, rows):
            if rows <= 8:
                nu[r] = 10.0 if r == 1 else float(10 - r)
            else:
                nu[r] = max(1.0, 10.0 - 9.0 * float(r - 1) / float(rows - 2))
    nu_norm = nu / np.maximum(nu.sum(), 1e-12)
    scores = (nu_norm[:, None] * probs).sum(axis=0)
    if router_bias is not None:
        scores = scores + np.asarray(router_bias, dtype=np.float32)

    chosen = np.zeros(E, dtype=bool)
    selected: List[int] = []

    def add_top(r: int, take: int) -> None:
        if r >= rows or len(selected) >= k_e:
            return
        row_s = probs[r] + (router_bias if router_bias is not None else 0.0)
        for _ in range(take):
            if len(selected) >= k_e:
                break
            masked = np.where(chosen, -np.inf, row_s)
            best = int(np.argmax(masked))
            chosen[best] = True
            selected.append(best)

    if rows >= 2:
        add_top(1, 2)
    add_top(0, 2)
    if rows >= 3:
        add_top(2, 1)
    if rows >= 4:
        add_top(3, 1)

    while len(selected) < k_e:
        masked = np.where(chosen, -np.inf, scores)
        best = int(np.argmax(masked))
        chosen[best] = True
        selected.append(best)

    shared = np.sort(np.array(selected, dtype=np.int32))
    sub = np.maximum(probs[:, shared], 0.0)
    powed = np.where(sub > 0.0, np.power(sub, eta), 0.0).astype(np.float32)
    sums = powed.sum(axis=1, keepdims=True)
    weights = np.where(sums > 1e-12, powed / np.maximum(sums, 1e-12), 1.0 / float(k_e)).astype(np.float32)
    return shared, weights


def block_shared_moe_route_torch(
    router_probs: "torch.Tensor",
    k_e: int = 8,
    eta: float = 0.8,
) -> Tuple["torch.Tensor", "torch.Tensor"]:
    """Zero-sync pure-GPU PyTorch mirror of `block_shared_moe_route_np` (Paper App. A.3, Eq. 9).
    router_probs: [rows, E] float32 softmax probabilities on GPU/CPU.
    Returns (shared_experts [k_e] int64 sorted, weights [rows, k_e] float32 summing to 1).
    """
    probs = router_probs.detach().float()
    rows, E = probs.shape
    dev = probs.device
    if rows == 1:
        nu = torch.ones((1,), device=dev, dtype=torch.float32)
    else:
        nu_list = [0.0]
        for r in range(1, rows):
            if rows <= 8:
                nu_list.append(10.0 if r == 1 else float(10 - r))
            else:
                nu_list.append(max(1.0, 10.0 - 9.0 * float(r - 1) / float(rows - 2)))
        nu = torch.tensor(nu_list, device=dev, dtype=torch.float32)
    nu_norm = nu / nu.sum().clamp_min(1e-12)
    scores = (nu_norm[:, None] * probs).sum(dim=0)

    chosen = torch.zeros((E,), device=dev, dtype=torch.bool)
    selected: List["torch.Tensor"] = []
    neg_inf = float("-inf")

    def add_top(r: int, take: int) -> None:
        if r >= rows or len(selected) >= k_e:
            return
        row_s = probs[r]
        for _ in range(take):
            if len(selected) >= k_e:
                break
            best = row_s.masked_fill(chosen, neg_inf).argmax()
            chosen[best] = True
            selected.append(best)

    if rows >= 2:
        add_top(1, 2)
    add_top(0, 2)
    if rows >= 3:
        add_top(2, 1)
    if rows >= 4:
        add_top(3, 1)

    rem = k_e - len(selected)
    if rem > 0:
        rest = scores.masked_fill(chosen, neg_inf).topk(rem, largest=True, sorted=False).indices
        sel_t = torch.cat([torch.stack(selected), rest], dim=0) if selected else rest
    else:
        sel_t = torch.stack(selected)

    shared, _ = torch.sort(sel_t.to(torch.long))
    sub = probs[:, shared].clamp_min(0.0)
    powed = torch.where(sub > 0.0, sub.pow(eta), torch.zeros_like(sub))
    sums = powed.sum(dim=1, keepdim=True)
    weights = torch.where(sums > 1e-12, powed / sums.clamp_min(1e-12), torch.full_like(powed, 1.0 / float(k_e)))
    return shared, weights


def svd_compress_lora_pair(
    lora_a: np.ndarray,
    lora_b: np.ndarray,
    target_rank: int,
    alpha: float,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """Compress (A [r, K], B [N, r]) -> (A' [r', K], B' [N, r']) via exact low-rank SVD of B @ A.
    Uses thin QR factorization so we never form the dense [N, K] matrix:
      B = Q_b R_b,  A^T = Q_a R_a  =>  B A = Q_b (R_b R_a^T) Q_a^T.
    Preserves scaling factor (alpha / r) by absorbing sqrt(r'/r) or returning new_alpha = alpha * r'/r.
    """
    A = np.asarray(lora_a, dtype=np.float32)
    B = np.asarray(lora_b, dtype=np.float32)
    r_old, _ = A.shape
    if target_rank >= r_old:
        return A.copy(), B.copy(), alpha

    Qb, Rb = np.linalg.qr(B, mode="reduced")  # Qb [N, r], Rb [r, r]
    Qa, Ra = np.linalg.qr(A.T, mode="reduced")  # Qa [K, r], Ra [r, r]
    M = Rb @ Ra.T  # [r, r]
    U, S, Vt = np.linalg.svd(M, full_matrices=False)
    U_r = U[:, :target_rank]
    S_r = S[:target_rank]
    Vt_r = Vt[:target_rank, :]
    sqrt_s = np.sqrt(np.maximum(S_r, 0.0))

    B_new = (Qb @ U_r) * sqrt_s[None, :]  # [N, r']
    A_new = sqrt_s[:, None] * (Vt_r @ Qa.T)  # [r', K]
    # Keep effective scale (alpha / r_old) == (new_alpha / target_rank):
    new_alpha = alpha * (float(target_rank) / float(r_old))
    return A_new.astype(np.float32), B_new.astype(np.float32), new_alpha


def write_peft_solospec_adapter(
    out_dir: Path,
    tensors_f32: Dict[str, np.ndarray],
    rank: int,
    lora_alpha: float,
    block_size: int = 16,
    tree_nodes: int = 16,
    carry_top_k: int = 10,
    draft_experts: int = 8,
    mask_token_id: int = 248077,
    zero_draft_ple: bool = True,
) -> None:
    """Write PEFT `adapter_model.safetensors` (BF16) + `adapter_config.json` + `solospec_config.json`
    readable directly by `stator::qwen4::Qwen4SoloSpecAdapter::load`.
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    header: Dict[str, dict] = {"__metadata__": {"format": "stator_solospec_v1"}}
    payload_chunks: List[bytes] = []
    offset = 0
    for name in sorted(tensors_f32.keys()):
        arr = np.ascontiguousarray(tensors_f32[name], dtype=np.float32)
        # IEEE RNE FP32 -> BF16
        u32 = arr.view(np.uint32)
        rounding = 0x7FFF + ((u32 >> 16) & 1)
        bf16 = ((u32 + rounding) >> 16).astype(np.uint16)
        raw = bf16.tobytes()
        header[name] = {
            "dtype": "BF16",
            "shape": list(arr.shape),
            "data_offsets": [offset, offset + len(raw)],
        }
        payload_chunks.append(raw)
        offset += len(raw)

    hdr_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    with (out_dir / "adapter_model.safetensors").open("wb") as f:
        f.write(len(hdr_bytes).to_bytes(8, "little"))
        f.write(hdr_bytes)
        for chunk in payload_chunks:
            f.write(chunk)

    adapter_cfg = {
        "peft_type": "LORA",
        "r": int(rank),
        "lora_alpha": float(lora_alpha),
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv", "in_proj_z", "out_proj"],
    }
    (out_dir / "adapter_config.json").write_text(json.dumps(adapter_cfg, indent=2) + "\n", encoding="utf-8")

    solospec_cfg = {
        "block_size": int(block_size),
        "tree_nodes": int(tree_nodes),
        "carry_top_k": int(carry_top_k),
        "draft_experts": int(draft_experts),
        "mask_token_id": int(mask_token_id),
        "zero_draft_ple": bool(zero_draft_ple),
        "one_pass": False,
    }
    (out_dir / "solospec_config.json").write_text(json.dumps(solospec_cfg, indent=2) + "\n", encoding="utf-8")
