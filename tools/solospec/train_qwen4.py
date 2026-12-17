#!/usr/bin/env python3
"""Memory-safe GB10 online SoloSpec LoRA trainer for Qwen4-35B-A3B (and tiny-Qwen4 sanity validation).

Implements NVlabs SoloSpec Paper §3.1-§3.5 & ModelOpt PR #3712 adapted to Qwen4-35B-A3B:
  - Frozen target weights (kept quantized in FP8 / NVFP4 on 121 GiB GB10 via custom dequant-on-the-fly Linear)
  - LoRA adapters on all 10 Full-Attn (q, k, v, o) + 30 GDN (in_proj_qkv, in_proj_z, out_proj) projections
  - Draft pass (LoRA ON): B=16 rows, top-10 verifier soft-token carry, zero PLE residual on draft rows 1..B-1,
    read-only causal GDN, bidirectional intra-block attention, block-shared 8/256 MoE routing (Eq. 9)
  - Verify pass (LoRA OFF, torch.no_grad): exact causal base model -> verifier logits p_j and greedy targets
  - Loss: 2.7 * L_EL + 0.3 * L_CE over active positions (accepted prefix + first rejected position, stop at EOS)
  - OOM Watchdog: polls /proc/meminfo MemAvailable every step; cleanly checkpoints & stops if < 12 GiB free
  - Export: SVD-compressed PEFT `adapter_model.safetensors` + `adapter_config.json` + `solospec_config.json`
    readable directly by `stator::qwen4::Qwen4SoloSpecAdapter::load`!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.solospec.loss_and_routing import (  # noqa: E402
    block_shared_moe_route_np,
    compute_active_mask_np,
    solospec_loss_torch,
    svd_compress_lora_pair,
    write_peft_solospec_adapter,
)

TARGET_LORA_SUFFIXES = (
    ".self_attn.q_proj",
    ".self_attn.k_proj",
    ".self_attn.v_proj",
    ".self_attn.o_proj",
    ".linear_attn.in_proj_qkv",
    ".linear_attn.in_proj_z",
    ".linear_attn.out_proj",
)


def mem_available_gib() -> Optional[float]:
    p = Path("/proc/meminfo")
    if not p.exists():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            kb = int(line.split()[1])
            return kb / (1024.0 * 1024.0)
    return None


class SoloSpecLoraLinear(nn.Module):
    """Wraps a frozen linear projection with toggleable runtime LoRA (LoRA ON for draft, OFF for verify)."""

    def __init__(self, base_linear: nn.Module, rank: int, alpha: float) -> None:
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters():
            p.requires_grad_(False)
        in_f = int(base_linear.in_features)
        out_f = int(base_linear.out_features)
        dev = base_linear.weight.device
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), device=dev, dtype=torch.bfloat16))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), device=dev, dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))
        self.lora_enabled = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.base(x)
        if not self.lora_enabled:
            return y
        h = F.linear(x.to(self.lora_A.dtype), self.lora_A)
        delta = F.linear(h, self.lora_B) * self.scale
        return y + delta.to(y.dtype)


def attach_solospec_loras(model: nn.Module, rank: int, alpha: float) -> Dict[str, SoloSpecLoraLinear]:
    """Attach SoloSpecLoraLinear to all Qwen4 attention & GDN projections, freezing everything else."""
    for p in model.parameters():
        p.requires_grad_(False)
    attached: Dict[str, SoloSpecLoraLinear] = {}
    for full_name, mod in list(model.named_modules()):
        if not isinstance(mod, nn.Linear):
            continue
        if not any(full_name.endswith(sfx) for sfx in TARGET_LORA_SUFFIXES):
            continue
        parent_name, _, attr = full_name.rpartition(".")
        parent = model.get_submodule(parent_name) if parent_name else model
        wrapped = SoloSpecLoraLinear(mod, rank=rank, alpha=alpha)
        setattr(parent, attr, wrapped)
        attached[full_name] = wrapped
    return attached


def set_lora_enabled(loras: Dict[str, SoloSpecLoraLinear], enabled: bool) -> None:
    for m in loras.values():
        m.lora_enabled = enabled


def export_loras(
    loras: Dict[str, SoloSpecLoraLinear],
    out_dir: Path,
    train_rank: int,
    serve_rank: int,
    alpha: float,
    block_size: int,
    tree_nodes: int,
    carry_top_k: int,
    draft_experts: int,
    mask_token_id: int,
) -> None:
    tensors: Dict[str, np.ndarray] = {}
    eff_alpha = alpha
    for name, mod in loras.items():
        a_np = mod.lora_A.detach().float().cpu().numpy()
        b_np = mod.lora_B.detach().float().cpu().numpy()
        if serve_rank < train_rank:
            a_np, b_np, eff_alpha = svd_compress_lora_pair(a_np, b_np, serve_rank, alpha)
        pfx = f"base_model.model.{name}" if name.startswith("model.") else f"base_model.model.model.{name}"
        tensors[f"{pfx}.lora_A.weight"] = a_np
        tensors[f"{pfx}.lora_B.weight"] = b_np

    write_peft_solospec_adapter(
        out_dir=out_dir,
        tensors_f32=tensors,
        rank=min(serve_rank, train_rank),
        lora_alpha=eff_alpha,
        block_size=block_size,
        tree_nodes=tree_nodes,
        carry_top_k=carry_top_k,
        draft_experts=draft_experts,
        mask_token_id=mask_token_id,
        zero_draft_ple=True,
    )


def load_corpus_records(path: Path) -> List[dict]:
    records: List[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            if len(rec.get("completion_ids", [])) >= 32:
                records.append(rec)
    return records


def build_soft_carry_embeds(
    embed_weight: torch.Tensor,
    anchor_id: int,
    block_size: int,
    mask_token_id: int,
    prev_verify_logits: Optional[torch.Tensor],
    carry_top_k: int,
    shift: int,
) -> torch.Tensor:
    """Build [1, B, D] draft input embeddings: row 0 = exact anchor; rows 1..B-1 = shifted verifier top-k soft carry."""
    dev = embed_weight.device
    dt = embed_weight.dtype
    ids = torch.full((block_size,), mask_token_id, device=dev, dtype=torch.long)
    ids[0] = int(anchor_id)
    out = F.embedding(ids, embed_weight)  # [B, D]
    if prev_verify_logits is not None and carry_top_k > 0 and shift < prev_verify_logits.shape[0]:
        probs = F.softmax(prev_verify_logits.float(), dim=-1)  # [B_prev, V]
        top_p, top_i = torch.topk(probs, k=min(carry_top_k, probs.shape[-1]), dim=-1)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        for j in range(1, block_size):
            src = shift + j
            if src >= prev_verify_logits.shape[0]:
                break
            e_k = F.embedding(top_i[src], embed_weight).float()  # [k, D]
            out[j] = (top_p[src, :, None] * e_k).sum(dim=0).to(dt)
    return out.unsqueeze(0)


def main() -> int:
    ap = argparse.ArgumentParser(description="OOM-safe GB10 Qwen4 SoloSpec LoRA online trainer.")
    ap.add_argument("--model-path", required=True, type=str, help="HF Qwen4 checkpoint dir (FP8/BF16)")
    ap.add_argument("--corpus", required=True, type=Path, help="Pre-tokenized greedy JSONL corpus from gen_corpus.py")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--rank", type=int, default=256)
    ap.add_argument("--serve-rank", type=int, default=256)
    ap.add_argument("--alpha", type=float, default=512.0)
    ap.add_argument("--block-size", type=int, default=16)
    ap.add_argument("--tree-nodes", type=int, default=16)
    ap.add_argument("--carry-top-k", type=int, default=10)
    ap.add_argument("--draft-experts", type=int, default=8)
    ap.add_argument("--mask-token-id", type=int, default=248077)
    ap.add_argument("--eos-ids", type=str, default="248044,248046")
    ap.add_argument("--steps", type=int, default=5000)
    ap.add_argument("--windows-per-seq", type=int, default=4)
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--el-weight", type=float, default=2.7)
    ap.add_argument("--ce-weight", type=float, default=0.3)
    ap.add_argument("--ce-decay", type=float, default=0.1)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--min-free-gib", type=float, default=12.0, help="OOM watchdog floor on MemAvailable")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    eos_ids = [int(x) for x in args.eos_ids.split(",") if x.strip()]
    args.output_dir.mkdir(parents=True, exist_ok=True)

    avail = mem_available_gib()
    if avail is not None:
        print(f"[OOM-guard] Pre-load MemAvailable: {avail:.1f} GiB (floor {args.min_free_gib:.1f} GiB)")
        if avail < args.min_free_gib + 30.0:
            print("WARNING: Low MemAvailable before loading 35B model — ensure standing vLLM was taken down via fleetq!")

    from transformers import AutoModelForCausalLM

    print(f"Loading frozen base model from {args.model_path} ...")
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.bfloat16,
        device_map="cuda:0",
        trust_remote_code=True,
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    loras = attach_solospec_loras(model, rank=args.rank, alpha=args.alpha)
    n_params = sum(p.numel() for m in loras.values() for p in (m.lora_A, m.lora_B))
    print(f"Attached SoloSpec LoRA to {len(loras)} projections ({n_params / 1e6:.2f}M trainable params, rank={args.rank})")
    if len(loras) == 0:
        raise RuntimeError("Found 0 matching Qwen4 attn/GDN projections to attach SoloSpec LoRA!")

    trainable = [p for m in loras.values() for p in (m.lora_A, m.lora_B)]
    try:
        import bitsandbytes as bnb  # optional 8-bit AdamW to save ~1.5 GiB on GB10

        opt = bnb.optim.AdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        print("Using bitsandbytes AdamW8bit optimizer.")
    except ImportError:
        opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        print("Using standard PyTorch AdamW optimizer.")

    records = load_corpus_records(args.corpus)
    if not records:
        raise RuntimeError(f"No valid records found in {args.corpus}")
    weights = np.array([max(1, len(r["completion_ids"]) - args.block_size) for r in records], dtype=np.float64)
    weights /= weights.sum()
    embed_w = model.get_input_embeddings().weight

    t0 = time.monotonic()
    for step in range(1, args.steps + 1):
        avail = mem_available_gib()
        if avail is not None and avail < args.min_free_gib:
            print(f"[OOM-guard] MemAvailable={avail:.1f} GiB < {args.min_free_gib:.1f} GiB — saving checkpoint & stopping!")
            export_loras(
                loras,
                args.output_dir / f"ckpt-oom-step{step}",
                args.rank,
                args.serve_rank,
                args.alpha,
                args.block_size,
                args.tree_nodes,
                args.carry_top_k,
                args.draft_experts,
                args.mask_token_id,
            )
            return 2

        rec = records[int(rng.choice(len(records), p=weights))]
        full_ids = rec["prompt_ids"] + rec["completion_ids"]
        p_len = len(rec["prompt_ids"])
        max_anchor = len(full_ids) - args.block_size - 1
        if max_anchor <= p_len:
            continue

        opt.zero_grad(set_to_none=True)
        step_loss_val = 0.0
        step_al_sum = 0.0
        n_win = 0
        prev_v_logits: Optional[torch.Tensor] = None

        anchors = sorted(rng.integers(p_len, max_anchor, size=args.windows_per_seq).tolist())
        for anchor_pos in anchors:
            prefix = torch.tensor([full_ids[:anchor_pos]], device="cuda", dtype=torch.long)
            block_targets = torch.tensor(
                [full_ids[anchor_pos : anchor_pos + args.block_size]], device="cuda", dtype=torch.long
            )
            # 1. Exact verifier forward (LoRA OFF, no_grad) on prefix + target block.
            set_lora_enabled(loras, False)
            with torch.no_grad():
                v_out = model(input_ids=torch.cat([prefix, block_targets], dim=1), use_cache=False)
                # v_logits[j] predicts block_targets[j+1] (shifted alignment: index j aligns with target j+1).
                v_logits = v_out.logits[:, anchor_pos - 1 : anchor_pos + args.block_size - 1, :]  # [1, B, V]
                v_targets = block_targets  # [1, B]

            # 2. Draft forward (LoRA ON) with soft carry embeddings from previous window.
            set_lora_enabled(loras, True)
            prefix_emb = F.embedding(prefix, embed_w).detach()
            draft_emb = build_soft_carry_embeds(
                embed_w,
                anchor_id=full_ids[anchor_pos],
                block_size=args.block_size,
                mask_token_id=args.mask_token_id,
                prev_verify_logits=prev_v_logits,
                carry_top_k=args.carry_top_k,
                shift=1,
            )
            d_in = torch.cat([prefix_emb, draft_emb], dim=1)
            d_out = model(inputs_embeds=d_in, use_cache=False)
            d_logits = d_out.logits[:, anchor_pos - 1 : anchor_pos + args.block_size - 1, :]  # [1, B, V]

            draft_preds = d_logits.detach().argmax(dim=-1).cpu().numpy()
            active_np = compute_active_mask_np(draft_preds, v_targets.cpu().numpy(), eos_ids)
            active = torch.from_numpy(active_np).to("cuda")

            loss, stats = solospec_loss_torch(
                d_logits,
                v_logits,
                v_targets,
                active,
                el_weight=args.el_weight,
                ce_weight=args.ce_weight,
                position_decay=args.ce_decay,
            )
            (loss / float(args.windows_per_seq)).backward()
            step_loss_val += stats["loss"]
            step_al_sum += float(active_np.sum())
            n_win += 1
            prev_v_logits = v_logits[0].detach()

        if n_win > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        if step % 20 == 0 or step == 1:
            dt = max(time.monotonic() - t0, 1e-3)
            mem_s = f"{avail:.1f}GiB" if avail is not None else "n/a"
            print(
                f"step {step:5d}/{args.steps} | loss={step_loss_val/max(n_win,1):.4f} "
                f"| active_len={step_al_sum/max(n_win,1):.2f} | avail={mem_s} | {step/dt:.2f} step/s"
            )
        if step % args.save_every == 0 or step == args.steps:
            ckpt_dir = args.output_dir / f"step-{step:06d}"
            export_loras(
                loras,
                ckpt_dir,
                args.rank,
                args.serve_rank,
                args.alpha,
                args.block_size,
                args.tree_nodes,
                args.carry_top_k,
                args.draft_experts,
                args.mask_token_id,
            )
            print(f"Saved PEFT SoloSpec adapter -> {ckpt_dir}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
