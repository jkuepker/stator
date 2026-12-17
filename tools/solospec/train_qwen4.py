#!/usr/bin/env python3
"""Memory-safe GB10 online SoloSpec LoRA trainer for Qwen4-35B-A3B (and tiny-Qwen4 sanity tests).

Built directly on `tools/eval/qwen4_reference.py`'s contract-exact Qwen4 architecture (since Qwen4-35B-A3B-FP8
does not ship HF `modeling_qwen4_moe.py`), guaranteeing 100% architectural parity with `stator`'s C++/CUDA runtime:
  - Frozen base weights kept compact on GB10 (~22 GiB total on CUDA!):
      * 256 routed experts kept in native FP8 (`torch.float8_e4m3fn`) + block-128 FP32 scales on GPU (~15.5 GiB);
        only active experts (8 in draft, union in verify) are dequantized on the fly per layer.
      * Dense projections (HC, GDN, Full-Attn, shared expert, embed, lm_head) in BF16 on GPU (~4.5 GiB).
      * 19.074 GiB PLE n-gram table stays unwired mmap on disk, gathered on CPU per step (~32 KiB/step).
  - Trainable BF16 LoRA adapters on all 10 Full-Attn (q, k, v, o) + 30 GDN (in_proj_qkv, in_proj_z, out_proj)
    projections (130 pairs, 228.1M params at r=256).
  - Exact prefix state caching (`torch.no_grad` verifier pass caches prefix K/V, GDN S/conv, PLE ring at each anchor,
    then differentiable draft pass backpropagates ONLY through the B-token draft block with per-layer checkpointing!).
  - Exact SoloSpec draft physics matching `stator`:
      * Row 0 = exact anchor token with exact PLE; rows 1..B-1 = top-K verifier soft-token carry (or MASK) + zero PLE
      * Bidirectional intra-block attention on full-attention layers (prefix causal + B x B unmasked block)
      * Read-only causal GDN recurrence starting from committed prefix state
      * Block-shared MoE routing (Paper App. A.3, Eq. 9) selecting K_e = 8 shared experts per layer
  - Loss: 2.7 * L_EL + 0.3 * L_CE(decay=0.1) over active positions (accepted prefix + first mismatch, stop at EOS).
  - OOM Watchdog: polls /proc/meminfo MemAvailable every step; cleanly checkpoints & exits if < --min-free-gib.
  - Export: SVD-compressed PEFT `adapter_model.safetensors` + `adapter_config.json` + `solospec_config.json`
    readable directly by `stator::qwen4::Qwen4SoloSpecAdapter::load`.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as grad_checkpoint

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools.eval import qwen4_reference as qref  # noqa: E402
from tools.packers.qwen4 import ple_pack  # noqa: E402
from tools.packers.qwen4.pack_qwen4 import LM  # noqa: E402
from tools.solospec.loss_and_routing import (  # noqa: E402
    block_shared_moe_route_np,
    compute_active_mask_np,
    solospec_loss_torch,
    svd_compress_lora_pair,
    write_peft_solospec_adapter,
)

FP8_BLOCK = 128


def mem_available_gib() -> Optional[float]:
    p = Path("/proc/meminfo")
    if not p.exists():
        return None
    for line in p.read_text(encoding="utf-8").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / (1024.0 * 1024.0)
    return None


def _dequant_fp8_block128_gpu(w_fp8: torch.Tensor, scale_inv: torch.Tensor) -> torch.Tensor:
    """Dequantize a single [N, K] FP8-E4M3 tensor with [ceil(N/128), ceil(K/128)] FP32 block scales on GPU -> BF16."""
    N, K = w_fp8.shape
    wf = w_fp8.to(torch.float32)
    s = scale_inv.repeat_interleave(FP8_BLOCK, dim=0)[:N, :].repeat_interleave(FP8_BLOCK, dim=1)[:, :K]
    return (wf * s).to(torch.bfloat16)


def _rms_norm_1pw(x: torch.Tensor, w: torch.Tensor, eps: float, group: Optional[int] = None) -> torch.Tensor:
    shp = x.shape
    C = shp[-1]
    xf = x.float()
    if group is not None and group != C:
        xs = xf.reshape(*shp[:-1], C // group, group)
        y = (xs * torch.rsqrt(xs.pow(2).mean(-1, keepdim=True) + eps)).reshape(shp)
    else:
        y = xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + eps)
    return (y * (1.0 + w.float())).to(torch.bfloat16)


def _rms_norm_gated(o: torch.Tensor, z: torch.Tensor, w: torch.Tensor, eps: float) -> torch.Tensor:
    of = o.float()
    n = (of * torch.rsqrt(of.pow(2).mean(-1, keepdim=True) + eps)).to(torch.bfloat16).float()
    m = (w.float() * n).to(torch.bfloat16).float()
    return (m * torch.sigmoid(z.float())).to(torch.bfloat16)


def _l2norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(-1, keepdim=True) + eps)


def _rope_cos_sin(positions: torch.Tensor, rot: int, theta: float, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
    inv_freq = 1.0 / (theta ** (torch.arange(0, rot, 2, device=device, dtype=torch.float32) / rot))
    freqs = positions.to(device=device, dtype=torch.float32)[:, None] * inv_freq[None, :]
    emb = torch.cat([freqs, freqs], dim=-1)
    return emb.cos().to(torch.bfloat16), emb.sin().to(torch.bfloat16)


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    rot = cos.shape[-1]
    xr, xp = x[..., :rot].float(), x[..., rot:]
    c, s = cos[:, None, :].float(), sin[:, None, :].float()
    half = rot // 2
    rh = torch.cat([-xr[..., half:], xr[..., :half]], dim=-1)
    out_r = (xr * c + rh * s).to(torch.bfloat16)
    return torch.cat([out_r, xp.to(torch.bfloat16)], dim=-1)


def _gdn_recurrent_gpu(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    state: Optional[torch.Tensor] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Differentiable FP32 GDN recurrence matching `qwen4_reference.gdn_recurrent` on CUDA.
    q, k: [T, Hv, dk], v: [T, Hv, dv], g, beta: [T, Hv], state: [Hv, dk, dv] or None.
    """
    T, H, dk = k.shape
    dv = v.shape[-1]
    S = torch.zeros((H, dk, dv), device=q.device, dtype=torch.float32) if state is None else state.to(torch.float32)
    qf, kf, vf = q.float(), k.float(), v.float()
    gf, bf = g.float(), beta.float()
    outs: List[torch.Tensor] = []
    for t in range(T):
        S = S * torch.exp(gf[t])[:, None, None]
        kv_mem = (S * kf[t][:, :, None]).sum(dim=1)  # [H, dv]
        delta = (vf[t] - kv_mem) * bf[t][:, None]
        S = S + kf[t][:, :, None] * delta[:, None, :]
        o_t = (S * qf[t][:, :, None]).sum(dim=1)  # [H, dv]
        outs.append(o_t.to(torch.bfloat16))
    return torch.stack(outs, dim=0), S


@dataclass
class PrefixCache:
    """Cached prefix state at `anchor_pos` (read-only during draft pass)."""

    k_prefix: Dict[int, torch.Tensor]  # layer_idx -> [P_c, Hkv, hd] BF16
    v_prefix: Dict[int, torch.Tensor]  # layer_idx -> [P_c, Hkv, hd] BF16
    gdn_state: Dict[int, torch.Tensor]  # layer_idx -> [Hv, dk, dv] FP32
    gdn_conv: Dict[int, torch.Tensor]  # layer_idx -> [K-1, C] BF16
    ple_ring: Optional[torch.Tensor]  # [lag_max, hc*D] BF16
    ple_ctx: Tuple[int, int]  # (ids[P_c-2], ids[P_c-1])


class SoloSpecLoraPair(nn.Module):
    def __init__(self, in_f: int, out_f: int, rank: int, alpha: float, device: torch.device) -> None:
        super().__init__()
        self.rank = int(rank)
        self.alpha = float(alpha)
        self.scale = self.alpha / float(self.rank)
        self.lora_A = nn.Parameter(torch.empty((self.rank, in_f), device=device, dtype=torch.bfloat16))
        self.lora_B = nn.Parameter(torch.zeros((out_f, self.rank), device=device, dtype=torch.bfloat16))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5.0))

    def delta(self, x: torch.Tensor) -> torch.Tensor:
        h = F.linear(x.to(torch.bfloat16), self.lora_A)
        return (F.linear(h, self.lora_B).float() * self.scale).to(torch.bfloat16)


class SoloSpecQwen4GPU(nn.Module):
    """Compact FP8+BF16 GPU wrapper over Qwen4 checkpoint + 130 SoloSpec LoRA adapters."""

    def __init__(
        self,
        model_path: str,
        rank: int,
        alpha: float,
        device: torch.device,
        strict_35b: Optional[bool] = None,
    ) -> None:
        super().__init__()
        self.device = device
        mp = Path(model_path)
        if mp.is_file():
            self.ws = qref.BundleWeights(mp)
            raw_cfg = self.ws.config
        else:
            self.ws = qref.SafetensorsWeights(mp)
            raw_cfg = self.ws.ck.config
        self.cfg = qref.parse_config(raw_cfg, strict_35b=strict_35b)
        self.rank = int(rank)
        self.alpha = float(alpha)

        # PLE stays unwired on disk; verify scale & buffers once.
        self.ple_scale = 0.0
        if self.cfg.ple is not None:
            lp = self.cfg.ple.layer_prefix()
            bufs = [self.ws.get(lp + s).astype(np.int64) for s in ple_pack.PLE_BUFFER_SUFFIXES]
            ple_pack.assert_ple_buffers(self.cfg.ple, *bufs)
            self.ple_scale = self.ws.ple_scale(lp)

        # Load frozen weights compactly: dense -> BF16 on GPU, routed experts -> FP8 + block scales on GPU.
        self.dense: Dict[str, torch.Tensor] = {}
        self.exp_w: Dict[str, torch.Tensor] = {}  # FP8-E4M3 or BF16 (tiny fixture)
        self.exp_s: Dict[str, Optional[torch.Tensor]] = {}
        self._load_weights()

        # Attach 130 trainable SoloSpec LoRA pairs (matching Qwen4SoloSpecAdapter::load names bit-for-bit!).
        self.loras = nn.ModuleDict()
        c = self.cfg
        D = c.hidden_size
        C = (2 * c.lin_k_heads + c.lin_v_heads) * c.lin_k_dim
        for li, lt in enumerate(c.layer_types):
            if lt in ("full_attention", "indexed_attention"):
                specs = [
                    (f"layers.{li}.self_attn.q_proj", D, 2 * c.num_heads * c.head_dim),
                    (f"layers.{li}.self_attn.k_proj", D, c.num_kv_heads * c.head_dim),
                    (f"layers.{li}.self_attn.v_proj", D, c.num_kv_heads * c.head_dim),
                    (f"layers.{li}.self_attn.o_proj", c.num_heads * c.head_dim, D),
                ]
            else:
                specs = [
                    (f"layers.{li}.linear_attn.in_proj_qkv", D, C),
                    (f"layers.{li}.linear_attn.in_proj_z", D, c.lin_v_heads * c.lin_v_dim),
                    (f"layers.{li}.linear_attn.out_proj", c.lin_v_heads * c.lin_v_dim, D),
                ]
            for name, k_in, n_out in specs:
                # ModuleDict keys cannot contain '.', use '__' internally and restore '.' on export.
                self.loras[name.replace(".", "__")] = SoloSpecLoraPair(k_in, n_out, rank, alpha, device)

    def _to_bf16(self, name: str) -> torch.Tensor:
        dt, shp, raw = self.ws._raw(name)
        scale_name = name[: -len(".weight")] + ".weight_scale_inv" if name.endswith(".weight") else ""
        if dt == "F8_E4M3" and scale_name and self.ws.has(scale_name):
            arr = self.ws.expert(name)
        else:
            arr = qref._decode(dt, shp, raw)
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=self.device, dtype=torch.bfloat16)

    def _to_f32(self, name: str) -> torch.Tensor:
        dt, shp, raw = self.ws._raw(name)
        arr = qref._decode(dt, shp, raw)
        return torch.from_numpy(np.ascontiguousarray(arr)).to(device=self.device, dtype=torch.float32)

    def _load_dense(self, name: str, fp32: bool = False) -> None:
        self.dense[name] = self._to_f32(name) if fp32 else self._to_bf16(name)

    def _load_expert(self, name: str) -> None:
        if isinstance(self.ws, qref.BundleWeights):
            d = self.ws.descs[name]
            base = self.ws._slab(d)
            if d.quant_kind == qref.df.QuantKind.FP8_BLOCK128:
                N, K = d.shape
                w_raw = self.ws.mm[base + d.data_offset : base + d.data_offset + d.byte_length]
                s_raw = self.ws.mm[base + d.aux_offset : base + d.aux_offset + d.aux_bytes]
                w_u8 = torch.from_numpy(np.array(w_raw, copy=True).reshape((N, K))).to(self.device)
                s_shp = (-(-N // FP8_BLOCK), -(-K // FP8_BLOCK))
                s_f32 = qref._decode("F32", s_shp, s_raw)
                self.exp_w[name] = w_u8.view(torch.float8_e4m3fn)
                self.exp_s[name] = torch.from_numpy(np.array(s_f32, copy=True)).to(device=self.device, dtype=torch.float32)
            else:
                self.exp_w[name] = self._to_bf16(name)
                self.exp_s[name] = None
            return
        dt, shp, raw = self.ws._raw(name)
        scale_name = name[: -len(".weight")] + ".weight_scale_inv"
        if dt == "F8_E4M3" and self.ws.has(scale_name):
            w_u8 = torch.from_numpy(np.array(raw, copy=True).reshape(shp)).to(self.device)
            self.exp_w[name] = w_u8.view(torch.float8_e4m3fn)
            self.exp_s[name] = self._to_f32(scale_name)
        else:
            self.exp_w[name] = self._to_bf16(name)
            self.exp_s[name] = None

    def _load_weights(self) -> None:
        c = self.cfg
        self._load_dense(LM + "embed_tokens.weight")
        if self.ws.has("lm_head.weight"):
            self._load_dense("lm_head.weight")
        else:
            self.dense["lm_head.weight"] = self.dense[LM + "embed_tokens.weight"]
        for sfx in ("hc_norm.weight", "input_mix_weight_down.weight", "input_mix_weight_up.weight"):
            self._load_dense(LM + "hyper_connection_mixer." + sfx)

        if c.ple is not None:
            p = c.ple.layer_prefix() + "ple."
            for sfx in (
                "key_proj.weight",
                "value_proj.weight",
                "norm_key.weight",
                "norm_query.weight",
                "norm_conv.weight",
                "conv1d.weight",
            ):
                self._load_dense(p + sfx)

        for li, lt in enumerate(c.layer_types):
            lp = f"{LM}layers.{li}."
            for hc in ("attn_hyper_connection.", "mlp_hyper_connection."):
                for sfx in (
                    "hc_norm.weight",
                    "input_mix_weight_down.weight",
                    "input_mix_weight_up.weight",
                    "block_inject_weight.weight",
                ):
                    self._load_dense(lp + hc + sfx)
            if lt in ("full_attention", "indexed_attention"):
                ap = lp + "self_attn."
                for sfx in ("q_proj.weight", "k_proj.weight", "v_proj.weight", "o_proj.weight", "q_norm.weight", "k_norm.weight"):
                    self._load_dense(ap + sfx)
            else:
                gp = lp + "linear_attn."
                for sfx in (
                    "in_proj_qkv.weight",
                    "in_proj_z.weight",
                    "in_proj_b.weight",
                    "in_proj_a.weight",
                    "conv1d.weight",
                    "norm.weight",
                    "out_proj.weight",
                ):
                    self._load_dense(gp + sfx)
                self._load_dense(gp + "A_log", fp32=True)
                self._load_dense(gp + "dt_bias", fp32=True)
            mp = lp + "mlp."
            for sfx in (
                "gate.weight",
                "shared_expert.gate_proj.weight",
                "shared_expert.up_proj.weight",
                "shared_expert.down_proj.weight",
                "shared_expert_gate.weight",
            ):
                self._load_dense(mp + sfx)
            for e in range(c.num_experts):
                ep = f"{mp}experts.{e}."
                self._load_expert(ep + "gate_proj.weight")
                self._load_expert(ep + "up_proj.weight")
                self._load_expert(ep + "down_proj.weight")

        # Drop non-PLE safetensors mmaps / advise kernel to evict wired bundle slab from page cache (GB10 OOM safety).
        if isinstance(self.ws, qref.SafetensorsWeights):
            ple_paths = set()
            if c.ple is not None:
                for nm in self.ws._shards.get(c.ple.layer_prefix() + "ple.ple_embedding.ngram_embedding", []):
                    ple_paths.add(self.ws.t[nm].path)
            for p in list(self.ws._mm.keys()):
                if p not in ple_paths:
                    del self.ws._mm[p]
        elif isinstance(self.ws, qref.BundleWeights) and hasattr(os, "posix_fadvise"):
            try:
                wired_end = int(self.ws.header.unwired_data_offset or self.ws.mm.size)
                with open(self.ws.path, "rb") as f:
                    os.posix_fadvise(f.fileno(), 0, wired_end, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass

    def _expert_bf16(self, name: str) -> torch.Tensor:
        w = self.exp_w[name]
        s = self.exp_s[name]
        if s is None:
            return w
        return _dequant_fp8_block128_gpu(w, s)

    def _lora(self, short_name: str) -> SoloSpecLoraPair:
        return self.loras[short_name.replace(".", "__")]  # type: ignore[return-value]

    def _hc_read(self, X: torch.Tensor, prefix: str, inject: bool = True) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        c = self.cfg
        T, hc, D = X.shape
        N = _rms_norm_1pw(X.reshape(T, hc * D), self.dense[prefix + "hc_norm.weight"], c.eps, group=D)
        d = F.linear(N, self.dense[prefix + "input_mix_weight_down.weight"])
        a = F.silu((d.float() / hc).to(torch.bfloat16))
        u = F.linear(a, self.dense[prefix + "input_mix_weight_up.weight"])
        M = torch.sigmoid(u.float()).to(torch.bfloat16)
        P = (M * N).reshape(T, hc, D)
        x_in = (P.float().sum(dim=1) / hc).to(torch.bfloat16)
        inj = None
        if inject:
            r = (F.linear(N, self.dense[prefix + "block_inject_weight.weight"]).float() / hc).to(torch.bfloat16)
            inj = (2.0 * torch.sigmoid(r.float())).to(torch.bfloat16)
        return x_in, inj

    @staticmethod
    def _hc_write(X: torch.Tensor, y: torch.Tensor, inj: torch.Tensor) -> torch.Tensor:
        return (X.float() + (y[:, None, :].float() * inj[:, :, None].float()).to(torch.bfloat16).float()).to(torch.bfloat16)

    def _ple_gather_gpu(self, ids: Sequence[int], ctx: Optional[Sequence[int]] = None) -> torch.Tensor:
        g = self.cfg.ple
        assert g is not None
        rows = ple_pack.ple_row_ids(ids, g, ctx)
        codes = self.ws.ple_rows(g.layer_prefix(), rows)
        prod = torch.from_numpy(np.ascontiguousarray(codes)).to(device=self.device, dtype=torch.float32) * self.ple_scale
        return prod.to(torch.bfloat16).reshape(len(ids), g.embed_dim)

    def _ple_apply(
        self,
        X: torch.Tensor,
        ids: Sequence[int],
        ctx: Optional[Sequence[int]],
        ring_in: Optional[torch.Tensor],
        zero_tail_rows: bool = False,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        c = self.cfg
        g = c.ple
        assert g is not None
        T, hc, D = X.shape
        p = g.layer_prefix() + "ple."
        wc = self.dense[p + "conv1d.weight"][:, 0, :]  # [W, Kc]
        Kc = wc.shape[1]
        dil = g.ngram_size
        lag_max = (Kc - 1) * dil

        if zero_tail_rows:
            # Draft pass: exact PLE on row 0 ONLY (using ring_in read-only); rows 1..T-1 receive zero PLE delta!
            E0 = self._ple_gather_gpu([ids[0]], ctx=ctx)  # [1, Pd]
            X0 = X[:1]
            Kp = F.linear(E0, self.dense[p + "key_proj.weight"])
            Kn = _rms_norm_1pw(Kp, self.dense[p + "norm_key.weight"], c.eps, group=D).reshape(1, hc, D)
            v = F.linear(E0, self.dense[p + "value_proj.weight"])
            Q = _rms_norm_1pw(X0.reshape(1, hc * D), self.dense[p + "norm_query.weight"], c.eps, group=D).reshape(1, hc, D)
            gs = ((Kn.float() * Q.float()).sum(-1) / math.sqrt(D)).to(torch.bfloat16).float()
            gh = torch.sign(gs) * torch.sqrt(torch.clamp(gs.abs(), min=1e-6))
            G0 = (torch.sigmoid(gh)[..., None] * v[:, None, :].float()).to(torch.bfloat16).reshape(1, hc * D)
            Gn0 = _rms_norm_1pw(G0, self.dense[p + "norm_conv.weight"], c.eps, group=D)
            r_in = torch.zeros((lag_max, hc * D), device=self.device, dtype=torch.bfloat16) if ring_in is None else ring_in
            pad = torch.cat([r_in, Gn0], dim=0)
            acc = torch.zeros_like(Gn0, dtype=torch.float32)
            for j in range(Kc):
                lag = (Kc - 1 - j) * dil
                acc = acc + wc[:, j].float()[None, :] * pad[lag_max - lag : lag_max - lag + 1].float()
            C0 = F.silu(acc).to(torch.bfloat16)
            out0 = (G0.float() + C0.float()).to(torch.bfloat16).reshape(1, hc, D)
            X_new = torch.cat([(X0.float() + out0.float()).to(torch.bfloat16), X[1:]], dim=0)
            return X_new, ring_in

        E = self._ple_gather_gpu(ids, ctx=ctx)
        Kp = F.linear(E, self.dense[p + "key_proj.weight"])
        Kn = _rms_norm_1pw(Kp, self.dense[p + "norm_key.weight"], c.eps, group=D).reshape(T, hc, D)
        v = F.linear(E, self.dense[p + "value_proj.weight"])
        Q = _rms_norm_1pw(X.reshape(T, hc * D), self.dense[p + "norm_query.weight"], c.eps, group=D).reshape(T, hc, D)
        gs = ((Kn.float() * Q.float()).sum(-1) / math.sqrt(D)).to(torch.bfloat16).float()
        gh = torch.sign(gs) * torch.sqrt(torch.clamp(gs.abs(), min=1e-6))
        G = (torch.sigmoid(gh)[..., None] * v[:, None, :].float()).to(torch.bfloat16).reshape(T, hc * D)
        Gn = _rms_norm_1pw(G, self.dense[p + "norm_conv.weight"], c.eps, group=D)
        r_in = torch.zeros((lag_max, hc * D), device=self.device, dtype=torch.bfloat16) if ring_in is None else ring_in
        pad = torch.cat([r_in, Gn], dim=0)
        acc = torch.zeros_like(Gn, dtype=torch.float32)
        for j in range(Kc):
            lag = (Kc - 1 - j) * dil
            acc = acc + wc[:, j].float()[None, :] * pad[lag_max - lag : lag_max - lag + T].float()
        C_out = F.silu(acc).to(torch.bfloat16)
        out = (G.float() + C_out.float()).to(torch.bfloat16).reshape(T, hc, D)
        ring_out = pad[-lag_max:].detach()
        return (X.float() + out.float()).to(torch.bfloat16), ring_out

    def _moe_forward(self, x: torch.Tensor, mp: str, block_shared_k: Optional[int]) -> torch.Tensor:
        c = self.cfg
        logits = F.linear(x, self.dense[mp + "gate.weight"])
        probs = torch.softmax(logits.float(), dim=-1)

        if block_shared_k is not None:
            # Draft pass: exact Paper Eq. 9 block-shared routing (shared K_e experts across all B rows).
            shared_np, w_np = block_shared_moe_route_np(probs.detach().cpu().numpy(), k_e=block_shared_k, eta=0.8)
            w_t = torch.from_numpy(w_np).to(device=self.device, dtype=torch.float32)  # [B, k_e]
            acc = torch.zeros(x.shape, device=self.device, dtype=torch.float32)
            for slot_i, e in enumerate(shared_np.tolist()):
                ep = f"{mp}experts.{e}."
                gp = F.linear(x, self._expert_bf16(ep + "gate_proj.weight"))
                up = F.linear(x, self._expert_bf16(ep + "up_proj.weight"))
                h = (F.silu(gp.float()).to(torch.bfloat16) * up).to(torch.bfloat16)
                d = F.linear(h, self._expert_bf16(ep + "down_proj.weight"))
                acc = acc + d.float() * w_t[:, slot_i : slot_i + 1]
        else:
            topv, order = torch.topk(probs, k=c.top_k, dim=-1)
            w = (topv / topv.sum(dim=-1, keepdim=True)) if c.norm_topk_prob else topv
            acc = torch.zeros(x.shape, device=self.device, dtype=torch.float32)
            for e in order.unique().tolist():
                rows, slot = (order == e).nonzero(as_tuple=True)
                xe = x[rows]
                ep = f"{mp}experts.{e}."
                gp = F.linear(xe, self._expert_bf16(ep + "gate_proj.weight"))
                up = F.linear(xe, self._expert_bf16(ep + "up_proj.weight"))
                h = (F.silu(gp.float()).to(torch.bfloat16) * up).to(torch.bfloat16)
                d = F.linear(h, self._expert_bf16(ep + "down_proj.weight"))
                acc.index_add_(0, rows, d.float() * w[rows, slot].unsqueeze(-1))

        sg = F.linear(x, self.dense[mp + "shared_expert.gate_proj.weight"])
        su = F.linear(x, self.dense[mp + "shared_expert.up_proj.weight"])
        sh = (F.silu(sg.float()).to(torch.bfloat16) * su).to(torch.bfloat16)
        s = F.linear(sh, self.dense[mp + "shared_expert.down_proj.weight"])
        sig = torch.sigmoid(F.linear(x, self.dense[mp + "shared_expert_gate.weight"]).float())
        return (acc + sig * s.float()).to(torch.bfloat16)

    @torch.no_grad()
    def run_prefix_and_verify(
        self,
        prefix_ids: Sequence[int],
        block_ids: Sequence[int],
    ) -> Tuple[PrefixCache, torch.Tensor]:
        """Exact causal base forward (LoRA OFF): caches prefix states at `len(prefix_ids)` and returns
        verifier logits `[len(block_ids), V]` (FP32) for `block_ids`."""
        c = self.cfg
        P = len(prefix_ids)
        B = len(block_ids)
        full_ids = list(prefix_ids) + list(block_ids)
        T = P + B
        pos = torch.arange(T, device=self.device, dtype=torch.long)
        cos, sin = _rope_cos_sin(pos, c.rotary_dim, c.rope_theta, self.device)

        emb = F.embedding(torch.tensor(full_ids, device=self.device, dtype=torch.long), self.dense[LM + "embed_tokens.weight"])
        X = emb[:, None, :].repeat(1, c.hc_count, 1)

        k_pref: Dict[int, torch.Tensor] = {}
        v_pref: Dict[int, torch.Tensor] = {}
        gdn_s: Dict[int, torch.Tensor] = {}
        gdn_c: Dict[int, torch.Tensor] = {}
        ple_ring: Optional[torch.Tensor] = None
        ple_layer = c.ple.ple_layer_id if c.ple is not None else -1

        for li, lt in enumerate(c.layer_types):
            lp = f"{LM}layers.{li}."
            if li == ple_layer:
                # Run prefix PLE first to capture exact prefix ring, then block PLE from prefix ring!
                X_p, ple_ring = self._ple_apply(X[:P], prefix_ids, ctx=None, ring_in=None, zero_tail_rows=False)
                p_ctx = (
                    prefix_ids[-2] if P >= 2 else c.eos_id,
                    prefix_ids[-1] if P >= 1 else c.eos_id,
                )
                X_b, _ = self._ple_apply(X[P:], block_ids, ctx=p_ctx, ring_in=ple_ring, zero_tail_rows=False)
                X = torch.cat([X_p, X_b], dim=0)

            x_in, inj = self._hc_read(X, lp + "attn_hyper_connection.", inject=True)
            assert inj is not None
            if lt in ("full_attention", "indexed_attention"):
                ap = lp + "self_attn."
                Hq, Hkv, hd = c.num_heads, c.num_kv_heads, c.head_dim
                QG = F.linear(x_in, self.dense[ap + "q_proj.weight"]).reshape(T, Hq, 2 * hd)
                q, gate = QG[..., :hd], QG[..., hd:]
                k = F.linear(x_in, self.dense[ap + "k_proj.weight"]).reshape(T, Hkv, hd)
                v = F.linear(x_in, self.dense[ap + "v_proj.weight"]).reshape(T, Hkv, hd)
                q = _apply_rope(_rms_norm_1pw(q, self.dense[ap + "q_norm.weight"], c.eps), cos, sin)
                k = _apply_rope(_rms_norm_1pw(k, self.dense[ap + "k_norm.weight"], c.eps), cos, sin)
                k_pref[li] = k[:P].detach()
                v_pref[li] = v[:P].detach()

                grp = Hq // Hkv
                kx = k.repeat_interleave(grp, dim=1)
                vx = v.repeat_interleave(grp, dim=1)
                # Causal SDPA ([1, Hq, T, hd])
                o = F.scaled_dot_product_attention(
                    q.transpose(0, 1).unsqueeze(0),
                    kx.transpose(0, 1).unsqueeze(0),
                    vx.transpose(0, 1).unsqueeze(0),
                    is_causal=True,
                ).squeeze(0).transpose(0, 1)
                a = (o.float() * torch.sigmoid(gate.float())).to(torch.bfloat16)
                y = F.linear(a.reshape(T, Hq * hd), self.dense[ap + "o_proj.weight"])
            else:
                gp = lp + "linear_attn."
                Hk, Hv, dk, dv, K = c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim, c.conv_kernel
                mixed = F.linear(x_in, self.dense[gp + "in_proj_qkv.weight"])
                z = F.linear(x_in, self.dense[gp + "in_proj_z.weight"]).reshape(T, Hv, dv)
                b = F.linear(x_in, self.dense[gp + "in_proj_b.weight"])
                a = F.linear(x_in, self.dense[gp + "in_proj_a.weight"])
                wc = self.dense[gp + "conv1d.weight"][:, 0, :]
                pad = torch.cat([torch.zeros((K - 1, mixed.shape[1]), device=self.device, dtype=torch.bfloat16), mixed], dim=0)
                gdn_c[li] = pad[P : P + K - 1].detach()  # last K-1 rows of prefix!
                acc = torch.zeros_like(mixed, dtype=torch.float32)
                for j in range(K):
                    acc = acc + wc[:, j].float()[None, :] * pad[j : j + T].float()
                conv = F.silu(acc).to(torch.bfloat16)
                q = _l2norm(conv[:, : Hk * dk].reshape(T, Hk, dk).float()).repeat_interleave(Hv // Hk, dim=1) * (dk ** -0.5)
                kk = _l2norm(conv[:, Hk * dk : 2 * Hk * dk].reshape(T, Hk, dk).float()).repeat_interleave(Hv // Hk, dim=1)
                vv = conv[:, 2 * Hk * dk :].reshape(T, Hv, dv)
                beta = torch.sigmoid(b.float())
                g_gate = -self.dense[gp + "A_log"].exp() * F.softplus(a.float() + self.dense[gp + "dt_bias"])
                o_p, S_p = _gdn_recurrent_gpu(q[:P], kk[:P], vv[:P], g_gate[:P], beta[:P], state=None)
                gdn_s[li] = S_p.detach()
                o_b, _ = _gdn_recurrent_gpu(q[P:], kk[P:], vv[P:], g_gate[P:], beta[P:], state=S_p)
                o = torch.cat([o_p, o_b], dim=0)
                yn = _rms_norm_gated(o, z, self.dense[gp + "norm.weight"], c.eps)
                y = F.linear(yn.reshape(T, Hv * dv), self.dense[gp + "out_proj.weight"])

            X = self._hc_write(X, y, inj)
            x_m, inj_m = self._hc_read(X, lp + "mlp_hyper_connection.", inject=True)
            assert inj_m is not None
            X = self._hc_write(X, self._moe_forward(x_m, lp + "mlp.", block_shared_k=None), inj_m)

        h_b, _ = self._hc_read(X[P:], LM + "hyper_connection_mixer.", inject=False)
        v_logits = F.linear(h_b.float(), self.dense["lm_head.weight"].float())  # [B, V] FP32
        ple_ctx = (prefix_ids[-2] if P >= 2 else c.eos_id, prefix_ids[-1] if P >= 1 else c.eos_id)
        return PrefixCache(k_pref, v_pref, gdn_s, gdn_c, ple_ring, ple_ctx), v_logits

    def _draft_layer_fn(
        self,
        li: int,
        X: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        anchor_id: int,
        cache: PrefixCache,
        draft_experts: int,
    ) -> torch.Tensor:
        c = self.cfg
        lt = c.layer_types[li]
        lp = f"{LM}layers.{li}."
        B = X.shape[0]
        ple_layer = c.ple.ple_layer_id if c.ple is not None else -1

        if li == ple_layer:
            X, _ = self._ple_apply(X, [anchor_id], ctx=cache.ple_ctx, ring_in=cache.ple_ring, zero_tail_rows=True)

        x_in, inj = self._hc_read(X, lp + "attn_hyper_connection.", inject=True)
        assert inj is not None
        if lt in ("full_attention", "indexed_attention"):
            ap = lp + "self_attn."
            Hq, Hkv, hd = c.num_heads, c.num_kv_heads, c.head_dim
            QG = (F.linear(x_in, self.dense[ap + "q_proj.weight"]) + self._lora(f"layers.{li}.self_attn.q_proj").delta(x_in)).reshape(B, Hq, 2 * hd)
            q, gate = QG[..., :hd], QG[..., hd:]
            k = (F.linear(x_in, self.dense[ap + "k_proj.weight"]) + self._lora(f"layers.{li}.self_attn.k_proj").delta(x_in)).reshape(B, Hkv, hd)
            v = (F.linear(x_in, self.dense[ap + "v_proj.weight"]) + self._lora(f"layers.{li}.self_attn.v_proj").delta(x_in)).reshape(B, Hkv, hd)
            q = _apply_rope(_rms_norm_1pw(q, self.dense[ap + "q_norm.weight"], c.eps), cos, sin)
            k = _apply_rope(_rms_norm_1pw(k, self.dense[ap + "k_norm.weight"], c.eps), cos, sin)
            # Bidirectional intra-block attention over [prefix, block]: every draft row attends ALL prefix + ALL B block rows!
            k_all = torch.cat([cache.k_prefix[li], k], dim=0)
            v_all = torch.cat([cache.v_prefix[li], v], dim=0)
            grp = Hq // Hkv
            kx = k_all.repeat_interleave(grp, dim=1)
            vx = v_all.repeat_interleave(grp, dim=1)
            o = F.scaled_dot_product_attention(
                q.transpose(0, 1).unsqueeze(0),
                kx.transpose(0, 1).unsqueeze(0),
                vx.transpose(0, 1).unsqueeze(0),
                is_causal=False,
            ).squeeze(0).transpose(0, 1)
            a = (o.float() * torch.sigmoid(gate.float())).to(torch.bfloat16).reshape(B, Hq * hd)
            y = F.linear(a, self.dense[ap + "o_proj.weight"]) + self._lora(f"layers.{li}.self_attn.o_proj").delta(a)
        else:
            gp = lp + "linear_attn."
            Hk, Hv, dk, dv, K = c.lin_k_heads, c.lin_v_heads, c.lin_k_dim, c.lin_v_dim, c.conv_kernel
            mixed = F.linear(x_in, self.dense[gp + "in_proj_qkv.weight"]) + self._lora(f"layers.{li}.linear_attn.in_proj_qkv").delta(x_in)
            z = (F.linear(x_in, self.dense[gp + "in_proj_z.weight"]) + self._lora(f"layers.{li}.linear_attn.in_proj_z").delta(x_in)).reshape(B, Hv, dv)
            b = F.linear(x_in, self.dense[gp + "in_proj_b.weight"])
            a = F.linear(x_in, self.dense[gp + "in_proj_a.weight"])
            wc = self.dense[gp + "conv1d.weight"][:, 0, :]
            pad = torch.cat([cache.gdn_conv[li], mixed], dim=0)
            acc = torch.zeros_like(mixed, dtype=torch.float32)
            for j in range(K):
                acc = acc + wc[:, j].float()[None, :] * pad[j : j + B].float()
            conv = F.silu(acc).to(torch.bfloat16)
            q = _l2norm(conv[:, : Hk * dk].reshape(B, Hk, dk).float()).repeat_interleave(Hv // Hk, dim=1) * (dk ** -0.5)
            kk = _l2norm(conv[:, Hk * dk : 2 * Hk * dk].reshape(B, Hk, dk).float()).repeat_interleave(Hv // Hk, dim=1)
            vv = conv[:, 2 * Hk * dk :].reshape(B, Hv, dv)
            beta = torch.sigmoid(b.float())
            g_gate = -self.dense[gp + "A_log"].exp() * F.softplus(a.float() + self.dense[gp + "dt_bias"])
            o, _ = _gdn_recurrent_gpu(q, kk, vv, g_gate, beta, state=cache.gdn_state[li])
            yn = _rms_norm_gated(o, z, self.dense[gp + "norm.weight"], c.eps).reshape(B, Hv * dv)
            y = F.linear(yn, self.dense[gp + "out_proj.weight"]) + self._lora(f"layers.{li}.linear_attn.out_proj").delta(yn)

        X = self._hc_write(X, y, inj)
        x_m, inj_m = self._hc_read(X, lp + "mlp_hyper_connection.", inject=True)
        assert inj_m is not None
        return self._hc_write(X, self._moe_forward(x_m, lp + "mlp.", block_shared_k=draft_experts), inj_m)

    def run_draft_block(
        self,
        draft_emb: torch.Tensor,
        anchor_id: int,
        pos0: int,
        cache: PrefixCache,
        draft_experts: int,
        use_checkpoint: bool = True,
    ) -> torch.Tensor:
        """Differentiable B-row SoloSpec draft pass (LoRA ON) -> draft logits `[B, V]` (FP32)."""
        c = self.cfg
        B = draft_emb.shape[0]
        pos = torch.arange(pos0, pos0 + B, device=self.device, dtype=torch.long)
        cos, sin = _rope_cos_sin(pos, c.rotary_dim, c.rope_theta, self.device)
        X = draft_emb[:, None, :].repeat(1, c.hc_count, 1)
        if use_checkpoint and not X.requires_grad:
            X = X.detach().requires_grad_(True)
        for li in range(c.num_layers):
            if use_checkpoint:
                X = grad_checkpoint(
                    lambda x_arg, idx=li: self._draft_layer_fn(idx, x_arg, cos, sin, anchor_id, cache, draft_experts),
                    X,
                    use_reentrant=False,
                )
            else:
                X = self._draft_layer_fn(li, X, cos, sin, anchor_id, cache, draft_experts)
        h, _ = self._hc_read(X, LM + "hyper_connection_mixer.", inject=False)
        return F.linear(h.float(), self.dense["lm_head.weight"].float())

    def export_peft(
        self,
        out_dir: Path,
        serve_rank: int,
        block_size: int,
        tree_nodes: int,
        carry_top_k: int,
        draft_experts: int,
        mask_token_id: int,
    ) -> None:
        tensors: Dict[str, np.ndarray] = {}
        eff_alpha = self.alpha
        for k, mod in self.loras.items():
            assert isinstance(mod, SoloSpecLoraPair)
            short_name = k.replace("__", ".")
            a_np = mod.lora_A.detach().float().cpu().numpy()
            b_np = mod.lora_B.detach().float().cpu().numpy()
            if serve_rank < self.rank:
                a_np, b_np, eff_alpha = svd_compress_lora_pair(a_np, b_np, serve_rank, self.alpha)
            pfx = f"base_model.model.model.{short_name}"
            tensors[f"{pfx}.lora_A.weight"] = a_np
            tensors[f"{pfx}.lora_B.weight"] = b_np
        write_peft_solospec_adapter(
            out_dir=out_dir,
            tensors_f32=tensors,
            rank=min(serve_rank, self.rank),
            lora_alpha=eff_alpha,
            block_size=block_size,
            tree_nodes=tree_nodes,
            carry_top_k=carry_top_k,
            draft_experts=draft_experts,
            mask_token_id=mask_token_id,
            zero_draft_ple=True,
        )


def build_soft_carry_embeds(
    embed_weight: torch.Tensor,
    anchor_id: int,
    block_size: int,
    mask_token_id: int,
    prev_verify_logits: Optional[torch.Tensor],
    carry_top_k: int,
    shift: int,
) -> torch.Tensor:
    """Build `[B, D]` BF16 draft input embeddings: row 0 = exact anchor; rows 1..B-1 = shifted verifier top-k carry."""
    dev = embed_weight.device
    ids = torch.full((block_size,), mask_token_id, device=dev, dtype=torch.long)
    ids[0] = int(anchor_id)
    out = F.embedding(ids, embed_weight)
    if prev_verify_logits is not None and carry_top_k > 0 and shift < prev_verify_logits.shape[0]:
        probs = F.softmax(prev_verify_logits.float(), dim=-1)
        top_p, top_i = torch.topk(probs, k=min(carry_top_k, probs.shape[-1]), dim=-1)
        top_p = top_p / top_p.sum(dim=-1, keepdim=True).clamp_min(1e-12)
        for j in range(1, block_size):
            src = shift + j - 1
            if src < 0 or src >= prev_verify_logits.shape[0]:
                break
            e_k = F.embedding(top_i[src], embed_weight).float()
            out[j] = (top_p[src, :, None] * e_k).sum(dim=0).to(torch.bfloat16)
    return out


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


def main() -> int:
    ap = argparse.ArgumentParser(description="OOM-safe GB10 Qwen4 SoloSpec LoRA online trainer (FP8 base + exact physics).")
    ap.add_argument("--model-path", required=True, type=str, help="HF Qwen4 checkpoint dir (e.g. /mnt/models/stator/Qwen4-35B-A3B-FP8)")
    ap.add_argument("--corpus", type=Path, default=None, help="Pre-tokenized greedy JSONL corpus from gen_corpus.py")
    ap.add_argument("--synthetic-corpus", action="store_true", help="Use deterministic synthetic token sequences (Stage 0 smoke test)")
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
    ap.add_argument("--max-prefix-len", type=int, default=512, help="Cap prefix length per window to bound memory & step time")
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
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    avail = mem_available_gib()
    if avail is not None:
        print(f"[OOM-guard] Pre-load MemAvailable: {avail:.1f} GiB (floor {args.min_free_gib:.1f} GiB)", flush=True)

    t_load = time.monotonic()
    model = SoloSpecQwen4GPU(args.model_path, rank=args.rank, alpha=args.alpha, device=device)
    n_params = sum(p.numel() for p in model.loras.parameters())
    avail_post = mem_available_gib()
    alloc_gib = torch.cuda.memory_allocated(device) / (1024.0 ** 3) if device.type == "cuda" else 0.0
    print(
        f"Loaded Qwen4 ({model.cfg.num_layers} layers, V={model.cfg.vocab_size}) in {time.monotonic() - t_load:.1f}s | "
        f"LoRA={len(model.loras)} pairs ({n_params / 1e6:.2f}M params, r={args.rank}) | "
        f"CUDA alloc={alloc_gib:.2f} GiB | MemAvail={avail_post if avail_post is not None else -1:.1f} GiB",
        flush=True,
    )

    trainable = list(model.loras.parameters())
    try:
        import bitsandbytes as bnb  # type: ignore[import-not-found]

        opt = bnb.optim.AdamW8bit(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        print("Using bitsandbytes AdamW8bit optimizer.", flush=True)
    except ImportError:
        opt = torch.optim.AdamW(trainable, lr=args.lr, betas=(0.9, 0.95), weight_decay=0.0)
        print("Using standard PyTorch AdamW optimizer.", flush=True)

    if args.synthetic_corpus:
        V_safe = min(model.cfg.vocab_size - 1, 20000)
        records = [
            {
                "prompt_ids": rng.integers(10, V_safe, size=48).tolist(),
                "completion_ids": rng.integers(10, V_safe, size=96).tolist(),
            }
            for _ in range(8)
        ]
    else:
        if args.corpus is None:
            raise SystemExit("Provide --corpus <jsonl> or --synthetic-corpus.")
        records = load_corpus_records(args.corpus)
        if not records:
            raise RuntimeError(f"No valid records found in {args.corpus}")

    weights = np.array([max(1, len(r["completion_ids"]) - args.block_size) for r in records], dtype=np.float64)
    weights /= weights.sum()
    embed_w = model.dense[LM + "embed_tokens.weight"]
    mask_id = min(args.mask_token_id, model.cfg.vocab_size - 1)
    draft_k = min(args.draft_experts, model.cfg.num_experts)

    t0 = time.monotonic()
    for step in range(1, args.steps + 1):
        avail = mem_available_gib()
        if avail is not None and avail < args.min_free_gib:
            print(f"[OOM-guard] MemAvailable={avail:.1f} GiB < {args.min_free_gib:.1f} GiB — saving & stopping!", flush=True)
            model.export_peft(
                args.output_dir / f"ckpt-oom-step{step}",
                args.serve_rank,
                args.block_size,
                args.tree_nodes,
                args.carry_top_k,
                draft_k,
                mask_id,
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
        step_el_val = 0.0
        step_ce_val = 0.0
        step_al_sum = 0.0
        n_win = 0
        prev_v_logits: Optional[torch.Tensor] = None
        prev_anchor = -1

        anchors = sorted(rng.integers(p_len, max_anchor, size=args.windows_per_seq).tolist())
        for anchor_pos in anchors:
            start_pos = max(0, anchor_pos - args.max_prefix_len)
            prefix = full_ids[start_pos:anchor_pos]
            block_ids = full_ids[anchor_pos : anchor_pos + args.block_size]  # length B: block_ids[0] = anchor
            if len(prefix) < 2 or len(block_ids) < args.block_size:
                continue

            # 1. Exact no-grad prefix cache + verifier logits on block_ids[0..B-1].
            #    v_logits[j] (j=0..B-2) predicts block_ids[j+1] (matching stator's exact verify alignment!).
            cache, v_logits_full = model.run_prefix_and_verify(prefix, block_ids)
            v_logits_pred = v_logits_full[:-1].unsqueeze(0)  # [1, B-1, V]
            v_targets = torch.tensor([block_ids[1:]], device=device, dtype=torch.long)  # [1, B-1]

            # 2. Differentiable B-row SoloSpec draft pass (LoRA ON, bidirectional block, block-shared MoE, zero draft PLE).
            shift = (anchor_pos - prev_anchor) if (prev_anchor >= 0 and anchor_pos > prev_anchor) else args.block_size
            draft_emb = build_soft_carry_embeds(
                embed_w,
                anchor_id=block_ids[0],
                block_size=args.block_size,
                mask_token_id=mask_id,
                prev_verify_logits=prev_v_logits,
                carry_top_k=args.carry_top_k,
                shift=shift,
            )
            d_logits_full = model.run_draft_block(
                draft_emb,
                anchor_id=block_ids[0],
                pos0=len(prefix),
                cache=cache,
                draft_experts=draft_k,
                use_checkpoint=True,
            )
            d_logits_pred = d_logits_full[:-1].unsqueeze(0)  # [1, B-1, V]

            # Build [1, B] arrays with anchor in slot 0 and predictions in slots 1..B-1 for compute_active_mask_np.
            preds_np = np.concatenate(
                [np.array([[block_ids[0]]], dtype=np.int64), d_logits_pred.detach().argmax(dim=-1).cpu().numpy()],
                axis=1,
            )
            targs_np = np.array([block_ids], dtype=np.int64)
            active_b = compute_active_mask_np(preds_np, targs_np, eos_ids)[:, 1:]  # [1, B-1]
            active = torch.from_numpy(active_b).to(device)

            loss, stats = solospec_loss_torch(
                d_logits_pred,
                v_logits_pred,
                v_targets,
                active,
                el_weight=args.el_weight,
                ce_weight=args.ce_weight,
                position_decay=args.ce_decay,
            )
            (loss / float(args.windows_per_seq)).backward()
            step_loss_val += stats["loss"]
            step_el_val += stats["el_loss"]
            step_ce_val += stats["ce_loss"]
            step_al_sum += float(active_b.sum())
            n_win += 1
            prev_v_logits = v_logits_full.detach()
            prev_anchor = anchor_pos

        if n_win > 0:
            torch.nn.utils.clip_grad_norm_(trainable, 1.0)
            opt.step()

        if step % 10 == 0 or step == 1 or step == args.steps:
            dt = max(time.monotonic() - t0, 1e-3)
            mem_s = f"{avail:.1f}GiB" if avail is not None else "n/a"
            peak_g = torch.cuda.max_memory_allocated(device) / (1024.0 ** 3) if device.type == "cuda" else 0.0
            print(
                f"step {step:5d}/{args.steps} | loss={step_loss_val/max(n_win,1):.4f} "
                f"(el={step_el_val/max(n_win,1):.4f} ce={step_ce_val/max(n_win,1):.4f}) "
                f"| active={step_al_sum/max(n_win,1):.2f} | peak_cuda={peak_g:.2f}GiB "
                f"| avail={mem_s} | {step/dt:.2f} step/s",
                flush=True,
            )
        if step % args.save_every == 0 or step == args.steps:
            ckpt_dir = args.output_dir / f"step-{step:06d}"
            model.export_peft(
                ckpt_dir,
                args.serve_rank,
                args.block_size,
                args.tree_nodes,
                args.carry_top_k,
                draft_k,
                mask_id,
            )
            print(f"Saved PEFT SoloSpec adapter -> {ckpt_dir}", flush=True)

    return 0


if __name__ == "__main__":
    sys.exit(main())
