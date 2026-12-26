"""Mistral consolidated NemoChonk safetensors -> `.stator` v2 bundle (text-only v1, TP=1 or pre-sharded TP=2).

Contract: docs/plans/2026-12-25-nemochonk-95b-stator.md.
Streaming + pure stdlib (no torch, no numpy required for packing). Safetensors headers are parsed directly and tensor
payloads are streamed in bounded chunks (`<= 8 MiB`), with routed MXFP4 experts streamed expert-by-expert directly into
their packed `[E, ...]` descriptors (`<= 3 MiB` working RAM per expert, never a 59 GB checkpoint or full shard in RAM).

Header: STATOR01 v2, `ModelFamily.NEMO_CHONK` (5), `TokenizerKind.NEMOCHONK_TEKKEN` (6), `weight_tier = 0`
(`bf16+mxfp4`), `draft_tier = 1` iff MTP tensors are packed else `0`.

Skipped (text-only v1):
  - vision (`vision_encoder.*`, `patch_merger.*`, `pre_mm_projector_norm.*`, `vision_language_adapter.*`,
    `mm_embeddings.*`)
  - Phase-1-unused MXFP8 scales (`*.qscale_*`)
  - MTP (`mtp_*`, `mtp.*`) when `--no-mtp` is set

Pack-time F32 casts (BF16 -> F32; F32 preserved verbatim):
  - wide-residual `*_logit` (`wide_residual_readout.read_logit`, `attention_connection.*`, `ffn_connection.*`,
    `shortcut_moe_reader.read_logit`)
  - GDP `decay.A_log`, `decay.dt_bias`
  - MoE `router_biases` (trunk + `mtp_layers.0`)

Routed MXFP4 experts packed per MoE block (`layers.{m}.experts.{w1,w2}` and `mtp_layers.0.experts.{w1,w2}`):
  - `dtype = DTypeId.FP4_E2M1_PACKED (11)`, `quant_kind = 20` (`kQuantMxfp4G32`), `group_size = 32`, ROW_MAJOR
  - `w1`: `shape = (E, I_local, latent)`, `data = U8 [E, I_local, latent//2]`, `aux = U8 [E, I_local, latent//32]`
  - `w2`: `shape = (E, latent, I_local)`, `data = U8 [E, latent, I_local//2]`, `aux = U8 [E, latent, I_local//32]`
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import shutil
import struct
import sys
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Optional

from tools.common import stator_format as df

FAMILY_NAME = "nemochonk"
BUNDLE_SCHEMA = "stator.nemochonk/v1"
QUANT_MXFP4_G32 = 20
MXFP4_BLOCK = 32
WEIGHT_TIER_BF16_MXFP4 = 0
DRAFT_TIER_NONE = 0
DRAFT_TIER_MTP = 1
CHUNK_BYTES = 8 << 20
FD_CACHE_LIMIT = 16

VISION_PREFIXES = (
    "vision_encoder.",
    "patch_merger.",
    "pre_mm_projector_norm.",
    "vision_language_adapter.",
    "mm_embeddings.",
)
MTP_LAYER_PREFIX = "mtp_layers.0."

# Byte widths of all safetensors dtypes (so skipped vision/qscale tensors in exotic dtypes still parse cleanly).
ST_DTYPE_BYTES: dict[str, int] = {
    "BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
    "I16": 2, "U16": 2, "F16": 2, "BF16": 2,
    "I32": 4, "U32": 4, "F32": 4,
    "I64": 8, "U64": 8, "F64": 8,
}

# Safetensors dtype -> STATOR DTypeId for kept non-MXFP4 tensors.
ST_TO_STATOR_DTYPE: dict[str, int] = {
    "F32": int(df.DTypeId.F32),
    "BF16": int(df.DTypeId.BF16),
    "F16": int(df.DTypeId.F16),
    "U8": int(df.DTypeId.U8),
    "I8": int(df.DTypeId.I8),
    "I32": int(df.DTypeId.I32),
    "U32": int(df.DTypeId.U32),
    "U64": int(df.DTypeId.U64),
    "F8_E4M3": int(df.DTypeId.FP8_E4M3),
    "F8_E5M2": int(df.DTypeId.FP8_E5M2),
    "I16": int(df.DTypeId.I16),
}


class PackError(ValueError):
    """Invalid checkpoint, unsupported geometry/TP split, missing/unclaimed tensor, or bad option."""


# ---------------------------------------------------------------------------
# Safetensors reader (pure stdlib, bounded FD cache)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SrcTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    path: Path
    begin: int   # absolute byte offset in shard file
    nbytes: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)

    @property
    def elem_bytes(self) -> int:
        return ST_DTYPE_BYTES[self.dtype]


class _FdCache:
    """Small LRU cache of read-only shard file objects so streaming 60k expert slices avoids open/close churn."""

    def __init__(self, limit: int = FD_CACHE_LIMIT) -> None:
        self._limit = limit
        self._fds: OrderedDict[Path, BinaryIO] = OrderedDict()

    def get(self, path: Path) -> BinaryIO:
        f = self._fds.get(path)
        if f is not None:
            self._fds.move_to_end(path)
            return f
        if len(self._fds) >= self._limit:
            _, old = self._fds.popitem(last=False)
            old.close()
        f = open(path, "rb")
        self._fds[path] = f
        return f

    def close(self) -> None:
        for f in self._fds.values():
            f.close()
        self._fds.clear()

    def __enter__(self) -> "_FdCache":
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def read_safetensors_header(path: Path) -> list[SrcTensor]:
    if not path.is_file():
        raise PackError(f"missing safetensors shard: {path}")
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise PackError(f"{path}: truncated safetensors file")
        (hlen,) = struct.unpack("<Q", raw_len)
        if hlen > size - 8 or hlen > (1 << 30):
            raise PackError(f"{path}: bad safetensors header length {hlen}")
        hdr = json.loads(f.read(hlen).decode("utf-8"))
    base = 8 + hlen
    out: list[SrcTensor] = []
    for name, v in hdr.items():
        if name == "__metadata__":
            continue
        dt = v["dtype"]
        if dt not in ST_DTYPE_BYTES:
            raise PackError(f"{path}: tensor {name}: unsupported safetensors dtype {dt}")
        shape = tuple(int(x) for x in v["shape"])
        b, e = (int(x) for x in v["data_offsets"])
        expected = ST_DTYPE_BYTES[dt] * math.prod(shape)
        if e - b != expected or b < 0 or base + e > size:
            raise PackError(f"{path}: tensor {name}: data_offsets [{b}, {e}] inconsistent with {dt}{list(shape)} / size {size}")
        out.append(SrcTensor(name, dt, shape, path, base + b, e - b))
    return out


def index_checkpoint(input_dir: Path) -> tuple[dict[str, SrcTensor], bytes]:
    """Index Mistral consolidated safetensors (`consolidated.safetensors.index.json` or `consolidated*.safetensors`)."""
    idx_path = input_dir / "consolidated.safetensors.index.json"
    if idx_path.is_file():
        idx_raw = idx_path.read_bytes()
        wm = json.loads(idx_raw.decode("utf-8")).get("weight_map")
        if not isinstance(wm, dict) or not wm:
            raise PackError(f"{idx_path}: missing or empty weight_map")
        shards = sorted(set(wm.values()))
    elif (input_dir / "consolidated.safetensors").is_file():
        idx_raw, wm, shards = b"", None, ["consolidated.safetensors"]
    else:
        found = sorted(p.name for p in input_dir.glob("consolidated*.safetensors") if p.is_file())
        if not found:
            raise PackError(f"{input_dir}: no consolidated.safetensors.index.json or consolidated*.safetensors found")
        idx_raw, wm, shards = b"", None, found

    tensors: dict[str, SrcTensor] = {}
    for sh in shards:
        for t in read_safetensors_header(input_dir / sh):
            if t.name in tensors:
                raise PackError(f"duplicate tensor {t.name} across shards")
            if wm is not None and wm.get(t.name) != sh:
                raise PackError(f"{t.name}: found in {sh} but index maps it to {wm.get(t.name)}")
            tensors[t.name] = t
    if wm is not None:
        missing = sorted(set(wm) - set(tensors))
        if missing:
            raise PackError(f"index lists {len(missing)} tensors absent from shards, e.g. {missing[:5]}")
    return tensors, idx_raw


# ---------------------------------------------------------------------------
# Config (`params.json`) + `hybrid_layer_pattern`
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class BlockSpec:
    block_idx: int
    mixer_sublayer: int
    mixer: str          # "gdp" | "dsa"
    ffn: str = "none"   # "none" | "dense" | "moe"
    ffn_sublayer: int = -1

    @property
    def has_ffn(self) -> bool:
        return self.ffn != "none"

    @property
    def ffn_weight_sublayer(self) -> int:
        return self.ffn_sublayer if self.ffn == "dense" else self.mixer_sublayer


def parse_hybrid_pattern(pattern: str) -> tuple[list[BlockSpec], list[int]]:
    if not pattern:
        raise PackError("hybrid_layer_pattern must be non-empty")
    raw_blocks: list[list[Any]] = []
    s2b: list[int] = []
    for i, ch in enumerate(pattern):
        if ch in ("M", "*"):
            raw_blocks.append([len(raw_blocks), i, "gdp" if ch == "M" else "dsa", "none", -1])
        elif ch in ("-", "E"):
            if not raw_blocks or raw_blocks[-1][3] != "none":
                raise PackError(f"hybrid_layer_pattern invalid at sublayer {i} ({ch!r}): no preceding bare mixer")
            raw_blocks[-1][3] = "dense" if ch == "-" else "moe"
            raw_blocks[-1][4] = i
        else:
            raise PackError(f"hybrid_layer_pattern invalid char {ch!r} at sublayer {i}")
        s2b.append(len(raw_blocks) - 1)
    return [BlockSpec(*r) for r in raw_blocks], s2b


def _lookup(top: dict[str, Any], sections: tuple[str, ...], keys: tuple[str, ...], *, search_top: bool = True) -> Any:
    for sec in sections:
        cur: Any = top
        ok = True
        for seg in sec.split("."):
            if isinstance(cur, dict) and seg in cur:
                cur = cur[seg]
            else:
                ok = False
                break
        if ok and isinstance(cur, dict):
            for k in keys:
                if k in cur:
                    return cur[k]
    if search_top:
        for k in keys:
            if k in top:
                return top[k]
    return None


def _req_int(top: dict[str, Any], sections: tuple[str, ...], keys: tuple[str, ...], what: str, *,
             search_top: bool = True, allow_zero: bool = False) -> int:
    v = _lookup(top, sections, keys, search_top=search_top)
    if v is None or isinstance(v, bool) or not isinstance(v, (int, float)) or int(v) != v or v < 0:
        raise PackError(f"params.json: missing or invalid integer {what}")
    iv = int(v)
    if not allow_zero and iv == 0:
        raise PackError(f"params.json: {what} must be > 0")
    return iv


@dataclass
class NemoChonkParams:
    raw: dict[str, Any]
    dim: int
    vocab_size: int
    n_layers: int
    pattern: str
    blocks: list[BlockSpec]
    s2b: list[int]
    num_residuals: int
    rms_norm_eps: float
    max_forget: float
    hidden_dim: int
    # GDP
    gdp_qk_heads: int = 0
    gdp_v_heads: int = 0
    gdp_qk_head_dim: int = 0
    gdp_v_head_dim: int = 0
    gdp_householder: int = 0
    gdp_conv_kernel: int = 0
    # DSA
    dsa_heads: int = 0
    dsa_kv_heads: int = 0
    dsa_head_dim: int = 0
    idx_heads: int = 0
    idx_head_dim: int = 0
    idx_topk: int = 0
    # MoE
    num_experts: int = 0
    moe_topk: int = 0
    expert_hidden_dim: int = 0
    expert_latent_dim: int = 0
    # MTP
    mtp_n_layers: int = 0
    mtp_depth: int = 0

    @property
    def num_gdp(self) -> int:
        return sum(1 for b in self.blocks if b.mixer == "gdp")

    @property
    def num_dsa(self) -> int:
        return sum(1 for b in self.blocks if b.mixer == "dsa")

    @property
    def num_dense(self) -> int:
        return sum(1 for b in self.blocks if b.ffn == "dense")

    @property
    def num_moe(self) -> int:
        return sum(1 for b in self.blocks if b.ffn == "moe")


def load_params(input_dir: Path) -> NemoChonkParams:
    p = input_dir / "params.json"
    if not p.is_file():
        raise PackError(f"missing params.json in {input_dir}")
    raw = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise PackError(f"{p}: root must be a JSON object")

    dim = _req_int(raw, (), ("dim",), "dim")
    vocab_size = _req_int(raw, (), ("vocab_size",), "vocab_size")
    n_layers = _req_int(raw, (), ("n_layers",), "n_layers")
    pattern = raw.get("hybrid_layer_pattern")
    if not isinstance(pattern, str) or len(pattern) != n_layers:
        raise PackError(f"params.json: hybrid_layer_pattern missing or len != n_layers ({n_layers})")
    blocks, s2b = parse_hybrid_pattern(pattern)

    num_residuals = _req_int(raw, ("residual.wide_residual", "wide_residual", "residual"), ("num_residuals",),
                             "num_residuals")
    eps_v = _lookup(raw, (), ("norm_eps", "rms_norm_eps"))
    rms_norm_eps = float(eps_v) if eps_v is not None else 1e-5
    mf_v = _lookup(raw, ("residual.wide_residual.retention", "wide_residual.retention", "residual.retention"),
                   ("max_forget",), search_top=False)
    if mf_v is None:
        mf_v = _lookup(raw, ("residual.wide_residual", "wide_residual", "residual"),
                       ("max_forget", "wide_residual_max_forget"))
    if mf_v is None and num_residuals > 1:
        raise PackError("params.json: missing wide_residual retention.max_forget")
    max_forget = float(mf_v) if mf_v is not None else 0.0

    cfg = NemoChonkParams(
        raw=raw, dim=dim, vocab_size=vocab_size, n_layers=n_layers, pattern=pattern,
        blocks=blocks, s2b=s2b, num_residuals=num_residuals, rms_norm_eps=rms_norm_eps,
        max_forget=max_forget, hidden_dim=0,
    )

    if cfg.num_gdp > 0:
        gsec = ("gdp", "gdp_args")
        cfg.gdp_qk_heads = _req_int(raw, gsec, ("n_qk_heads",), "gdp.n_qk_heads")
        cfg.gdp_v_heads = _req_int(raw, gsec, ("n_v_heads",), "gdp.n_v_heads")
        cfg.gdp_qk_head_dim = _req_int(raw, gsec, ("qk_head_dim",), "gdp.qk_head_dim")
        cfg.gdp_v_head_dim = _req_int(raw, gsec, ("v_head_dim",), "gdp.v_head_dim")
        cfg.gdp_householder = _req_int(raw, gsec, ("num_householder",), "gdp.num_householder")
        cfg.gdp_conv_kernel = _req_int(raw, gsec, ("conv_kernel_size",), "gdp.conv_kernel_size")

    if cfg.num_dsa > 0:
        cfg.dsa_heads = _req_int(raw, (), ("n_heads",), "n_heads")
        cfg.dsa_kv_heads = _req_int(raw, (), ("n_kv_heads",), "n_kv_heads")
        cfg.dsa_head_dim = _req_int(raw, (), ("head_dim",), "head_dim")
        isec = ("dsa", "dsa_args", "indexer")
        cfg.idx_heads = _req_int(raw, isec, ("n_heads", "index_n_heads"), "dsa.n_heads", search_top=False)
        cfg.idx_head_dim = _req_int(raw, isec, ("head_dim", "index_head_dim"), "dsa.head_dim", search_top=False)
        cfg.idx_topk = _req_int(raw, isec, ("topk", "index_topk"), "dsa.topk", search_top=False)

    if cfg.num_dense > 0:
        cfg.hidden_dim = _req_int(raw, ("dsa", "dsa_args"), ("hidden_dim",), "hidden_dim")

    if cfg.num_moe > 0:
        msec = ("moe", "moe_args")
        cfg.num_experts = _req_int(raw, msec, ("num_experts",), "moe.num_experts")
        cfg.moe_topk = _req_int(raw, msec, ("num_experts_per_tok", "topk"), "moe.num_experts_per_tok")
        cfg.expert_hidden_dim = _req_int(raw, msec, ("expert_hidden_dim",), "moe.expert_hidden_dim")
        cfg.expert_latent_dim = _req_int(raw, msec, ("expert_latent_dim",), "moe.expert_latent_dim")
        if cfg.expert_latent_dim % MXFP4_BLOCK != 0 or cfg.expert_hidden_dim % MXFP4_BLOCK != 0:
            raise PackError("params.json: moe expert_latent_dim / expert_hidden_dim must be multiples of 32")

    mtp_n = _lookup(raw, ("mtp",), ("n_layers", "num_layers"), search_top=False)
    mtp_d = _lookup(raw, ("mtp",), ("depth", "mtp_depth"), search_top=False)
    if mtp_d is None:
        mtp_d = _lookup(raw, ("moe", "moe_args"), ("mtp_depth", "num_mtp_layers"))
    cfg.mtp_n_layers = int(mtp_n) if mtp_n is not None else 0
    cfg.mtp_depth = int(mtp_d) if mtp_d is not None else 0
    return cfg


def validate_tp(cfg: NemoChonkParams, tp: int, rank: int) -> None:
    if tp < 1 or rank < 0 or rank >= tp:
        raise PackError(f"invalid TP parameters: tp={tp}, rank={rank}")
    if cfg.vocab_size % tp != 0:
        raise PackError(f"vocab_size={cfg.vocab_size} not divisible by tp={tp}")
    if cfg.num_gdp > 0 and (cfg.gdp_qk_heads % tp != 0 or cfg.gdp_v_heads % tp != 0):
        raise PackError(f"GDP heads ({cfg.gdp_qk_heads}, {cfg.gdp_v_heads}) not divisible by tp={tp}")
    if cfg.num_dsa > 0 and cfg.dsa_heads % tp != 0:
        raise PackError(f"DSA n_heads={cfg.dsa_heads} not divisible by tp={tp}")
    if cfg.num_dense > 0 and cfg.hidden_dim % tp != 0:
        raise PackError(f"dense hidden_dim={cfg.hidden_dim} not divisible by tp={tp}")
    if cfg.num_moe > 0 and cfg.expert_hidden_dim % (tp * MXFP4_BLOCK) != 0:
        raise PackError(f"expert_hidden_dim={cfg.expert_hidden_dim} not divisible by tp*32 ({tp * MXFP4_BLOCK})")


# ---------------------------------------------------------------------------
# Packing plan (regular tensors + grouped MXFP4 expert blocks)
# ---------------------------------------------------------------------------
SHARD_REPLICATE = "replicate"
SHARD_ROW = "row"
SHARD_COL = "col"
SHARD_SEG_ROW = "seg_row"


@dataclass
class RegularPlanItem:
    name: str                       # canonical output descriptor name
    src: SrcTensor
    shard: str                      # replicate | row | col | seg_row
    cast_f32: bool = False
    segments: int = 1
    tensor_flags: int = df.TensorFlags.NONE
    # Derived during layout:
    local_shape: tuple[int, ...] = ()
    out_dtype: int = 0
    byte_length: int = 0
    data_offset: int = 0


@dataclass
class ExpertPackItem:
    name: str                       # "layers.{m}.experts.w1" | "layers.{m}.experts.w2" | "mtp_layers.0.experts.w{1,2}"
    which: str                      # "w1" | "w2"
    num_experts: int
    hidden_full: int
    latent: int
    hidden_local: int
    weights: list[SrcTensor]        # length == num_experts, ordered 0..E-1
    scales: list[SrcTensor]         # length == num_experts, ordered 0..E-1
    tensor_flags: int = df.TensorFlags.NONE
    # Derived during layout:
    logical_shape: tuple[int, int, int] = (0, 0, 0)
    data_offset: int = 0
    byte_length: int = 0
    aux_offset: int = 0
    aux_bytes: int = 0


@dataclass
class PackPlan:
    regular: list[RegularPlanItem] = field(default_factory=list)
    experts: list[ExpertPackItem] = field(default_factory=list)
    has_mtp: bool = False
    checkpoint_has_mtp: bool = False
    shared_hidden_dim: int = 0
    vision_skipped: int = 0
    qscale_skipped: int = 0
    mtp_skipped: int = 0
    unclaimed: list[str] = field(default_factory=list)


def _is_qscale(name: str) -> bool:
    dot = name.rfind(".")
    leaf = name[dot + 1:] if dot >= 0 else name
    return leaf.startswith("qscale")


def _conn_kind(key: str) -> Optional[str]:
    if "logit" not in key:
        return None
    if "retention" in key:
        return "retention"
    if "write" in key:
        return "write"
    if "read" in key:
        return "read"
    return None


def _conn_suffix(kind: str) -> str:
    if kind == "read":
        return "reader.read_logit"
    if kind == "write":
        return "writer.write_logit"
    return "writer.discount.retention_logit"


def _local_shape(shape: tuple[int, ...], shard: str, tp: int, segments: int = 1) -> tuple[int, ...]:
    if shard == SHARD_REPLICATE:
        return shape
    if shard == SHARD_ROW:
        if not shape or shape[0] % tp != 0:
            raise PackError(f"row-split requires dim0 divisible by tp={tp}, got {list(shape)}")
        return (shape[0] // tp,) + shape[1:]
    if shard == SHARD_SEG_ROW:
        if not shape or segments < 1 or shape[0] % (segments * tp) != 0:
            raise PackError(f"seg-row-split requires dim0 divisible by {segments}*{tp}, got {list(shape)}")
        return (shape[0] // tp,) + shape[1:]
    if shard == SHARD_COL:
        if len(shape) != 2 or shape[1] % tp != 0:
            raise PackError(f"col-split requires 2D with dim1 divisible by tp={tp}, got {list(shape)}")
        return (shape[0], shape[1] // tp)
    raise PackError(f"unknown shard mode {shard}")


class _Planner:
    def __init__(self, cfg: NemoChonkParams, tp: int, *, include_mtp: bool, strict: bool,
                 gdp_householder_rank_major: bool) -> None:
        self.cfg = cfg
        self.tp = tp
        self.include_mtp = include_mtp
        self.strict = strict
        self.rank_major = gdp_householder_rank_major
        self.plan = PackPlan()
        self.seen: dict[str, str] = {}
        self.bad: list[str] = []
        self.missing: list[str] = []
        # key: (prefix, which) -> dict[expert_id, {"weight": SrcTensor, "scale": SrcTensor}]
        self.expert_buckets: dict[tuple[str, str], dict[int, dict[str, SrcTensor]]] = {}
        self.expert_flags: dict[tuple[str, str], int] = {}
        self.shared_hidden_dims: set[int] = set()

    def _mismatch(self, t: SrcTensor, why: str) -> None:
        self.bad.append(f"{t.name} {t.dtype}{list(t.shape)}: {why}")

    def _add(self, canonical: str, t: SrcTensor, shard: str, *, cast_f32: bool = False,
             segments: int = 1, tflags: int = df.TensorFlags.NONE) -> None:
        if canonical in self.seen:
            self._mismatch(t, f"duplicate destination {canonical} (already mapped from {self.seen[canonical]})")
            return
        if not t.shape:
            self._mismatch(t, "scalar tensors are not supported")
            return
        if cast_f32:
            if t.dtype not in ("BF16", "F32"):
                self._mismatch(t, "F32 cast requires BF16 or F32")
                return
            if shard not in (SHARD_REPLICATE, SHARD_ROW):
                self._mismatch(t, "F32 cast only supported for replicate/row-split")
                return
            out_dt = int(df.DTypeId.F32)
            elem_bytes = 4
        else:
            if t.dtype not in ST_TO_STATOR_DTYPE:
                self._mismatch(t, f"unsupported output dtype {t.dtype}")
                return
            out_dt = ST_TO_STATOR_DTYPE[t.dtype]
            elem_bytes = t.elem_bytes
        try:
            lshape = _local_shape(t.shape, shard, self.tp, segments)
        except PackError as e:
            self._mismatch(t, str(e))
            return
        self.seen[canonical] = t.name
        self.plan.regular.append(RegularPlanItem(
            name=canonical, src=t, shard=shard, cast_f32=cast_f32, segments=segments,
            tensor_flags=tflags, local_shape=lshape, out_dtype=out_dt,
            byte_length=math.prod(lshape) * elem_bytes,
        ))

    def _want_2d(self, t: SrcTensor, d0: int, d1: int) -> bool:
        if t.shape == (d0, d1):
            return True
        self._mismatch(t, f"expected [{d0}, {d1}]")
        return False

    def _want_1d(self, t: SrcTensor, n: int) -> bool:
        if t.shape == (n,):
            return True
        self._mismatch(t, f"expected [{n}]")
        return False

    def _householder(self, canonical: str, t: SrcTensor, base_rows: int, *, expect_cols: Optional[int] = None) -> None:
        hr = self.cfg.gdp_householder
        if len(t.shape) < 1 or t.shape[0] not in (base_rows, hr * base_rows):
            self._mismatch(t, f"dim0 must be {base_rows} or {hr * base_rows}")
            return
        if expect_cols is not None and (len(t.shape) != 2 or t.shape[1] != expect_cols):
            self._mismatch(t, f"expected 2D with dim1={expect_cols}")
            return
        if t.shape[0] == hr * base_rows and hr > 1 and self.rank_major:
            self._add(canonical, t, SHARD_SEG_ROW, segments=hr)
        else:
            self._add(canonical, t, SHARD_ROW)

    def _classify_gdp_leaf(self, t: SrcTensor, leaf: str, prefix: str) -> None:
        c = self.cfg
        D = c.dim
        qk = c.gdp_qk_heads * c.gdp_qk_head_dim
        vd = c.gdp_v_heads * c.gdp_v_head_dim
        nv = c.gdp_v_heads
        ap = f"{prefix}attention."
        if leaf == "wq":
            if self._want_2d(t, qk, D):
                self._add(ap + "wq.weight", t, SHARD_ROW)
        elif leaf == "wk":
            self._householder(ap + "wk.weight", t, qk, expect_cols=D)
        elif leaf == "wv":
            self._householder(ap + "wv.weight", t, vd, expect_cols=D)
        elif leaf == "wo_gate":
            if self._want_2d(t, vd, D):
                self._add(ap + "wo_gate.weight", t, SHARD_ROW)
        elif leaf == "q_conv1d":
            if len(t.shape) == 2 and t.shape[0] == qk:
                self._add(ap + "q_conv1d.weight", t, SHARD_ROW)
            else:
                self._mismatch(t, f"q_conv1d must be [{qk}, K]")
        elif leaf == "k_conv1d":
            self._householder(ap + "k_conv1d.weight", t, qk)
        elif leaf == "v_conv1d":
            self._householder(ap + "v_conv1d.weight", t, vd)
        elif leaf == "w_decay":
            if self._want_2d(t, nv, D):
                self._add(ap + "w_decay.weight", t, SHARD_ROW)
        elif leaf == "w_beta":
            self._householder(ap + "w_beta.weight", t, nv, expect_cols=D)
        elif leaf in ("decay.A_log", "A_log"):
            if self._want_1d(t, nv):
                self._add(ap + "decay.A_log", t, SHARD_ROW, cast_f32=True)
        elif leaf in ("decay.dt_bias", "dt_bias"):
            if self._want_1d(t, nv):
                self._add(ap + "decay.dt_bias", t, SHARD_ROW, cast_f32=True)
        elif leaf == "o_norm":
            if t.shape == (vd,):
                self._add(ap + "o_norm.weight", t, SHARD_ROW)
            elif t.shape == (c.gdp_v_head_dim,):
                self._add(ap + "o_norm.weight", t, SHARD_REPLICATE)
            else:
                self._mismatch(t, f"o_norm must be [{vd}] or [{c.gdp_v_head_dim}]")
        elif leaf == "wo":
            if self._want_2d(t, D, vd):
                self._add(ap + "wo.weight", t, SHARD_COL)
        else:
            self.plan.unclaimed.append(t.name)

    def _classify_dsa_leaf(self, t: SrcTensor, leaf: str, rel: str, prefix: str,
                           tflags: int = df.TensorFlags.NONE) -> None:
        c = self.cfg
        D = c.dim
        H = c.dsa_heads * c.dsa_head_dim
        KV = c.dsa_kv_heads * c.dsa_head_dim
        ap = f"{prefix}attention."
        if leaf == "wq":
            if self._want_2d(t, H, D):
                self._add(ap + "wq.weight", t, SHARD_ROW, tflags=tflags)
        elif leaf == "wo":
            if self._want_2d(t, D, H):
                self._add(ap + "wo.weight", t, SHARD_COL, tflags=tflags)
        elif leaf == "wk":
            if self._want_2d(t, KV, D):
                self._add(ap + "wk.weight", t, SHARD_REPLICATE, tflags=tflags)
        elif leaf == "wv":
            if self._want_2d(t, KV, D):
                self._add(ap + "wv.weight", t, SHARD_REPLICATE, tflags=tflags)
        elif leaf.startswith("indexer."):
            # Canonicalize any mixer prefix alias to `attention.indexer.*`.
            idx_rel = rel[rel.index("indexer."):]
            self._add(ap + idx_rel, t, SHARD_REPLICATE, tflags=tflags)
        else:
            self.plan.unclaimed.append(t.name)

    def _classify_expert(self, t: SrcTensor, rel: str, prefix: str, tflags: int = df.TensorFlags.NONE) -> None:
        # rel = "experts.{e}.{w1|w2}.{weight|weight_scale}" (or "_scale")
        rest = rel[len("experts."):]
        dot = rest.find(".")
        if dot <= 0:
            self._mismatch(t, "bad expert tensor name")
            return
        eid_s = rest[:dot]
        if not eid_s.isdigit():
            self._mismatch(t, f"non-numeric expert index {eid_s!r}")
            return
        eid = int(eid_s)
        if eid < 0 or eid >= self.cfg.num_experts:
            self._mismatch(t, f"expert index {eid} out of range [0, {self.cfg.num_experts})")
            return
        tail = rest[dot + 1:]
        if not (tail.startswith("w1") or tail.startswith("w2")) or (len(tail) > 2 and tail[2] not in (".", "_")):
            self._mismatch(t, f"routed experts only support w1 / w2 MXFP4 + UE8M0 scales, got {tail!r}")
            return
        if t.dtype != "U8":
            self._mismatch(t, f"routed experts must be U8 (MXFP4 E2M1 / UE8M0), got {t.dtype}")
            return
        which = tail[:2]
        I = self.cfg.expert_hidden_dim
        lat = self.cfg.expert_latent_dim
        if which == "w1":
            if t.shape == (I, lat // 2):
                part = "weight"
            elif t.shape == (I, lat // MXFP4_BLOCK):
                part = "scale"
            else:
                self._mismatch(t, f"w1 must be [{I}, {lat // 2}] or scale [{I}, {lat // MXFP4_BLOCK}]")
                return
        else:
            if t.shape == (lat, I // 2):
                part = "weight"
            elif t.shape == (lat, I // MXFP4_BLOCK):
                part = "scale"
            else:
                self._mismatch(t, f"w2 must be [{lat}, {I // 2}] or scale [{lat}, {I // MXFP4_BLOCK}]")
                return
        bkey = (prefix, which)
        slot = self.expert_buckets.setdefault(bkey, {}).setdefault(eid, {})
        if part in slot:
            self._mismatch(t, f"duplicate expert {prefix}experts.{eid}.{which}.{part}")
            return
        slot[part] = t
        self.expert_flags[bkey] = tflags

    def _classify_moe_leaf(self, t: SrcTensor, key: str, prefix: str, tflags: int = df.TensorFlags.NONE) -> None:
        c = self.cfg
        D, E, lat = c.dim, c.num_experts, c.expert_latent_dim
        if key == "gate":
            if self._want_2d(t, E, D):
                self._add(prefix + "gate.weight", t, SHARD_REPLICATE, tflags=tflags)
        elif key in ("router_biases", "router_bias"):
            if self._want_1d(t, E):
                self._add(prefix + "router_biases", t, SHARD_REPLICATE, cast_f32=True, tflags=tflags)
        elif key == "routed_expert_down_proj":
            if self._want_2d(t, lat, D):
                self._add(prefix + "routed_expert_down_proj.weight", t, SHARD_REPLICATE, tflags=tflags)
        elif key == "routed_expert_up_proj":
            if self._want_2d(t, D, lat):
                self._add(prefix + "routed_expert_up_proj.weight", t, SHARD_REPLICATE, tflags=tflags)
        elif key == "routed_expert_norm":
            if self._want_1d(t, lat):
                self._add(prefix + "routed_expert_norm.weight", t, SHARD_REPLICATE, tflags=tflags)
        elif key == "shortcut_moe_pre_norm":
            if self._want_1d(t, D):
                self._add(prefix + "shortcut_moe_pre_norm.weight", t, SHARD_REPLICATE, tflags=tflags)
        elif key in ("shared_experts.w1", "shared_experts.w3"):
            if len(t.shape) == 2 and t.shape[1] == D:
                self.shared_hidden_dims.add(t.shape[0])
                self._add(prefix + key + ".weight", t, SHARD_ROW, tflags=tflags)
            else:
                self._mismatch(t, f"shared_experts w1/w3 must be [shared_hidden, {D}]")
        elif key == "shared_experts.w2":
            if len(t.shape) == 2 and t.shape[0] == D:
                self.shared_hidden_dims.add(t.shape[1])
                self._add(prefix + "shared_experts.w2.weight", t, SHARD_COL, tflags=tflags)
            else:
                self._mismatch(t, f"shared_experts w2 must be [{D}, shared_hidden]")
        else:
            self.plan.unclaimed.append(t.name)

    def _classify_trunk_layer(self, t: SrcTensor, sublayer: int, rel: str) -> None:
        spec = self.cfg.blocks[self.cfg.s2b[sublayer]]
        at_mixer = sublayer == spec.mixer_sublayer
        at_ffn_w = spec.has_ffn and sublayer == spec.ffn_weight_sublayer
        moe_here = spec.ffn == "moe" and at_mixer
        prefix = f"layers.{sublayer}."

        # 1. Routed experts first (never let qscale skip swallow expert scales).
        if rel.startswith("experts."):
            if moe_here:
                self._classify_expert(t, rel, prefix)
            else:
                self._mismatch(t, "routed experts outside a MoE block's mixer sublayer")
            return
        # 2. Unused MXFP8 scales.
        if _is_qscale(rel):
            self.plan.qscale_skipped += 1
            return

        key = rel[:-7] if rel.endswith(".weight") else rel

        # 3. Wide-residual connection logits -> cast to F32.
        ck = _conn_kind(key)
        if ck is not None:
            if not self._want_1d(t, self.cfg.num_residuals):
                return
            if key.startswith("att") and at_mixer:
                self._add(f"{prefix}attention_connection.{_conn_suffix(ck)}", t, SHARD_REPLICATE, cast_f32=True)
                return
            if key.startswith("ffn") and at_ffn_w:
                self._add(f"{prefix}ffn_connection.{_conn_suffix(ck)}", t, SHARD_REPLICATE, cast_f32=True)
                return
            if key.startswith("shortcut_moe") and moe_here and ck == "read":
                self._add(f"{prefix}shortcut_moe_reader.read_logit", t, SHARD_REPLICATE, cast_f32=True)
                return
            self.plan.unclaimed.append(t.name)
            return

        # 4. Pre-norms.
        if key in ("attention_norm", "att_norm") and at_mixer:
            if self._want_1d(t, self.cfg.dim):
                self._add(f"{prefix}attention_norm.weight", t, SHARD_REPLICATE)
            return
        if key == "ffn_norm" and at_ffn_w:
            if self._want_1d(t, self.cfg.dim):
                self._add(f"{prefix}ffn_norm.weight", t, SHARD_REPLICATE)
            return

        # 5. Mixer projections.
        if at_mixer:
            for pfx in ("attention.", "gdp.", "dsa.", "mixer.", "attn."):
                if key.startswith(pfx):
                    leaf = key[len(pfx):]
                    if spec.mixer == "dsa":
                        self._classify_dsa_leaf(t, leaf, rel, prefix)
                    else:
                        self._classify_gdp_leaf(t, leaf, prefix)
                    return

        # 6. Dense FFN (own sublayer index).
        if spec.ffn == "dense" and sublayer == spec.ffn_sublayer:
            for pfx in ("ffn.ffn.", "feed_forward.", "ffn."):
                if key.startswith(pfx):
                    leaf = key[len(pfx):]
                    D, Hd = self.cfg.dim, self.cfg.hidden_dim
                    if leaf == "w1":
                        if self._want_2d(t, Hd, D):
                            self._add(f"{prefix}ffn.ffn.w1.weight", t, SHARD_ROW)
                    elif leaf == "w3":
                        if self._want_2d(t, Hd, D):
                            self._add(f"{prefix}ffn.ffn.w3.weight", t, SHARD_ROW)
                    elif leaf == "w2":
                        if self._want_2d(t, D, Hd):
                            self._add(f"{prefix}ffn.ffn.w2.weight", t, SHARD_COL)
                    else:
                        self.plan.unclaimed.append(t.name)
                    return

        # 7. Shortcut latent MoE (at mixer sublayer index).
        if moe_here:
            self._classify_moe_leaf(t, key, prefix)
            return

        self.plan.unclaimed.append(t.name)

    def _classify_mtp_layer(self, t: SrcTensor, rel: str) -> None:
        tf = df.TensorFlags.MTP_MODULE
        if rel.startswith("experts."):
            self._classify_expert(t, rel, MTP_LAYER_PREFIX, tflags=tf)
            return
        if _is_qscale(rel):
            self.plan.qscale_skipped += 1
            return
        key = rel[:-7] if rel.endswith(".weight") else rel
        if key in ("attention_norm", "att_norm"):
            if self._want_1d(t, self.cfg.dim):
                self._add(MTP_LAYER_PREFIX + "attention_norm.weight", t, SHARD_REPLICATE, tflags=tf)
            return
        if key == "ffn_norm":
            if self._want_1d(t, self.cfg.dim):
                self._add(MTP_LAYER_PREFIX + "ffn_norm.weight", t, SHARD_REPLICATE, tflags=tf)
            return
        for pfx in ("attention.", "dsa.", "attn."):
            if key.startswith(pfx):
                self._classify_dsa_leaf(t, key[len(pfx):], rel, MTP_LAYER_PREFIX, tflags=tf)
                return
        self._classify_moe_leaf(t, key, MTP_LAYER_PREFIX, tflags=tf)

    def classify_all(self, tensors: dict[str, SrcTensor]) -> PackPlan:
        c = self.cfg
        for name in sorted(tensors):
            t = tensors[name]
            if name.startswith(VISION_PREFIXES):
                self.plan.vision_skipped += 1
                continue
            if name.startswith(("mtp_", "mtp.")):
                self.plan.checkpoint_has_mtp = True
                if not self.include_mtp:
                    self.plan.mtp_skipped += 1
                    continue
                if name.startswith(MTP_LAYER_PREFIX):
                    self._classify_mtp_layer(t, name[len(MTP_LAYER_PREFIX):])
                    continue
                if _is_qscale(name):
                    self.plan.qscale_skipped += 1
                    continue
                tf = df.TensorFlags.MTP_MODULE
                if name in ("mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight"):
                    if self._want_1d(t, c.dim):
                        self._add(name, t, SHARD_REPLICATE, tflags=tf)
                elif name == "mtp_linear.weight":
                    if self._want_2d(t, c.dim, 2 * c.dim):
                        self._add(name, t, SHARD_COL, tflags=tf)
                else:
                    self.plan.unclaimed.append(name)
                continue

            if name.startswith("layers."):
                rest = name[7:]
                dot = rest.find(".")
                if dot <= 0 or not rest[:dot].isdigit():
                    self.plan.unclaimed.append(name)
                    continue
                sublayer = int(rest[:dot])
                if sublayer >= len(c.s2b):
                    self._mismatch(t, f"sublayer {sublayer} >= n_layers ({len(c.s2b)})")
                    continue
                self._classify_trunk_layer(t, sublayer, rest[dot + 1:])
                continue

            if _is_qscale(name):
                self.plan.qscale_skipped += 1
                continue

            if name == "tok_embeddings.weight":
                if self._want_2d(t, c.vocab_size, c.dim):
                    self._add(name, t, SHARD_ROW)
            elif name == "output.weight":
                if self._want_2d(t, c.vocab_size, c.dim):
                    self._add(name, t, SHARD_ROW)
            elif name == "norm.weight":
                if self._want_1d(t, c.dim):
                    self._add(name, t, SHARD_REPLICATE)
            elif _conn_kind(name) == "read":
                if self._want_1d(t, c.num_residuals):
                    self._add("wide_residual_readout.read_logit", t, SHARD_REPLICATE, cast_f32=True)
            else:
                self.plan.unclaimed.append(name)

        self.plan.has_mtp = self.include_mtp and self.plan.checkpoint_has_mtp
        self._finalize_experts()
        self._check_required()

        if len(self.shared_hidden_dims) > 1:
            self.bad.append(f"inconsistent shared_experts hidden dims across blocks: {sorted(self.shared_hidden_dims)}")
        self.plan.shared_hidden_dim = next(iter(self.shared_hidden_dims), 0)

        fail_unclaimed = self.strict and bool(self.plan.unclaimed)
        if self.missing or self.bad or fail_unclaimed:
            parts = ["nemochonk packer: checkpoint validation failed"]
            if self.missing:
                parts.append(f"missing ({len(self.missing)}): {self.missing[:8]}")
            if self.bad:
                parts.append(f"mismatched ({len(self.bad)}): {self.bad[:8]}")
            if fail_unclaimed:
                parts.append(f"unclaimed ({len(self.plan.unclaimed)}): {sorted(self.plan.unclaimed)[:8]}")
            raise PackError("; ".join(parts))

        self.plan.regular.sort(key=lambda item: _sort_key(item.name))
        self.plan.experts.sort(key=lambda item: _sort_key(item.name))
        return self.plan

    def _finalize_experts(self) -> None:
        c = self.cfg
        if c.num_moe == 0 and not self.expert_buckets:
            return
        E = c.num_experts
        I = c.expert_hidden_dim
        lat = c.expert_latent_dim
        I_local = I // self.tp

        expected_prefixes = [f"layers.{b.mixer_sublayer}." for b in c.blocks if b.ffn == "moe"]
        if self.plan.has_mtp:
            expected_prefixes.append(MTP_LAYER_PREFIX)

        for pfx in expected_prefixes:
            for which in ("w1", "w2"):
                bkey = (pfx, which)
                bucket = self.expert_buckets.get(bkey, {})
                ws: list[SrcTensor] = []
                scs: list[SrcTensor] = []
                miss_w = miss_s = 0
                for e in range(E):
                    entry = bucket.get(e)
                    if not entry or "weight" not in entry:
                        miss_w += 1
                    else:
                        ws.append(entry["weight"])
                    if not entry or "scale" not in entry:
                        miss_s += 1
                    else:
                        scs.append(entry["scale"])
                if miss_w or miss_s:
                    self.missing.append(f"{pfx}experts.{which} (missing {miss_w} weights, {miss_s} scales of {E})")
                    continue
                tflags = df.TensorFlags.MTP_MODULE if pfx == MTP_LAYER_PREFIX else df.TensorFlags.NONE
                if which == "w1":
                    lshape = (E, I_local, lat)
                    blen = E * I_local * (lat // 2)
                    alen = E * I_local * (lat // MXFP4_BLOCK)
                else:
                    lshape = (E, lat, I_local)
                    blen = E * lat * (I_local // 2)
                    alen = E * lat * (I_local // MXFP4_BLOCK)
                self.plan.experts.append(ExpertPackItem(
                    name=f"{pfx}experts.{which}", which=which, num_experts=E,
                    hidden_full=I, latent=lat, hidden_local=I_local,
                    weights=ws, scales=scs, tensor_flags=tflags,
                    logical_shape=lshape, byte_length=blen, aux_bytes=alen,
                ))

    def _require(self, canonical: str) -> None:
        if canonical not in self.seen:
            self.missing.append(canonical)

    def _check_required(self) -> None:
        c = self.cfg
        wide = c.num_residuals > 1
        for nm in ("tok_embeddings.weight", "output.weight", "norm.weight"):
            self._require(nm)
        if wide:
            self._require("wide_residual_readout.read_logit")

        for b in c.blocks:
            P = f"layers.{b.mixer_sublayer}."
            self._require(P + "attention_norm.weight")
            if wide:
                self._require(P + "attention_connection.reader.read_logit")
                self._require(P + "attention_connection.writer.write_logit")
                self._require(P + "attention_connection.writer.discount.retention_logit")
            if b.mixer == "gdp":
                for leaf in ("wq.weight", "wk.weight", "wv.weight", "wo_gate.weight",
                             "q_conv1d.weight", "k_conv1d.weight", "v_conv1d.weight",
                             "w_decay.weight", "w_beta.weight", "decay.A_log", "decay.dt_bias",
                             "o_norm.weight", "wo.weight"):
                    self._require(P + "attention." + leaf)
            else:
                for leaf in ("wq.weight", "wk.weight", "wv.weight", "wo.weight"):
                    self._require(P + "attention." + leaf)
                if c.idx_heads > 0:
                    idx_pfx = P + "attention.indexer."
                    if not any(k.startswith(idx_pfx) for k in self.seen):
                        self.missing.append(idx_pfx + "*")
            if not b.has_ffn:
                continue
            F = f"layers.{b.ffn_weight_sublayer}."
            self._require(F + "ffn_norm.weight")
            if wide:
                self._require(F + "ffn_connection.reader.read_logit")
                self._require(F + "ffn_connection.writer.write_logit")
                self._require(F + "ffn_connection.writer.discount.retention_logit")
            if b.ffn == "dense":
                self._require(F + "ffn.ffn.w1.weight")
                self._require(F + "ffn.ffn.w2.weight")
            else:
                for leaf in ("gate.weight", "router_biases", "routed_expert_down_proj.weight",
                             "routed_expert_norm.weight", "routed_expert_up_proj.weight",
                             "shortcut_moe_pre_norm.weight", "shared_experts.w1.weight", "shared_experts.w2.weight"):
                    self._require(P + leaf)
                if wide:
                    self._require(P + "shortcut_moe_reader.read_logit")

        if self.plan.has_mtp:
            for nm in ("mtp_norm_e.weight", "mtp_norm_h.weight", "mtp_norm.weight", "mtp_linear.weight"):
                self._require(nm)
            for leaf in ("attention_norm.weight", "ffn_norm.weight",
                         "attention.wq.weight", "attention.wk.weight", "attention.wv.weight", "attention.wo.weight",
                         "gate.weight", "router_biases", "routed_expert_down_proj.weight",
                         "routed_expert_norm.weight", "routed_expert_up_proj.weight",
                         "shortcut_moe_pre_norm.weight", "shared_experts.w1.weight", "shared_experts.w2.weight"):
                self._require(MTP_LAYER_PREFIX + leaf)
            if c.idx_heads > 0:
                idx_pfx = MTP_LAYER_PREFIX + "attention.indexer."
                if not any(k.startswith(idx_pfx) for k in self.seen):
                    self.missing.append(idx_pfx + "*")


def _sort_key(name: str) -> tuple[int, int, str]:
    if name in ("tok_embeddings.weight", "norm.weight", "output.weight", "wide_residual_readout.read_logit"):
        order = {"tok_embeddings.weight": 0, "norm.weight": 1, "output.weight": 2, "wide_residual_readout.read_logit": 3}
        return (0, order[name], name)
    if name.startswith("layers."):
        rest = name[7:]
        idx = int(rest[:rest.index(".")])
        return (1, idx, name)
    if name.startswith("mtp_layers."):
        return (3, 0, name)
    return (2, 0, name)


# ---------------------------------------------------------------------------
# Metadata, dims, layout, and streaming emission
# ---------------------------------------------------------------------------
def build_dims(cfg: NemoChonkParams) -> df.StatorModelDims:
    return df.StatorModelDims.from_fields(
        vocab_size_padded=cfg.vocab_size,
        vocab_size_real=cfg.vocab_size,
        hidden_size=cfg.dim,
        num_layers=cfg.n_layers,
        num_q_heads=cfg.dsa_heads,
        num_kv_heads=cfg.dsa_kv_heads,
        head_dim=cfg.dsa_head_dim,
        intermediate_size=cfg.hidden_dim,
        num_experts=cfg.num_experts,
        top_k_experts=cfg.moe_topk,
        rms_norm_eps=cfg.rms_norm_eps,
    )


def build_metadata(cfg: NemoChonkParams, plan: PackPlan, tp: int, rank: int, idx_sha: str) -> dict[str, Any]:
    vocab_local = cfg.vocab_size // tp
    meta = dict(cfg.raw)
    meta.update({
        "schema": "stator.bundle/v2",
        "family": FAMILY_NAME,
        "family_config_version": 1,
        "tokenizer": {"kind": "hf_bpe_nemochonk"},
        "nemochonk_schema": BUNDLE_SCHEMA,
        "model_family": FAMILY_NAME,
        "tokenizer_kind": "nemochonk_tekken",
        "tp_size": tp,
        "tp_rank": rank,
        "has_mtp": plan.has_mtp,
        "checkpoint_has_mtp": plan.checkpoint_has_mtp,
        "shared_hidden_dim": plan.shared_hidden_dim,
        "vocab_begin": rank * vocab_local,
        "vocab_end": (rank + 1) * vocab_local,
        "mxfp4_quant_kind": QUANT_MXFP4_G32,
        "mxfp4_group_size": MXFP4_BLOCK,
        "source_index_sha256": idx_sha,
    })
    return meta


@dataclass
class _Layout:
    items: list[RegularPlanItem | ExpertPackItem]
    descs: list[df.StatorTensorDesc]
    header: df.StatorHeader
    json_raw: bytes


def _compute_layout(cfg: NemoChonkParams, plan: PackPlan, meta: dict[str, Any], source_sha256: bytes) -> _Layout:
    items: list[RegularPlanItem | ExpertPackItem] = sorted(
        list(plan.regular) + list(plan.experts), key=lambda it: _sort_key(it.name)
    )
    cursor = 0
    descs: list[df.StatorTensorDesc] = []
    for it in items:
        if isinstance(it, RegularPlanItem):
            it.data_offset = df.align_up(cursor, df.STATOR_TENSOR_ALIGN)
            cursor = it.data_offset + it.byte_length
            descs.append(df.StatorTensorDesc(
                name=it.name, dtype=it.out_dtype, quant_kind=df.QuantKind.NONE, shape=it.local_shape,
                data_offset=it.data_offset, byte_length=it.byte_length,
                layout_flags=df.TensorLayoutFlags.ROW_MAJOR, group_size=0,
                aux_offset=0, aux_bytes=0, scalar_scale=1.0, tensor_flags=it.tensor_flags,
            ))
        else:
            it.data_offset = df.align_up(cursor, df.STATOR_TENSOR_ALIGN)
            cursor = it.data_offset + it.byte_length
            it.aux_offset = df.align_up(cursor, df.STATOR_TENSOR_ALIGN)
            cursor = it.aux_offset + it.aux_bytes
            descs.append(df.StatorTensorDesc(
                name=it.name, dtype=df.DTypeId.FP4_E2M1_PACKED, quant_kind=QUANT_MXFP4_G32,
                shape=it.logical_shape, data_offset=it.data_offset, byte_length=it.byte_length,
                layout_flags=df.TensorLayoutFlags.ROW_MAJOR, group_size=MXFP4_BLOCK,
                aux_offset=it.aux_offset, aux_bytes=it.aux_bytes, scalar_scale=1.0,
                tensor_flags=it.tensor_flags,
            ))

    json_raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    table_bytes = len(descs) * df.STATOR_TENSOR_DESC_BYTES
    data_offset = df.align_up(df.STATOR_HEADER_BYTES + table_bytes + len(json_raw), df.STATOR_PAGE_ALIGN)
    data_bytes = df.align_up(cursor, df.STATOR_PAGE_ALIGN)
    header = df.StatorHeader(
        format_version=df.FORMAT_VERSION_V2,
        weight_tier=WEIGHT_TIER_BF16_MXFP4,
        draft_tier=DRAFT_TIER_MTP if plan.has_mtp else DRAFT_TIER_NONE,
        model_family=df.ModelFamily.NEMO_CHONK,
        tokenizer_kind=df.TokenizerKind.NEMOCHONK_TEKKEN,
        num_tensors=len(descs),
        table_offset=df.STATOR_HEADER_BYTES,
        table_bytes=table_bytes,
        json_meta_offset=df.STATOR_HEADER_BYTES + table_bytes,
        json_meta_bytes=len(json_raw),
        data_offset=data_offset,
        data_bytes=data_bytes,
        total_file_bytes=data_offset + data_bytes,
        source_sha256=source_sha256,
        dims=build_dims(cfg),
    )
    return _Layout(items=items, descs=descs, header=header, json_raw=json_raw)


def _bf16_bytes_to_f32_bytes(raw: bytes) -> bytes:
    if len(raw) % 2 != 0:
        raise PackError("BF16 buffer has odd byte length")
    out = bytearray(len(raw) * 2)
    out[2::4] = raw[0::2]
    out[3::4] = raw[1::2]
    return bytes(out)


def _stream_range(fds: _FdCache, path: Path, src_off: int, nbytes: int, out: BinaryIO) -> None:
    src = fds.get(path)
    src.seek(src_off)
    left = nbytes
    while left > 0:
        buf = src.read(min(CHUNK_BYTES, left))
        if not buf:
            raise PackError(f"{path}: unexpected EOF at offset {src_off + (nbytes - left)}")
        out.write(buf)
        left -= len(buf)


def _stream_col_slice_2d(fds: _FdCache, t: SrcTensor, tp: int, rank: int, out: BinaryIO) -> None:
    rows, cols = t.shape
    eb = t.elem_bytes
    row_bytes = cols * eb
    cols_local = cols // tp
    col_off_bytes = rank * cols_local * eb
    col_len_bytes = cols_local * eb
    if tp == 1:
        _stream_range(fds, t.path, t.begin, t.nbytes, out)
        return
    rows_per_chunk = max(1, CHUNK_BYTES // max(1, row_bytes))
    src = fds.get(t.path)
    src.seek(t.begin)
    done = 0
    while done < rows:
        take = min(rows_per_chunk, rows - done)
        chunk = src.read(take * row_bytes)
        if len(chunk) != take * row_bytes:
            raise PackError(f"{t.path}: unexpected EOF reading {t.name}")
        mv = memoryview(chunk)
        buf = bytearray(take * col_len_bytes)
        for r in range(take):
            s0 = r * row_bytes + col_off_bytes
            d0 = r * col_len_bytes
            buf[d0:d0 + col_len_bytes] = mv[s0:s0 + col_len_bytes]
        out.write(buf)
        done += take


def _emit_regular(fds: _FdCache, it: RegularPlanItem, tp: int, rank: int, out: BinaryIO, dest: int) -> None:
    out.seek(dest)
    t = it.src
    if it.cast_f32:
        if it.shard == SHARD_REPLICATE or tp == 1:
            src_off, src_len = t.begin, t.nbytes
        else:
            row_bytes = math.prod(t.shape[1:]) * t.elem_bytes
            rows_local = t.shape[0] // tp
            src_off = t.begin + rank * rows_local * row_bytes
            src_len = rows_local * row_bytes
        src = fds.get(t.path)
        src.seek(src_off)
        raw = src.read(src_len)
        if len(raw) != src_len:
            raise PackError(f"{t.path}: unexpected EOF reading {t.name}")
        out.write(raw if t.dtype == "F32" else _bf16_bytes_to_f32_bytes(raw))
        return

    if it.shard == SHARD_REPLICATE or tp == 1:
        _stream_range(fds, t.path, t.begin, t.nbytes, out)
    elif it.shard == SHARD_ROW:
        row_bytes = math.prod(t.shape[1:]) * t.elem_bytes
        rows_local = t.shape[0] // tp
        _stream_range(fds, t.path, t.begin + rank * rows_local * row_bytes, rows_local * row_bytes, out)
    elif it.shard == SHARD_SEG_ROW:
        row_bytes = math.prod(t.shape[1:]) * t.elem_bytes
        seg_rows = t.shape[0] // it.segments
        local_seg_rows = seg_rows // tp
        for seg in range(it.segments):
            r0 = seg * seg_rows + rank * local_seg_rows
            _stream_range(fds, t.path, t.begin + r0 * row_bytes, local_seg_rows * row_bytes, out)
    elif it.shard == SHARD_COL:
        _stream_col_slice_2d(fds, t, tp, rank, out)
    else:
        raise PackError(f"unsupported shard mode {it.shard}")


def _emit_experts(fds: _FdCache, it: ExpertPackItem, tp: int, rank: int, out: BinaryIO, base: int) -> None:
    # Stream data sequentially across all experts, then aux sequentially across all experts.
    if it.which == "w1":
        # Each expert weight is U8 [I, latent//2], scale is U8 [I, latent//32] -> RowSplit.
        w_row_bytes = it.latent // 2
        s_row_bytes = it.latent // MXFP4_BLOCK
        r0 = rank * it.hidden_local
        w_len = it.hidden_local * w_row_bytes
        s_len = it.hidden_local * s_row_bytes

        out.seek(base + it.data_offset)
        for wt in it.weights:
            _stream_range(fds, wt.path, wt.begin + r0 * w_row_bytes, w_len, out)
        out.seek(base + it.aux_offset)
        for sc in it.scales:
            _stream_range(fds, sc.path, sc.begin + r0 * s_row_bytes, s_len, out)
    else:
        # Each expert weight is U8 [latent, I//2], scale is U8 [latent, I//32] -> ColSplit.
        out.seek(base + it.data_offset)
        for wt in it.weights:
            _stream_col_slice_2d(fds, wt, tp, rank, out)
        out.seek(base + it.aux_offset)
        for sc in it.scales:
            _stream_col_slice_2d(fds, sc, tp, rank, out)


def _maybe_copy_tokenizer(input_dir: Path, output_path: Path, copy_tokenizer: bool) -> bool:
    src = input_dir / "tekken.json"
    dst = output_path.parent / "tekken.json"
    if not src.is_file():
        if copy_tokenizer:
            raise PackError(f"--copy-tokenizer requested but {src} does not exist")
        return False
    if not copy_tokenizer and dst.exists():
        return False
    if src.resolve() == dst.resolve():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def pack(
    input_dir: str | os.PathLike[str],
    output: str | os.PathLike[str],
    *,
    tp: int = 1,
    rank: int = 0,
    include_mtp: bool = True,
    strict: bool = True,
    gdp_householder_rank_major: bool = False,
    copy_tokenizer: bool = False,
) -> df.StatorHeader:
    """Stream Mistral consolidated NemoChonk safetensors -> `.stator` v2 bundle."""
    in_dir, out_path = Path(input_dir), Path(output)
    cfg = load_params(in_dir)
    validate_tp(cfg, tp, rank)
    tensors, idx_raw = index_checkpoint(in_dir)
    plan = _Planner(
        cfg, tp, include_mtp=include_mtp, strict=strict,
        gdp_householder_rank_major=gdp_householder_rank_major,
    ).classify_all(tensors)

    idx_sha = hashlib.sha256(idx_raw).hexdigest() if idx_raw else ""
    src_sha_bytes = bytes.fromhex(idx_sha) if idx_sha else b"\x00" * 32
    meta = build_metadata(cfg, plan, tp, rank, idx_sha)
    layout = _compute_layout(cfg, plan, meta, src_sha_bytes)
    base = layout.header.data_offset

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(out_path.name + ".part")
    try:
        with _FdCache() as fds, tmp.open("wb") as f:
            f.write(layout.header.pack())
            for desc in layout.descs:
                f.write(desc.pack(df.FORMAT_VERSION_V2))
            f.write(layout.json_raw)
            if f.tell() < base:
                f.write(b"\x00" * (base - f.tell()))
            for it in layout.items:
                if isinstance(it, RegularPlanItem):
                    _emit_regular(fds, it, tp, rank, f, base + it.data_offset)
                else:
                    _emit_experts(fds, it, tp, rank, f, base)
            if f.tell() < layout.header.total_file_bytes:
                f.seek(layout.header.total_file_bytes - 1)
                f.write(b"\x00")
        os.replace(tmp, out_path)
    finally:
        if tmp.exists():
            tmp.unlink()

    _maybe_copy_tokenizer(in_dir, out_path, copy_tokenizer)
    return layout.header


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input_dir", help="Mistral consolidated checkpoint dir (params.json + consolidated*.safetensors)")
    ap.add_argument("-o", "--output", required=True, help="output .stator bundle path")
    ap.add_argument("--tp", type=int, default=1, help="tensor-parallel size (1 or 2, default 1)")
    ap.add_argument("--rank", type=int, default=0, help="tensor-parallel rank in [0, tp) (default 0)")
    ap.add_argument("--no-mtp", action="store_true", help="skip MTP tensors even if present in checkpoint")
    ap.add_argument("--skip-unknown", action="store_true", help="drop unclaimed tensors instead of failing")
    ap.add_argument("--gdp-householder-rank-major", action="store_true",
                    help="use segmented row split for [H_r][heads][d] GDP Householder tensors")
    ap.add_argument("--copy-tokenizer", action="store_true",
                    help="always copy tekken.json next to output bundle (auto-copied if absent)")
    args = ap.parse_args(argv)
    try:
        h = pack(
            args.input_dir,
            args.output,
            tp=args.tp,
            rank=args.rank,
            include_mtp=not args.no_mtp,
            strict=not args.skip_unknown,
            gdp_householder_rank_major=args.gdp_householder_rank_major,
            copy_tokenizer=args.copy_tokenizer,
        )
        print(f"wrote {args.output}: {h.num_tensors} tensors, {h.total_file_bytes} bytes "
              f"(tp={args.tp}, rank={args.rank}, draft_tier={h.draft_tier})")
    except PackError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
