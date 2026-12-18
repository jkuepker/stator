"""Muse-Glimmer-1.5-30B-NVFP4 (HF safetensors, ModelOpt NVFP4) -> single-file `.stator` v2 bundle (text-only v1).

Contract: docs/plans/2026-12-18-muse-glimmer-15-contract.md.  Streaming + stdlib-only for packing (safetensors headers
are parsed by hand; payloads are copied in 8 MiB chunks, never a whole shard in RAM).  numpy is needed only for
`--verify-nvfp4-dequant`.

Skipped (text-only v1): `model.vision_tower.*`, `model.vision_adapter.*`, `model.vision_projection.*`.
Header: STATOR01 v2, `ModelFamily.MUSE_GLIMMER` (4), `TokenizerKind.MUSE_GLIMMER_HF_JSON` (5), `weight_tier = 1`.

Canonical tensor names (HF prefix `model.language_model.` stripped; `lm_head.weight` is top-level in HF):

    embed_tokens.weight                                 NVFP4_G16   [V, H]
    lm_head.weight                                      NVFP4_G16   [V, H]
    norm.weight                                         BF16        [H]  standard RMSNorm (x * w)
    layers.{l}.input_layernorm.weight                   BF16        [H]  centered RMSNorm (x * (1 + w)), eps 1e-5
    layers.{l}.post_attention_layernorm.weight          BF16        [H]  centered, eps post_norm_eps (1e-8)
    layers.{l}.pre_feedforward_layernorm.weight         BF16        [H]  centered, eps 1e-5
    layers.{l}.post_feedforward_layernorm.weight        BF16        [H]  centered, eps post_norm_eps (1e-8)
    layers.{l}.self_attn.{q,k,v,o,gate}_proj.weight     NVFP4_G16
    layers.{l}.mlp.{gate,up,down}_proj.weight           NVFP4_G16

NVFP4_G16 tensor encoding (one descriptor per linear; HF `.weight_scale` / `.weight_scale_2` are folded in):
    dtype        = FP4_E2M1_PACKED (11), quant_kind = NVFP4_G16 (1), group_size = 16, layout ROW_MAJOR
    shape        = (N, K) logical;  data = HF U8 [N, K/2] verbatim (low nibble = even k, high nibble = odd k)
    aux          = HF F8_E4M3 [N, K/16] block scales verbatim
    scalar_scale = weight_scale_2 (HF F32 shape [1] or scalar [] -> one float)
    w[n,k] = e2m1(q[n,k]) * e4m3(aux[n,k//16]) * scalar_scale          (checked by --verify-nvfp4-dequant)
`input_scale` (MLP linears, optional W4A4) is stored as `json_meta["input_scales"][canonical_name]` (float).

Layer masks: `local_layer_mask` / `nvfp4_layer_mask` are u32 but L = 52, so bits 0..31 live in the dims field and bits
32..63 in dims `reserved[0]` / `reserved[1]`; the full values are also in json_meta (`local_layer_mask_u64`).
Per-tensor XXH64 checksums and model_fp are left zero (recorded in json_meta["hashes"]).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import struct
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from tools.common import stator_format as df

FAMILY_NAME = "muse_glimmer"
BUNDLE_SCHEMA = "stator.muse_glimmer/v1"
NVFP4_GROUP = 16
CHUNK_BYTES = 8 << 20
WEIGHT_TIER_NVFP4 = 1

VISION_PREFIXES = ("model.vision_tower.", "model.vision_adapter.", "model.vision_projection.")
LM_PREFIX = "model.language_model."

E2M1_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0)

CANONICAL_SCHEMA = [
    "embed_tokens.weight", "lm_head.weight", "norm.weight",
    "layers.{l}.input_layernorm.weight", "layers.{l}.post_attention_layernorm.weight",
    "layers.{l}.pre_feedforward_layernorm.weight", "layers.{l}.post_feedforward_layernorm.weight",
    "layers.{l}.self_attn.q_proj.weight", "layers.{l}.self_attn.k_proj.weight",
    "layers.{l}.self_attn.v_proj.weight", "layers.{l}.self_attn.o_proj.weight",
    "layers.{l}.self_attn.gate_proj.weight",
    "layers.{l}.mlp.gate_proj.weight", "layers.{l}.mlp.up_proj.weight", "layers.{l}.mlp.down_proj.weight",
]

_LAYER = r"layers\.(?P<l>\d+)\."
_NORM_RE = re.compile(r"^(layers\.\d+\.(input_layernorm|post_attention_layernorm|pre_feedforward_layernorm|"
                      r"post_feedforward_layernorm)|norm)\.weight$")
_LINEAR_RE = re.compile(r"^(embed_tokens|lm_head|layers\.\d+\.(self_attn\.(q|k|v|o|gate)_proj|mlp\.(gate|up|down)_proj))"
                        r"\.(?P<sfx>weight|weight_scale|weight_scale_2|input_scale)$")
_IGNORED_RE = re.compile(r"(^|\.)(rotary_emb\.|inv_freq$)")
_LAYER_IDX_RE = re.compile(r"^layers\.(\d+)\.")

ST_DTYPES: dict[str, tuple[int, int]] = {
    "F32": (df.DTypeId.F32, 4), "BF16": (df.DTypeId.BF16, 2), "F16": (df.DTypeId.F16, 2),
    "U8": (df.DTypeId.U8, 1), "I8": (df.DTypeId.I8, 1), "I32": (df.DTypeId.I32, 4),
    "F8_E4M3": (df.DTypeId.FP8_E4M3, 1),
}


class PackError(ValueError):
    """Invalid checkpoint / unsupported shape / bad option."""


# ---------------------------------------------------------------------------
# NVFP4 codecs (stdlib)
# ---------------------------------------------------------------------------
def e2m1_encode(v: float) -> int:
    """Nearest E2M1 code (sign-magnitude) for a float."""
    sign = 8 if (v < 0 or (v == 0 and math.copysign(1.0, v) < 0)) else 0
    a = abs(v)
    best, bd = 0, float("inf")
    for i in range(8):
        d = abs(a - E2M1_LUT[i])
        if d < bd:
            best, bd = i, d
    return sign | best


def pack_nibbles(codes: Sequence[int]) -> bytes:
    """4-bit codes -> bytes; low nibble = even index, high nibble = odd index."""
    if len(codes) % 2:
        raise ValueError("odd number of nibbles")
    return bytes((codes[i] & 0xF) | ((codes[i + 1] & 0xF) << 4) for i in range(0, len(codes), 2))


def unpack_nibbles(data: bytes) -> list[int]:
    out: list[int] = []
    for b in data:
        out.append(b & 0xF)
        out.append(b >> 4)
    return out


def e4m3_decode(b: int) -> float:
    s = -1.0 if b & 0x80 else 1.0
    e, m = (b >> 3) & 0xF, b & 7
    if e == 15 and m == 7:
        return float("nan")
    if e == 0:
        return s * (m / 8.0) * 2.0 ** -6
    return s * (1.0 + m / 8.0) * 2.0 ** (e - 7)


def e4m3_encode(v: float) -> int:
    """Nearest finite E4M3 code (test helper)."""
    sign = 0x80 if v < 0 else 0
    a = abs(v)
    best, bd = 0, float("inf")
    for c in range(0x7F):  # 0x7F is NaN
        d = abs(e4m3_decode(c) - a)
        if d < bd:
            best, bd = c, d
    return sign | best


# ---------------------------------------------------------------------------
# safetensors
# ---------------------------------------------------------------------------
@dataclass
class SrcTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    path: Path
    begin: int   # absolute file offset
    nbytes: int

    @property
    def numel(self) -> int:
        return math.prod(self.shape)


def read_safetensors_header(path: Path) -> list[SrcTensor]:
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
    out = []
    for name, v in hdr.items():
        if name == "__metadata__":
            continue
        dt = v["dtype"]
        if dt not in ST_DTYPES:
            raise PackError(f"{path}: tensor {name}: unsupported dtype {dt}")
        shape = tuple(int(x) for x in v["shape"])
        b, e = (int(x) for x in v["data_offsets"])
        if e - b != ST_DTYPES[dt][1] * math.prod(shape) or b < 0 or base + e > size:
            raise PackError(f"{path}: tensor {name}: data_offsets inconsistent with shape/dtype/file size")
        out.append(SrcTensor(name, dt, shape, path, base + b, e - b))
    return out


def read_bytes(t: SrcTensor) -> bytes:
    with open(t.path, "rb") as f:
        f.seek(t.begin)
        return f.read(t.nbytes)


def read_scalar_f32(t: SrcTensor) -> float:
    """`weight_scale_2` / `input_scale`: F32 scalar `[]` or `[1]` -> float."""
    if t.dtype != "F32" or t.numel != 1:
        raise PackError(f"{t.name}: expected a single F32 value (shape [] or [1]), got {t.dtype}{list(t.shape)}")
    return struct.unpack("<f", read_bytes(t))[0]


def index_checkpoint(input_dir: Path) -> tuple[dict[str, SrcTensor], bytes]:
    """Map tensor name -> SrcTensor via model.safetensors.index.json (or a lone model.safetensors)."""
    idx = input_dir / "model.safetensors.index.json"
    if idx.exists():
        raw = idx.read_bytes()
        wm = json.loads(raw.decode("utf-8")).get("weight_map")
        if not isinstance(wm, dict):
            raise PackError(f"{idx}: missing weight_map")
        shards = sorted(set(wm.values()))
    elif (input_dir / "model.safetensors").exists():
        raw, wm, shards = b"", None, ["model.safetensors"]
    else:
        raise PackError(f"{input_dir}: no model.safetensors.index.json / model.safetensors")
    tensors: dict[str, SrcTensor] = {}
    for sh in shards:
        for t in read_safetensors_header(input_dir / sh):
            if t.name in tensors:
                raise PackError(f"duplicate tensor {t.name}")
            if wm is not None and wm.get(t.name) != sh:
                raise PackError(f"{t.name}: found in {sh} but index says {wm.get(t.name)}")
            tensors[t.name] = t
    if wm is not None:
        missing = sorted(set(wm) - set(tensors))
        if missing:
            raise PackError(f"index lists tensors absent from shards: {missing[:5]}")
    return tensors, raw


# ---------------------------------------------------------------------------
# Config / metadata
# ---------------------------------------------------------------------------
DEFAULT_CFG: dict[str, Any] = {
    "vocab_size": 202048, "hidden_size": 6656, "num_hidden_layers": 52, "num_attention_heads": 32,
    "num_key_value_heads": 2, "head_dim": 128, "sliding_window": 2048, "intermediate_size": 19968,
    "rms_norm_eps": 1e-5, "post_norm_eps": 1e-8, "final_logit_softcapping": 20.0, "rope_theta": 500000.0,
    "qk_scale_factor": 3.87, "output_multiplier": 0.19611613513818404,
    "bos_token_id": 200000, "eos_token_id": 200001, "eom_token_id": 200007, "eot_token_id": 200008,
    "pad_token_id": 200018, "start_token_id": 200022, "message_token_id": 200023,
    "max_position_embeddings": 1048576,
}


def load_config(input_dir: Path, overrides: Optional[dict[str, Any]] = None) -> dict[str, Any]:
    """Contract defaults, overridden by config.json (nested `text_config` flattened on top), then `overrides`."""
    cfg = dict(DEFAULT_CFG)
    p = input_dir / "config.json"
    if p.exists():
        raw = json.loads(p.read_text())
        cfg.update({k: v for k, v in raw.items() if k != "text_config"})
        cfg.update(raw.get("text_config") or {})
    cfg.update(overrides or {})
    return cfg


def derive_layer_info(cfg: dict[str, Any], num_layers: int) -> tuple[list[str], list[float]]:
    lt = cfg.get("layer_types")
    if not lt:
        lt = ["full_attention" if l % 4 == 3 else "sliding_attention" for l in range(num_layers)]
    if len(lt) != num_layers:
        raise PackError(f"layer_types has {len(lt)} entries, expected {num_layers}")
    theta = float(cfg["rope_theta"])
    lrt = cfg.get("layer_rope_theta")
    if not lrt:
        lrt = [0.0 if t == "full_attention" else theta for t in lt]  # NoPE on full layers
    if len(lrt) != num_layers:
        raise PackError(f"layer_rope_theta has {len(lrt)} entries, expected {num_layers}")
    return list(lt), [float(x) for x in lrt]


def build_dims(cfg: dict[str, Any], layer_types: list[str]) -> df.StatorModelDims:
    L = len(layer_types)
    local = sum(1 << l for l, t in enumerate(layer_types) if t != "full_attention")
    allmask = (1 << L) - 1
    M = 0xFFFFFFFF
    vocab = int(cfg["vocab_size"])
    return df.StatorModelDims.from_fields(
        reserved=((local >> 32) & M, (allmask >> 32) & M, 0, 0, 0, 0, 0, 0),
        vocab_size_padded=vocab, vocab_size_real=vocab, hidden_size=int(cfg["hidden_size"]), num_layers=L,
        num_q_heads=int(cfg["num_attention_heads"]), num_kv_heads=int(cfg["num_key_value_heads"]),
        head_dim=int(cfg["head_dim"]), sliding_window=int(cfg["sliding_window"]),
        intermediate_size=int(cfg["intermediate_size"]),
        local_layer_mask=local & M, nvfp4_layer_mask=allmask & M, mxfp8_layer_mask=0,
        rms_norm_eps=float(cfg["rms_norm_eps"]), final_logit_softcap=float(cfg["final_logit_softcapping"]),
    )


# ---------------------------------------------------------------------------
# Plan
# ---------------------------------------------------------------------------
@dataclass
class PlanItem:
    name: str                       # canonical
    kind: str                       # "nvfp4" | "bf16"
    shape: tuple[int, ...]          # logical (N, K) for nvfp4
    main: SrcTensor
    scale: Optional[SrcTensor] = None
    scalar_scale: float = 1.0
    input_scale: Optional[float] = None
    data_offset: int = 0
    aux_offset: int = 0


def canonical_name(src: str) -> Optional[str]:
    if src.startswith(LM_PREFIX):
        return src[len(LM_PREFIX):]
    if src.startswith("lm_head."):
        return src
    return None


def sort_key(name: str) -> tuple[int, int, str]:
    m = _LAYER_IDX_RE.match(name)
    if name.startswith("embed_tokens"):
        return (0, 0, name)
    if m:
        return (1, int(m.group(1)), name)
    return (2, 0 if name.startswith("norm") else 1, name)


def plan_items(tensors: dict[str, SrcTensor], num_layers: int, *, skip_unknown: bool = False) -> list[PlanItem]:
    groups: dict[str, dict[str, SrcTensor]] = {}
    norms: dict[str, SrcTensor] = {}
    unknown: list[str] = []
    for src, t in tensors.items():
        if src.startswith(VISION_PREFIXES):
            continue
        cn = canonical_name(src)
        if cn is None:
            unknown.append(src)
            continue
        m = _LINEAR_RE.match(cn)
        if m:
            groups.setdefault(cn[: -len(m.group("sfx")) - 1], {})[m.group("sfx")] = t
        elif _NORM_RE.match(cn):
            norms[cn] = t
        elif _IGNORED_RE.search(cn):
            continue
        else:
            unknown.append(src)
    if unknown and not skip_unknown:
        raise PackError(f"unrecognised tensors (use --skip-unknown to drop): {sorted(unknown)[:8]}")

    items: list[PlanItem] = []
    for base, g in groups.items():
        name = base + ".weight"
        miss = [s for s in ("weight", "weight_scale", "weight_scale_2") if s not in g]
        if miss:
            raise PackError(f"{base}: missing {miss}")
        w, s = g["weight"], g["weight_scale"]
        if w.dtype != "U8" or len(w.shape) != 2:
            raise PackError(f"{name}: weight must be U8 [N, K/2], got {w.dtype}{list(w.shape)}")
        n, kh = w.shape
        k = kh * 2
        if k % NVFP4_GROUP:
            raise PackError(f"{name}: K={k} not divisible by {NVFP4_GROUP}")
        if s.dtype != "F8_E4M3" or s.shape != (n, k // NVFP4_GROUP):
            raise PackError(f"{name}: weight_scale must be F8_E4M3 [{n}, {k // NVFP4_GROUP}], "
                            f"got {s.dtype}{list(s.shape)}")
        isc = read_scalar_f32(g["input_scale"]) if "input_scale" in g else None
        items.append(PlanItem(name, "nvfp4", (n, k), w, s, read_scalar_f32(g["weight_scale_2"]), isc))
    for cn, t in norms.items():
        if t.dtype != "BF16" or len(t.shape) != 1:
            raise PackError(f"{cn}: norm must be BF16 [H], got {t.dtype}{list(t.shape)}")
        items.append(PlanItem(cn, "bf16", t.shape, t))
    items.sort(key=lambda i: sort_key(i.name))

    have = {i.name for i in items}
    need = ["embed_tokens.weight", "lm_head.weight", "norm.weight"]
    for l in range(num_layers):
        need += [x.replace("{l}", str(l)) for x in CANONICAL_SCHEMA[3:]]
    missing = [n for n in need if n not in have]
    if missing:
        raise PackError(f"missing {len(missing)} required tensors, e.g. {missing[:5]}")
    extra = sorted({int(m.group(1)) for i in items for m in [_LAYER_IDX_RE.match(i.name)]
                    if m and int(m.group(1)) >= num_layers})
    if extra:
        raise PackError(f"checkpoint has layers beyond num_hidden_layers={num_layers}: {extra[:5]}")
    return items


def build_metadata(items: list[PlanItem], cfg: dict[str, Any], layer_types: list[str], lrt: list[float],
                   source_index_sha256: str) -> dict[str, Any]:
    local = sum(1 << l for l, t in enumerate(layer_types) if t != "full_attention")
    return {
        "schema": {
            "name": BUNDLE_SCHEMA, "family": FAMILY_NAME, "tokenizer_kind": "muse_glimmer_hf_json",
            "tensor_names": CANONICAL_SCHEMA,
            "nvfp4_encoding": {
                "dtype": "FP4_E2M1_PACKED", "quant_kind": "NVFP4_G16", "group_size": NVFP4_GROUP,
                "shape": "logical [N, K]; main bytes U8 [N, K/2] (low nibble = even k)",
                "aux": "F8_E4M3 [N, K/16] block scales", "scalar_scale": "weight_scale_2 (F32)",
                "dequant": "e2m1 * e4m3(aux[n, k//16]) * scalar_scale",
            },
            "norms": "BF16 verbatim; norm.weight standard (x*w), layer norms centered (x*(1+w))",
            "skipped_prefixes": list(VISION_PREFIXES),
        },
        "vocab_size": int(cfg["vocab_size"]),
        "hidden_size": int(cfg["hidden_size"]),
        "num_attention_heads": int(cfg["num_attention_heads"]),
        "num_key_value_heads": int(cfg["num_key_value_heads"]),
        "head_dim": int(cfg["head_dim"]),
        "sliding_window": int(cfg["sliding_window"]),
        "intermediate_size": int(cfg["intermediate_size"]),
        "output_multiplier": float(cfg["output_multiplier"]),
        "qk_scale_factor": float(cfg["qk_scale_factor"]),
        "post_norm_eps": float(cfg["post_norm_eps"]),
        "rms_norm_eps": float(cfg["rms_norm_eps"]),
        "final_logit_softcap": float(cfg["final_logit_softcapping"]),
        "rope_theta": float(cfg["rope_theta"]),
        "max_position_embeddings": int(cfg["max_position_embeddings"]),
        "num_layers": len(layer_types),
        "layer_types": layer_types,
        "layer_rope_theta": lrt,
        "local_layer_mask_u64": local,
        "bos_token_id": int(cfg["bos_token_id"]), "eos_token_id": int(cfg["eos_token_id"]),
        "eom_token_id": int(cfg["eom_token_id"]), "eot_token_id": int(cfg["eot_token_id"]),
        "pad_token_id": int(cfg["pad_token_id"]), "start_token_id": int(cfg["start_token_id"]),
        "message_token_id": int(cfg["message_token_id"]),
        "dflash_mask_token_id": int(cfg.get("dflash_mask_token_id", 201818)),
        "input_scales": {i.name: i.input_scale for i in items if i.input_scale is not None},
        "hashes": {"tensor_xxh64": "zero", "model_fp": "zero"},
        "source_index_sha256": source_index_sha256,
    }


@dataclass
class Layout:
    descs: list[df.StatorTensorDesc]
    header: df.StatorHeader
    json_raw: bytes


def compute_layout(items: list[PlanItem], dims: df.StatorModelDims, meta: dict[str, Any],
                   source_sha256: bytes) -> Layout:
    cursor = 0
    descs = []
    for it in items:
        it.data_offset = df.align_up(cursor, df.STATOR_TENSOR_ALIGN)
        cursor = it.data_offset + it.main.nbytes
        aux_off = aux_bytes = 0
        if it.scale is not None:
            it.aux_offset = aux_off = df.align_up(cursor, df.STATOR_TENSOR_ALIGN)
            aux_bytes = it.scale.nbytes
            cursor = aux_off + aux_bytes
        nv = it.kind == "nvfp4"
        descs.append(df.StatorTensorDesc(
            name=it.name, dtype=df.DTypeId.FP4_E2M1_PACKED if nv else df.DTypeId.BF16,
            quant_kind=df.QuantKind.NVFP4_G16 if nv else df.QuantKind.NONE, shape=tuple(it.shape),
            data_offset=it.data_offset, byte_length=it.main.nbytes, group_size=NVFP4_GROUP if nv else 0,
            aux_offset=aux_off, aux_bytes=aux_bytes, scalar_scale=it.scalar_scale))
    json_raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    table_bytes = len(items) * df.STATOR_TENSOR_DESC_BYTES
    data_offset = df.align_up(df.STATOR_HEADER_BYTES + table_bytes + len(json_raw), df.STATOR_PAGE_ALIGN)
    data_bytes = df.align_up(cursor, df.STATOR_PAGE_ALIGN)
    header = df.StatorHeader(
        format_version=df.FORMAT_VERSION_V2, weight_tier=WEIGHT_TIER_NVFP4,
        model_family=df.ModelFamily.MUSE_GLIMMER, tokenizer_kind=df.TokenizerKind.MUSE_GLIMMER_HF_JSON,
        num_tensors=len(items), table_offset=df.STATOR_HEADER_BYTES, table_bytes=table_bytes,
        json_meta_offset=df.STATOR_HEADER_BYTES + table_bytes, json_meta_bytes=len(json_raw),
        data_offset=data_offset, data_bytes=data_bytes, total_file_bytes=data_offset + data_bytes,
        source_sha256=source_sha256, dims=dims)
    return Layout(descs, header, json_raw)


def _copy(src: SrcTensor, out, dest: int) -> None:
    out.seek(dest)
    with open(src.path, "rb") as f:
        f.seek(src.begin)
        left = src.nbytes
        while left:
            buf = f.read(min(CHUNK_BYTES, left))
            if not buf:
                raise PackError(f"{src.path}: unexpected EOF reading {src.name}")
            out.write(buf)
            left -= len(buf)


def pack(input_dir: str | os.PathLike[str], output: str | os.PathLike[str], *,
         overrides: Optional[dict[str, Any]] = None, skip_unknown: bool = False) -> df.StatorHeader:
    input_dir, output = Path(input_dir), Path(output)
    tensors, idx_raw = index_checkpoint(input_dir)
    cfg = load_config(input_dir, overrides)
    layer_types, lrt = derive_layer_info(cfg, int(cfg["num_hidden_layers"]))
    items = plan_items(tensors, len(layer_types), skip_unknown=skip_unknown)
    idx_sha = hashlib.sha256(idx_raw).hexdigest() if idx_raw else ""
    meta = build_metadata(items, cfg, layer_types, lrt, idx_sha)
    lay = compute_layout(items, build_dims(cfg, layer_types), meta,
                         bytes.fromhex(idx_sha) if idx_sha else b"\x00" * 32)
    base = lay.header.data_offset
    output.parent.mkdir(parents=True, exist_ok=True)
    tmp = output.with_name(output.name + ".part")
    try:
        with tmp.open("wb") as f:
            f.write(lay.header.pack())
            for d in lay.descs:
                f.write(d.pack(df.FORMAT_VERSION_V2))
            f.write(lay.json_raw)
            f.write(b"\x00" * (base - f.tell()))
            for it in items:
                _copy(it.main, f, base + it.data_offset)
                if it.scale is not None:
                    _copy(it.scale, f, base + it.aux_offset)
            f.seek(lay.header.total_file_bytes - 1)
            f.write(b"\x00")
        os.replace(tmp, output)
    finally:
        if tmp.exists():
            tmp.unlink()
    return lay.header


# ---------------------------------------------------------------------------
# --verify-nvfp4-dequant
# ---------------------------------------------------------------------------
def dequant_rows(it: PlanItem, rows: int, *, apply_scale2: bool = True):
    """Decode the first `rows` rows of an NVFP4 item to a float32 numpy array [rows, K]."""
    import numpy as np
    n, k = it.shape
    rows = min(rows, n)
    with open(it.main.path, "rb") as f:
        f.seek(it.main.begin)
        q = np.frombuffer(f.read(rows * k // 2), dtype=np.uint8).reshape(rows, k // 2)
    with open(it.scale.path, "rb") as f:
        f.seek(it.scale.begin)
        s = np.frombuffer(f.read(rows * k // NVFP4_GROUP), dtype=np.uint8).reshape(rows, k // NVFP4_GROUP)
    lut = np.array(E2M1_LUT, dtype=np.float32)
    codes = np.empty((rows, k), dtype=np.float32)
    codes[:, 0::2] = lut[q & 0xF]
    codes[:, 1::2] = lut[q >> 4]
    e4 = np.array([e4m3_decode(i) for i in range(256)], dtype=np.float32)
    w = codes * np.repeat(e4[s], NVFP4_GROUP, axis=1)
    return w * np.float32(it.scalar_scale) if apply_scale2 else w


def verify_dequant(items: list[PlanItem], layers: Sequence[int], rows: int = 64, out=None) -> bool:
    """Print decoded weight std/min/max/nonfinite; False if any tensor is non-finite or std is implausible."""
    import numpy as np
    out = out or sys.stdout
    prefixes = tuple(f"layers.{l}." for l in layers)
    ok = True
    for it in items:
        if it.kind != "nvfp4" or not (it.name.startswith(prefixes) or it.name in ("embed_tokens.weight", "lm_head.weight")):
            continue
        w = dequant_rows(it, rows)
        fin = np.isfinite(w)
        nonfinite = int((~fin).sum())
        std = float(np.std(w[fin])) if fin.any() else float("nan")
        raw_std = float(np.std(dequant_rows(it, rows, apply_scale2=False)[fin])) if fin.any() else float("nan")
        good = nonfinite == 0 and 1e-3 <= std <= 1.0
        ok &= good
        lo, hi = (float(w[fin].min()), float(w[fin].max())) if fin.any() else (float("nan"),) * 2
        print(f"{it.name}: rows={w.shape[0]} scale2={it.scalar_scale:.6g} std={std:.6g} (no-scale2 std={raw_std:.6g}) "
              f"min={lo:.6g} max={hi:.6g} nonfinite={nonfinite} "
              f"{'OK' if good else 'SUSPECT (expected std ~0.01..0.05)'}", file=out)
    return ok


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("input_dir", help="HF checkpoint dir (model.safetensors.index.json + config.json)")
    ap.add_argument("-o", "--output", help="output .stator path (omit with --verify-nvfp4-dequant for verify-only)")
    ap.add_argument("--verify-nvfp4-dequant", action="store_true",
                    help="print decoded std/min/max/nonfinite for sample layers (checks the weight_scale_2 convention)")
    ap.add_argument("--verify-layers", default="0,25,51", help="comma-separated layers to sample (default 0,25,51)")
    ap.add_argument("--verify-rows", type=int, default=64)
    ap.add_argument("--skip-unknown", action="store_true", help="drop unrecognised text tensors instead of failing")
    a = ap.parse_args(argv)
    if not a.output and not a.verify_nvfp4_dequant:
        ap.error("need --output and/or --verify-nvfp4-dequant")
    try:
        if a.verify_nvfp4_dequant:
            tensors, _ = index_checkpoint(Path(a.input_dir))
            cfg = load_config(Path(a.input_dir))
            items = plan_items(tensors, int(cfg["num_hidden_layers"]), skip_unknown=a.skip_unknown)
            layers = [int(x) for x in a.verify_layers.split(",") if x]
            if not verify_dequant(items, layers, a.verify_rows):
                print("WARNING: suspicious dequant statistics", file=sys.stderr)
        if a.output:
            h = pack(a.input_dir, a.output, skip_unknown=a.skip_unknown)
            print(f"wrote {a.output}: {h.num_tensors} tensors, {h.total_file_bytes} bytes")
    except PackError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
