"""Qwen4 `.stator` v2 packer (contract §1.2-§1.4, §5.6, §7.1).

Packs a Hugging Face `Qwen4-35B-A3B-FP8` checkpoint (or the `tools/eval/qwen4_tiny.py` fixture) into one
`.stator` v2 bundle (`STATOR01` magic; `--magic DYNAMO01` emits the legacy magic) via
`tools/common/stator_format.py`:

  * routed experts (`*.mlp.experts.{e}.{gate,up,down}_proj.weight`, trunk + `mtp.layers.0`) ->
    `QuantKind::FP8_Block128` E4M3 **verbatim**, with the F32 `weight_scale_inv` `[N/128, K/128]` as the
    aux companion (multiplicative, `group_size = 128`, no tail blocks: `N % 128 == K % 128 == 0` asserted);
  * every other tensor **verbatim** (BF16 dense / norms / HC / GDN / attention / QSA / router / shared expert /
    `embed_tokens` / `lm_head` / MTP dense).  Norm weights stay raw BF16 `w`; `(1 + w)` is NEVER folded;
  * the 128 PLE n-gram shards -> ONE contiguous `[160,003,584, 128]` `FP8_Embedding` tensor in the **unwired**
    slab (`kTensorUnwired`), `scalar_scale = 0.005126953125f` (BF16 `0x3BA8` asserted).  The 2 B BF16
    `weight_scale` itself and the I64 hash buffers (asserted against `ple_pack` constants, stored as U64 --
    `DTypeId` has no I64; all values are non-negative so the bits are identical) stay in the wired slab;
  * `mtp.*` tensors flagged `kTensorMtpModule`, laid out contiguously at the **tail** of the wired slab
    (`--no-mtp` drops them);
  * `model.visual.*` skipped (text-only);
  * per-tensor XXH64 (seed 0, data payload only -- what the C++ bundle loader verifies) and a BLAKE3 `model_fp`.

Byte accounting (`--dry-run`): raw payload bytes (`sum byte_length + aux_bytes`) per class must equal, for the
real 35B checkpoint, **37,870,823,962 B** wired trunk (incl. the 2 B PLE `weight_scale`), **+912,139,776 B**
MTP and **20,480,458,752 B** unwired.  Slab bytes (128 B tensor / 16 KiB slab alignment) are reported
separately.  `--index-only` re-derives every shape/dtype from `config.json` + tensor names alone and checks
`sum == model.safetensors.index.json` `total_size`.

The writer streams payloads straight from the safetensors files (no 58 GB in RAM).  Its layout is computed by
`stator_format._layout_slab` with exactly `_write_bundle`'s section arithmetic; the test suite proves it is
byte-identical to `stator_format.write_v2_bundle` on the tiny fixture.

JSON metadata keys (`/family`, `/family_config_version`, `/dims/*`, `/tokenizer/*`, `/ple/*`, `/mtp/included`)
are parsed by the C++ side (`qwen4_config.cpp` / `json_meta.cpp`) and MUST NOT be renamed.
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import struct
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterator, Mapping, Sequence

import numpy as np

from tools.common import stator_format as df
from tools.packers.qwen4 import ple_pack

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
LM = "model.language_model."
VISUAL_PREFIX = "model.visual."
MTP_PREFIX = "mtp."
FP8_BLOCK = 128
CHUNK_BYTES = 64 * 1024 * 1024
# The C++ json_meta loader (ported from dynamo) requires exactly this v2 schema string; do not rename
# until the C++ constant `kBundleJsonSchemaV2` is renamed in the same change.
BUNDLE_SCHEMA_V2 = "dynamo.bundle/v2"

# safetensors dtype -> (DTypeId, element bytes).  I64 has no DTypeId: stored as U64 (asserted >= 0).
ST_DTYPES: dict[str, tuple[int, int]] = {
    "BF16": (df.DTypeId.BF16, 2),
    "F16": (df.DTypeId.F16, 2),
    "F32": (df.DTypeId.F32, 4),
    "F8_E4M3": (df.DTypeId.FP8_E4M3, 1),
    "I64": (df.DTypeId.U64, 8),
    "I32": (df.DTypeId.I32, 4),
    "U8": (df.DTypeId.U8, 1),
}
ST_ITEMSIZE = {k: v[1] for k, v in ST_DTYPES.items()}


@dataclass(frozen=True)
class Qwen4ByteBudget:
    """Exact budgets from contract §1.3-§1.4 / roadmap §5.6 (raw payload bytes, not slab bytes)."""

    total_size: int = 60_156_564_986
    num_keys: int = 64_361
    wired_trunk: int = 37_870_823_962
    wired_mtp: int = 912_139_776
    unwired: int = 20_480_458_752
    visual_bytes: int = 893_142_496
    visual_count: int = 333
    mtp_count: int = 1_565


QWEN4_35B = Qwen4ByteBudget()


# ---------------------------------------------------------------------------
# Config
# ---------------------------------------------------------------------------
def load_config(model_dir: str | os.PathLike[str]) -> dict[str, Any]:
    return json.loads((Path(model_dir) / "config.json").read_text())


def text_config_of(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("text_config", cfg))


def quant_config_of(cfg: Mapping[str, Any]) -> dict[str, Any]:
    return dict(cfg.get("quantization_config") or text_config_of(cfg).get("quantization_config") or {})


def is_qwen4_35b_config(tc: Mapping[str, Any]) -> bool:
    return (
        tc.get("hidden_size") == 2048 and tc.get("num_hidden_layers") == 40 and tc.get("num_experts") == 256
        and tc.get("vocab_size") == 248320 and tc.get("hc_count") == 4
    )


def mtp_layer_types(tc: Mapping[str, Any]) -> list[str]:
    mtp = tc.get("mtp") or {}
    n = int(tc.get("mtp_num_hidden_layers", mtp.get("num_hidden_layers", 0)) or 0)
    lt = list(mtp.get("layer_types") or ["full_attention"] * n)
    return lt[:n]


def _is_full(layer_type: str) -> bool:
    return layer_type in ("full_attention", "indexed_attention")


# ---------------------------------------------------------------------------
# safetensors scanning (header-only; payloads are referenced, never loaded)
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SrcTensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    path: Path
    offset: int  # absolute byte offset of the payload in `path`
    nbytes: int


def read_safetensors_header(path: str | os.PathLike[str]) -> tuple[dict[str, Any], int, bytes]:
    """Returns (header json, absolute data base offset, raw header bytes incl. the 8 B length)."""
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise ValueError(f"{path}: truncated safetensors header")
        (n,) = struct.unpack("<Q", raw_len)
        raw = f.read(n)
    if len(raw) != n:
        raise ValueError(f"{path}: truncated safetensors header")
    return json.loads(raw), 8 + n, raw_len + raw


@dataclass
class Checkpoint:
    model_dir: Path
    config: dict[str, Any]
    weight_map: dict[str, str]           # name -> file (index or single-file)
    total_size: int | None               # index metadata.total_size
    tensors: dict[str, SrcTensor] | None  # None in index-only mode
    files: list[str]
    source_sha256: bytes = b"\x00" * 32

    @property
    def text_config(self) -> dict[str, Any]:
        return text_config_of(self.config)

    @property
    def quant_config(self) -> dict[str, Any]:
        return quant_config_of(self.config)


def scan_checkpoint(model_dir: str | os.PathLike[str], *, read_headers: bool = True) -> Checkpoint:
    """Scan `config.json` + `model.safetensors.index.json` (or a single `model.safetensors`).

    `read_headers=False` is the index-only mode (no shard access).  `source_sha256` (header) is
    `sha256(config.json bytes || for f in sorted(files): f.name || raw safetensors header)`.
    """
    model_dir = Path(model_dir)
    cfg_bytes = (model_dir / "config.json").read_bytes()
    cfg = json.loads(cfg_bytes)
    idx_path = model_dir / "model.safetensors.index.json"
    total_size: int | None = None
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        weight_map = dict(idx["weight_map"])
        total_size = int(idx.get("metadata", {}).get("total_size", 0)) or None
    elif (model_dir / "model.safetensors").exists():
        if not read_headers:
            raise FileNotFoundError("index-only mode needs model.safetensors.index.json")
        hdr, _, _ = read_safetensors_header(model_dir / "model.safetensors")
        weight_map = {k: "model.safetensors" for k in hdr if k != "__metadata__"}
    else:
        raise FileNotFoundError(f"no model.safetensors(.index.json) under {model_dir}")
    files = sorted(set(weight_map.values()))
    ck = Checkpoint(model_dir=model_dir, config=cfg, weight_map=weight_map, total_size=total_size, tensors=None,
                    files=files)
    if not read_headers:
        return ck
    sha = hashlib.sha256(cfg_bytes)
    tensors: dict[str, SrcTensor] = {}
    for fname in files:
        p = model_dir / fname
        hdr, base, raw = read_safetensors_header(p)
        sha.update(fname.encode())
        sha.update(raw)
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            a, b = info["data_offsets"]
            tensors[name] = SrcTensor(name, info["dtype"], tuple(int(x) for x in info["shape"]), p, base + a, b - a)
    missing = sorted(set(weight_map) - set(tensors))
    if missing:
        raise ValueError(f"{len(missing)} indexed tensors missing from shards, e.g. {missing[:3]}")
    extra = sorted(set(tensors) - set(weight_map))
    if extra:
        raise ValueError(f"{len(extra)} shard tensors absent from the index, e.g. {extra[:3]}")
    for name, t in tensors.items():
        if weight_map[name] != t.path.name:
            raise ValueError(f"{name}: index says {weight_map[name]}, found in {t.path.name}")
        isz = ST_ITEMSIZE.get(t.dtype)
        if isz is not None and math.prod(t.shape) * isz != t.nbytes:
            raise ValueError(f"{name}: byte extent {t.nbytes} != shape {t.shape} x {isz}")
    ck.tensors = tensors
    ck.source_sha256 = sha.digest()
    return ck


# ---------------------------------------------------------------------------
# Name classification + shape/dtype inference from config alone (index-only verifier)
# ---------------------------------------------------------------------------
_LAYER_RE = re.compile(r"^(?P<root>model\.language_model\.|mtp\.)layers\.(?P<l>\d+)\.(?P<rest>.+)$")
_EXPERT_RE = re.compile(r"^mlp\.experts\.(?P<e>\d+)\.(?P<proj>gate_proj|up_proj|down_proj)\.(?P<kind>weight|weight_scale_inv)$")


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def infer_tensor_spec(name: str, tc: Mapping[str, Any], block: int = FP8_BLOCK) -> tuple[str, tuple[int, ...]]:
    """(safetensors dtype, shape) for every text/MTP tensor of a Qwen4 checkpoint, from config alone.

    Raises KeyError for any name that is not part of the Qwen4 text/MTP tensor contract (contract §1.3).
    `model.visual.*` is not inferable (and not packed): callers must handle it first.
    """
    D, V = int(tc["hidden_size"]), int(tc["vocab_size"])
    hc, r = int(tc["hc_count"]), int(tc["hc_lowrank"])
    HD = hc * D
    bf = "BF16"
    if name in ("lm_head.weight", LM + "embed_tokens.weight"):
        return bf, (V, D)
    for root in (LM, MTP_PREFIX):
        if name.startswith(root + "hyper_connection_mixer."):
            return _hc_spec(name[len(root + "hyper_connection_mixer."):], HD, r, hc, inject=False, full=name)
    if name.startswith(MTP_PREFIX) and not name.startswith(MTP_PREFIX + "layers."):
        rest = name[len(MTP_PREFIX):]
        table = {
            "fc_embedding.weight": (bf, (D, D)),
            "fc_hidden.weight": (bf, (D, D)),
            "pre_fc_norm_embedding.weight": (bf, (D,)),
            "pre_fc_norm_hidden.weight": (bf, (HD,)),
        }
        if rest in table:
            return table[rest]
        raise KeyError(name)
    m = _LAYER_RE.match(name)
    if not m:
        raise KeyError(name)
    root, li, rest = m.group("root"), int(m.group("l")), m.group("rest")
    if root == LM:
        types = list(tc["layer_types"])
        if li >= int(tc["num_hidden_layers"]) or li >= len(types):
            raise KeyError(name)
        ltype = types[li]
    else:
        mt = mtp_layer_types(tc)
        if li >= len(mt):
            raise KeyError(name)
        ltype = mt[li]
    for hcn in ("attn_hyper_connection.", "mlp_hyper_connection."):
        if rest.startswith(hcn):
            return _hc_spec(rest[len(hcn):], HD, r, hc, inject=True, full=name)
    if rest.startswith("linear_attn."):
        if _is_full(ltype):
            raise KeyError(name)
        Hk, Hv = int(tc["linear_num_key_heads"]), int(tc["linear_num_value_heads"])
        dk, dv = int(tc["linear_key_head_dim"]), int(tc["linear_value_head_dim"])
        K = int(tc["linear_conv_kernel_dim"])
        conv_dim = 2 * Hk * dk + Hv * dv
        table = {
            "in_proj_qkv.weight": (conv_dim, D), "in_proj_z.weight": (Hv * dv, D),
            "in_proj_a.weight": (Hv, D), "in_proj_b.weight": (Hv, D), "conv1d.weight": (conv_dim, 1, K),
            "A_log": (Hv,), "dt_bias": (Hv,), "norm.weight": (dv,), "out_proj.weight": (D, Hv * dv),
        }
        key = rest[len("linear_attn."):]
        if key in table:
            return bf, table[key]
        raise KeyError(name)
    if rest.startswith("self_attn."):
        if not _is_full(ltype):
            raise KeyError(name)
        Hq, Hkv, hd = int(tc["num_attention_heads"]), int(tc["num_key_value_heads"]), int(tc["head_dim"])
        ih, ikv, ihd = int(tc["indexer_n_heads"]), int(tc["indexer_kv_heads"]), int(tc["indexer_head_dim"])
        table = {
            "q_proj.weight": (2 * Hq * hd, D), "k_proj.weight": (Hkv * hd, D), "v_proj.weight": (Hkv * hd, D),
            "o_proj.weight": (D, Hq * hd), "q_norm.weight": (hd,), "k_norm.weight": (hd,),
            "indexer.index_qk_proj.weight": ((ih + ikv) * ihd, D),
            "indexer.q_layernorm.weight": (ihd,), "indexer.k_layernorm.weight": (ihd,),
        }
        key = rest[len("self_attn."):]
        if key in table:
            return bf, table[key]
        raise KeyError(name)
    if rest.startswith("mlp."):
        E, I, Is = int(tc["num_experts"]), int(tc["moe_intermediate_size"]), int(tc["shared_expert_intermediate_size"])
        em = _EXPERT_RE.match(rest)
        if em:
            if int(em.group("e")) >= E:
                raise KeyError(name)
            N, Kd = (D, I) if em.group("proj") == "down_proj" else (I, D)
            if em.group("kind") == "weight":
                return "F8_E4M3", (N, Kd)
            return "F32", (_ceil_div(N, block), _ceil_div(Kd, block))
        table = {
            "mlp.gate.weight": (E, D), "mlp.shared_expert.gate_proj.weight": (Is, D),
            "mlp.shared_expert.up_proj.weight": (Is, D), "mlp.shared_expert.down_proj.weight": (D, Is),
            "mlp.shared_expert_gate.weight": (1, D),
        }
        if rest in table:
            return bf, table[rest]
        raise KeyError(name)
    if rest.startswith("ple."):
        if root != LM:
            raise KeyError(name)
        geom = ple_pack.PleGeometry.from_text_config(tc)
        if li != geom.ple_layer_id:
            raise KeyError(name)
        P = int(tc["ple_embed_dim"])
        Kp = int(tc["ple_conv_kernel_size"])
        key = rest[len("ple."):]
        sm = re.match(r"^ple_embedding\.ngram_embedding\.shard_(\d+)\.weight$", key)
        if sm:
            if int(sm.group(1)) >= geom.split_ngram_parts:
                raise KeyError(name)
            return "F8_E4M3", (geom.shard_rows, geom.head_dim)
        table = {
            "ple_embedding.ngram_embedding.weight_scale": (bf, (1,)),
            "ple_embedding.layer_multipliers": ("I64", (geom.ngram_size,)),
            "ple_embedding.ngram_heads_offsets": ("I64", (geom.num_heads,)),
            "ple_embedding.ngram_heads_vocab_sizes": ("I64", (geom.num_heads,)),
            "key_proj.weight": (bf, (HD, P)), "value_proj.weight": (bf, (D, P)),
            "norm_key.weight": (bf, (HD,)), "norm_query.weight": (bf, (HD,)), "norm_conv.weight": (bf, (HD,)),
            "conv1d.weight": (bf, (HD, 1, Kp)),
        }
        if key in table:
            return table[key]
        raise KeyError(name)
    raise KeyError(name)


def _hc_spec(key: str, HD: int, r: int, hc: int, *, inject: bool, full: str) -> tuple[str, tuple[int, ...]]:
    table = {
        "hc_norm.weight": (HD,),
        "input_mix_weight_down.weight": (r, HD),
        "input_mix_weight_up.weight": (HD, r),
    }
    if inject:
        table["block_inject_weight.weight"] = (hc, HD)
    if key in table:
        return "BF16", table[key]
    raise KeyError(full)


def natural_key(name: str) -> tuple:
    return tuple(int(p) if p.isdigit() else p for p in re.split(r"(\d+)", name))


# ---------------------------------------------------------------------------
# Lazy payloads
# ---------------------------------------------------------------------------
class Payload:
    """Byte payload assembled from file extents and/or in-memory bytes (only `len()` is needed for layout)."""

    __slots__ = ("segments", "_len")

    def __init__(self, segments: Sequence[tuple[Path, int, int] | bytes]):
        self.segments = list(segments)
        self._len = sum(len(s) if isinstance(s, (bytes, bytearray, memoryview)) else s[2] for s in self.segments)

    @classmethod
    def of(cls, t: SrcTensor) -> "Payload":
        return cls([(t.path, t.offset, t.nbytes)])

    def __len__(self) -> int:
        return self._len

    def __bool__(self) -> bool:
        return self._len > 0

    def iter_chunks(self, chunk: int = CHUNK_BYTES) -> Iterator[bytes]:
        for s in self.segments:
            if isinstance(s, (bytes, bytearray, memoryview)):
                for i in range(0, len(s), chunk):
                    yield bytes(s[i:i + chunk])
                continue
            path, off, n = s
            with open(path, "rb") as f:
                f.seek(off)
                left = n
                while left:
                    blob = f.read(min(chunk, left))
                    if not blob:
                        raise IOError(f"{path}: short read at {off + n - left}")
                    left -= len(blob)
                    yield blob

    def read(self) -> bytes:
        return b"".join(self.iter_chunks())


# ---------------------------------------------------------------------------
# Pack plan
# ---------------------------------------------------------------------------
CAT_TRUNK, CAT_MTP, CAT_PLE_TABLE = "trunk", "mtp", "ple_table"


@dataclass
class PlannedTensor:
    tensor: df.TensorInput  # data / aux are `Payload`s
    category: str
    source_names: list[str]
    source_dtype: str


@dataclass
class PackPlan:
    checkpoint: Checkpoint
    tensors: list[PlannedTensor]
    skipped_visual: list[SrcTensor]
    ple: ple_pack.PleGeometry | None
    ple_scalar_scale: float | None
    include_mtp: bool
    excluded_mtp: list[SrcTensor] = field(default_factory=list)

    @property
    def tensor_inputs(self) -> list[df.TensorInput]:
        return [p.tensor for p in self.tensors]


def _u64_from_i64(t: SrcTensor) -> np.ndarray:
    raw = Payload.of(t).read()
    vals = np.frombuffer(raw, dtype="<i8")
    if np.any(vals < 0):
        raise AssertionError(f"{t.name}: negative I64 value cannot be stored as U64")
    return vals


def build_plan(model_dir: str | os.PathLike[str] | Checkpoint, *, include_mtp: bool = True) -> PackPlan:
    ck = model_dir if isinstance(model_dir, Checkpoint) else scan_checkpoint(model_dir)
    assert ck.tensors is not None
    tc = ck.text_config
    qc = ck.quant_config
    block = list(qc.get("weight_block_size") or [FP8_BLOCK, FP8_BLOCK])
    if block != [FP8_BLOCK, FP8_BLOCK]:
        raise AssertionError(f"weight_block_size {block} != [128, 128] (FP8_Block128 contract)")

    src = ck.tensors
    visual = [src[n] for n in sorted(src, key=natural_key) if n.startswith(VISUAL_PREFIX)]
    names = [n for n in src if not n.startswith(VISUAL_PREFIX)]

    # Every remaining key must be part of the contract and match the inferred dtype/shape.
    for n in names:
        try:
            exp = infer_tensor_spec(n, tc)
        except KeyError:
            raise AssertionError(f"unclassified tensor {n!r} (not in the Qwen4 text/MTP contract)") from None
        if (src[n].dtype, src[n].shape) != exp:
            raise AssertionError(f"{n}: checkpoint {src[n].dtype}{list(src[n].shape)} != contract {exp[0]}{list(exp[1])}")

    shard_sets = ple_pack.collect_ple_shards(names)
    geom: ple_pack.PleGeometry | None = None
    scalar_scale: float | None = None
    if tc.get("ple_layer_ids"):
        geom = ple_pack.PleGeometry.from_text_config(tc)
    if len(shard_sets) > 1:
        raise AssertionError(f"expected one PLE layer, found {sorted(shard_sets)}")

    planned: list[PlannedTensor] = []
    consumed: set[str] = set()
    excluded_mtp: list[SrcTensor] = []

    # --- PLE table (unwired) + scale + I64 buffers --------------------------------------------------
    if shard_sets:
        if geom is None:
            raise AssertionError("PLE shards present but config has no ple_layer_ids")
        (prefix, ss), = shard_sets.items()
        if not prefix.startswith(geom.layer_prefix() + "ple."):
            raise AssertionError(f"PLE prefix {prefix} does not belong to layer {geom.ple_layer_id}")
        shards = [src[n] for n in ss.names]
        ple_pack.validate_ple_shards(geom, [s.shape for s in shards], [s.dtype for s in shards])
        lp = geom.layer_prefix()
        scale_t = src[lp + ple_pack.PLE_SCALE_SUFFIX]
        scalar_scale = ple_pack.decode_weight_scale(Payload.of(scale_t).read())
        if float(np.float32(scalar_scale)) != scalar_scale:
            raise AssertionError("scalar_scale not exact in F32")
        bufs = {suf: _u64_from_i64(src[lp + suf]) for suf in ple_pack.PLE_BUFFER_SUFFIXES}
        ple_pack.assert_ple_buffers(geom, *(bufs[s] for s in ple_pack.PLE_BUFFER_SUFFIXES))
        table = df.TensorInput(
            name=ss.table_name, dtype=df.DTypeId.FP8_E4M3, quant_kind=df.QuantKind.FP8_EMBEDDING,
            shape=(geom.padded_rows, geom.head_dim), data=Payload([(s.path, s.offset, s.nbytes) for s in shards]),  # type: ignore[arg-type]
            scalar_scale=scalar_scale, tensor_flags=df.TensorFlags.UNWIRED,
        )
        planned.append(PlannedTensor(table, CAT_PLE_TABLE, list(ss.names), "F8_E4M3"))
        consumed.update(ss.names)
    elif geom is not None:
        raise AssertionError("config declares ple_layer_ids but the checkpoint has no PLE shards")

    # --- everything else ---------------------------------------------------------------------------
    for n in sorted(names, key=natural_key):
        if n in consumed or n.endswith(".weight_scale_inv"):
            continue
        t = src[n]
        is_mtp = n.startswith(MTP_PREFIX)
        if is_mtp and not include_mtp:
            excluded_mtp.append(t)
            sinv = n[: -len(".weight")] + ".weight_scale_inv" if n.endswith(".weight") else None
            if sinv and sinv in src:
                excluded_mtp.append(src[sinv])
            continue
        flags = df.TensorFlags.MTP_MODULE if is_mtp else df.TensorFlags.NONE
        cat = CAT_MTP if is_mtp else CAT_TRUNK
        dtype_id, _ = ST_DTYPES[t.dtype]
        m = _LAYER_RE.match(n)
        em = _EXPERT_RE.match(m.group("rest")) if m else None
        if em and em.group("kind") == "weight":
            sname = n[: -len(".weight")] + ".weight_scale_inv"
            if sname not in src:
                raise AssertionError(f"{n}: missing {sname}")
            s = src[sname]
            N, K = t.shape
            if N % FP8_BLOCK or K % FP8_BLOCK:
                raise AssertionError(f"{n}: FP8_Block128 requires N % 128 == K % 128 == 0, got {t.shape}")
            if s.dtype != "F32" or s.shape != (N // FP8_BLOCK, K // FP8_BLOCK):
                raise AssertionError(f"{sname}: expected F32 {[N // FP8_BLOCK, K // FP8_BLOCK]}, got {s.dtype}{list(s.shape)}")
            ti = df.TensorInput(
                name=n, dtype=df.DTypeId.FP8_E4M3, quant_kind=df.QuantKind.FP8_BLOCK128, shape=t.shape,
                data=Payload.of(t), aux=Payload.of(s), group_size=FP8_BLOCK, tensor_flags=flags,  # type: ignore[arg-type]
            )
            planned.append(PlannedTensor(ti, cat, [n, sname], "F8_E4M3"))
            continue
        if t.dtype == "F8_E4M3":
            raise AssertionError(f"{n}: unexpected FP8 tensor outside routed experts / PLE")
        if t.dtype == "I64":
            _u64_from_i64(t)  # assert non-negative
        ti = df.TensorInput(name=n, dtype=dtype_id, quant_kind=df.QuantKind.NONE, shape=t.shape,
                            data=Payload.of(t), tensor_flags=flags)  # type: ignore[arg-type]
        planned.append(PlannedTensor(ti, cat, [n], t.dtype))

    # Orphan weight_scale_inv (no matching expert weight) is a contract violation.
    used = {s for p in planned for s in p.source_names} | {t.name for t in excluded_mtp}
    orphans = [n for n in names if n.endswith(".weight_scale_inv") and n not in used]
    if orphans:
        raise AssertionError(f"orphan weight_scale_inv tensors: {orphans[:3]}")

    order = {CAT_TRUNK: 0, CAT_MTP: 1, CAT_PLE_TABLE: 2}
    planned.sort(key=lambda p: (order[p.category], natural_key(p.tensor.name)))
    for p in planned:
        if len(p.tensor.name.encode()) >= df.STATOR_NAME_MAX:
            raise AssertionError(f"tensor name too long: {p.tensor.name}")
    return PackPlan(ck, planned, visual, geom, scalar_scale, include_mtp, excluded_mtp)


# ---------------------------------------------------------------------------
# Layout (exactly `stator_format._write_bundle`'s arithmetic)
# ---------------------------------------------------------------------------
@dataclass
class BundleLayout:
    descs: list[df.StatorTensorDesc]
    wired_blobs: list[tuple[int, Any]]
    unwired_blobs: list[tuple[int, Any]]
    table_offset: int
    table_bytes: int
    json_meta_offset: int
    json_meta_bytes: int
    data_offset: int
    data_bytes: int
    wired_cursor: int
    unwired_data_offset: int
    unwired_data_bytes: int
    unwired_cursor: int
    total_file_bytes: int


def compute_layout(tensors: Sequence[df.TensorInput], json_meta_bytes: int) -> BundleLayout:
    wired = [(i, t) for i, t in enumerate(tensors) if not (t.tensor_flags & df.TensorFlags.UNWIRED)]
    unwired = [(i, t) for i, t in enumerate(tensors) if t.tensor_flags & df.TensorFlags.UNWIRED]
    descs: dict[int, df.StatorTensorDesc] = {}
    w_cursor, w_blobs = df._layout_slab(wired, descs)
    u_cursor, u_blobs = df._layout_slab(unwired, descs)
    table_offset = df.STATOR_HEADER_BYTES
    table_bytes = len(tensors) * df.STATOR_TENSOR_DESC_BYTES
    json_off = table_offset + table_bytes if json_meta_bytes else 0
    data_offset = df.align_up(table_offset + table_bytes + json_meta_bytes, df.STATOR_PAGE_ALIGN)
    data_bytes = df.align_up(w_cursor, df.STATOR_PAGE_ALIGN)
    total = data_offset + data_bytes
    u_off = u_bytes = 0
    if unwired:
        u_off = total
        u_bytes = df.align_up(u_cursor, df.STATOR_PAGE_ALIGN)
        total = u_off + u_bytes
    return BundleLayout([descs[i] for i in range(len(tensors))], w_blobs, u_blobs, table_offset, table_bytes,
                        json_off, json_meta_bytes, data_offset, data_bytes, w_cursor, u_off, u_bytes, u_cursor, total)


# ---------------------------------------------------------------------------
# Byte report / verification
# ---------------------------------------------------------------------------
def byte_report(plan: PackPlan) -> dict[str, Any]:
    raw = {CAT_TRUNK: 0, CAT_MTP: 0, CAT_PLE_TABLE: 0}
    counts = {CAT_TRUNK: 0, CAT_MTP: 0, CAT_PLE_TABLE: 0}
    src_keys = {CAT_TRUNK: 0, CAT_MTP: 0, CAT_PLE_TABLE: 0}
    fp8_block = 0
    for p in plan.tensors:
        t = p.tensor
        raw[p.category] += len(t.data) + (len(t.aux) if t.aux else 0)
        counts[p.category] += 1
        src_keys[p.category] += len(p.source_names)
        fp8_block += t.quant_kind == df.QuantKind.FP8_BLOCK128
    lay = compute_layout(plan.tensor_inputs, 0)
    mtp_descs = [d for d in lay.descs if d.tensor_flags & df.TensorFlags.MTP_MODULE]
    trunk_descs = [d for d in lay.descs if not d.tensor_flags & (df.TensorFlags.MTP_MODULE | df.TensorFlags.UNWIRED)]
    mtp_start = min((d.data_offset for d in mtp_descs), default=None)
    trunk_end = max((max(d.data_offset + d.byte_length, d.aux_offset + d.aux_bytes) for d in trunk_descs), default=0)
    if mtp_start is not None and mtp_start < trunk_end:
        raise AssertionError("MTP tensors are not trailing in the wired slab")
    rep = {
        "raw_bytes": {
            "wired_trunk": raw[CAT_TRUNK],
            "wired_mtp": raw[CAT_MTP],
            "wired_total": raw[CAT_TRUNK] + raw[CAT_MTP],
            "unwired": raw[CAT_PLE_TABLE],
            "skipped_visual": sum(t.nbytes for t in plan.skipped_visual),
            "excluded_mtp": sum(t.nbytes for t in plan.excluded_mtp),
        },
        "slab_bytes": {
            "wired_cursor": lay.wired_cursor,
            "wired_slab": lay.data_bytes,
            "unwired_cursor": lay.unwired_cursor,
            "unwired_slab": lay.unwired_data_bytes,
            "mtp_wired_offset": mtp_start,
            "mtp_wired_bytes": (lay.wired_cursor - mtp_start) if mtp_start is not None else 0,
            "trunk_wired_end": trunk_end,
        },
        "tensors": {
            "bundle": len(plan.tensors), "trunk": counts[CAT_TRUNK], "mtp": counts[CAT_MTP],
            "ple_table": counts[CAT_PLE_TABLE], "fp8_block128": fp8_block,
            "source_keys_trunk": src_keys[CAT_TRUNK], "source_keys_mtp": src_keys[CAT_MTP],
            "source_keys_ple_table": src_keys[CAT_PLE_TABLE], "skipped_visual": len(plan.skipped_visual),
            "excluded_mtp": len(plan.excluded_mtp),
        },
        "source_total_size": plan.checkpoint.total_size,
        "source_keys": len(plan.checkpoint.weight_map),
    }
    rep["gib"] = {k: v / 2**30 for k, v in rep["raw_bytes"].items()}
    return rep


def index_byte_report(model_dir: str | os.PathLike[str]) -> dict[str, Any]:
    """Index-only accounting: shapes/dtypes inferred from config + names (no shard access)."""
    ck = scan_checkpoint(model_dir, read_headers=False)
    tc = ck.text_config
    out = {"wired_trunk": 0, "wired_mtp": 0, "unwired": 0}
    nvis = 0
    for n in ck.weight_map:
        if n.startswith(VISUAL_PREFIX):
            nvis += 1
            continue
        dt, shp = infer_tensor_spec(n, tc)
        nb = math.prod(shp) * ST_ITEMSIZE[dt]
        if ple_pack.PLE_SHARD_RE.match(n):
            out["unwired"] += nb
        elif n.startswith(MTP_PREFIX):
            out["wired_mtp"] += nb
        else:
            out["wired_trunk"] += nb
    inferred = sum(out.values())
    res: dict[str, Any] = {"raw_bytes": dict(out), "inferred_text_bytes": inferred, "visual_count": nvis,
                           "source_total_size": ck.total_size, "source_keys": len(ck.weight_map)}
    if ck.total_size is not None:
        res["raw_bytes"]["skipped_visual"] = ck.total_size - inferred
    return res


def verify_35b_report(rep: Mapping[str, Any], budget: Qwen4ByteBudget = QWEN4_35B, *, mtp_included: bool = True) -> list[str]:
    """Exact-number checks against the contract budget. Returns a list of failures (empty == PASS)."""
    rb = rep["raw_bytes"]
    fails: list[str] = []

    def chk(what: str, got: Any, exp: Any) -> None:
        if got != exp:
            fails.append(f"{what}: got {got:,} expected {exp:,}" if isinstance(got, int) else f"{what}: {got} != {exp}")

    chk("wired_trunk", rb["wired_trunk"], budget.wired_trunk)
    if mtp_included:
        chk("wired_mtp", rb["wired_mtp"], budget.wired_mtp)
    chk("unwired", rb["unwired"], budget.unwired)
    if "skipped_visual" in rb:
        chk("skipped_visual", rb["skipped_visual"], budget.visual_bytes)
    if rep.get("source_total_size") is not None:
        chk("source_total_size", rep["source_total_size"], budget.total_size)
    chk("source_keys", rep.get("source_keys"), budget.num_keys)
    sb = rep.get("slab_bytes")
    if sb is not None:
        # One tensor at unwired offset 0: 20,480,458,752 = 16384 * 1,250,028 -> no slab padding at all.
        chk("unwired_slab", sb["unwired_slab"], budget.unwired)
        chk("unwired_cursor", sb["unwired_cursor"], budget.unwired)
    return fails


# ---------------------------------------------------------------------------
# JSON metadata (roadmap §5.7) -- keys are parsed by the C++ loader, do not rename
# ---------------------------------------------------------------------------
_DIM_KEYS = (
    "hidden_size", "vocab_size", "num_hidden_layers", "layer_types", "full_attention_interval",
    "num_attention_heads", "num_key_value_heads", "head_dim", "partial_rotary_factor", "rope_parameters",
    "max_position_embeddings", "linear_num_key_heads", "linear_num_value_heads", "linear_key_head_dim",
    "linear_value_head_dim", "linear_conv_kernel_dim", "output_gate_type", "num_experts", "num_experts_per_tok",
    "moe_intermediate_size", "shared_expert_intermediate_size", "norm_topk_prob", "hc_count", "hc_lowrank",
    "indexer_n_heads", "indexer_kv_heads", "indexer_head_dim", "indexer_budget", "indexer_compress_ratio",
    "ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size", "heads_per_ngram",
    "ngram_vocab_size_base", "make_ngram_vocab_size_divisible_by", "split_ngram_parts", "rms_norm_eps",
    "mtp_num_hidden_layers", "mtp", "mtp_use_dedicated_embeddings", "tie_word_embeddings", "bos_token_id",
    "eos_token_id", "pad_token_id", "mamba_ssm_dtype", "dtype", "hidden_act", "seed", "rope_theta",
)


def _git_sha() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
                              cwd=Path(__file__).resolve().parent).stdout.strip()
    except Exception:  # pragma: no cover - best effort
        return "unknown"


def build_metadata(plan: PackPlan, *, hf_repo: str = "Qwen/Qwen4-35B-A3B-FP8", revision: str | None = None,
                   served_model_name: str = "qwen4-35b-a3b", git_sha: str | None = None,
                   created: str | None = None, im_end_id: int | None = None) -> dict[str, Any]:
    tc = plan.checkpoint.text_config
    rep = byte_report(plan)
    dims = {k: tc[k] for k in _DIM_KEYS if k in tc}
    dims.setdefault("norm_topk_prob", True)
    meta: dict[str, Any] = {
        "schema": BUNDLE_SCHEMA_V2,
        "family": "qwen4",
        "family_config_version": 1,
        "source": {"hf_repo": hf_repo, "revision": revision or "unknown",
                   "source_sha256_def": "sha256(config.json || for f in sorted(shards): f.name || raw safetensors header)"},
        "served_model_name": served_model_name,
        "tokenizer": {"kind": "qwen4_tiktoken", "vocab_size": int(tc["vocab_size"]),
                      "bos_id": tc.get("bos_token_id"), "eos_id": tc.get("eos_token_id"),
                      "im_end_id": im_end_id if im_end_id is not None else (248046 if is_qwen4_35b_config(tc) else None)},
        "dims": dims,
        "quant": {"dense": "bf16", "routed_moe": "fp8_block128", "mtp_routed_moe": "fp8_block128",
                  "ple_ngram": "fp8_embedding", "ple_scale": plan.ple_scalar_scale, "norms": "bf16_raw_w",
                  "a_log_dt_bias": "bf16", "fp8_block_size": [FP8_BLOCK, FP8_BLOCK],
                  "i64_buffers_stored_as": "u64", "source_dtype_i64": [
                      p.tensor.name for p in plan.tensors if p.source_dtype == "I64"]},
        "ple": None if plan.ple is None else {
            **plan.ple.as_json(), "table_tensor": next(p.tensor.name for p in plan.tensors if p.category == CAT_PLE_TABLE),
            "scalar_scale": plan.ple_scalar_scale, "unwired": True},
        "mtp": {"included": plan.include_mtp and rep["tensors"]["mtp"] > 0, "tensors": rep["tensors"]["mtp"],
                "wired_offset": rep["slab_bytes"]["mtp_wired_offset"], "wired_bytes": rep["slab_bytes"]["mtp_wired_bytes"],
                "layer_types": mtp_layer_types(tc)},
        "bytes": {"raw": rep["raw_bytes"], "skipped_visual_tensors": len(plan.skipped_visual)},
        "checksums": {"tensor": "xxh64(seed=0, data payload only)",
                      "model_fp": "blake3(tensor descriptor table || json metadata)"},
        "packer": {"tool": "tools/packers/qwen4/pack_qwen4.py", "git_sha": git_sha or _git_sha()},
    }
    if created:
        meta["packer"]["created"] = created
    return meta


# ---------------------------------------------------------------------------
# Streaming writer
# ---------------------------------------------------------------------------
def _hash_modules(checksums: bool | None, fingerprint: bool | None):
    xxh = b3 = None
    if checksums is not False:
        try:
            import xxhash as xxh  # type: ignore[no-redef]
        except ImportError:
            if checksums:
                raise RuntimeError("xxhash is required for --checksums (pip install xxhash)") from None
            xxh = None
    if fingerprint is not False:
        try:
            import blake3 as b3  # type: ignore[no-redef]
        except ImportError:
            if fingerprint:
                raise RuntimeError("blake3 is required for the model_fp (pip install blake3)") from None
            b3 = None
    return xxh, b3


def write_bundle_streaming(
    output_path: str | os.PathLike[str],
    tensors: Sequence[df.TensorInput],
    *,
    model_family: int = df.ModelFamily.QWEN4,
    tokenizer_kind: int = df.TokenizerKind.QWEN4_TIKTOKEN,
    weight_tier: int = 0,
    draft_tier: int = 0,
    flags: int = 0,
    metadata_json: dict[str, Any] | None = None,
    source_sha256: bytes = b"\x00" * 32,
    checksums: bool | None = None,
    fingerprint: bool | None = None,
    nan_check: bool = True,
    progress: bool = False,
    magic: bytes = df.STATOR_MAGIC,
) -> df.StatorHeader:
    """Write a v2 bundle streaming `Payload`/bytes payloads; identical bytes to `df.write_v2_bundle`.

    `checksums` / `fingerprint`: True = required, None = if the module is importable, False = off (0 / zeros).
    `magic`: `STATOR01` (default) or the legacy `DYNAMO01` (compat).
    """
    output_path = Path(output_path)
    xxh, b3 = _hash_modules(checksums, fingerprint)
    json_raw = json.dumps(metadata_json, separators=(",", ":")).encode("utf-8") if metadata_json else b""
    lay = compute_layout(tensors, len(json_raw))

    wired_idx = [i for i, t in enumerate(tensors) if not (t.tensor_flags & df.TensorFlags.UNWIRED)]
    unwired_idx = [i for i, t in enumerate(tensors) if t.tensor_flags & df.TensorFlags.UNWIRED]
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".part")
    done = 0
    try:
        with tmp.open("wb") as f:
            f.truncate(lay.total_file_bytes)
            for base, idxs in ((lay.data_offset, wired_idx), (lay.unwired_data_offset, unwired_idx)):
                for i in idxs:
                    t, d = tensors[i], lay.descs[i]
                    h = xxh.xxh64(seed=0) if xxh is not None else None
                    is_fp8 = t.dtype == df.DTypeId.FP8_E4M3
                    nan = 0
                    f.seek(base + d.data_offset)
                    for blob in _chunks(t.data):
                        f.write(blob)
                        if h is not None:
                            h.update(blob)
                        if is_fp8 and nan_check:
                            nan += ple_pack.fp8_nan_count(blob)
                    if nan:
                        raise AssertionError(f"{t.name}: {nan} E4M3 NaN codes (0x7F/0xFF)")
                    d.checksum_xxh64 = h.intdigest() if h is not None else t.checksum_xxh64
                    if t.aux:
                        f.seek(base + d.aux_offset)
                        for blob in _chunks(t.aux):
                            f.write(blob)
                    done += 1
                    if progress and done % 2000 == 0:
                        print(f"  wrote {done}/{len(tensors)} tensors", file=sys.stderr)
            table = b"".join(d.pack(df.FORMAT_VERSION_V2) for d in lay.descs)
            model_fp = b3.blake3(table + json_raw).digest() if b3 is not None else b"\x00" * 32
            header = df.StatorHeader(
                format_version=df.FORMAT_VERSION_V2, weight_tier=weight_tier, draft_tier=draft_tier,
                model_family=model_family, flags=flags, num_tensors=len(tensors), table_offset=lay.table_offset,
                table_bytes=lay.table_bytes, json_meta_offset=lay.json_meta_offset, json_meta_bytes=len(json_raw),
                data_offset=lay.data_offset, data_bytes=lay.data_bytes, total_file_bytes=lay.total_file_bytes,
                model_fp=model_fp, source_sha256=source_sha256, unwired_data_offset=lay.unwired_data_offset,
                unwired_data_bytes=lay.unwired_data_bytes, tokenizer_kind=tokenizer_kind, magic=magic,
            )
            f.seek(0)
            f.write(header.pack())
            f.write(table)
            if json_raw:
                f.write(json_raw)
        os.replace(tmp, output_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return header


def _chunks(p: Any) -> Iterator[bytes]:
    if isinstance(p, Payload):
        yield from p.iter_chunks()
    elif p:
        mv = memoryview(p)
        for i in range(0, len(mv), CHUNK_BYTES):
            yield bytes(mv[i:i + CHUNK_BYTES])


def pack(
    model_dir: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    *,
    include_mtp: bool = True,
    checksums: bool | None = None,
    fingerprint: bool | None = None,
    expect_35b: bool | None = None,
    metadata_overrides: Mapping[str, Any] | None = None,
    progress: bool = False,
    magic: bytes = df.STATOR_MAGIC,
) -> tuple[df.StatorHeader, dict[str, Any]]:
    plan = build_plan(model_dir, include_mtp=include_mtp)
    rep = byte_report(plan)
    tc = plan.checkpoint.text_config
    if expect_35b is None:
        expect_35b = is_qwen4_35b_config(tc)
    if expect_35b:
        fails = verify_35b_report(rep, mtp_included=include_mtp)
        if fails:
            raise AssertionError("35B byte budget mismatch: " + "; ".join(fails))
    meta = build_metadata(plan, **(metadata_overrides or {}))
    header = write_bundle_streaming(
        output_path, plan.tensor_inputs, metadata_json=meta, source_sha256=plan.checkpoint.source_sha256,
        checksums=checksums, fingerprint=fingerprint, progress=progress, magic=magic,
    )
    rep["header"] = {"data_offset": header.data_offset, "data_bytes": header.data_bytes,
                     "unwired_data_offset": header.unwired_data_offset, "unwired_data_bytes": header.unwired_data_bytes,
                     "total_file_bytes": header.total_file_bytes, "num_tensors": header.num_tensors}
    return header, rep


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _fmt_report(rep: Mapping[str, Any]) -> str:
    lines = ["raw payload bytes:"]
    for k, v in rep["raw_bytes"].items():
        lines.append(f"  {k:16s} {v:>18,d} B  ({v / 2**30:9.3f} GiB)")
    if "slab_bytes" in rep:
        lines.append("slab bytes (128 B tensor / 16 KiB slab alignment):")
        for k, v in rep["slab_bytes"].items():
            lines.append(f"  {k:16s} {v:>18,d} B" if isinstance(v, int) else f"  {k:16s} {v}")
    if "tensors" in rep:
        lines.append("tensors: " + ", ".join(f"{k}={v}" for k, v in rep["tensors"].items()))
    lines.append(f"source: keys={rep.get('source_keys')} total_size={rep.get('source_total_size')}")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen4 HF FP8 checkpoint -> .stator v2 bundle")
    ap.add_argument("model_dir", type=Path, help="HF checkpoint dir (config.json + safetensors) or tiny fixture")
    ap.add_argument("-o", "--output", type=Path, help="output .stator path (required unless --dry-run)")
    ap.add_argument("--include-mtp", action=argparse.BooleanOptionalAction, default=True,
                    help="pack mtp.* as trailing kTensorMtpModule wired tensors (default: on)")
    ap.add_argument("--dry-run", action="store_true", help="plan + byte report only (reads headers, no payloads)")
    ap.add_argument("--index-only", action="store_true", help="byte report from index.json + config alone")
    ap.add_argument("--expect-35b", action=argparse.BooleanOptionalAction, default=None,
                    help="assert the exact 35B byte budget (default: auto-detect from config)")
    ap.add_argument("--allow-missing-hashes", action="store_true",
                    help="write checksum 0 / zero model_fp if xxhash / blake3 are not installed")
    ap.add_argument("--magic", choices=("STATOR01", "DYNAMO01"), default="STATOR01",
                    help="bundle magic to emit (DYNAMO01 = legacy compat; the layout is identical)")
    ap.add_argument("--report-json", type=Path, default=None)
    ap.add_argument("--hf-repo", default="Qwen/Qwen4-35B-A3B-FP8")
    ap.add_argument("--revision", default=None)
    ap.add_argument("--served-model-name", default="qwen4-35b-a3b")
    ap.add_argument("--stamp-created", action="store_true", help="record packer.created (breaks reproducibility)")
    args = ap.parse_args(argv)

    if args.index_only:
        rep = index_byte_report(args.model_dir)
        tc = text_config_of(load_config(args.model_dir))
    else:
        plan = build_plan(args.model_dir, include_mtp=args.include_mtp)
        rep = byte_report(plan)
        tc = plan.checkpoint.text_config
    expect = is_qwen4_35b_config(tc) if args.expect_35b is None else args.expect_35b
    print(_fmt_report(rep))
    status = 0
    if expect:
        fails = verify_35b_report(rep, mtp_included=args.include_mtp)
        if fails:
            print("35B BYTE BUDGET: FAIL\n  " + "\n  ".join(fails))
            status = 2
        else:
            print(f"35B BYTE BUDGET: PASS (wired {QWEN4_35B.wired_trunk:,} B + MTP {QWEN4_35B.wired_mtp:,} B, "
                  f"unwired {QWEN4_35B.unwired:,} B)")
    if args.report_json:
        args.report_json.parent.mkdir(parents=True, exist_ok=True)
        args.report_json.write_text(json.dumps(rep, indent=2, default=str))
    if args.dry_run or args.index_only or status:
        return status
    if args.output is None:
        ap.error("--output is required unless --dry-run / --index-only")
    strict = None if args.allow_missing_hashes else True
    created = _dt.datetime.now(_dt.timezone.utc).isoformat() if args.stamp_created else None
    header, rep = pack(
        args.model_dir, args.output, include_mtp=args.include_mtp, checksums=strict, fingerprint=strict,
        expect_35b=expect, progress=True, magic=args.magic.encode("ascii"),
        metadata_overrides={"hf_repo": args.hf_repo, "revision": args.revision,
                            "served_model_name": args.served_model_name, "created": created},
    )
    print(f"wrote {args.output}: {header.total_file_bytes:,} B, {header.num_tensors} tensors, "
          f"wired slab {header.data_bytes:,} B @ {header.data_offset}, unwired slab {header.unwired_data_bytes:,} B "
          f"@ {header.unwired_data_offset}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
