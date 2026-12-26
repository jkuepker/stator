"""Unified `.stator` (STATOR01) + legacy `.dynamo` (DYNAMO01) v1 / v2 bundle reader/writer.

Byte-for-byte mirror of `include/stator/format.hpp`:

  * `StatorModelDims`   192 B   (embedded in the header at offset 152)
  * `StatorHeader`     4096 B   (v2 fields carved from v1 padding: 344/352/360)
  * `StatorTensorDesc`  256 B   (`tensor_flags` @ 204, v2 only)

Magic: writers emit `STATOR01` by default; readers accept both `STATOR01` and `DYNAMO01` (the header
layout is identical).  Pass `magic=DYNAMO_MAGIC` to a writer to emit a legacy-magic bundle (compat tests).
The original magic is preserved on `StatorHeader.unpack` so a header re-packs byte-identically.

v1 (`format_version == 1`) bundles are emitted with model_family bytes 18..19 = 0, all v2 header bytes
(344..4095) = 0 and tensor_flags = 0, i.e. byte-identical to what the Inkling packers have always produced.
v2 claims the reserved bytes only.

Python never runs inside `stator-serve`; this module is offline tooling.  Stdlib only (no numpy).
"""

from __future__ import annotations

import hashlib
import json
import os
import struct
from dataclasses import dataclass, field
from enum import IntEnum
from pathlib import Path
from typing import Any, Sequence

# ---------------------------------------------------------------------------
# Constants (format.hpp "Header constants")
# ---------------------------------------------------------------------------
STATOR_MAGIC = b"STATOR01"
DYNAMO_MAGIC = b"DYNAMO01"  # legacy magic: read-compatible, writable only via the explicit `magic=` option
KNOWN_MAGICS = (STATOR_MAGIC, DYNAMO_MAGIC)
FORMAT_VERSION_V1 = 1
FORMAT_VERSION_V2 = 2
STATOR_HEADER_BYTES = 4096
STATOR_TENSOR_DESC_BYTES = 256
STATOR_MODEL_DIMS_BYTES = 192
STATOR_PAGE_ALIGN = 16384
STATOR_TENSOR_ALIGN = 128
STATOR_NAME_MAX = 128

# Header field offsets (static_asserts in format.hpp)
OFF_FORMAT_VERSION = 8
OFF_HEADER_SIZE = 12
OFF_WEIGHT_TIER = 16
OFF_DRAFT_TIER = 17
OFF_MODEL_FAMILY = 18
OFF_FLAGS = 20
OFF_NUM_TENSORS = 24
OFF_TENSOR_DESC_SIZE = 28
OFF_TABLE_OFFSET = 32
OFF_JSON_META_OFFSET = 48
OFF_DATA_OFFSET = 64
OFF_DATA_BYTES = 72
OFF_TOTAL_FILE_BYTES = 80
OFF_MODEL_FP = 88
OFF_SOURCE_SHA256 = 120
OFF_DIMS = 152
OFF_UNWIRED_DATA_OFFSET = 344
OFF_UNWIRED_DATA_BYTES = 352
OFF_TOKENIZER_KIND = 360
OFF_V2_RESERVED = 361
OFF_PADDING = 368

# Tensor descriptor field offsets
DESC_OFF_DTYPE = 128
DESC_OFF_QUANT_KIND = 130
DESC_OFF_NDIM = 132
DESC_OFF_LAYOUT_FLAGS = 133
DESC_OFF_GROUP_SIZE = 134
DESC_OFF_SHAPE = 136
DESC_OFF_DATA_OFFSET = 168
DESC_OFF_BYTE_LENGTH = 176
DESC_OFF_AUX_OFFSET = 184
DESC_OFF_AUX_BYTES = 192
DESC_OFF_SCALAR_SCALE = 200
DESC_OFF_TENSOR_FLAGS = 204
DESC_OFF_CHECKSUM = 208
DESC_OFF_RESERVED = 216


# ---------------------------------------------------------------------------
# Enums (names follow the C++ spelling in include/stator/{types,format}.hpp; CamelCase aliases kept)
# ---------------------------------------------------------------------------
class ModelFamily(IntEnum):
    UNKNOWN = 0
    INKLING2 = 1
    QWEN4 = 2
    DEEPSEEK_V41 = 3
    DeepSeekV41 = 3
    MUSE_GLIMMER = 4
    MuseGlimmer = 4
    NEMO_CHONK = 5
    NemoChonk = 5


class TokenizerKind(IntEnum):
    UNKNOWN = 0
    INKLING_TIKTOKEN_O200K = 1
    QWEN4_TIKTOKEN = 2
    QWEN4_HF_TOKENIZER_JSON = 3
    DEEPSEEK_V41_HF_JSON = 4
    DeepSeekV41HfJson = 4
    MUSE_GLIMMER_HF_JSON = 5
    MuseGlimmerHfJson = 5
    NEMOCHONK_TEKKEN = 6
    NemoChonkTekken = 6


class DTypeId(IntEnum):
    F32 = 0
    BF16 = 1
    F16 = 2
    U8 = 3
    I8 = 4
    I32 = 5
    U32 = 6
    U64 = 7
    FP8_E4M3 = 8
    FP8_E5M2 = 9
    UE8M0 = 10
    FP4_E2M1_PACKED = 11
    P12_CODES = 12
    P12_AUX = 13
    I16 = 14


DType = DTypeId  # C++ spelling (`stator::DType`)


class QuantKind(IntEnum):
    NONE = 0
    NVFP4_G16 = 1
    MXFP8_G32 = 2
    P12_LOSSLESS = 3
    FP8_PER_ROW = 4
    FP8_HEAD_SCREEN = 5
    NVFP4_AWQ_GPTQ = 6
    AFFINE4_G64 = 7
    AFFINE8_G64 = 8
    EXL3_MCG_K2 = 9
    EXL3_MCG_K3 = 10
    FP8_BLOCK128 = 11   # Qwen4 routed experts; aux F32 weight_scale_inv [N/128, K/128]
    FP8_EMBEDDING = 12  # Qwen4 PLE; one per-tensor scalar_scale, aux_bytes = 0
    EXL3_V3_MUL1 = 13   # DeepSeek-V4.1 EXL3 v3 mul1 trellis
    # Aliases using the exact format.hpp spelling (where it differs from the upper-case names above).
    P12_Lossless = 3
    FP8_PerRow = 4
    FP8_HeadScreen = 5
    Affine4_G64 = 7
    Affine8_G64 = 8
    FP8_Block128 = 11
    FP8_Embedding = 12
    EXL3_V3_Mul1 = 13


class TensorLayoutFlags:
    ROW_MAJOR = 0
    TRANSPOSED = 1 << 0
    DEINTERLEAVED_GU = 1 << 1
    P12_PLANE_AB = 1 << 2
    NAX_TILE_SWIZZLED = 1 << 3
    CUTLASS_NVFP4_SCALE_SWIZZLE = 1 << 4  # SM120/SM121 CUTLASS SfAtom block-16 scale layout
    FP8_BLOCK128_COL_MAJOR_SCALE = 1 << 5  # coalesced K-block scale_inv layout


class TensorFlags:
    NONE = 0
    UNWIRED = 1 << 0
    MTP_MODULE = 1 << 1


# ---------------------------------------------------------------------------
# struct formats
# ---------------------------------------------------------------------------
# 30 x u32 (..., dspark_tap_visits[4]) + 10 x f32 + reserved u32[8]
DIMS_FMT = "<" + ("I" * 30) + ("f" * 10) + ("I" * 8)
HEADER_PREFIX_FMT = "<8sIIBBHIIIQQQQQQQ32s32s"  # bytes 0..151
HEADER_V2_FMT = "<QQB7s"                         # bytes 344..367
HEADER_PREFIX_BYTES = struct.calcsize(HEADER_PREFIX_FMT)
HEADER_V2_BYTES = struct.calcsize(HEADER_V2_FMT)
HEADER_V1_PAD_BYTES = STATOR_HEADER_BYTES - HEADER_PREFIX_BYTES - STATOR_MODEL_DIMS_BYTES  # 3752
HEADER_V2_PAD_BYTES = STATOR_HEADER_BYTES - OFF_PADDING                                    # 3728
TENSOR_DESC_FMT = f"<{STATOR_NAME_MAX}sHHBBH4Q4QfIQ40s"


def _layout_check(cond: bool, what: str) -> None:
    if not cond:  # explicit raise (not `assert`) so `python -O` cannot strip the layout guard
        raise RuntimeError(f"stator_format layout drift vs include/stator/format.hpp: {what}")


_layout_check(struct.calcsize(DIMS_FMT) == STATOR_MODEL_DIMS_BYTES, "StatorModelDims != 192 B")
_layout_check(struct.calcsize(HEADER_PREFIX_FMT) == OFF_DIMS, "header prefix != 152 B")
_layout_check(HEADER_PREFIX_BYTES + STATOR_MODEL_DIMS_BYTES == OFF_UNWIRED_DATA_OFFSET, "dims end != 344")
_layout_check(HEADER_V1_PAD_BYTES == 3752, "v1 padding != 3752 B")
_layout_check(OFF_UNWIRED_DATA_OFFSET + HEADER_V2_BYTES == OFF_V2_RESERVED + 7 == OFF_PADDING, "v2 tail != 344..367")
_layout_check(OFF_UNWIRED_DATA_OFFSET + HEADER_V2_BYTES + HEADER_V2_PAD_BYTES == STATOR_HEADER_BYTES, "header != 4096 B")
_layout_check(struct.calcsize(TENSOR_DESC_FMT) == STATOR_TENSOR_DESC_BYTES, "StatorTensorDesc != 256 B")
_layout_check(struct.calcsize(TENSOR_DESC_FMT[:1] + f"{STATOR_NAME_MAX}sHHBBH4Q") == DESC_OFF_DATA_OFFSET,
              "descriptor data_offset != 168")


def align_up(x: int, align: int) -> int:
    return ((x + align - 1) // align) * align


# ---------------------------------------------------------------------------
# StatorModelDims (Inkling2 block; all-zero for other families)
# ---------------------------------------------------------------------------
_DIMS_FIELDS: tuple[str, ...] = (
    "vocab_size_padded", "vocab_size_real", "hidden_size", "num_layers", "core_start", "core_end",
    "num_passes", "num_q_heads", "num_kv_heads", "head_dim", "d_rel", "rel_extent", "sliding_window",
    "sconv_kernel", "attn_res_block_size", "num_experts", "top_k_experts", "intermediate_size",
    "gate_rank", "local_layer_mask", "nvfp4_layer_mask", "mxfp8_layer_mask", "dspark_num_layers",
    "dspark_intermediate", "dspark_markov_rank", "dspark_local_mask",
    "dspark_tap_visits0", "dspark_tap_visits1", "dspark_tap_visits2", "dspark_tap_visits3",
    "rms_norm_eps", "qk_l2_clip", "rel_l2_clip", "log_scaling_n_floor", "log_scaling_alpha",
    "mlp_gate_softcap", "mlp_up_softcap", "route_scale", "final_logit_softcap", "dspark_rope_theta",
)


@dataclass
class StatorModelDims:
    """192 B dims block. Holds the raw 192 bytes plus a decoded view; all-zero by default."""

    raw: bytes = b"\x00" * STATOR_MODEL_DIMS_BYTES

    def __post_init__(self) -> None:
        if len(self.raw) != STATOR_MODEL_DIMS_BYTES:
            raise ValueError(f"dims block must be {STATOR_MODEL_DIMS_BYTES} B, got {len(self.raw)}")

    @classmethod
    def from_fields(cls, reserved: Sequence[int] = (0,) * 8, **kw: float) -> "StatorModelDims":
        vals = [kw.pop(f, 0) for f in _DIMS_FIELDS]
        if kw:
            raise TypeError(f"unknown dims fields: {sorted(kw)}")
        if len(reserved) != 8:
            raise ValueError("reserved must have 8 entries")
        return cls(struct.pack(DIMS_FMT, *vals, *reserved))

    def fields(self) -> dict[str, float]:
        vals = struct.unpack(DIMS_FMT, self.raw)
        return dict(zip(_DIMS_FIELDS, vals[: len(_DIMS_FIELDS)]))

    def is_zero(self) -> bool:
        return not any(self.raw)

    def pack(self) -> bytes:
        return self.raw


# ---------------------------------------------------------------------------
# StatorHeader
# ---------------------------------------------------------------------------
@dataclass
class StatorHeader:
    format_version: int = FORMAT_VERSION_V1
    weight_tier: int = 0
    draft_tier: int = 0
    model_family: int = 0           # v1: written as 0 and ignored on read
    flags: int = 0
    num_tensors: int = 0
    table_offset: int = STATOR_HEADER_BYTES
    table_bytes: int = 0
    json_meta_offset: int = 0
    json_meta_bytes: int = 0
    data_offset: int = 0            # WIRED slab
    data_bytes: int = 0
    total_file_bytes: int = 0
    model_fp: bytes = b"\x00" * 32  # model_fp_blake3 slot
    source_sha256: bytes = b"\x00" * 32
    dims: StatorModelDims = field(default_factory=StatorModelDims)
    unwired_data_offset: int = 0    # v2 only
    unwired_data_bytes: int = 0     # v2 only
    tokenizer_kind: int = 0         # v2 only
    magic: bytes = STATOR_MAGIC
    header_size: int = STATOR_HEADER_BYTES
    tensor_desc_size: int = STATOR_TENSOR_DESC_BYTES

    @property
    def is_v2(self) -> bool:
        return self.format_version == FORMAT_VERSION_V2

    @property
    def is_stator_magic(self) -> bool:
        """Mirrors `BundleInfo::is_stator_magic` (False for legacy `DYNAMO01`)."""
        return self.magic == STATOR_MAGIC

    @property
    def family(self) -> ModelFamily:
        """Decoded family: v1 is always Inkling2 (bytes 18..19 ignored)."""
        if self.format_version == FORMAT_VERSION_V1:
            return ModelFamily.INKLING2
        return ModelFamily(self.model_family)

    def pack(self) -> bytes:
        if self.magic not in KNOWN_MAGICS:
            raise ValueError(f"unsupported magic {self.magic!r} (expected one of {KNOWN_MAGICS})")
        if self.format_version not in (FORMAT_VERSION_V1, FORMAT_VERSION_V2):
            raise ValueError(f"unsupported format_version {self.format_version}")
        if len(self.model_fp) != 32 or len(self.source_sha256) != 32:
            raise ValueError("model_fp and source_sha256 must be 32 bytes")
        v2 = self.is_v2
        if v2 and (self.model_family == 0 or self.tokenizer_kind == 0):
            raise ValueError("v2 requires non-zero model_family and tokenizer_kind")
        prefix = struct.pack(
            HEADER_PREFIX_FMT,
            self.magic, self.format_version, self.header_size,
            int(self.weight_tier), int(self.draft_tier), int(self.model_family) if v2 else 0,
            int(self.flags), self.num_tensors, self.tensor_desc_size,
            self.table_offset, self.table_bytes, self.json_meta_offset, self.json_meta_bytes,
            self.data_offset, self.data_bytes, self.total_file_bytes,
            self.model_fp, self.source_sha256,
        )
        if v2:
            tail = struct.pack(
                HEADER_V2_FMT, self.unwired_data_offset, self.unwired_data_bytes,
                int(self.tokenizer_kind), b"\x00" * 7,
            ) + b"\x00" * HEADER_V2_PAD_BYTES
        else:
            tail = b"\x00" * HEADER_V1_PAD_BYTES
        out = prefix + self.dims.pack() + tail
        if len(out) != STATOR_HEADER_BYTES:
            raise RuntimeError(f"packed header is {len(out)} B, expected {STATOR_HEADER_BYTES}")
        return out

    @classmethod
    def unpack(cls, raw: bytes) -> "StatorHeader":
        if len(raw) < STATOR_HEADER_BYTES:
            raise ValueError(f"header truncated: {len(raw)} < {STATOR_HEADER_BYTES}")
        raw = bytes(raw[:STATOR_HEADER_BYTES])
        (magic, ver, hsize, wtier, dtier, fam, flags, ntens, dsize, toff, tbytes, joff, jbytes,
         doff, dbytes, total, fp, src) = struct.unpack_from(HEADER_PREFIX_FMT, raw, 0)
        if magic not in KNOWN_MAGICS:
            raise ValueError(f"bad magic {magic!r}")
        if ver not in (FORMAT_VERSION_V1, FORMAT_VERSION_V2):
            raise ValueError(f"unsupported format_version {ver}")
        h = cls(
            format_version=ver, weight_tier=wtier, draft_tier=dtier, model_family=fam, flags=flags,
            num_tensors=ntens, table_offset=toff, table_bytes=tbytes, json_meta_offset=joff,
            json_meta_bytes=jbytes, data_offset=doff, data_bytes=dbytes, total_file_bytes=total,
            model_fp=fp, source_sha256=src,
            dims=StatorModelDims(raw[OFF_DIMS:OFF_DIMS + STATOR_MODEL_DIMS_BYTES]),
            magic=magic, header_size=hsize, tensor_desc_size=dsize,
        )
        if ver == FORMAT_VERSION_V1:
            h.model_family = 0  # reserved_u16 IGNORED for v1; v2 fields never read
        else:
            uo, ub, tk, _res = struct.unpack_from(HEADER_V2_FMT, raw, OFF_UNWIRED_DATA_OFFSET)
            h.unwired_data_offset, h.unwired_data_bytes, h.tokenizer_kind = uo, ub, tk
        return h


# ---------------------------------------------------------------------------
# StatorTensorDesc
# ---------------------------------------------------------------------------
@dataclass
class StatorTensorDesc:
    name: str
    dtype: int
    quant_kind: int
    shape: tuple[int, ...]
    data_offset: int = 0
    byte_length: int = 0
    layout_flags: int = TensorLayoutFlags.ROW_MAJOR
    group_size: int = 0
    aux_offset: int = 0
    aux_bytes: int = 0
    scalar_scale: float = 1.0
    tensor_flags: int = TensorFlags.NONE  # v1: forced to 0 on pack
    checksum_xxh64: int = 0

    def pack(self, format_version: int = FORMAT_VERSION_V2) -> bytes:
        name_b = self.name.encode("utf-8")
        if len(name_b) >= STATOR_NAME_MAX:
            raise ValueError(f"Tensor name exceeds {STATOR_NAME_MAX - 1} bytes: {self.name}")
        if not 1 <= len(self.shape) <= 4:
            raise ValueError(f"ndim {len(self.shape)} not in 1..4 for {self.name}")
        padded = list(self.shape) + [0] * (4 - len(self.shape))
        tflags = int(self.tensor_flags) if format_version == FORMAT_VERSION_V2 else 0
        return struct.pack(
            TENSOR_DESC_FMT,
            name_b.ljust(STATOR_NAME_MAX, b"\x00"),
            int(self.dtype), int(self.quant_kind), len(self.shape), int(self.layout_flags),
            int(self.group_size), *padded,
            self.data_offset, self.byte_length, self.aux_offset, self.aux_bytes,
            float(self.scalar_scale), tflags, self.checksum_xxh64, b"\x00" * 40,
        )

    @classmethod
    def unpack(cls, raw: bytes, format_version: int = FORMAT_VERSION_V2) -> "StatorTensorDesc":
        if len(raw) != STATOR_TENSOR_DESC_BYTES:
            raise ValueError(f"descriptor must be {STATOR_TENSOR_DESC_BYTES} B, got {len(raw)}")
        (name_b, dtype, qk, ndim, lflags, gsz, s0, s1, s2, s3, doff, blen, aoff, abytes,
         scale, tflags, xxh, _res) = struct.unpack(TENSOR_DESC_FMT, raw)
        return cls(
            name=name_b.split(b"\x00", 1)[0].decode("utf-8"), dtype=dtype, quant_kind=qk,
            shape=(s0, s1, s2, s3)[:ndim], data_offset=doff, byte_length=blen, layout_flags=lflags,
            group_size=gsz, aux_offset=aoff, aux_bytes=abytes, scalar_scale=scale,
            tensor_flags=tflags if format_version == FORMAT_VERSION_V2 else 0, checksum_xxh64=xxh,
        )


# ---------------------------------------------------------------------------
# Reading
# ---------------------------------------------------------------------------
def read_bundle_header(path: str | os.PathLike[str]) -> StatorHeader:
    """Read + decode only the first 4096 bytes of a STATOR01/DYNAMO01 v1/v2 bundle (no payload I/O)."""
    with open(path, "rb") as f:
        return StatorHeader.unpack(f.read(STATOR_HEADER_BYTES))


def read_tensor_table(path: str | os.PathLike[str], header: StatorHeader | None = None) -> list[StatorTensorDesc]:
    h = header or read_bundle_header(path)
    with open(path, "rb") as f:
        f.seek(h.table_offset)
        blob = f.read(h.num_tensors * STATOR_TENSOR_DESC_BYTES)
    if len(blob) != h.num_tensors * STATOR_TENSOR_DESC_BYTES:
        raise ValueError("tensor table truncated")
    return [
        StatorTensorDesc.unpack(blob[i * STATOR_TENSOR_DESC_BYTES:(i + 1) * STATOR_TENSOR_DESC_BYTES], h.format_version)
        for i in range(h.num_tensors)
    ]


def read_json_meta(path: str | os.PathLike[str], header: StatorHeader | None = None) -> dict[str, Any] | None:
    h = header or read_bundle_header(path)
    if not h.json_meta_bytes:
        return None
    with open(path, "rb") as f:
        f.seek(h.json_meta_offset)
        return json.loads(f.read(h.json_meta_bytes).decode("utf-8"))


def read_tensor_payload(
    path: str | os.PathLike[str], header: StatorHeader, desc: StatorTensorDesc, aux: bool = False
) -> bytes:
    """Return a tensor's payload (or its aux companion), resolving wired vs unwired slab."""
    base = header.unwired_data_offset if (desc.tensor_flags & TensorFlags.UNWIRED) else header.data_offset
    off, n = (desc.aux_offset, desc.aux_bytes) if aux else (desc.data_offset, desc.byte_length)
    with open(path, "rb") as f:
        f.seek(base + off)
        return f.read(n)


def sha256_file(path: str | os.PathLike[str], chunk: int = 16 * 1024 * 1024) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while blob := f.read(chunk):
            h.update(blob)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Writing
# ---------------------------------------------------------------------------
@dataclass
class TensorInput:
    """One tensor to emit: payload (+ optional aux companion) and descriptor metadata."""

    name: str
    dtype: int
    quant_kind: int
    shape: tuple[int, ...]
    data: bytes
    aux: bytes | None = None
    layout_flags: int = TensorLayoutFlags.ROW_MAJOR
    group_size: int = 0
    scalar_scale: float = 1.0
    tensor_flags: int = TensorFlags.NONE  # v2 only; kTensorUnwired routes into the unwired slab
    checksum_xxh64: int = 0


def _layout_slab(items: list[tuple[int, TensorInput]], descs: dict[int, StatorTensorDesc]) -> tuple[int, list[tuple[int, bytes]]]:
    """128 B-align each tensor (+ aux) within one slab. Returns (cursor, [(offset, blob)])."""
    cursor = 0
    blobs: list[tuple[int, bytes]] = []
    for idx, t in items:
        off = align_up(cursor, STATOR_TENSOR_ALIGN)
        blobs.append((off, t.data))
        cursor = off + len(t.data)
        aux_off = aux_len = 0
        if t.aux:
            aux_off = align_up(cursor, STATOR_TENSOR_ALIGN)
            blobs.append((aux_off, t.aux))
            cursor = aux_off + len(t.aux)
            aux_len = len(t.aux)
        descs[idx] = StatorTensorDesc(
            name=t.name, dtype=t.dtype, quant_kind=t.quant_kind, shape=tuple(t.shape),
            data_offset=off, byte_length=len(t.data), layout_flags=t.layout_flags,
            group_size=t.group_size, aux_offset=aux_off, aux_bytes=aux_len,
            scalar_scale=t.scalar_scale, tensor_flags=t.tensor_flags, checksum_xxh64=t.checksum_xxh64,
        )
    return cursor, blobs


def _write_bundle(
    output_path: Path,
    version: int,
    tensors: Sequence[TensorInput],
    *,
    weight_tier: int,
    draft_tier: int,
    flags: int,
    model_family: int,
    tokenizer_kind: int,
    dims: StatorModelDims | bytes | None,
    metadata_json: dict[str, Any] | None,
    model_fp: bytes,
    source_sha256: bytes,
    magic: bytes = STATOR_MAGIC,
) -> StatorHeader:
    output_path = Path(output_path)
    wired = [(i, t) for i, t in enumerate(tensors) if not (t.tensor_flags & TensorFlags.UNWIRED)]
    unwired = [(i, t) for i, t in enumerate(tensors) if t.tensor_flags & TensorFlags.UNWIRED]
    if version == FORMAT_VERSION_V1 and (unwired or any(t.tensor_flags for t in tensors)):
        raise ValueError("v1 bundles cannot carry tensor_flags / unwired tensors")

    descs: dict[int, StatorTensorDesc] = {}
    w_cursor, w_blobs = _layout_slab(wired, descs)
    u_cursor, u_blobs = _layout_slab(unwired, descs)

    num_tensors = len(tensors)
    table_offset = STATOR_HEADER_BYTES
    table_bytes = num_tensors * STATOR_TENSOR_DESC_BYTES
    json_raw = json.dumps(metadata_json, separators=(",", ":")).encode("utf-8") if metadata_json else b""
    json_off = table_offset + table_bytes if json_raw else 0

    data_offset = align_up(table_offset + table_bytes + len(json_raw), STATOR_PAGE_ALIGN)
    data_bytes = align_up(w_cursor, STATOR_PAGE_ALIGN)
    unwired_offset = unwired_bytes = 0
    total = data_offset + data_bytes
    if unwired:
        unwired_offset = total  # 16 KiB aligned (data_offset and data_bytes both are)
        unwired_bytes = align_up(u_cursor, STATOR_PAGE_ALIGN)
        total = unwired_offset + unwired_bytes

    if dims is None:
        dims = StatorModelDims()
    elif isinstance(dims, (bytes, bytearray)):
        dims = StatorModelDims(bytes(dims))

    header = StatorHeader(
        format_version=version, weight_tier=weight_tier, draft_tier=draft_tier,
        model_family=model_family if version == FORMAT_VERSION_V2 else 0, flags=flags,
        num_tensors=num_tensors, table_offset=table_offset, table_bytes=table_bytes,
        json_meta_offset=json_off, json_meta_bytes=len(json_raw), data_offset=data_offset,
        data_bytes=data_bytes, total_file_bytes=total, model_fp=model_fp, source_sha256=source_sha256,
        dims=dims, unwired_data_offset=unwired_offset, unwired_data_bytes=unwired_bytes,
        tokenizer_kind=tokenizer_kind if version == FORMAT_VERSION_V2 else 0, magic=magic,
    )
    header_raw = header.pack()  # validates magic / v2 family / tokenizer

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".part")
    try:
        with tmp.open("wb") as f:
            f.write(header_raw)
            for i in range(num_tensors):
                f.write(descs[i].pack(version))
            if json_raw:
                f.write(json_raw)
            if f.tell() < data_offset:
                f.write(b"\x00" * (data_offset - f.tell()))
            for off, blob in w_blobs:
                f.seek(data_offset + off)
                f.write(blob)
            for off, blob in u_blobs:
                f.seek(unwired_offset + off)
                f.write(blob)
            if total > f.tell():  # extend to full size (zero-filled tail)
                f.seek(total - 1)
                f.write(b"\x00")
        os.replace(tmp, output_path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return header


def write_v1_bundle(
    output_path: str | os.PathLike[str],
    tensors: Sequence[TensorInput],
    *,
    weight_tier: int = 0,
    draft_tier: int = 0,
    flags: int = 0,
    dims: StatorModelDims | bytes | None = None,
    metadata_json: dict[str, Any] | None = None,
    model_fp: bytes = b"\x00" * 32,
    source_sha256: bytes = b"\x00" * 32,
    magic: bytes = STATOR_MAGIC,
) -> StatorHeader:
    """Emit a v1 bundle (Inkling2): bytes 18..19 and 344..4095 zero, tensor_flags 0.

    `magic=DYNAMO_MAGIC` emits the legacy `DYNAMO01` magic (byte-identical to historical `.dynamo` v1 files).
    """
    return _write_bundle(
        Path(output_path), FORMAT_VERSION_V1, tensors, weight_tier=weight_tier, draft_tier=draft_tier,
        flags=flags, model_family=0, tokenizer_kind=0, dims=dims, metadata_json=metadata_json,
        model_fp=model_fp, source_sha256=source_sha256, magic=magic,
    )


def write_v2_bundle(
    output_path: str | os.PathLike[str],
    tensors: Sequence[TensorInput],
    *,
    model_family: int,
    tokenizer_kind: int,
    weight_tier: int = 0,
    draft_tier: int = 0,
    flags: int = 0,
    dims: StatorModelDims | bytes | None = None,
    metadata_json: dict[str, Any] | None = None,
    model_fp: bytes = b"\x00" * 32,
    source_sha256: bytes = b"\x00" * 32,
    magic: bytes = STATOR_MAGIC,
) -> StatorHeader:
    """Emit a v2 bundle. Tensors with `TensorFlags.UNWIRED` go to the trailing unwired slab.

    `magic=DYNAMO_MAGIC` emits the legacy `DYNAMO01` magic (compat tests).
    """
    return _write_bundle(
        Path(output_path), FORMAT_VERSION_V2, tensors, weight_tier=weight_tier, draft_tier=draft_tier,
        flags=flags, model_family=model_family, tokenizer_kind=tokenizer_kind, dims=dims,
        metadata_json=metadata_json, model_fp=model_fp, source_sha256=source_sha256, magic=magic,
    )
