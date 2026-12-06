"""`tools/common/stator_format.py` vs `include/stator/{format,types}.hpp`: layout, enums, STATOR01 / DYNAMO01 compat.

Property-style tests (AGENTS.md mandate): every property runs over a deterministic seeded corpus
(`random.Random(seed)`), and, when `hypothesis` is importable, additionally under
`@settings(derandomize=True, database=None)`.  No numpy / torch needed (stdlib-only module under test).
"""

from __future__ import annotations

import ctypes
import random
import re
import struct
import tempfile
from pathlib import Path

import pytest

from tools.common import stator_format as df

try:  # hypothesis is optional: seeded loops below always run
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_HYPOTHESIS = False

REPO = Path(__file__).resolve().parents[2]
FORMAT_HPP = REPO / "include" / "stator" / "format.hpp"
TYPES_HPP = REPO / "include" / "stator" / "types.hpp"
SEEDS = range(40)
PAGE = df.STATOR_PAGE_ALIGN
ALIGN = df.STATOR_TENSOR_ALIGN


# ---------------------------------------------------------------------------
# ctypes mirror of the C++ structs (independent of the struct-format strings in the module under test)
# ---------------------------------------------------------------------------
class _CDims(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [(n, ctypes.c_uint32) for n in df._DIMS_FIELDS[:30]] + \
               [(n, ctypes.c_float) for n in df._DIMS_FIELDS[30:]] + [("reserved", ctypes.c_uint32 * 8)]


class _CHeader(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("magic", ctypes.c_char * 8), ("format_version", ctypes.c_uint32), ("header_size", ctypes.c_uint32),
        ("weight_tier", ctypes.c_uint8), ("draft_tier", ctypes.c_uint8), ("model_family", ctypes.c_uint16),
        ("flags", ctypes.c_uint32), ("num_tensors", ctypes.c_uint32), ("tensor_desc_size", ctypes.c_uint32),
        ("table_offset", ctypes.c_uint64), ("table_bytes", ctypes.c_uint64),
        ("json_meta_offset", ctypes.c_uint64), ("json_meta_bytes", ctypes.c_uint64),
        ("data_offset", ctypes.c_uint64), ("data_bytes", ctypes.c_uint64), ("total_file_bytes", ctypes.c_uint64),
        ("model_fp_blake3", ctypes.c_uint8 * 32), ("source_sha256", ctypes.c_uint8 * 32),
        ("dims", _CDims),
        ("unwired_data_offset", ctypes.c_uint64), ("unwired_data_bytes", ctypes.c_uint64),
        ("tokenizer_kind", ctypes.c_uint8), ("v2_reserved", ctypes.c_uint8 * 7),
        ("padding", ctypes.c_uint8 * (4096 - 368)),
    ]


class _CDesc(ctypes.LittleEndianStructure):
    _pack_ = 1
    _fields_ = [
        ("name", ctypes.c_char * 128), ("dtype", ctypes.c_uint16), ("quant_kind", ctypes.c_uint16),
        ("ndim", ctypes.c_uint8), ("layout_flags", ctypes.c_uint8), ("group_size", ctypes.c_uint16),
        ("shape", ctypes.c_uint64 * 4), ("data_offset", ctypes.c_uint64), ("byte_length", ctypes.c_uint64),
        ("aux_offset", ctypes.c_uint64), ("aux_bytes", ctypes.c_uint64), ("scalar_scale", ctypes.c_float),
        ("tensor_flags", ctypes.c_uint32), ("checksum_xxh64", ctypes.c_uint64),
        ("reserved", ctypes.c_uint8 * 40),
    ]


def _t(name, data, **kw):
    return df.TensorInput(name=name, dtype=df.DTypeId.U8, quant_kind=df.QuantKind.NONE,
                          shape=(len(data),), data=data, **kw)


# ---------------------------------------------------------------------------
# format.hpp / types.hpp parsing helpers
# ---------------------------------------------------------------------------
needs_hpp = pytest.mark.skipif(not (FORMAT_HPP.exists() and TYPES_HPP.exists()),
                               reason="include/stator/{format,types}.hpp not present")


def _eval_cpp_int(expr: str) -> int:
    expr = re.sub(r"(?<=[0-9a-fA-F])[uU][lL]{0,2}\b", "", expr.strip())
    if not re.fullmatch(r"[0-9a-fA-Fx\s<>|()]+", expr):
        raise ValueError(f"unsupported enumerator expression {expr!r}")
    return int(eval(expr, {"__builtins__": {}}, {}))  # noqa: S307 - charset-restricted constant expression


def _parse_hpp_enums(text: str) -> dict[str, dict[str, int]]:
    text = re.sub(r"//[^\n]*", "", text)
    out: dict[str, dict[str, int]] = {}
    for m in re.finditer(r"\benum\s+(?:class\s+)?(\w+)\s*(?::\s*\w+)?\s*\{(.*?)\}\s*;", text, re.S):
        members: dict[str, int] = {}
        for item in m.group(2).split(","):
            item = item.strip()
            if not item:
                continue
            name, eq, expr = item.partition("=")
            if not eq:
                raise ValueError(f"enumerator without explicit value in {m.group(1)}: {item!r}")
            members[name.strip()] = _eval_cpp_int(expr)
        out[m.group(1)] = members
    return out


def _norm(name: str) -> str:
    return name.replace("_", "").lower()


def _py_enum_members(cls) -> dict[str, int]:
    if hasattr(cls, "__members__"):
        return {_norm(n): int(m) for n, m in cls.__members__.items()}  # includes aliases
    return {_norm(k): int(v) for k, v in vars(cls).items() if k.isupper() and isinstance(v, int)}


def _py_canonical_members(cls) -> dict[str, int]:
    if hasattr(cls, "__members__"):
        return {_norm(m.name): int(m) for m in cls}  # excludes aliases
    return _py_enum_members(cls)


# ---------------------------------------------------------------------------
# Sizes / offsets / constants / enums
# ---------------------------------------------------------------------------
def test_sizes():
    assert struct.calcsize(df.TENSOR_DESC_FMT) == 256
    assert struct.calcsize(df.DIMS_FMT) == 192
    assert (struct.calcsize(df.HEADER_PREFIX_FMT) + 192 + struct.calcsize(df.HEADER_V2_FMT)
            + df.HEADER_V2_PAD_BYTES) == 4096
    assert ctypes.sizeof(_CDims) == 192
    assert ctypes.sizeof(_CHeader) == 4096
    assert ctypes.sizeof(_CDesc) == 256
    assert len(df.StatorHeader().pack()) == 4096
    assert len(df.StatorHeader(format_version=2, model_family=2, tokenizer_kind=3).pack()) == 4096
    assert df.HEADER_V1_PAD_BYTES == 3752
    assert df.HEADER_V2_PAD_BYTES == 3728
    assert (df.STATOR_HEADER_BYTES, df.STATOR_TENSOR_DESC_BYTES, df.STATOR_MODEL_DIMS_BYTES) == (4096, 256, 192)
    assert (df.STATOR_PAGE_ALIGN, df.STATOR_TENSOR_ALIGN, df.STATOR_NAME_MAX) == (16384, 128, 128)


def test_header_offsets():
    exp = {"format_version": 8, "header_size": 12, "weight_tier": 16, "draft_tier": 17, "model_family": 18,
           "flags": 20, "num_tensors": 24, "tensor_desc_size": 28, "table_offset": 32, "table_bytes": 40,
           "json_meta_offset": 48, "json_meta_bytes": 56, "data_offset": 64, "data_bytes": 72,
           "total_file_bytes": 80, "model_fp_blake3": 88, "source_sha256": 120, "dims": 152,
           "unwired_data_offset": 344, "unwired_data_bytes": 352, "tokenizer_kind": 360, "v2_reserved": 361,
           "padding": 368}
    for k, v in exp.items():
        assert getattr(_CHeader, k).offset == v, k
    consts = {"format_version": df.OFF_FORMAT_VERSION, "header_size": df.OFF_HEADER_SIZE,
              "weight_tier": df.OFF_WEIGHT_TIER, "draft_tier": df.OFF_DRAFT_TIER, "model_family": df.OFF_MODEL_FAMILY,
              "flags": df.OFF_FLAGS, "num_tensors": df.OFF_NUM_TENSORS, "tensor_desc_size": df.OFF_TENSOR_DESC_SIZE,
              "table_offset": df.OFF_TABLE_OFFSET, "json_meta_offset": df.OFF_JSON_META_OFFSET,
              "data_offset": df.OFF_DATA_OFFSET, "data_bytes": df.OFF_DATA_BYTES,
              "total_file_bytes": df.OFF_TOTAL_FILE_BYTES, "model_fp_blake3": df.OFF_MODEL_FP,
              "source_sha256": df.OFF_SOURCE_SHA256, "dims": df.OFF_DIMS,
              "unwired_data_offset": df.OFF_UNWIRED_DATA_OFFSET, "unwired_data_bytes": df.OFF_UNWIRED_DATA_BYTES,
              "tokenizer_kind": df.OFF_TOKENIZER_KIND, "v2_reserved": df.OFF_V2_RESERVED, "padding": df.OFF_PADDING}
    for k, v in consts.items():
        assert exp[k] == v, k


def test_desc_offsets():
    exp = {"dtype": 128, "quant_kind": 130, "ndim": 132, "layout_flags": 133, "group_size": 134,
           "shape": 136, "data_offset": 168, "byte_length": 176, "aux_offset": 184, "aux_bytes": 192,
           "scalar_scale": 200, "tensor_flags": 204, "checksum_xxh64": 208, "reserved": 216}
    for k, v in exp.items():
        assert getattr(_CDesc, k).offset == v, k
    consts = {"dtype": df.DESC_OFF_DTYPE, "quant_kind": df.DESC_OFF_QUANT_KIND, "ndim": df.DESC_OFF_NDIM,
              "layout_flags": df.DESC_OFF_LAYOUT_FLAGS, "group_size": df.DESC_OFF_GROUP_SIZE,
              "shape": df.DESC_OFF_SHAPE, "data_offset": df.DESC_OFF_DATA_OFFSET,
              "byte_length": df.DESC_OFF_BYTE_LENGTH, "aux_offset": df.DESC_OFF_AUX_OFFSET,
              "aux_bytes": df.DESC_OFF_AUX_BYTES, "scalar_scale": df.DESC_OFF_SCALAR_SCALE,
              "tensor_flags": df.DESC_OFF_TENSOR_FLAGS, "checksum_xxh64": df.DESC_OFF_CHECKSUM,
              "reserved": df.DESC_OFF_RESERVED}
    for k, v in consts.items():
        assert exp[k] == v, k


@needs_hpp
def test_header_matches_hpp_static_asserts():
    """Every `offsetof(...) == N` / `sizeof(...) == N` in format.hpp must equal the ctypes mirror."""
    text = FORMAT_HPP.read_text()
    found = re.findall(r"offsetof\((StatorHeader|StatorTensorDesc),\s*(\w+)\)\s*==\s*(\d+)", text)
    assert len(found) >= 10, f"expected the format.hpp layout static_asserts, found {len(found)}"
    for cls, field, off in found:
        ctype = _CHeader if cls == "StatorHeader" else _CDesc
        assert getattr(ctype, field).offset == int(off), f"{cls}.{field}"
    sizes = {"StatorModelDims": ctypes.sizeof(_CDims), "StatorHeader": ctypes.sizeof(_CHeader),
             "StatorTensorDesc": ctypes.sizeof(_CDesc)}
    seen = set()
    for name, n in re.findall(r"sizeof\((\w+)\)\s*==\s*(\d+)", text):
        if name in sizes:
            assert sizes[name] == int(n), name
            seen.add(name)
    assert seen == set(sizes)


@needs_hpp
def test_constants_match_hpp():
    text = FORMAT_HPP.read_text()
    consts = {m.group(1): int(m.group(2)) for m in
              re.finditer(r"constexpr\s+\w+\s+(k\w+)\s*=\s*(\d+)\s*;", text)}
    assert consts["kFormatVersionV1"] == df.FORMAT_VERSION_V1
    assert consts["kFormatVersionV2"] == df.FORMAT_VERSION_V2
    assert consts["kHeaderBytes"] == df.STATOR_HEADER_BYTES
    assert consts["kTensorDescBytes"] == df.STATOR_TENSOR_DESC_BYTES
    assert consts["kPageAlign"] == df.STATOR_PAGE_ALIGN
    assert consts["kTensorAlign"] == df.STATOR_TENSOR_ALIGN
    assert consts["kNameMax"] == df.STATOR_NAME_MAX
    for sym, expected in (("kStatorMagic", df.STATOR_MAGIC), ("kDynamoMagic", df.DYNAMO_MAGIC)):
        m = re.search(sym + r"\[8\]\s*=\s*\{([^}]*)\}", text)
        assert m, sym
        chars = re.findall(r"'(.)'", m.group(1))
        assert "".join(chars).encode() == expected, sym
    assert df.STATOR_MAGIC == b"STATOR01" and df.DYNAMO_MAGIC == b"DYNAMO01"
    assert df.KNOWN_MAGICS == (b"STATOR01", b"DYNAMO01")


@needs_hpp
def test_all_enums_match_hpp():
    """Every enumerator of every wire enum in types.hpp / format.hpp, in both directions."""
    enums = {**_parse_hpp_enums(TYPES_HPP.read_text()), **_parse_hpp_enums(FORMAT_HPP.read_text())}
    plain = {"DType": df.DTypeId, "QuantKind": df.QuantKind, "ModelFamily": df.ModelFamily,
             "TokenizerKind": df.TokenizerKind}
    flags = {"TensorLayoutFlags": (df.TensorLayoutFlags, "kLayout"), "TensorFlags": (df.TensorFlags, "kTensor")}
    for cpp_name, py in plain.items():
        cpp = {_norm(n): v for n, v in enums[cpp_name].items()}
        assert cpp, cpp_name
        py_all, py_canon = _py_enum_members(py), _py_canonical_members(py)
        for n, v in cpp.items():
            assert py_all.get(n) == v, f"{cpp_name}.{n}: C++ {v} vs python {py_all.get(n)}"
        for n, v in py_canon.items():
            assert cpp.get(n) == v, f"{cpp_name}.{n}: python {v} has no C++ twin"
    for cpp_name, (py, prefix) in flags.items():
        cpp = {_norm(n[len(prefix):] if n.startswith(prefix) else n): v for n, v in enums[cpp_name].items()}
        py_all = _py_enum_members(py)
        assert cpp, cpp_name
        assert py_all == cpp, f"{cpp_name}: {py_all} != {cpp}"


def test_enum_spot_values():
    assert df.QuantKind.FP8_Block128 == 11 and df.QuantKind.FP8_Embedding == 12
    assert df.QuantKind.FP8_BLOCK128 is df.QuantKind.FP8_Block128
    assert df.QuantKind.EXL3_MCG_K3 == 10
    assert df.TensorFlags.UNWIRED == 1 and df.TensorFlags.MTP_MODULE == 2
    assert (df.ModelFamily.INKLING2, df.ModelFamily.QWEN4) == (1, 2)
    assert df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON == 3
    assert df.TensorLayoutFlags.CUTLASS_NVFP4_SCALE_SWIZZLE == 1 << 4
    assert df.TensorLayoutFlags.FP8_BLOCK128_COL_MAJOR_SCALE == 1 << 5
    assert df.DType is df.DTypeId


def test_unpack_via_ctypes():
    h = df.StatorHeader(format_version=2, model_family=2, tokenizer_kind=3, unwired_data_offset=0x4000,
                        unwired_data_bytes=0x8000, weight_tier=5, flags=7)
    c = _CHeader.from_buffer_copy(h.pack())
    assert (c.format_version, c.model_family, c.tokenizer_kind) == (2, 2, 3)
    assert (c.unwired_data_offset, c.unwired_data_bytes) == (0x4000, 0x8000)
    assert c.magic == b"STATOR01"
    d = df.StatorTensorDesc("x", 1, 12, (3, 4), scalar_scale=0.005126953125, tensor_flags=3).pack()
    cd = _CDesc.from_buffer_copy(d)
    assert (cd.tensor_flags, cd.ndim, cd.quant_kind) == (3, 2, 12)
    assert cd.scalar_scale == 0.005126953125


# ---------------------------------------------------------------------------
# Random corpus generators (deterministic by seed)
# ---------------------------------------------------------------------------
def _rand_header(rng: random.Random) -> df.StatorHeader:
    v2 = rng.random() < 0.5
    return df.StatorHeader(
        format_version=2 if v2 else 1, weight_tier=rng.randrange(256), draft_tier=rng.randrange(256),
        model_family=rng.choice([1, 2, 7, 65535]) if v2 else rng.randrange(65536),
        flags=rng.getrandbits(32), num_tensors=rng.getrandbits(32), table_offset=rng.getrandbits(64),
        table_bytes=rng.getrandbits(64), json_meta_offset=rng.getrandbits(64), json_meta_bytes=rng.getrandbits(64),
        data_offset=rng.getrandbits(64), data_bytes=rng.getrandbits(64), total_file_bytes=rng.getrandbits(64),
        model_fp=rng.randbytes(32), source_sha256=rng.randbytes(32),
        dims=df.StatorModelDims(rng.randbytes(192)),
        unwired_data_offset=rng.getrandbits(64) if v2 else 0, unwired_data_bytes=rng.getrandbits(64) if v2 else 0,
        tokenizer_kind=rng.randrange(1, 256) if v2 else 0, magic=rng.choice(df.KNOWN_MAGICS),
    )


def _rand_tensors(rng: random.Random, *, v2: bool) -> list[df.TensorInput]:
    out = []
    for i in range(rng.randint(1, 6)):
        data = rng.randbytes(rng.randint(1, 700))
        aux = rng.randbytes(rng.randint(1, 90)) if rng.random() < 0.4 else None
        out.append(df.TensorInput(
            name=f"t{i}." + "x" * rng.randint(0, 100), dtype=rng.randint(0, 13), quant_kind=rng.randint(0, 12),
            shape=tuple(rng.randint(1, 2 ** 40) for _ in range(rng.randint(1, 4))), data=data, aux=aux,
            layout_flags=rng.randrange(64), group_size=rng.randrange(65536),
            scalar_scale=rng.randrange(-2048, 2048) / 1024.0,  # exact in F32
            tensor_flags=rng.choice([0, 1, 2, 3]) if v2 else 0, checksum_xxh64=rng.getrandbits(64)))
    return out


def _rand_meta(rng: random.Random) -> dict | None:
    if rng.random() < 0.3:
        return None
    return {"family": rng.choice(["qwen4", "inkling2"]), "n": rng.randrange(10 ** 9), "xs": [rng.random() for _ in range(3)]}


# ---------------------------------------------------------------------------
# Properties
# ---------------------------------------------------------------------------
def _check_header_roundtrip(seed: int) -> None:
    h = _rand_header(random.Random(seed))
    raw = h.pack()
    assert len(raw) == 4096
    back = df.StatorHeader.unpack(raw)
    assert back.magic == h.magic and back.is_stator_magic == (h.magic == df.STATOR_MAGIC)
    assert back.pack() == raw  # byte-identical re-pack (original magic preserved)
    c = _CHeader.from_buffer_copy(raw)
    assert c.magic == h.magic and c.format_version == h.format_version and c.flags == h.flags
    assert (c.table_offset, c.json_meta_bytes, c.data_offset, c.total_file_bytes) == \
        (h.table_offset, h.json_meta_bytes, h.data_offset, h.total_file_bytes)
    assert bytes(c.model_fp_blake3) == h.model_fp and bytes(c.source_sha256) == h.source_sha256
    assert bytes(c.dims) == h.dims.raw
    if h.is_v2:
        assert back.unwired_data_offset == h.unwired_data_offset and back.tokenizer_kind == h.tokenizer_kind
        assert c.model_family == h.model_family and c.tokenizer_kind == h.tokenizer_kind
        assert raw[361:] == b"\x00" * (4096 - 361)
    else:
        assert raw[18:20] == b"\x00\x00" and raw[344:] == b"\x00" * (4096 - 344)  # v2 bytes forced to zero
        assert back.model_family == 0 and back.family == df.ModelFamily.INKLING2


@pytest.mark.parametrize("seed", SEEDS)
def test_header_pack_unpack_property(seed):
    _check_header_roundtrip(seed)


def _check_desc_roundtrip(seed: int) -> None:
    rng = random.Random(seed)
    t = _rand_tensors(rng, v2=True)[0]
    d = df.StatorTensorDesc(
        name=t.name, dtype=t.dtype, quant_kind=t.quant_kind, shape=t.shape, data_offset=rng.getrandbits(64),
        byte_length=rng.getrandbits(64), layout_flags=t.layout_flags, group_size=t.group_size,
        aux_offset=rng.getrandbits(64), aux_bytes=rng.getrandbits(64), scalar_scale=t.scalar_scale,
        tensor_flags=t.tensor_flags, checksum_xxh64=t.checksum_xxh64)
    raw = d.pack(df.FORMAT_VERSION_V2)
    assert len(raw) == 256 and raw[216:] == b"\x00" * 40
    assert df.StatorTensorDesc.unpack(raw, df.FORMAT_VERSION_V2) == d
    c = _CDesc.from_buffer_copy(raw)
    assert c.name == t.name.encode() and c.ndim == len(t.shape) and list(c.shape)[:c.ndim] == list(t.shape)
    assert (c.dtype, c.quant_kind, c.layout_flags, c.group_size) == (t.dtype, t.quant_kind, t.layout_flags, t.group_size)
    assert (c.data_offset, c.byte_length, c.aux_offset, c.aux_bytes) == (d.data_offset, d.byte_length, d.aux_offset, d.aux_bytes)
    assert c.scalar_scale == t.scalar_scale and c.tensor_flags == t.tensor_flags and c.checksum_xxh64 == t.checksum_xxh64
    v1 = df.StatorTensorDesc.unpack(d.pack(df.FORMAT_VERSION_V1), df.FORMAT_VERSION_V1)
    assert v1.tensor_flags == 0 and d.pack(df.FORMAT_VERSION_V1)[204:208] == b"\x00" * 4


@pytest.mark.parametrize("seed", SEEDS)
def test_desc_pack_unpack_property(seed):
    _check_desc_roundtrip(seed)


def _extents(descs, field_off, field_len, flag_unwired: bool):
    out = []
    for d in descs:
        if bool(d.tensor_flags & df.TensorFlags.UNWIRED) == flag_unwired:
            out.append((getattr(d, field_off), getattr(d, field_off) + getattr(d, field_len)))
    return out


def _verify_bundle(path: Path, tensors, hdr: df.StatorHeader, *, version: int, magic: bytes, meta) -> None:
    h = df.read_bundle_header(path)
    assert h == hdr and h.magic == magic and h.format_version == version
    assert h.is_stator_magic == (magic == df.STATOR_MAGIC)
    raw = path.read_bytes()
    assert raw[:8] == magic and len(raw) == h.total_file_bytes
    assert raw[:4096] == h.pack()
    assert h.data_offset % PAGE == 0 and h.data_bytes % PAGE == 0
    has_unwired = any(t.tensor_flags & df.TensorFlags.UNWIRED for t in tensors)
    if has_unwired:
        assert h.unwired_data_offset == h.data_offset + h.data_bytes
        assert h.unwired_data_offset % PAGE == 0 and h.unwired_data_bytes % PAGE == 0
        assert h.total_file_bytes == h.unwired_data_offset + h.unwired_data_bytes
    else:
        assert (h.unwired_data_offset, h.unwired_data_bytes) == (0, 0)
        assert h.total_file_bytes == h.data_offset + h.data_bytes
    if version == 1:
        assert h.model_family == 0 and h.tokenizer_kind == 0 and raw[344:4096] == b"\x00" * (4096 - 344)
    assert df.read_json_meta(path, h) == meta
    descs = df.read_tensor_table(path, h)
    assert [d.name for d in descs] == [t.name for t in tensors]
    for t, d in zip(tensors, descs):
        assert (d.dtype, d.quant_kind, d.shape, d.layout_flags, d.group_size) == \
            (t.dtype, t.quant_kind, tuple(t.shape), t.layout_flags, t.group_size)
        assert d.scalar_scale == t.scalar_scale and d.checksum_xxh64 == t.checksum_xxh64
        assert d.tensor_flags == (t.tensor_flags if version == 2 else 0)
        assert d.data_offset % ALIGN == 0 and (not t.aux or d.aux_offset % ALIGN == 0)
        assert df.read_tensor_payload(path, h, d) == t.data
        assert df.read_tensor_payload(path, h, d, aux=True) == (t.aux or b"")
    for unwired, slab_bytes in ((False, h.data_bytes), (True, h.unwired_data_bytes)):
        ext = sorted(_extents(descs, "data_offset", "byte_length", unwired)
                     + [e for e in _extents(descs, "aux_offset", "aux_bytes", unwired) if e[1] > e[0]])
        for (a0, a1), (b0, b1) in zip(ext, ext[1:]):
            assert a1 <= b0, "overlapping tensor extents"
        assert all(e1 <= slab_bytes for _, e1 in ext)


def _check_write_read(seed: int, version: int, magic: bytes) -> None:
    rng = random.Random(seed * 7919 + version)
    tensors = _rand_tensors(rng, v2=version == 2)
    meta = _rand_meta(rng)
    kw = dict(weight_tier=rng.randrange(256), draft_tier=rng.randrange(256), flags=rng.getrandbits(32),
              metadata_json=meta, model_fp=rng.randbytes(32), source_sha256=rng.randbytes(32), magic=magic)
    with tempfile.TemporaryDirectory() as td:
        p = Path(td) / "b.stator"
        if version == 1:
            hdr = df.write_v1_bundle(p, tensors, **kw)
        else:
            hdr = df.write_v2_bundle(p, tensors, model_family=rng.choice([1, 2]), tokenizer_kind=rng.randint(1, 3), **kw)
        _verify_bundle(p, tensors, hdr, version=version, magic=magic, meta=meta)
        assert not Path(str(p) + ".part").exists()


@pytest.mark.parametrize("seed", range(25))
@pytest.mark.parametrize("version", [1, 2])
@pytest.mark.parametrize("magic", [df.STATOR_MAGIC, df.DYNAMO_MAGIC], ids=["STATOR01", "DYNAMO01"])
def test_write_read_roundtrip_property(seed, version, magic):
    _check_write_read(seed, version, magic)


def test_default_writer_magic_is_stator01():
    with tempfile.TemporaryDirectory() as td:
        p1, p2 = Path(td) / "a.stator", Path(td) / "b.stator"
        df.write_v1_bundle(p1, [_t("a", b"1")])
        df.write_v2_bundle(p2, [_t("a", b"1")], model_family=2, tokenizer_kind=3)
        assert p1.read_bytes()[:8] == b"STATOR01" and p2.read_bytes()[:8] == b"STATOR01"
        assert df.read_bundle_header(p1).is_stator_magic and df.read_bundle_header(p2).is_stator_magic


def _check_magic_only_diff(seed: int, version: int) -> None:
    """STATOR01 and DYNAMO01 bundles of the same content differ in bytes 0..7 only."""
    rng = random.Random(seed + 1000 * version)
    tensors = _rand_tensors(rng, v2=version == 2)
    meta = _rand_meta(rng)
    fp, src = rng.randbytes(32), rng.randbytes(32)
    with tempfile.TemporaryDirectory() as td:
        a, b = Path(td) / "a.stator", Path(td) / "b.dynamo"
        common = dict(metadata_json=meta, model_fp=fp, source_sha256=src)
        if version == 1:
            df.write_v1_bundle(a, tensors, **common)
            df.write_v1_bundle(b, tensors, magic=df.DYNAMO_MAGIC, **common)
        else:
            df.write_v2_bundle(a, tensors, model_family=2, tokenizer_kind=3, **common)
            df.write_v2_bundle(b, tensors, model_family=2, tokenizer_kind=3, magic=df.DYNAMO_MAGIC, **common)
        ra, rb = a.read_bytes(), b.read_bytes()
        assert ra[:8] == b"STATOR01" and rb[:8] == b"DYNAMO01"
        assert ra[8:] == rb[8:] and len(ra) == len(rb)
        ha, hb = df.read_bundle_header(a), df.read_bundle_header(b)
        assert ha.family == hb.family and ha.format_version == hb.format_version
        assert df.read_tensor_table(a) == df.read_tensor_table(b)
        assert (ha.data_offset, ha.data_bytes, ha.total_file_bytes) == (hb.data_offset, hb.data_bytes, hb.total_file_bytes)


@pytest.mark.parametrize("seed", range(15))
@pytest.mark.parametrize("version", [1, 2])
def test_stator01_vs_dynamo01_differ_only_in_magic(seed, version):
    _check_magic_only_diff(seed, version)


# ---------------------------------------------------------------------------
# Legacy DYNAMO01 files built by hand through ctypes (independent of the writer under test)
# ---------------------------------------------------------------------------
def _handmade_bundle(version: int, magic: bytes, payload: bytes, *, family: int = 0, tokenizer: int = 0) -> bytes:
    desc = _CDesc()
    desc.name = b"hand.w"
    desc.dtype, desc.quant_kind, desc.ndim = int(df.DTypeId.U8), 0, 1
    desc.shape[0] = len(payload)
    desc.byte_length = len(payload)
    desc.scalar_scale = 1.0
    hdr = _CHeader()
    hdr.magic = magic
    hdr.format_version, hdr.header_size, hdr.num_tensors, hdr.tensor_desc_size = version, 4096, 1, 256
    hdr.table_offset, hdr.table_bytes = 4096, 256
    hdr.data_offset, hdr.data_bytes, hdr.total_file_bytes = 16384, 16384, 32768
    if version == 2:
        hdr.model_family, hdr.tokenizer_kind = family, tokenizer
    blob = bytearray(32768)
    blob[:4096] = bytes(hdr)
    blob[4096:4352] = bytes(desc)
    blob[16384:16384 + len(payload)] = payload
    return bytes(blob)


@pytest.mark.parametrize("magic", [b"DYNAMO01", b"STATOR01"])
def test_reads_handmade_v1(magic, tmp_path):
    payload = bytes(range(200))
    raw = _handmade_bundle(1, magic, payload)
    p = tmp_path / "legacy.bin"
    p.write_bytes(raw)
    h = df.read_bundle_header(p)
    assert h.format_version == 1 and h.magic == magic and h.family == df.ModelFamily.INKLING2
    assert h.is_stator_magic == (magic == b"STATOR01")
    (d,) = df.read_tensor_table(p, h)
    assert d.name == "hand.w" and d.shape == (200,) and d.tensor_flags == 0
    assert df.read_tensor_payload(p, h, d) == payload
    # the writer reproduces the hand-built bytes exactly (same layout arithmetic)
    q = tmp_path / "new.bin"
    df.write_v1_bundle(q, [df.TensorInput("hand.w", df.DTypeId.U8, df.QuantKind.NONE, (200,), payload)], magic=magic)
    assert q.read_bytes() == raw


@pytest.mark.parametrize("magic", [b"DYNAMO01", b"STATOR01"])
def test_reads_handmade_v2(magic, tmp_path):
    payload = bytes(range(255, 55, -1))
    raw = _handmade_bundle(2, magic, payload, family=2, tokenizer=3)
    p = tmp_path / "legacy2.bin"
    p.write_bytes(raw)
    h = df.read_bundle_header(p)
    assert h.is_v2 and h.family == df.ModelFamily.QWEN4 and h.tokenizer_kind == df.TokenizerKind.QWEN4_HF_TOKENIZER_JSON
    (d,) = df.read_tensor_table(p, h)
    assert df.read_tensor_payload(p, h, d) == payload
    q = tmp_path / "new2.bin"
    df.write_v2_bundle(q, [df.TensorInput("hand.w", df.DTypeId.U8, df.QuantKind.NONE, (200,), payload)],
                       model_family=2, tokenizer_kind=3, magic=magic)
    assert q.read_bytes() == raw


def test_unknown_magic_rejected(tmp_path):
    raw = bytearray(df.StatorHeader().pack())
    raw[:8] = b"NOTSTATR"
    with pytest.raises(ValueError):
        df.StatorHeader.unpack(bytes(raw))
    with pytest.raises(ValueError):
        df.StatorHeader(magic=b"NOTSTATR").pack()
    with pytest.raises(ValueError):
        df.write_v1_bundle(tmp_path / "x", [_t("a", b"1")], magic=b"BADMAGIC")
    assert not (tmp_path / "x").exists() and not (tmp_path / "x.part").exists()


# ---------------------------------------------------------------------------
# v1 / v2 semantics (ported from the dynamo format tests)
# ---------------------------------------------------------------------------
def test_v1_zeroes_v2_bytes():
    h = df.StatorHeader(model_family=2, tokenizer_kind=3, unwired_data_offset=99)  # v1: all ignored
    raw = h.pack()
    assert raw[18:20] == b"\x00\x00"
    assert raw[344:] == b"\x00" * (4096 - 344)
    d = df.StatorTensorDesc("a", 0, 0, (1,), tensor_flags=3).pack(df.FORMAT_VERSION_V1)
    assert d[204:208] == b"\x00" * 4


def test_v1_rejects_unwired(tmp_path):
    with pytest.raises(ValueError):
        df.write_v1_bundle(tmp_path / "x.stator", [_t("a", b"1", tensor_flags=df.TensorFlags.UNWIRED)])
    with pytest.raises(ValueError):
        df.write_v1_bundle(tmp_path / "x.stator", [_t("a", b"1", tensor_flags=df.TensorFlags.MTP_MODULE)])


def test_bad_version():
    raw = bytearray(df.StatorHeader().pack())
    struct.pack_into("<I", raw, 8, 3)
    with pytest.raises(ValueError):
        df.StatorHeader.unpack(bytes(raw))
    with pytest.raises(ValueError):
        df.StatorHeader.unpack(b"\x00" * 100)  # truncated


def test_unwired_slab_round_trip(tmp_path):
    wired_a, wired_b = b"\xaa" * 1000, b"\xbb" * 17
    ple = bytes(range(256)) * 100  # 25600 B
    tensors = [
        _t("w.a", wired_a, aux=b"\x11" * 40),
        df.TensorInput("ple", df.DTypeId.FP8_E4M3, df.QuantKind.FP8_Embedding, (200, 128), ple,
                       scalar_scale=0.005126953125, tensor_flags=df.TensorFlags.UNWIRED),
        _t("mtp.w", wired_b, tensor_flags=df.TensorFlags.MTP_MODULE),
    ]
    p = tmp_path / "q.stator"
    meta = {"schema": "dynamo.bundle/v2"}
    w = df.write_v2_bundle(p, tensors, model_family=df.ModelFamily.QWEN4,
                           tokenizer_kind=df.TokenizerKind.QWEN4_TIKTOKEN, metadata_json=meta)
    h = df.read_bundle_header(p)
    assert h == w and h.is_v2 and h.is_stator_magic
    assert h.family == df.ModelFamily.QWEN4 and h.tokenizer_kind == df.TokenizerKind.QWEN4_TIKTOKEN
    assert h.dims.is_zero()
    assert h.unwired_data_offset == h.data_offset + h.data_bytes  # after wired slab
    assert p.stat().st_size == h.total_file_bytes == h.unwired_data_offset + h.unwired_data_bytes
    assert df.read_json_meta(p) == meta
    by = {d.name: d for d in df.read_tensor_table(p, h)}
    assert by["ple"].tensor_flags == df.TensorFlags.UNWIRED and by["ple"].quant_kind == df.QuantKind.FP8_Embedding
    assert by["ple"].scalar_scale == 0.005126953125 and by["ple"].shape == (200, 128)
    assert by["ple"].data_offset == 0  # relative to the unwired slab
    assert by["mtp.w"].tensor_flags == df.TensorFlags.MTP_MODULE
    assert df.read_tensor_payload(p, h, by["ple"]) == ple
    assert df.read_tensor_payload(p, h, by["w.a"]) == wired_a
    assert df.read_tensor_payload(p, h, by["w.a"], aux=True) == b"\x11" * 40
    assert df.read_tensor_payload(p, h, by["mtp.w"]) == wired_b


def test_v2_requires_family_and_tokenizer(tmp_path):
    with pytest.raises(ValueError):
        df.write_v2_bundle(tmp_path / "x", [_t("a", b"1")], model_family=0, tokenizer_kind=3)
    with pytest.raises(ValueError):
        df.write_v2_bundle(tmp_path / "x", [_t("a", b"1")], model_family=2, tokenizer_kind=0)


def test_name_and_ndim_limits():
    with pytest.raises(ValueError):
        df.StatorTensorDesc("n" * 128, 0, 0, (1,)).pack()
    df.StatorTensorDesc("n" * 127, 0, 0, (1,)).pack()
    with pytest.raises(ValueError):
        df.StatorTensorDesc("a", 0, 0, ()).pack()
    with pytest.raises(ValueError):
        df.StatorTensorDesc("a", 0, 0, (1, 2, 3, 4, 5)).pack()


def test_dims_round_trip():
    d = df.StatorModelDims.from_fields(vocab_size_padded=201024, hidden_size=2304, rms_norm_eps=1e-6,
                                       dspark_tap_visits3=48)
    got = df.StatorHeader.unpack(df.StatorHeader(dims=d).pack()).dims.fields()
    assert got["vocab_size_padded"] == 201024 and got["dspark_tap_visits3"] == 48
    assert got["rms_norm_eps"] == pytest.approx(1e-6, abs=1e-12)
    with pytest.raises(TypeError):
        df.StatorModelDims.from_fields(nonsense=1)
    with pytest.raises(ValueError):
        df.StatorModelDims(b"\x00" * 191)


def test_align_up_property():
    rng = random.Random(0)
    for _ in range(200):
        a = rng.choice([1, 2, 128, 16384])
        x = rng.randrange(0, 10 ** 12)
        r = df.align_up(x, a)
        assert r % a == 0 and x <= r < x + a


# ---------------------------------------------------------------------------
# hypothesis variants (optional; seeded + derandomized)
# ---------------------------------------------------------------------------
if HAS_HYPOTHESIS:
    _SET = settings(derandomize=True, database=None, max_examples=40, deadline=None)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_header_roundtrip(seed):
        _check_header_roundtrip(seed)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_desc_roundtrip(seed):
        _check_desc_roundtrip(seed)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1), version=st.sampled_from([1, 2]),
           magic=st.sampled_from([df.STATOR_MAGIC, df.DYNAMO_MAGIC]))
    def test_hyp_write_read_roundtrip(seed, version, magic):
        _check_write_read(seed, version, magic)

    @_SET
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1), version=st.sampled_from([1, 2]))
    def test_hyp_magic_only_diff(seed, version):
        _check_magic_only_diff(seed, version)
