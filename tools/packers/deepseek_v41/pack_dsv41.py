"""DeepSeek-V4.1-Flash-1214 EXL3 (safetensors) -> pre-sharded `.stator` v2 bundles (TP=1 or TP=2).

Streaming, stdlib-only (no numpy / safetensors / torch): safetensors headers are parsed by hand, every output tensor
is planned from headers alone (exact offsets, shapes, dtypes, per-rank bytes), then ONE pass over the shards slices
each tensor for every rank and writes it straight to its final offset.  Peak RAM is a few chunk buffers (8 MiB) plus
the tensor plan -- never a tensor, let alone a shard.

Bundle layout per rank (identical to `stator_format._write_bundle`):
    [StatorHeader 4096][StatorTensorDesc * N][JSON meta][pad to 16 KiB][wired slab, 128 B-aligned tensors][pad 16 KiB]
All tensors are WIRED; the Engram table is an external local-NVMe file attached at load time via
`BundleLoadOptions::external_unwired_path`, so no unwired slab is emitted.

EXL3 linear `<base>` is stored as `<base>.trellis` (+ companions `<base>.suh`, `<base>.svh`, `<base>.mul1`), keeping the
checkpoint names.  `trellis` is `QuantKind.EXL3_V3_MUL1`, dtype I16, shape `[K/16, N/16, 16*bits]`, `group_size = bits`;
`suh` is the input sign/scale vector `[K]`, `svh` the output vector `[N]`, `mul1` a replicated scalar.  Companions are
`QuantKind.NONE` with their source dtype.  `trellis` is `[K/16, N/16, 8*k2]` with `k2 = 2*bpw` (2.5 bpw -> 40, 3.0 -> 48,
5.0 -> 80, 6.0 -> 96) and `group_size = k2`.

TP split rules (docs/plans/2026-12-16-deepseek-v41-math-contracts.md section 7; `DEFAULT_SHARDING_RULES`, anchored):
    exl3_col : split N: trellis axis 1, svh sliced, suh replicated   (head, attn.wq_b, experts/shared w1,w3)
    exl3_row : split K: trellis axis 0, suh sliced, svh replicated   (attn.wo_b, experts/shared w2)
    group    : attn.wo_a.slice.{g}: whole linears, rank r owns g in [r*G/tp, (r+1)*G/tp) (absent on the other rank)
    axis0    : plain tensor split on axis 0 (embed.weight vocab, attn.attn_sink heads)
    repl     : everything else (incl. attn.indexer.wq_b, wq_a, wkv, compressor, indexer, engram, gate, hc_*, norms, mtp.*)
  EXL3 mul1 uses a block-diagonal 128-element Hadamard on K and N, so splits need dim % (128*tp) == 0
  (`k_split_granule` / `n_split_granule`, default 128).  `--skip-vision` also drops aligner.*, image_{start,end,newline},
  ffn.gate.bias_vl and attn.compressor.ape.

Checksums: XXH64 (seed 0, payload only) via `xxhash` if importable, else a (slow) pure-Python fallback for small
bundles; model_fp = BLAKE3(table || json) via `blake3` if importable, else a pure-Python fallback.  Large bundles
without the modules fail unless `allow_missing_hashes=True` (checksums/fingerprint then stay zero, recorded in the json).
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
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterator, Optional, Sequence

from tools.common import stator_format as df

BUNDLE_SCHEMA_V2 = "stator.bundle/v2"
FAMILY_NAME = "deepseek_v41"
TOKENIZER_KIND_NAME = "deepseek_v41_hf_json"
QUANT_FORMAT = "exl3_v3_mul1"
FAMILY_CONFIG_VERSION = 1
EXL3_TILE = 16
CHUNK_BYTES = 8 << 20
PURE_XXH_MAX_BYTES = 256 << 20     # pure-Python XXH64 fallback ceiling
PURE_B3_MAX_BYTES = 4 << 20        # pure-Python BLAKE3 fallback ceiling

EXL3_HADAMARD_BLOCK = 128  # EXL3 mul1: block-diagonal 128-element Sylvester Hadamard on BOTH K and N

# Sharding modes.  EXL3 linears (`<base>.trellis` + companions) use EXL3_COL / EXL3_ROW / GROUP / REPL; plain tensors
# use AXIS0 / AXIS1 / REPL.  Explicit names avoid confusing [K,N] (EXL3) with [V,D] / [H] (PyTorch) axes.
EXL3_COL = "exl3_col"   # split N: trellis axis 1, svh sliced, suh replicated
EXL3_ROW = "exl3_row"   # split K: trellis axis 0, suh sliced, svh replicated
GROUP = "group"         # whole `<prefix>.slice.{g}` linears owned by rank g // (G // tp)
AXIS0 = "axis0"         # plain tensor split along axis 0
AXIS1 = "axis1"         # plain tensor split along axis 1
REPL = "repl"
MODES = (EXL3_COL, EXL3_ROW, GROUP, AXIS0, AXIS1, REPL)
MODE_ALIASES = {"col": EXL3_COL, "row": EXL3_ROW}
EXL3_MODES = (EXL3_COL, EXL3_ROW, GROUP, REPL)
PLAIN_MODES = (AXIS0, AXIS1, REPL)

SHARDING_CONTRACT = "docs/plans/2026-12-16-deepseek-v41-math-contracts.md#7"
_BLK = r"^(layers\.\d+|mtp\.\d+)\."
# Verified TP=2 contract (anchored: `attn.indexer.wq_b` must NOT match the `attn.wq_b` rule).
DEFAULT_SHARDING_RULES: tuple[tuple[str, str], ...] = (
    (r"^head$", EXL3_COL),
    (r"^embed\.weight$", AXIS0),
    (_BLK + r"attn\.wq_b$", EXL3_COL),
    (_BLK + r"attn\.attn_sink$", AXIS0),
    (_BLK + r"attn\.wo_a\.slice\.\d+$", GROUP),
    (_BLK + r"attn\.wo_b$", EXL3_ROW),
    (_BLK + r"ffn\.(experts(\.\d+)?|shared_experts)\.(w1|w3)$", EXL3_COL),
    (_BLK + r"ffn\.(experts(\.\d+)?|shared_experts)\.w2$", EXL3_ROW),
)

_VISION_RE = re.compile(r"(^|\.)(visual|vision|vision_tower|vision_model|mm_projector|multi_modal_projector)\.")
_ALIGNER_RE = re.compile(r"(^|\.)aligner\.")
_IMAGE_RE = re.compile(r"(^|\.)image_(start|end|newline)(\.|$)")
_BIAS_VL_RE = re.compile(r"\.ffn\.gate\.bias_vl$")
_APE_RE = re.compile(r"\.attn\.compressor\.ape$")
_EXPERT_RE = re.compile(r"^(?P<prefix>(?:layers|mtp)\.\d+\.ffn\.experts)\.(?P<eid>\d+)\.(?P<proj>w[123])\."
                        r"(?P<suffix>trellis|suh|svh|mul1|mcg)$")
_EXPERT_BASE_RE = re.compile(r"^((?:layers|mtp)\.\d+\.ffn\.experts)\.\d+\.(w[123])$")
_SLICE_RE = re.compile(r"^(.*)\.slice\.(\d+)$")
_LAYER_RE = re.compile(r"(?:^|\.)layers\.(\d+)\.")
_MTP_RE = re.compile(r"(^|\.)mtp\.")
_EXL3_SUFFIXES = ("suh", "svh", "mul1", "mcg")

# safetensors dtype -> (DTypeId, itemsize).  I64 is stored as U64 (bit pattern preserved), U16 as I16.
ST_DTYPES: dict[str, tuple[int, int]] = {
    "F32": (df.DTypeId.F32, 4), "BF16": (df.DTypeId.BF16, 2), "F16": (df.DTypeId.F16, 2),
    "U8": (df.DTypeId.U8, 1), "BOOL": (df.DTypeId.U8, 1), "I8": (df.DTypeId.I8, 1),
    "I16": (df.DTypeId.I16, 2), "U16": (df.DTypeId.I16, 2), "I32": (df.DTypeId.I32, 4),
    "U32": (df.DTypeId.U32, 4), "U64": (df.DTypeId.U64, 8), "I64": (df.DTypeId.U64, 8),
    "F8_E4M3": (df.DTypeId.FP8_E4M3, 1), "F8_E5M2": (df.DTypeId.FP8_E5M2, 1), "F8_E8M0": (df.DTypeId.UE8M0, 1),
}


class PackError(ValueError):
    """Invalid checkpoint / unsupported shape / bad packer option."""


# ---------------------------------------------------------------------------
# Hash fallbacks (pure Python, small inputs only)
# ---------------------------------------------------------------------------
_M64 = (1 << 64) - 1
_P1, _P2, _P3, _P4, _P5 = (11400714785074694791, 14029467366897019727, 1609587929392839161,
                           9650029242287828579, 2870177450012600261)


def _rotl64(x: int, r: int) -> int:
    return ((x << r) | (x >> (64 - r))) & _M64


def _xxh_round(acc: int, inp: int) -> int:
    return (_rotl64((acc + inp * _P2) & _M64, 31) * _P1) & _M64


class Xxh64:
    """Streaming XXH64 (seed 0) -- same `update` / `intdigest` surface as `xxhash.xxh64`."""

    def __init__(self, seed: int = 0) -> None:
        self._seed = seed
        self._v = [(seed + _P1 + _P2) & _M64, (seed + _P2) & _M64, seed & _M64, (seed - _P1) & _M64]
        self._buf = b""
        self._total = 0

    def update(self, data: bytes) -> None:
        self._total += len(data)
        buf = self._buf + bytes(data)
        n = len(buf) - (len(buf) % 32)
        v = self._v
        for i in range(0, n, 32):
            a, b, c, d = struct.unpack_from("<4Q", buf, i)
            v[0] = _xxh_round(v[0], a)
            v[1] = _xxh_round(v[1], b)
            v[2] = _xxh_round(v[2], c)
            v[3] = _xxh_round(v[3], d)
        self._buf = buf[n:]

    def intdigest(self) -> int:
        v = self._v
        if self._total >= 32:
            h = (_rotl64(v[0], 1) + _rotl64(v[1], 7) + _rotl64(v[2], 12) + _rotl64(v[3], 18)) & _M64
            for x in v:
                h ^= _xxh_round(0, x)
                h = (h * _P1 + _P4) & _M64
        else:
            h = (self._seed + _P5) & _M64
        h = (h + self._total) & _M64
        buf, i = self._buf, 0
        while len(buf) - i >= 8:
            h ^= _xxh_round(0, struct.unpack_from("<Q", buf, i)[0])
            h = (_rotl64(h, 27) * _P1 + _P4) & _M64
            i += 8
        if len(buf) - i >= 4:
            h ^= (struct.unpack_from("<I", buf, i)[0] * _P1) & _M64
            h = (_rotl64(h, 23) * _P2 + _P3) & _M64
            i += 4
        while i < len(buf):
            h ^= (buf[i] * _P5) & _M64
            h = (_rotl64(h, 11) * _P1) & _M64
            i += 1
        h ^= h >> 33
        h = (h * _P2) & _M64
        h ^= h >> 29
        h = (h * _P3) & _M64
        h ^= h >> 32
        return h


_B3_IV = (0x6A09E667, 0xBB67AE85, 0x3C6EF372, 0xA54FF53A, 0x510E527F, 0x9B05688C, 0x1F83D9AB, 0x5BE0CD19)
_B3_PERM = (2, 6, 3, 10, 7, 0, 4, 13, 1, 11, 12, 5, 9, 14, 15, 8)
_B3_CHUNK_START, _B3_CHUNK_END, _B3_PARENT, _B3_ROOT = 1, 2, 4, 8
_M32 = 0xFFFFFFFF


def _b3_compress(cv: Sequence[int], block: Sequence[int], counter: int, block_len: int, flags: int) -> list[int]:
    s = list(cv) + list(_B3_IV[:4]) + [counter & _M32, (counter >> 32) & _M32, block_len, flags]
    m = list(block)

    def g(a: int, b: int, c: int, d: int, mx: int, my: int) -> None:
        s[a] = (s[a] + s[b] + mx) & _M32
        x = s[d] ^ s[a]; s[d] = ((x >> 16) | (x << 16)) & _M32
        s[c] = (s[c] + s[d]) & _M32
        x = s[b] ^ s[c]; s[b] = ((x >> 12) | (x << 20)) & _M32
        s[a] = (s[a] + s[b] + my) & _M32
        x = s[d] ^ s[a]; s[d] = ((x >> 8) | (x << 24)) & _M32
        s[c] = (s[c] + s[d]) & _M32
        x = s[b] ^ s[c]; s[b] = ((x >> 7) | (x << 25)) & _M32

    for rnd in range(7):
        g(0, 4, 8, 12, m[0], m[1]); g(1, 5, 9, 13, m[2], m[3])
        g(2, 6, 10, 14, m[4], m[5]); g(3, 7, 11, 15, m[6], m[7])
        g(0, 5, 10, 15, m[8], m[9]); g(1, 6, 11, 12, m[10], m[11])
        g(2, 7, 8, 13, m[12], m[13]); g(3, 4, 9, 14, m[14], m[15])
        if rnd < 6:
            m = [m[i] for i in _B3_PERM]
    for i in range(8):
        s[i] ^= s[i + 8]
        s[i + 8] ^= cv[i]
    return s


def _b3_words(block: bytes) -> list[int]:
    return list(struct.unpack("<16I", block.ljust(64, b"\x00")))


def blake3_digest_pure(data: bytes) -> bytes:
    """One-shot pure-Python BLAKE3 (32 B). Slow: only for small inputs / fallback."""
    stack: list[list[int]] = []
    total_chunks = 0
    n = len(data)
    nchunks = max(1, (n + 1023) // 1024)
    out = None  # (cv, words, counter, block_len, flags) of the node still to be compressed
    for ci in range(nchunks):
        chunk = data[ci * 1024:(ci + 1) * 1024]
        cv = list(_B3_IV)
        nblocks = max(1, (len(chunk) + 63) // 64)
        for bi in range(nblocks):
            blk = chunk[bi * 64:(bi + 1) * 64]
            flags = (_B3_CHUNK_START if bi == 0 else 0) | (_B3_CHUNK_END if bi == nblocks - 1 else 0)
            if bi < nblocks - 1:
                cv = _b3_compress(cv, _b3_words(blk), ci, 64, flags)[:8]
            else:
                out = (cv, _b3_words(blk), ci, len(blk), flags)
        if ci < nchunks - 1:
            cvc = _b3_compress(*out)[:8]
            total_chunks += 1
            t = total_chunks
            while t & 1 == 0:  # merge completed subtrees
                left = stack.pop()
                cvc = _b3_compress(_B3_IV, left + cvc, 0, 64, _B3_PARENT)[:8]
                t >>= 1
            stack.append(cvc)
    while stack:
        left = stack.pop()
        right = _b3_compress(*out)[:8]
        out = (list(_B3_IV), left + right, 0, 64, _B3_PARENT)
    cv, words, counter, blen, flags = out
    return struct.pack("<8I", *_b3_compress(cv, words, counter, blen, flags | _B3_ROOT)[:8])


def _make_xxh(mode: str):
    if mode == "xxhash":
        import xxhash
        return lambda: xxhash.xxh64(seed=0)
    return Xxh64


def _blake3_digest(mode: str, data: bytes) -> bytes:
    if mode == "blake3":
        import blake3
        return blake3.blake3(data).digest()
    return blake3_digest_pure(data)


def _pick_hash_modes(checksums: Optional[bool], fingerprint: Optional[bool], payload_bytes: int,
                     meta_bytes_hint: int, allow_missing: bool) -> tuple[str, str]:
    """-> (xxh mode, blake3 mode); modes: 'xxhash'|'blake3' (C modules), 'pure', 'none'."""
    xm = bm = "none"
    if checksums is not False:
        try:
            import xxhash  # noqa: F401
            xm = "xxhash"
        except ImportError:
            if payload_bytes <= PURE_XXH_MAX_BYTES:
                xm = "pure"
            elif checksums or not allow_missing:
                raise PackError("xxhash is required for per-tensor checksums on large bundles "
                                "(pip install xxhash, or pass allow_missing_hashes / --allow-missing-hashes)") from None
    if fingerprint is not False:
        try:
            import blake3  # noqa: F401
            bm = "blake3"
        except ImportError:
            if meta_bytes_hint <= PURE_B3_MAX_BYTES:
                bm = "pure"
            elif fingerprint or not allow_missing:
                raise PackError("blake3 is required for the model fingerprint on large bundles "
                                "(pip install blake3, or pass allow_missing_hashes / --allow-missing-hashes)") from None
    return xm, bm


# ---------------------------------------------------------------------------
# safetensors header scan
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class SrcTensor:
    name: str
    st_dtype: str
    shape: tuple[int, ...]
    shard: Path
    begin: int      # absolute file offset of the payload
    nbytes: int

    @property
    def itemsize(self) -> int:
        return ST_DTYPES[self.st_dtype][1]


def read_safetensors_header(path: Path) -> tuple[list[SrcTensor], bytes]:
    """Parse ONLY the header (8 B length + JSON). Returns (tensors sorted by file offset, raw header bytes)."""
    size = path.stat().st_size
    with open(path, "rb") as f:
        raw_len = f.read(8)
        if len(raw_len) != 8:
            raise PackError(f"{path}: truncated safetensors file")
        (hlen,) = struct.unpack("<Q", raw_len)
        if hlen > size - 8 or hlen > (1 << 30):
            raise PackError(f"{path}: bad safetensors header length {hlen}")
        raw = f.read(hlen)
    try:
        hdr = json.loads(raw.decode("utf-8"))
    except ValueError as e:
        raise PackError(f"{path}: bad safetensors header json: {e}") from None
    base = 8 + hlen
    out: list[SrcTensor] = []
    for name, v in hdr.items():
        if name == "__metadata__":
            continue
        dt = v["dtype"]
        if dt not in ST_DTYPES:
            raise PackError(f"{path}: tensor {name}: unsupported safetensors dtype {dt}")
        shape = tuple(int(x) for x in v["shape"])
        b, e = (int(x) for x in v["data_offsets"])
        n = ST_DTYPES[dt][1] * math.prod(shape)
        if e - b != n or b < 0 or base + e > size:
            raise PackError(f"{path}: tensor {name}: data_offsets {b}:{e} inconsistent with shape {shape}/{dt} "
                            f"or file size")
        out.append(SrcTensor(name, dt, shape, path, base + b, n))
    out.sort(key=lambda t: t.begin)
    return out, raw


# ---------------------------------------------------------------------------
# Sharding
# ---------------------------------------------------------------------------
def compile_rules(rules: Optional[Sequence[Sequence[str]]]) -> list[tuple["re.Pattern[str]", str]]:
    """User rules come first (first match wins), then DEFAULT_SHARDING_RULES."""
    out = []
    for pat, mode in list(rules or ()) + list(DEFAULT_SHARDING_RULES):
        mode = MODE_ALIASES.get(mode, mode)
        if mode not in MODES:
            raise PackError(f"sharding rule {pat!r}: mode must be one of {MODES}, got {mode!r}")
        out.append((re.compile(pat), mode))
    return out


def _mode_for(rules, name: str) -> str:
    for rx, mode in rules:
        if rx.search(name):
            return mode
    return REPL


def _rule_name(base: str) -> str:
    """Sharding-rule lookup name: routed experts match as the bank `<prefix>.<proj>` (layers.0.ffn.experts.w1)."""
    m = _EXPERT_BASE_RE.match(base)
    return f"{m.group(1)}.{m.group(2)}" if m else base


def _role(name: str) -> str:
    return re.sub(r"\.\d+(?=\.|$)", ".N", name)


@dataclass
class PlanItem:
    name: str
    src: SrcTensor
    dtype: int
    quant_kind: int
    tensor_flags: int
    group_size: int
    axis: Optional[int]     # None = replicated; else the split axis in the (ndim>=1) shape
    tp: int
    mode: str
    shape: tuple[int, ...]  # full, ndim >= 1
    rank_owner: Optional[int] = None  # None = present on every rank; else ONLY in that rank's bundle (GROUP split)
    # Stacked routed-expert bank: `shape` stays the PER-EXPERT shape; the output tensor is `(bank_e,) + shape`
    # (mul1: a single `(1,)` scalar).  `members` maps expert id -> source tensor.
    bank_e: int = 0
    members: Optional[dict[int, SrcTensor]] = None

    def present(self, rank: int) -> bool:
        return self.rank_owner is None or self.rank_owner == rank

    def rank_range(self, rank: int) -> tuple[int, int]:
        if self.axis is None:
            return 0, self.shape[0]
        per = self.shape[self.axis] // self.tp
        return rank * per, (rank + 1) * per

    def member_shape(self, rank: int) -> tuple[int, ...]:
        if self.axis is None:
            return self.shape
        s = list(self.shape)
        s[self.axis] //= self.tp
        return tuple(s)

    def member_bytes(self, rank: int) -> int:
        """Bytes of ONE expert's slot inside a bank (== rank_bytes for a non-bank tensor)."""
        return math.prod(self.member_shape(rank)) * self.src.itemsize

    def rank_shape(self, rank: int) -> tuple[int, ...]:
        s = self.member_shape(rank)
        if self.bank_e and not self.name.endswith(".mul1"):
            return (self.bank_e,) + s
        return s

    def rank_bytes(self, rank: int) -> int:
        return math.prod(self.rank_shape(rank)) * self.src.itemsize


def iter_slice(fh, base: int, shape: Sequence[int], itemsize: int, axis: Optional[int], start: int, stop: int,
               chunk: int = CHUNK_BYTES) -> Iterator[bytes]:
    """Yield the bytes of `tensor.take(range(start, stop), axis)` of a row-major tensor stored at `base` in `fh`."""
    shape = tuple(shape) or (1,)
    if axis is None:
        axis, start, stop = 0, 0, shape[0]
    outer = math.prod(shape[:axis])
    inner = math.prod(shape[axis + 1:]) * itemsize
    stride = shape[axis] * inner
    seg = (stop - start) * inner
    if seg <= 0 or outer == 0:
        return

    def rd(pos: int, n: int) -> bytes:
        fh.seek(pos)
        d = fh.read(n)
        if len(d) != n:
            raise PackError("unexpected EOF while reading a tensor payload")
        return d

    if outer == 1:
        pos, rem = base + start * inner, seg
        while rem:
            n = min(chunk, rem)
            yield rd(pos, n)
            pos += n
            rem -= n
    else:
        buf = bytearray()
        for o in range(outer):
            buf += rd(base + o * stride + start * inner, seg)
            if len(buf) >= chunk:
                yield bytes(buf)
                buf.clear()
        if buf:
            yield bytes(buf)


# ---------------------------------------------------------------------------
# Planning
# ---------------------------------------------------------------------------
@dataclass
class Plan:
    input_dir: Path
    config: dict[str, Any]
    tp: int
    items: list[PlanItem]
    source_sha256: bytes
    stats: dict[str, Any]
    options: dict[str, Any]
    skipped: dict[str, int] = field(default_factory=dict)


def text_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """The nested `text_config` of the 1214 checkpoint, or the (flat) config itself."""
    tc = cfg.get("text_config")
    return tc if isinstance(tc, dict) else cfg


def _cfg(cfg: dict[str, Any], *keys: str, default: Any = 0) -> Any:
    """Look keys up in `text_config` first, then the top level (bos/eos/pad ids live there)."""
    tc = text_config(cfg)
    for src in (tc, cfg):
        for k in keys:
            if src.get(k) is not None:
                return src[k]
    return default


def build_dims(cfg: dict[str, Any], num_layers: int) -> df.StatorModelDims:
    """Generic dims from config.json / text_config (DeepSeek key aliases); unknown keys stay 0."""
    vocab = int(_cfg(cfg, "vocab_size"))
    heads = int(_cfg(cfg, "num_attention_heads", "n_heads"))
    taps = [int(x) for x in (_cfg(cfg, "dspark_target_layer_ids", default=[]) or [])][:4]
    taps += [0] * (4 - len(taps))
    return df.StatorModelDims.from_fields(
        vocab_size_padded=vocab, vocab_size_real=vocab,
        hidden_size=int(_cfg(cfg, "hidden_size", "dim")),
        num_layers=int(num_layers),
        num_q_heads=heads,
        num_kv_heads=int(_cfg(cfg, "num_key_value_heads", "n_kv_heads", default=heads)),
        head_dim=int(_cfg(cfg, "head_dim")),
        sliding_window=int(_cfg(cfg, "sliding_window", "window_size")),
        num_experts=int(_cfg(cfg, "n_routed_experts", "num_experts")),
        top_k_experts=int(_cfg(cfg, "num_experts_per_tok", "n_activated_experts")),
        intermediate_size=int(_cfg(cfg, "moe_intermediate_size", "moe_inter_dim", "intermediate_size")),
        dspark_num_layers=int(_cfg(cfg, "dspark_num_layers", "num_nextn_predict_layers")),
        dspark_markov_rank=int(_cfg(cfg, "dspark_markov_rank")),
        dspark_tap_visits0=taps[0], dspark_tap_visits1=taps[1], dspark_tap_visits2=taps[2], dspark_tap_visits3=taps[3],
        rms_norm_eps=float(_cfg(cfg, "rms_norm_eps", "norm_eps")),
        route_scale=float(_cfg(cfg, "routed_scaling_factor", "route_scale")),
    )


def _to_desc_shape(shape: tuple[int, ...], name: str) -> tuple[int, ...]:
    shape = shape or (1,)
    if len(shape) > 4:
        raise PackError(f"{name}: ndim {len(shape)} > 4 is not representable in StatorTensorDesc")
    return shape


def _stack_expert_banks(items: list[PlanItem], stats: dict[str, Any]) -> list[PlanItem]:
    """Fold per-expert EXL3 tensors `<prefix>.<e>.w{1,2,3}.*` into stacked banks `<prefix>.w{1,2,3}.*` ([E, ...])."""
    groups: dict[tuple[str, str, str], dict[int, int]] = {}
    for i, it in enumerate(items):
        m = _EXPERT_RE.match(it.name)
        if not m:
            continue
        if m["suffix"] == "mcg":
            raise PackError(f"{it.name}: mcg EXL3 variants are not supported (expected mul1)")
        groups.setdefault((m["prefix"], m["proj"], m["suffix"]), {})[int(m["eid"])] = i
    counts: dict[str, set[int]] = {}
    needed = {(p, s) for p in ("w1", "w2", "w3") for s in ("trellis", "suh", "svh", "mul1")}
    have: dict[str, set[tuple[str, str]]] = {}
    for (prefix, proj, suffix), mem in groups.items():
        E = len(mem)
        if set(mem) != set(range(max(mem) + 1)):
            missing = sorted(set(range(max(mem) + 1)) - set(mem))
            raise PackError(f"{prefix}.{proj}.{suffix}: expert indices must be contiguous 0..E-1, "
                            f"missing {missing[:8]} (have {E})")
        ref = items[mem[0]]
        for e, i in mem.items():
            o = items[i]
            if (o.src.st_dtype, o.shape) != (ref.src.st_dtype, ref.shape):
                raise PackError(f"{o.name}: expert {e} has {o.src.st_dtype}{list(o.shape)} but expert 0 has "
                                f"{ref.src.st_dtype}{list(ref.shape)}")
        counts.setdefault(prefix, set()).add(E)
        have.setdefault(prefix, set()).add((proj, suffix))
    for prefix in counts:
        if len(counts[prefix]) != 1:
            raise PackError(f"{prefix}: inconsistent expert counts across projections/companions "
                            f"{sorted(counts[prefix])}")
        if have[prefix] != needed:
            raise PackError(f"{prefix}: incomplete expert bank, missing {sorted(needed - have[prefix])}")
    drop: set[int] = set()
    for (prefix, proj, suffix), mem in groups.items():
        first = min(mem.values())
        items[first] = replace(items[mem[0]], name=f"{prefix}.{proj}.{suffix}", bank_e=len(mem),
                               members={e: items[i].src for e, i in mem.items()})
        drop |= {i for i in mem.values() if i != first}
    stats["expert_banks"] = {prefix: next(iter(c)) for prefix, c in counts.items()}
    return [it for i, it in enumerate(items) if i not in drop]


def plan_pack(input_dir: str | os.PathLike[str], *, tp: int = 2, skip_vision: bool = True,
              max_layers: Optional[int] = None, k_split_granule: int = EXL3_HADAMARD_BLOCK,
              n_split_granule: int = EXL3_HADAMARD_BLOCK,
              sharding_rules: Optional[Sequence[Sequence[str]]] = None) -> Plan:
    if tp not in (1, 2):
        raise PackError(f"tp must be 1 or 2, got {tp}")
    for what, g in (("k_split_granule", k_split_granule), ("n_split_granule", n_split_granule)):
        if g < EXL3_TILE or g % EXL3_TILE:
            raise PackError(f"{what} must be a positive multiple of {EXL3_TILE}, got {g}")
    if max_layers is not None and max_layers < 0:
        raise PackError("max_layers must be >= 0")
    input_dir = Path(input_dir)
    cfg_path = input_dir / "config.json"
    if not cfg_path.is_file():
        raise PackError(f"{cfg_path} not found")
    cfg_bytes = cfg_path.read_bytes()
    config = json.loads(cfg_bytes.decode("utf-8"))
    shards = sorted(input_dir.glob("*.safetensors"))
    if not shards:
        raise PackError(f"no *.safetensors in {input_dir}")
    rules = compile_rules(sharding_rules)

    sha = hashlib.sha256(cfg_bytes)
    by_name: dict[str, SrcTensor] = {}
    order: list[SrcTensor] = []
    skipped = {"vision": 0, "aligner": 0, "image_tokens": 0, "bias_vl": 0, "compressor_ape": 0,
               "layers_filtered": 0}
    text_only_skips = (("vision", _VISION_RE), ("aligner", _ALIGNER_RE), ("image_tokens", _IMAGE_RE),
                       ("bias_vl", _BIAS_VL_RE), ("compressor_ape", _APE_RE))
    for sh in shards:
        tens, raw = read_safetensors_header(sh)
        sha.update(sh.name.encode("utf-8"))
        sha.update(raw)
        for t in tens:
            if t.name in by_name:
                raise PackError(f"duplicate tensor {t.name} in {sh.name} and {by_name[t.name].shard.name}")
            if skip_vision:
                cat = next((c for c, rx in text_only_skips if rx.search(t.name)), None)
                if cat is not None:
                    skipped[cat] += 1
                    continue
            m = _LAYER_RE.search(t.name)
            if max_layers is not None and m and not _MTP_RE.search(t.name) and int(m.group(1)) >= max_layers:
                skipped["layers_filtered"] += 1
                continue
            by_name[t.name] = t
            order.append(t)

    exl3_bases = {n[:-len(".trellis")] for n in by_name if n.endswith(".trellis")}
    items: list[PlanItem] = []
    stats: dict[str, Any] = {"exl3_linears": 0, "mtp_tensors": 0, "bits_histogram": {}, "roles": {},
                             "group_split": {}}

    def add_role(name: str, mode: str) -> None:
        stats["roles"].setdefault(_role(name), mode)

    def split_check(name: str, what: str, count: int, granule: int) -> None:
        if tp > 1 and count % (granule * tp):
            raise PackError(f"{name}: {what}={count} is not divisible by {granule * tp} "
                            f"(granule {granule} x tp {tp}); EXL3 Hadamard blocks must stay whole per rank")

    # GROUP split: `<prefix>.slice.{g}` linears; G slices per prefix, rank r owns g in [r*G/tp, (r+1)*G/tp).
    slice_groups: dict[str, set[int]] = {}
    for b in exl3_bases:
        m = _SLICE_RE.match(b)
        if m and _mode_for(rules, b) == GROUP:
            slice_groups.setdefault(m.group(1), set()).add(int(m.group(2)))
    owner_of: dict[str, Optional[int]] = {}
    for prefix, gs in slice_groups.items():
        G = len(gs)
        if gs != set(range(G)):
            raise PackError(f"{prefix}: slice indices must be contiguous 0..G-1, got {sorted(gs)}")
        if tp > 1 and G % tp:
            raise PackError(f"{prefix}: {G} slices not divisible by tp={tp}")
        for g in gs:
            owner_of[f"{prefix}.slice.{g}"] = (g // (G // tp)) if tp > 1 else None
        stats["group_split"][_role(prefix)] = G

    for t in order:
        is_mtp = bool(_MTP_RE.search(t.name))
        flags = df.TensorFlags.MTP_MODULE if is_mtp else df.TensorFlags.NONE
        stats["mtp_tensors"] += is_mtp
        dtype_id = ST_DTYPES[t.st_dtype][0]
        shape = _to_desc_shape(t.shape, t.name)
        base, _, suffix = t.name.rpartition(".")
        axis: Optional[int] = None
        mode = REPL
        quant = df.QuantKind.NONE
        gsize = 0
        owner: Optional[int] = None
        if suffix == "trellis":
            if t.st_dtype not in ("I16", "U16"):
                raise PackError(f"{t.name}: EXL3 trellis must be I16/U16, got {t.st_dtype}")
            if len(t.shape) != 3 or t.shape[2] % 8 or not 2 <= t.shape[2] // 8 <= 16:
                raise PackError(f"{t.name}: EXL3 trellis must be [K/16, N/16, 8*k2] with k2 in 2..16 "
                                f"(k2 = 2*bpw), got {t.shape}")
            for need in ("suh", "svh"):
                if f"{base}.{need}" not in by_name:
                    raise PackError(f"{t.name}: companion {base}.{need} missing")
            if f"{base}.mul1" not in by_name:
                if f"{base}.mcg" in by_name:
                    raise PackError(f"{base}: mcg EXL3 variants are not supported (expected mul1)")
                raise PackError(f"{base}: companion {base}.mul1 missing")
            quant = df.QuantKind.EXL3_V3_MUL1
            gsize = t.shape[2] // 8  # k2 = 2 * bpw (2.5 bpw -> 5)
            stats["exl3_linears"] += 1
            hist = stats["bits_histogram"]
            key = f"{gsize / 2:.1f}"
            hist[key] = hist.get(key, 0) + 1
            mode = _mode_for(rules, _rule_name(base))
            if mode not in EXL3_MODES:
                raise PackError(f"{base}: mode {mode!r} is not valid for an EXL3 linear")
            if mode == EXL3_ROW:
                split_check(t.name, "K", t.shape[0] * EXL3_TILE, k_split_granule)
                axis = 0 if tp > 1 else None
            elif mode == EXL3_COL:
                split_check(t.name, "N", t.shape[1] * EXL3_TILE, n_split_granule)
                axis = 1 if tp > 1 else None
            elif mode == GROUP:
                if base not in owner_of:
                    raise PackError(f"{base}: GROUP mode needs a `<prefix>.slice.<g>` name")
                owner = owner_of[base]
            add_role(base, mode)
        elif suffix in _EXL3_SUFFIXES and base in exl3_bases:
            tr = by_name[f"{base}.trellis"]
            kk, nn = tr.shape[0] * EXL3_TILE, tr.shape[1] * EXL3_TILE
            lin_mode = _mode_for(rules, _rule_name(base))
            mode = REPL  # mul1 / other companions: replicated
            if lin_mode == GROUP:
                owner = owner_of.get(base)
            if suffix == "suh":
                if t.shape != (kk,):
                    raise PackError(f"{t.name}: suh must be [{kk}] (K of {base}.trellis), got {t.shape}")
                if lin_mode == EXL3_ROW:
                    mode, axis = EXL3_ROW, (0 if tp > 1 else None)
            elif suffix == "svh":
                if t.shape != (nn,):
                    raise PackError(f"{t.name}: svh must be [{nn}] (N of {base}.trellis), got {t.shape}")
                if lin_mode == EXL3_COL:
                    mode, axis = EXL3_COL, (0 if tp > 1 else None)
            elif suffix == "mul1" and t.shape not in ((), (1,)):
                raise PackError(f"{t.name}: mul1 must be a scalar, got {t.shape}")
        else:
            mode = _mode_for(rules, t.name)
            if mode not in PLAIN_MODES:
                raise PackError(f"{t.name}: mode {mode!r} is not valid for a plain tensor")
            if mode != REPL and tp > 1:
                ax = 0 if mode == AXIS0 else 1
                if ax >= len(shape):
                    raise PackError(f"{t.name}: cannot {mode}-split a tensor of shape {shape}")
                if shape[ax] % tp:
                    raise PackError(f"{t.name}: dim {ax}={shape[ax]} not divisible by tp={tp}")
                if t.name == "embed.weight":  # vocab rows follow the head's N granule
                    split_check(t.name, "vocab", shape[0], n_split_granule)
                axis = ax
            if mode != REPL:
                add_role(t.name, mode)
        items.append(PlanItem(name=t.name, src=t, dtype=int(dtype_id), quant_kind=int(quant), tensor_flags=int(flags),
                              group_size=gsize, axis=axis, tp=tp, mode=mode, shape=shape, rank_owner=owner))

    items = _stack_expert_banks(items, stats)
    stats["mtp_tensors"] = sum(1 for i in items if i.tensor_flags & df.TensorFlags.MTP_MODULE)

    names = [i.name for i in items]
    if any(len(n.encode("utf-8")) >= df.STATOR_NAME_MAX for n in names):
        bad = next(n for n in names if len(n.encode("utf-8")) >= df.STATOR_NAME_MAX)
        raise PackError(f"tensor name too long for StatorTensorDesc ({len(bad)} chars): {bad}")
    layer_ids = {int(m.group(1)) for n in names if not _MTP_RE.search(n) and (m := _LAYER_RE.search(n))}
    num_layers = (max(layer_ids) + 1) if layer_ids else 0
    if max_layers is None:
        decl = _cfg(config, "num_hidden_layers", "n_layers", default=None)
        if decl is not None and layer_ids and int(decl) != num_layers:
            stats["config_layers_mismatch"] = [int(decl), num_layers]
    stats["num_layers_packed"] = num_layers
    return Plan(input_dir, config, tp, items, sha.digest(), stats,
                {"skip_vision": skip_vision, "max_layers": max_layers, "k_split_granule": k_split_granule,
                 "n_split_granule": n_split_granule,
                 "sharding_rules": [list(r) for r in (sharding_rules or ())]}, skipped)


# ---------------------------------------------------------------------------
# Layout + metadata
# ---------------------------------------------------------------------------
@dataclass
class RankLayout:
    rank: int
    offsets: list[int]
    data_offset: int
    data_bytes: int
    total_file_bytes: int
    table_bytes: int
    json_raw: bytes


def build_metadata(plan: Plan, rank: int, hash_modes: tuple[str, str]) -> dict[str, Any]:
    st = plan.stats
    cfg = dict(plan.config)  # copies: never mutate plan.config (shared across ranks)
    if isinstance(cfg.get("text_config"), dict):
        cfg["text_config"] = dict(cfg["text_config"])
    if plan.options["max_layers"] is not None:  # keep the embedded config consistent with the packed layer count
        for d in (cfg, cfg.get("text_config")):
            if not isinstance(d, dict):
                continue
            for key in ("num_hidden_layers", "n_layers"):
                if key in d:
                    d[f"{key}_original"] = d[key]
                    d[key] = st["num_layers_packed"]
    vocab = int(_cfg(cfg, "vocab_size"))
    return {
        "schema": BUNDLE_SCHEMA_V2,
        "family": FAMILY_NAME,
        "family_config_version": FAMILY_CONFIG_VERSION,
        "tokenizer": {"kind": TOKENIZER_KIND_NAME, "vocab_size": vocab,
                      "bos_id": _cfg(cfg, "bos_token_id", default=None),
                      "eos_id": _cfg(cfg, "eos_token_id", default=None)},
        "config": cfg,
        "text_config": dict(text_config(cfg)),
        "tp_rank": rank,
        "tp_size": plan.tp,
        "quant_format": QUANT_FORMAT,
        "num_layers": st["num_layers_packed"],
        "expert_banks": {"layout": "<prefix>.ffn.experts.w{1,2,3}.{trellis[E,kt,nt,8*k2],suh[E,K],svh[E,N],mul1[1]}",
                         **st.get("expert_banks", {})},
        "exl3": {"tile": EXL3_TILE, "hadamard_block": EXL3_HADAMARD_BLOCK, "linears": st["exl3_linears"],
                 "bits_histogram": st["bits_histogram"], "tensors": ["trellis", "suh", "svh", "mul1"],
                 "trellis_shape": "[K/16, N/16, 8*k2] i16",
                 "group_size": "k2 = 2*bpw = trellis.shape[2] // 8 (2.5 bpw -> 5, 3.0 -> 6, 5.0 -> 10, 6.0 -> 12)"},
        "sharding": {"k_split_granule": plan.options["k_split_granule"],
                     "n_split_granule": plan.options["n_split_granule"], "rules": plan.options["sharding_rules"],
                     "default_rules": [list(r) for r in DEFAULT_SHARDING_RULES],
                     "by_role": st["roles"], "group_split": st["group_split"],
                     "provisional": False, "contract": SHARDING_CONTRACT,
                     "semantics": {EXL3_COL: "split N: trellis axis1, svh sliced, suh replicated",
                                   EXL3_ROW: "split K: trellis axis0, suh sliced, svh replicated",
                                   GROUP: "whole slice.g linears owned by rank g // (G // tp)",
                                   AXIS0: "plain tensor split along axis 0", AXIS1: "plain tensor split along axis 1",
                                   REPL: "replicated"}},
        "skipped": {**plan.skipped,
                    "skip_vision": plan.options["skip_vision"], "max_layers": plan.options["max_layers"]},
        "tensors": {"count": sum(1 for i in plan.items if i.present(rank)), "mtp": st["mtp_tensors"]},
        "external_unwired": {"engram": "attach via BundleLoadOptions::external_unwired_path (not packed)"},
        "checksums": {"tensor": {"xxhash": "xxh64(seed=0, payload)", "pure": "xxh64(seed=0, payload)",
                                 "none": "disabled (0)"}[hash_modes[0]],
                      "model_fp": {"blake3": "blake3(table || json)", "pure": "blake3(table || json)",
                                   "none": "disabled (zeros)"}[hash_modes[1]]},
        "packer": {"tool": "tools/packers/deepseek_v41/pack_dsv41.py"},
    }


def compute_layout(plan: Plan, rank: int, meta: dict[str, Any]) -> RankLayout:
    cursor = 0
    offsets: list[int] = []  # indexed like plan.items; -1 = not present on this rank
    for it in plan.items:
        if not it.present(rank):
            offsets.append(-1)
            continue
        off = df.align_up(cursor, df.STATOR_TENSOR_ALIGN)
        offsets.append(off)
        cursor = off + it.rank_bytes(rank)
    json_raw = json.dumps(meta, separators=(",", ":")).encode("utf-8")
    table_bytes = sum(1 for it in plan.items if it.present(rank)) * df.STATOR_TENSOR_DESC_BYTES
    data_offset = df.align_up(df.STATOR_HEADER_BYTES + table_bytes + len(json_raw), df.STATOR_PAGE_ALIGN)
    data_bytes = df.align_up(cursor, df.STATOR_PAGE_ALIGN)
    return RankLayout(rank, offsets, data_offset, data_bytes, data_offset + data_bytes, table_bytes, json_raw)


# ---------------------------------------------------------------------------
# Streaming write
# ---------------------------------------------------------------------------
@dataclass
class PackResult:
    paths: list[Path]
    headers: list[df.StatorHeader]
    report: dict[str, Any]


def output_paths(tp: int, output_dir: Optional[Path], output: Optional[Path]) -> list[Path]:
    if tp == 1:
        if output is not None:
            return [Path(output)]
        if output_dir is None:
            raise PackError("tp=1 needs output (file) or output_dir")
        return [Path(output_dir) / "model.stator"]
    if output_dir is None:
        raise PackError("tp=2 needs output_dir (rank0.stator / rank1.stator)")
    return [Path(output_dir) / f"rank{r}.stator" for r in range(tp)]


def _hash_file_range(f, offset: int, nbytes: int, factory) -> int:
    h = factory()
    f.seek(offset)
    left = nbytes
    while left:
        blob = f.read(min(CHUNK_BYTES, left))
        if not blob:
            raise PackError("unexpected EOF while hashing a bank")
        h.update(blob)
        left -= len(blob)
    return h.intdigest()


def pack(input_dir: str | os.PathLike[str], output_dir: Optional[str | os.PathLike[str]] = None, *,
         output: Optional[str | os.PathLike[str]] = None, tp: int = 2, skip_vision: bool = True,
         max_layers: Optional[int] = None, k_split_granule: int = EXL3_HADAMARD_BLOCK,
         n_split_granule: int = EXL3_HADAMARD_BLOCK, sharding_rules: Optional[Sequence[Sequence[str]]] = None, checksums: Optional[bool] = None,
         fingerprint: Optional[bool] = None, allow_missing_hashes: bool = False, dry_run: bool = False,
         progress: bool = False) -> PackResult:
    plan = plan_pack(input_dir, tp=tp, skip_vision=skip_vision, max_layers=max_layers,
                     k_split_granule=k_split_granule, n_split_granule=n_split_granule,
                     sharding_rules=sharding_rules)
    paths = output_paths(tp, Path(output_dir) if output_dir else None, Path(output) if output else None)
    payload = sum(it.rank_bytes(r) for it in plan.items for r in range(tp) if it.present(r))
    meta_hint = len(plan.items) * df.STATOR_TENSOR_DESC_BYTES + (1 << 20)
    modes = _pick_hash_modes(checksums, fingerprint, payload, meta_hint, allow_missing_hashes)
    metas = [build_metadata(plan, r, modes) for r in range(tp)]
    layouts = [compute_layout(plan, r, metas[r]) for r in range(tp)]
    dims = build_dims(plan.config, plan.stats["num_layers_packed"])
    report = {
        "tp": tp, "tensors": len(plan.items), "tensors_per_rank": [sum(1 for i in plan.items if i.present(r)) for r in range(tp)], "stats": plan.stats, "skipped": plan.skipped,
        "hash_modes": {"xxh64": modes[0], "blake3": modes[1]},
        "ranks": [{"path": str(p), "data_offset": l.data_offset, "data_bytes": l.data_bytes,
                   "total_file_bytes": l.total_file_bytes} for p, l in zip(paths, layouts)],
    }
    if dry_run:
        return PackResult(paths, [], report)

    for p in paths:
        p.parent.mkdir(parents=True, exist_ok=True)
    tmps = [p.with_name(p.name + ".part") for p in paths]
    xxh_factory = _make_xxh(modes[0]) if modes[0] != "none" else None
    sums: list[list[int]] = [[0] * len(plan.items) for _ in range(tp)]
    files = []
    try:
        for tmp, lay in zip(tmps, layouts):
            f = open(tmp, "w+b")  # read-back is only used to hash banks whose experts arrived out of order
            files.append(f)
            f.truncate(lay.total_file_bytes)
        # One work unit per source tensor (a bank contributes one unit per expert member); a single sequential pass
        # over every shard, in offset order.  Output slots are addressed by seek, so expert arrival order is free.
        units: list[tuple[Path, int, int, Optional[int]]] = []
        for idx, it in enumerate(plan.items):
            if it.members is None:
                units.append((it.src.shard, it.src.begin, idx, None))
            else:
                units.extend((sm.shard, sm.begin, idx, e) for e, sm in it.members.items())
        units.sort(key=lambda u: (u[0], u[1]))
        hashers: dict[tuple[int, tuple[int, ...]], list] = {}  # bank hash state: [hasher, next_expected_e, in_order]
        mul1_seen: dict[int, tuple[int, bytes]] = {}
        cur_shard: Optional[Path] = None
        src = None
        for n, (shard, begin, idx, eid) in enumerate(units):
            if shard != cur_shard:
                if src is not None:
                    src.close()
                src = open(shard, "rb")
                cur_shard = shard
            it = plan.items[idx]
            present = [r for r in range(tp) if it.present(r)]
            if eid is not None and it.name.endswith(".mul1"):
                sm = it.members[eid]
                if sm.nbytes != 4:
                    raise PackError(f"{sm.name}: mul1 must be 4 bytes, got {sm.nbytes}")
                src.seek(begin)
                data = src.read(4)
                if idx not in mul1_seen:
                    mul1_seen[idx] = (eid, data)
                    for r in present:
                        files[r].seek(layouts[r].data_offset + layouts[r].offsets[idx])
                        files[r].write(data)
                elif mul1_seen[idx][1] != data:
                    raise PackError(f"{it.name}: expert {eid} mul1 {data.hex()} differs from expert "
                                    f"{mul1_seen[idx][0]} ({mul1_seen[idx][1].hex()})")
                continue
            # Replicated tensors are read ONCE and fanned out to every rank; sharded ones read one slice per rank.
            groups = [present] if it.axis is None else [[r] for r in present]
            for ranks in groups:
                lo, hi = it.rank_range(ranks[0])
                if eid is None:
                    h = xxh_factory() if xxh_factory else None
                    track = False
                    for r in ranks:
                        files[r].seek(layouts[r].data_offset + layouts[r].offsets[idx])
                else:
                    h, track = None, False
                    if xxh_factory:  # hash on the fly only while experts arrive 0,1,2,...; else re-read at the end
                        stt = hashers.setdefault((idx, tuple(ranks)), [xxh_factory(), 0, True])
                        track = stt[2] and stt[1] == eid
                        if not track:
                            stt[2] = False
                        h = stt[0] if track else None
                    for r in ranks:
                        files[r].seek(layouts[r].data_offset + layouts[r].offsets[idx] + eid * it.member_bytes(r))
                sm = it.src if eid is None else it.members[eid]
                for blob in iter_slice(src, begin, it.shape, sm.itemsize, it.axis, lo, hi):
                    for r in ranks:
                        files[r].write(blob)
                    if h is not None:
                        h.update(blob)
                if eid is None:
                    if h is not None:
                        for r in ranks:
                            sums[r][idx] = h.intdigest()
                elif track:
                    hashers[(idx, tuple(ranks))][1] += 1
            if progress and (n + 1) % 2000 == 0:
                print(f"  packed {n + 1}/{len(units)} source tensors", file=sys.stderr)
        if src is not None:
            src.close()

        # Bank / mul1 checksums.
        rereads = 0
        if xxh_factory:
            for idx, (_, data) in mul1_seen.items():
                h = xxh_factory()
                h.update(data)
                for r in range(tp):
                    if plan.items[idx].present(r):
                        sums[r][idx] = h.intdigest()
            for f in files:
                f.flush()
            for (idx, ranks), (h, nxt, ok) in hashers.items():
                it = plan.items[idx]
                if ok and nxt == it.bank_e:
                    for r in ranks:
                        sums[r][idx] = h.intdigest()
                    continue
                rereads += 1
                for r in ranks:
                    sums[r][idx] = _hash_file_range(files[r], layouts[r].data_offset + layouts[r].offsets[idx],
                                                    it.rank_bytes(r), xxh_factory)
        report["bank_rereads"] = rereads

        headers = []
        for r in range(tp):
            lay = layouts[r]
            descs = []
            for idx, it in enumerate(plan.items):
                if not it.present(r):
                    continue
                descs.append(df.StatorTensorDesc(
                    name=it.name, dtype=it.dtype, quant_kind=it.quant_kind, shape=it.rank_shape(r),
                    data_offset=lay.offsets[idx], byte_length=it.rank_bytes(r), group_size=it.group_size,
                    tensor_flags=it.tensor_flags, checksum_xxh64=sums[r][idx]))
            table = b"".join(d.pack(df.FORMAT_VERSION_V2) for d in descs)
            fp = _blake3_digest(modes[1], table + lay.json_raw) if modes[1] != "none" else b"\x00" * 32
            hdr = df.StatorHeader(
                format_version=df.FORMAT_VERSION_V2, model_family=int(df.ModelFamily.DEEPSEEK_V41),
                num_tensors=len(descs), table_offset=df.STATOR_HEADER_BYTES, table_bytes=lay.table_bytes,
                json_meta_offset=df.STATOR_HEADER_BYTES + lay.table_bytes, json_meta_bytes=len(lay.json_raw),
                data_offset=lay.data_offset, data_bytes=lay.data_bytes, total_file_bytes=lay.total_file_bytes,
                model_fp=fp, source_sha256=plan.source_sha256, dims=dims,
                tokenizer_kind=int(df.TokenizerKind.DEEPSEEK_V41_HF_JSON))
            f = files[r]
            f.seek(0)
            f.write(hdr.pack())
            f.write(table)
            f.write(lay.json_raw)
            headers.append(hdr)
        for f in files:
            f.close()
        files = []
        for tmp, p in zip(tmps, paths):
            os.replace(tmp, p)
    finally:
        for f in files:
            f.close()
        for tmp in tmps:
            if tmp.exists():
                tmp.unlink()
    return PackResult(paths, headers, report)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="DeepSeek-V4.1-Flash-1214 EXL3 safetensors -> TP-sharded .stator v2")
    ap.add_argument("--input-dir", type=Path, required=True)
    ap.add_argument("--output-dir", type=Path, help="rank0.stator/rank1.stator (tp=2) or model.stator (tp=1)")
    ap.add_argument("--output", type=Path, help="explicit output file (tp=1 only)")
    ap.add_argument("--tp", type=int, choices=(1, 2), default=2)
    ap.add_argument("--skip-vision", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--include-vision", dest="skip_vision", action="store_false", help="alias of --no-skip-vision")
    ap.add_argument("--max-layers", type=int, default=None)
    ap.add_argument("--k-split-granule", type=int, default=EXL3_HADAMARD_BLOCK,
                    help="K (input) split granule for row-parallel EXL3 linears (multiple of 16)")
    ap.add_argument("--n-split-granule", type=int, default=EXL3_HADAMARD_BLOCK,
                    help="N (output) split granule for column-parallel EXL3 linears (multiple of 16)")
    ap.add_argument("--sharding-rules", type=Path, default=None,
                    help='JSON list of ["regex","exl3_col|exl3_row|group|axis0|axis1|repl"], matched first against EXL3 base / tensor names')
    ap.add_argument("--checksums", action=argparse.BooleanOptionalAction, default=None,
                    help="per-tensor XXH64 (default: auto = on); --no-checksums writes zeros")
    ap.add_argument("--allow-missing-hashes", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report-json", type=Path, default=None)
    args = ap.parse_args(argv)
    rules = json.loads(args.sharding_rules.read_text()) if args.sharding_rules else None
    try:
        res = pack(args.input_dir, args.output_dir, output=args.output, tp=args.tp, skip_vision=args.skip_vision,
                   max_layers=args.max_layers, k_split_granule=args.k_split_granule,
                   n_split_granule=args.n_split_granule, sharding_rules=rules,
                   checksums=args.checksums, allow_missing_hashes=args.allow_missing_hashes, dry_run=args.dry_run, progress=True)
    except PackError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    if args.report_json:
        args.report_json.write_text(json.dumps(res.report, indent=1))
    print(json.dumps({k: v for k, v in res.report.items() if k != "stats"}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
