"""Qwen4 layer-1 N-gram PLE: exact int64 hash math + unwired `FP8_Embedding` slab contract.

Single source of truth (packer, reference, tiny fixture) for
`docs/plans/2026-12-04-qwen4-math-contracts.md` §5.1-§5.4 and §5.6:

  * `splitmix64`-derived per-shift multipliers (`layer_multipliers`, I64 [ngram_size])
  * 16 per-head primes `P_h` (`ngram_heads_vocab_sizes`) and offsets `off_h` (`ngram_heads_offsets`)
  * EOS-segmented shifted history (`_shift_right_ignore_eos`) and per-head row ids
  * the per-tensor BF16 `weight_scale` (`0x3BA8` on the 35B checkpoint) stored as FP32 `scalar_scale`
  * the 128 (`split_ngram_parts`) row shards concatenated **in integer shard order** into one
    `[padded_rows, head_dim]` E4M3 tensor flagged `kTensorUnwired`.

Pure Python + NumPy (no torch).  Python never runs inside `stator-serve`.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any, Iterable, Mapping, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# Hash constants (contract §5.1)
# ---------------------------------------------------------------------------
MASK64 = (1 << 64) - 1
GAMMA = 0x9E3779B97F4A7C15
SPLITMIX_M1 = 0xBF58476D1CE4E5B9
SPLITMIX_M2 = 0x94D049BB133111EB
PRIME_1 = 10007
DEFAULT_PLE_SEED = 1234  # class default; absent from the 35B config.json

PLE_WEIGHT_SCALE_BF16_BITS = 0x3BA8
PLE_WEIGHT_SCALE_F32 = 0.005126953125  # == bf16(0x3BA8) == 21 * 2^-12, exact in F32

# Values pinned by the contract for the real 35B checkpoint (asserted, never trusted blindly).
QWEN4_35B_MULTIPLIERS = (23703573157769, 20109073645365, 8052911324071)
QWEN4_35B_PRIMES = (
    10000019, 10000079, 10000103, 10000121, 10000139, 10000141, 10000169, 10000189,
    10000223, 10000229, 10000247, 10000253, 10000261, 10000271, 10000303, 10000339,
)
QWEN4_35B_OFFSETS = (
    0, 10000019, 20000098, 30000201, 40000322, 50000461, 60000602, 70000771,
    80000960, 90001183, 100001412, 110001659, 120001912, 130002173, 140002444, 150002747,
)
QWEN4_35B_PADDED_ROWS = 160_003_584
QWEN4_35B_SHARD_ROWS = 1_250_028

# HF tensor-name suffixes under `<layer>.ple.`
PLE_SHARD_RE = re.compile(r"^(?P<prefix>.+\.ple\.ple_embedding\.ngram_embedding)\.shard_(?P<idx>\d+)\.weight$")
PLE_TABLE_SUFFIX = "ple.ple_embedding.ngram_embedding.weight"  # packed (concatenated) tensor name suffix
PLE_SCALE_SUFFIX = "ple.ple_embedding.ngram_embedding.weight_scale"
PLE_BUFFER_SUFFIXES = (
    "ple.ple_embedding.layer_multipliers",
    "ple.ple_embedding.ngram_heads_offsets",
    "ple.ple_embedding.ngram_heads_vocab_sizes",
)


# ---------------------------------------------------------------------------
# splitmix64 / primes (contract §5.1)
# ---------------------------------------------------------------------------
def splitmix64(v: int) -> int:
    v = (v + GAMMA) & MASK64
    v = ((v ^ (v >> 30)) * SPLITMIX_M1) & MASK64
    v = ((v ^ (v >> 27)) * SPLITMIX_M2) & MASK64
    return (v ^ (v >> 31)) & MASK64


def compute_multipliers(seed: int, ple_layer_index: int, ngram_size: int, vocab_size: int) -> list[int]:
    """`mult[i] = 2 * (splitmix64((base_seed + GAMMA*(i+1)) & MASK) mod half_bound) + 1`.

    `multiplier_max = floor((2^63 - 1) / vocab_size)` guarantees `id * mult < 2^63` (no int64 wrap).
    `ple_layer_index` is the position in `ple_layer_ids` (0 for the single 35B PLE layer), NOT the layer id.
    """
    multiplier_max = ((1 << 63) - 1) // vocab_size
    half_bound = multiplier_max // 2
    if half_bound <= 0:
        raise ValueError(f"vocab_size {vocab_size} too large for int64 n-gram hashing")
    base_seed = seed + PRIME_1 * ple_layer_index
    return [2 * (splitmix64((base_seed + GAMMA * (i + 1)) & MASK64) % half_bound) + 1 for i in range(ngram_size)]


def is_prime(v: int) -> bool:
    if v < 2:
        return False
    if v % 2 == 0:
        return v == 2
    d = 3
    lim = math.isqrt(v)
    while d <= lim:
        if v % d == 0:
            return False
        d += 2
    return True


def find_nth_prime_after(start: int, n: int) -> int:
    """The n-th (1-based) prime strictly greater than `start`."""
    if n < 1:
        raise ValueError("n must be >= 1")
    v, found = start, 0
    while True:
        v += 1
        if is_prime(v):
            found += 1
            if found == n:
                return v


def compute_head_primes(base: int, num_heads: int, ple_layer_index: int) -> list[int]:
    """`P_h = _find_nth_prime_after(base - 1, global_head + 1)`, `global_head = layer_index*num_heads + h`."""
    out: list[int] = []
    first = ple_layer_index * num_heads
    v, found = base - 1, 0
    while len(out) < num_heads:  # sequential scan == independent nth-prime calls
        v += 1
        if is_prime(v):
            found += 1
            if found > first:
                out.append(v)
    return out


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class PleGeometry:
    vocab_size: int
    ngram_size: int
    heads_per_ngram: int
    ngram_vocab_size_base: int
    make_divisible_by: int
    split_ngram_parts: int
    embed_dim: int
    eos_token_id: int
    seed: int = DEFAULT_PLE_SEED
    ple_layer_index: int = 0  # index into ple_layer_ids
    ple_layer_id: int = 1     # 0-based decoder layer that owns `.ple` (ple_layer_ids are 1-indexed)

    @classmethod
    def from_text_config(cls, tc: Mapping[str, Any], ple_layer_index: int = 0) -> "PleGeometry":
        ids = list(tc["ple_layer_ids"])
        if not ids:
            raise ValueError("ple_layer_ids is empty")
        return cls(
            vocab_size=int(tc["vocab_size"]),
            ngram_size=int(tc["ngram_size"]),
            heads_per_ngram=int(tc["heads_per_ngram"]),
            ngram_vocab_size_base=int(tc["ngram_vocab_size_base"]),
            make_divisible_by=int(tc["make_ngram_vocab_size_divisible_by"]),
            split_ngram_parts=int(tc["split_ngram_parts"]),
            embed_dim=int(tc["ple_embed_dim"]),
            eos_token_id=int(tc["eos_token_id"]),
            seed=int(tc.get("seed", tc.get("ple_seed", DEFAULT_PLE_SEED))),
            ple_layer_index=ple_layer_index,
            ple_layer_id=int(ids[ple_layer_index]) - 1,
        )

    @property
    def num_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def head_dim(self) -> int:
        if self.embed_dim % self.num_heads:
            raise ValueError(f"ple_embed_dim {self.embed_dim} not divisible by {self.num_heads} heads")
        return self.embed_dim // self.num_heads

    @cached_property
    def multipliers(self) -> tuple[int, ...]:
        return tuple(compute_multipliers(self.seed, self.ple_layer_index, self.ngram_size, self.vocab_size))

    @cached_property
    def primes(self) -> tuple[int, ...]:
        return tuple(compute_head_primes(self.ngram_vocab_size_base, self.num_heads, self.ple_layer_index))

    @cached_property
    def offsets(self) -> tuple[int, ...]:
        out, acc = [], 0
        for p in self.primes:
            out.append(acc)
            acc += p
        return tuple(out)

    @property
    def total_rows(self) -> int:
        return sum(self.primes)

    @property
    def padded_rows(self) -> int:
        m = self.make_divisible_by
        return ((self.total_rows + m - 1) // m) * m

    @property
    def shard_rows(self) -> int:
        if self.padded_rows % self.split_ngram_parts:
            raise ValueError(f"padded rows {self.padded_rows} not divisible by {self.split_ngram_parts} shards")
        return self.padded_rows // self.split_ngram_parts

    @property
    def table_bytes(self) -> int:
        return self.padded_rows * self.head_dim  # E4M3: 1 B / element

    def layer_prefix(self, root: str = "model.language_model.") -> str:
        return f"{root}layers.{self.ple_layer_id}."

    def as_json(self) -> dict[str, Any]:
        return {
            "layer": self.ple_layer_id, "ple_layer_index": self.ple_layer_index, "seed": self.seed,
            "ngram_size": self.ngram_size, "heads_per_ngram": self.heads_per_ngram, "num_heads": self.num_heads,
            "head_dim": self.head_dim, "eos_token_id": self.eos_token_id,
            "multipliers": list(self.multipliers), "primes": list(self.primes), "offsets": list(self.offsets),
            "total_rows": self.total_rows, "padded_rows": self.padded_rows, "shard_rows": self.shard_rows,
            "num_shards": self.split_ngram_parts,
        }


# ---------------------------------------------------------------------------
# Row ids (contract §5.2-5.3)
# ---------------------------------------------------------------------------
def shifted_history(ids: Sequence[int], ngram_size: int, eos_id: int, ctx: Sequence[int] | None = None) -> np.ndarray:
    """`shifted[s, t]` for s = 0..ngram_size-1 over the tokens `ids` (EOS-segmented, contract §5.2).

    `ctx` = the previous `ngram_size - 1` ids (default `[EOS] * (ngram_size - 1)`, i.e. sequence start).
    A segment starts right after an EOS; EOS at `t` itself does not cut `t`'s own shifts.
    """
    nctx = ngram_size - 1
    ctx = [eos_id] * nctx if ctx is None else list(ctx)
    if len(ctx) != nctx:
        raise ValueError(f"ctx must have {nctx} ids")
    h = [int(x) for x in ctx] + [int(x) for x in ids]
    out = np.full((ngram_size, len(ids)), eos_id, dtype=np.int64)
    last_eos = -1
    for u in range(nctx):
        if h[u] == eos_id:
            last_eos = u
    for i in range(len(ids)):
        t = i + nctx
        seg_start = last_eos + 1  # 0 if none
        for s in range(ngram_size):
            if t - seg_start >= s and t - s >= 0:
                out[s, i] = h[t - s]
        if h[t] == eos_id:
            last_eos = t
    return out


def ple_row_ids(ids: Sequence[int], geom: PleGeometry, ctx: Sequence[int] | None = None) -> np.ndarray:
    """Exact int64 row ids `[T, num_heads]` into the concatenated table (contract §5.3)."""
    sh = shifted_history(ids, geom.ngram_size, geom.eos_token_id, ctx)
    if sh.size and (sh.min() < 0 or sh.max() >= geom.vocab_size):
        raise ValueError("token id outside [0, vocab_size)")
    mult = np.array(geom.multipliers, dtype=np.int64)
    primes = np.array(geom.primes, dtype=np.int64)
    offs = np.array(geom.offsets, dtype=np.int64)
    T = sh.shape[1]
    rows = np.empty((T, geom.num_heads), dtype=np.int64)
    mixed = np.zeros(T, dtype=np.int64)
    for n in range(1, geom.ngram_size + 1):
        mixed = mixed ^ (sh[n - 1] * mult[n - 1])  # products < 2^63 by construction (no wrap)
        if n < 2:
            continue
        for j in range(geom.heads_per_ngram):
            h = geom.heads_per_ngram * (n - 2) + j
            rows[:, h] = np.remainder(mixed, primes[h]) + offs[h]
    return rows


# ---------------------------------------------------------------------------
# Load / pack-time assertions (contract §5.1, §5.6)
# ---------------------------------------------------------------------------
def assert_ple_buffers(
    geom: PleGeometry,
    layer_multipliers: Iterable[int],
    ngram_heads_offsets: Iterable[int],
    ngram_heads_vocab_sizes: Iterable[int],
) -> None:
    """Assert the checkpoint I64 buffers equal the compile-time hash constants (exact)."""
    got = (tuple(int(x) for x in layer_multipliers), tuple(int(x) for x in ngram_heads_offsets),
           tuple(int(x) for x in ngram_heads_vocab_sizes))
    exp = (geom.multipliers, geom.offsets, geom.primes)
    for what, g, e in zip(("layer_multipliers", "ngram_heads_offsets", "ngram_heads_vocab_sizes"), got, exp):
        if g != e:
            raise AssertionError(f"PLE buffer {what} mismatch: checkpoint {list(g)} != computed {list(e)}")


def decode_weight_scale(raw: bytes, expect_bits: int | None = PLE_WEIGHT_SCALE_BF16_BITS) -> float:
    """BF16 `[1]` weight_scale bytes -> exact FP32 `scalar_scale` (asserts the 0x3BA8 bit pattern)."""
    if len(raw) != 2:
        raise ValueError(f"PLE weight_scale must be 2 bytes (BF16 [1]), got {len(raw)}")
    bits = int.from_bytes(raw, "little")
    if expect_bits is not None and bits != expect_bits:
        raise AssertionError(f"PLE weight_scale bits 0x{bits:04X} != expected 0x{expect_bits:04X}")
    val = float(np.array([bits << 16], dtype=np.uint32).view(np.float32)[0])
    if float(np.float32(val)) != val or not math.isfinite(val) or val <= 0.0:
        raise AssertionError(f"PLE weight_scale {val!r} not a positive finite F32-exact value")
    return val


def fp8_nan_count(buf: bytes | memoryview | np.ndarray) -> int:
    """Number of E4M3fn NaN codes (0x7F / 0xFF) in a raw byte buffer."""
    a = np.frombuffer(buf, dtype=np.uint8) if not isinstance(buf, np.ndarray) else buf.view(np.uint8).ravel()
    return int(np.count_nonzero((a & 0x7F) == 0x7F))


@dataclass
class PleShardSet:
    """The HF `ngram_embedding.shard_{i}.weight` tensors of one PLE layer, in integer shard order."""

    prefix: str                    # "...layers.1.ple.ple_embedding.ngram_embedding"
    names: list[str] = field(default_factory=list)  # ordered by integer shard index 0..n-1

    @property
    def table_name(self) -> str:
        return self.prefix + ".weight"


def collect_ple_shards(names: Iterable[str]) -> dict[str, PleShardSet]:
    """Group shard tensor names by PLE prefix, ordered numerically (shard_10 after shard_9, never after shard_1)."""
    groups: dict[str, list[tuple[int, str]]] = {}
    for n in names:
        m = PLE_SHARD_RE.match(n)
        if m:
            groups.setdefault(m.group("prefix"), []).append((int(m.group("idx")), n))
    out: dict[str, PleShardSet] = {}
    for prefix, items in groups.items():
        items.sort(key=lambda t: t[0])
        idxs = [i for i, _ in items]
        if idxs != list(range(len(idxs))):
            raise ValueError(f"PLE shards under {prefix} are not contiguous 0..n-1: {idxs[:8]}...")
        out[prefix] = PleShardSet(prefix=prefix, names=[n for _, n in items])
    return out


def validate_ple_shards(geom: PleGeometry, shapes: Sequence[Sequence[int]], dtypes: Sequence[str]) -> None:
    """Every shard is F8_E4M3 `[shard_rows, head_dim]`; count == split_ngram_parts; sum rows == padded rows."""
    if len(shapes) != geom.split_ngram_parts:
        raise AssertionError(f"expected {geom.split_ngram_parts} PLE shards, found {len(shapes)}")
    for i, (shp, dt) in enumerate(zip(shapes, dtypes)):
        if dt != "F8_E4M3":
            raise AssertionError(f"PLE shard {i} dtype {dt} != F8_E4M3")
        if tuple(shp) != (geom.shard_rows, geom.head_dim):
            raise AssertionError(f"PLE shard {i} shape {tuple(shp)} != {(geom.shard_rows, geom.head_dim)}")
    if sum(int(s[0]) for s in shapes) != geom.padded_rows:
        raise AssertionError("PLE shard rows do not sum to the padded table rows")


def dequant_rows(codes: np.ndarray, scalar_scale: float) -> np.ndarray:
    """`E = bf16_rne(float(e4m3) * scalar_scale)` returned as FP32 values (contract §5.4)."""
    from tools.common.dtypes import bf16_u16_to_f32, f32_to_bf16_u16, fp8_e4m3_to_f32

    prod = fp8_e4m3_to_f32(codes) * np.float32(scalar_scale)
    return bf16_u16_to_f32(f32_to_bf16_u16(prod.astype(np.float32)))
