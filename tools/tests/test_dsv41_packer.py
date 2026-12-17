"""DeepSeek-V4.1-Flash-1214 EXL3 -> TP-sharded `.stator` v2 packer tests.

Runs under `python3 -m unittest` (numpy / hypothesis / xxhash / blake3-dependent tests skip when missing) and under
pytest (all tests run when those modules are installed).  The synthetic checkpoint mirrors the real 1214 schema
(nested `text_config`, all four EXL3 widths 2.5/3.0/5.0/6.0 bpw = trellis last dim 40/48/80/96, `wo_a.slice.{0..7}`,
mtp.0..2, engram, hc_*, vision/aligner/image_* + bias_vl + compressor.ape skip categories) at reduced dimensions in
which every split dim is a multiple of 128 * tp.  Sharding rules: docs/plans/2026-12-16-deepseek-v41-math-contracts.md #7.
"""

from __future__ import annotations

import json
import math
import random
import re
import struct
import tempfile
import unittest
import zlib
from pathlib import Path

from tools.common import stator_format as df
from tools.packers.deepseek_v41 import pack_dsv41 as pk

try:
    import xxhash  # type: ignore
except ImportError:  # pragma: no cover
    xxhash = None
try:
    import blake3  # type: ignore
except ImportError:  # pragma: no cover
    blake3 = None
try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None
try:
    from hypothesis import given, settings
    from hypothesis import strategies as st
    HAS_HYP = True
except ImportError:  # pragma: no cover
    HAS_HYP = False

K2_ROUTED, K2_MTP, K2_ATTN, K2_HEAD = 5, 6, 10, 12   # 2.5 / 3.0 / 5.0 / 6.0 bpw


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------
def write_safetensors(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    hdr, off = {}, 0
    for name, (dt, shape, blob) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [off, off + len(blob)]}
        off += len(blob)
    raw = json.dumps(hdr).encode()
    raw += b" " * ((8 - len(raw) % 8) % 8)
    with open(path, "wb") as f:
        f.write(struct.pack("<Q", len(raw)) + raw)
        for _, _, blob in tensors.values():
            f.write(blob)


def write_config(root: Path, *, D=256, V=512, layers=3, H=16, G=8, E=4, I=256) -> None:
    root.mkdir(parents=True, exist_ok=True)
    (root / "config.json").write_text(json.dumps({
        "architectures": ["DeepseekV41ForCausalLM"], "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2,
        "image_token_id": 3, "model_type": "deepseek_v41", "quantization_config": {"quant_method": "exl3"},
        "vision_config": {"hidden_size": 32},
        "text_config": {
            "vocab_size": V, "hidden_size": D, "num_hidden_layers": layers, "num_attention_heads": H,
            "num_key_value_heads": 1, "head_dim": 32, "sliding_window": 128, "n_routed_experts": E,
            "num_experts_per_tok": 2, "moe_intermediate_size": I, "rms_norm_eps": 1e-20, "o_groups": G,
            "routed_scaling_factor": 1.5, "num_nextn_predict_layers": 3, "dspark_markov_rank": 256,
            "dspark_target_layer_ids": [37, 38, 39]}}))


class Fx:
    """Synthetic 1214-schema checkpoint; remembers every original tensor for oracle comparisons."""

    def __init__(self, root: Path, *, seed=0, layers=3, D=256, V=512, H=16, G=8, E=4, I=256, shards=3, mtp=3,
                 vision=True, override: dict[str, tuple[int, int]] | None = None, layout: str | None = None,
                 tweak=None):
        self.rng = random.Random(seed)
        self.t: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
        self.exl3: dict[str, tuple[int, int, int]] = {}  # base -> (K, N, k2)
        self.dims = dict(D=D, V=V, H=H, G=G, E=E, I=I)
        self.override = override or {}
        self.layers, self.G = layers, G
        for L in range(layers):
            self.block(f"layers.{L}", K2_ATTN, K2_ROUTED, L)
        self.plain("embed.weight", "BF16", (V, D))
        self.plain("norm.weight", "BF16", (D,))
        self.lin("head", D, V, K2_HEAD)
        self.plain("hc_head_fn", "F32", (4, 64))
        for m in range(mtp):
            self.block(f"mtp.{m}", K2_MTP, K2_MTP, None)
        if mtp:
            self.lin("mtp.0.main_proj", 2 * D, D, K2_MTP)
            self.plain("mtp.0.main_norm.weight", "BF16", (D,))
        if mtp > 2:
            self.plain("mtp.2.norm.weight", "BF16", (D,))
            self.plain("mtp.2.confidence_head.proj.weight", "BF16", (1, D))
            self.plain("mtp.2.markov_head.markov_w1.weight", "BF16", (64, 256))
            self.plain("mtp.2.markov_head.markov_w2.weight", "BF16", (V, 64))
        self.skip_names: list[str] = []
        if vision:
            self.skip_names = ["vision.blocks.0.attn.weight", "aligner.w1.weight", "aligner.w1.bias", "image_start",
                               "image_end", "image_newline"]
            for n in self.skip_names:
                self.plain(n, "BF16", (16, 16))
        if layers > 0:
            self.plain("layers.0.ffn.gate.bias_vl", "F32", (E,))
            self.skip_names.append("layers.0.ffn.gate.bias_vl")
        if layers > 2:
            self.plain("layers.2.attn.compressor.ape", "BF16", (16, 16))
            self.skip_names.append("layers.2.attn.compressor.ape")
        if tweak:
            tweak(self.t)
        names = list(self.t)
        write_config(root, D=D, V=V, layers=layers, H=H, G=G, E=E, I=I)
        if layout is None:  # random shards, random in-file order (experts arrive out of order)
            self.rng.shuffle(names)
            assign = [names[s::shards] for s in range(shards)]
        else:
            def eid(n):
                m = EXPERT_RE.match(n)
                return int(m[2]) if m else -1
            if layout == "scatter":  # expert e -> shard e % shards, descending expert id inside each shard
                names.sort(key=lambda n: (-eid(n), n))
                assign = [[n for n in names if (eid(n) % shards == s if eid(n) >= 0 else hash_shard(n, shards) == s)]
                          for s in range(shards)]
            elif layout == "lexi":  # ASCII order: experts.10 < experts.2, contiguous chunks per shard
                names.sort()
                k = -(-len(names) // shards)
                assign = [names[s * k:(s + 1) * k] for s in range(shards)]
            elif layout == "ordered":  # one shard, numeric expert order
                names.sort(key=lambda n: (n.split(".ffn.experts.")[0], eid(n), n))
                assign = [names]
            else:
                raise ValueError(layout)
        for s, chunk in enumerate(assign):
            write_safetensors(root / f"model-{s:05d}-of-{len(assign):05d}.safetensors", {n: self.t[n] for n in chunk})

    def block(self, p: str, k2a: int, k2e: int, layer: int | None) -> None:
        D, H, G, E, I = (self.dims[k] for k in ("D", "H", "G", "E", "I"))
        self.lin(f"{p}.attn.wq_a", D, 256, k2a)
        self.lin(f"{p}.attn.wq_b", 256, 512, k2a)
        self.lin(f"{p}.attn.wkv", D, 128, k2a)
        for g in range(G):
            self.lin(f"{p}.attn.wo_a.slice.{g}", 256, 128, k2a)
        self.lin(f"{p}.attn.wo_b", 512, D, k2a)
        self.plain(f"{p}.attn.attn_sink", "F32", (H,))
        self.plain(f"{p}.attn.q_norm.weight", "BF16", (256,))
        self.plain(f"{p}.attn.kv_norm.weight", "BF16", (128,))
        for n in ("wkv.weight", "wgate.weight", "norm.weight"):
            self.plain(f"{p}.attn.compressor.{n}", "BF16", (32, 16))
        self.lin(f"{p}.attn.indexer.wq_b", 256, 256, K2_HEAD)
        for n in ("wk.weight", "k_norm.weight", "weights_proj.weight"):
            self.plain(f"{p}.attn.indexer.{n}", "BF16", (32, 16))
        self.plain(f"{p}.ffn.gate.weight", "BF16", (E, D))
        self.plain(f"{p}.ffn.gate.bias", "F32", (E,))
        for a in ("attn", "ffn"):
            self.plain(f"{p}.hc_{a}_fn", "F32", (24, 64))
            self.plain(f"{p}.hc_{a}_base", "F32", (24,))
            self.plain(f"{p}.hc_{a}_scale", "F32", (3,))
            self.plain(f"{p}.{a}_norm.weight", "BF16", (D,))
        if layer == 0:
            for n in ("engram.wkv.weight", "engram.q_weight", "engram.k_weight"):
                self.plain(f"{p}.{n}", "BF16", (64, 16))
        for e in range(E):
            self.lin(f"{p}.ffn.experts.{e}.w1", D, I, k2e)
            self.lin(f"{p}.ffn.experts.{e}.w3", D, I, k2e)
            self.lin(f"{p}.ffn.experts.{e}.w2", I, D, k2e)
        self.lin(f"{p}.ffn.shared_experts.w1", D, I, k2a)
        self.lin(f"{p}.ffn.shared_experts.w3", D, I, k2a)
        self.lin(f"{p}.ffn.shared_experts.w2", I, D, k2a)

    def plain(self, name, dt, shape):
        n = {"BF16": 2, "F16": 2, "F32": 4, "I32": 4}[dt]
        for d in shape:
            n *= d
        self.t[name] = (dt, tuple(shape), self.rng.randbytes(n))

    def lin(self, base, K, N, k2):
        K, N = self.override.get(base, (K, N))
        self.exl3[base] = (K, N, k2)
        self.t[f"{base}.trellis"] = ("I16", (K // 16, N // 16, 8 * k2), self.rng.randbytes(K // 16 * N // 16 * 8 * k2 * 2))
        self.t[f"{base}.suh"] = ("F16", (K,), self.rng.randbytes(K * 2))
        self.t[f"{base}.svh"] = ("F16", (N,), self.rng.randbytes(N * 2))
        m = EXPERT_BASE_RE.match(base)  # routed experts of one bank share one mul1 (the packer enforces it)
        mul1 = struct.pack("<I", zlib.crc32(f"{m[1]}.{m[3]}".encode())) if m else self.rng.randbytes(4)
        self.t[f"{base}.mul1"] = ("I32", (), mul1)


EXPERT_RE = re.compile(r"^((?:layers|mtp)\.\d+\.ffn\.experts)\.(\d+)\.(w[123])\.(trellis|suh|svh|mul1)$")
EXPERT_BASE_RE = re.compile(r"^((?:layers|mtp)\.\d+\.ffn\.experts)\.(\d+)\.(w[123])$")


def hash_shard(name: str, n: int) -> int:
    return zlib.crc32(name.encode()) % n


def lookup(path, h, ds, name):
    """(bytes, per-tensor shape) of SOURCE tensor `name` in a rank bundle, resolving stacked expert banks."""
    m = EXPERT_RE.match(name)
    if not m:
        return (payload(path, h, ds[name]), ds[name].shape) if name in ds else None
    bank = f"{m[1]}.{m[3]}.{m[4]}"
    if bank not in ds:
        return None
    blob, d = payload(path, h, ds[bank]), ds[bank]
    if m[4] == "mul1":
        return blob, d.shape
    per = len(blob) // d.shape[0]
    e = int(m[2])
    return blob[e * per:(e + 1) * per], d.shape[1:]


def read_bundle(path: Path):
    h = df.read_bundle_header(path)
    descs = df.read_tensor_table(path, h)
    return h, {d.name: d for d in descs}, df.read_json_meta(path, h)


def payload(path, h, d) -> bytes:
    return df.read_tensor_payload(path, h, d)


def merge(parts: list[bytes], shape: tuple[int, ...], itemsize: int, axis: int) -> bytes:
    """Independent oracle: rebuild the full row-major tensor from per-rank slices along `axis`."""
    tp = len(parts)
    outer = math.prod(shape[:axis])
    inner = itemsize * math.prod(shape[axis + 1:])
    seg = shape[axis] // tp * inner
    out = bytearray()
    for o in range(outer):
        for p in parts:
            out += p[o * seg:(o + 1) * seg]
    return bytes(out)


def xxh(b: bytes) -> int:
    h = pk.Xxh64()
    h.update(b)
    return h.intdigest()


class Base(unittest.TestCase):
    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.addCleanup(self._td.cleanup)
        self.tmp = Path(self._td.name)

    def pack(self, fx_kwargs=None, **kw):
        fx = Fx(self.tmp / "in", **(fx_kwargs or {}))
        kw.setdefault("output_dir", self.tmp / "out")
        res = pk.pack(self.tmp / "in", **kw)
        return fx, res

    def load_ranks(self, res):
        return [read_bundle(p) for p in res.paths]


# ---------------------------------------------------------------------------
class HashTests(unittest.TestCase):
    def test_xxh64_empty_vector(self):
        self.assertEqual(pk.Xxh64().intdigest(), 0xEF46DB3751D8E999)

    def test_blake3_empty_vector(self):
        self.assertEqual(pk.blake3_digest_pure(b"").hex(),
                         "af1349b9f5f9a1a6a0404dea36dcc9499bcb25c9adc112b7cc9a93cae41f3262")

    def test_blake3_official_vectors_multi_chunk(self):
        pattern = bytes(i % 251 for i in range(4096))
        vecs = {
            1: "2d3adedff11b61f14c886e35afa036736dcd87a74d27b5c1510225d0f592e213",
            64: "4eed7141ea4a5cd4b788606bd23f46e212af9cacebacdc7d1f4c6dc7f2511b98",
            65: "de1e5fa0be70df6d2be8fffd0e99ceaa8eb6e8c93a63f2d8d1c30ecb6b263dee",
            1024: "42214739f095a406f3fc83deb889744ac00df831c10daa55189b5d121c855af7",
            1025: "d00278ae47eb27b34faecf67b4fe263f82d5412916c1ffd97c8cb7fb814b8444",
            2048: "e776b6028c7cd22a4d0ba182a8bf62205d2ef576467e838ed6f2529b85fba24a",
        }
        for n, hx in vecs.items():
            self.assertEqual(pk.blake3_digest_pure(pattern[:n]).hex(), hx, n)

    def test_xxh64_chunking_invariant(self):
        rng = random.Random(1)
        data = rng.randbytes(1000)
        want = pk.Xxh64()
        want.update(data)
        for _ in range(20):
            h, i = pk.Xxh64(), 0
            while i < len(data):
                n = rng.randint(1, 97)
                h.update(data[i:i + n])
                i += n
            self.assertEqual(h.intdigest(), want.intdigest())

    @unittest.skipIf(xxhash is None, "xxhash not installed")
    def test_xxh64_matches_module_seeded(self):
        rng = random.Random(2)
        for n in (0, 1, 3, 4, 7, 8, 31, 32, 33, 100, 4097):
            self.assertEqual(xxh(d := rng.randbytes(n)), xxhash.xxh64(d, seed=0).intdigest(), n)

    @unittest.skipIf(blake3 is None, "blake3 not installed")
    def test_blake3_matches_module_seeded(self):
        rng = random.Random(3)
        for n in (0, 1, 63, 64, 65, 1023, 1024, 1025, 2048, 3000, 8 * 1024 + 5, 31 * 1024):
            d = rng.randbytes(n)
            self.assertEqual(pk.blake3_digest_pure(d), blake3.blake3(d).digest(), n)


@unittest.skipUnless(HAS_HYP and xxhash is not None and blake3 is not None, "hypothesis/xxhash/blake3 missing")
class HashHypothesisTests(unittest.TestCase):
    if HAS_HYP:
        @settings(max_examples=60, deadline=None)
        @given(st.binary(max_size=5000), st.integers(1, 700))
        def test_xxh64_vs_c(self, data, step):
            h = pk.Xxh64()
            for i in range(0, len(data), step):
                h.update(data[i:i + step])
            self.assertEqual(h.intdigest(), xxhash.xxh64(data, seed=0).intdigest())

        @settings(max_examples=40, deadline=None)
        @given(st.binary(max_size=6000))
        def test_blake3_vs_c(self, data):
            self.assertEqual(pk.blake3_digest_pure(data), blake3.blake3(data).digest())

        @settings(max_examples=30, deadline=None)
        @given(st.integers(1025, 9000), st.integers(0, 2 ** 31))
        def test_blake3_multichunk_vs_c(self, n, seed):
            d = random.Random(seed).randbytes(n)
            self.assertEqual(pk.blake3_digest_pure(d), blake3.blake3(d).digest())


class SliceTests(Base):
    def test_iter_slice_matches_naive_for_random_shapes(self):
        rng = random.Random(7)
        for _ in range(200):
            nd = rng.randint(1, 3)
            shape = tuple(rng.randint(1, 6) * 2 for _ in range(nd))
            isz = rng.choice((1, 2, 4))
            data = rng.randbytes(isz * math.prod(shape))
            p = self.tmp / "t.bin"
            p.write_bytes(b"xx" + data)
            axis = rng.randrange(nd)
            lo = rng.randrange(0, shape[axis])
            hi = rng.randint(lo + 1, shape[axis])
            with open(p, "rb") as f:
                got = b"".join(pk.iter_slice(f, 2, shape, isz, axis, lo, hi, chunk=rng.choice((1, 7, 64, 1 << 20))))
            exp = bytearray()
            inner = math.prod(shape[axis + 1:]) * isz
            for o in range(math.prod(shape[:axis])):
                base = o * shape[axis] * inner
                exp += data[base + lo * inner:base + hi * inner]
            self.assertEqual(got, bytes(exp))


# ---------------------------------------------------------------------------
class SchemaTests(Base):
    def test_skip_list_default_and_include(self):
        fx, res = self.pack()
        for p in res.paths:
            _, ds, _ = read_bundle(p)
            for n in fx.skip_names:
                self.assertNotIn(n, ds)
        sk = res.report["skipped"]
        self.assertEqual((sk["vision"], sk["aligner"], sk["image_tokens"], sk["bias_vl"], sk["compressor_ape"]),
                         (1, 2, 3, 1, 1))
        res2 = pk.pack(self.tmp / "in", self.tmp / "out2", skip_vision=False, checksums=False, fingerprint=False)
        for p in res2.paths:
            _, ds, _ = read_bundle(p)
            for n in fx.skip_names:
                self.assertIn(n, ds)

    def test_nested_text_config_in_meta_and_dims(self):
        fx, res = self.pack()
        for rank, (h, ds, meta) in enumerate(self.load_ranks(res)):
            self.assertEqual(meta["text_config"]["hidden_size"], 256)
            self.assertEqual(meta["config"]["text_config"]["vocab_size"], 512)
            self.assertEqual(meta["config"]["bos_token_id"], 0)
            self.assertEqual(meta["tokenizer"]["vocab_size"], 512)
            self.assertEqual((meta["tokenizer"]["bos_id"], meta["tokenizer"]["eos_id"]), (0, 1))
            f = h.dims.fields()
            self.assertEqual((f["vocab_size_real"], f["hidden_size"], f["num_layers"], f["num_q_heads"],
                              f["num_kv_heads"], f["head_dim"], f["sliding_window"], f["num_experts"],
                              f["top_k_experts"], f["intermediate_size"]),
                             (512, 256, 3, 16, 1, 32, 128, 4, 2, 256))
            self.assertEqual((f["dspark_num_layers"], f["dspark_markov_rank"]), (3, 256))
            self.assertEqual([f[f"dspark_tap_visits{i}"] for i in range(4)], [37, 38, 39, 0])
            self.assertAlmostEqual(f["route_scale"], 1.5, places=6)
            self.assertFalse(meta["sharding"]["provisional"])
            self.assertEqual(meta["exl3"]["hadamard_block"], 128)
            self.assertEqual(meta["exl3"]["bits_histogram"].keys(), {"2.5", "3.0", "5.0", "6.0"})
            self.assertEqual((meta["tp_rank"], meta["tp_size"]), (rank, 2))

    def test_trellis_last_dim_accepted_and_group_size_is_k2(self):
        fx, res = self.pack()
        _, ds, _ = read_bundle(res.paths[0])
        want = {"layers.0.ffn.experts.w1": (40, 5), "mtp.1.attn.wq_b": (48, 6),
                "layers.0.attn.wq_a": (80, 10), "head": (96, 12), "layers.1.attn.indexer.wq_b": (96, 12)}
        for base, (last, k2) in want.items():
            d = ds[f"{base}.trellis"]
            self.assertEqual((d.shape[-1], d.group_size, d.quant_kind, d.dtype),
                             (last, k2, df.QuantKind.EXL3_V3_MUL1, df.DTypeId.I16), base)

    def test_bad_trellis_last_dim_rejected(self):
        root = self.tmp / "in"
        write_config(root)
        for last in (36, 8, 136):  # not %8 / k2=1 / k2=17
            write_safetensors(root / "a.safetensors", {
                "layers.0.attn.wq_a.trellis": ("I16", (2, 2, last), bytes(2 * 2 * last * 2)),
                "layers.0.attn.wq_a.suh": ("F16", (32,), bytes(64)), "layers.0.attn.wq_a.svh": ("F16", (32,), bytes(64)),
                "layers.0.attn.wq_a.mul1": ("I32", (), bytes(4))})
            with self.assertRaisesRegex(pk.PackError, "trellis must be"):
                pk.pack(root, self.tmp / "o")

    def test_mul1_scalar_maps_to_1d_four_bytes(self):
        fx, res = self.pack()
        _, ds, _ = read_bundle(res.paths[1])
        d = ds["layers.0.ffn.experts.w1.mul1"]
        self.assertEqual((d.shape, d.byte_length, d.quant_kind), ((1,), 4, df.QuantKind.NONE))

    def test_header_descriptors_alignment_checksums(self):
        fx, res = self.pack()
        for rank, path in enumerate(res.paths):
            raw = path.read_bytes()
            self.assertEqual(raw[:8], b"STATOR01")
            h, descs, meta = read_bundle(path)
            self.assertEqual((h.format_version, h.model_family, h.tokenizer_kind),
                             (2, int(df.ModelFamily.DEEPSEEK_V41), int(df.TokenizerKind.DEEPSEEK_V41_HF_JSON)))
            self.assertEqual(len(raw), h.total_file_bytes)
            self.assertEqual(h.unwired_data_bytes, 0)
            self.assertEqual(h.data_offset % 16384, 0)
            self.assertEqual(h.data_bytes % 16384, 0)
            self.assertEqual(h.total_file_bytes, h.data_offset + h.data_bytes)
            self.assertEqual(h.table_bytes, h.num_tensors * 256)
            self.assertEqual(meta["tensors"]["count"], h.num_tensors)
            self.assertLessEqual(h.json_meta_offset + h.json_meta_bytes, h.data_offset)
            self.assertNotEqual(h.model_fp, b"\x00" * 32)
            table = raw[h.table_offset:h.table_offset + h.table_bytes]
            js = raw[h.json_meta_offset:h.json_meta_offset + h.json_meta_bytes]
            self.assertEqual(h.model_fp, pk.blake3_digest_pure(table + js))
            spans = []
            for n, d in descs.items():
                self.assertEqual(d.data_offset % 128, 0, n)
                self.assertLessEqual(d.data_offset + d.byte_length, h.data_bytes, n)
                spans.append((d.data_offset, d.data_offset + d.byte_length))
                self.assertEqual(bool(d.tensor_flags & df.TensorFlags.MTP_MODULE), n.startswith("mtp."), n)
                self.assertEqual(d.checksum_xxh64, xxh(payload(path, h, d)), n)
                if not n.endswith(".trellis"):
                    self.assertEqual(d.quant_kind, df.QuantKind.NONE)
            spans.sort()
            for (_, a1), (b0, _) in zip(spans, spans[1:]):
                self.assertLessEqual(a1, b0)

    def test_checksums_disabled_records_it(self):
        Fx(self.tmp / "in", layers=1, mtp=0)
        res = pk.pack(self.tmp / "in", self.tmp / "out", checksums=False, fingerprint=False)
        h, ds, meta = read_bundle(res.paths[0])
        self.assertEqual(h.model_fp, b"\x00" * 32)
        self.assertTrue(all(d.checksum_xxh64 == 0 for d in ds.values()))
        self.assertIn("disabled", meta["checksums"]["tensor"])


# ---------------------------------------------------------------------------
class ShardingTests(Base):
    def setUp(self):
        super().setUp()
        self.fx, self.res = self.pack()
        self.r = self.load_ranks(self.res)

    def blob(self, rank, name):
        h, ds, _ = self.r[rank]
        return lookup(self.res.paths[rank], h, ds, name)[0]

    def shape(self, rank, name):
        h, ds, _ = self.r[rank]
        return lookup(self.res.paths[rank], h, ds, name)[1]

    def assertReplicated(self, name):
        for rk in (0, 1):
            self.assertEqual(self.blob(rk, name), self.fx.t[name][2], name)
            self.assertEqual(self.shape(rk, name), self.fx.t[name][1] or (1,), name)

    def assertSplit(self, name, axis):
        dt, shape, blob = self.fx.t[name]
        isz = pk.ST_DTYPES[dt][1]
        want = list(shape)
        want[axis] //= 2
        for rk in (0, 1):
            self.assertEqual(self.shape(rk, name), tuple(want), name)
        self.assertEqual(merge([self.blob(0, name), self.blob(1, name)], shape, isz, axis), blob, name)

    def test_embed_axis0(self):
        self.assertEqual(self.shape(0, "embed.weight"), (256, 256))
        self.assertSplit("embed.weight", 0)

    def test_head_exl3_col(self):
        self.assertSplit("head.trellis", 1)
        self.assertSplit("head.svh", 0)
        self.assertReplicated("head.suh")
        self.assertReplicated("head.mul1")
        self.assertEqual(self.shape(0, "head.trellis"), (16, 16, 96))

    def test_wq_b_col_but_indexer_wq_b_replicated(self):
        for L in ("layers.1", "mtp.1"):
            self.assertSplit(f"{L}.attn.wq_b.trellis", 1)
            self.assertSplit(f"{L}.attn.wq_b.svh", 0)
            self.assertReplicated(f"{L}.attn.wq_b.suh")
        for part in ("trellis", "suh", "svh", "mul1"):
            self.assertReplicated(f"layers.1.attn.indexer.wq_b.{part}")

    def test_attn_sink_axis0(self):
        for p in ("layers.0", "mtp.2"):
            self.assertEqual(self.shape(1, f"{p}.attn.attn_sink"), (8,))
            self.assertSplit(f"{p}.attn.attn_sink", 0)

    def test_wo_a_group_split(self):
        for p in ("layers.0", "layers.2", "mtp.0"):
            for g in range(8):
                owner = 0 if g < 4 else 1
                other = 1 - owner
                for part in ("trellis", "suh", "svh", "mul1"):
                    n = f"{p}.attn.wo_a.slice.{g}.{part}"
                    self.assertIn(n, self.r[owner][1])
                    self.assertNotIn(n, self.r[other][1])
                    self.assertEqual(self.blob(owner, n), self.fx.t[n][2])  # whole
                self.assertEqual(self.shape(owner, f"{p}.attn.wo_a.slice.{g}.trellis")[:2], (16, 8))
        self.assertEqual(self.res.report["tensors_per_rank"][0], self.r[0][0].num_tensors)
        self.assertEqual(self.r[0][0].num_tensors, self.r[1][0].num_tensors)  # 4 groups each

    def test_wo_b_row(self):
        for p in ("layers.0", "mtp.2"):
            self.assertSplit(f"{p}.attn.wo_b.trellis", 0)
            self.assertSplit(f"{p}.attn.wo_b.suh", 0)
            self.assertReplicated(f"{p}.attn.wo_b.svh")

    def test_experts_and_shared(self):
        for p in ("layers.2", "mtp.1"):
            for sub in ("ffn.experts.3", "ffn.shared_experts"):
                for w in ("w1", "w3"):
                    self.assertSplit(f"{p}.{sub}.{w}.trellis", 1)
                    self.assertSplit(f"{p}.{sub}.{w}.svh", 0)
                    self.assertReplicated(f"{p}.{sub}.{w}.suh")
                self.assertSplit(f"{p}.{sub}.w2.trellis", 0)
                self.assertSplit(f"{p}.{sub}.w2.suh", 0)
                self.assertReplicated(f"{p}.{sub}.w2.svh")
                for w in ("w1", "w2", "w3"):
                    self.assertReplicated(f"{p}.{sub}.{w}.mul1")
        self.assertEqual(self.shape(0, "layers.0.ffn.experts.0.w1.trellis"), (16, 8, 40))

    def test_everything_else_replicated(self):
        names = []
        for p in ("layers.0", "layers.1", "mtp.0"):
            names += [f"{p}.attn.wq_a.{x}" for x in ("trellis", "suh", "svh", "mul1")]
            names += [f"{p}.attn.wkv.trellis", f"{p}.attn.q_norm.weight", f"{p}.attn.kv_norm.weight",
                      f"{p}.ffn.gate.weight", f"{p}.ffn.gate.bias", f"{p}.attn_norm.weight", f"{p}.ffn_norm.weight"]
            names += [f"{p}.attn.compressor.{n}" for n in ("wkv.weight", "wgate.weight", "norm.weight")]
            names += [f"{p}.attn.indexer.{n}" for n in ("wk.weight", "k_norm.weight", "weights_proj.weight")]
            names += [f"{p}.hc_{a}_{b}" for a in ("attn", "ffn") for b in ("fn", "base", "scale")]
        names += [f"layers.0.{n}" for n in ("engram.wkv.weight", "engram.q_weight", "engram.k_weight")]
        names += ["norm.weight", "hc_head_fn", "mtp.0.main_norm.weight", "mtp.0.main_proj.trellis",
                  "mtp.0.main_proj.suh", "mtp.2.norm.weight", "mtp.2.confidence_head.proj.weight",
                  "mtp.2.markov_head.markov_w1.weight", "mtp.2.markov_head.markov_w2.weight"]
        for n in names:
            self.assertReplicated(n)

    def test_all_tensors_reconstruct_exactly(self):
        seen = 0
        for name, (dt, shape, blob) in self.fx.t.items():
            if name in self.fx.skip_names or any(name.startswith(s + ".") for s in self.fx.skip_names):
                continue
            seen += 1
            in0 = lookup(self.res.paths[0], self.r[0][0], self.r[0][1], name) is not None
            in1 = lookup(self.res.paths[1], self.r[1][0], self.r[1][1], name) is not None
            self.assertTrue(in0 or in1, name)
            if in0 != in1:  # GROUP owner: whole
                self.assertEqual(self.blob(0 if in0 else 1, name), blob, name)
                continue
            shp = shape or (1,)
            if self.shape(0, name) == shp:
                self.assertEqual((self.blob(0, name), self.blob(1, name)), (blob, blob), name)
            else:
                ax = next(i for i in range(len(shp)) if self.shape(0, name)[i] != shp[i])
                self.assertSplit(name, ax)
        self.assertGreater(seen, 300)

    def test_rank_tables_and_checksums_consistent(self):
        for rk in (0, 1):
            h, ds, _ = self.r[rk]
            for n, d in ds.items():
                self.assertEqual(d.checksum_xxh64, xxh(self.blob(rk, n)), n)

    def test_rule_override_can_replicate_head(self):
        res = pk.pack(self.tmp / "in", self.tmp / "o2", sharding_rules=[(r"^head$", "repl")],
                      checksums=False, fingerprint=False)
        _, ds, meta = read_bundle(res.paths[0])
        self.assertEqual(ds["head.trellis"].shape, (16, 32, 96))
        self.assertEqual(meta["sharding"]["rules"], [["^head$", "repl"]])


def check_reconstruction(tc: unittest.TestCase, fx: "Fx", res, rs) -> None:
    """Every source tensor (experts via their bank slot) is recoverable bit-exactly from the rank bundles."""
    tp = len(res.paths)
    for name, (dt, shape, blob) in fx.t.items():
        got = [lookup(res.paths[r], rs[r][0], rs[r][1], name) for r in range(tp)]
        if not any(got):
            tc.assertTrue(name in fx.skip_names or name.split(".")[0] in ("vision", "aligner"), name)
            continue
        parts = [g[0] for g in got if g]
        shp = shape or (1,)
        if len(parts) == 1:
            tc.assertEqual(parts[0], blob, name)
        elif got[0][1] == shp:
            tc.assertEqual(parts, [blob] * tp, name)
        else:
            ax = next(i for i in range(len(shp)) if got[0][1][i] != shp[i])
            tc.assertEqual(merge(parts, shp, pk.ST_DTYPES[dt][1], ax), blob, name)


class ExpertBankTests(Base):
    def test_bank_names_shapes_dtypes_flags(self):
        fx, res = self.pack()
        E = 4
        for rank, (h, ds, meta) in enumerate(self.load_ranks(res)):
            banks = {k: v for k, v in meta["expert_banks"].items() if k != "layout"}
            self.assertEqual(banks, {**{f"layers.{L}.ffn.experts": E for L in range(3)},
                                     **{f"mtp.{b}.ffn.experts": E for b in range(3)}})
            for p, k2 in [(f"layers.{L}", 5) for L in range(3)] + [(f"mtp.{b}", 6) for b in range(3)]:
                mtp = p.startswith("mtp")
                for w, (K, N) in {"w1": (256, 256), "w3": (256, 256), "w2": (256, 256)}.items():
                    col = w != "w2"
                    kl, nl = (K, N // 2) if col else (K // 2, N)
                    tr = ds[f"{p}.ffn.experts.{w}.trellis"]
                    self.assertEqual(tr.shape, (E, kl // 16, nl // 16, 8 * k2))
                    self.assertEqual((tr.dtype, tr.quant_kind, tr.group_size),
                                     (df.DTypeId.I16, df.QuantKind.EXL3_V3_MUL1, k2))
                    self.assertEqual(tr.byte_length, E * (kl // 16) * (nl // 16) * 8 * k2 * 2)
                    self.assertEqual(bool(tr.tensor_flags & df.TensorFlags.MTP_MODULE), mtp)
                    for suf, shp in (("suh", (E, kl)), ("svh", (E, nl)), ("mul1", (1,))):
                        d = ds[f"{p}.ffn.experts.{w}.{suf}"]
                        self.assertEqual(d.shape, shp)
                        self.assertEqual((d.quant_kind, d.group_size), (df.QuantKind.NONE, 0))
                        self.assertEqual(d.dtype, df.DTypeId.I32 if suf == "mul1" else df.DTypeId.F16)
                        self.assertEqual(bool(d.tensor_flags & df.TensorFlags.MTP_MODULE), mtp)
                    self.assertEqual(ds[f"{p}.ffn.experts.{w}.mul1"].byte_length, 4)
                    self.assertEqual(tr.data_offset % 128, 0)
                self.assertIn(f"{p}.ffn.shared_experts.w1.trellis", ds)  # NOT stacked
            self.assertFalse([n for n in ds if re.search(r"\.experts\.\d+\.", n)])
            self.assertEqual(meta["tensors"]["count"], h.num_tensors)

    def test_descriptor_table_shrinks(self):
        fx, res = self.pack()
        h, ds, _ = read_bundle(res.paths[0])
        per_expert = sum(1 for n in fx.t if EXPERT_RE.match(n))
        self.assertEqual(per_expert, 6 * 4 * 12)
        self.assertLess(h.num_tensors, len(fx.t) - per_expert + 6 * 12 + 1)

    def test_scattered_experts_land_in_exact_slots_with_correct_bank_checksums(self):
        cases = [(None, 4, 3), ("scatter", 4, 3), ("lexi", 12, 4), ("ordered", 12, 1), ("scatter", 12, 5)]
        for i, (layout, E, shards) in enumerate(cases):
            root = self.tmp / f"c{i}"
            fx = Fx(root / "in", layers=2, mtp=2, E=E, shards=shards, layout=layout, seed=i)
            res = pk.pack(root / "in", root / "out")
            rs = self.load_ranks(res)
            check_reconstruction(self, fx, res, rs)
            for r, (h, ds, _) in enumerate(rs):
                for n, d in ds.items():
                    if re.search(r"\.ffn\.experts\.w[123]\.", n):
                        self.assertEqual(d.checksum_xxh64, xxh(payload(res.paths[r], h, d)), (layout, n))
            if layout == "ordered":
                self.assertEqual(res.report["bank_rereads"], 0)  # in-order -> hashed on the fly, no re-read
            else:
                self.assertGreater(res.report["bank_rereads"], 0, layout)

    def test_checksums_off_and_cli_flag(self):
        Fx(self.tmp / "in", layers=1, mtp=1)
        self.assertEqual(pk.main(["--input-dir", str(self.tmp / "in"), "--output-dir", str(self.tmp / "o"),
                                  "--no-checksums"]), 0)
        _, ds, _ = read_bundle(self.tmp / "o" / "rank0.stator")
        self.assertTrue(all(d.checksum_xxh64 == 0 for d in ds.values()))

    def test_tp1_and_replicated_override_banks(self):
        fx = Fx(self.tmp / "in", layers=1, mtp=0)
        res = pk.pack(self.tmp / "in", self.tmp / "o1", tp=1)
        h, ds, _ = read_bundle(res.paths[0])
        self.assertEqual(ds["layers.0.ffn.experts.w1.trellis"].shape, (4, 16, 16, 40))
        self.assertEqual(ds["layers.0.ffn.experts.w2.suh"].shape, (4, 256))
        res2 = pk.pack(self.tmp / "in", self.tmp / "o2", sharding_rules=[(r"layers\.0\.ffn\.experts\.w1$", "repl")])
        rs = self.load_ranks(res2)
        for _, ds, _ in rs:
            self.assertEqual(ds["layers.0.ffn.experts.w1.trellis"].shape, (4, 16, 16, 40))  # bank-name override
            self.assertEqual(ds["layers.0.ffn.experts.w3.trellis"].shape, (4, 16, 8, 40))
        check_reconstruction(self, fx, res2, rs)
        for r, (h, ds, _) in enumerate(rs):
            d = ds["layers.0.ffn.experts.w1.trellis"]
            self.assertEqual(d.checksum_xxh64, xxh(payload(res2.paths[r], h, d)))

    def test_missing_expert_rejected(self):
        def drop(t):
            for k in [k for k in t if k.startswith("layers.0.ffn.experts.2.w1.")]:
                del t[k]
        Fx(self.tmp / "in", layers=1, mtp=0, tweak=drop)
        with self.assertRaisesRegex(pk.PackError, r"missing \[2\]"):
            pk.pack(self.tmp / "in", self.tmp / "o")

    def test_incomplete_bank_rejected(self):
        def drop(t):
            for k in [k for k in t if ".ffn.experts." in k and ".w3." in k]:
                del t[k]
        Fx(self.tmp / "in", layers=1, mtp=0, tweak=drop)
        with self.assertRaisesRegex(pk.PackError, "incomplete expert bank"):
            pk.pack(self.tmp / "in", self.tmp / "o")

    def test_mul1_mismatch_rejected_and_no_files_left(self):
        def bad(t):
            t["layers.0.ffn.experts.2.w1.mul1"] = ("I32", (), b"\x01\x02\x03\x04")
        Fx(self.tmp / "in", layers=1, mtp=0, tweak=bad, layout="scatter")
        with self.assertRaisesRegex(pk.PackError, "mul1"):
            pk.pack(self.tmp / "in", self.tmp / "out")
        self.assertFalse((self.tmp / "out").exists() and list((self.tmp / "out").glob("*")))

    def test_expert_shape_mismatch_rejected(self):
        Fx(self.tmp / "in", layers=1, mtp=0, override={"layers.0.ffn.experts.1.w1": (256, 512)})
        with self.assertRaisesRegex(pk.PackError, "expert 1 has"):
            pk.pack(self.tmp / "in", self.tmp / "o")

    def test_mcg_on_experts_rejected(self):
        def add(t):
            t["layers.0.ffn.experts.0.w1.mcg"] = ("I32", (), bytes(4))
        Fx(self.tmp / "in", layers=1, mtp=0, tweak=add)
        with self.assertRaisesRegex(pk.PackError, "mcg"):
            pk.pack(self.tmp / "in", self.tmp / "o")


class PackTp1Tests(Base):
    def test_tp1_unsplit_all_slices_kept(self):
        fx, res = self.pack(tp=1)
        self.assertEqual([p.name for p in res.paths], ["model.stator"])
        h, ds, meta = read_bundle(res.paths[0])
        self.assertEqual((meta["tp_rank"], meta["tp_size"]), (0, 1))
        for name, (dt, shape, blob) in fx.t.items():
            if name in fx.skip_names or name.split(".")[0] in ("vision", "aligner"):
                continue
            got = lookup(res.paths[0], h, ds, name)
            self.assertEqual(got[0], blob, name)
            self.assertEqual(got[1], shape or (1,))
        self.assertIn("layers.0.attn.wo_a.slice.7.trellis", ds)

    def test_tp1_explicit_output_file(self):
        Fx(self.tmp / "in", layers=1, mtp=0)
        out = self.tmp / "x" / "my.stator"
        res = pk.pack(self.tmp / "in", output=out, tp=1)
        self.assertEqual(res.paths, [out])
        self.assertTrue(out.is_file())

    def test_tp1_ignores_split_alignment(self):
        Fx(self.tmp / "in", layers=1, mtp=0, override={"layers.0.attn.wq_b": (160, 160)})
        self.assertTrue(pk.pack(self.tmp / "in", self.tmp / "o", tp=1, checksums=False).paths[0].is_file())


class MaxLayersTests(Base):
    def test_filters_layers_keeps_mtp_and_rewrites_nested_config(self):
        fx, res = self.pack(max_layers=2)
        rs = self.load_ranks(res)
        for h, ds, meta in rs:
            self.assertFalse([n for n in ds if n.startswith("layers.2.")])
            self.assertIn("layers.1.attn.wq_a.trellis", ds)
            self.assertIn("mtp.2.norm.weight", ds)
            self.assertIn("embed.weight", ds)
            self.assertEqual(h.dims.fields()["num_layers"], 2)
            self.assertEqual(meta["num_layers"], 2)
            self.assertEqual(meta["config"]["text_config"]["num_hidden_layers"], 2)
            self.assertEqual(meta["config"]["text_config"]["num_hidden_layers_original"], 3)
            self.assertEqual(meta["text_config"]["num_hidden_layers"], 2)
            self.assertEqual(meta["skipped"]["max_layers"], 2)
            self.assertGreater(meta["skipped"]["layers_filtered"], 0)
        # input config on disk untouched, ranks agree
        self.assertEqual(json.loads((self.tmp / "in" / "config.json").read_text())["text_config"]["num_hidden_layers"], 3)
        self.assertEqual(rs[0][2]["config"], rs[1][2]["config"])


class ErrorTests(Base):
    def test_unaligned_split_rejected_160(self):
        Fx(self.tmp / "in", layers=1, mtp=0, override={"layers.0.ffn.experts.0.w2": (160, 256)})
        with self.assertRaisesRegex(pk.PackError, "K=160 is not divisible by 256"):
            pk.pack(self.tmp / "in", self.tmp / "out", tp=2)

    def test_unaligned_n_split_rejected(self):
        Fx(self.tmp / "in", layers=1, mtp=0, override={"layers.0.attn.wq_b": (256, 160)})
        with self.assertRaisesRegex(pk.PackError, "N=160"):
            pk.pack(self.tmp / "in", self.tmp / "out", tp=2)

    def test_k_and_n_granule_configurable(self):
        Fx(self.tmp / "in", layers=1, mtp=0, override={"layers.0.attn.wq_b": (256, 192)})  # 192/2 = 96
        pk.pack(self.tmp / "in", self.tmp / "ok", tp=2, n_split_granule=32, checksums=False, fingerprint=False)
        with self.assertRaises(pk.PackError):
            pk.pack(self.tmp / "in", self.tmp / "bad", tp=2)  # default 128
        with self.assertRaises(pk.PackError):
            pk.pack(self.tmp / "in", self.tmp / "bad", tp=2, n_split_granule=24)

    def test_vocab_must_be_granule_aligned(self):
        Fx(self.tmp / "in", layers=1, mtp=0, V=384)  # 384/2 = 192 not a multiple of 128
        with self.assertRaisesRegex(pk.PackError, "not divisible"):
            pk.pack(self.tmp / "in", self.tmp / "out", tp=2)

    def test_slice_count_not_divisible_by_tp(self):
        Fx(self.tmp / "in", layers=1, mtp=0, G=7)
        with self.assertRaisesRegex(pk.PackError, "7 slices"):
            pk.pack(self.tmp / "in", self.tmp / "out", tp=2)

    def test_bad_tp(self):
        Fx(self.tmp / "in", layers=1, mtp=0)
        with self.assertRaises(pk.PackError):
            pk.pack(self.tmp / "in", self.tmp / "o", tp=3)

    def test_missing_companion_and_suh_length(self):
        root = self.tmp / "in"
        write_config(root)
        base = {"layers.0.attn.wq_a.trellis": ("I16", (2, 2, 40), bytes(320)),
                "layers.0.attn.wq_a.suh": ("F16", (32,), bytes(64)),
                "layers.0.attn.wq_a.svh": ("F16", (32,), bytes(64)),
                "layers.0.attn.wq_a.mul1": ("I32", (), bytes(4))}
        no_svh = {k: v for k, v in base.items() if not k.endswith("svh")}
        write_safetensors(root / "a.safetensors", no_svh)
        with self.assertRaisesRegex(pk.PackError, "svh missing"):
            pk.pack(root, self.tmp / "o")
        bad = dict(base)
        bad["layers.0.attn.wq_a.suh"] = ("F16", (48,), bytes(96))
        write_safetensors(root / "a.safetensors", bad)
        with self.assertRaisesRegex(pk.PackError, "suh must be"):
            pk.pack(root, self.tmp / "o")

    def test_wrong_mode_for_tensor_kind(self):
        Fx(self.tmp / "in", layers=1, mtp=0)
        with self.assertRaisesRegex(pk.PackError, "not valid"):
            pk.pack(self.tmp / "in", self.tmp / "o", sharding_rules=[(r"^head$", "axis0")])

    def test_missing_inputs(self):
        with self.assertRaises(pk.PackError):
            pk.pack(self.tmp / "nope", self.tmp / "o")

    def test_failed_pack_leaves_no_files(self):
        Fx(self.tmp / "in", layers=1, mtp=0, override={"layers.0.attn.wq_b": (256, 160)})
        with self.assertRaises(pk.PackError):
            pk.pack(self.tmp / "in", self.tmp / "out", tp=2)
        self.assertFalse((self.tmp / "out").exists() and list((self.tmp / "out").glob("*")))


class PropertyTests(Base):
    def test_randomized_reconstruction_tp2(self):
        for seed in range(6):
            rng = random.Random(seed)
            root = self.tmp / f"s{seed}"
            fx = Fx(root / "in", seed=seed, layers=rng.randint(1, 2), E=rng.randint(1, 3), G=rng.choice((2, 4, 8)),
                    shards=rng.randint(1, 5), mtp=rng.randint(0, 3), vision=bool(seed % 2))
            res = pk.pack(root / "in", root / "out", checksums=False, fingerprint=False)
            rs = self.load_ranks(res)
            for name, (dt, shape, blob) in fx.t.items():
                got = [lookup(res.paths[r], rs[r][0], rs[r][1], name) for r in (0, 1)]
                if not any(got):
                    self.assertTrue(name in fx.skip_names or name.split(".")[0] in ("vision", "aligner"), name)
                    continue
                parts = [g[0] for g in got if g]
                if len(parts) == 1:
                    self.assertEqual(parts[0], blob, name)
                    continue
                shp, s0 = shape or (1,), got[0][1]
                if s0 == shp:
                    self.assertEqual(parts, [blob, blob], name)
                else:
                    ax = next(i for i in range(len(shp)) if s0[i] != shp[i])
                    self.assertEqual(merge(parts, shp, pk.ST_DTYPES[dt][1], ax), blob, (seed, name))
            for _, ds, _ in rs:
                self.assertTrue(all(d.data_offset % 128 == 0 for d in ds.values()))


class CliTests(Base):
    def test_cli_roundtrip_and_flags(self):
        fx = Fx(self.tmp / "in", layers=2, mtp=1)
        rc = pk.main(["--input-dir", str(self.tmp / "in"), "--output-dir", str(self.tmp / "out"), "--tp", "2",
                      "--max-layers", "1", "--report-json", str(self.tmp / "r.json")])
        self.assertEqual(rc, 0)
        self.assertTrue((self.tmp / "out" / "rank1.stator").is_file())
        self.assertEqual(json.loads((self.tmp / "r.json").read_text())["tp"], 2)
        self.assertEqual(pk.main(["--input-dir", str(self.tmp / "in"), "--output-dir", str(self.tmp / "o3"),
                                  "--include-vision", "--tp", "1"]), 0)
        _, ds, _ = read_bundle(self.tmp / "o3" / "model.stator")
        self.assertIn("vision.blocks.0.attn.weight", ds)
        self.assertEqual(pk.main(["--input-dir", str(self.tmp / "missing"), "--output-dir", str(self.tmp / "o")]), 2)

    def test_dry_run_writes_nothing(self):
        Fx(self.tmp / "in", layers=1, mtp=0)
        res = pk.pack(self.tmp / "in", self.tmp / "out", dry_run=True)
        self.assertFalse((self.tmp / "out").exists())
        self.assertEqual(len(res.report["ranks"]), 2)


# ---------------------------------------------------------------------------
# EXL3 mul1 dequantisation equivalence across TP=2 (numpy / hypothesis)
# ---------------------------------------------------------------------------
def sylvester(n: int):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    return h / math.sqrt(n)


def decode_tile_codes(trellis_i16, k2: int):
    """Toy tile-local decoder (stand-in for the real trellis decode): [K/16, N/16, 8*k2] int16 -> [K, N] float64.
    Tile-locality is the only property the split relies on (each 16x16 tile decodes from its own words)."""
    kt, nt, _ = trellis_i16.shape
    wq = np.zeros((kt * 16, nt * 16))
    for i in range(kt):
        for j in range(nt):
            seed = zlib.crc32(trellis_i16[i, j].tobytes())
            wq[i * 16:(i + 1) * 16, j * 16:(j + 1) * 16] = np.random.RandomState(seed).standard_normal((16, 16))
    return wq


def dequant(trellis_i16, suh, svh, k2: int, block: int = 128):
    """W = diag(suh) @ H_128(K) @ W_q @ H_128(N) @ diag(svh), H block-diagonal."""
    x = decode_tile_codes(trellis_i16, k2)
    H = sylvester(block)
    K, N = x.shape
    for b in range(0, K, block):
        x[b:b + block, :] = H @ x[b:b + block, :]
    for b in range(0, N, block):
        x[:, b:b + block] = x[:, b:b + block] @ H
    return (suh[:, None] * x) * svh[None, :]


@unittest.skipIf(np is None, "numpy not installed")
class DequantEquivalenceTests(Base):
    def _single(self, K, N, k2, seed, base):
        rng = np.random.RandomState(seed)
        root = self.tmp / f"d{seed}_{K}_{N}_{k2}_{base.split('.')[-1]}"
        write_config(root)
        tr = rng.randint(-32768, 32768, size=(K // 16, N // 16, 8 * k2)).astype("<i2")
        suh = rng.uniform(0.5, 1.5, K).astype("<f2")
        svh = rng.uniform(0.5, 1.5, N).astype("<f2")
        write_safetensors(root / "m.safetensors", {
            f"{base}.trellis": ("I16", tr.shape, tr.tobytes()), f"{base}.suh": ("F16", (K,), suh.tobytes()),
            f"{base}.svh": ("F16", (N,), svh.tobytes()), f"{base}.mul1": ("I32", (), struct.pack("<i", 1))})
        return root, tr, suh, svh

    def _check(self, K, N, k2, seed, base, axis):
        root, tr, suh, svh = self._single(K, N, k2, seed, base)
        res = pk.pack(root, root / "out", checksums=False, fingerprint=False)
        full = dequant(tr.copy(), suh.astype(np.float64), svh.astype(np.float64), k2)
        parts = []
        for r in (0, 1):
            h, ds, _ = read_bundle(res.paths[r])
            rd = lambda p: payload(res.paths[r], h, ds[f"{base}.{p}"])  # noqa: E731
            t = np.frombuffer(rd("trellis"), "<i2").reshape(ds[f"{base}.trellis"].shape)
            s = np.frombuffer(rd("suh"), "<f2").astype(np.float64)
            v = np.frombuffer(rd("svh"), "<f2").astype(np.float64)
            parts.append(dequant(t.copy(), s, v, k2))
        if axis == "col":
            self.assertEqual(parts[0].shape, (K, N // 2))
            exp = [full[:, :N // 2], full[:, N // 2:]]
        else:
            self.assertEqual(parts[0].shape, (K // 2, N))
            exp = [full[:K // 2, :], full[K // 2:, :]]
        for p, e in zip(parts, exp):
            np.testing.assert_allclose(p, e, rtol=1e-12, atol=1e-12)

    def test_seeded_equivalence_all_bpw(self):
        for i, k2 in enumerate((5, 6, 10, 12)):
            for K, N in ((256, 256), (512, 256), (256, 512)):
                self._check(K, N, k2, i, "layers.0.ffn.shared_experts.w1", "col")
                self._check(K, N, k2, i, "layers.0.ffn.shared_experts.w2", "row")

    def test_non_128_split_rejected(self):
        for K, N in ((160, 256), (256, 160), (384, 256), (256, 384)):  # K/2 or N/2 not a multiple of 128
            for base in ("layers.0.ffn.shared_experts.w1", "layers.0.ffn.shared_experts.w2"):
                root, *_ = self._single(K, N, 5, 1, base)
                col = base.endswith("w1")
                if (col and N % 256) or (not col and K % 256):
                    with self.assertRaises(pk.PackError):
                        pk.pack(root, root / "o", checksums=False, fingerprint=False)

    if HAS_HYP:
        @settings(max_examples=12, deadline=None)
        @given(st.sampled_from((5, 6, 10, 12)), st.sampled_from((256, 512)), st.sampled_from((256, 512)),
               st.integers(0, 10 ** 6), st.sampled_from(("col", "row")))
        def test_hypothesis_equivalence(self, k2, K, N, seed, axis):
            base = "layers.0.ffn.shared_experts." + ("w1" if axis == "col" else "w2")
            self._check(K, N, k2, seed, base, axis)

        @settings(max_examples=12, deadline=None)
        @given(st.sampled_from((160, 192, 224, 288, 320, 384)), st.sampled_from(("w1", "w2")))
        def test_hypothesis_non_aligned_rejected(self, dim, w):
            K, N = (256, dim) if w == "w1" else (dim, 256)
            root, *_ = self._single(K, N, 5, 3, f"layers.0.ffn.shared_experts.{w}")
            with self.assertRaises(pk.PackError):
                pk.pack(root, root / "o", checksums=False, fingerprint=False)


if __name__ == "__main__":
    unittest.main()
