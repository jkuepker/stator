"""Muse-Glimmer-1.5-30B-NVFP4 -> `.stator` v2 packer tests (seeded property tests, stdlib + optional numpy).

Runs under pytest and `python3 -m unittest`.  The synthetic checkpoint mirrors the real schema at tiny dims
(L = 4: SWA, SWA, SWA, Full; 2 shards + index; vision tensors; `weight_scale_2` alternating scalar `[]` / `[1]`).
"""

from __future__ import annotations

import io
import json
import random
import struct
import tempfile
import unittest
from pathlib import Path

from tools.common import stator_format as df
from tools.packers.muse_glimmer import pack_muse_glimmer as pk

try:
    import numpy as np  # type: ignore
except ImportError:  # pragma: no cover
    np = None

H, I, HQ, HKV, DH, V, L = 32, 64, 4, 2, 16, 48, 4
SEEDS = range(8)


# ---------------------------------------------------------------------------
# synthetic checkpoint
# ---------------------------------------------------------------------------
def write_safetensors(path: Path, tensors: dict) -> None:
    """tensors: name -> (dtype_str, shape, raw bytes)."""
    hdr, blob = {}, b""
    for name, (dt, shape, raw) in tensors.items():
        hdr[name] = {"dtype": dt, "shape": list(shape), "data_offsets": [len(blob), len(blob) + len(raw)]}
        blob += raw
    h = json.dumps(hdr).encode()
    h += b" " * ((8 - len(h) % 8) % 8)
    path.write_bytes(struct.pack("<Q", len(h)) + h + blob)


def _linear(rng: random.Random, n: int, k: int, *, scalar_ws2: bool, input_scale: bool, ws2: float):
    q = bytes(rng.randrange(256) for _ in range(n * k // 2))
    sc = bytes(rng.choice([c for c in range(0x7F) if (c >> 3) > 0]) for _ in range(n * k // 16))  # finite, normal
    out = {
        "weight": ("U8", (n, k // 2), q),
        "weight_scale": ("F8_E4M3", (n, k // 16), sc),
        "weight_scale_2": ("F32", () if scalar_ws2 else (1,), struct.pack("<f", ws2)),
    }
    if input_scale:
        out["input_scale"] = ("F32", (), struct.pack("<f", rng.uniform(0.001, 0.1)))
    return out


def make_checkpoint(root: Path, seed: int, *, vision: bool = True, extra: dict | None = None) -> dict:
    """Write a tiny checkpoint; returns {canonical_name: {suffix: (dtype, shape, raw)}} of the text tensors."""
    rng = random.Random(seed)
    root.mkdir(parents=True, exist_ok=True)
    src: dict[str, tuple] = {}
    expect: dict[str, dict] = {}
    flip = [seed % 2 == 0]

    def add_linear(cname: str, hf_name: str, n: int, k: int, mlp: bool = False) -> None:
        flip[0] = not flip[0]
        ws2 = rng.choice([0.5, 0.25, 0.0123, 2.0])
        parts = _linear(rng, n, k, scalar_ws2=flip[0], input_scale=mlp, ws2=ws2)
        expect[cname] = parts
        for sfx, v in parts.items():
            src[f"{hf_name[:-len('.weight')]}.{sfx}"] = v

    def add_norm(cname: str, hf_name: str) -> None:
        raw = bytes(rng.randrange(256) for _ in range(2 * H))
        expect[cname] = {"weight": ("BF16", (H,), raw)}
        src[hf_name] = ("BF16", (H,), raw)

    P = pk.LM_PREFIX
    add_linear("embed_tokens.weight", P + "embed_tokens.weight", V, H)
    add_linear("lm_head.weight", "lm_head.weight", V, H)
    add_norm("norm.weight", P + "norm.weight")
    for l in range(L):
        for n in ("input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm", "post_feedforward_layernorm"):
            add_norm(f"layers.{l}.{n}.weight", f"{P}layers.{l}.{n}.weight")
        for p, n in (("q", HQ * DH), ("k", HKV * DH), ("v", HKV * DH), ("gate", HQ * DH)):
            add_linear(f"layers.{l}.self_attn.{p}_proj.weight", f"{P}layers.{l}.self_attn.{p}_proj.weight", n, H)
        add_linear(f"layers.{l}.self_attn.o_proj.weight", f"{P}layers.{l}.self_attn.o_proj.weight", H, HQ * DH)
        for p in ("gate", "up"):
            add_linear(f"layers.{l}.mlp.{p}_proj.weight", f"{P}layers.{l}.mlp.{p}_proj.weight", I, H, mlp=True)
        add_linear(f"layers.{l}.mlp.down_proj.weight", f"{P}layers.{l}.mlp.down_proj.weight", H, I, mlp=True)
    if vision:
        src["model.vision_tower.blocks.0.attn.qkv.weight"] = ("BF16", (4, 4), bytes(32))
        src["model.vision_adapter.proj.weight"] = ("U8", (4, 4), bytes(16))
        src["model.vision_projection.weight"] = ("BF16", (4,), bytes(8))
    src.update(extra or {})

    names = sorted(src)
    half = len(names) // 2
    shards = {"model-00001-of-00002.safetensors": names[:half], "model-00002-of-00002.safetensors": names[half:]}
    wm = {}
    for fn, ns in shards.items():
        write_safetensors(root / fn, {n: src[n] for n in ns})
        wm.update({n: fn for n in ns})
    (root / "model.safetensors.index.json").write_text(json.dumps({"metadata": {}, "weight_map": wm}))
    (root / "config.json").write_text(json.dumps({
        "vocab_size": V, "hidden_size": H, "num_hidden_layers": L, "num_attention_heads": HQ,
        "num_key_value_heads": HKV, "head_dim": DH, "intermediate_size": I, "sliding_window": 8}))
    return expect


def pack_to(tmp: str, seed: int, **kw):
    root = Path(tmp) / "ckpt"
    expect = make_checkpoint(root, seed, **kw)
    out = Path(tmp) / "m.stator"
    hdr = pk.pack(root, out)
    return root, out, hdr, expect


# ---------------------------------------------------------------------------
class NibbleCodecTests(unittest.TestCase):
    def test_pack_unpack_roundtrip(self):
        for seed in SEEDS:
            rng = random.Random(seed)
            codes = [rng.randrange(16) for _ in range(2 * rng.randrange(1, 200))]
            packed = pk.pack_nibbles(codes)
            self.assertEqual(len(packed), len(codes) // 2)
            self.assertEqual(pk.unpack_nibbles(packed), codes)
            for i, b in enumerate(packed):  # low nibble = even column, high = odd
                self.assertEqual(b & 0xF, codes[2 * i])
                self.assertEqual(b >> 4, codes[2 * i + 1])

    def test_e2m1_lut_roundtrip_and_sign(self):
        for c in range(16):
            self.assertEqual(pk.e2m1_encode(pk.E2M1_LUT[c]), c)
        self.assertEqual(pk.E2M1_LUT[:8], (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0))
        for c in range(8):
            self.assertEqual(pk.E2M1_LUT[c + 8], -pk.E2M1_LUT[c])

    def test_e4m3(self):
        self.assertEqual(pk.e4m3_decode(0x38), 1.0)
        self.assertEqual(pk.e4m3_decode(0x7E), 448.0)
        self.assertTrue(pk.e4m3_decode(0x7F) != pk.e4m3_decode(0x7F))  # NaN
        for c in list(range(0x7F)):
            self.assertEqual(pk.e4m3_encode(pk.e4m3_decode(c)), c)


class PackerTests(unittest.TestCase):
    def test_header_and_descs_roundtrip(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                _, out, hdr, expect = pack_to(tmp, seed)
                h = df.read_bundle_header(out)
                self.assertEqual(h.magic, df.STATOR_MAGIC)
                self.assertEqual(h.format_version, df.FORMAT_VERSION_V2)
                self.assertEqual(h.family, df.ModelFamily.MUSE_GLIMMER)
                self.assertEqual(h.model_family, 4)
                self.assertEqual(h.tokenizer_kind, int(df.TokenizerKind.MUSE_GLIMMER_HF_JSON))
                self.assertEqual(h.tokenizer_kind, 5)
                self.assertEqual(h.unwired_data_bytes, 0)
                self.assertEqual(h.pack(), hdr.pack())
                self.assertEqual(out.stat().st_size, h.total_file_bytes)
                descs = df.read_tensor_table(out, h)
                self.assertEqual({d.name for d in descs}, set(expect))
                self.assertEqual(len(descs), 3 + L * (4 + 5 + 3))
                d = h.dims.fields()
                for k, v in dict(vocab_size_real=V, vocab_size_padded=V, hidden_size=H, num_layers=L, num_q_heads=HQ,
                                 num_kv_heads=HKV, head_dim=DH, sliding_window=8, intermediate_size=I,
                                 local_layer_mask=0b0111, nvfp4_layer_mask=0b1111).items():
                    self.assertEqual(d[k], v, k)
                self.assertAlmostEqual(d["rms_norm_eps"], 1e-5, places=9)
                self.assertEqual(d["final_logit_softcap"], 20.0)

    def test_payloads_verbatim_and_descriptor_encoding(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                _, out, hdr, expect = pack_to(tmp, seed)
                for d in df.read_tensor_table(out, hdr):
                    e = expect[d.name]
                    if "weight_scale" in e:
                        n, kh = e["weight"][1]
                        self.assertEqual(d.dtype, df.DTypeId.FP4_E2M1_PACKED)
                        self.assertEqual(d.quant_kind, df.QuantKind.NVFP4_G16)
                        self.assertEqual(d.group_size, 16)
                        self.assertEqual(d.shape, (n, kh * 2))
                        self.assertEqual(df.read_tensor_payload(out, hdr, d), e["weight"][2])
                        self.assertEqual(df.read_tensor_payload(out, hdr, d, aux=True), e["weight_scale"][2])
                        self.assertEqual(d.aux_bytes, n * kh * 2 // 16)
                        self.assertEqual(d.scalar_scale, struct.unpack("<f", e["weight_scale_2"][2])[0])
                    else:
                        self.assertEqual(d.dtype, df.DTypeId.BF16)
                        self.assertEqual(d.quant_kind, df.QuantKind.NONE)
                        self.assertEqual(d.aux_bytes, 0)
                        self.assertEqual(df.read_tensor_payload(out, hdr, d), e["weight"][2])

    def test_norms_are_bf16_and_names_canonical(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out, hdr, _ = pack_to(tmp, 1)
            names = {d.name: d for d in df.read_tensor_table(out, hdr)}
            want = {"embed_tokens.weight", "lm_head.weight", "norm.weight"}
            for l in range(L):
                want |= {t.replace("{l}", str(l)) for t in pk.CANONICAL_SCHEMA[3:]}
            self.assertEqual(set(names), want)
            for n, d in names.items():
                if "layernorm" in n or n == "norm.weight":
                    self.assertEqual((d.dtype, d.shape), (df.DTypeId.BF16, (H,)))
            meta = df.read_json_meta(out, hdr)
            self.assertEqual(meta["schema"]["tensor_names"], pk.CANONICAL_SCHEMA)

    def test_vision_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out, hdr, _ = pack_to(tmp, 2, vision=True)
            for d in df.read_tensor_table(out, hdr):
                self.assertNotIn("vision", d.name)
            self.assertIn("model.vision_tower.", json.dumps(df.read_json_meta(out, hdr)["schema"]["skipped_prefixes"]))

    def test_unknown_tensor_rejected_unless_skipped(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(root, 0, extra={"model.language_model.mystery.weight": ("BF16", (2,), bytes(4))})
            with self.assertRaises(pk.PackError):
                pk.pack(root, Path(tmp) / "a.stator")
            pk.pack(root, Path(tmp) / "b.stator", skip_unknown=True)

    def test_missing_tensor_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(root, 0)
            cfg = json.loads((root / "config.json").read_text())
            cfg["num_hidden_layers"] = L + 1
            (root / "config.json").write_text(json.dumps(cfg))
            with self.assertRaises(pk.PackError):
                pk.pack(root, Path(tmp) / "a.stator")

    def test_weight_scale_2_scalar_vs_len1(self):
        for seed in (0, 1):  # parity of seed flips which linears use [] vs [1]; both shapes occur within each ckpt
            with tempfile.TemporaryDirectory() as tmp:
                root, out, hdr, expect = pack_to(tmp, seed)
                shapes = {v["weight_scale_2"][1] for v in expect.values() if "weight_scale_2" in v}
                self.assertEqual(shapes, {(), (1,)})
                for d in df.read_tensor_table(out, hdr):
                    if d.quant_kind == df.QuantKind.NVFP4_G16:
                        self.assertEqual(d.scalar_scale, struct.unpack("<f", expect[d.name]["weight_scale_2"][2])[0])
        with tempfile.TemporaryDirectory() as tmp:  # a non-scalar weight_scale_2 is rejected
            root = Path(tmp) / "c"
            key = "model.language_model.layers.0.self_attn.q_proj.weight_scale_2"
            make_checkpoint(root, 0, extra={key: ("F32", (2,), struct.pack("<2f", 1.0, 2.0))})
            with self.assertRaises(pk.PackError):
                pk.pack(root, Path(tmp) / "a.stator")

    def test_input_scales_metadata(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                _, out, hdr, expect = pack_to(tmp, seed)
                meta = df.read_json_meta(out, hdr)
                want = {n: struct.unpack("<f", v["input_scale"][2])[0] for n, v in expect.items() if "input_scale" in v}
                self.assertEqual(set(want), {f"layers.{l}.mlp.{p}_proj.weight" for l in range(L)
                                             for p in ("gate", "up", "down")})
                self.assertEqual(meta["input_scales"], want)

    def test_json_meta_fields(self):
        with tempfile.TemporaryDirectory() as tmp:
            _, out, hdr, _ = pack_to(tmp, 3)
            m = df.read_json_meta(out, hdr)
            self.assertAlmostEqual(m["output_multiplier"], 0.19611613513818404)
            self.assertEqual(m["qk_scale_factor"], 3.87)
            self.assertEqual(m["post_norm_eps"], 1e-8)
            self.assertEqual(m["rope_theta"], 500000.0)
            self.assertEqual(m["layer_types"], ["sliding_attention"] * 3 + ["full_attention"])
            self.assertEqual(m["layer_rope_theta"], [500000.0] * 3 + [0.0])
            self.assertEqual({k: m[k] for k in ("bos_token_id", "eos_token_id", "eom_token_id", "eot_token_id",
                                                 "pad_token_id", "start_token_id", "message_token_id")},
                             dict(bos_token_id=200000, eos_token_id=200001, eom_token_id=200007, eot_token_id=200008,
                                  pad_token_id=200018, start_token_id=200022, message_token_id=200023))

    def test_real_dims_masks(self):
        cfg = dict(pk.DEFAULT_CFG)
        lt, _ = pk.derive_layer_info(cfg, 52)
        d = pk.build_dims(cfg, lt)
        f = d.fields()
        self.assertEqual((f["vocab_size_real"], f["vocab_size_padded"], f["hidden_size"], f["num_layers"],
                          f["num_q_heads"], f["num_kv_heads"], f["head_dim"], f["sliding_window"],
                          f["intermediate_size"]), (202048, 202048, 6656, 52, 32, 2, 128, 2048, 19968))
        local = sum(1 << l for l in range(52) if l % 4 != 3)
        res = struct.unpack(df.DIMS_FMT, d.raw)[-8:]
        self.assertEqual(f["local_layer_mask"] | (res[0] << 32), local)
        self.assertEqual(f["nvfp4_layer_mask"] | (res[1] << 32), (1 << 52) - 1)
        self.assertEqual(bin(local).count("1"), 39)

    def test_alignment(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                _, out, hdr, _ = pack_to(tmp, seed)
                self.assertEqual(hdr.data_offset % df.STATOR_PAGE_ALIGN, 0)
                self.assertEqual(hdr.data_bytes % df.STATOR_PAGE_ALIGN, 0)
                self.assertEqual(hdr.total_file_bytes, hdr.data_offset + hdr.data_bytes)
                self.assertGreaterEqual(hdr.data_offset, hdr.json_meta_offset + hdr.json_meta_bytes)
                prev_end = 0
                for d in df.read_tensor_table(out, hdr):
                    self.assertEqual(d.data_offset % 128, 0)
                    self.assertGreaterEqual(d.data_offset, prev_end)
                    prev_end = d.data_offset + d.byte_length
                    if d.aux_bytes:
                        self.assertEqual(d.aux_offset % 128, 0)
                        self.assertGreaterEqual(d.aux_offset, prev_end)
                        prev_end = d.aux_offset + d.aux_bytes
                self.assertLessEqual(prev_end, hdr.data_bytes)

    def test_matches_reference_writer(self):
        """Streaming writer is byte-identical to stator_format.write_v2_bundle for the same inputs."""
        with tempfile.TemporaryDirectory() as tmp:
            root, out, hdr, _ = pack_to(tmp, 5)
            tensors, idx_raw = pk.index_checkpoint(root)
            items = pk.plan_items(tensors, L)
            cfg = pk.load_config(root)
            lt, lrt = pk.derive_layer_info(cfg, L)
            meta = pk.build_metadata(items, cfg, lt, lrt, __import__("hashlib").sha256(idx_raw).hexdigest())
            ins = []
            for it in items:
                nv = it.kind == "nvfp4"
                ins.append(df.TensorInput(
                    name=it.name, dtype=df.DTypeId.FP4_E2M1_PACKED if nv else df.DTypeId.BF16,
                    quant_kind=df.QuantKind.NVFP4_G16 if nv else df.QuantKind.NONE, shape=tuple(it.shape),
                    data=pk.read_bytes(it.main), aux=pk.read_bytes(it.scale) if it.scale else None,
                    group_size=16 if nv else 0, scalar_scale=it.scalar_scale))
            ref = Path(tmp) / "ref.stator"
            df.write_v2_bundle(ref, ins, model_family=df.ModelFamily.MUSE_GLIMMER,
                               tokenizer_kind=df.TokenizerKind.MUSE_GLIMMER_HF_JSON, weight_tier=1,
                               dims=hdr.dims, metadata_json=meta, source_sha256=hdr.source_sha256)
            self.assertEqual(ref.read_bytes(), out.read_bytes())

    @unittest.skipIf(np is None, "numpy missing")
    def test_verify_dequant_convention(self):
        for seed in SEEDS:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp) / "c"
                make_checkpoint(root, seed)
                tensors, _ = pk.index_checkpoint(root)
                items = pk.plan_items(tensors, L)
                it = next(i for i in items if i.name == "layers.0.mlp.up_proj.weight")
                w = pk.dequant_rows(it, 5)
                raw = pk.read_bytes(it.main)
                sc = pk.read_bytes(it.scale)
                n, k = it.shape
                for r in range(5):
                    for c in (0, 1, 7, k - 1):
                        byte = raw[r * (k // 2) + c // 2]
                        code = (byte >> 4) if c % 2 else (byte & 0xF)
                        want = pk.E2M1_LUT[code] * pk.e4m3_decode(sc[r * (k // 16) + c // 16]) * it.scalar_scale
                        self.assertAlmostEqual(float(w[r, c]), want, delta=abs(want) * 1e-6 + 1e-30)
                buf = io.StringIO()
                pk.verify_dequant(items, [0, L - 1], rows=4, out=buf)
                text = buf.getvalue()
                for needle in ("std=", "min=", "max=", "nonfinite=0", "embed_tokens.weight", "layers.3.self_attn.o_proj.weight"):
                    self.assertIn(needle, text)

    @unittest.skipIf(np is None, "numpy missing")
    def test_verify_flags_nonfinite(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(root, 0)
            tensors, _ = pk.index_checkpoint(root)
            items = pk.plan_items(tensors, L)
            it = next(i for i in items if i.name == "lm_head.weight")
            with open(it.scale.path, "r+b") as f:  # poison first block scale with E4M3 NaN
                f.seek(it.scale.begin)
                f.write(b"\x7f")
            buf = io.StringIO()
            self.assertFalse(pk.verify_dequant(items, [], rows=2, out=buf))
            self.assertIn("SUSPECT", buf.getvalue())

    def test_cli(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(root, 4)
            out = Path(tmp) / "x.stator"
            self.assertEqual(pk.main([str(root), "-o", str(out)]), 0)
            self.assertEqual(df.read_bundle_header(out).model_family, 4)
            self.assertEqual(pk.main([str(Path(tmp) / "nope"), "-o", str(out)]), 2)

    def test_json_meta_geometry_roundtrip(self):
        import json
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp) / "c"
            make_checkpoint(root, 7)
            out = Path(tmp) / "g.stator"
            pk.pack(root, out)
            hdr = df.read_bundle_header(out)
            with out.open("rb") as f:
                f.seek(hdr.json_meta_offset)
                meta = json.loads(f.read(hdr.json_meta_bytes))
            for key in ("vocab_size", "hidden_size", "num_attention_heads", "num_key_value_heads",
                        "head_dim", "sliding_window", "intermediate_size", "dflash_mask_token_id"):
                self.assertIn(key, meta, f"missing json_meta key {key}")
            self.assertEqual(meta["num_layers"], L)
            self.assertEqual(meta["dflash_mask_token_id"], 201818)


if __name__ == "__main__":
    unittest.main()
