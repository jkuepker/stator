"""Property and regression tests for `tools/packers/qwen4/update_mtp.py`.

Covers:
  * Identity property: splicing identical HF `mtp.*` shards preserves every tensor payload/aux/checksum
    bit-for-bit across Tier 0 (FP8_Block128 + BF16) and Tier 3 (NVFP4_G16 dense/experts + FP8_PerRow indexer).
  * Equivalence property (seeded trials): perturbing `mtp.*` weights and running `update_mtp.py` with ONLY
    the MTP-bearing safetensors shards (non-MTP shard absent) matches a full fresh `pack_qwen4` +
    `requant_nvfp4` build bit-for-bit on every tensor (trunk unchanged, every `mtp.*` tensor identical).
  * Error handling: missing shard / shape mismatch / same-path output fail cleanly with no leftover `.part`.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from tools.common import stator_format as df  # noqa: E402
from tools.eval import qwen4_tiny as qt  # noqa: E402
from tools.packers.qwen4 import pack_qwen4 as pq  # noqa: E402
from tools.packers.qwen4 import requant_nvfp4 as rq  # noqa: E402
from tools.packers.qwen4 import update_mtp as um  # noqa: E402


def _has(mod: str) -> bool:
    try:
        __import__(mod)
        return True
    except ImportError:
        return False


HAS_HASHES = _has("xxhash") and _has("blake3")
CHUNK = 4096


def _bundle_snapshot(path: Path) -> tuple[df.StatorHeader, dict[str, tuple[df.StatorTensorDesc, bytes, bytes]], dict]:
    h = df.read_bundle_header(path)
    descs = df.read_tensor_table(path, h)
    meta = df.read_json_meta(path, h) or {}
    out: dict[str, tuple[df.StatorTensorDesc, bytes, bytes]] = {}
    for d in descs:
        data = df.read_tensor_payload(path, h, d)
        aux = df.read_tensor_payload(path, h, d, aux=True) if d.aux_bytes else b""
        out[d.name] = (d, data, aux)
    return h, out, meta


def _assert_bundles_tensor_equal(a_path: Path, b_path: Path) -> None:
    ha, ta, _ = _bundle_snapshot(a_path)
    hb, tb, _ = _bundle_snapshot(b_path)
    assert ha.weight_tier == hb.weight_tier
    assert ha.draft_tier == hb.draft_tier
    assert ha.num_tensors == hb.num_tensors
    assert list(ta.keys()) == list(tb.keys())
    for name in ta:
        da, data_a, aux_a = ta[name]
        db, data_b, aux_b = tb[name]
        assert da.dtype == db.dtype, name
        assert da.quant_kind == db.quant_kind, name
        assert da.shape == db.shape, name
        assert da.tensor_flags == db.tensor_flags, name
        assert da.scalar_scale == db.scalar_scale, f"{name}: scalar_scale {da.scalar_scale} != {db.scalar_scale}"
        assert da.checksum_xxh64 == db.checksum_xxh64, f"{name}: xxh64 {da.checksum_xxh64} != {db.checksum_xxh64}"
        assert data_a == data_b, f"{name}: data bytes differ"
        assert aux_a == aux_b, f"{name}: aux bytes differ"
    if HAS_HASHES:
        import blake3

        with open(a_path, "rb") as fa:
            ha2 = df.read_bundle_header(a_path)
            fa.seek(ha2.table_offset)
            raw_tbl_a = fa.read(ha2.table_bytes)
            fa.seek(ha2.json_meta_offset)
            raw_json_a = fa.read(ha2.json_meta_bytes)
        assert ha2.model_fp == blake3.blake3(raw_tbl_a + raw_json_a).digest()


def _make_hybrid_hf(out_dir: Path, cfg: dict, trunk_tensors: dict, mtp_seed: int, *, partial_shards_only: bool) -> None:
    other = qt.make_tiny_tensors(cfg, mtp_seed)
    merged = {
        k: (other[k] if k.startswith(pq.MTP_PREFIX) else v)
        for k, v in trunk_tensors.items()
    }
    qt.write_checkpoint(out_dir, cfg, merged)
    if partial_shards_only:
        (out_dir / "model-00001-of-00002.safetensors").unlink()


@pytest.fixture(scope="module")
def base_env(tmp_path_factory):
    root = tmp_path_factory.mktemp("mtp_update_suite")
    cfg = qt.make_tiny_config()
    trunk_tensors = qt.make_tiny_tensors(cfg, seed=0)
    hf0 = root / "hf0"
    qt.write_checkpoint(hf0, cfg, trunk_tensors)

    t0_path = root / "base-tier0.stator"
    pq.pack(hf0, t0_path, checksums=None, fingerprint=None)

    t3_path = root / "base-tier3.stator"
    rq.requant_bundle(
        t0_path, t3_path, include_mtp=True, nvfp4_dense=True, nvfp4_mtp=True, chunk_bytes=CHUNK, git_sha="test",
    )
    return root, cfg, trunk_tensors, hf0, t0_path, t3_path


def test_identity_update_preserves_tier0_and_tier3(base_env, tmp_path):
    _, _, _, hf0, t0_path, t3_path = base_env
    for name, src in (("t0", t0_path), ("t3", t3_path)):
        out = tmp_path / f"id-{name}.stator"
        _, rep = um.update_mtp_weights(
            src, out, hf0, mtp_revision="rev-id", chunk_bytes=CHUNK, checksums=None, fingerprint=None,
        )
        assert rep["non_mtp_copied"] > 0
        assert rep["mtp_updated"] > 0
        assert rep["mtp_checksum_changed"] == 0
        _assert_bundles_tensor_equal(src, out)
        h = df.read_bundle_header(out)
        meta = df.read_json_meta(out, h)
        assert meta["mtp"]["revision"] == "rev-id"
        assert meta["source"]["mtp_revision"] == "rev-id"


@pytest.mark.parametrize("seed", [1, 7, 42])
def test_partial_shard_equivalence_property(base_env, tmp_path, seed):
    _, cfg, trunk_tensors, _, t0_path, t3_path = base_env
    work = tmp_path / f"seed_{seed}"
    hf_full = work / "hf_full"
    hf_part = work / "hf_partial"
    _make_hybrid_hf(hf_full, cfg, trunk_tensors, seed, partial_shards_only=False)
    _make_hybrid_hf(hf_part, cfg, trunk_tensors, seed, partial_shards_only=True)

    # Full clean reference Tier 0 and Tier 3 bundles
    ref_t0 = work / "ref-t0.stator"
    pq.pack(hf_full, ref_t0, checksums=None, fingerprint=None)
    ref_t3 = work / "ref-t3.stator"
    rq.requant_bundle(
        ref_t0, ref_t3, include_mtp=True, nvfp4_dense=True, nvfp4_mtp=True, chunk_bytes=CHUNK, git_sha="test",
    )

    # Spliced Tier 0 and Tier 3 bundles from partial HF dir (shard 1 missing)
    sp_t0 = work / "spliced-t0.stator"
    _, rep0 = um.update_mtp_weights(
        t0_path, sp_t0, hf_part, mtp_revision=f"mtp-{seed}", chunk_bytes=CHUNK, checksums=None, fingerprint=None,
    )
    sp_t3 = work / "spliced-t3.stator"
    _, rep3 = um.update_mtp_weights(
        t3_path, sp_t3, hf_part, mtp_revision=f"mtp-{seed}", chunk_bytes=CHUNK, checksums=None, fingerprint=None,
    )

    # Verify bit-identical match to full reference build
    _assert_bundles_tensor_equal(ref_t0, sp_t0)
    _assert_bundles_tensor_equal(ref_t3, sp_t3)

    # Verify every non-MTP tensor stayed identical to base and every MTP tensor changed
    _, orig_t3, _ = _bundle_snapshot(t3_path)
    _, got_t3, _ = _bundle_snapshot(sp_t3)
    for name, (d0, data0, aux0) in orig_t3.items():
        dg, datag, auxg = got_t3[name]
        if not name.startswith(pq.MTP_PREFIX):
            assert data0 == datag and aux0 == auxg and d0.checksum_xxh64 == dg.checksum_xxh64
        else:
            assert data0 != datag
    if HAS_HASHES:
        assert rep0["mtp_checksum_changed"] == rep0["mtp_updated"]
        assert rep3["mtp_checksum_changed"] == rep3["mtp_updated"]


def test_partial_dir_without_index_works(base_env, tmp_path):
    _, cfg, trunk_tensors, _, _, t3_path = base_env
    hf_noindex = tmp_path / "hf_noindex"
    _make_hybrid_hf(hf_noindex, cfg, trunk_tensors, 99, partial_shards_only=True)
    (hf_noindex / "model.safetensors.index.json").unlink()
    out = tmp_path / "spliced-noindex.stator"
    _, rep = um.update_mtp_weights(t3_path, out, hf_noindex, checksums=None, fingerprint=None)
    assert rep["mtp_updated"] > 0


def test_error_handling_leaves_no_part_file(base_env, tmp_path):
    _, cfg, trunk_tensors, hf0, _, t3_path = base_env
    with pytest.raises(ValueError, match="differ from input_path"):
        um.update_mtp_weights(t3_path, t3_path, hf0, checksums=None, fingerprint=None)

    bad_dir = tmp_path / "missing_mtp_shard"
    shutil.copytree(hf0, bad_dir)
    (bad_dir / "model-00002-of-00002.safetensors").unlink()
    out = tmp_path / "should-fail.stator"
    with pytest.raises(FileNotFoundError, match="missing MTP shard"):
        um.update_mtp_weights(t3_path, out, bad_dir, checksums=None, fingerprint=None)
    assert not out.exists() and not out.with_name(out.name + ".part").exists()

    # Corrupt shape of one MTP tensor in shard
    bad_cfg = dict(cfg)
    bad_cfg["text_config"] = dict(cfg["text_config"], hidden_size=cfg["text_config"]["hidden_size"])
    tmap = qt.make_tiny_tensors(cfg, 3)
    raw = tmap["mtp.pre_fc_norm_embedding.weight"]
    tmap["mtp.pre_fc_norm_embedding.weight"] = qt.RawTensor(raw.dtype, (raw.shape[0] - 4,), raw.data[:-8])
    bad_shape_dir = tmp_path / "bad_shape"
    qt.write_checkpoint(bad_shape_dir, cfg, tmap)
    out2 = tmp_path / "fail-shape.stator"
    with pytest.raises(ValueError):
        um.update_mtp_weights(t3_path, out2, bad_shape_dir, checksums=None, fingerprint=None)
    assert not out2.exists() and not out2.with_name(out2.name + ".part").exists()
