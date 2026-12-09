"""Stream-splice updated Hugging Face `mtp.*` weights into an existing Qwen4 `.stator`/`.dynamo` v2 bundle.

Replaces ONLY `mtp.*` tensors using the same quantization format already recorded on each descriptor
(`QuantKind::NVFP4_G16` stacked routed experts or 2D dense, `QuantKind::FP8_PER_ROW` indexer,
`QuantKind::FP8_BLOCK128` Tier-0 routed experts, or `QuantKind::NONE` verbatim BF16/F16/F32 tensors).
Every non-`mtp.*` tensor (wired trunk + unwired PLE table) is streamed verbatim from the input bundle.

Works across all weight tiers (`0`..`3`) and supports partial `--hf-dir` directories containing only
the safetensors shards referenced by `mtp.*` keys in `model.safetensors.index.json` (or scanning all
`*.safetensors` in `--hf-dir` when no index is present).

Python never runs inside `stator-serve`; this is offline tooling.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any

import numpy as np

from tools.common import dtypes as dt
from tools.common import stator_format as df
from tools.packers.qwen4 import pack_qwen4 as pq
from tools.packers.qwen4 import requant_nvfp4 as rq

TOOL = "tools/packers/qwen4/update_mtp.py"

_DTYPE_TO_SAFETENSORS = {
    df.DTypeId.F32: "F32",
    df.DTypeId.F16: "F16",
    df.DTypeId.BF16: "BF16",
    df.DTypeId.FP8_E4M3: "F8_E4M3",
    df.DTypeId.U8: "U8",
    df.DTypeId.I32: "I32",
    df.DTypeId.U64: "I64",
}


def scan_hf_mtp_tensors(hf_dir: str | os.PathLike[str]) -> dict[str, pq.SrcTensor]:
    """Scan safetensors shard headers in `hf_dir` for all `mtp.*` keys (partial shards supported)."""
    root = Path(hf_dir)
    if not root.is_dir():
        raise FileNotFoundError(f"HF directory not found: {root}")

    idx_path = root / "model.safetensors.index.json"
    expected_shards: dict[str, str] = {}
    if idx_path.exists():
        idx = json.loads(idx_path.read_text())
        weight_map = dict(idx["weight_map"])
        expected_shards = {k: v for k, v in weight_map.items() if k.startswith(pq.MTP_PREFIX)}
        if not expected_shards:
            raise ValueError(f"no `{pq.MTP_PREFIX}*` keys in {idx_path}")
        shard_names = sorted(set(expected_shards.values()))
        shard_paths = [root / name for name in shard_names]
    else:
        shard_paths = sorted(root.glob("*.safetensors"))
        if not shard_paths:
            raise FileNotFoundError(f"no `model.safetensors.index.json` or `*.safetensors` under {root}")

    tensors: dict[str, pq.SrcTensor] = {}
    for p in shard_paths:
        if not p.exists():
            raise FileNotFoundError(f"missing MTP shard: {p}")
        hdr, base, _ = pq.read_safetensors_header(p)
        for name, info in hdr.items():
            if name == "__metadata__" or not name.startswith(pq.MTP_PREFIX):
                continue
            a, b = info["data_offsets"]
            st = pq.SrcTensor(
                name=name,
                dtype=info["dtype"],
                shape=tuple(int(x) for x in info["shape"]),
                path=p,
                offset=base + a,
                nbytes=b - a,
            )
            isz = pq.ST_ITEMSIZE.get(st.dtype)
            if isz is not None and math.prod(st.shape) * isz != st.nbytes:
                raise ValueError(f"{name}: byte extent {st.nbytes} != shape {st.shape} x {isz}")
            tensors[name] = st

    if expected_shards:
        missing = sorted(set(expected_shards) - set(tensors))
        if missing:
            raise ValueError(f"{len(missing)} indexed `mtp.*` tensors missing from shards, e.g. {missing[:3]}")
        for name, fname in expected_shards.items():
            if tensors[name].path.name != fname:
                raise ValueError(f"{name}: index says {fname}, found in {tensors[name].path.name}")
    elif not tensors:
        raise ValueError(f"no `{pq.MTP_PREFIX}*` tensors found under {root}")
    return tensors


def _read_hf_raw(st: pq.SrcTensor) -> bytes:
    with open(st.path, "rb") as f:
        return rq._read_exact(f, st.offset, st.nbytes)


def _hf_tensor_to_f32(st: pq.SrcTensor) -> np.ndarray:
    raw = _read_hf_raw(st)
    if st.dtype == "BF16":
        w = dt.bf16_u16_to_f32(np.frombuffer(raw, dtype="<u2")).reshape(st.shape)
    elif st.dtype == "F16":
        w = np.frombuffer(raw, dtype="<f2").astype(np.float32).reshape(st.shape)
    elif st.dtype == "F32":
        w = np.frombuffer(raw, dtype="<f4").astype(np.float32).reshape(st.shape)
    else:
        raise ValueError(f"{st.name}: unsupported dense safetensors dtype {st.dtype!r}")
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{st.name}: non-finite values in source HF tensor")
    return w


def _hf_expert_to_f32(hf_tensors: dict[str, pq.SrcTensor], w_name: str, shape_nk: tuple[int, int]) -> np.ndarray:
    st = hf_tensors.get(w_name)
    if st is None:
        raise KeyError(f"missing HF expert weight: {w_name}")
    if st.shape != shape_nk:
        raise ValueError(f"{w_name}: shape {st.shape} != expected {shape_nk}")
    if st.dtype != "F8_E4M3":
        return _hf_tensor_to_f32(st)

    s_name = w_name + "_scale_inv"
    sst = hf_tensors.get(s_name)
    if sst is None:
        raise KeyError(f"missing HF FP8 block scale: {s_name}")
    N, K = shape_nk
    exp_scale_shape = (N // rq.FP8_BLOCK, K // rq.FP8_BLOCK)
    if sst.dtype != "F32" or sst.shape != exp_scale_shape:
        raise ValueError(f"{s_name}: got {sst.dtype}{sst.shape}, expected F32{exp_scale_shape}")
    codes = np.frombuffer(_read_hf_raw(st), dtype=np.uint8).reshape(N, K)
    if rq._nan_e4m3(codes):
        raise ValueError(f"{w_name}: E4M3 NaN codes in HF expert weight")
    sinv = np.frombuffer(_read_hf_raw(sst), dtype="<f4").reshape(exp_scale_shape)
    w = rq.dequantize_fp8_block128(codes, sinv)
    if not np.all(np.isfinite(w)):
        raise ValueError(f"{w_name}: non-finite dequantized HF expert weight")
    return w


def _update_json_metadata(
    meta: dict[str, Any] | None,
    *,
    mtp_revision: str | None,
    weight_tier: int,
    header_dims: dict[str, Any],
) -> dict[str, Any]:
    out = dict(meta) if meta is not None else {"schema": pq.BUNDLE_SCHEMA_V2, "family": "qwen4"}
    if mtp_revision:
        src = dict(out.get("source") or {})
        src["mtp_revision"] = mtp_revision
        out["source"] = src
        mtp = dict(out.get("mtp") or {})
        mtp["revision"] = mtp_revision
        mtp["updated_by"] = TOOL
        out["mtp"] = mtp
    else:
        mtp = dict(out.get("mtp") or {})
        mtp["updated_by"] = TOOL
        out["mtp"] = mtp
    if "quant" in out and isinstance(out["quant"], dict):
        out["quant"]["weight_tier"] = int(weight_tier)
    _ = header_dims
    return out


def update_mtp_weights(
    input_path: str | os.PathLike[str],
    output_path: str | os.PathLike[str],
    hf_dir: str | os.PathLike[str],
    *,
    mtp_revision: str | None = None,
    calibrated: bool = True,
    refine: bool = False,
    chunk_bytes: int = rq.DEFAULT_CHUNK_BYTES,
    checksums: bool | None = None,
    fingerprint: bool | None = None,
    progress: bool = False,
) -> tuple[df.StatorHeader, dict[str, Any]]:
    """Create `output_path` from `input_path`, replacing every `mtp.*` tensor from `hf_dir`."""
    input_path, output_path = Path(input_path), Path(output_path)
    if chunk_bytes < 1:
        raise ValueError("chunk_bytes must be >= 1")
    if output_path.exists() and output_path.resolve() == input_path.resolve():
        raise ValueError("output_path must differ from input_path")

    xxh, b3 = pq._hash_modules(checksums, fingerprint)
    src_h = df.read_bundle_header(input_path)
    if src_h.format_version != df.FORMAT_VERSION_V2:
        raise ValueError(f"{input_path}: expected format v2, got v{src_h.format_version}")
    if src_h.model_family != df.ModelFamily.QWEN4:
        raise ValueError(f"{input_path}: expected Qwen4 bundle, got family={src_h.model_family}")

    src_descs = df.read_tensor_table(input_path, src_h)
    mtp_count = sum(1 for d in src_descs if d.name.startswith(pq.MTP_PREFIX))
    if mtp_count == 0:
        raise ValueError(f"{input_path}: bundle has no `{pq.MTP_PREFIX}*` tensors")

    hf_tensors = scan_hf_mtp_tensors(hf_dir)
    src_meta = df.read_json_meta(input_path, src_h)
    out_meta = _update_json_metadata(
        src_meta, mtp_revision=mtp_revision, weight_tier=src_h.weight_tier, header_dims=src_h.dims,
    )
    json_raw = json.dumps(out_meta, separators=(",", ":")).encode("utf-8")

    tensors: list[df.TensorInput] = []
    for d in src_descs:
        src_base = src_h.unwired_data_offset if (d.tensor_flags & df.TensorFlags.UNWIRED) else src_h.data_offset
        tensors.append(
            df.TensorInput(
                name=d.name,
                dtype=d.dtype,
                quant_kind=d.quant_kind,
                shape=tuple(d.shape),
                data=rq._Extent(d.byte_length, src_base + d.data_offset),
                aux=rq._Extent(d.aux_bytes, src_base + d.aux_offset) if d.aux_bytes else None,
                layout_flags=d.layout_flags,
                group_size=d.group_size,
                scalar_scale=d.scalar_scale,
                tensor_flags=d.tensor_flags,
                checksum_xxh64=d.checksum_xxh64,
            )
        )

    lay = pq.compute_layout(tensors, len(json_raw))
    # Keep `mtp.wired_offset` exact if layout shifted due to header JSON growth.
    mtp_wired_descs = [
        d for t, d in zip(tensors, lay.descs)
        if t.name.startswith(pq.MTP_PREFIX) and not (t.tensor_flags & df.TensorFlags.UNWIRED)
    ]
    if src_meta is not None and mtp_wired_descs:
        out_meta["mtp"]["wired_offset"] = min(d.data_offset for d in mtp_wired_descs)
        json_raw = json.dumps(out_meta, separators=(",", ":")).encode("utf-8")
        lay = pq.compute_layout(tensors, len(json_raw))

    non_mtp_extents = [
        max(len(t.data), len(t.aux) if t.aux else 0)
        for t in tensors
        if not t.name.startswith(pq.MTP_PREFIX)
    ]
    buf = memoryview(bytearray(max(1, min(chunk_bytes, max(non_mtp_extents, default=1)))))
    dummy_stats: dict[str, int] = {"copy_chunks": 0, "copied_bytes": 0, "max_chunk_bytes": 0}

    mtp_updated = 0
    mtp_changed = 0
    non_mtp_copied = 0
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = output_path.with_name(output_path.name + ".part")
    try:
        with open(input_path, "rb") as src, tmp.open("wb") as dst:
            dst.truncate(lay.total_file_bytes)
            for i, (src_d, t, d) in enumerate(zip(src_descs, tensors, lay.descs)):
                base = lay.unwired_data_offset if (t.tensor_flags & df.TensorFlags.UNWIRED) else lay.data_offset
                h = xxh.xxh64(seed=0) if xxh is not None else None

                if not t.name.startswith(pq.MTP_PREFIX):
                    rq._copy_extent(src, dst, t.data.src_offset, base + d.data_offset, len(t.data), buf, h, False, dummy_stats)
                    if t.aux:
                        rq._copy_extent(src, dst, t.aux.src_offset, base + d.aux_offset, len(t.aux), buf, None, False, dummy_stats)
                    d.checksum_xxh64 = h.intdigest() if h is not None else src_d.checksum_xxh64
                    if xxh is not None and src_d.checksum_xxh64 and d.checksum_xxh64 != src_d.checksum_xxh64:
                        raise AssertionError(f"non-MTP tensor {d.name} checksum changed unexpectedly")
                    non_mtp_copied += 1
                    continue

                # ---- MTP tensor replacement -----------------------------------------------------
                expert_parsed = rq.parse_nvfp4_expert_tensor_name(d.name)
                if expert_parsed is not None:
                    is_mtp, layer, proj = expert_parsed
                    assert is_mtp and d.quant_kind == df.QuantKind.NVFP4_G16 and len(d.shape) == 3
                    E, N, K = tuple(d.shape)
                    pk, sbe = N * (K // 2), N * (K // rq.NVFP4_GROUP)
                    tscales = np.empty(E, dtype=np.float32)
                    for e in range(E):
                        w = _hf_expert_to_f32(
                            hf_tensors, rq.source_expert_tensor_name(layer, e, proj, mtp=True), (N, K),
                        )
                        packed, sc, gs = rq.quantize_expert_nvfp4(w, calibrated=calibrated, refine=refine)
                        del w
                        pb = packed.tobytes()
                        dst.seek(base + d.data_offset + e * pk)
                        dst.write(pb)
                        if h is not None:
                            h.update(pb)
                        dst.seek(base + d.aux_offset + e * sbe)
                        dst.write(sc.tobytes())
                        tscales[e] = gs
                    sbytes = rq.nvfp4_block_scale_bytes(E, N, K)
                    toff = rq.nvfp4_tensor_scale_offset(E, N, K)
                    dst.seek(base + d.aux_offset + sbytes)
                    dst.write(b"\x00" * (toff - sbytes))
                    dst.write(tscales.astype("<f4").tobytes())
                    if E == 1:
                        d.scalar_scale = float(tscales[0])

                elif d.quant_kind == df.QuantKind.NVFP4_G16:
                    if len(d.shape) != 2:
                        raise ValueError(f"{d.name}: expected 2D shape for NVFP4_G16 dense tensor, got {d.shape}")
                    N, K = tuple(d.shape)
                    st = hf_tensors.get(d.name)
                    if st is None or st.shape != (N, K):
                        raise ValueError(f"{d.name}: missing or shape-mismatched HF tensor {st}")
                    w = _hf_tensor_to_f32(st)
                    packed, sc, gs = rq.quantize_dense_nvfp4(w, calibrated=calibrated, refine=True)
                    del w
                    pb = packed.tobytes()
                    aux_bytes = rq.pack_nvfp4_dense_aux(sc, gs)
                    assert len(pb) == d.byte_length and len(aux_bytes) == d.aux_bytes
                    dst.seek(base + d.data_offset)
                    dst.write(pb)
                    if h is not None:
                        h.update(pb)
                    dst.seek(base + d.aux_offset)
                    dst.write(aux_bytes)
                    d.scalar_scale = float(gs)

                elif d.quant_kind == df.QuantKind.FP8_PER_ROW:
                    if len(d.shape) != 2:
                        raise ValueError(f"{d.name}: expected 2D shape for FP8_PER_ROW tensor, got {d.shape}")
                    N, K = tuple(d.shape)
                    st = hf_tensors.get(d.name)
                    if st is None or st.shape != (N, K):
                        raise ValueError(f"{d.name}: missing or shape-mismatched HF tensor {st}")
                    w = _hf_tensor_to_f32(st)
                    q, scales = rq.quantize_dense_fp8_per_row(w)
                    del w
                    qb = q.tobytes()
                    sb = scales.astype("<f4").tobytes()
                    assert len(qb) == d.byte_length and len(sb) == d.aux_bytes
                    dst.seek(base + d.data_offset)
                    dst.write(qb)
                    if h is not None:
                        h.update(qb)
                    dst.seek(base + d.aux_offset)
                    dst.write(sb)

                elif d.quant_kind == df.QuantKind.FP8_BLOCK128:
                    st = hf_tensors.get(d.name)
                    sst = hf_tensors.get(d.name + "_scale_inv")
                    if st is None or sst is None:
                        raise KeyError(f"{d.name}: missing HF FP8 weight or weight_scale_inv")
                    N, K = tuple(d.shape)
                    if st.dtype != "F8_E4M3" or st.shape != (N, K):
                        raise ValueError(f"{d.name}: got {st.dtype}{st.shape}, expected F8_E4M3{(N, K)}")
                    exp_scale_shape = (N // rq.FP8_BLOCK, K // rq.FP8_BLOCK)
                    if sst.dtype != "F32" or sst.shape != exp_scale_shape:
                        raise ValueError(f"{d.name}_scale_inv: got {sst.dtype}{sst.shape}, expected F32{exp_scale_shape}")
                    raw_q = _read_hf_raw(st)
                    if rq._nan_e4m3(np.frombuffer(raw_q, dtype=np.uint8)):
                        raise ValueError(f"{d.name}: E4M3 NaN codes in HF weight")
                    raw_s = _read_hf_raw(sst)
                    assert len(raw_q) == d.byte_length and len(raw_s) == d.aux_bytes
                    dst.seek(base + d.data_offset)
                    dst.write(raw_q)
                    if h is not None:
                        h.update(raw_q)
                    dst.seek(base + d.aux_offset)
                    dst.write(raw_s)

                elif d.quant_kind == df.QuantKind.NONE:
                    st = hf_tensors.get(d.name)
                    if st is None:
                        raise KeyError(f"missing HF tensor: {d.name}")
                    exp_dtype = _DTYPE_TO_SAFETENSORS.get(d.dtype)
                    if exp_dtype is None or st.dtype != exp_dtype or st.shape != tuple(d.shape):
                        raise ValueError(
                            f"{d.name}: HF {st.dtype}{st.shape} != descriptor dtype={d.dtype} shape={d.shape}"
                        )
                    raw = _read_hf_raw(st)
                    assert len(raw) == d.byte_length and d.aux_bytes == 0
                    dst.seek(base + d.data_offset)
                    dst.write(raw)
                    if h is not None:
                        h.update(raw)

                else:
                    raise ValueError(f"{d.name}: unsupported quant_kind={d.quant_kind}")

                d.checksum_xxh64 = h.intdigest() if h is not None else 0
                mtp_updated += 1
                if xxh is not None and d.checksum_xxh64 != src_d.checksum_xxh64:
                    mtp_changed += 1
                if progress:
                    changed_tag = "changed" if d.checksum_xxh64 != src_d.checksum_xxh64 else "unchanged"
                    print(f"  [mtp {mtp_updated}/{mtp_count}] {d.name}: {changed_tag}", file=sys.stderr)

            table = b"".join(d.pack(df.FORMAT_VERSION_V2) for d in lay.descs)
            model_fp = b3.blake3(table + json_raw).digest() if b3 is not None else b"\x00" * 32
            header = df.StatorHeader(
                format_version=df.FORMAT_VERSION_V2,
                weight_tier=src_h.weight_tier,
                draft_tier=src_h.draft_tier,
                model_family=src_h.model_family,
                flags=src_h.flags,
                num_tensors=len(tensors),
                table_offset=lay.table_offset,
                table_bytes=lay.table_bytes,
                json_meta_offset=lay.json_meta_offset,
                json_meta_bytes=len(json_raw),
                data_offset=lay.data_offset,
                data_bytes=lay.data_bytes,
                total_file_bytes=lay.total_file_bytes,
                model_fp=model_fp,
                source_sha256=src_h.source_sha256,
                dims=src_h.dims,
                unwired_data_offset=lay.unwired_data_offset,
                unwired_data_bytes=lay.unwired_data_bytes,
                tokenizer_kind=src_h.tokenizer_kind,
                magic=src_h.magic,
            )
            dst.seek(0)
            dst.write(header.pack())
            dst.write(table)
            dst.write(json_raw)
        os.replace(tmp, output_path)
    finally:
        if tmp.exists():
            tmp.unlink()

    report = {
        "input": str(input_path),
        "output": str(output_path),
        "hf_dir": str(hf_dir),
        "mtp_revision": mtp_revision,
        "weight_tier": src_h.weight_tier,
        "non_mtp_copied": non_mtp_copied,
        "mtp_updated": mtp_updated,
        "mtp_checksum_changed": mtp_changed,
        "total_file_bytes": header.total_file_bytes,
        "model_fp": model_fp.hex(),
    }
    return header, report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Splice updated Hugging Face mtp.* weights into a Qwen4 .stator bundle")
    ap.add_argument("input", type=Path, help="existing Qwen4 v2 .stator/.dynamo bundle")
    ap.add_argument("--hf-dir", type=Path, required=True, help="HF directory containing MTP safetensors shards")
    ap.add_argument("-o", "--output", type=Path, required=True, help="output .stator bundle path")
    ap.add_argument("--mtp-revision", type=str, default=None, help="optional HF commit/revision tag recorded in json_meta")
    ap.add_argument("--calibrated", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--refine", action="store_true")
    ap.add_argument("--chunk-bytes", type=int, default=rq.DEFAULT_CHUNK_BYTES)
    ap.add_argument("--allow-missing-hashes", action="store_true")
    ap.add_argument("-q", "--quiet", action="store_true")
    args = ap.parse_args(argv)

    strict = None if args.allow_missing_hashes else True
    header, rep = update_mtp_weights(
        args.input,
        args.output,
        args.hf_dir,
        mtp_revision=args.mtp_revision,
        calibrated=args.calibrated,
        refine=args.refine,
        chunk_bytes=args.chunk_bytes,
        checksums=strict,
        fingerprint=strict,
        progress=not args.quiet,
    )
    print(
        f"wrote {args.output}: {header.total_file_bytes:,} B, non_mtp_copied={rep['non_mtp_copied']}, "
        f"mtp_updated={rep['mtp_updated']}, mtp_checksum_changed={rep['mtp_checksum_changed']}, "
        f"model_fp={rep['model_fp'][:16]}..."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
