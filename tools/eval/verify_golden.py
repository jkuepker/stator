"""Golden KL21 & top-1/top-5 accuracy gate evaluator for stator (Qwen4 first, Inkling2 goldens still supported).

Exact mathematical parity with:
  1. `intarsiaml/crates/intarsia-cli/src/cmd/accuracy.rs` (`RefRow::TopK` / `Full` 21-way KL + confident misses)
  2. `deepeval/src/localeval/accuracy.py` (HTTP `POST /v1/completions` top-K `prompt_logprobs` 21-way KL)

Gates (per `docs/plans/kernel-math-contracts.md` §6.2):
  - `g2` (Oracle W4A16 short/long): short <= 4.0e-3 (misses <= 1), long <= 6.0e-3 (misses <= 2), top-1 >= 97%
  - `g3` (vLLM W4A4 short/long/4k): short <= 1.05e-2 (<= 1), long <= 1.65e-2 (<= 2), 4k <= 1.40e-2 (<= 9)

Qwen4 goldens (`tools/eval/golden/qwen4/hf-{short,long}-top20.safetensors`, produced by
`tools/eval/qwen4_reference.py golden`) use the `g2` machinery; select them with `--family qwen4`.

The golden directory defaults to `tools/eval/golden` and is overridable via `--golden-dir` or the
`STATOR_GOLDEN_DIR` environment variable (legacy `DYNAMO_GOLDEN_DIR` is still honoured).
"""

from __future__ import annotations

import argparse
import json
import math
import mmap
import os
import struct
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tools.common.dtypes import bf16_u16_to_f32

CONFIDENT_MARGIN = 0.5
EPS = 1e-12
DEFAULT_GOLDEN_DIR = Path(
    os.environ.get("STATOR_GOLDEN_DIR") or os.environ.get("DYNAMO_GOLDEN_DIR") or Path(__file__).resolve().parent / "golden"
)


@dataclass(frozen=True)
class GateSpec:
    max_kl21: float
    max_confident_misses: int
    min_top1_pct: float | None = None


GATE_SPECS: dict[str, dict[str, GateSpec]] = {
    "g2": {
        "short": GateSpec(max_kl21=4.0e-3, max_confident_misses=1, min_top1_pct=97.0),
        "long": GateSpec(max_kl21=6.0e-3, max_confident_misses=2, min_top1_pct=97.0),
    },
    "g3": {
        "short": GateSpec(max_kl21=1.05e-2, max_confident_misses=1, min_top1_pct=None),
        "long": GateSpec(max_kl21=1.65e-2, max_confident_misses=2, min_top1_pct=None),
        "4k": GateSpec(max_kl21=1.40e-2, max_confident_misses=9, min_top1_pct=None),
    },
}

GATES: dict[str, dict[str, float]] = {
    gate_name: {tier_name: spec.max_kl21 for tier_name, spec in tiers.items()}
    for gate_name, tiers in GATE_SPECS.items()
}


@dataclass
class PosStat:
    top1: bool
    overlap: int
    n_top: int
    kl: float
    kl21: float
    tail_ref: float
    tail_ours: float
    nonfinite: bool
    confident: bool
    missing_tokens: int = 0


@dataclass
class PromptAgg:
    name: str
    n: int = 0
    top1: int = 0
    top5: int = 0
    top5_den: int = 0
    kl_sum: float = 0.0
    kl21_sum: float = 0.0
    kl21_max: float = 0.0
    tail_ref_sum: float = 0.0
    tail_ours_sum: float = 0.0
    tail_abs_sum: float = 0.0
    nonfinite: int = 0
    confident: int = 0
    confident_misses: int = 0
    missing_tokens: int = 0
    greedy_match_len: int = 0
    _greedy_broken: bool = False

    def push(self, stat: PosStat) -> None:
        self.n += 1
        if stat.top1:
            self.top1 += 1
            if not self._greedy_broken:
                self.greedy_match_len += 1
        else:
            self._greedy_broken = True
        self.top5 += stat.overlap
        self.top5_den += stat.n_top
        if math.isfinite(stat.kl):
            self.kl_sum += stat.kl
        if math.isfinite(stat.kl21):
            self.kl21_sum += stat.kl21
            self.kl21_max = max(self.kl21_max, stat.kl21)
        self.tail_ref_sum += stat.tail_ref
        self.tail_ours_sum += stat.tail_ours
        self.tail_abs_sum += abs(stat.tail_ours - stat.tail_ref)
        if stat.nonfinite:
            self.nonfinite += 1
        if stat.confident:
            self.confident += 1
            if not stat.top1:
                self.confident_misses += 1
        self.missing_tokens += stat.missing_tokens

    def merge(self, other: "PromptAgg") -> None:
        self.n += other.n
        self.top1 += other.top1
        self.top5 += other.top5
        self.top5_den += other.top5_den
        self.kl_sum += other.kl_sum
        self.kl21_sum += other.kl21_sum
        self.kl21_max = max(self.kl21_max, other.kl21_max)
        self.tail_ref_sum += other.tail_ref_sum
        self.tail_ours_sum += other.tail_ours_sum
        self.tail_abs_sum += other.tail_abs_sum
        self.nonfinite += other.nonfinite
        self.confident += other.confident
        self.confident_misses += other.confident_misses
        self.missing_tokens += other.missing_tokens

    def summary(self) -> dict[str, Any]:
        den = max(self.n, 1)
        return {
            "name": self.name,
            "n": self.n,
            "top1_pct": 100.0 * self.top1 / den,
            "top5_pct": 100.0 * self.top5 / max(self.top5_den, 1),
            "mean_kl": self.kl_sum / den,
            "mean_kl21": self.kl21_sum / den,
            "max_kl21": self.kl21_max,
            "mean_tail_ref": self.tail_ref_sum / den,
            "mean_tail_ours": self.tail_ours_sum / den,
            "mean_tail_abs": self.tail_abs_sum / den,
            "nonfinite": self.nonfinite,
            "confident": self.confident,
            "confident_misses": self.confident_misses,
            "missing_tokens": self.missing_tokens,
            "greedy_match_len": self.greedy_match_len,
        }


def _read_safetensors_raw(path: Path) -> tuple[dict[str, np.ndarray], dict[str, Any]]:
    """Read `.safetensors` tensors cleanly including BF16/F16/F32/I32 without PyTorch."""
    dtype_map = {
        "F32": np.dtype("<f4"),
        "F16": np.dtype("<f2"),
        "BF16": np.dtype("<u2"),
        "I32": np.dtype("<i4"),
        "U32": np.dtype("<u4"),
        "I64": np.dtype("<i8"),
        "U8": np.dtype("u1"),
    }
    tensors: dict[str, np.ndarray] = {}
    with path.open("rb") as f:
        with mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            hlen = struct.unpack_from("<Q", mm, 0)[0]
            hdr = json.loads(bytes(mm[8 : 8 + hlen]))
            base = 8 + hlen
            meta = hdr.get("__metadata__", {})
            for name, info in hdr.items():
                if name == "__metadata__":
                    continue
                st_dt = info["dtype"]
                np_dt = dtype_map[st_dt]
                a, b = info["data_offsets"]
                arr = np.frombuffer(mm, dtype=np_dt, count=(b - a) // np_dt.itemsize, offset=base + a)
                arr = np.array(arr.reshape(tuple(info["shape"])), copy=True)
                if st_dt == "BF16":
                    arr = bf16_u16_to_f32(arr)
                tensors[name] = arr
    return tensors, meta


def _kl_partition(p: np.ndarray, q: np.ndarray, p_tail: float, q_tail: float) -> float:
    kl = 0.0
    pos = p > 0.0
    if np.any(pos):
        kl += float(np.sum(p[pos] * (np.log(p[pos]) - np.log(np.maximum(q[pos], 1e-300)))))
    if p_tail > 0.0:
        kl += p_tail * (math.log(p_tail) - math.log(max(q_tail, 1e-300)))
    return max(0.0, kl)


def _is_confident(probs: np.ndarray) -> bool:
    if probs.size == 0:
        return False
    if probs.size == 1:
        return float(probs[0]) >= CONFIDENT_MARGIN
    top2 = np.partition(probs, -2)[-2:]
    return (float(top2[1]) - float(top2[0])) >= CONFIDENT_MARGIN


def compare_topk_to_full_logits(ref_ids: np.ndarray, ref_lps: np.ndarray, ours_logits: np.ndarray) -> PosStat:
    """Exact match to `accuracy.rs::compare_pos` `RefRow::TopK` vs full `[V]` float logits."""
    valid_mask = ref_ids >= 0
    if not np.any(valid_mask):
        raise ValueError("Golden top-k row has zero valid entries")
    v_ids = ref_ids[valid_mask].astype(np.int64)
    v_lps = ref_lps[valid_mask].astype(np.float64)
    if np.any(np.isnan(v_lps)):
        raise ValueError("Golden top-k row contains NaN")
    if int(np.max(v_ids)) >= ours_logits.shape[0]:
        raise ValueError(f"Golden id {int(np.max(v_ids))} >= vocab {ours_logits.shape[0]}")

    order = np.lexsort((v_ids, -v_lps))
    rt = v_ids[order[:5]]
    ref_top = int(v_ids[order[0]])
    p_full = np.exp(v_lps)
    confident = _is_confident(p_full)

    ours_f64 = ours_logits.astype(np.float64, copy=False)
    if not np.all(np.isfinite(ours_f64)):
        return PosStat(False, 0, int(rt.size), math.inf, math.inf, 0.0, 0.0, True, confident)

    # Support-renormalized KL
    lr_all = float(np.max(v_lps) + np.log(np.sum(np.exp(v_lps - np.max(v_lps)))))
    lo = ours_f64[v_ids]
    lo_m = float(np.max(lo))
    lo_all = float(lo_m + np.log(np.sum(np.exp(lo - lo_m))))
    lp_ren = v_lps - lr_all
    kl = max(0.0, float(np.sum(np.exp(lp_ren) * (lp_ren - (lo - lo_all)))))

    # 21-way KL over full vocabulary softmax
    ps = float(np.sum(p_full))
    if ps > 1.0:
        p_full = p_full / ps
    p_tail = max(0.0, 1.0 - float(np.sum(p_full)))

    om = float(np.max(ours_f64))
    l_all = float(om + np.log(np.sum(np.exp(ours_f64 - om))))
    q_support = np.exp(ours_f64[v_ids] - l_all)
    # Sum tail directly in numerically clean way without overlap mask bugs on duplicate/unsorted ids.
    mask = np.ones(ours_f64.shape[0], dtype=bool)
    mask[v_ids] = False
    q_tail = float(np.sum(np.exp(ours_f64[mask] - l_all)))
    kl21 = _kl_partition(p_full, q_support, p_tail, q_tail)

    k5 = min(5, ours_f64.shape[0])
    cand5 = np.argpartition(ours_f64, -k5)[-k5:]
    ot = cand5[np.lexsort((cand5, -ours_f64[cand5]))]
    top1 = int(ot[0]) == ref_top
    overlap = int(np.sum(np.isin(ot, rt)))
    return PosStat(top1, overlap, int(rt.size), kl, kl21, p_tail, q_tail, False, confident)


def compare_topk_to_topk_dict(
    ref_ids: np.ndarray,
    ref_lps: np.ndarray,
    eng_entries: dict[int, float],
    top_k: int = 20,
) -> PosStat:
    """Exact match to `localeval/accuracy.py::row_kl` for sparse top-K `prompt_logprobs` dicts."""
    valid_mask = ref_ids >= 0
    if not np.any(valid_mask):
        raise ValueError("Golden top-k row has zero valid entries")
    v_ids = ref_ids[valid_mask].astype(np.int64)
    v_lps = ref_lps[valid_mask].astype(np.float64)
    if np.any(np.isnan(v_lps)):
        raise ValueError("Golden top-k row contains NaN")

    order = np.lexsort((v_ids, -v_lps))
    v_ids = v_ids[order[:top_k]]
    v_lps = v_lps[order[:top_k]]
    rt = v_ids[:5]
    ref_top = int(v_ids[0])
    p_raw = np.exp(v_lps)
    confident = _is_confident(p_raw)

    if not eng_entries or not all(math.isfinite(v) for v in eng_entries.values()):
        return PosStat(False, 0, int(rt.size), math.inf, math.inf, 0.0, 0.0, True, confident)

    eng_sorted = sorted(eng_entries.items(), key=lambda t: (-t[1], t[0]))
    eng_probs = {int(tid): math.exp(lp) for tid, lp in eng_sorted}
    eng_top = eng_sorted[:top_k]
    t_k = math.exp(eng_top[-1][1]) if eng_top else 0.0
    unaccounted = max(1.0 - sum(eng_probs.values()), 0.0)
    missing = [int(t) for t in v_ids if int(t) not in eng_probs]
    share = min(t_k, unaccounted / (len(missing) + 1))

    q_list = [eng_probs[int(t)] if int(t) in eng_probs else share for t in v_ids]
    q_tail = 1.0 - sum(q_list)
    p_tail = 1.0 - float(np.sum(p_raw))

    p_vec = np.maximum(np.array([*p_raw.tolist(), p_tail], dtype=np.float64), EPS)
    q_vec = np.maximum(np.array([*q_list, q_tail], dtype=np.float64), EPS)
    p_vec /= float(np.sum(p_vec))
    q_vec /= float(np.sum(q_vec))
    kl21 = max(0.0, float(np.sum(p_vec * np.log(p_vec / q_vec))))

    ot = np.array([int(t) for t, _ in eng_sorted[:5]], dtype=np.int64)
    top1 = ot.size > 0 and int(ot[0]) == ref_top
    overlap = int(np.sum(np.isin(ot, rt))) if ot.size else 0
    return PosStat(
        top1=top1,
        overlap=overlap,
        n_top=int(rt.size),
        kl=kl21,
        kl21=kl21,
        tail_ref=max(0.0, p_tail),
        tail_ours=max(0.0, q_tail),
        nonfinite=False,
        confident=confident,
        missing_tokens=len(missing),
    )


def infer_tier_from_path(golden_path: Path) -> str:
    low = golden_path.name.lower()
    if "4k" in low:
        return "4k"
    if "long" in low:
        return "long"
    return "short"


def resolve_golden_path(
    golden: Path | None,
    prompt_set: str | None,
    golden_dir: Path,
    gate: str = "g2",
    family: str = "inkling2",
) -> Path:
    """Locate a golden `*-top20.safetensors`.

    `family="qwen4"` looks for `hf-{short,long}-top20.safetensors` (under `golden_dir/qwen4/` or `golden_dir/`);
    `family="inkling2"` keeps the legacy oracle (`g2`) / vLLM (`g3`) names.
    """
    if golden is not None:
        return golden
    pset = "short" if prompt_set is None else prompt_set
    if family == "qwen4":
        if pset not in ("short", "long"):
            raise FileNotFoundError(f"Qwen4 goldens only cover 'short' and 'long' (no fixture for {pset!r}); pass --golden")
        candidates = [
            golden_dir / "qwen4" / f"hf-{pset}-top20.safetensors",
            golden_dir / f"hf-{pset}-top20.safetensors",
        ]
    elif gate == "g2":
        if pset == "short":
            candidates = [
                golden_dir / "oracle" / "inkling2-mini-oracle-w4a16-short-top20.safetensors",
                golden_dir / "inkling2-mini-oracle-w4a16-short-top20.safetensors",
            ]
        elif pset == "long":
            candidates = [
                golden_dir / "oracle" / "inkling2-mini-oracle-w4a16-long-top20.safetensors",
                golden_dir / "inkling2-mini-oracle-w4a16-long-top20.safetensors",
            ]
        else:
            raise FileNotFoundError(
                f"Gate 'g2' oracle goldens only cover 'short' and 'long' (no oracle fixture for {pset!r}); "
                "use --gate g3 (vLLM W4A4) or pass --golden explicitly"
            )
    else:
        if pset == "short":
            candidates = [
                golden_dir / "inkling2-mini-vllm-short-top20.safetensors",
                golden_dir / "inkling-2-mini-vllm-top20.safetensors",
            ]
        elif pset == "long":
            candidates = [
                golden_dir / "inkling2-mini-vllm-long-top20.safetensors",
                golden_dir / "inkling-2-mini-vllm-long-top20.safetensors",
            ]
        elif pset == "4k":
            candidates = [
                golden_dir / "inkling2-mini-vllm-4k-top20.safetensors",
                golden_dir / "inkling-2-mini-vllm-4k-top20.safetensors",
            ]
        else:
            raise ValueError(f"Unknown prompt_set={pset!r}")

    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not locate {gate!r} golden safetensors for {pset!r} under {golden_dir} (checked {candidates})"
    )


def fetch_http_prompt_logprobs(url: str, model: str, ids: list[int], top_k: int = 20, timeout_s: float = 300.0) -> list[dict[int, float] | None]:
    endpoint = url.rstrip("/") + "/completions"
    payload = json.dumps(
        {
            "model": model,
            "prompt": ids,
            "max_tokens": 1,
            "temperature": 0.0,
            "prompt_logprobs": top_k,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        endpoint,
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        body = json.loads(resp.read().decode("utf-8"))
    choice = (body.get("choices") or [{}])[0]
    raw = choice.get("prompt_logprobs", body.get("prompt_logprobs"))
    if not isinstance(raw, list) or len(raw) != len(ids):
        raise RuntimeError(f"Unexpected prompt_logprobs response shape for len(ids)={len(ids)}")
    out: list[dict[int, float] | None] = []
    for row in raw:
        if not row:
            out.append(None)
            continue
        parsed: dict[int, float] = {}
        for k_str, val in row.items():
            lp = val.get("logprob") if isinstance(val, dict) else val
            if lp is not None:
                parsed[int(k_str)] = float(lp)
        out.append(parsed or None)
    return out


def evaluate_offline_dump(golden_path: Path, dump_path: Path) -> tuple[PromptAgg, list[PromptAgg]]:
    """Score offline logits or top-K safetensors/JSON dump produced by `stator-bench`."""
    ref_t, ref_meta = _read_safetensors_raw(golden_path)
    meta_prompts = json.loads(ref_meta.get("prompts", "[]"))
    n_prompts = sum(1 for k in ref_t if k.startswith("ids_"))

    if dump_path.suffix == ".json":
        dump_json = json.loads(dump_path.read_text())
        dump_t = {}
    else:
        dump_json = None
        dump_t, _ = _read_safetensors_raw(dump_path)

    total = PromptAgg(name="ALL")
    per_prompt: list[PromptAgg] = []

    for i in range(n_prompts):
        pname = meta_prompts[i]["name"] if i < len(meta_prompts) and "name" in meta_prompts[i] else f"prompt_{i}"
        ref_ids = ref_t[f"topk_ids_{i}"]
        ref_lps = ref_t[f"topk_logprobs_{i}"]
        t_rows = ref_ids.shape[0]
        agg = PromptAgg(name=pname)

        if dump_json is not None:
            rows = dump_json["prompts"][i]["rows"]
            # `row_offset=1` matches `PromptLogprobsResult` where rows[j] predicts ids[j] (`golden row j-1`).
            row_offset = int(dump_json["prompts"][i].get("row_offset", 0))
            for r_idx in range(row_offset, min(len(rows), t_rows + row_offset)):
                g_idx = r_idx - row_offset
                entry = rows[r_idx]
                if entry is None:
                    continue
                eng_map = {int(k): float(v) for k, v in entry.items()} if isinstance(entry, dict) else {
                    int(x["token_id"]): float(x["logprob"]) for x in entry
                }
                agg.push(compare_topk_to_topk_dict(ref_ids[g_idx], ref_lps[g_idx], eng_map))
        elif f"logits_{i}" in dump_t:
            ours_logits = dump_t[f"logits_{i}"]
            for t in range(min(t_rows, ours_logits.shape[0])):
                agg.push(compare_topk_to_full_logits(ref_ids[t], ref_lps[t], ours_logits[t]))
        elif f"topk_ids_{i}" in dump_t and f"topk_logprobs_{i}" in dump_t:
            o_ids = dump_t[f"topk_ids_{i}"]
            o_lps = dump_t[f"topk_logprobs_{i}"]
            for t in range(min(t_rows, o_ids.shape[0])):
                valid = o_ids[t] >= 0
                eng_map = {int(k): float(v) for k, v in zip(o_ids[t][valid], o_lps[t][valid])}
                agg.push(compare_topk_to_topk_dict(ref_ids[t], ref_lps[t], eng_map))
        else:
            raise KeyError(f"Dump {dump_path} missing logits_{i} / topk_ids_{i}")

        per_prompt.append(agg)
        total.merge(agg)

    return total, per_prompt


def evaluate_http_server(golden_path: Path, url: str, model: str, top_k: int = 20) -> tuple[PromptAgg, list[PromptAgg]]:
    """Evaluate a live `stator-serve` endpoint via `POST /v1/completions` (`prompt_logprobs=K`)."""
    ref_t, ref_meta = _read_safetensors_raw(golden_path)
    meta_prompts = json.loads(ref_meta.get("prompts", "[]"))
    n_prompts = sum(1 for k in ref_t if k.startswith("ids_"))

    total = PromptAgg(name="ALL")
    per_prompt: list[PromptAgg] = []

    for i in range(n_prompts):
        pname = meta_prompts[i]["name"] if i < len(meta_prompts) and "name" in meta_prompts[i] else f"prompt_{i}"
        ids = ref_t[f"ids_{i}"].astype(np.int64).tolist()
        ref_ids = ref_t[f"topk_ids_{i}"]
        ref_lps = ref_t[f"topk_logprobs_{i}"]
        rows = fetch_http_prompt_logprobs(url, model, ids, top_k=top_k)

        agg = PromptAgg(name=pname)
        # `rows[j]` for j >= 1 predicts `ids[j]` given `ids[:j]` -> matches golden row `j - 1`.
        for j in range(1, min(len(ids), ref_ids.shape[0] + 1)):
            if rows[j] is None:
                continue
            agg.push(compare_topk_to_topk_dict(ref_ids[j - 1], ref_lps[j - 1], rows[j], top_k=top_k))
        per_prompt.append(agg)
        total.merge(agg)

    return total, per_prompt


def check_gate(
    summary: dict[str, Any],
    gate: str,
    tier: str,
    max_kl_override: float | None = None,
    min_top1: float | None = None,
    max_confident_misses: int | None = None,
) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if summary["n"] == 0:
        return False, ["zero aligned rows evaluated"]
    if summary["nonfinite"] > 0:
        reasons.append(f"nonfinite={summary['nonfinite']} > 0")

    spec = GATE_SPECS[gate].get(tier) if gate != "none" else None
    if gate != "none" and spec is None and max_kl_override is None:
        raise ValueError(f"Gate {gate!r} has no default specification for tier {tier!r}")

    eff_max_kl = max_kl_override if max_kl_override is not None else (spec.max_kl21 if spec is not None else None)
    eff_min_top1 = min_top1 if min_top1 is not None else (spec.min_top1_pct if spec is not None else None)
    eff_max_conf = (
        max_confident_misses
        if max_confident_misses is not None
        else (spec.max_confident_misses if spec is not None else None)
    )

    if eff_max_kl is not None and summary["mean_kl21"] > eff_max_kl:
        reasons.append(f"mean_kl21={summary['mean_kl21']:.6g} > {eff_max_kl:.6g} ({gate}/{tier})")
    if eff_min_top1 is not None and summary["top1_pct"] < eff_min_top1:
        reasons.append(f"top1_pct={summary['top1_pct']:.2f}% < {eff_min_top1:.2f}% ({gate}/{tier})")
    if eff_max_conf is not None and summary["confident_misses"] > eff_max_conf:
        reasons.append(f"confident_misses={summary['confident_misses']} > {eff_max_conf} ({gate}/{tier})")
    return len(reasons) == 0, reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Verify stator-serve or offline logit dumps against KL21 goldens")
    parser.add_argument("--family", choices=("qwen4", "inkling2"), default="qwen4",
                        help="Golden family (selects default golden file names and HTTP model id)")
    parser.add_argument("--golden", type=Path, default=None, help="Explicit path to golden `*-top20.safetensors`")
    parser.add_argument("--prompt-set", choices=("short", "long", "4k"), default="short", help="Golden prompt set")
    parser.add_argument("--golden-dir", type=Path, default=DEFAULT_GOLDEN_DIR,
                        help="Golden directory (default: $STATOR_GOLDEN_DIR or tools/eval/golden)")
    parser.add_argument("--url", type=str, default=None, help="Live OpenAI API base URL, e.g. http://127.0.0.1:8080/v1")
    parser.add_argument("--model", type=str, default=None,
                        help="Model id for HTTP calls (default: per --family)")
    parser.add_argument("--dump", type=Path, default=None, help="Offline safetensors/JSON logit dump from stator-bench")
    parser.add_argument("--gate", choices=("g2", "g3", "none"), default="g2", help="Accuracy gate tier")
    parser.add_argument("--max-kl", type=float, default=None, help="Override mean KL21 threshold")
    parser.add_argument("--min-top1", type=float, default=None, help="Optional minimum top-1%% threshold")
    parser.add_argument("--max-confident-misses", type=int, default=None, help="Optional confident miss ceiling")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON metrics")
    args = parser.parse_args(argv)

    if bool(args.url) == bool(args.dump):
        parser.error("Specify exactly one of --url or --dump")

    model = args.model or ("Qwen/Qwen4-35B-A3B-FP8" if args.family == "qwen4" else "thinkingmachines/Inkling-2-Mini")
    golden_path = resolve_golden_path(args.golden, args.prompt_set, args.golden_dir, gate=args.gate, family=args.family)
    tier = infer_tier_from_path(golden_path) if args.golden is not None else args.prompt_set

    if args.url:
        total, per_prompt = evaluate_http_server(golden_path, args.url, model)
    else:
        total, per_prompt = evaluate_offline_dump(golden_path, args.dump)

    overall = total.summary()
    passed, reasons = check_gate(
        overall,
        gate=args.gate,
        tier=tier,
        max_kl_override=args.max_kl,
        min_top1=args.min_top1,
        max_confident_misses=args.max_confident_misses,
    )

    print(f"Golden: {golden_path} (tier={tier}, gate={args.gate})")
    for p in per_prompt:
        s = p.summary()
        print(
            f"  {s['name']:18s} n={s['n']:5d} kl21={s['mean_kl21']:.6f} "
            f"max_kl21={s['max_kl21']:.6f} top1={s['top1_pct']:6.2f}% top5={s['top5_pct']:6.2f}% "
            f"conf_miss={s['confident_misses']:2d}/{s['confident']:<4d} greedy_run={s['greedy_match_len']}"
        )
    print(
        f"OVERALL n={overall['n']} mean_kl21={overall['mean_kl21']:.6f} top1={overall['top1_pct']:.2f}% "
        f"top5={overall['top5_pct']:.2f}% conf_miss={overall['confident_misses']}/{overall['confident']} "
        f"nonfinite={overall['nonfinite']} -> {'PASS' if passed else 'FAIL'}"
    )
    if not passed:
        for r in reasons:
            print(f"  FAIL REASON: {r}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "golden": str(golden_path),
                    "tier": tier,
                    "gate": args.gate,
                    "passed": passed,
                    "reasons": reasons,
                    "overall": overall,
                    "prompts": [p.summary() for p in per_prompt],
                },
                indent=2,
            )
        )
    return 0 if passed else 3


if __name__ == "__main__":
    raise SystemExit(main())
