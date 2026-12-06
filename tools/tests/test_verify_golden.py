"""`tools/eval/verify_golden.py`: KL21 / top-k metrics, gates, golden resolution (Qwen4 + legacy Inkling2 names).

Needs numpy + safetensors (the dump fixtures are written with `safetensors.numpy.save_file`); skipped otherwise.
Tests that need the binary `hf-{short,long}-top20.safetensors` Qwen4 goldens skip when those files are absent.
"""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")
save_file = pytest.importorskip("safetensors.numpy").save_file

from tools.eval.verify_golden import (  # noqa: E402
    DEFAULT_GOLDEN_DIR,
    GATE_SPECS,
    PromptAgg,
    check_gate,
    compare_topk_to_full_logits,
    compare_topk_to_topk_dict,
    evaluate_offline_dump,
    infer_tier_from_path,
    resolve_golden_path,
)

try:  # hypothesis is optional: seeded loops below always run
    from hypothesis import given, settings
    from hypothesis import strategies as st

    HAS_HYPOTHESIS = True
except ImportError:  # pragma: no cover - depends on the environment
    HAS_HYPOTHESIS = False

QWEN4_GOLDEN_DIR = Path(__file__).resolve().parents[1] / "eval" / "golden" / "qwen4"


def _exact_topk(logits: np.ndarray, k: int = 20) -> tuple[np.ndarray, np.ndarray]:
    m = float(np.max(logits))
    lse = m + np.log(np.sum(np.exp(logits.astype(np.float64) - m)))
    log_probs = logits.astype(np.float64) - lse
    ids = np.argsort(-log_probs, kind="stable")[:k].astype(np.int32)
    return ids, log_probs[ids].astype(np.float32)


class TestVerifyGolden(unittest.TestCase):
    def test_kl21_exact_and_perturbed_full_logits(self) -> None:
        # True vocab logits over V=64, take exact top-20 reference logprobs.
        rng = np.random.default_rng(7)
        true_logits = rng.normal(0.0, 1.5, size=(64,)).astype(np.float32)
        true_logits[11] = 10.0  # strong confident winner (p1 - p2 >= 0.5)
        m = float(np.max(true_logits))
        lse = m + np.log(np.sum(np.exp(true_logits - m)))
        log_probs = true_logits - lse
        top20 = np.argsort(-log_probs)[:20].astype(np.int32)
        top20_lps = log_probs[top20].astype(np.float32)

        exact = compare_topk_to_full_logits(top20, top20_lps, true_logits)
        self.assertTrue(exact.top1)
        self.assertEqual(exact.overlap, 5)
        self.assertLess(exact.kl21, 1e-10)
        self.assertLess(exact.kl, 1e-10)
        self.assertTrue(exact.confident)
        self.assertFalse(exact.nonfinite)

        noisy_logits = true_logits + rng.normal(0.0, 0.02, size=(64,)).astype(np.float32)
        noisy = compare_topk_to_full_logits(top20, top20_lps, noisy_logits)
        self.assertTrue(noisy.top1)
        self.assertGreater(noisy.kl21, 0.0)
        self.assertLess(noisy.kl21, 1e-3)

        bad_logits = true_logits.copy()
        bad_logits[5] = np.nan
        bad = compare_topk_to_full_logits(top20, top20_lps, bad_logits)
        self.assertTrue(bad.nonfinite)
        self.assertEqual(bad.kl21, float("inf"))

    def test_topk_sparse_dict_missing_token_floor_and_gates(self) -> None:
        probs = np.linspace(0.5, 0.005, 20)
        probs /= np.sum(probs) * 1.02  # leave ~2% tail
        ref_ids = np.arange(20, dtype=np.int32)
        ref_lps = np.log(probs).astype(np.float32)

        exact_dict = {int(i): float(lp) for i, lp in zip(ref_ids, ref_lps)}
        st_exact = compare_topk_to_topk_dict(ref_ids, ref_lps, exact_dict)
        self.assertTrue(st_exact.top1)
        self.assertLess(st_exact.kl21, 1e-10)
        self.assertEqual(st_exact.missing_tokens, 0)

        # Drop rank-19 token cleanly and verify bounded tail allocation
        partial_dict = {int(i): float(lp) for i, lp in zip(ref_ids[:-1], ref_lps[:-1])}
        st_miss = compare_topk_to_topk_dict(ref_ids, ref_lps, partial_dict)
        self.assertEqual(st_miss.missing_tokens, 1)
        self.assertTrue(st_miss.top1)

        ok_g2, _ = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.003, "top1_pct": 99.0, "confident_misses": 1},
            gate="g2",
            tier="short",
        )
        self.assertTrue(ok_g2)
        fail_g2_kl, reasons_kl = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.005, "top1_pct": 98.0, "confident_misses": 0},
            gate="g2",
            tier="short",
        )
        self.assertFalse(fail_g2_kl)
        self.assertIn("g2/short", reasons_kl[0])

        # Enforce default G2 confident-miss & min-top1 limits and G3 4k=1.40e-2 ceiling.
        fail_g2_miss, reasons_miss = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.002, "top1_pct": 99.0, "confident_misses": 2},
            gate="g2",
            tier="short",
        )
        self.assertFalse(fail_g2_miss)
        self.assertIn("confident_misses=2 > 1", reasons_miss[0])

        fail_g2_top1, reasons_top1 = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.002, "top1_pct": 96.5, "confident_misses": 0},
            gate="g2",
            tier="short",
        )
        self.assertFalse(fail_g2_top1)
        self.assertIn("96.50% < 97.00%", reasons_top1[0])

        fail_g3_4k, reasons_4k = check_gate(
            {"n": 100, "nonfinite": 0, "mean_kl21": 0.015, "top1_pct": 95.0, "confident_misses": 5},
            gate="g3",
            tier="4k",
        )
        self.assertFalse(fail_g3_4k)
        self.assertIn("0.015 > 0.014 (g3/4k)", reasons_4k[0])

        # Verify resolve_golden_path never falls back silently to short when long/4k is absent.
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "inkling2-mini-vllm-short-top20.safetensors").write_bytes(b"stub")
            with self.assertRaises(FileNotFoundError):
                resolve_golden_path(None, "long", tdp, gate="g3")
            # g2 has no 4k tier at all, regardless of what exists on disk
            with self.assertRaises(FileNotFoundError):
                resolve_golden_path(None, "4k", tdp, gate="g2")

    def test_offline_dump_evaluation_full_and_json_prompt_logprobs(self) -> None:
        rng = np.random.default_rng(11)
        t_rows, vocab = 6, 32
        logits = rng.normal(0.0, 1.5, size=(t_rows, vocab)).astype(np.float32)
        lse = np.log(np.sum(np.exp(logits - np.max(logits, axis=1, keepdims=True)), axis=1, keepdims=True)) + np.max(logits, axis=1, keepdims=True)
        lps = logits - lse
        t_ids = np.argsort(-lps, axis=1)[:, :20].astype(np.int32)
        t_lps = np.take_along_axis(lps, t_ids, axis=1).astype(np.float32)

        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            golden_p = tdp / "hf-short-top20.safetensors"
            save_file(
                {"ids_0": np.arange(t_rows, dtype=np.int32), "topk_ids_0": t_ids, "topk_logprobs_0": t_lps},
                golden_p,
                metadata={"prompts": json.dumps([{"name": "unit_0"}])},
            )
            dump_st = tdp / "dump.safetensors"
            save_file({"logits_0": logits}, dump_st)
            tot, prompts = evaluate_offline_dump(golden_p, dump_st)
            self.assertEqual(tot.n, t_rows)
            self.assertLess(tot.summary()["mean_kl21"], 1e-12)
            self.assertEqual(prompts[0].greedy_match_len, t_rows)

            # JSON row_offset=1 format matching PromptLogprobsResult
            json_p = tdp / "dump.json"
            json_rows = [None] + [{str(int(k)): float(v) for k, v in zip(t_ids[r], t_lps[r])} for r in range(t_rows - 1)]
            json_p.write_text(json.dumps({"prompts": [{"row_offset": 1, "rows": json_rows}]}))
            tot_j, _ = evaluate_offline_dump(golden_p, json_p)
            self.assertEqual(tot_j.n, t_rows - 1)
            self.assertLess(tot_j.summary()["mean_kl21"], 1e-10)

    def test_resolve_golden_path_qwen4_family(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            tdp = Path(td)
            (tdp / "qwen4").mkdir()
            short = tdp / "qwen4" / "hf-short-top20.safetensors"
            short.write_bytes(b"stub")
            self.assertEqual(resolve_golden_path(None, "short", tdp, family="qwen4"), short)
            self.assertEqual(resolve_golden_path(None, None, tdp, family="qwen4"), short)  # default prompt set
            with self.assertRaises(FileNotFoundError):  # never silently falls back to short
                resolve_golden_path(None, "long", tdp, family="qwen4")
            with self.assertRaises(FileNotFoundError):
                resolve_golden_path(None, "4k", tdp, family="qwen4")
            flat = tdp / "hf-long-top20.safetensors"
            flat.write_bytes(b"stub")
            self.assertEqual(resolve_golden_path(None, "long", tdp, family="qwen4"), flat)
            explicit = tdp / "elsewhere.safetensors"
            self.assertEqual(resolve_golden_path(explicit, "long", tdp, family="qwen4"), explicit)
        self.assertEqual(infer_tier_from_path(Path("x/hf-long-top20.safetensors")), "long")
        self.assertEqual(infer_tier_from_path(Path("x/hf-short-top20.safetensors")), "short")
        self.assertEqual(infer_tier_from_path(Path("x/foo-4k-top20.safetensors")), "4k")

    def test_prompt_agg_merge_and_greedy_run(self) -> None:
        a, b = PromptAgg(name="a"), PromptAgg(name="b")
        logits = np.random.default_rng(3).normal(0.0, 1.5, size=(64,)).astype(np.float32)
        ids, lps = _exact_topk(logits)
        exact = compare_topk_to_full_logits(ids, lps, logits)
        self.assertTrue(exact.top1)
        for _ in range(3):
            a.push(exact)
        b.push(exact)
        a.merge(b)
        self.assertEqual(a.n, 4)
        s = a.summary()
        self.assertEqual(s["n"], 4)
        self.assertEqual(s["greedy_match_len"], 3)  # merge does not extend the greedy run
        self.assertIn("g2", GATE_SPECS)

    def test_qwen4_goldens_schema_if_present(self) -> None:
        """Binary `hf-*-top20.safetensors` goldens are optional in this repo checkout (skip when absent)."""
        found = [QWEN4_GOLDEN_DIR / f"hf-{ps}-top20.safetensors" for ps in ("short", "long")]
        found = [p for p in found if p.exists()]
        if not found:
            self.skipTest("Qwen4 binary goldens (hf-{short,long}-top20.safetensors) not present")
        from tools.eval.verify_golden import _read_safetensors_raw

        for p in found:
            tensors, meta = _read_safetensors_raw(p)
            n_prompts = sum(1 for k in tensors if k.startswith("ids_"))
            self.assertGreater(n_prompts, 0)
            self.assertEqual(len(json.loads(meta["prompts"])), n_prompts)
            for i in range(n_prompts):
                ids, tid, tlp = tensors[f"ids_{i}"], tensors[f"topk_ids_{i}"], tensors[f"topk_logprobs_{i}"]
                self.assertEqual(tid.shape, tlp.shape)
                self.assertEqual(tid.shape[0], ids.shape[0])
                self.assertEqual(tid.shape[1], 20)
                self.assertTrue(np.all(np.diff(tlp, axis=1) <= 0))  # logprob-descending rows
            # a golden scored against itself as an offline top-k dump is exact
            tot, _ = evaluate_offline_dump(p, p)
            self.assertLess(tot.summary()["mean_kl21"], 1e-9)
            self.assertEqual(tot.summary()["top1_pct"], 100.0)

    def test_committed_self_noise_report_if_present(self) -> None:
        p = QWEN4_GOLDEN_DIR / "hf-short-self-noise.json"
        if not p.exists():
            self.skipTest("hf-short-self-noise.json not present")
        rep = json.loads(p.read_text())
        noise = rep["self_noise_kl21"]
        self.assertEqual(noise, rep["overall"]["mean_kl21"])
        self.assertEqual(sum(pp["n"] for pp in rep["prompts"]), rep["overall"]["n"])
        for tier, v in rep["rebaselined_g2"].items():
            self.assertGreaterEqual(v, 2.0 * noise)  # max(stated, 2 x noise)
            self.assertGreaterEqual(v, {"short": 4.0e-3, "long": 6.0e-3, "32k": 8.0e-3, "256k": 1.0e-2}[tier])

    def test_default_golden_dir_is_configurable(self) -> None:
        # DEFAULT_GOLDEN_DIR is `$STATOR_GOLDEN_DIR` / legacy `$DYNAMO_GOLDEN_DIR` / `tools/eval/golden`
        self.assertIsInstance(DEFAULT_GOLDEN_DIR, Path)


# ---------------------------------------------------------------------------
# Seeded property tests: an exact top-20 reference of random logits scores ~0 KL; noise only increases it
# ---------------------------------------------------------------------------
def _check_exact_reference_scores_zero(seed: int) -> None:
    rng = np.random.default_rng(seed)
    vocab = int(rng.integers(48, 129))
    logits = rng.normal(0.0, 1.5, size=(vocab,)).astype(np.float32)
    ids, lps = _exact_topk(logits)
    exact = compare_topk_to_full_logits(ids, lps, logits)
    assert exact.top1 and exact.overlap == 5 and not exact.nonfinite
    assert exact.kl21 < 1e-9 and exact.kl < 1e-9
    assert 0.0 <= exact.tail_ref < 1.0 and abs(exact.tail_ref - exact.tail_ours) < 1e-6
    # same reference through the sparse top-K dict path (HTTP `prompt_logprobs`)
    sparse = compare_topk_to_topk_dict(ids, lps, {int(i): float(lp) for i, lp in zip(ids, lps)})
    assert sparse.top1 and sparse.kl21 < 1e-9 and sparse.missing_tokens == 0
    # permuting vocab ids of our logits (wrong model) is strictly worse and flips top-1
    wrong = np.roll(logits, 1)
    worse = compare_topk_to_full_logits(ids, lps, wrong)
    assert worse.kl21 > exact.kl21 + 1e-6 and not worse.top1
    # non-finite logits are flagged and never scored as zero-KL
    bad = logits.copy()
    bad[int(rng.integers(0, vocab))] = np.inf
    flagged = compare_topk_to_full_logits(ids, lps, bad)
    assert flagged.nonfinite and flagged.kl21 == float("inf")


@pytest.mark.parametrize("seed", range(10))
def test_exact_reference_scores_zero_kl_property(seed):
    _check_exact_reference_scores_zero(seed)


if HAS_HYPOTHESIS:
    @settings(derandomize=True, database=None, max_examples=25, deadline=None)
    @given(seed=st.integers(min_value=0, max_value=2 ** 32 - 1))
    def test_hyp_exact_reference_scores_zero_kl(seed):
        _check_exact_reference_scores_zero(seed)
