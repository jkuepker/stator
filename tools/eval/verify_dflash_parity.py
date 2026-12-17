#!/usr/bin/env python3
"""Live HTTP OpenAI parity & acceptance verifier for Qwen4 DFlash2 speculative decoding.

Compares a baseline `--spec off` endpoint (`--url-off`) against a `--spec dflash` endpoint
(`--url-dflash`) across both `/v1/chat/completions` and `/v1/completions` at `temperature = 0.0`:
  1. Verifies `/server_info` (`spec_method == "dflash"` on `--url-dflash`, non-dflash on `--url-off`,
     and matching `model` ids across both endpoints).
  2. Verifies `/metrics` Prometheus exposition (before AND after the run):
     - `--url-dflash` exposes `vllm:spec_decode_num_draft_tokens_total`,
       `vllm:spec_decode_num_accepted_tokens_total`, and `vllm:spec_decode_num_drafts_total`
       with sane non-negative deltas (`0 <= accepted <= proposed`).
     - `--url-off` omits `vllm:spec_decode_*` (`absent_is_off` contract, unless `--no-require-off-absent`).
  3. Runs a short warmup request on both endpoints (unless `--no-warmup`), then verifies 0-bit-diff
     greedy output equality (`T = 0`, non-empty `completion_tokens > 0`) across diverse prompts
     (chat, code, math, json, repetitive/suffix) for both `/v1/chat/completions` and `/v1/completions`
     (and optionally SSE `--stream` mode).
  4. Reports per-prompt acceptance stats (`drafts`, `proposed`, `accepted`, `accept_%`,
     `mean_accepted_tokens`), throughput (`tok/s`), and speedup (`dflash / off`).

Usage:
  python3 tools/eval/verify_dflash_parity.py \
      --url-off http://127.0.0.1:8080 \
      --url-dflash http://127.0.0.1:8081 \
      --max-tokens 128

Exit codes: 0 PASS, 1 FAIL, 2 usage/argument error.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
import urllib.error
import urllib.request
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any


SPEC_METRIC_DRAFT_TOKENS = "vllm:spec_decode_num_draft_tokens_total"
SPEC_METRIC_ACCEPTED_TOKENS = "vllm:spec_decode_num_accepted_tokens_total"
SPEC_METRIC_DRAFTS = "vllm:spec_decode_num_drafts_total"
SUFFIX_METRIC_DRAFT_TOKENS = "stator_suffix_draft_tokens_total"
SUFFIX_METRIC_ACCEPTED_TOKENS = "stator_suffix_accepted_tokens_total"

DEFAULT_PROMPTS: list[dict[str, Any]] = [
    {
        "name": "chat",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Explain in three concise bullet points why speculative decoding accelerates "
                    "autoregressive LLM inference while preserving the exact target distribution."
                ),
            }
        ],
        "prompt": (
            "Explain in three concise bullet points why speculative decoding accelerates "
            "autoregressive LLM inference while preserving the exact target distribution.\n\n1."
        ),
    },
    {
        "name": "code",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Write a C++20 function `lower_bound_idx(std::span<const int> a, int target)` "
                    "with brief inline comments and a 3-line usage example."
                ),
            }
        ],
        "prompt": (
            "// C++20 binary search returning the first index >= target in a sorted span.\n"
            "#include <cstddef>\n#include <span>\n\n"
            "std::size_t lower_bound_idx(std::span<const int> a, int target) {\n"
        ),
    },
    {
        "name": "math",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Solve step by step: If 3x + 7 = 28 and 2y - x = 5, find x^2 + y^2. "
                    "Give the final integer clearly."
                ),
            }
        ],
        "prompt": (
            "Problem: If 3x + 7 = 28 and 2y - x = 5, compute x^2 + y^2.\n"
            "Solution:\nStep 1:"
        ),
    },
    {
        "name": "json",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Output a JSON object with keys `primary` and `secondary`, each having "
                    "`host`, `port`, `timeout_ms`, and `retries` for a distributed inference cluster."
                ),
            }
        ],
        "prompt": (
            "{\n"
            '  "primary": {\n'
            '    "host": "spark1.local",\n'
            '    "port": 8080,\n'
            '    "timeout_ms": 30000,\n'
            '    "retries": 3\n'
            "  },\n"
            '  "secondary": {\n'
        ),
    },
    {
        "name": "repetitive",
        "messages": [
            {
                "role": "user",
                "content": (
                    "Continue this exact pattern for 6 more lines:\n"
                    "entry_01: status=ok latency_ms=12.5 accepted=4\n"
                    "entry_02: status=ok latency_ms=12.5 accepted=4\n"
                    "entry_03: status=ok latency_ms=12.5 accepted=4\n"
                ),
            }
        ],
        "prompt": (
            "entry_01: status=ok latency_ms=12.5 accepted=4\n"
            "entry_02: status=ok latency_ms=12.5 accepted=4\n"
            "entry_03: status=ok latency_ms=12.5 accepted=4\n"
            "entry_04:"
        ),
    },
]

_PROM_LINE_RE = re.compile(
    r"^([a-zA-Z_:][a-zA-Z0-9_:]*)(?:\{[^}]*\})?\s+([+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?|[+-]?Inf|NaN)\s*$"
)


def normalize_root_url(url: str) -> str:
    """Strip trailing slashes and optional `/v1` suffix so root & `/v1/*` paths join cleanly."""
    u = url.strip().rstrip("/")
    if u.endswith("/v1"):
        u = u[:-3].rstrip("/")
    return u


def http_get_text(url: str, timeout_s: float) -> str:
    req = urllib.request.Request(url, method="GET")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return resp.read().decode("utf-8", errors="replace")


def http_get_json(url: str, timeout_s: float) -> dict[str, Any]:
    return json.loads(http_get_text(url, timeout_s))


def parse_prometheus_metrics(text: str) -> dict[str, float]:
    """Parse Prometheus text exposition into `{metric_name: float_value}`."""
    metrics: dict[str, float] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        m = _PROM_LINE_RE.match(line)
        if not m:
            continue
        name, val_s = m.group(1), m.group(2)
        try:
            metrics[name] = float(val_s)
        except ValueError:
            continue
    return metrics


def discover_model_id(root_url: str, timeout_s: float) -> str:
    data = http_get_json(f"{root_url}/v1/models", timeout_s)
    items = data.get("data") or []
    if not items or not isinstance(items[0], dict) or not items[0].get("id"):
        raise RuntimeError(f"GET {root_url}/v1/models returned no model id: {data!r}")
    return str(items[0]["id"])


@dataclass
class CompletionResult:
    text: str
    reasoning: str
    finish_reason: str
    completion_tokens: int
    prompt_tokens: int
    elapsed_s: float

    @property
    def tok_per_s(self) -> float:
        return self.completion_tokens / self.elapsed_s if self.elapsed_s > 0 else 0.0


def run_completion_request(
    root_url: str,
    endpoint: str,
    model: str,
    prompt_spec: dict[str, Any],
    max_tokens: int,
    stream: bool,
    ignore_eos: bool,
    timeout_s: float,
) -> CompletionResult:
    if endpoint == "chat":
        url = f"{root_url}/v1/chat/completions"
        payload: dict[str, Any] = {
            "model": model,
            "messages": prompt_spec["messages"],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "stream": stream,
        }
    elif endpoint == "completions":
        url = f"{root_url}/v1/completions"
        payload = {
            "model": model,
            "prompt": prompt_spec["prompt"],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "seed": 42,
            "stream": stream,
        }
    else:
        raise ValueError(f"Unknown endpoint: {endpoint!r}")

    if ignore_eos:
        payload["ignore_eos"] = True
    if stream:
        payload["stream_options"] = {"include_usage": True}

    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.perf_counter()
    if not stream:
        with urllib.request.urlopen(req, timeout=timeout_s) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        elapsed = time.perf_counter() - t0
        choices = body.get("choices") or []
        if not choices:
            raise RuntimeError(f"Empty choices from {url}: {body!r}")
        c0 = choices[0]
        if endpoint == "chat":
            msg = c0.get("message") or {}
            text = str(msg.get("content") or "")
            reasoning = str(msg.get("reasoning_content") or "")
        else:
            text = str(c0.get("text") or "")
            reasoning = ""
        finish_reason = str(c0.get("finish_reason") or "")
        usage = body.get("usage") or {}
        comp_toks = int(usage.get("completion_tokens") or 0)
        prompt_toks = int(usage.get("prompt_tokens") or 0)
        return CompletionResult(
            text=text,
            reasoning=reasoning,
            finish_reason=finish_reason,
            completion_tokens=comp_toks,
            prompt_tokens=prompt_toks,
            elapsed_s=elapsed,
        )

    # SSE streaming mode
    text_parts: list[str] = []
    reasoning_parts: list[str] = []
    finish_reason = ""
    comp_toks = 0
    prompt_toks = 0
    chunk_toks = 0
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        for raw_line in resp:
            line = raw_line.decode("utf-8", errors="replace").strip()
            if not line.startswith("data:"):
                continue
            data_str = line[5:].strip()
            if data_str == "[DONE]":
                break
            if not data_str:
                continue
            chunk = json.loads(data_str)
            usage = chunk.get("usage")
            if isinstance(usage, dict):
                if usage.get("completion_tokens") is not None:
                    comp_toks = int(usage["completion_tokens"])
                if usage.get("prompt_tokens") is not None:
                    prompt_toks = int(usage["prompt_tokens"])
            choices = chunk.get("choices") or []
            if not choices:
                continue
            c0 = choices[0]
            if c0.get("finish_reason"):
                finish_reason = str(c0["finish_reason"])
            if endpoint == "chat":
                delta = c0.get("delta") or {}
                if delta.get("content"):
                    text_parts.append(str(delta["content"]))
                    chunk_toks += 1
                if delta.get("reasoning_content"):
                    reasoning_parts.append(str(delta["reasoning_content"]))
                    chunk_toks += 1
            else:
                if c0.get("text"):
                    text_parts.append(str(c0["text"]))
                    chunk_toks += 1
    elapsed = time.perf_counter() - t0
    if comp_toks == 0:
        comp_toks = chunk_toks
    return CompletionResult(
        text="".join(text_parts),
        reasoning="".join(reasoning_parts),
        finish_reason=finish_reason,
        completion_tokens=comp_toks,
        prompt_tokens=prompt_toks,
        elapsed_s=elapsed,
    )


def first_diff_snippet(a: str, b: str, context: int = 32) -> str:
    n = min(len(a), len(b))
    idx = 0
    while idx < n and a[idx] == b[idx]:
        idx += 1
    lo = max(0, idx - context)
    return (
        f"char {idx} (len {len(a)} vs {len(b)}): "
        f"off={a[lo:idx + context]!r} vs dflash={b[lo:idx + context]!r}"
    )


@dataclass
class PromptParityRow:
    endpoint: str
    name: str
    passed: bool
    mismatch_reason: str
    off_tokens: int
    dflash_tokens: int
    off_tok_s: float
    dflash_tok_s: float
    speedup: float
    drafts: int
    draft_tokens: int
    accepted_tokens: int
    accept_pct: float
    mean_accepted_tokens: float
    suffix_draft_tokens: int
    suffix_accepted_tokens: int


def load_prompts(path: Path | None) -> list[dict[str, Any]]:
    if path is None:
        return DEFAULT_PROMPTS
    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, list) or not data:
        raise ValueError(f"Prompts file {path} must contain a non-empty JSON list")
    out: list[dict[str, Any]] = []
    for i, item in enumerate(data):
        if not isinstance(item, dict):
            raise ValueError(f"Prompt entry {i} in {path} is not a JSON object")
        name = str(item.get("name") or f"prompt_{i}")
        prompt_txt = item.get("prompt")
        messages = item.get("messages")
        if prompt_txt is None and (not isinstance(messages, list) or not messages):
            raise ValueError(f"Prompt entry {i} ({name!r}) in {path} must specify non-empty 'prompt' or 'messages'")
        if messages is None:
            messages = [{"role": "user", "content": str(prompt_txt)}]
        if prompt_txt is None:
            prompt_txt = str(messages[-1].get("content") or "")
        if not str(prompt_txt).strip() and not any(str(m.get("content") or "").strip() for m in messages):
            raise ValueError(f"Prompt entry {i} ({name!r}) in {path} has empty text")
        out.append({"name": name, "messages": messages, "prompt": str(prompt_txt)})
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Verify 0-bit-diff T=0 parity and acceptance stats between --spec off and --spec dflash servers."
    )
    parser.add_argument("--url-off", required=True, help="Baseline (--spec off) server URL, e.g. http://127.0.0.1:8080")
    parser.add_argument("--url-dflash", required=True, help="DFlash2 (--spec dflash) server URL, e.g. http://127.0.0.1:8081")
    parser.add_argument("--model", default=None, help="Explicit model id (default: auto-discover from /v1/models)")
    parser.add_argument("--max-tokens", type=int, default=128, help="Greedy max_tokens per prompt (default: 128)")
    parser.add_argument(
        "--endpoints",
        choices=("chat", "completions", "both"),
        default="both",
        help="Endpoints to test (default: both)",
    )
    parser.add_argument("--stream", action="store_true", help="Use SSE streaming mode (`stream: true`)")
    parser.add_argument(
        "--no-ignore-eos",
        action="store_true",
        help="Do not pass `ignore_eos: true` (default passes `ignore_eos: true` so full max_tokens is exercised)",
    )
    parser.add_argument("--no-warmup", action="store_true", help="Skip the 1-request warmup before timed tok/s")
    parser.add_argument("--prompts-file", type=Path, default=None, help="Optional JSON file of custom prompts")
    parser.add_argument(
        "--expect-spec-method",
        default="dflash",
        help="Expected /server_info `spec_method` on --url-dflash (default: dflash)",
    )
    parser.add_argument(
        "--no-require-off-absent",
        action="store_true",
        help="Do not fail if --url-off exposes vllm:spec_decode_* metrics",
    )
    parser.add_argument("--timeout", type=float, default=300.0, help="HTTP request timeout in seconds (default: 300)")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional path to write full JSON report")
    args = parser.parse_args(argv)

    if args.max_tokens <= 0:
        parser.error("--max-tokens must be > 0")

    url_off = normalize_root_url(args.url_off)
    url_df = normalize_root_url(args.url_dflash)
    prompts = load_prompts(args.prompts_file)
    endpoints = ["chat", "completions"] if args.endpoints == "both" else [args.endpoints]
    ignore_eos = not args.no_ignore_eos

    failures: list[str] = []

    # 1. Pre-flight /server_info checks
    print(f"Checking /server_info: off={url_off}  dflash={url_df}")
    try:
        info_off = http_get_json(f"{url_off}/server_info", args.timeout)
        info_df = http_get_json(f"{url_df}/server_info", args.timeout)
    except (urllib.error.URLError, json.JSONDecodeError, OSError) as exc:
        print(f"FAIL: /server_info request failed: {exc}", file=sys.stderr)
        return 1

    off_method = str(info_off.get("spec_method", ""))
    df_method = str(info_df.get("spec_method", ""))
    off_model_info = str(info_off.get("model", ""))
    df_model_info = str(info_df.get("model", ""))
    print(
        f"  off    /server_info: model={off_model_info!r} spec_method={off_method!r} "
        f"quant={info_off.get('quant')} tp_size={info_off.get('tp_size', 1)}"
    )
    print(
        f"  dflash /server_info: model={df_model_info!r} spec_method={df_method!r} "
        f"draft_tier={info_df.get('draft_tier')!r} dflash_prec={info_df.get('dflash_prec')!r} "
        f"spec_k={info_df.get('spec_k')} tp_size={info_df.get('tp_size', 1)}"
    )

    if df_method != args.expect_spec_method:
        failures.append(
            f"--url-dflash /server_info spec_method={df_method!r} != {args.expect_spec_method!r}"
        )
    if off_method == args.expect_spec_method:
        failures.append(f"--url-off /server_info unexpectedly has spec_method={off_method!r}")
    if off_model_info and df_model_info and off_model_info != df_model_info:
        failures.append(f"/server_info model mismatch: off={off_model_info!r} vs dflash={df_model_info!r}")

    # 2. Pre-flight /metrics checks
    try:
        m_off_0 = parse_prometheus_metrics(http_get_text(f"{url_off}/metrics", args.timeout))
        m_df_0 = parse_prometheus_metrics(http_get_text(f"{url_df}/metrics", args.timeout))
    except (urllib.error.URLError, OSError) as exc:
        print(f"FAIL: /metrics request failed: {exc}", file=sys.stderr)
        return 1

    for metric_name in (SPEC_METRIC_DRAFT_TOKENS, SPEC_METRIC_ACCEPTED_TOKENS, SPEC_METRIC_DRAFTS):
        if metric_name not in m_df_0:
            failures.append(f"--url-dflash /metrics missing {metric_name}")
        if not args.no_require_off_absent and metric_name in m_off_0:
            failures.append(f"--url-off /metrics unexpectedly exposes {metric_name} (absent_is_off violated)")

    # 3. Resolve model IDs
    try:
        model_off = args.model or discover_model_id(url_off, args.timeout)
        model_df = args.model or discover_model_id(url_df, args.timeout)
    except (urllib.error.URLError, RuntimeError, json.JSONDecodeError, OSError) as exc:
        print(f"FAIL: model discovery failed: {exc}", file=sys.stderr)
        return 1

    # 4. Short untimed warmup so CUDA graph capture / first-request JIT does not skew tok/s
    if not args.no_warmup:
        warmup_prompt = {"name": "warmup", "messages": [{"role": "user", "content": "Hi"}], "prompt": "Hi"}
        for w_url, w_model in ((url_off, model_off), (url_df, model_df)):
            try:
                run_completion_request(w_url, endpoints[0], w_model, warmup_prompt, 4, False, ignore_eos, args.timeout)
            except (urllib.error.URLError, RuntimeError, json.JSONDecodeError, OSError, TimeoutError) as exc:
                failures.append(f"warmup failed on {w_url}: {exc}")

    # 5. Run parity comparisons across prompts & endpoints
    rows: list[PromptParityRow] = []
    tot_off_toks = 0
    tot_off_s = 0.0
    tot_df_toks = 0
    tot_df_s = 0.0
    tot_drafts = 0
    tot_draft_tokens = 0
    tot_accepted_tokens = 0
    tot_suffix_draft = 0
    tot_suffix_acc = 0

    print(
        f"\nRunning {len(prompts)} prompts x {len(endpoints)} endpoint(s) "
        f"(T=0, max_tokens={args.max_tokens}, stream={args.stream}, ignore_eos={ignore_eos}):"
    )
    print(
        f"  {'endpoint':11s} {'prompt':11s} {'eq':4s} {'toks':5s} "
        f"{'off_t/s':8s} {'df_t/s':8s} {'speedup':7s} "
        f"{'drafts':6s} {'prop':5s} {'acc':5s} {'acc%':6s} {'mean_tok/step':13s}"
    )

    for ep in endpoints:
        for p in prompts:
            try:
                m_before = parse_prometheus_metrics(http_get_text(f"{url_df}/metrics", args.timeout))
                res_off = run_completion_request(
                    url_off, ep, model_off, p, args.max_tokens, args.stream, ignore_eos, args.timeout
                )
                res_df = run_completion_request(
                    url_df, ep, model_df, p, args.max_tokens, args.stream, ignore_eos, args.timeout
                )
                m_after = parse_prometheus_metrics(http_get_text(f"{url_df}/metrics", args.timeout))
            except (urllib.error.URLError, RuntimeError, json.JSONDecodeError, OSError, TimeoutError) as exc:
                err_msg = f"request error: {exc}"
                failures.append(f"{ep}/{p['name']}: {err_msg}")
                rows.append(
                    PromptParityRow(
                        endpoint=ep,
                        name=p["name"],
                        passed=False,
                        mismatch_reason=err_msg,
                        off_tokens=0,
                        dflash_tokens=0,
                        off_tok_s=0.0,
                        dflash_tok_s=0.0,
                        speedup=0.0,
                        drafts=0,
                        draft_tokens=0,
                        accepted_tokens=0,
                        accept_pct=0.0,
                        mean_accepted_tokens=0.0,
                        suffix_draft_tokens=0,
                        suffix_accepted_tokens=0,
                    )
                )
                print(f"  {ep:11s} {p['name']:11s} {'FAIL':4s}     0     0.00     0.00   0.00x      0     0     0   0.0%          0.00")
                print(f"    ! {err_msg}")
                continue

            d_drafts = int(round(m_after.get(SPEC_METRIC_DRAFTS, 0.0) - m_before.get(SPEC_METRIC_DRAFTS, 0.0)))
            d_prop = int(round(m_after.get(SPEC_METRIC_DRAFT_TOKENS, 0.0) - m_before.get(SPEC_METRIC_DRAFT_TOKENS, 0.0)))
            d_acc = int(round(m_after.get(SPEC_METRIC_ACCEPTED_TOKENS, 0.0) - m_before.get(SPEC_METRIC_ACCEPTED_TOKENS, 0.0)))
            d_suf_p = int(round(m_after.get(SUFFIX_METRIC_DRAFT_TOKENS, 0.0) - m_before.get(SUFFIX_METRIC_DRAFT_TOKENS, 0.0)))
            d_suf_a = int(round(m_after.get(SUFFIX_METRIC_ACCEPTED_TOKENS, 0.0) - m_before.get(SUFFIX_METRIC_ACCEPTED_TOKENS, 0.0)))

            mismatch_reasons: list[str] = []
            if res_off.completion_tokens <= 0 or res_df.completion_tokens <= 0:
                mismatch_reasons.append(
                    f"vacuous empty generation (off_tokens={res_off.completion_tokens}, dflash_tokens={res_df.completion_tokens})"
                )
            if not res_off.text and not res_off.reasoning:
                mismatch_reasons.append("empty generated text and reasoning on baseline")
            if res_off.text != res_df.text:
                mismatch_reasons.append("content diff at " + first_diff_snippet(res_off.text, res_df.text))
            if res_off.reasoning != res_df.reasoning:
                mismatch_reasons.append("reasoning diff at " + first_diff_snippet(res_off.reasoning, res_df.reasoning))
            if res_off.finish_reason != res_df.finish_reason:
                mismatch_reasons.append(
                    f"finish_reason {res_off.finish_reason!r} != {res_df.finish_reason!r}"
                )
            if res_off.completion_tokens != res_df.completion_tokens:
                mismatch_reasons.append(
                    f"completion_tokens {res_off.completion_tokens} != {res_df.completion_tokens}"
                )
            if d_drafts < 0 or d_prop < 0 or d_acc < 0 or d_acc > d_prop:
                mismatch_reasons.append(
                    f"insane spec metric deltas (drafts={d_drafts}, prop={d_prop}, acc={d_acc})"
                )

            ok = len(mismatch_reasons) == 0
            reason = "; ".join(mismatch_reasons)
            if not ok:
                failures.append(f"{ep}/{p['name']}: {reason}")

            acc_pct = (100.0 * d_acc / d_prop) if d_prop > 0 else 0.0
            mean_tok_step = (1.0 + d_acc / d_drafts) if d_drafts > 0 else 1.0
            speedup = (res_df.tok_per_s / res_off.tok_per_s) if res_off.tok_per_s > 0 else 0.0

            row = PromptParityRow(
                endpoint=ep,
                name=p["name"],
                passed=ok,
                mismatch_reason=reason,
                off_tokens=res_off.completion_tokens,
                dflash_tokens=res_df.completion_tokens,
                off_tok_s=res_off.tok_per_s,
                dflash_tok_s=res_df.tok_per_s,
                speedup=speedup,
                drafts=d_drafts,
                draft_tokens=d_prop,
                accepted_tokens=d_acc,
                accept_pct=acc_pct,
                mean_accepted_tokens=mean_tok_step,
                suffix_draft_tokens=d_suf_p,
                suffix_accepted_tokens=d_suf_a,
            )
            rows.append(row)

            tot_off_toks += res_off.completion_tokens
            tot_off_s += res_off.elapsed_s
            tot_df_toks += res_df.completion_tokens
            tot_df_s += res_df.elapsed_s
            tot_drafts += d_drafts
            tot_draft_tokens += d_prop
            tot_accepted_tokens += d_acc
            tot_suffix_draft += d_suf_p
            tot_suffix_acc += d_suf_a

            print(
                f"  {ep:11s} {p['name']:11s} {'PASS' if ok else 'FAIL':4s} {res_df.completion_tokens:5d} "
                f"{res_off.tok_per_s:8.2f} {res_df.tok_per_s:8.2f} {speedup:6.2f}x "
                f"{d_drafts:6d} {d_prop:5d} {d_acc:5d} {acc_pct:5.1f}% {mean_tok_step:13.2f}"
            )
            if not ok:
                print(f"    ! {reason}")

    # 6. Post-run /metrics verification on --url-off (`absent_is_off` must still hold after generation)
    if not args.no_require_off_absent:
        try:
            m_off_post = parse_prometheus_metrics(http_get_text(f"{url_off}/metrics", args.timeout))
            for metric_name in (SPEC_METRIC_DRAFT_TOKENS, SPEC_METRIC_ACCEPTED_TOKENS, SPEC_METRIC_DRAFTS):
                if metric_name in m_off_post:
                    failures.append(f"--url-off /metrics exposed {metric_name} after generation")
        except (urllib.error.URLError, OSError) as exc:
            failures.append(f"post-run --url-off /metrics fetch failed: {exc}")

    if tot_draft_tokens <= 0 or tot_drafts <= 0:
        failures.append(
            f"dflash server recorded zero speculative drafts across run "
            f"(drafts={tot_drafts}, draft_tokens={tot_draft_tokens})"
        )

    agg_off_tps = tot_off_toks / tot_off_s if tot_off_s > 0 else 0.0
    agg_df_tps = tot_df_toks / tot_df_s if tot_df_s > 0 else 0.0
    agg_speedup = agg_df_tps / agg_off_tps if agg_off_tps > 0 else 0.0
    agg_acc_pct = (100.0 * tot_accepted_tokens / tot_draft_tokens) if tot_draft_tokens > 0 else 0.0
    agg_mean_tok_step = (1.0 + tot_accepted_tokens / tot_drafts) if tot_drafts > 0 else 1.0
    passed_count = sum(1 for r in rows if r.passed)
    overall_pass = len(failures) == 0

    print(
        f"\nSUMMARY: {passed_count}/{len(rows)} prompts matched (T=0 0-bit-diff) | "
        f"off={agg_off_tps:.2f} tok/s  dflash={agg_df_tps:.2f} tok/s  speedup={agg_speedup:.2f}x | "
        f"drafts={tot_drafts} proposed={tot_draft_tokens} accepted={tot_accepted_tokens} "
        f"({agg_acc_pct:.1f}%, mean={agg_mean_tok_step:.2f} tok/step)"
    )
    if tot_suffix_draft > 0:
        print(f"  suffix bypass: proposed={tot_suffix_draft} accepted={tot_suffix_acc}")
    print(f"RESULT: {'PASS' if overall_pass else 'FAIL'}")
    for f in failures:
        print(f"  FAIL REASON: {f}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(
            json.dumps(
                {
                    "passed": overall_pass,
                    "failures": failures,
                    "url_off": url_off,
                    "url_dflash": url_df,
                    "server_info_off": info_off,
                    "server_info_dflash": info_df,
                    "aggregate": {
                        "prompts_passed": passed_count,
                        "prompts_total": len(rows),
                        "off_tok_s": agg_off_tps,
                        "dflash_tok_s": agg_df_tps,
                        "speedup": agg_speedup,
                        "drafts": tot_drafts,
                        "draft_tokens": tot_draft_tokens,
                        "accepted_tokens": tot_accepted_tokens,
                        "accept_pct": agg_acc_pct,
                        "mean_accepted_tokens": agg_mean_tok_step,
                        "suffix_draft_tokens": tot_suffix_draft,
                        "suffix_accepted_tokens": tot_suffix_acc,
                    },
                    "rows": [asdict(r) for r in rows],
                },
                indent=2,
            ),
            encoding="utf-8",
        )

    return 0 if overall_pass else 1


if __name__ == "__main__":
    raise SystemExit(main())
