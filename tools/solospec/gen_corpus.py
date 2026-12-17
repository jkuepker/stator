#!/usr/bin/env python3
"""Generate exact target-matched greedy (T=0) SoloSpec training corpora directly from `stator-serve`.

SoloSpec requires completions generated greedily by the exact deployed target quantization (ModelOpt doc:
"those of another base, even another quantization of the same model, are not"). Calling our own
`stator-serve` (`v0.24.0`, TP=2 MTP) guarantees 100% target parity while running at ~200-350 tok/s.

Usage:
  python3 tools/solospec/gen_corpus.py \
      --base-url http://127.0.0.1:8091 \
      --prompts /mnt/models/solospec/prompts.jsonl \
      --output /mnt/models/solospec/qwen4-corpus/pilot.jsonl \
      --tokenizer /mnt/models/Qwen4-35B-A3B-FP8 \
      --max-completion-tokens 2048 --concurrency 8 --target-tokens 10000000
"""
from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
import types
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional

MASK_TOKEN_ID = 248077


def build_builtin_prompts(n: int) -> List[dict]:
    """Generate `n` diverse, clean, non-benchmark prompts covering code (C++/CUDA/Python/Rust/SQL/Go/TS),
    algorithms, systems architecture, math/derivations, debugging, structured JSON, and technical writing."""
    topics_code = [
        ("Python", "a lock-free ring buffer wrapper using multiprocessing.shared_memory with checksums"),
        ("C++20", "an intrusive LRU cache with O(1) touch/evict and zero heap allocations per hit"),
        ("CUDA", "a warp-level segmented prefix sum kernel handling arbitrary segment boundaries"),
        ("Rust", "a streaming framed-message parser over AsyncRead with bounded backpressure"),
        ("Go", "a token-bucket rate limiter with per-key sharding and background idle eviction"),
        ("TypeScript", "a typed reactive dependency graph with cycle detection and topological recompute"),
        ("SQL", "a PostgreSQL query using window functions to detect 5-minute outage gaps in heartbeat logs"),
        ("Python", "an incremental BPE tokenizer trainer with priority-queue pair updates"),
        ("C++20", "a slab allocator with power-of-two size classes and thread-local free lists"),
        ("CUDA", "a fused BF16 RMSNorm + residual-add kernel vectorized with float4 loads"),
        ("Rust", "a zero-copy mmap WAL reader with CRC32C record verification and partial-tail recovery"),
        ("Go", "a work-stealing goroutine pool with graceful shutdown and panic isolation"),
        ("Python", "a deterministic property-based shrinking harness for interval-tree operations"),
        ("C++20", "a coroutine-free epoll HTTP/1.1 keep-alive connection state machine"),
        ("SQL", "a recursive CTE computing bill-of-materials rollup costs with cycle guard"),
        ("TypeScript", "a virtualized log viewer state engine supporting regex filtering over 1M lines"),
        ("CUDA", "a block-wise online softmax reduction avoiding shared-memory bank conflicts"),
        ("Rust", "a Robin Hood hash map supporting custom hashers and tombstone-free backward-shift deletion"),
        ("Python", "an async retry scheduler with decorrelated jitter, circuit breaker, and structured metrics"),
        ("C++20", "a compact roaring-bitmap intersection iterator using AVX2 or NEON intrinsics"),
        ("Go", "a consistent-hashing ring with bounded loads and minimal key movement on node drain"),
        ("TypeScript", "a CRDT last-write-wins element set with causal vector clocks and JSON compaction"),
        ("CUDA", "a quantized INT4 weight-only GEMV kernel with warp-shuffle reduction"),
        ("Rust", "a tiny arena-allocated JSON5 parser with span-preserving error diagnostics"),
        ("Python", "a streaming parquet-style columnar compressor using delta + dictionary encoding"),
    ]
    topics_systems = [
        "designing a multi-tenant KV-cache eviction policy mixing prefix sharing and SLA priority",
        "debugging tail-latency spikes caused by Linux transparent huge pages and NUMA migrations",
        "structuring zero-downtime schema migrations on a 20 TB append-heavy Postgres table",
        "comparing io_uring vs epoll for an NVMe-backed chunk store under mixed 4K/256K I/O",
        "preventing thundering-herd cache stampedes across a fleet of stateless API gateways",
        "architecting deterministic replay testing for a distributed Raft metadata service",
        "profiling PCIe vs unified-memory bottlenecks in quantized LLM decoding on edge SoCs",
        "designing a content-addressed artifact cache with BLAKE3 hashing and atomic rename commits",
        "analyzing memory fragmentation in long-running C++ inference servers and mitigation strategies",
        "building an observability pipeline that correlates OpenTelemetry spans with eBPF socket events",
        "designing a lock-free telemetry ring buffer safe across async signal handlers and crash dumps",
        "planning capacity and backpressure for a streaming speech-to-text gateway with GPU batching",
        "evaluating RoCEv2 congestion control (PFC + ECN) for 2-node tensor-parallel LLM serving",
        "designing a safe online weight-swapping protocol for LoRA adapters in a live inference engine",
        "implementing reproducible floating-point reductions across heterogeneous GPU architectures",
    ]
    topics_math = [
        "Derive the closed-form Sherman-Morrison-Woodbury update for rank-k perturbations and analyze numerical stability when the update is nearly singular.",
        "Explain why online Welford variance avoids catastrophic cancellation, derive the parallel Chan merge formula, and give a concrete float32 counterexample for naive sums.",
        "Derive the exact rejection-sampling acceptance probability and residual distribution for lossless speculative decoding with arbitrary temperature T > 0.",
        "Prove that the WY representation turns a sequence of k Householder/delta-rule rank-1 updates into a triangular solve and two matrix multiplications.",
        "Analyze the roofline arithmetic intensity of grouped-query attention decode as a function of batch size, head ratio, and KV quantization bit-width.",
        "Derive the KL divergence between two multivariate Gaussians and show how diagonal vs low-rank covariance approximations affect the bound.",
        "Explain how singular value decomposition compresses a rank-r LoRA product B @ A to rank r' < r optimally in Frobenius norm, including how to split singular values.",
        "Derive the optimal step-size condition for gradient descent with Polyak momentum on a quadratic with condition number kappa.",
        "Show how Philox counter-based PRNG achieves stateless parallel reproducibility across GPU threads without shared mutable RNG state.",
        "Derive the expected accepted tokens per verification step for speculative decoding when per-position acceptance probability decays geometrically.",
        "Analyze FP8 E4M3 dynamic range vs block-128 per-tile scaling error on heavy-tailed transformer activations.",
        "Prove correctness of the two-stack queue amortized O(1) complexity using both the accounting method and potential function method.",
    ]
    topics_debug = [
        "A CUDA kernel produces exact outputs with cudaDeviceSynchronize between launches but silently reads stale data when launched on a single stream after cudaMemcpyAsync from a pageable host pointer. Diagnose the exact root cause and propose two safe fixes.",
        "An async Python service leaks 40 MB/hour of RSS even though tracemalloc shows flat Python object counts. Walk through a systematic investigation plan covering glibc arena fragmentation, C extensions, and reference cycles.",
        "A C++20 lock-free SPSC queue passes unit tests on x86-64 but intermittently drops items on ARM64. Explain the memory-ordering bug, identify the exact acquire/release fences needed, and write a minimal corrected implementation.",
        "A gRPC microservice shows p50 = 4 ms and p99 = 44 ms (almost exactly +40 ms) under low QPS. Explain how Nagle's algorithm interacts with TCP delayed ACK and how TCP_NODELAY and TCP_QUICKACK resolve it.",
        "A PyTorch training loop using bfloat16 weights and AdamW stalls at constant loss after 200 steps while gradients remain non-zero. Explain precision underflow in small parameter updates and how master weights or Kahan summation fix it.",
        "A Linux box with unified CPU/GPU memory hangs completely instead of OOM-killing when a JIT compiler spawns 16 nvcc jobs alongside a loaded model. Explain swap thrashing under unified memory and design a pre-flight memory budget and earlyoom guard.",
        "An HTTP/1.1 SSE server truncates responses above 256 KB only when the client is on a slow link. Explain how inherited O_NONBLOCK causes partial write EAGAIN truncation and show the proper poll/drain loop.",
        "A tree-based speculative verifier matches single-token decode for dense attention but diverges by 1 ULP on token 19 only when KV length crosses 512. Describe how to isolate vector-width alignment and reduction-order mismatches.",
    ]
    topics_structured = [
        "Produce a clean JSON Schema (draft 2020-12) and two realistic example payloads for a distributed job scheduler reservation spec supporting host groups, memory budgets, exclusivity modes, and deadlines.",
        "Write an OpenAPI 3.1 YAML snippet for an inference server exposing /v1/completions, /v1/models, /slots, and /health, including error schemas and streaming SSE documentation.",
        "Refactor a deeply nested 6-level if/else payment state machine into an explicit table-driven transition engine in Python with exhaustive enum validation and audit logging.",
        "Write a thorough design review checklist (grouped by correctness, concurrency, memory safety, performance, and observability) for landing a new quantized GEMV CUDA kernel.",
        "Create a step-by-step migration runbook for moving a production model-serving fleet from FP16 to NVFP4 with automated KL-divergence gates, canary rollouts, and instant rollback flags.",
        "Draft a concise postmortem (timeline, root cause, 5 whys, contributing factors, and concrete action items) for a 12-minute cache-key collision incident caused by omitting quantization tier from the cache fingerprint.",
    ]

    prompts: List[dict] = []
    # 1) Coding prompts with varying styles (impl, impl+tests, optimize+explain)
    styles = [
        "Implement {desc} in {lang}. Include clean interfaces, edge-case handling, and a brief complexity analysis.",
        "Write production-ready {lang} code for {desc}, followed by 4 targeted unit/property tests covering tricky boundary cases.",
        "Design and implement {desc} in {lang}, focusing on memory layout, cache locality, and error handling. Explain the key tradeoffs.",
    ]
    idx = 0
    for s_i, tmpl in enumerate(styles):
        for lang, desc in topics_code:
            prompts.append({"id": f"code_{idx}", "prompt": tmpl.format(lang=lang, desc=desc)})
            idx += 1

    # 2) Systems architecture & deep dives (multiple angles)
    sys_angles = [
        "Write a detailed engineering design note on {topic}. Cover architecture, failure modes, quantitative tradeoffs, and concrete metrics to monitor.",
        "Walk through the key pitfalls and best practices for {topic}. Include concrete configuration parameters, pseudocode or commands where helpful.",
    ]
    for tmpl in sys_angles:
        for topic in topics_systems:
            prompts.append({"id": f"sys_{idx}", "prompt": tmpl.format(topic=topic)})
            idx += 1

    # 3) Math & derivations
    for m in topics_math:
        prompts.append({"id": f"math_{idx}", "prompt": m})
        idx += 1

    # 4) Debugging & root-cause scenarios
    for d in topics_debug:
        prompts.append({"id": f"dbg_{idx}", "prompt": d})
        idx += 1

    # 5) Structured / refactoring / specs
    for st in topics_structured:
        prompts.append({"id": f"struct_{idx}", "prompt": st})
        idx += 1

    # 6) Combinatorial follow-up coding/algorithm tasks if n exceeds base catalog (~130)
    extra_tasks = [
        ("binary search on monotonic predicates", "Python"),
        ("interval merging and point-stabbing queries", "C++20"),
        ("topological sort with lexicographical tie-breaking", "Rust"),
        ("sliding-window median with dual heaps", "Python"),
        ("union-find with rollback for offline dynamic connectivity", "C++20"),
        ("segment tree with lazy range-add and range-max", "Rust"),
        ("A* pathfinding on a weighted grid with tie-breaking", "Go"),
        ("Myers diff algorithm producing unified patch hunks", "Python"),
        ("KMP and Z-algorithm string matching comparison", "C++20"),
        ("Radix sort for 64-bit unsigned keys with 8-bit passes", "Rust"),
        ("Bloom filter with optimal k and false-positive rate estimator", "Go"),
        ("Reservoir sampling (Algorithm R and L) over unbounded streams", "Python"),
        ("Wait-free atomic snapshot register for small thread counts", "C++20"),
        ("Suffix array construction via prefix doubling and Kasai LCP", "Rust"),
        ("External merge sort for files larger than RAM with k-way heap", "Go"),
        ("Fixed-point arithmetic library with saturating multiply-accumulate", "C++20"),
        ("Earley parser for small context-free grammars with parse-forest output", "Python"),
        ("Hierarchical timing wheel for millisecond timer scheduling", "Rust"),
        ("Adaptive Huffman / range coder byte-stream prototype", "C++20"),
        ("Concurrent skip list with optimistic locking", "Go"),
    ]
    for task, lang in extra_tasks:
        prompts.append({
            "id": f"algo_{idx}",
            "prompt": f"Implement {task} in {lang}. Provide clean, self-contained code, explain invariants and edge cases, and show worked trace output on a non-trivial example.",
        })
        idx += 1

    # Deterministic shuffle so partial runs (e.g. target_tokens reached early) stay well-balanced across domains.
    prompts.sort(key=lambda r: hashlib.blake2b(r["id"].encode("utf-8"), digest_size=8).digest())
    if n <= len(prompts):
        return prompts[:n]
    # If caller requests more than len(prompts), wrap with varied constraints.
    out = list(prompts)
    variants = [
        " Focus specifically on thread-safety, concurrency hazards, and stress testing.",
        " Optimize strictly for minimal heap allocations and predictable tail latency.",
        " Include a concise comparison against two alternative designs before giving the final solution.",
    ]
    v_i = 0
    while len(out) < n:
        base = prompts[len(out) % len(prompts)]
        out.append({
            "id": f"{base['id']}_v{v_i}",
            "prompt": base["prompt"] + variants[v_i % len(variants)],
        })
        v_i += 1
    return out[:n]


def should_think(messages: List[Dict[str, str]], think_fraction: float) -> bool:
    if think_fraction <= 0.0:
        return False
    if think_fraction >= 1.0:
        return True
    digest = hashlib.blake2b(json.dumps(messages, sort_keys=True).encode("utf-8"), digest_size=8).digest()
    val = int.from_bytes(digest, "little") / float(1 << 64)
    return val < think_fraction


def post_json(url: str, payload: dict, timeout_s: float = 600.0) -> dict:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        return json.loads(resp.read().decode("utf-8"))


def load_tokenizer(tok_path: str) -> Any:
    """Load Qwen4Tokenizer directly when `tokenization_qwen4.py` is present (avoids `transformers`
    static `check_imports` failing on optional `xgrammar`), else fall back to `AutoTokenizer`."""
    tp = Path(tok_path)
    if (tp / "tokenization_qwen4.py").is_file():
        pkg_name = "_stator_qwen4_tok_pkg"
        if pkg_name not in sys.modules:
            pkg = types.ModuleType(pkg_name)
            pkg.__path__ = [str(tp)]  # type: ignore[attr-defined]
            sys.modules[pkg_name] = pkg
        mod = __import__(f"{pkg_name}.tokenization_qwen4", fromlist=["Qwen4Tokenizer"])
        return mod.Qwen4Tokenizer.from_pretrained(str(tp))
    from transformers import AutoTokenizer  # local offline tooling only

    return AutoTokenizer.from_pretrained(tok_path, trust_remote_code=True)


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate exact greedy SoloSpec corpus from stator-serve.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--prompts", type=Path, default=None, help="JSONL with {'messages': [...]} or {'prompt': '...'}")
    ap.add_argument(
        "--builtin-prompts",
        type=int,
        default=0,
        help="Generate N diverse built-in prompts instead of reading --prompts",
    )
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=str, help="HF tokenizer dir for pre-tokenized IDs")
    ap.add_argument("--max-prompt-tokens", type=int, default=4096)
    ap.add_argument("--min-completion-tokens", type=int, default=64)
    ap.add_argument("--max-completion-tokens", type=int, default=2048)
    ap.add_argument("--think-fraction", type=float, default=0.5)
    ap.add_argument("--concurrency", type=int, default=4)
    ap.add_argument("--target-tokens", type=int, default=10_000_000)
    ap.add_argument("--mask-token-id", type=int, default=MASK_TOKEN_ID)
    args = ap.parse_args()

    if args.prompts is None and args.builtin_prompts <= 0:
        ap.error("Specify either --prompts <file> or --builtin-prompts <N>.")

    tok = load_tokenizer(args.tokenizer)
    args.output.parent.mkdir(parents=True, exist_ok=True)

    # Resume support: count already-written records & tokens.
    done_ids = set()
    written_tokens = 0
    if args.output.exists():
        with args.output.open("r", encoding="utf-8") as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                done_ids.add(rec["id"])
                written_tokens += len(rec["completion_ids"])
        print(f"Resuming: {len(done_ids)} records, {written_tokens:,} completion tokens already written.", flush=True)

    raw_items: List[dict] = []
    if args.prompts is not None:
        with args.prompts.open("r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                item = json.loads(line)
                item["_rid"] = str(item.get("id", idx))
                raw_items.append(item)
    else:
        for item in build_builtin_prompts(args.builtin_prompts):
            item["_rid"] = str(item["id"])
            raw_items.append(item)

    prompts = [it for it in raw_items if it["_rid"] not in done_ids]
    print(f"Queued {len(prompts)} prompts (target_tokens={args.target_tokens:,}, concurrency={args.concurrency})", flush=True)

    def run_one(item: dict) -> Optional[dict]:
        messages = item.get("messages")
        if messages is None:
            messages = [{"role": "user", "content": str(item["prompt"])}]
        think = should_think(messages, args.think_fraction)
        try:
            prompt_str = tok.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True, enable_thinking=think
            )
        except TypeError:
            prompt_str = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        prompt_ids = tok.encode(prompt_str, add_special_tokens=False)
        if len(prompt_ids) < 8 or len(prompt_ids) > args.max_prompt_tokens:
            return None
        if args.mask_token_id in prompt_ids:
            return None

        try:
            resp = post_json(
                f"{args.base_url.rstrip('/')}/v1/completions",
                {
                    "model": args.model,
                    "prompt": prompt_ids,
                    "max_tokens": args.max_completion_tokens,
                    "temperature": 0.0,
                    "top_p": 1.0,
                    "stream": False,
                },
            )
        except Exception as exc:
            print(f"[warn] id={item['_rid']} request failed: {exc}", flush=True)
            return None
        text = resp["choices"][0]["text"]
        comp_ids = tok.encode(text, add_special_tokens=False)
        if resp["choices"][0].get("finish_reason") == "stop" and getattr(tok, "eos_id", None) is not None:
            if not comp_ids or comp_ids[-1] != int(tok.eos_id):
                comp_ids.append(int(tok.eos_id))
        if len(comp_ids) < args.min_completion_tokens or args.mask_token_id in comp_ids:
            return None
        return {
            "id": item["_rid"],
            "think": think,
            "prompt_ids": prompt_ids,
            "completion_ids": comp_ids,
        }

    t0 = time.monotonic()
    added = 0
    new_tokens = 0
    with args.output.open("a", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(run_one, it) for it in prompts]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if rec is None:
                    continue
                out_f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                out_f.flush()
                toks = len(rec["completion_ids"])
                written_tokens += toks
                new_tokens += toks
                added += 1
                if added % 10 == 0 or written_tokens >= args.target_tokens:
                    dt = max(time.monotonic() - t0, 1e-3)
                    print(
                        f"[{added} new] total_tokens={written_tokens:,}/{args.target_tokens:,} "
                        f"({new_tokens/dt:.1f} tok/s)",
                        flush=True,
                    )
                if written_tokens >= args.target_tokens:
                    for pending_f in futs:
                        pending_f.cancel()
                    break

    dt = max(time.monotonic() - t0, 1e-3)
    print(
        f"Done: wrote {added} new records (+{new_tokens:,} tok in {dt:.1f}s = {new_tokens/dt:.1f} tok/s), "
        f"total {written_tokens:,} completion tokens -> {args.output}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
