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
import urllib.error
import urllib.request
from pathlib import Path
from typing import Dict, List, Optional

MASK_TOKEN_ID = 248077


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


def main() -> int:
    ap = argparse.ArgumentParser(description="Generate exact greedy SoloSpec corpus from stator-serve.")
    ap.add_argument("--base-url", default="http://127.0.0.1:8091")
    ap.add_argument("--model", default="qwen4-35b-a3b")
    ap.add_argument("--prompts", required=True, type=Path, help="JSONL with {'messages': [...]} or {'prompt': '...'}")
    ap.add_argument("--output", required=True, type=Path)
    ap.add_argument("--tokenizer", required=True, type=str, help="HF tokenizer dir for pre-tokenized IDs")
    ap.add_argument("--max-prompt-tokens", type=int, default=4096)
    ap.add_argument("--min-completion-tokens", type=int, default=64)
    ap.add_argument("--max-completion-tokens", type=int, default=2048)
    ap.add_argument("--think-fraction", type=float, default=0.5)
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--target-tokens", type=int, default=10_000_000)
    ap.add_argument("--mask-token-id", type=int, default=MASK_TOKEN_ID)
    args = ap.parse_args()

    from transformers import AutoTokenizer  # local offline tooling only

    tok = AutoTokenizer.from_pretrained(args.tokenizer, trust_remote_code=True)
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
        print(f"Resuming: {len(done_ids)} records, {written_tokens:,} completion tokens already written.")

    prompts: List[dict] = []
    with args.prompts.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            item = json.loads(line)
            rid = str(item.get("id", idx))
            if rid in done_ids:
                continue
            item["_rid"] = rid
            prompts.append(item)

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

        resp = post_json(
            f"{args.base_url.rstrip('/')}/v1/completions",
            {
                "model": args.model,
                "prompt": prompt_str,
                "max_tokens": args.max_completion_tokens,
                "temperature": 0.0,
                "top_p": 1.0,
                "stream": False,
            },
        )
        text = resp["choices"][0]["text"]
        comp_ids = tok.encode(text, add_special_tokens=False)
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
    with args.output.open("a", encoding="utf-8") as out_f:
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.concurrency) as ex:
            futs = [ex.submit(run_one, it) for it in prompts]
            for fut in concurrent.futures.as_completed(futs):
                rec = fut.result()
                if rec is None:
                    continue
                out_f.write(json.dumps(rec, separators=(",", ":")) + "\n")
                out_f.flush()
                written_tokens += len(rec["completion_ids"])
                added += 1
                if added % 25 == 0:
                    dt = max(time.monotonic() - t0, 1e-3)
                    print(f"[{added} new] total_tokens={written_tokens:,}/{args.target_tokens:,} ({written_tokens/dt:.1f} tok/s)")
                if written_tokens >= args.target_tokens:
                    for pending_f in futs:
                        pending_f.cancel()
                    break

    print(f"Done: wrote {added} new records, total {written_tokens:,} completion tokens -> {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
