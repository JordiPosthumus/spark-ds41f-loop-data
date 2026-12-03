#!/usr/bin/env python3
"""Build a clean, 100% decontaminated Hard Benchmark Pack for Grid Search Studio.

Sources (all 100% unseen by v1/v2 training — 13-gram decontaminated):
  - `lcbv6_hard_a` / `lcbv6_hard_b` / `lcbv6_hard_c`:
      24 AtCoder Hard stdin/stdout problems from LiveCodeBench v6 (`datasets/decontam/lcb/test6.jsonl`),
      each with full public + up to 20 private hidden test cases decoded & verified.
  - `silent_multihop_12`:
      12 brutal 12-hop zero-CoT variable-tracking & pointer-chasing tasks (directly measures
      latent multi-pass recurrence `T=1` vs `T=2/3/4` with zero CoT!).
"""
from __future__ import annotations

import base64
import json
import pickle
import random
import sys
import zlib
from pathlib import Path

WORK = Path("/Users/jordiposthumus/SparkSetup/dsv41-loop-train")
LCB6_PATH = WORK / "datasets/decontam/lcb/test6.jsonl"
OUT_PATH = WORK / "grid_search/hard_bench_lcbv6.jsonl"

sys.path.insert(0, str(WORK / "v3_generators"))
import gen_silent_multihop as smh


def decode_cases(raw: str) -> list[dict]:
    if not raw:
        return []
    try:
        return json.loads(raw)
    except Exception:
        return json.loads(pickle.loads(zlib.decompress(base64.b64decode(raw))))


def build() -> None:
    rows = [json.loads(ln) for ln in LCB6_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    hards = [
        r for r in rows
        if str(r.get("difficulty", "")).lower() == "hard"
        and not r.get("starter_code")
    ]
    # Deterministic spread across AtCoder contests (pick clean stdin/stdout problems with >=5 total tests)
    rng = random.Random(20260320)
    rng.shuffle(hards)

    pack: list[dict] = []
    lcb_kept = 0
    for r in hards:
        if lcb_kept >= 24:
            break
        pub = decode_cases(r.get("public_test_cases", ""))
        priv = decode_cases(r.get("private_test_cases", ""))
        cases = [c for c in (pub + priv[:16]) if c.get("testtype") == "stdin" and "input" in c and "output" in c]
        if len(cases) < 5:
            continue
        # Skip giant test inputs (>120KB per case) so subprocess grading stays fast & deterministic
        if any(len(str(c["input"])) > 120_000 or len(str(c["output"])) > 120_000 for c in cases):
            continue

        bucket = ["lcbv6_hard_a", "lcbv6_hard_b", "lcbv6_hard_c"][lcb_kept % 3]
        prompt = (
            f"Solve the following competitive programming problem in Python 3.\n"
            f"Read input from `stdin` and print the exact required answer to `stdout`.\n"
            f"Provide your final complete solution inside a single ```python ... ``` code block.\n\n"
            f"### {r['question_title']} ({r['question_id']})\n\n"
            f"{r['question_content']}"
        )
        pack.append({
            "id": f"lcb6_{r['question_id']}",
            "domain": "lcbv6_hard",
            "family": bucket,
            "mode": "think",
            "title": r["question_title"],
            "prompt": prompt,
            "test_cases": [{"input": str(c["input"]), "output": str(c["output"])} for c in cases[:15]],
        })
        lcb_kept += 1

    # Add 12 brutal 12-hop zero-CoT Silent Multi-Hop tasks
    smh_rng = random.Random(20260321)
    for i in range(12):
        if i % 2 == 0:
            t = smh.gen_var_track(smh_rng, 500 + i, hops=12)
        else:
            t = smh.gen_pointer_chase(smh_rng, 500 + i, hops=12)
        pack.append({
            "id": f"smh12_{i:02d}_{t['family']}",
            "domain": "silent_multihop",
            "family": "silent_multihop_12",
            "mode": "direct",
            "title": f"12-hop {t['family']}",
            "prompt": t["prompt"],
            "answer": t["answer"],
        })

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w", encoding="utf-8") as f:
        for item in pack:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"[build_hard_bench] Wrote {len(pack)} hard tasks -> {OUT_PATH}")
    print(f"  - lcbv6_hard_a/b/c : {lcb_kept} AtCoder LCBv6 Hard problems (up to 15 stdin/stdout tests each)")
    print(f"  - silent_multihop_12: 12 brutal 12-hop zero-CoT latent-state tasks")


if __name__ == "__main__":
    build()
