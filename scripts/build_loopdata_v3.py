#!/usr/bin/env python3
"""Build the v3 Platinum Concise-Loop SFT Dataset (`loopdata_v3`).

Fixes all three silent footguns discovered in `tools/loop_data_build.py`:
  1. Preserves EXACT authentic `Reasoning Effort: {15, 25, 50, 75}` headers via `enc.row(..., effort=eff)`
     instead of silently bucketing single-turn traces into 50/75/100.
  2. Preserves `<think>...</think>` on Stock Thinking retention rows (`kind == "ret"`, `mode == "think"`),
     allowing a true 50/50 Direct + Thinking retention anchor (including verified Classic Literature!).
  3. Never silently strips `<think>` on overflow — drops cleanly if a row exceeds `--max-tokens`.
  4. Reuses existing cached `entries_v1` keys for the 150 Direct retention + 150 MIT `run_python` agent
     rows from `loopdata_v2/rows.clean.jsonl`, emitting `rows_new.npz` with ONLY the new rows to cache!

Target composition (~1,100 platinum MIT / Apache-2.0 / Public-Domain rows):
  - 500 certified bottom-5% (m=25 Wilks) hard traces (`v3_traces/v3_concise_traces.jsonl`) [sup, think]
  - 150 zero-CoT Silent Multi-Hop rows (`v3_generators/out/rows_silent_multihop.jsonl`)    [sup, direct]
  - 150 concise MIT multi-turn `run_python` agent rows (reused from `loopdata_v2`)         [sup, think]
  - 150 Direct UltraChat retention rows (reused from `loopdata_v2`)                        [ret, direct]
  -  60 Classic Literature concise-prose Thinking ret (`v3_traces/v3_classic_lit_ret.jsonl`) [ret, think]
  -  90 Clean practical UltraChat Thinking ret (`v3_traces/v3_stock_thinking_ret.jsonl`)   [ret, think]

License: MIT.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

WORK = Path("/Users/jordiposthumus/SparkSetup/dsv41-loop-train")
TRAINER_SRC = Path("/Users/jordiposthumus/SparkSetup/mlx-stq-trainer/src")
sys.path.insert(0, str(TRAINER_SRC))

from exl3_mlx import dsv41_turns as DT  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402


def _index_entries_pure(root: Path) -> set[str]:
    """Pure-Python index of cached boundary-20 entries by tokens_hex (zero MLX/Metal dependency)."""
    out: set[str] = set()
    if not root.is_dir():
        return out
    for ej in root.rglob("entry.json"):
        try:
            th = (json.loads(ej.read_text(encoding="utf-8")).get("key") or {}).get("tokens_hex")
            if th:
                out.add(th)
        except Exception:
            pass
    return out

FLUFF_RE = re.compile(
    r"\b(?:smoky quartz|crystal healing|chakra|astrology|horoscope|tarot|aura|"
    r"manifestation|reiki|zodiac|shopify|wordpress theme|parallax \d|seo keyword|"
    r"buy now|discount code|coupon|click here)\b",
    re.IGNORECASE,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").split("\n") if ln.strip()]


def _encode_single_turn(
    enc: Encoder,
    r: dict[str, Any],
    *,
    kind: str,
    source_tag: str,
    max_tokens: int,
    preserve_think: bool,
) -> dict[str, Any] | None:
    msgs = r.get("messages") or []
    user_msg = next((m.get("content") for m in msgs if m.get("role") == "user"), None)
    asst_msg = next((m for m in msgs if m.get("role") == "assistant"), None)
    if not user_msg or not asst_msg:
        return None
    answer = str(asst_msg.get("content") or "").strip()
    reasoning = asst_msg.get("reasoning_content") or asst_msg.get("reasoning")
    if not answer:
        return None

    if preserve_think:
        if not reasoning or not str(reasoning).strip():
            return None
        eff = r.get("effort")
        if eff is None:
            eff = (r.get("meta") or {}).get("effort")
        eff = int(eff) if eff is not None else 50
        ids, ls, info = enc.row(user_msg, answer, reasoning=str(reasoning), effort=eff)
    else:
        ids, ls, info = enc.row(user_msg, answer, reasoning=None, effort=None)

    if len(ids) - 1 > max_tokens:
        return None
    if len(ids) - ls < 2:
        return None

    return {
        "kind": kind,
        "source": source_tag,
        "src_id": str(r.get("id", "")),
        "input_ids": ids,
        "loss_start": ls,
        **info,
    }


def _is_clean_practical_ret(r: dict[str, Any]) -> bool:
    msgs = r.get("messages") or []
    if not msgs:
        return False
    prompt = str(msgs[0].get("content") or "")
    if FLUFF_RE.search(prompt):
        return False
    # Reject raw web-paste fragments that don't read like a clean prompt
    if prompt.startswith('"') or prompt.startswith("These instructions apply to"):
        return False
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description="Build loopdata_v3 with authentic effort tags & classic-lit retention")
    ap.add_argument("--tokenizer", default=str(WORK / "model"))
    ap.add_argument("--out", default=str(WORK / "loopdata_v3"))
    ap.add_argument("--entries-v1", default=str(WORK / "entries_v1"))
    ap.add_argument("--entries-extra", default=str(WORK / "entries_v3a"))
    ap.add_argument("--hard-traces", default=str(WORK / "v3_traces" / "v3_concise_traces.jsonl"))
    ap.add_argument("--silent-multihop", default=str(WORK / "v3_generators" / "out" / "rows_silent_multihop.jsonl"))
    ap.add_argument("--onpolicy-direct-multihop", default=str(WORK / "v3_traces" / "v3_onpolicy_direct_multihop.jsonl"))
    ap.add_argument("--classic-lit", default=str(WORK / "v3_traces" / "v3_classic_lit_ret.jsonl"))
    ap.add_argument("--stock-ret", default=str(WORK / "v3_traces" / "v3_stock_thinking_ret.jsonl"))
    ap.add_argument("--v2-clean", default=str(WORK / "loopdata_v2" / "rows.clean.jsonl"))
    ap.add_argument("--n-hard", type=int, default=500)
    ap.add_argument("--n-silent", type=int, default=0)
    ap.add_argument("--n-direct-multihop", type=int, default=48)
    ap.add_argument("--n-agent", type=int, default=130)
    ap.add_argument("--n-direct-ret", type=int, default=150)
    ap.add_argument("--n-classic-lit", type=int, default=60)
    ap.add_argument("--n-stock-ret", type=int, default=90)
    ap.add_argument("--strict-agent-e75", action="store_true", default=True)
    ap.add_argument("--max-tokens", type=int, default=10500)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    enc = Encoder(args.tokenizer)
    entries_v1 = Path(args.entries_v1)

    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"by_bucket": {}, "dropped_long": Counter(), "reused_entries_v1": 0}

    # 1. Certified bottom-5% hard order-statistics traces (sup, think, authentic effort 15/25/50/75)
    hard_raw = _read_jsonl(Path(args.hard_traces))
    rng.shuffle(hard_raw)
    n_hard = 0
    for r in hard_raw:
        if n_hard >= args.n_hard:
            break
        row = _encode_single_turn(enc, r, kind="sup", source_tag=r.get("source", "v3_hard"), max_tokens=args.max_tokens, preserve_think=True)
        if row is None:
            stats["dropped_long"]["hard"] += 1
            continue
        rows.append(row)
        n_hard += 1
    stats["by_bucket"]["v3_hard_order_stats"] = n_hard

    # 2. Zero-CoT Silent Multi-Hop (DEPRECATED — off-policy; default n_silent=0)
    n_smh = 0
    if args.n_silent > 0:
        smh_raw = _read_jsonl(Path(args.silent_multihop))
        rng.shuffle(smh_raw)
        for r in smh_raw:
            if n_smh >= args.n_silent:
                break
            row = _encode_single_turn(enc, r, kind="sup", source_tag="v3_silent_multihop", max_tokens=args.max_tokens, preserve_think=False)
            if row is None:
                stats["dropped_long"]["silent_multihop"] += 1
                continue
            rows.append(row)
            n_smh += 1
    stats["by_bucket"]["v3_silent_multihop"] = n_smh

    # 2b. 100% On-Policy Concise Direct Multi-Hop (Wilks shortest-of-8 in thinking=False mode)
    n_odmh = 0
    if args.n_direct_multihop > 0:
        odmh_raw = _read_jsonl(Path(args.onpolicy_direct_multihop))
        rng.shuffle(odmh_raw)
        for r in odmh_raw:
            if n_odmh >= args.n_direct_multihop:
                break
            row = _encode_single_turn(enc, r, kind="sup", source_tag="v3_onpolicy_direct_multihop", max_tokens=args.max_tokens, preserve_think=False)
            if row is None:
                stats["dropped_long"]["onpolicy_direct_multihop"] += 1
                continue
            rows.append(row)
            n_odmh += 1
    stats["by_bucket"]["v3_onpolicy_direct_multihop"] = n_odmh

    # 3. Classic Literature Concise-Prose Thinking Retention (ret, think, authentic e=25/50)
    lit_raw = _read_jsonl(Path(args.classic_lit))
    rng.shuffle(lit_raw)
    n_lit = 0
    for r in lit_raw:
        if n_lit >= args.n_classic_lit:
            break
        row = _encode_single_turn(enc, r, kind="ret", source_tag="v3_classic_lit_ret", max_tokens=args.max_tokens, preserve_think=True)
        if row is None:
            stats["dropped_long"]["classic_lit"] += 1
            continue
        rows.append(row)
        n_lit += 1
    stats["by_bucket"]["v3_classic_lit_ret"] = n_lit

    # 4. Clean Practical UltraChat Thinking Retention (ret, think, authentic e=50/75; fluff filtered!)
    sret_raw = [r for r in _read_jsonl(Path(args.stock_ret)) if _is_clean_practical_ret(r)]
    rng.shuffle(sret_raw)
    n_sret = 0
    for r in sret_raw:
        if n_sret >= args.n_stock_ret:
            break
        row = _encode_single_turn(enc, r, kind="ret", source_tag="v3_stock_thinking_ret", max_tokens=args.max_tokens, preserve_think=True)
        if row is None:
            stats["dropped_long"]["stock_ret"] += 1
            continue
        rows.append(row)
        n_sret += 1
    stats["by_bucket"]["v3_stock_thinking_ret"] = n_sret

    # 5 & 6. Reuse concise MIT run_python Agent rows + Direct Retention rows from loopdata_v2 (reusing entries_v1 + entries_v3a!)
    v2_rows = _read_jsonl(Path(args.v2_clean))
    v2_agents = [
        r for r in v2_rows
        if r.get("source") == "agent"
        and r.get("kind") == "sup"
        and len(r["input_ids"]) - 1 <= args.max_tokens
        and (not args.strict_agent_e75 or (r.get("effort") == 75 and r.get("origin") != "leetcode_agent_ring2"))
    ]
    v2_agents.sort(key=lambda r: len(r["input_ids"]))  # prefer the most concise verified agent trajectories
    chosen_agents = v2_agents[: args.n_agent]

    v2_direct_ret = [r for r in v2_rows if r.get("kind") == "ret" and r.get("mode") == "direct"]
    rng.shuffle(v2_direct_ret)
    chosen_dret = v2_direct_ret[: args.n_direct_ret]

    idx_v1 = _index_entries_pure(entries_v1)
    if args.entries_extra:
        idx_v1 |= _index_entries_pure(Path(args.entries_extra))
    reused_rows: list[dict[str, Any]] = [dict(r) for r in (chosen_agents + chosen_dret)]

    stats["by_bucket"]["v2_mit_agent_concise"] = len(chosen_agents)
    stats["by_bucket"]["v2_direct_ret"] = len(chosen_dret)

    all_rows = rows + reused_rows
    rng.shuffle(all_rows)

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"Output dir {out} already exists (pass --overwrite to replace).")
    out.mkdir(parents=True, exist_ok=True)

    npz_new: dict[str, np.ndarray] = {}
    seen_hash: dict[str, str] = {}
    for i, r in enumerate(all_rows):
        r["id"] = f"v3_{i:06d}"
        hx = np.asarray(r["input_ids"][:-1], "<i8").tobytes().hex()
        r["key"] = seen_hash.setdefault(hx, r["id"])
        if r["key"] == r["id"]:
            if hx in idx_v1:
                stats["reused_entries_v1"] += 1
            else:
                npz_new[f"row_{r['id']}"] = np.asarray(r["input_ids"][:-1], np.int64)

    with (out / "rows.jsonl").open("w", encoding="utf-8") as f:
        for r in all_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    np.savez(out / "rows_new.npz", **npz_new)
    (out / "keys_new.txt").write_text("\n".join(k[4:] for k in npz_new) + "\n", encoding="utf-8")

    lens = np.array([len(r["input_ids"]) - 1 for r in all_rows], dtype=np.int64)
    eff_counts = Counter(str(r.get("effort")) for r in all_rows)
    kind_mode = Counter(f"{r['kind']}:{r['mode']}" for r in all_rows)
    sup_tok = sum(
        sum(r["loss_mask"]) if "loss_mask" in r else len(r["input_ids"]) - r["loss_start"]
        for r in all_rows
        if r["kind"] == "sup"
    )
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    man = {
        "rows": len(all_rows),
        "new_entries_to_cache": len(npz_new),
        "reused_entries_v1": stats["reused_entries_v1"],
        "by_bucket": stats["by_bucket"],
        "dropped_long": dict(stats["dropped_long"]),
        "kind_mode": dict(kind_mode),
        "effort_counts": dict(eff_counts),
        "tokens": {
            "median": int(np.median(lens)),
            "p90": int(np.percentile(lens, 90)),
            "max": int(lens.max()),
            "total": int(lens.sum()),
        } if len(lens) else {},
        "supervised_tokens": int(sup_tok),
        "est_new_entry_gb": round(sum(len(v) for v in npz_new.values()) * DT.ENTRY_BYTES_PER_TOKEN / 1e9, 1),
        "rows_sha256": sha(out / "rows.jsonl"),
        "tokenizer_sha256": sha(enc.path),
    }
    (out / "manifest.json").write_text(json.dumps(man, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(man, indent=2))


if __name__ == "__main__":
    main()
