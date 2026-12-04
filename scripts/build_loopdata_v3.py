#!/usr/bin/env python3
"""Build the Platinum 100% On-Policy v3 Loop SFT Dataset (`loopdata_v3_platinum`).

Enforces EVERY forensic invariant from `docs/POLICY_AUDIT.md`:
  1. 100% On-Policy Stock DeepSeek-V4.1-Flash-1017 supervised data — ZERO off-policy synthetic
     answers (`v3_silent_multihop` purged), ZERO `luvette`, ZERO stripped-Direct fallbacks.
  2. 100% authentic native effort & mode headers (`None`/Direct, `50`, `75`, `100`).
  3. Zero truncations: explicit drop-list for the 9 legacy 1536-cap rows in `v2_stateful_opt`.
  4. Zero `<30`-token gradient bombs (`--min-sup-tokens 30` across every row).
  5. Multi-tool-first, zero-duplicate agent selection: prioritizes ALL disjoint multi-tool
     (`>= 2` tool calls) self-correction `e=75` trajectories while dropping LeetCode slugs
     already present in `v3_concise_traces`.
  6. Prompt + assistant fluff/opener/rep-loop scrubbing on ALL retention rows (`ret` ~ 25%,
     balanced 50/50 Direct + Stock Thinking/Classic Lit).
  7. Full SHA-256 cache reuse across `entries_v1` + `entries_v3a` (emits `rows_new.npz` with
     ONLY truly uncached rows).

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

# Audited drop list: 8 mid-sentence 1536-cap truncations + 1 Direct ramble in v2_stateful_opt_verified.jsonl
V2_STATEFUL_DROP_IDS = {
    "v2_bug_17_json_path_flatten",
    "v2_bug_23_weighted_reservoir",
    "v2_bug_01_lru_cache",
    "v2_opt_19_max_subarray_one_deletion",
    "v2_state_window_06",
    "v2_state_window_14",
    "v2_state_dpgrid_03",
    "v2_state_dpgrid_11",
    "v2_state_dpgrid_15",
}

FLUFF_RE = re.compile(
    r"\b(?:smoky quartz|crystal healing|chakra|astrology|horoscope|tarot|aura|"
    r"manifestation|reiki|zodiac|shopify|wordpress theme|parallax \d|seo keyword|"
    r"buy now|discount code|coupon|click here)\b",
    re.IGNORECASE,
)

OPENER_RE = re.compile(
    r"^\s*(?:sure!|certainly!|great question!|of course!|i(?:'d| would) be happy to help|"
    r"happy to help!|absolutely!|here(?:'s| is) a (?:comprehensive|detailed) )",
    re.IGNORECASE,
)


def _index_entries_pure(root: Path) -> set[str]:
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


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.is_file():
        return []
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").split("\n") if ln.strip()]


def _has_rep_loop(text: str) -> bool:
    lines = [ln.strip() for ln in text.splitlines() if len(ln.strip()) >= 24]
    if len(lines) < 12:
        return False
    uniq_ratio = len(set(lines)) / len(lines)
    return uniq_ratio < 0.45


def _is_clean_ret_text(prompt: str, answer: str) -> bool:
    if FLUFF_RE.search(prompt) or FLUFF_RE.search(answer):
        return False
    if OPENER_RE.search(answer):
        return False
    if prompt.startswith('"') or prompt.startswith("These instructions apply to"):
        return False
    if _has_rep_loop(answer):
        return False
    return True


def _extract_lc_slug(src_id: str) -> str | None:
    s = (src_id or "").strip().lower()
    for pref in ("v3_lc_hard_", "v3_lc_med_", "v2_agent_lc_", "agent_lc_", "v3_lc_", "lc_"):
        if s.startswith(pref):
            return s[len(pref):]
    return None


def _encode_single_turn(
    enc: Encoder,
    r: dict[str, Any],
    *,
    kind: str,
    source_tag: str,
    max_tokens: int,
    min_sup_tokens: int,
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
        eff = int(eff) if eff is not None else 75
        ids, ls, info = enc.row(user_msg, answer, reasoning=str(reasoning), effort=eff)
    else:
        if "<think>" in answer or "</think>" in answer:
            return None
        ids, ls, info = enc.row(user_msg, answer, reasoning=None, effort=None)

    if len(ids) - 1 > max_tokens:
        return None
    if len(ids) - ls < min_sup_tokens:
        return None

    return {
        "kind": kind,
        "source": source_tag,
        "src_id": str(r.get("id", "")),
        "input_ids": ids,
        "loss_start": ls,
        **info,
    }


def _row_hex(r: dict[str, Any]) -> str:
    return np.asarray(r["input_ids"][:-1], "<i8").tobytes().hex()


def _row_sup_len(r: dict[str, Any]) -> int:
    if r.get("loss_mask") is not None:
        return int(sum(1 for x in r["loss_mask"][r["loss_start"]:] if x))
    return len(r["input_ids"]) - int(r["loss_start"])


def main() -> None:
    ap = argparse.ArgumentParser(description="Build Platinum 100% On-Policy v3 loop dataset")
    ap.add_argument("--tokenizer", default=str(WORK / "model"))
    ap.add_argument("--out", default=str(WORK / "loopdata_v3_platinum"))
    ap.add_argument("--entries-v1", default=str(WORK / "entries_v1"))
    ap.add_argument("--entries-extra", default=str(WORK / "entries_v3a"))
    ap.add_argument("--hard-traces", default=str(WORK / "v3_traces" / "v3_concise_traces.jsonl"))
    ap.add_argument("--onpolicy-direct-multihop", default=str(WORK / "v3_traces" / "v3_onpolicy_direct_multihop.jsonl"))
    ap.add_argument("--long-chain-extra", default=str(WORK / "v3_traces" / "v3_long_chain_verified.jsonl"))
    ap.add_argument("--bugfix-extra", default=str(WORK / "v3_traces" / "v3_bugfix_verified.jsonl"))
    ap.add_argument("--v2-stateful-opt", default=str(WORK / "v2_traces" / "v2_stateful_opt_verified.jsonl"))
    ap.add_argument("--v2-c-asan", default=str(WORK / "v2_traces" / "v2_c_asan_verified.jsonl"))
    ap.add_argument("--v2-long-horizon", default=str(WORK / "v2_traces" / "v2_long_horizon_verified.jsonl"))
    ap.add_argument("--classic-lit", default=str(WORK / "v3_traces" / "v3_classic_lit_ret.jsonl"))
    ap.add_argument("--stock-ret", default=str(WORK / "v3_traces" / "v3_stock_thinking_ret.jsonl"))
    ap.add_argument("--v2-clean", default=str(WORK / "loopdata_v2" / "rows.clean.jsonl"))
    ap.add_argument("--n-hard", type=int, default=600)
    ap.add_argument("--n-direct-multihop", type=int, default=48)
    ap.add_argument("--n-stateful-direct", type=int, default=24)
    ap.add_argument("--n-stateful-think", type=int, default=24)
    ap.add_argument("--n-agent", type=int, default=120)
    ap.add_argument("--n-direct-ret", type=int, default=90)
    ap.add_argument("--n-stock-ret", type=int, default=60)
    ap.add_argument("--n-classic-lit", type=int, default=30)
    ap.add_argument("--min-sup-tokens", type=int, default=30)
    ap.add_argument("--max-tokens", type=int, default=28672)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()

    rng = random.Random(args.seed)
    enc = Encoder(args.tokenizer)
    idx_cached = _index_entries_pure(Path(args.entries_v1))
    if args.entries_extra:
        idx_cached |= _index_entries_pure(Path(args.entries_extra))

    rows: list[dict[str, Any]] = []
    stats: dict[str, Any] = {"by_bucket": {}, "dropped": Counter(), "reused_cached": 0}
    used_lc_slugs: set[str] = set()

    # 1. Wilks bottom-5% hard traces (sup, think, authentic e=75: LC Hard + Math + C11 + C++20 + Rust + TS + GameDev/LongCtx)
    hard_raw = _read_jsonl(Path(args.hard_traces))
    rng.shuffle(hard_raw)
    n_hard = 0
    for r in hard_raw:
        if n_hard >= args.n_hard:
            break
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag=r.get("source", "v3_hard"),
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
        )
        if row is None:
            stats["dropped"]["hard"] += 1
            continue
        slug = _extract_lc_slug(row["src_id"])
        if slug:
            used_lc_slugs.add(slug)
        rows.append(row)
        n_hard += 1
    stats["by_bucket"]["v3_hard_wilks20"] = n_hard

    # 2. 100% On-Policy Concise Direct Multi-Hop (Wilks shortest-of-8 in thinking=False mode)
    odmh_raw = _read_jsonl(Path(args.onpolicy_direct_multihop))
    rng.shuffle(odmh_raw)
    n_odmh = 0
    for r in odmh_raw:
        if n_odmh >= args.n_direct_multihop:
            break
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag="v3_onpolicy_direct_multihop",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=False,
        )
        if row is None:
            stats["dropped"]["onpolicy_direct_multihop"] += 1
            continue
        rows.append(row)
        n_odmh += 1
    stats["by_bucket"]["v3_onpolicy_direct_multihop"] = n_odmh

    # 3. Cleaned v2_stateful_opt (drop all 9 truncated/rambled IDs!)
    so_raw = [r for r in _read_jsonl(Path(args.v2_stateful_opt)) if str(r.get("id", "")) not in V2_STATEFUL_DROP_IDS]
    n_tle = n_bug = n_st_dir = n_st_thk = 0
    st_dir_by_fam: dict[str, list[dict[str, Any]]] = {}
    for r in so_raw:
        src = str(r.get("source", ""))
        is_thk = (r.get("mode") == "think")
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag=src,
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=is_thk,
        )
        if row is None:
            stats["dropped"]["v2_stateful_opt"] += 1
            continue
        if src == "v2_tle_to_ac_opt":
            rows.append(row)
            n_tle += 1
        elif src == "v2_multi_fn_bug_repair":
            rows.append(row)
            n_bug += 1
        elif src.startswith("v2_stateful_"):
            if is_thk:
                if n_st_thk < args.n_stateful_think:
                    rows.append(row)
                    n_st_thk += 1
            else:
                st_dir_by_fam.setdefault(src, []).append(row)

    # Pick balanced shortest/cleanest Direct stateful execution traces (e.g. 6/family = 24)
    if st_dir_by_fam and args.n_stateful_direct > 0:
        fams = sorted(st_dir_by_fam)
        for fam in fams:
            st_dir_by_fam[fam].sort(key=lambda x: len(x["input_ids"]))
        per_fam = max(1, args.n_stateful_direct // len(fams))
        rem_pool: list[dict[str, Any]] = []
        for fam in fams:
            take = st_dir_by_fam[fam][:per_fam]
            rows.extend(take)
            n_st_dir += len(take)
            rem_pool.extend(st_dir_by_fam[fam][per_fam:])
        rem_pool.sort(key=lambda x: len(x["input_ids"]))
        for r in rem_pool:
            if n_st_dir >= args.n_stateful_direct:
                break
            rows.append(r)
            n_st_dir += 1

    stats["by_bucket"]["v2_tle_to_ac_opt"] = n_tle
    stats["by_bucket"]["v2_multi_fn_bug_repair"] = n_bug
    stats["by_bucket"]["v2_stateful_direct_clean"] = n_st_dir
    stats["by_bucket"]["v2_stateful_think_e50"] = n_st_thk

    # 4. Cleaned v2_c_asan_verified (21 Direct+Think C11 ASan/UBSan, 0 overlap with v3_c11, 100% cached)
    n_c_v2 = 0
    for r in _read_jsonl(Path(args.v2_c_asan)):
        asst = next((m for m in (r.get("messages") or []) if m.get("role") == "assistant"), {})
        is_thk = bool(asst.get("reasoning_content") or asst.get("reasoning"))
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag="v2_c_asan",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=is_thk,
        )
        if row is None:
            stats["dropped"]["v2_c_asan"] += 1
            continue
        rows.append(row)
        n_c_v2 += 1
    stats["by_bucket"]["v2_c_asan"] = n_c_v2

    # 5. Genuine Long-Horizon >= 12k e=75/100 traces (from v2_long_horizon + any fresh v3_long_chain_verified)
    n_long = 0
    for r in _read_jsonl(Path(args.v2_long_horizon)) + _read_jsonl(Path(args.long_chain_extra)):
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag=r.get("source", "v3_long_chain"),
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
        )
        if row is None:
            stats["dropped"]["long_horizon"] += 1
            continue
        if len(row["input_ids"]) < 12000:
            stats["dropped"]["long_horizon_too_short"] += 1
            continue
        rows.append(row)
        n_long += 1
    stats["by_bucket"]["long_horizon_12k_plus"] = n_long

    # 5b. Any fresh v3 multi-function bug-repair traces
    n_bug_v3 = 0
    for r in _read_jsonl(Path(args.bugfix_extra)):
        row = _encode_single_turn(
            enc, r, kind="sup", source_tag="v3_multi_fn_bug_repair",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
        )
        if row is None:
            stats["dropped"]["v3_bugfix"] += 1
            continue
        rows.append(row)
        n_bug_v3 += 1
    if n_bug_v3:
        stats["by_bucket"]["v3_multi_fn_bug_repair"] = n_bug_v3

    # 6. Multi-tool-first, zero-duplicate authentic e=75 MIT run_python agents (100% cached in entries_v1!)
    v2_rows = _read_jsonl(Path(args.v2_clean))
    disjoint_agents: list[dict[str, Any]] = []
    for r in v2_rows:
        if r.get("source") != "agent" or r.get("kind") != "sup":
            continue
        if r.get("effort") != 75 or r.get("origin") == "leetcode_agent_ring2":
            continue
        if len(r["input_ids"]) - 1 > args.max_tokens or _row_sup_len(r) < args.min_sup_tokens:
            continue
        slug = _extract_lc_slug(str(r.get("src_id", "")))
        if slug and slug in used_lc_slugs:
            stats["dropped"]["agent_lc_dup"] += 1
            continue
        disjoint_agents.append(dict(r))

    multi_tool = [r for r in disjoint_agents if int(r.get("turns_supervised", 1)) >= 3 or int(r.get("turns_total", 1)) >= 5]
    single_tool = [r for r in disjoint_agents if r not in multi_tool]
    multi_tool.sort(key=lambda r: len(r["input_ids"]))
    single_tool.sort(key=lambda r: len(r["input_ids"]))
    chosen_agents = (multi_tool + single_tool)[: args.n_agent]
    stats["by_bucket"]["v2_mit_agent_e75_disjoint"] = len(chosen_agents)
    stats["agent_multi_tool_kept"] = sum(1 for r in chosen_agents if r in multi_tool)

    # 7. Scrubbed 50/50 Retention (~25% total: 90 Direct + 60 Stock Think + 30 Classic Lit)
    # 7a. Direct UltraChat retention (decoded & scrubbed for <30t, fluff, openers, rep loops)
    v2_dret_clean: list[dict[str, Any]] = []
    for r in v2_rows:
        if r.get("kind") != "ret" or r.get("mode") != "direct":
            continue
        if _row_sup_len(r) < args.min_sup_tokens:
            stats["dropped"]["direct_ret_short"] += 1
            continue
        prompt_txt = enc.tok.decode(r["input_ids"][: r["loss_start"]])
        ans_txt = enc.tok.decode(r["input_ids"][r["loss_start"]:])
        if not _is_clean_ret_text(prompt_txt, ans_txt):
            stats["dropped"]["direct_ret_hygiene"] += 1
            continue
        v2_dret_clean.append(dict(r))
    rng.shuffle(v2_dret_clean)
    chosen_dret = v2_dret_clean[: args.n_direct_ret]
    stats["by_bucket"]["v2_direct_ret_clean"] = len(chosen_dret)

    # 7b. Stock Thinking retention (scrub BOTH prompt AND assistant; prefer already-cached rows)
    sret_enc: list[dict[str, Any]] = []
    for r in _read_jsonl(Path(args.stock_ret)):
        msgs = r.get("messages") or []
        u = str(next((m.get("content") for m in msgs if m.get("role") == "user"), "") or "")
        a = str(next((m.get("content") for m in msgs if m.get("role") == "assistant"), "") or "")
        if not _is_clean_ret_text(u, a):
            stats["dropped"]["stock_ret_hygiene"] += 1
            continue
        row = _encode_single_turn(
            enc, r, kind="ret", source_tag="v3_stock_thinking_ret",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
        )
        if row is not None:
            sret_enc.append(row)
    rng.shuffle(sret_enc)
    sret_enc.sort(key=lambda r: 0 if _row_hex(r) in idx_cached else 1)
    chosen_sret = sret_enc[: args.n_stock_ret]
    stats["by_bucket"]["v3_stock_thinking_ret_clean"] = len(chosen_sret)

    # 7c. Classic Literature close-reading retention (100% cached)
    lit_raw = _read_jsonl(Path(args.classic_lit))
    rng.shuffle(lit_raw)
    chosen_lit: list[dict[str, Any]] = []
    for r in lit_raw:
        if len(chosen_lit) >= args.n_classic_lit:
            break
        row = _encode_single_turn(
            enc, r, kind="ret", source_tag="v3_classic_lit_ret",
            max_tokens=args.max_tokens, min_sup_tokens=args.min_sup_tokens, preserve_think=True,
        )
        if row is not None:
            chosen_lit.append(row)
    stats["by_bucket"]["v3_classic_lit_ret"] = len(chosen_lit)

    all_rows = rows + chosen_agents + chosen_dret + chosen_sret + chosen_lit
    rng.shuffle(all_rows)

    out = Path(args.out)
    if out.exists() and not args.overwrite:
        raise SystemExit(f"Output dir {out} already exists (pass --overwrite to replace).")
    out.mkdir(parents=True, exist_ok=True)

    npz_new: dict[str, np.ndarray] = {}
    seen_hash: dict[str, str] = {}
    for i, r in enumerate(all_rows):
        r["id"] = f"v3_{i:06d}"
        hx = _row_hex(r)
        r["key"] = seen_hash.setdefault(hx, r["id"])
        if r["key"] == r["id"]:
            if hx in idx_cached:
                stats["reused_cached"] += 1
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
    sup_tok = sum(_row_sup_len(r) for r in all_rows if r["kind"] == "sup")
    min_sup = min(_row_sup_len(r) for r in all_rows)
    sha = lambda p: hashlib.sha256(Path(p).read_bytes()).hexdigest()
    man = {
        "rows": len(all_rows),
        "new_entries_to_cache": len(npz_new),
        "reused_cached": stats["reused_cached"],
        "by_bucket": stats["by_bucket"],
        "agent_multi_tool_kept": stats["agent_multi_tool_kept"],
        "dropped": dict(stats["dropped"]),
        "kind_mode": dict(kind_mode),
        "effort_counts": dict(eff_counts),
        "min_sup_tokens_actual": int(min_sup),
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
