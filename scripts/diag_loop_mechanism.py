#!/usr/bin/env python3
"""Zero-Retrain 7-Condition Loop Mechanism Diagnostic on Strictly Uncontaminated Held-Out Rows.

Evaluates any trained `LoopModel` checkpoint(s) on the EXACT SAME strictly uncontaminated held-out
rows (filtering out every row present in Platinum's training set) across 7 conditions:
  1. stock_t1       : Stock DeepSeek-V4.1-Flash (T=1, no LoRA)
  2. same_lora_t1   : Control (core+coda LoRA ON, gs=0, gm=0 == zero_loop at any T)
  3. anchor_only_t2 : gs=0, a[:D]=0 (anchor-only input adapter, no s_0 carry)
  4. gs_only_t2     : gm=0, learned gs ON (pure state carry, zero entry.b mixer noise!)
  5. gm_only_t2     : gs=0, learned gm/a/b ON (pure entry mixer, zero direct gs carry)
  6. loop2          : Full learned T=2
  7. loop3          : Full learned T=3

Reports paired per-row mean, SE, 95% paired bootstrap CI, and win/loss counts for every contrast,
plus exact entry weight diagnostics (||b||, cos(b, b0), gs/gm distribution).
"""
from __future__ import annotations

import argparse
import json
import os
import random
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

TRAINER_SRC = Path("./mlx-stq-trainer/src")
sys.path.insert(0, str(TRAINER_SRC))

from exl3_mlx import block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as LS  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402


def gs_only_loop(loop: dict[str, Any]) -> dict[str, Any]:
    out = dict(loop)
    out["entry"] = {
        q: dict(e, gm=mx.zeros(e["gm"].shape, dtype=mx.float32))
        for q, e in loop["entry"].items()
    }
    return out


def gm_only_loop(loop: dict[str, Any]) -> dict[str, Any]:
    out = dict(loop)
    out["entry"] = {
        q: dict(e, gs=mx.zeros(e["gs"].shape, dtype=mx.float32))
        for q, e in loop["entry"].items()
    }
    return out


def per_row_nlls(
    model: LP.LoopModel,
    rows: list[dict[str, Any]],
    *,
    depth: int,
    scale: float,
    pass_tokens: int,
    control_t1: bool = False,
    ablate=None,
) -> list[float]:
    none_lora = {L: {} for L in model.layers}
    keep_p, keep_loop, keep_ctl = model.passes, model.loop, model.control
    if ablate is not None:
        model.set_loop(ablate(keep_loop))
    if control_t1:
        model.control = True
        model.passes = 1
    else:
        model.control = False
        model.passes = depth
    out: list[float] = []
    try:
        for grp in LS.pass_groups(rows, 2, pass_tokens):
            for r, lp in zip(grp, model.logprobs_batched(grp, none_lora, scale)):
                arr = np.asarray(lp, np.float64)
                ls = int(r["loss_start"])
                if r.get("loss_mask") is not None:
                    sel = np.asarray(r["loss_mask"][ls:], bool)
                    arr = arr[sel]
                out.append(float(-np.mean(arr)))
    finally:
        model.passes = keep_p
        model.control = keep_ctl
        if ablate is not None:
            model.set_loop(keep_loop)
    return out


def paired_stats(base_nlls: list[float], cand_nlls: list[float], n_boot: int = 10000) -> dict[str, Any]:
    """Positive gain = base_nll - cand_nll > 0 (candidate has LOWER loss)."""
    diffs = [b - c for b, c in zip(base_nlls, cand_nlls)]
    n = len(diffs)
    mean = statistics.mean(diffs)
    se = (statistics.stdev(diffs) / (n ** 0.5)) if n > 1 else 0.0
    wins = sum(1 for d in diffs if d > 0)
    losses = sum(1 for d in diffs if d < 0)
    rng = random.Random(42)
    boots = sorted(statistics.mean(diffs[rng.randrange(n)] for _ in range(n)) for _ in range(n_boot))
    lo, hi = boots[int(0.025 * n_boot)], boots[min(n_boot - 1, int(0.975 * n_boot))]
    p2 = min(1.0, 2.0 * min(sum(1 for x in boots if x <= 0) / n_boot, sum(1 for x in boots if x >= 0) / n_boot))
    return {
        "gain": round(mean, 6),
        "se": round(se, 6),
        "ci95": [round(lo, 6), round(hi, 6)],
        "p_boot": round(p2, 4),
        "wins": wins,
        "losses": losses,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pack", default="./model")
    ap.add_argument("--entries", default="./entries_v3b,./entries_v3a,./entries_v1")
    ap.add_argument("--val-rows-file", default="./loopdata_v3_macdaddy/rows.clean.jsonl")
    ap.add_argument("--exclude-train-file", default="./loopdata_v3_platinum/rows.clean.jsonl")
    ap.add_argument("--val-slice", type=int, default=48)
    ap.add_argument("--ckpts", required=True, help="Comma-separated label=ckpt_dir pairs")
    ap.add_argument("--scale", type=float, default=2.0)
    ap.add_argument("--pass-tokens", type=int, default=16384)
    ap.add_argument("--out", default="./runs/diag_loop_mechanism.json")
    args = ap.parse_args()

    mx.set_cache_limit(int(32 * 1e9))
    _tcg = float(os.environ.get("EXL3_TRAIN_CACHE_GB", "64"))
    if _tcg > 0:
        block.set_fast(prefetch=4, lazy_decode=True, expert_f32=False, expert_cache_gb=_tcg, compile=True)

    idx = T.index_entries(*[Path(x.strip()) for x in args.entries.split(",") if x.strip()])
    plat_sup = [
        json.loads(ln) for ln in Path(args.exclude_train_file).read_text().splitlines()
        if ln.strip() and json.loads(ln).get("kind", "sup") == "sup"
    ]
    plat_train_keys = {tuple(r["input_ids"]) for r in plat_sup[args.val_slice:]}

    all_val_sup = [
        json.loads(ln) for ln in Path(args.val_rows_file).read_text().splitlines()
        if ln.strip() and json.loads(ln).get("kind", "sup") == "sup"
    ][:args.val_slice]

    clean_rows, leaked_rows = [], []
    for r in all_val_sup:
        hx = np.asarray(r["input_ids"][:-1], "<i8").tobytes().hex()
        e = idx.get(hx)
        if e is None:
            continue
        r["entry"] = e
        if tuple(r["input_ids"]) in plat_train_keys:
            leaked_rows.append(r)
        else:
            clean_rows.append(r)

    print(f"[diag] Uncontaminated val rows: {len(clean_rows)} | Leaked from Platinum train: {len(leaked_rows)}", flush=True)
    eval_rows = clean_rows

    ckpt_specs = []
    for item in args.ckpts.split(","):
        lbl, pth = item.split("=", 1)
        ckpt_specs.append((lbl.strip(), Path(pth.strip())))

    # Load model once using first checkpoint's spec, reuse weights across all checkpoints
    first_spec, first_loop = LP.load_loop(ckpt_specs[0][1] / "loop")
    model = LP.LoopModel(args.pack, first_spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    model.keep_ffn_side = False
    model.keep_attn_side = False
    model.set_loop(first_loop)

    t0 = time.perf_counter()
    stock_nlls = per_row_nlls(model, eval_rows, depth=1, scale=args.scale, pass_tokens=args.pass_tokens)
    print(f"[diag] stock_t1 mean={statistics.mean(stock_nlls):.5f} ({time.perf_counter() - t0:.1f}s)", flush=True)

    results: dict[str, Any] = {
        "n_uncontaminated": len(eval_rows),
        "n_leaked_excluded": len(leaked_rows),
        "stock_t1_mean": round(statistics.mean(stock_nlls), 6),
        "checkpoints": {},
    }

    for lbl, cdir in ckpt_specs:
        tc0 = time.perf_counter()
        spec, lp = LP.load_loop(cdir / "loop")
        model.spec = spec
        model.set_loop(lp)

        # Weight diagnostics
        e1 = lp["entry"][1]
        gs1 = np.asarray(e1["gs"], np.float32)
        gm1 = np.asarray(e1["gm"], np.float32)
        b1 = np.asarray(e1["b"], np.float32)
        wdiag = {
            "b_init_scale": float(getattr(spec, "b_init_scale", 0.0)),
            "b1_norm": round(float(np.linalg.norm(b1)), 3),
            "gs1_tanh_mean_abs": round(float(np.mean(np.abs(np.tanh(gs1)))), 5),
            "gs1_neg_frac": round(float(np.mean(gs1 < 0)), 3),
            "gm1_mean_abs": round(float(np.mean(np.abs(gm1))), 5),
            "gm1_neg_frac": round(float(np.mean(gm1 < 0)), 3),
        }

        ctl = per_row_nlls(model, eval_rows, depth=1, scale=args.scale, pass_tokens=args.pass_tokens, control_t1=True)
        anc = per_row_nlls(model, eval_rows, depth=2, scale=args.scale, pass_tokens=args.pass_tokens,
                           ablate=lambda x: LP.anchor_only_loop(x, delta_rms_match=bool(spec.delta_rms_match)))
        gso = per_row_nlls(model, eval_rows, depth=2, scale=args.scale, pass_tokens=args.pass_tokens, ablate=gs_only_loop)
        gmo = per_row_nlls(model, eval_rows, depth=2, scale=args.scale, pass_tokens=args.pass_tokens, ablate=gm_only_loop)
        lp2 = per_row_nlls(model, eval_rows, depth=2, scale=args.scale, pass_tokens=args.pass_tokens)
        lp3 = per_row_nlls(model, eval_rows, depth=3, scale=args.scale, pass_tokens=args.pass_tokens) if spec.passes >= 3 else None

        rec: dict[str, Any] = {
            "weights": wdiag,
            "means": {
                "stock_t1": round(statistics.mean(stock_nlls), 6),
                "same_lora_t1": round(statistics.mean(ctl), 6),
                "anchor_only_t2": round(statistics.mean(anc), 6),
                "gs_only_t2": round(statistics.mean(gso), 6),
                "gm_only_t2": round(statistics.mean(gmo), 6),
                "loop2": round(statistics.mean(lp2), 6),
                "loop3": round(statistics.mean(lp3), 6) if lp3 else None,
            },
            "vs_same_lora_t1": {
                "anchor_only_t2": paired_stats(ctl, anc),
                "gs_only_t2": paired_stats(ctl, gso),
                "gm_only_t2": paired_stats(ctl, gmo),
                "loop2": paired_stats(ctl, lp2),
                "loop3": paired_stats(ctl, lp3) if lp3 else None,
            },
            "state_gain_vs_anchor_only_t2": {
                "loop2": paired_stats(anc, lp2),
                "gs_only_t2": paired_stats(anc, gso),
            },
            "wall_s": round(time.perf_counter() - tc0, 1),
        }
        results["checkpoints"][lbl] = rec
        print(f"\n=== {lbl} ({rec['wall_s']}s) ===", flush=True)
        print(json.dumps(rec, indent=2), flush=True)

    Path(args.out).write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\n[diag] Saved -> {args.out}", flush=True)


if __name__ == "__main__":
    main()
