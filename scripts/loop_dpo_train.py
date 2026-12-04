#!/usr/bin/env python3
"""Standalone On-Policy Length-Normalized DPO + RPO + KL Polish for Looped DeepSeek-V4.1.

Zero edits to upstream `jasontitus/mlx-stq-trainer`: imports `LoopModel`, `head_ce_kl`,
`teacher_topk`, and `clip_and_adam_groups` directly and resumes from any trained SFT
checkpoint (e.g., `runs/v3_concise_coda2/step-000600`).

Exact objective on each prompt-matched (chosen y+, rejected y-) pair at depth T in {2..max_train_passes}:
    delta_pos = mean_t [ log pi_theta(y+_t | x) - log pi_ref(y+_t | x) ]
    delta_neg = mean_t [ log pi_theta(y-_t | x) - log pi_ref(y-_t | x) ]
    margin    = delta_pos - delta_neg
    L_dpo     = -log sigmoid(beta * margin)
    L_total   = L_dpo + lam_rpo * NLL(y+) + 0.5 * lam_kl * (KL(y+) + KL(y-))

Where:
  - pi_ref is the frozen Stock T=1 model computed FOR FREE from boundary-20 state s_0
    through the frozen coda (`LoopModel.teacher_states`) — zero extra reference-model RAM!
  - Length normalization (mean log-prob ratio) ensures the negative gradient targets per-token
    rumination / dead-end / failure patterns rather than blindly penalizing length.
  - lam_rpo (RPO / Pang et al. 2024) anchors chosen log-prob so both y+ and y- cannot drop together.
  - Sparse top-k KL anchor + optional retention rows preserve general prose and stopping calibration.

License: MIT.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import mlx.core as mx
import numpy as np

TRAINER_SRC = Path("/Users/jordiposthumus/SparkSetup/mlx-stq-trainer/src")
sys.path.insert(0, str(TRAINER_SRC))

from exl3_mlx import block  # noqa: E402
from exl3_mlx import loop as LP  # noqa: E402
from exl3_mlx import loop_sft as LS  # noqa: E402
from exl3_mlx import stqtrain as T  # noqa: E402
from exl3_mlx.dsv41_chat import Encoder  # noqa: E402


@dataclass
class DPOConfig:
    steps: int = 80
    pairs_per_step: int = 2
    max_train_passes: int = 4
    t2_prob: float = 0.55
    beta: float = 2.0        # length-normalized DPO temperature (SimPO/RPO range: 1.5 - 3.0)
    lam_rpo: float = 0.25    # chosen NLL anchor preventing chosen-prob collapse
    lam_kl: float = 0.25     # sparse top-k KL anchor to Stock T=1
    kl_window: int = 256
    kl_topk: int = 128
    lr: float = 2e-5
    gate_lr_mult: float = 10.0
    lora_lr: float = 1e-5
    wd: float = 0.01
    warmup_frac: float = 0.10
    min_lr_ratio: float = 0.10
    clip: float = 1.0
    scale: float = 2.0
    seed: int = 0
    ckpt_every: int = 20


def _mean_logp(model: LP.LoopModel, h: mx.array, pre: mx.array, ids: list[int], ls: int, chunk: int = 32) -> float:
    """Exact mean log-probability over supervised targets ids[ls:] (no gradients needed)."""
    s = len(ids) - 1
    n = s - ls + 1
    hidden = LP.final_collapse(h, pre, model.norm, model.cfg["rms_norm_eps"])
    rows = hidden[ls - 1 : s]
    tgt = np.asarray(ids[ls:], np.int32)
    lp_sum = 0.0
    for c0 in range(0, n, chunk):
        c1 = min(n, c0 + chunk)
        x = rows[c0:c1]
        t_c = mx.array(tgt[c0:c1])
        lg = LP._logits(x, model.head)
        lse = mx.logsumexp(lg, axis=-1)
        lp_t = mx.take_along_axis(lg, t_c[:, None], axis=-1)[:, 0] - lse
        val = mx.sum(lp_t)
        mx.eval(val)
        lp_sum += float(val.item())
    return lp_sum / max(1, n)


def _pair_grads(
    model: LP.LoopModel,
    pos_row: dict[str, Any],
    neg_row: dict[str, Any],
    cfg: DPOConfig,
    none_lora: dict[int, dict],
) -> tuple[dict[str, np.ndarray], dict[str, float]]:
    """Exact single-pass forward + backward gradient for one (chosen, rejected) DPO+RPO+KL pair."""
    rows = [pos_row, neg_row]
    comp = model._comp_for(none_lora, cfg.scale)
    hs, pres, state = model._load_rows(rows, comp)
    if comp is not None:
        state["d_shared_kv"] = [mx.zeros(kv.shape, dtype=mx.float32) for kv in state["shared_kv"]]
    hs, pres, ctx = model._forward_rows(hs, pres, state, none_lora, cfg.scale, keep=True)
    th, tp = model.teacher_states(ctx, none_lora, cfg.scale, state)

    # 1. Exact length-normalized student & frozen T=1 reference log-probs
    pos_ids, pos_ls = pos_row["input_ids"], int(pos_row["loss_start"])
    neg_ids, neg_ls = neg_row["input_ids"], int(neg_row["loss_start"])
    n_pos = len(pos_ids) - pos_ls
    n_neg = len(neg_ids) - neg_ls

    lp_pos_s = _mean_logp(model, hs[0], pres[0], pos_ids, pos_ls)
    lp_pos_r = _mean_logp(model, th[0], tp[0], pos_ids, pos_ls)
    lp_neg_s = _mean_logp(model, hs[1], pres[1], neg_ids, neg_ls)
    lp_neg_r = _mean_logp(model, th[1], tp[1], neg_ids, neg_ls)

    delta_pos = lp_pos_s - lp_pos_r
    delta_neg = lp_neg_s - lp_neg_r
    margin = delta_pos - delta_neg
    z = cfg.beta * margin
    # Stable -log sigmoid(z) and sigmoid(-z)
    dpo_loss = math.log1p(math.exp(-z)) if z >= 0 else (-z + math.log1p(math.exp(z)))
    sig_neg = 1.0 / (1.0 + math.exp(min(40.0, max(-40.0, z))))
    w_dpo = cfg.beta * sig_neg

    # 2. Exact per-token CE weights: +(w_dpo + lam_rpo)/n_pos on chosen, -(w_dpo)/n_neg on rejected
    ce_w_pos = np.full(n_pos, (w_dpo + cfg.lam_rpo) / max(1, n_pos), np.float32)
    ce_w_neg = np.full(n_neg, (-w_dpo) / max(1, n_neg), np.float32)

    d_out, d_pre, kl_vals = [], [], []
    for i, (r, ce_w) in enumerate(((pos_row, ce_w_pos), (neg_row, ce_w_neg))):
        ids, ls = r["input_ids"], int(r["loss_start"])
        n = len(ids) - ls
        kl = None
        if cfg.lam_kl > 0:
            rel = np.arange(max(0, n - cfg.kl_window), n)
            idx, lp, _ = LP.teacher_topk(model, th[i], tp[i], rel + ls - 1, k=cfg.kl_topk)
            kl = {"rel": rel, "idx": idx, "lp": lp, "w": 0.5 * cfg.lam_kl}
        dh, dpre, info = LP.head_ce_kl(model, hs[i], pres[i], ids, ls, ce_w=ce_w, kl=kl, stop=None)
        mx.eval(dh, dpre)
        d_out.append(dh)
        d_pre.append(dpre)
        kl_vals.append(float(info["kl_mean"]))

    del th, tp
    flips0 = block.STATS["route_flips_recompute"]
    _, lg = model._backward_rows(ctx, none_lora, cfg.scale, state, d_out, d_pre)
    if block.STATS["route_flips_recompute"] - flips0:
        raise RuntimeError("router replay mismatch on recompute")

    g0 = model._loop_grads_np(lg[0])
    g1 = model._loop_grads_np(lg[1])
    g_sum = {k: (g0[k] + g1[k]).astype(np.float32) for k in g0}
    metrics = {
        "dpo_loss": float(dpo_loss),
        "margin": float(margin),
        "delta_pos": float(delta_pos),
        "delta_neg": float(delta_neg),
        "acc": 1.0 if margin > 0 else 0.0,
        "w_dpo": float(w_dpo),
        "ce_pos": float(-lp_pos_s),
        "ce_neg": float(-lp_neg_s),
        "kl": float(np.mean(kl_vals)),
        "tokens": (len(pos_ids) - 1) + (len(neg_ids) - 1),
    }
    return g_sum, metrics


def build_tokenized_pairs(
    dpo_raw_path: Path,
    enc: Encoder,
    entries_idx: dict[str, Any],
    max_tokens: int,
    prefer_fail: bool = False,
) -> tuple[list[tuple[dict[str, Any], dict[str, Any]]], dict[str, np.ndarray]]:
    """Tokenize v3_dpo_pairs.jsonl -> (ready_pairs_with_entries, missing_npz_to_cache)."""
    raw_rows = [json.loads(ln) for ln in dpo_raw_path.read_text(encoding="utf-8").split("\n") if ln.strip()]
    pairs: list[tuple[dict[str, Any], dict[str, Any]]] = []
    missing_npz: dict[str, np.ndarray] = {}
    seen_hex: set[str] = set()

    for idx_i, r in enumerate(raw_rows):
        ch = r.get("chosen")
        rj = (r.get("rejected_fail") or r.get("rejected_long_pass")) if prefer_fail else (r.get("rejected_long_pass") or r.get("rejected_fail"))
        if not ch or not rj:
            continue
        eff = int(r.get("effort") or 75)
        prompt = r["prompt"]

        def _enc(side: dict[str, Any], tag: str) -> dict[str, Any] | None:
            ans = str(side.get("content") or "").strip()
            reas = str(side.get("reasoning_content") or "").strip()
            if not ans or not reas:
                return None
            ids, ls, info = enc.row(prompt, ans, reasoning=reas, effort=eff)
            if len(ids) - 1 > max_tokens or len(ids) - ls < 2:
                return None
            hx = np.asarray(ids[:-1], "<i8").tobytes().hex()
            rid = f"dpo_{idx_i:05d}_{tag}"
            entry = entries_idx.get(hx)
            if entry is None and hx not in seen_hex:
                seen_hex.add(hx)
                missing_npz[f"row_{rid}"] = np.asarray(ids[:-1], np.int64)
            return {"id": rid, "input_ids": ids, "loss_start": ls, "entry": entry, "hx": hx, **info}

        pos = _enc(ch, "pos")
        neg = _enc(rj, "neg")
        if pos and neg and pos["entry"] is not None and neg["entry"] is not None:
            pairs.append((pos, neg))
    return pairs, missing_npz


def main() -> None:
    ap = argparse.ArgumentParser(description="On-policy DPO + RPO + KL polish on a trained LoopModel checkpoint")
    ap.add_argument("--pack", required=True, help="EXL3 model pack dir")
    ap.add_argument("--entries", required=True, help="Comma-separated boundary-20 entry roots")
    ap.add_argument("--dpo-pairs", required=True, help="Path to v3_dpo_pairs.jsonl")
    ap.add_argument("--init-ckpt", required=True, help="SFT checkpoint dir (e.g. runs/v3_concise_coda2/step-000600)")
    ap.add_argument("--out", required=True, help="Output run dir")
    ap.add_argument("--export-missing-npz", default="", help="If set, emit missing boundary-20 entries NPZ and exit")
    ap.add_argument("--steps", type=int, default=80)
    ap.add_argument("--pairs-per-step", type=int, default=2)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--lam-rpo", type=float, default=0.25)
    ap.add_argument("--lam-kl", type=float, default=0.25)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--lora-lr", type=float, default=1e-5)
    ap.add_argument("--max-tokens", type=int, default=10500)
    ap.add_argument("--prefer-fail", action="store_true", help="Prefer longest failing rollout over longest passing rollout")
    ap.add_argument("--mlx-cache-limit-gb", type=float, default=32.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    enc = Encoder(args.pack)
    roots = [Path(x.strip()) for x in args.entries.split(",") if x.strip()]
    entries_idx = T.index_entries(*roots)
    pairs, missing_npz = build_tokenized_pairs(
        Path(args.dpo_pairs), enc, entries_idx, args.max_tokens, prefer_fail=args.prefer_fail
    )
    print(f"[loop-dpo] Ready cached pairs: {len(pairs)} | Missing entries to cache: {len(missing_npz)}", flush=True)

    if args.export_missing_npz:
        out_npz = Path(args.export_missing_npz)
        out_npz.parent.mkdir(parents=True, exist_ok=True)
        np.savez(out_npz, **missing_npz)
        print(f"[loop-dpo] Wrote {len(missing_npz)} missing entries -> {out_npz}", flush=True)
        return

    if not pairs:
        raise SystemExit("No cached DPO pairs available (run --export-missing-npz and mlx_b20_produce first).")

    mx.set_cache_limit(int(args.mlx_cache_limit_gb * 1e9))
    _tcg = float(os.environ.get("EXL3_TRAIN_CACHE_GB", "0"))
    if _tcg > 0:
        from exl3_mlx import block
        block.set_fast(prefetch=4, lazy_decode=True, expert_f32=False, expert_cache_gb=_tcg, compile=True)
    spec, init_loop = LP.load_loop(Path(args.init_ckpt) / "loop")
    model = LP.LoopModel(args.pack, spec, layers=range(21, 40), boundary=20, frozen_spec_layers=(20,))
    model.keep_ffn_side = True
    model.keep_attn_side = os.environ.get("EXL3_KEEP_ATTN_SIDE", "0") == "1"
    model.set_loop(init_loop)
    none_lora = {L: {} for L in model.layers}

    cfg = DPOConfig(
        steps=args.steps,
        pairs_per_step=args.pairs_per_step,
        max_train_passes=spec.passes if hasattr(spec, "passes") else 4,
        beta=args.beta,
        lam_rpo=args.lam_rpo,
        lam_kl=args.lam_kl,
        lr=args.lr,
        lora_lr=args.lora_lr,
        seed=args.seed,
    )
    opt = T.new_opt(LP.loop_to_tensors(model.loop))
    entry_steps = {int(q): 0 for q in model.loop["entry"]}
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_p = out_dir / "log.jsonl"
    (out_dir / "run.json").write_text(json.dumps({"args": vars(args), "cfg": asdict(cfg), "pairs": len(pairs)}, indent=2) + "\n")

    rng = random.Random(cfg.seed)
    for step in range(cfg.steps):
        t0 = time.perf_counter()
        acc: dict[str, np.ndarray] | None = None
        step_m: list[dict[str, float]] = []
        depths: list[int] = []
        for _ in range(cfg.pairs_per_step):
            pos, neg = pairs[rng.randrange(len(pairs))]
            depth = LS.sample_depth(rng, cfg.max_train_passes, cfg.t2_prob)
            model.passes = depth
            depths.append(depth)
            g, met = _pair_grads(model, pos, neg, cfg, none_lora)
            acc = g if acc is None else {k: (acc[k] + g[k]).astype(np.float32) for k in acc}
            step_m.append(met)

        mult = LP.cosine_lr(step, cfg.steps, cfg.warmup_frac, cfg.min_lr_ratio)
        max_depth = max(depths, default=0)
        untouched_passes = {q for q in entry_steps if q >= max_depth}

        def lr_of(k: str) -> float:
            grp = LS.param_group_of(k)
            if grp == "gate_gs":
                return cfg.lr * cfg.gate_lr_mult * mult
            if grp in ("gate_gm", "entry_proj"):
                return cfg.lr * mult
            return cfg.lora_lr * mult

        def wd_of(k: str) -> float:
            return 0.0 if LP.is_gate_key(k) else cfg.wd

        def frozen_of(k: str) -> bool:
            q = LS._entry_pass_of(k)
            return q is not None and q in untouched_passes

        def step_of(k: str, t: int) -> int:
            q = LS._entry_pass_of(k)
            return entry_steps[q] + 1 if q is not None else t

        params = LP.loop_to_tensors(model.loop)
        new, opt, st = LP.clip_and_adam_groups(
            params, acc, cfg.pairs_per_step, opt,
            lr_of=lr_of,
            group_of=LS.param_group_of,
            wd_of=wd_of,
            frozen_of=frozen_of,
            step_of=step_of,
            clip=cfg.clip,
        )
        for q in entry_steps:
            if q not in untouched_passes:
                entry_steps[q] += 1
        model.set_loop(LP.tensors_to_loop(new, model.spec))

        rec = {
            "event": "step",
            "step": step + 1,
            "depths": depths,
            "dpo_loss": float(np.mean([x["dpo_loss"] for x in step_m])),
            "margin": float(np.mean([x["margin"] for x in step_m])),
            "acc": float(np.mean([x["acc"] for x in step_m])),
            "ce_pos": float(np.mean([x["ce_pos"] for x in step_m])),
            "ce_neg": float(np.mean([x["ce_neg"] for x in step_m])),
            "kl": float(np.mean([x["kl"] for x in step_m])),
            "grad_norm": float(st["grad_norm"]),
            "t_step_s": round(time.perf_counter() - t0, 2),
        }
        with log_p.open("a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
        print(
            f"[dpo {step+1:03d}/{cfg.steps}] loss={rec['dpo_loss']:.4f} margin={rec['margin']:+.4f} "
            f"acc={rec['acc']:.2f} ce+={rec['ce_pos']:.3f} ce-={rec['ce_neg']:.3f} kl={rec['kl']:.4f} "
            f"gn={rec['grad_norm']:.3f} ({rec['t_step_s']}s)",
            flush=True,
        )
        if (step + 1) % cfg.ckpt_every == 0 or (step + 1) == cfg.steps:
            ck = out_dir / f"step-{step+1:06d}"
            ck.mkdir(parents=True, exist_ok=True)
            LP.save_loop(ck / "loop", model.spec, model.loop, training={"step": step + 1, "cfg": asdict(cfg)})


if __name__ == "__main__":
    main()
