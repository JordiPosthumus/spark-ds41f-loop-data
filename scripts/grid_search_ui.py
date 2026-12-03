#!/usr/bin/env python3
"""Grid Search Studio — Live Interactive UI for DeepSeek-V4.1 Loop (Depth x Omega x Effort x Temp) Sweeps.

Serves a self-contained dark-mode web UI on http://127.0.0.1:8766/ with:
  - Interactive parameter picker (Endpoint, Loop Depth/Omega label or auto-switch on Ring 2,
    Reasoning Effort 25/50/75/100, Temperature, Top-p, Uncapped Max Tokens, Task Families, Concurrency)
  - Live progress bar & streaming per-task PASS/FAIL feed
  - Interactive Speed vs IQ Pareto Scatter Plot (SVG)
  - Ranked Cell Leaderboard (Accuracy, Net Pts/Hr, Median/P90 Tok, Think/Ans Ratio, Tok/Solve)
  - Click-to-inspect per-task breakdown drawer + persistent history (`grid_search/ui_runs.json`)

Zero M3 Ultra GPU load — runs strictly against live OpenAI-compatible endpoints (Ring 2 / Ring 1).
License: MIT.
"""
from __future__ import annotations

import asyncio
import json
import math
import os
import statistics
import subprocess
import sys
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx

WORK = Path("/Users/jordiposthumus/SparkSetup/dsv41-loop-train")
V3_DIR = WORK / "v3_generators"
OUT_DIR = WORK / "grid_search"
OUT_DIR.mkdir(parents=True, exist_ok=True)
HISTORY_FILE = OUT_DIR / "ui_runs.json"

sys.path.insert(0, str(V3_DIR))
from gen_finance_trading import verify_finance_task
from gen_gamedev import verify_gamedev_task
from gen_silent_multihop import verify_silent_multihop

PORT = int(os.environ.get("GRID_UI_PORT", "8766"))

# ---------------------------------------------------------------------------
# Global Thread-Safe State
# ---------------------------------------------------------------------------

LOCK = threading.Lock()
STATE: dict[str, Any] = {
    "running": False,
    "stop_requested": False,
    "active_run_id": None,
    "current_status": "Idle — choose parameters and click Start Sweep",
    "progress_done": 0,
    "progress_total": 0,
    "current_task": None,
    "live_log": [],
    "runs": [],
}


def _load_history() -> None:
    if HISTORY_FILE.is_file():
        try:
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                STATE["runs"] = data
        except Exception:
            pass


def _save_history() -> None:
    try:
        HISTORY_FILE.write_text(json.dumps(STATE["runs"], indent=2), encoding="utf-8")
    except Exception:
        pass


def _log(msg: str) -> None:
    ts = time.strftime("%H:%M:%S")
    with LOCK:
        STATE["live_log"].append(f"[{ts}] {msg}")
        if len(STATE["live_log"]) > 200:
            STATE["live_log"] = STATE["live_log"][-200:]


def _p90(vals: list[int | float]) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, math.ceil(0.90 * len(s)) - 1)
    return float(s[idx])


def _load_task_pool(families: list[str], per_family: int) -> list[dict[str, Any]]:
    by_fam: dict[str, list[dict[str, Any]]] = {}
    code_p = V3_DIR / "out/v3_all_code_prompts.jsonl"
    if code_p.is_file():
        for ln in code_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            t = json.loads(ln)
            by_fam.setdefault(t.get("family", "other"), []).append(t)

    smh_p = V3_DIR / "out/rows_silent_multihop.jsonl"
    if smh_p.is_file():
        for ln in smh_p.read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            r = json.loads(ln)
            by_fam.setdefault("silent_multihop", []).append({
                "id": r["id"],
                "domain": "silent_multihop",
                "family": "silent_multihop",
                "mode": "direct",
                "prompt": r["messages"][0]["content"],
                "answer": r["messages"][1]["content"],
            })

    chosen: list[dict[str, Any]] = []
    for i in range(per_family):
        for fam in families:
            bucket = by_fam.get(fam, [])
            if i < len(bucket):
                chosen.append(bucket[i])
    return chosen


def _verify_task(task: dict[str, Any], content: str) -> tuple[bool, str]:
    dom = task.get("domain", "")
    if dom == "finance_trading":
        return verify_finance_task(task, content)
    if dom == "gamedev":
        return verify_gamedev_task(task, content)
    return verify_silent_multihop(task, content)


def _switch_ring2_depth_omega(depth: int, omega: float) -> tuple[bool, str]:
    """Update Ring Two's active v2 site config to (depth, omega) and restart cleanly (~110s)."""
    _log(f"Switching Ring Two to Loop={depth}, Omega={omega:.2f} (~110s cold boot)...")
    cmd = [
        "ssh", "jordi@192.168.100.245",
        (
            f"set -e; cd ~/spark-c78; "
            f"python3 -c 'import json; "
            f"p=\"config/site-c78-loop-v2-d2.local.json\"; "
            f"c=json.load(open(p)); "
            f"c[\"set\"][\"environment\"][\"VLLM_DS41_LOOP_DEPTH\"]=\"{depth}\"; "
            f"c[\"set\"][\"environment\"][\"VLLM_DS41_LOOP_CD_OMEGA\"]=\"{omega:.2f}\"; "
            f"json.dump(c, open(\"config/site-c78-loop-grid.local.json\", \"w\"), indent=1)'; "
            f"scp config/site-c78-loop-grid.local.json jordi@192.168.100.252:~/spark-c78/config/site-c78-loop-grid.local.json; "
            f"scp config/site-c78-loop-grid.local.json jordi@192.168.100.247:~/spark-c78/config/site-c78-loop-grid.local.json; "
            f"./bin/spark --cluster-config config/site-c78-loop-grid.local.json cluster stop --apply; "
            f"./bin/spark --cluster-config config/site-c78-loop-grid.local.json cluster start --apply --replace"
        ),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
    if proc.returncode != 0:
        err = (proc.stderr or proc.stdout or "")[-300:]
        _log(f"Ring Two switch FAILED: {err}")
        return False, err
    _log(f"Ring Two READY at Loop={depth}, Omega={omega:.2f}!")
    return True, "ok"


async def _run_sweep_async(cfg: dict[str, Any], run_record: dict[str, Any]) -> None:
    url = str(cfg["url"]).rstrip("/")
    model = str(cfg.get("model") or "deepseek-v4.1-flash")
    top_p = float(cfg.get("top_p", 0.95))
    max_tokens = int(cfg.get("max_tokens") or 0)  # 0 = uncapped (omitted from payload)
    concurrency = max(1, min(8, int(cfg.get("concurrency", 1))))
    auto_switch = bool(cfg.get("auto_switch_ring2", False))
    depths = [int(x) for x in cfg.get("depths", [2])]
    omegas = [float(x) for x in cfg.get("omegas", [0.0])]
    efforts = [int(x) for x in cfg.get("efforts", [25, 50, 75])]
    temps = [float(x) for x in cfg.get("temps", [1.0])]
    families = list(cfg.get("families") or [])
    per_family = max(1, int(cfg.get("per_family", 1)))

    tasks = _load_task_pool(families, per_family)
    if not tasks:
        _log("No tasks matched selected families!")
        return

    server_combos = [(d, om) for d in depths for om in omegas] if auto_switch else [(depths[0], omegas[0])]
    total_evals = len(server_combos) * len(efforts) * len(temps) * len(tasks)
    with LOCK:
        STATE["progress_done"] = 0
        STATE["progress_total"] = total_evals

    _log(
        f"Starting sweep '{run_record['tag']}' ({len(server_combos)} server arm(s) x "
        f"{len(efforts)} effort(s) x {len(temps)} temp(s) x {len(tasks)} tasks = {total_evals} runs; "
        f"max_tokens={'uncapped' if max_tokens <= 0 else max_tokens})"
    )

    sem = asyncio.Semaphore(concurrency)
    async with httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=15.0)) as client:
        for depth, omega in server_combos:
            with LOCK:
                if STATE["stop_requested"]:
                    break
            if auto_switch:
                with LOCK:
                    STATE["current_status"] = f"Switching Ring Two -> Loop={depth}, ω={omega:.2f} (~110s)..."
                ok_sw, sw_msg = await asyncio.to_thread(_switch_ring2_depth_omega, depth, omega)
                if not ok_sw:
                    _log(f"Aborting arm Loop={depth}, ω={omega:.2f}: {sw_msg}")
                    continue

            for eff in efforts:
                for temp in temps:
                    with LOCK:
                        if STATE["stop_requested"]:
                            break
                    cell_id = f"T{depth}_w{omega:.2f}_e{eff}_t{temp:.1f}"
                    cell_rec: dict[str, Any] = {
                        "cell_id": cell_id,
                        "depth": depth,
                        "omega": omega,
                        "effort": eff,
                        "temp": temp,
                        "top_p": top_p,
                        "max_tokens": max_tokens,
                        "solved": 0,
                        "total": len(tasks),
                        "completed": 0,
                        "accuracy": 0.0,
                        "total_sec": 0.0,
                        "median_sec": 0.0,
                        "median_out_toks": 0,
                        "p90_out_toks": 0,
                        "median_think_ratio": 0.0,
                        "toks_per_solve": None,
                        "net_pts_per_hour": 0.0,
                        "rows": [],
                    }
                    with LOCK:
                        run_record["cells"].append(cell_rec)
                        STATE["current_status"] = f"Running {cell_id}..."

                    async def eval_one(t: dict[str, Any]) -> None:
                        async with sem:
                            with LOCK:
                                if STATE["stop_requested"]:
                                    return
                                STATE["current_task"] = f"{cell_id} · {t['id']}"
                            t0 = time.time()
                            enable_thinking = (t.get("mode", "think") != "direct")
                            payload: dict[str, Any] = {
                                "model": model,
                                "messages": [{"role": "user", "content": t["prompt"]}],
                                "temperature": temp,
                                "top_p": top_p,
                                "chat_template_kwargs": {
                                    "enable_thinking": enable_thinking,
                                    "reasoning_effort": eff,
                                },
                            }
                            if max_tokens > 0:
                                payload["max_tokens"] = max_tokens

                            ok = False
                            vmsg = ""
                            out_toks = 0
                            think_chars = 0
                            ans_chars = 0
                            finish_reason = ""
                            try:
                                resp = await client.post(f"{url}/chat/completions", json=payload)
                                resp.raise_for_status()
                                data = resp.json()
                                choice = data["choices"][0]
                                finish_reason = str(choice.get("finish_reason") or "")
                                msg = choice["message"]
                                content = str(msg.get("content") or "")
                                reasoning = str(msg.get("reasoning_content") or msg.get("reasoning") or "")
                                out_toks = int((data.get("usage") or {}).get("completion_tokens") or 0)
                                think_chars = len(reasoning)
                                ans_chars = len(content)
                                ok, vmsg = await asyncio.to_thread(_verify_task, t, content)
                            except Exception as e:
                                vmsg = f"ERR: {str(e)[:180]}"
                            dt = time.time() - t0

                            row = {
                                "id": t["id"],
                                "family": t["family"],
                                "ok": ok,
                                "sec": round(dt, 2),
                                "out_toks": out_toks,
                                "think_chars": think_chars,
                                "ans_chars": ans_chars,
                                "think_ratio": round(think_chars / max(ans_chars, 1), 2),
                                "finish_reason": finish_reason,
                                "msg": vmsg[:200],
                            }
                            with LOCK:
                                cell_rec["rows"].append(row)
                                cell_rec["completed"] = len(cell_rec["rows"])
                                cell_rec["solved"] = sum(1 for r in cell_rec["rows"] if r["ok"])
                                n_done = cell_rec["completed"]
                                cell_rec["accuracy"] = round(cell_rec["solved"] / max(n_done, 1), 4)
                                secs = [r["sec"] for r in cell_rec["rows"]]
                                toks = [r["out_toks"] for r in cell_rec["rows"]]
                                ratios = [r["think_ratio"] for r in cell_rec["rows"]]
                                cell_rec["total_sec"] = round(sum(secs), 2)
                                cell_rec["median_sec"] = round(statistics.median(secs), 2)
                                cell_rec["median_out_toks"] = int(statistics.median(toks))
                                cell_rec["p90_out_toks"] = int(_p90(toks))
                                cell_rec["median_think_ratio"] = round(statistics.median(ratios), 2)
                                cell_rec["toks_per_solve"] = (
                                    round(sum(toks) / cell_rec["solved"], 1) if cell_rec["solved"] > 0 else None
                                )
                                wrong = n_done - cell_rec["solved"]
                                cell_rec["net_pts_per_hour"] = round(
                                    ((cell_rec["solved"] - wrong) / max(cell_rec["total_sec"], 1e-6)) * 3600.0, 1
                                )
                                STATE["progress_done"] += 1
                                _save_history()

                            _log(
                                f"{cell_id} | {t['id']} -> {'PASS' if ok else 'FAIL'} "
                                f"({dt:.1f}s, {out_toks} tok, {finish_reason or 'ok'})"
                            )

                    await asyncio.gather(*(eval_one(t) for t in tasks))
                    _log(
                        f"CELL DONE {cell_id}: {cell_rec['solved']}/{cell_rec['completed']} "
                        f"({cell_rec['accuracy']*100:.1f}%) | med={cell_rec['median_sec']}s / "
                        f"{cell_rec['median_out_toks']} tok | net={cell_rec['net_pts_per_hour']} pts/hr"
                    )


def _worker_thread(cfg: dict[str, Any], run_record: dict[str, Any]) -> None:
    try:
        asyncio.run(_run_sweep_async(cfg, run_record))
    except Exception as e:
        _log(f"Sweep crashed: {e}")
    finally:
        with LOCK:
            run_record["finished_at"] = time.strftime("%Y-%m-%d %H:%M:%S")
            run_record["status"] = "stopped" if STATE["stop_requested"] else "completed"
            STATE["running"] = False
            STATE["stop_requested"] = False
            STATE["current_task"] = None
            STATE["current_status"] = f"Finished '{run_record['tag']}' ({run_record['status']})"
            _save_history()


def _probe_endpoint(url: str) -> dict[str, Any]:
    try:
        r = httpx.get(f"{url.rstrip('/')}/models", timeout=3.0)
        models = [m["id"] for m in r.json().get("data", [])] if r.status_code == 200 else []
        return {"ok": r.status_code == 200, "models": models}
    except Exception as e:
        return {"ok": False, "error": str(e)[:120]}


# ---------------------------------------------------------------------------
# Embedded Dark-Mode Grid Search Studio UI
# ---------------------------------------------------------------------------

HTML = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<title>DeepSeek-V4.1 Grid Search Studio</title>
<style>
  :root {
    --bg: #0b0e14; --card: #121722; --card2: #171e2d; --border: #232d42;
    --fg: #e6edf7; --muted: #8b9bb4; --accent: #58a6ff; --green: #3fb950;
    --red: #f85149; --purple: #bc8cff; --amber: #d29922; --cyan: #39c5cf;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
         background: var(--bg); color: var(--fg); font-size: 13px; }
  header { display: flex; justify-content: space-between; align-items: center; padding: 14px 22px;
           border-bottom: 1px solid var(--border); background: #0e131d; }
  header h1 { margin: 0; font-size: 17px; font-weight: 700; letter-spacing: -0.01em; }
  .pill { display: inline-flex; align-items: center; gap: 6px; padding: 4px 10px; border-radius: 999px;
          font-size: 11px; font-weight: 600; border: 1px solid var(--border); background: var(--card); }
  .dot { width: 8px; height: 8px; border-radius: 50%; background: var(--muted); }
  .dot.ok { background: var(--green); box-shadow: 0 0 8px var(--green); }
  .dot.run { background: var(--accent); box-shadow: 0 0 8px var(--accent); animation: pulse 1.2s infinite; }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }

  .layout { display: grid; grid-template-columns: 350px 1fr; gap: 16px; padding: 16px 20px; max-width: 1680px; margin: 0 auto; }
  @media (max-width: 1050px) { .layout { grid-template-columns: 1fr; } }

  .card { background: var(--card); border: 1px solid var(--border); border-radius: 12px; padding: 14px 16px; margin-bottom: 14px; }
  .card h2 { margin: 0 0 10px 0; font-size: 13px; text-transform: uppercase; letter-spacing: 0.05em; color: var(--muted); display: flex; justify-content: space-between; align-items: center; }

  label.fld { display: block; margin-bottom: 10px; }
  label.fld span.lbl { display: block; font-size: 11px; color: var(--muted); margin-bottom: 4px; font-weight: 600; }
  input[type=text], input[type=number], select {
    width: 100%; background: var(--bg); color: var(--fg); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 9px; font-size: 12px; outline: none;
  }
  input:focus, select:focus { border-color: var(--accent); }

  .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
  .chip { display: inline-flex; align-items: center; gap: 5px; padding: 4px 9px; border-radius: 7px;
          background: var(--card2); border: 1px solid var(--border); cursor: pointer; font-size: 12px; user-select: none; }
  .chip input { accent-color: var(--accent); cursor: pointer; }
  .chip.checked { border-color: var(--accent); background: rgba(88,166,255,0.14); color: #fff; }

  .row2 { display: grid; grid-template-columns: 1fr 1fr; gap: 8px; }
  .btn-row { display: flex; gap: 8px; margin-top: 12px; }
  button { border: none; border-radius: 8px; padding: 9px 14px; font-size: 12px; font-weight: 700; cursor: pointer; transition: 0.12s; }
  button.primary { background: var(--accent); color: #06101d; flex: 1; }
  button.primary:hover { filter: brightness(1.1); }
  button.primary:disabled { opacity: 0.4; cursor: not-allowed; }
  button.danger { background: rgba(248,81,73,0.18); color: var(--red); border: 1px solid rgba(248,81,73,0.4); }
  button.ghost { background: var(--card2); color: var(--muted); border: 1px solid var(--border); }

  .progress-wrap { background: var(--bg); border: 1px solid var(--border); border-radius: 8px; height: 10px; overflow: hidden; margin: 8px 0; }
  .progress-bar { height: 100%; background: linear-gradient(90deg, var(--accent), var(--cyan)); width: 0%; transition: width 0.3s; }

  table { width: 100%; border-collapse: collapse; font-size: 12px; }
  th { text-align: left; color: var(--muted); font-weight: 600; padding: 7px 8px; border-bottom: 1px solid var(--border); font-size: 11px; }
  td { padding: 7px 8px; border-bottom: 1px solid rgba(35,45,66,0.6); }
  tr.cell-row { cursor: pointer; }
  tr.cell-row:hover { background: rgba(88,166,255,0.08); }
  tr.cell-row.selected { background: rgba(88,166,255,0.16); }
  .num { text-align: right; font-variant-numeric: tabular-nums; }
  .pass { color: var(--green); font-weight: 700; }
  .fail { color: var(--red); font-weight: 700; }
  .badge { padding: 2px 6px; border-radius: 5px; font-size: 11px; font-weight: 600; background: var(--card2); border: 1px solid var(--border); }

  .logbox { background: #07090e; border: 1px solid var(--border); border-radius: 8px; padding: 8px 10px;
            font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 11px; color: #9fb1cc;
            height: 150px; overflow-y: auto; white-space: pre-wrap; }
  svg { width: 100%; height: auto; display: block; }
  .hint { font-size: 11px; color: var(--muted); margin-top: 3px; line-height: 1.4; }
  .top-grid { display: grid; grid-template-columns: 1.15fr 1fr; gap: 14px; }
  @media (max-width: 1250px) { .top-grid { grid-template-columns: 1fr; } }
</style>
</head>
<body>
<header>
  <div>
    <h1>DeepSeek-V4.1 Grid Search Studio</h1>
    <div style="font-size:11px;color:var(--muted);margin-top:2px;">
      100% MIT Speed &times; IQ Sweep (Depth &times; Omega &times; Effort &times; Temp) &middot; Zero M3 Ultra GPU Load
    </div>
  </div>
  <div style="display:flex;gap:10px;align-items:center;">
    <span class="pill" id="ep-pill"><span class="dot" id="ep-dot"></span><span id="ep-txt">Checking Ring 2...</span></span>
    <span class="pill" id="run-pill"><span class="dot" id="run-dot"></span><span id="run-txt">Idle</span></span>
  </div>
</header>

<div class="layout">
  <!-- LEFT CONTROL PANEL -->
  <div>
    <div class="card">
      <h2>1. Endpoint &amp; Loop Server</h2>
      <label class="fld">
        <span class="lbl">Target Endpoint</span>
        <select id="ep-preset" onchange="applyPreset()">
          <option value="http://127.0.0.1:18092/v1">Ring 2 (v2@400 Loop · :18092/v1)</option>
          <option value="http://127.0.0.1:18091/v1">Ring 1 (Stock CED=2560 · :18091/v1)</option>
          <option value="custom">Custom URL...</option>
        </select>
      </label>
      <label class="fld">
        <span class="lbl">Base URL</span>
        <input type="text" id="url" value="http://127.0.0.1:18092/v1">
      </label>
      <div class="row2">
        <label class="fld">
          <span class="lbl">Run Tag</span>
          <input type="text" id="tag" value="v2_400_sweep">
        </label>
        <label class="fld">
          <span class="lbl">Concurrency</span>
          <input type="number" id="concurrency" value="1" min="1" max="8">
        </label>
      </div>

      <label class="chip" style="width:100%;margin-bottom:8px;">
        <input type="checkbox" id="auto-switch">
        <span>Auto-reboot Ring 2 across selected Depth &times; Omega (~110s each)</span>
      </label>

      <label class="fld">
        <span class="lbl">Loop Depth (T) — label or auto-switch</span>
        <div class="chips" id="depths-box"></div>
      </label>
      <label class="fld">
        <span class="lbl">LoopCD-Hidden Omega (&omega;) — label or auto-switch</span>
        <div class="chips" id="omegas-box"></div>
      </label>
    </div>

    <div class="card">
      <h2>2. Thinking &amp; Sampling Grid</h2>
      <label class="fld">
        <span class="lbl">Reasoning Effort (DS4.1 chat template)</span>
        <div class="chips" id="efforts-box"></div>
      </label>
      <label class="fld">
        <span class="lbl">Temperature</span>
        <div class="chips" id="temps-box"></div>
      </label>
      <div class="row2">
        <label class="fld">
          <span class="lbl">Top-p</span>
          <input type="number" id="top_p" value="0.95" step="0.01" min="0.1" max="1.0">
        </label>
        <label class="fld">
          <span class="lbl">Max Tokens (0 = Uncapped!)</span>
          <input type="number" id="max_tokens" value="0" step="4096" min="0">
        </label>
      </div>
      <div class="hint">Tip: Keep <b>Max Tokens = 0</b> (uncapped) and <b>Temp = 1.0</b> to match native DS4.1 / Hourglass behavior!</div>
    </div>

    <div class="card">
      <h2>3. MIT Deterministic Task Slice</h2>
      <label class="fld">
        <span class="lbl">Families (100% deterministic Python verifiers)</span>
        <div class="chips" id="fams-box"></div>
      </label>
      <label class="fld">
        <span class="lbl">Tasks per selected family</span>
        <input type="number" id="per_family" value="1" min="1" max="10">
      </label>
      <div id="grid-est" class="hint" style="color:var(--cyan);font-weight:600;"></div>

      <div class="btn-row">
        <button class="primary" id="btn-start" onclick="startSweep()">&#9654; Start Grid Sweep</button>
        <button class="danger" id="btn-stop" onclick="stopSweep()" disabled>&#9632; Stop</button>
      </div>
      <div class="btn-row">
        <button class="ghost" style="flex:1;" onclick="probeEndpoint()">Check Endpoint</button>
        <button class="ghost" style="flex:1;" onclick="clearHistory()">Clear Saved Runs</button>
      </div>
    </div>
  </div>

  <!-- RIGHT RESULTS DASHBOARD -->
  <div>
    <div class="card">
      <h2>
        <span>Live Status</span>
        <span id="prog-count" style="color:var(--accent);">0 / 0</span>
      </h2>
      <div id="status-line" style="font-size:13px;font-weight:600;">Idle</div>
      <div class="progress-wrap"><div class="progress-bar" id="prog-bar"></div></div>
      <div id="cur-task" style="font-size:11px;color:var(--muted);min-height:16px;"></div>
    </div>

    <div class="top-grid">
      <div class="card">
        <h2>
          <span>Speed &times; IQ Pareto Plot</span>
          <span style="font-size:10px;color:var(--muted);">Faster &larr; | &uarr; Higher Acc</span>
        </h2>
        <svg id="scatter" viewBox="0 0 520 260"></svg>
      </div>
      <div class="card">
        <h2>Live Event Log</h2>
        <div class="logbox" id="logbox"></div>
      </div>
    </div>

    <div class="card">
      <h2>
        <span>Cell Leaderboard (Click any row to inspect per-task traces)</span>
        <span style="font-size:11px;color:var(--muted);" id="run-filter-wrap"></span>
      </h2>
      <div style="overflow-x:auto;">
        <table>
          <thead>
            <tr>
              <th>Run / Cell</th>
              <th>T</th>
              <th>&omega;</th>
              <th>Effort</th>
              <th>Temp</th>
              <th class="num">Acc</th>
              <th class="num">Med Sec</th>
              <th class="num">Med Tok</th>
              <th class="num">P90 Tok</th>
              <th class="num">Think/Ans</th>
              <th class="num">Tok/Solve</th>
              <th class="num">Net Pts/Hr</th>
            </tr>
          </thead>
          <tbody id="cell-tbody"></tbody>
        </table>
      </div>
    </div>

    <div class="card" id="detail-card" style="display:none;">
      <h2 id="detail-title">Per-Task Breakdown</h2>
      <table>
        <thead>
          <tr>
            <th>Task ID</th>
            <th>Family</th>
            <th>Result</th>
            <th class="num">Sec</th>
            <th class="num">Out Tok</th>
            <th class="num">Think/Ans</th>
            <th>Finish</th>
            <th>Verifier Note</th>
          </tr>
        </thead>
        <tbody id="detail-tbody"></tbody>
      </table>
    </div>
  </div>
</div>

<script>
const DEPTHS = [1, 2, 3, 4];
const OMEGAS = [0.0, 0.15, 0.25, 0.30, 0.40];
const EFFORTS = [25, 50, 75, 100];
const TEMPS = [0.0, 0.6, 1.0];
const FAMILIES = [
  ["backtest_audit", "Finance: Backtest Audit"],
  ["lob_engine", "Finance: LOB Matching"],
  ["derivatives_risk", "Finance: CRR/BS Greeks"],
  ["gameloop_audit", "GameDev: ECS/Loop Audit"],
  ["math_physics_ai", "GameDev: Ray-AABB & A*"],
  ["perf_spatial", "GameDev: Spatial Hash >=5x"],
  ["silent_multihop", "Zero-CoT: Silent Multi-Hop"],
];

let selectedCellKey = null;
let lastState = null;

function buildChips(containerId, items, defaults) {
  const box = document.getElementById(containerId);
  box.innerHTML = "";
  for (const it of items) {
    const val = Array.isArray(it) ? it[0] : it;
    const label = Array.isArray(it) ? it[1] : String(it);
    const checked = defaults.includes(val);
    const el = document.createElement("label");
    el.className = "chip" + (checked ? " checked" : "");
    el.innerHTML = `<input type="checkbox" value="${val}" ${checked ? "checked" : ""}><span>${label}</span>`;
    el.querySelector("input").addEventListener("change", (e) => {
      el.classList.toggle("checked", e.target.checked);
      updateEstimate();
    });
    box.appendChild(el);
  }
}

function getChecked(containerId, parseFn = (x) => x) {
  return [...document.querySelectorAll(`#${containerId} input:checked`)].map(i => parseFn(i.value));
}

function applyPreset() {
  const v = document.getElementById("ep-preset").value;
  if (v !== "custom") document.getElementById("url").value = v;
  probeEndpoint();
}

function updateEstimate() {
  const autoSw = document.getElementById("auto-switch").checked;
  const ds = getChecked("depths-box", Number);
  const oms = getChecked("omegas-box", Number);
  const effs = getChecked("efforts-box", Number);
  const tps = getChecked("temps-box", Number);
  const fams = getChecked("fams-box");
  const pf = Math.max(1, Number(document.getElementById("per_family").value || 1));
  const srvN = autoSw ? (ds.length * oms.length) : 1;
  const cells = srvN * effs.length * tps.length;
  const runs = cells * fams.length * pf;
  document.getElementById("grid-est").textContent =
    `Grid size: ${cells} cell(s) × ${fams.length * pf} task(s) = ${runs} total completions` +
    (autoSw ? ` (+${srvN} Ring 2 boots)` : " (current server, zero reboot)");
}

async function probeEndpoint() {
  const url = document.getElementById("url").value.trim();
  const r = await fetch(`/api/probe?url=${encodeURIComponent(url)}`).then(x => x.json());
  const dot = document.getElementById("ep-dot");
  const txt = document.getElementById("ep-txt");
  if (r.ok) {
    dot.className = "dot ok";
    txt.textContent = `Online · ${(r.models || []).join(", ") || "ready"}`;
  } else {
    dot.className = "dot";
    txt.textContent = `Offline (${r.error || "unreachable"})`;
  }
}

async function startSweep() {
  const payload = {
    url: document.getElementById("url").value.trim(),
    tag: document.getElementById("tag").value.trim() || "sweep",
    concurrency: Number(document.getElementById("concurrency").value || 1),
    auto_switch_ring2: document.getElementById("auto-switch").checked,
    depths: getChecked("depths-box", Number),
    omegas: getChecked("omegas-box", Number),
    efforts: getChecked("efforts-box", Number),
    temps: getChecked("temps-box", Number),
    top_p: Number(document.getElementById("top_p").value || 0.95),
    max_tokens: Number(document.getElementById("max_tokens").value || 0),
    families: getChecked("fams-box"),
    per_family: Number(document.getElementById("per_family").value || 1),
  };
  if (!payload.efforts.length || !payload.temps.length || !payload.families.length || !payload.depths.length || !payload.omegas.length) {
    alert("Select at least one Depth, Omega, Effort, Temp, and Family!");
    return;
  }
  const res = await fetch("/api/start", {
    method: "POST", headers: {"Content-Type": "application/json"}, body: JSON.stringify(payload)
  }).then(x => x.json());
  if (!res.ok) alert(res.error || "Failed to start");
  poll();
}

async function stopSweep() {
  await fetch("/api/stop", {method: "POST"});
  poll();
}

async function clearHistory() {
  if (!confirm("Clear saved grid search history?")) return;
  await fetch("/api/clear", {method: "POST"});
  selectedCellKey = null;
  document.getElementById("detail-card").style.display = "none";
  poll();
}

function drawScatter(allCells) {
  const svg = document.getElementById("scatter");
  const W = 520, H = 260, pl = 44, pr = 18, pt = 18, pb = 34;
  const pw = W - pl - pr, ph = H - pt - pb;
  const pts = allCells.filter(c => c.completed > 0);
  if (!pts.length) {
    svg.innerHTML = `<text x="${W/2}" y="${H/2}" fill="#6e7f99" text-anchor="middle" font-size="12">Run a sweep to plot Speed vs IQ</text>`;
    return;
  }
  const maxSec = Math.max(20, ...pts.map(p => p.median_sec)) * 1.15;
  const xOf = s => pl + (s / maxSec) * pw;
  const yOf = a => pt + (1 - a) * ph;

  let out = "";
  for (let i = 0; i <= 4; i++) {
    const yy = pt + (ph * i / 4);
    const pct = 100 - i * 25;
    out += `<line x1="${pl}" y1="${yy}" x2="${W-pr}" y2="${yy}" stroke="#1f293d" stroke-dasharray="3,3"/>`;
    out += `<text x="${pl-6}" y="${yy+4}" fill="#8b9bb4" font-size="10" text-anchor="end">${pct}%</text>`;
  }
  for (let i = 0; i <= 4; i++) {
    const xx = pl + (pw * i / 4);
    const sec = Math.round(maxSec * i / 4);
    out += `<line x1="${xx}" y1="${pt}" x2="${xx}" y2="${H-pb}" stroke="#1f293d" stroke-dasharray="3,3"/>`;
    out += `<text x="${xx}" y="${H-pb+14}" fill="#8b9bb4" font-size="10" text-anchor="middle">${sec}s</text>`;
  }
  out += `<text x="${pl+pw/2}" y="${H-4}" fill="#8b9bb4" font-size="10" text-anchor="middle">Median Seconds / Task (faster &larr;)</text>`;

  const colors = {25: "#39c5cf", 50: "#3fb950", 75: "#58a6ff", 100: "#bc8cff"};
  for (const c of pts) {
    const cx = xOf(c.median_sec);
    const cy = yOf(c.accuracy);
    const r = Math.max(5, Math.min(13, 4 + Math.sqrt((c.median_out_toks || 100) / 350)));
    const col = colors[c.effort] || "#58a6ff";
    const lbl = `T${c.depth} ω${c.omega} e${c.effort}`;
    out += `<circle cx="${cx}" cy="${cy}" r="${r}" fill="${col}" fill-opacity="0.78" stroke="#fff" stroke-width="1">
      <title>${c._tag} · ${c.cell_id}&#10;Acc: ${(c.accuracy*100).toFixed(1)}% (${c.solved}/${c.completed})&#10;Med: ${c.median_sec}s · ${c.median_out_toks} tok&#10;Net: ${c.net_pts_per_hour} pts/hr</title>
    </circle>`;
    out += `<text x="${cx}" y="${cy - r - 3}" fill="#dbe6f7" font-size="9.5" text-anchor="middle">${lbl}</text>`;
  }
  svg.innerHTML = out;
}

function render(st) {
  lastState = st;
  const runDot = document.getElementById("run-dot");
  const runTxt = document.getElementById("run-txt");
  runDot.className = "dot" + (st.running ? " run" : "");
  runTxt.textContent = st.running ? "Running" : "Idle";
  document.getElementById("btn-start").disabled = st.running;
  document.getElementById("btn-stop").disabled = !st.running;

  document.getElementById("status-line").textContent = st.current_status || "Idle";
  const pct = st.progress_total > 0 ? Math.round((st.progress_done / st.progress_total) * 100) : 0;
  document.getElementById("prog-bar").style.width = pct + "%";
  document.getElementById("prog-count").textContent = `${st.progress_done} / ${st.progress_total} (${pct}%)`;
  document.getElementById("cur-task").textContent = st.current_task ? `Active: ${st.current_task}` : "";

  const lb = document.getElementById("logbox");
  const atBottom = lb.scrollHeight - lb.scrollTop - lb.clientHeight < 30;
  lb.textContent = (st.live_log || []).join("\n");
  if (atBottom) lb.scrollTop = lb.scrollHeight;

  const allCells = [];
  for (const run of (st.runs || []).slice().reverse()) {
    for (const c of (run.cells || [])) {
      allCells.push({...c, _tag: run.tag, _run_id: run.run_id, _key: `${run.run_id}:${c.cell_id}`});
    }
  }
  allCells.sort((a, b) => (b.net_pts_per_hour - a.net_pts_per_hour) || (b.accuracy - a.accuracy));
  drawScatter(allCells);

  const tb = document.getElementById("cell-tbody");
  tb.innerHTML = allCells.map(c => `
    <tr class="cell-row ${selectedCellKey === c._key ? "selected" : ""}" onclick="selectCell('${c._key}')">
      <td><span class="badge">${c._tag}</span> <span style="color:var(--muted)">${c.cell_id}</span></td>
      <td>${c.depth}</td>
      <td>${Number(c.omega).toFixed(2)}</td>
      <td><b>${c.effort}</b></td>
      <td>${Number(c.temp).toFixed(1)}</td>
      <td class="num"><span class="${c.accuracy >= 0.8 ? 'pass' : (c.accuracy < 0.5 ? 'fail' : '')}">${c.solved}/${c.completed} (${(c.accuracy*100).toFixed(0)}%)</span></td>
      <td class="num">${c.median_sec}s</td>
      <td class="num">${c.median_out_toks}</td>
      <td class="num">${c.p90_out_toks}</td>
      <td class="num">${c.median_think_ratio}x</td>
      <td class="num">${c.toks_per_solve ?? "—"}</td>
      <td class="num" style="color:var(--cyan);font-weight:700;">${c.net_pts_per_hour}</td>
    </tr>
  `).join("");

  if (selectedCellKey) {
    const found = allCells.find(c => c._key === selectedCellKey);
    if (found) renderDetail(found);
  }
}

function selectCell(key) {
  selectedCellKey = key;
  if (lastState) render(lastState);
}

function renderDetail(cell) {
  document.getElementById("detail-card").style.display = "block";
  document.getElementById("detail-title").textContent = `Per-Task Breakdown · ${cell._tag} · ${cell.cell_id}`;
  document.getElementById("detail-tbody").innerHTML = (cell.rows || []).map(r => `
    <tr>
      <td><code>${r.id}</code></td>
      <td>${r.family}</td>
      <td class="${r.ok ? 'pass' : 'fail'}">${r.ok ? 'PASS' : 'FAIL'}</td>
      <td class="num">${r.sec}s</td>
      <td class="num">${r.out_toks}</td>
      <td class="num">${r.think_ratio}x</td>
      <td>${r.finish_reason || "—"}</td>
      <td style="color:var(--muted);max-width:340px;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;" title="${(r.msg||'').replace(/"/g,'&quot;')}">${r.msg || ""}</td>
    </tr>
  `).join("");
}

async function poll() {
  try {
    const st = await fetch("/api/state").then(x => x.json());
    render(st);
  } catch (e) {}
}

buildChips("depths-box", DEPTHS, [2]);
buildChips("omegas-box", OMEGAS, [0.0]);
buildChips("efforts-box", EFFORTS, [25, 50, 75]);
buildChips("temps-box", TEMPS, [1.0]);
buildChips("fams-box", FAMILIES, ["backtest_audit", "lob_engine", "derivatives_risk", "gameloop_audit", "math_physics_ai", "perf_spatial"]);
document.getElementById("auto-switch").addEventListener("change", updateEstimate);
document.getElementById("per_family").addEventListener("input", updateEstimate);
updateEstimate();
probeEndpoint();
poll();
setInterval(poll, 2000);
</script>
</body>
</html>
"""


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt: str, *args: Any) -> None:
        return  # keep daemon log quiet

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        u = urlparse(self.path)
        if u.path in ("/", "/index.html"):
            raw = HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return
        if u.path == "/api/state":
            with LOCK:
                snap = json.loads(json.dumps(STATE))
            self._send_json(snap)
            return
        if u.path == "/api/probe":
            from urllib.parse import parse_qs
            qs = parse_qs(u.query)
            ep = (qs.get("url") or ["http://127.0.0.1:18092/v1"])[0]
            self._send_json(_probe_endpoint(ep))
            return
        self.send_error(404)

    def do_POST(self) -> None:
        u = urlparse(self.path)
        clen = int(self.headers.get("Content-Length") or 0)
        body = json.loads(self.rfile.read(clen).decode("utf-8")) if clen > 0 else {}

        if u.path == "/api/start":
            with LOCK:
                if STATE["running"]:
                    self._send_json({"ok": False, "error": "Sweep already running"}, 409)
                    return
                run_id = uuid.uuid4().hex[:8]
                rec = {
                    "run_id": run_id,
                    "tag": str(body.get("tag") or f"sweep_{run_id}"),
                    "started_at": time.strftime("%Y-%m-%d %H:%M:%S"),
                    "finished_at": None,
                    "status": "running",
                    "config": body,
                    "cells": [],
                }
                STATE["runs"].append(rec)
                STATE["running"] = True
                STATE["stop_requested"] = False
                STATE["active_run_id"] = run_id
                STATE["current_status"] = f"Starting '{rec['tag']}'..."
                _save_history()
            t = threading.Thread(target=_worker_thread, args=(body, rec), daemon=True)
            t.start()
            self._send_json({"ok": True, "run_id": run_id})
            return

        if u.path == "/api/stop":
            with LOCK:
                STATE["stop_requested"] = True
                STATE["current_status"] = "Stopping after current active request(s)..."
            _log("Stop requested by user.")
            self._send_json({"ok": True})
            return

        if u.path == "/api/clear":
            with LOCK:
                if STATE["running"]:
                    self._send_json({"ok": False, "error": "Stop active sweep before clearing"}, 409)
                    return
                STATE["runs"] = []
                STATE["live_log"] = []
                STATE["progress_done"] = 0
                STATE["progress_total"] = 0
                _save_history()
            self._send_json({"ok": True})
            return

        self.send_error(404)


def main() -> None:
    _load_history()
    srv = ThreadingHTTPServer(("127.0.0.1", PORT), Handler)
    print(f"[grid_search_ui] Listening on http://127.0.0.1:{PORT}/", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
