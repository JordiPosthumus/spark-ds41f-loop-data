# `spark-ds41f-loop-data`

License-clean (**MIT / Apache-2.0 / CC-BY-4.0**), objectively verified, decontaminated on-policy
training data and reproduction scripts for **5-target fused-friendly recurrent-depth loop adapters**
on [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)
(`DeepSeek-V4.1-Flash-1017`).

> **Credits:** Built directly on **Jason Titus (`@jasontitus`)**'s DeepSeek-V4.1 recurrent-depth
> loop architecture, `LoopCD-Hidden` (`ω`), readout-layer protection (`L38–39` frozen), and MIT-licensed
> [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) / [`dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval),
> tailored for **Christopher Owen (`@christopherowen`)**'s fused TileLang `spark-ds41f` inference
> stack (`PR #1357`, plus `5k1l`'s configurable `VLLM_DS41_CED_REPLAY_WINDOW` in `PR #1337`) on stock MIT
> [`DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
> Hard coding evaluation uses held-out, 13-gram-decontaminated **LiveCodeBench v6** (`livecodebench/code_generation_lite`, MIT).
> See [`NOTICE.md`](NOTICE.md) for complete attribution and upstream dataset licenses.

## Why This Recipe Exists

1. **100% License-Clean Provenance:** Every upstream prompt source and generated trace is strictly
   **MIT**, **Apache-2.0**, or **CC-BY-4.0** (no ShareAlike, no NonCommercial, no third-party
   unlicensed adapters used during generation).
2. **Tailored for `spark-ds41f` Fused Kernels (`5-target` LoRA):**
   - Targets **`{wq_a, wkv, wq_b, wo_b, shexp_w2}`** at `rank=32` (dropping `wo_a`, `shexp_w1`, `shexp_w3`),
     paired with `spark-ds41f` PR #1357's `lora_delta_mxfp8` fast path so fused `wo_a + MXFP8 act_quant`
     and fused `SiluAndMulWithClamp.forward_mxfp8` stay 100% intact.
   - Trained natively on lossless official **`MXFP4/MXFP8`** (`KLD = 0.000`, zero 1.75bpw STQ mismatch)
     over `core = 24..35`, `coda = 36..39`, `max_train_passes = 3` (`T ∈ {2, 3}`), so a single adapter
     serves `depth=1` (bitwise stock), `depth=2` (fast sweet spot), and `depth=3` (maximum depth).
3. **High-Signal Verified Data Mix:**
   - **Best-of-4 verified `LeetCode Hard/Medium`** (subprocess unit-test execution + runtime & conciseness selection)
   - **Best-of-4 verified `OpenR1-Math` Olympiads** + **GSM8K** (exact symbolic/numeric verification)
   - **Best-of-3 programmatic state-tracking / code-execution puzzles** (0% contamination possible)
   - **Verified multi-turn `run_python` DSML tool-use trajectories**
   - **OpenCASCADE-verified parametric 3D CAD (`build123d`)** (valid single solid + exact bbox + closed-form volume gate)
   - **Explicit multi-effort calibration** (`Direct`, `effort=low (50)`, `effort=high (75)`)
   - **Best-of-4 anti-slop direct-craft prose** (~3–4%, cliché-rejected, burstiness-scored)
   - **On-policy retention anchors** (`luvette` CC-BY-4.0 + stock `UltraChat` MIT Direct)
   - **Full 13-gram decontamination** against LiveCodeBench v1–v6, HumanEval+, and MBPP+ (`receipts/`).

## Status

- **Data generation (2× DGX Spark rings on stock MIT `DeepSeek-V4.1-Flash-1017`):** Actively running now — compressed verified `.jsonl.gz` splits + SHA-256 `decontam.json` receipts will be pushed here as soon as generation and post-build decontamination finish.
- **5-target fused-friendly loop adapter (`wq_a, wkv, wq_b, wo_b, shexp_w2`, `r=32`, lossless `MXFP4/MXFP8`):** Training immediately after on Apple M3 Ultra 512 GB via Jason Titus's MIT [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer).

## Grid Search Studio (`Depth × Omega × Effort × Temp`) & `v3` Procedural MIT Generators

- **`scripts/grid_search_ui.py`** — Self-contained dark-mode web dashboard (`http://127.0.0.1:8766/`) for sweeping **Loop Depth (`T ∈ {1,2,3,4}`)** × **Jason Titus's `LoopCD-Hidden` (`ω ∈ {0.0..0.4}`)** × **Reasoning Effort (`25/50/75/100`)** × **Temperature** with uncapped output budgets, optional automated Ring Two reboots, live Speed × Intelligence Pareto plots, and per-task deterministic verification.
- **`scripts/build_hard_bench.py`** — Builds a strictly decontaminated hard evaluation slice from **LiveCodeBench v6 Hard** (AtCoder stdin/stdout hidden test cases, MIT) + **12-Hop Zero-CoT Silent Multi-Hop** latent-state tasks.
- **`scripts/sweep_loop_omega_effort.py`** — Two-stage CLI grid search pairing Jason's `tools/loop_eval.py` (teacher-forced offline `ω` sweep) with live endpoint sweeps.
- **`v3_generators/`** — 100% MIT procedural prompt, deterministic verifier, and pure-CPU training generators:
  - `gen_silent_multihop.py` (pure-CPU zero-CoT variable tracking, pointer chasing, modular DAGs, FSMs)
  - `gen_finance_trading.py` (Limit Order Book matching, compound backtest bug audits, CRR Binomial/Black-Scholes/Greeks)
  - `gen_gamedev.py` (fixed-timestep ECS audits, 3D Ray-AABB + weighted A*, `O(N²) → Spatial Hash ≥ 5×`, and 9-file long-context mini-repo audits)
  - `run_v3_trace_factory.py` (pure on-policy multi-effort verified trace factory)

## Repository Layout

- `scripts/` — Reproducible trace generation, verification, dataset building, decontamination, and Grid Search Studio UI (`grid_search_ui.py`).
- `v3_generators/` — 100% MIT procedural generators & deterministic execution verifiers.
- `receipts/` — SHA-256 decontamination receipts (`decontam.json`), dataset manifest (`manifest.json`), and generation stats.
- `NOTICE.md` — Full credits and per-bucket license audit.
- `LICENSE` — MIT License for all original scripts, synthetic puzzles, and stock `DeepSeek-V4.1-Flash-1017` generations.
