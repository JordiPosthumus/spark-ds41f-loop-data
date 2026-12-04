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

## Published Runs & Exact Reproduction

### 1. `v1b-coda2@300` (Published MIT · `Loop=2/3`, `L38–39` Frozen)
- **Hugging Face (MIT):** [`JordiHugging/spark-ds41f-loop-adapter`](https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter) (`checkpoints/v1b-coda2-step000300`)
- **Data & receipts:** `data/*.jsonl.gz` + `receipts/` (`rows.clean.decontam.json`, `0` benchmark hits).

### 2. `v2_super_coda2` (`1,690` Audited Rows · 4-Pass Trained · `L38–39` Frozen · `600` Steps)
- **Data splits (`data/v2/`):**
  - `v2_traces.jsonl.gz` (`858` verified rows: Adaptive Best-of-32 LeetCode/OpenR1-Math, Direct Stateful Execution Tracing, `≥3×` TLE→AC optimization, Multi-Function Bug Repair, ASan-verified C11, Python-verified Quant/Prob, and concise anti-slop calibration)
  - `v2_agents.jsonl.gz` (`182` verified multi-turn `run_python` DSML tool-use trajectories)
  - `v2_ret.jsonl.gz` (`300` on-policy stock retention anchors; paired with `350` `luvette` CC-BY-4.0 rows in `build_loopdata_v2.py`)
- **Decontamination receipt (`receipts/v2/`):**
  - `rows.clean.decontam.json` — **`1,690 / 1,690` kept, `0` dropped (`pass: true`)** at 13-gram against `1,597` HumanEval+ / LiveCodeBench v1–v6 / MBPP+ items (`rows_sha256: 90c9c6a8bae10ef7846eba87e242c8391caaa017678dc3259c99e5d7aa130c5f`).
- **Exact `mlx-stq-trainer` command (Apple M3 Ultra 512 GB, lossless official `MXFP4/MXFP8`, [`jasontitus/mlx-stq-trainer#3`](https://github.com/jasontitus/mlx-stq-trainer/pull/3)):**
  ```bash
  EXL3_KEEP_ATTN_SIDE=1 python tools/loop_sft_train.py \
    --pack model --entries entries_v1 --rows loopdata_v2/rows.clean.jsonl \
    --out runs/v2_super_coda2 --core 24-35 --coda-lora-layers 2 \
    --max-train-passes 4 --t2-prob 0.55 --ret-frac 0.25 --steps 600 \
    --rows-per-step 4 --rows-per-pass 4 --pass-tokens 12288 \
    --lr 1e-4 --gate-lr-mult 20.0 --lora-lr 3e-5 --wd 0.01 \
    --lam-kl 0.2 --kl-window 256 --kl-topk 128 \
    --lam-stop 0.1 --stop-ce-mask-below 250 --stop-id 128822 \
    --lora-rank 32 --entry-rank 64 --scale 2.0 \
    --targets wq_a,wkv,wq_b,wo_b,w2 --indep-cursors --seed 0 \
    --ckpt-every 100 --val-rows 48 --val-every 100 \
    --probe-val-every 25 --probe-val-rows 12
  ```
- **Training status:** Complete (`step-000600` exported as `v2-super-coda2@600`, serving live at `T=2, ω=0.20, CED 2560`).

### 3. `v3a_clean_v4` (Wave 1 Audited · **100% On-Policy** · Pure `Effort: 75` Wilks Bottom-5% + Concise On-Policy Direct Multi-Hop + Post-SFT DPO)
- **Full On-Policy Audit (`2026-12-04`):** [`docs/POLICY_AUDIT.md`](docs/POLICY_AUDIT.md)
  - During the initial Wave 1 run (`v3a_concise_v4`), we audited every subset after observing `12.7×` gradient spikes (`max 15.73`) and `6.5×` KL spikes (`max 0.942`). We **halted training immediately**, **purged all `150` off-policy synthetic `v3_silent_multihop` rows** and `20` legacy `leetcode_agent_ring2` rows with retroactive `effort=50` bucketing, and replaced them with **`48` 100% on-policy concise Direct multi-hop traces** (`v3_generators/gen_onpolicy_direct_multihop.py`, generated natively by stock `DeepSeek-V4.1-Flash` with `thinking=False`, Wilks shortest-of-8 brevity selection, ~12% of supervised rows).
  - **Every single supervised (`sup`) row in `v3a_clean_v4` is now 100% on-policy** (stock `DeepSeek-V4.1-Flash-1017`, authentic native effort/mode headers, execution-verified, zero truncations).
- **Full methodology & live empirical refinements:** [`docs/v3_order_statistics_methodology.md`](docs/v3_order_statistics_methodology.md)
  - 100% pure `Effort: 75 (high)` on-policy order-statistics sampling (`m = 20` verified passes → Wilks bottom-5% `L_(1)`), dynamic `1.6×` median right-tail runaway cap (strictly conservative), procedural template deduplication (`--max-per-template 2`), and zero-cost on-policy DPO sidecar triplets `(chosen = L_(1), rejected_long_pass = L_(m), rejected_fail = longest_clean_fail)`.
  - **`60` Classic Public-Domain Literature close-reading rows** (`scripts/gen_v3_classic_lit_ret.py`) verified for exact verbatim quotation (`quote in passage`), crisp prose, and `-33.5%` tighter `<think>`.
  - Built on **Jason Titus's `mlx-stq-trainer` v4 (`9b179c6`)** (`--sushi-compat`, `--freeze-lora-steps 50`, `--anchor-dropout 0.15`, `--lam-stop 0.0 --stop-ce-mask-below 0`), followed by an 80-step post-SFT on-policy DPO polish (`scripts/loop_dpo_train.py`) using frozen Stock `T=1` `teacher_states` as $\pi_{\text{ref}}$.
- **Data splits (`data/v3a/`):**
  - `v3_concise_traces_wave1.jsonl.gz` (`207` verified pure `Effort: 75` Wilks bottom-5% traces; Wave 2 scaling to `500` in progress)
  - `v3_classic_lit_ret.jsonl.gz` (`60` verified pre-1928 public-domain Classic Literature close-reading traces)
  - `v3_stock_thinking_ret.jsonl.gz` (`142` on-policy Stock Thinking retention traces)
  - `dpo_pairs_v3a.jsonl.gz` (`172` zero-cost on-policy DPO triplets; median `long_pass / chosen = 2.54×`, `fail / chosen = 2.99×`)
- **Decontamination receipt (`receipts/v3a/`):**
  - `rows.clean.decontam.json` — **`803 / 803` kept, `0` dropped (`pass: true`)** across `1,597` HumanEval+ / LiveCodeBench v1–v6 / MBPP+ items (`median 1,056t`, `max 6,880t`, down from `19,755t` in `v2`).
- **Scripts:**
  - `scripts/gen_v3_concise_traces.py` — Pure `e=75` `m = 20` order-statistics + DPO sidecar trace factory
  - `scripts/gen_v3_classic_lit_ret.py` — Deterministic Classic Literature close-reading retention generator
  - `scripts/build_loopdata_v3.py` — Wave 1/Wave 2 dataset builder with authentic effort-header & `<think>` preservation and SHA-256 `entries_v1` cache reuse
  - `scripts/loop_dpo_train.py` — Standalone post-SFT length-normalized DPO + RPO + sparse top-k KL trainer for `mlx-stq-trainer`
  - `scripts/v3_datagen_ui.py` — Live Order-Statistics Data-Gen Studio (`http://127.0.0.1:8767/`)

## Grid Search Studio (`Depth × Omega × Effort × Temp`) & `v3` Procedural MIT Generators

- **`scripts/grid_search_ui.py`** — Self-contained dark-mode web dashboard (`http://127.0.0.1:8766/`) for sweeping **Loop Depth (`T ∈ {1,2,3,4}`)** × **Jason Titus's `LoopCD-Hidden` (`ω ∈ {0.0..0.4}`)** × **Reasoning Effort (`25/50/75/100`)** × **Temperature** with uncapped output budgets, optional automated Ring Two reboots, live Speed × Intelligence Pareto plots, and per-task deterministic verification.
- **`scripts/build_hard_bench.py`** — Builds a strictly decontaminated hard evaluation slice from **LiveCodeBench v6 Hard** (AtCoder stdin/stdout hidden test cases, MIT) + **12-Hop Zero-CoT Silent Multi-Hop** latent-state tasks.
- **`scripts/sweep_loop_omega_effort.py`** — Two-stage CLI grid search pairing Jason's `tools/loop_eval.py` (teacher-forced offline `ω` sweep) with live endpoint sweeps.
- **`v3_generators/`** — 100% MIT procedural prompt, deterministic verifier, and on-policy generators:
  - `gen_onpolicy_direct_multihop.py` (100% on-policy concise Direct multi-hop Wilks shortest-of-8 generator across variable tracking, pointer chasing, modular DAGs, and FSMs — replaces deprecated off-policy `gen_silent_multihop.py`)
  - `gen_c11_systems.py` + `gen_multilang_pack.py` (`56` MIT execution-verified systems tasks: `24` C11 ASan/UBSan + `10` C++20 ASan/UBSan + `12` zero-`unsafe` Rust + `10` Node22 TypeScript)
  - `gen_finance_trading.py` (Limit Order Book matching, compound backtest bug audits, CRR Binomial/Black-Scholes/Greeks)
  - `gen_gamedev.py` (fixed-timestep ECS audits, 3D Ray-AABB + weighted A*, `O(N²) → Spatial Hash ≥ 5×`, and 9-file long-context mini-repo audits)
  - `run_v3_trace_factory.py` (pure on-policy multi-effort verified trace factory)

## Repository Layout

- `scripts/` — Reproducible trace generation, verification, dataset building, decontamination, and Grid Search Studio UI (`grid_search_ui.py`).
- `v3_generators/` — 100% MIT procedural generators & deterministic execution verifiers.
- `receipts/` — SHA-256 decontamination receipts (`decontam.json`), dataset manifest (`manifest.json`), and generation stats.
- `NOTICE.md` — Full credits and per-bucket license audit.
- `LICENSE` — MIT License for all original scripts, synthetic puzzles, and stock `DeepSeek-V4.1-Flash-1017` generations.
