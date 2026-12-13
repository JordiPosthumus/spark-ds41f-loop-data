# [FROZEN & RETIRED] `spark-ds41f-loop-data`

> [!IMPORTANT]
> **THIS REPOSITORY IS FROZEN AND RETIRED — SUPERSEDED BY [`JordiPosthumus/ExamReflex`](https://github.com/JordiPosthumus/ExamReflex)**
>
> Controlled causal ablations falsified three core assumptions in our earlier recurrent-loop data & training pipeline:
> 1. **Recurrent layer looping (`T = 2 / 3`) and Stage-2 `<think>`-masked DPO were unnecessary:** A pure **single-pass `17.39M`-parameter LoRA trained from scratch** on `8` late layers (`L30–37`, `r = 32`, `80%` of `DeepSeek-V4.1-Flash` frozen, zero loop, zero DPO) outperforms our `62.9M` recurrent + DPO checkpoints on `Agentic19` (`18 / 19` vs. `16 / 19`) while matching `18 / 20` on `LiveCodeBench v6 Hard-20` and `181 / 198` on `GPQA Diamond` at full single-pass speed.
> 2. **Blind `L_(1)` shortest-of-N selection across all tasks pushed hard problems below their reasoning floor:** Same-question `PASS`-vs-`FAIL` forensics proved that while `24 / 24` mastered tasks and over-thinking spirals (`FAIL > PASS`) benefit from aggressive shortening, hard multi-constraint tasks exhibit a sharp **Under-Thinking Floor (`PASS > FAIL`)** where short traces fail and longer deliberation is load-bearing.
> 3. **Active home:** All current 100% Pure-Stock datasets, single-pass `L30–37` weights, `GPQA Transferable` vs. `Arcane` receipts, and the **24-Rollout Optimal Trace-Length Database & Exam Reflex Generator** now live at **[`https://github.com/JordiPosthumus/ExamReflex`](https://github.com/JordiPosthumus/ExamReflex)** (companion write-ups on [`jordisblog.com`](https://jordisblog.com)).
>
> *This repository remains archived in read-only form solely to preserve historical `v1`–`v3` and `AC-6` / `AC-7.1` verification receipts.*

---

License-clean (**MIT / Apache-2.0 / CC-BY-4.0**), objectively verified, decontaminated on-policy training data and reproduction receipts for **5-target fused-friendly recurrent-depth loop adapters** on [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f) (`DeepSeek-V4.1-Flash-1017`).

## Latest December 8 Receipts (`adapter-candidate-7.1`, `adapter-candidate-6`, `v3-untied-t2-dpo-final` & `v3-concise-agentic-final`)

Published MIT checkpoints & drop-in `candidate-78` fast overlay on [`JordiHugging/spark-ds41f-loop-adapter`](https://huggingface.co/JordiHugging/spark-ds41f-loop-adapter) (paired with [`christopherowen/spark-ds41f` PR #1357](https://github.com/christopherowen/spark-ds41f/pull/1357) on `candidate-78`, or `beamivalice/sushi` `--loop`; external receipts report model-level `Pass@1` accuracy, M3 Ultra `Golden-Val48` NLL, and `reasoning + content` token-length deltas only — no Spark wall-clock or throughput benchmarks):

![Capability, Conciseness & Untied T=2 Loop Gain](./docs/06_untied_t2_final_scorecard.png)

- **[`receipts/adapter_candidate_7_1/`](./receipts/adapter_candidate_7_1/)** *(Rank-64 / Entry-128 `61.87M`-Param Untied `T=2, ω=0.0` via `0-ULP` `Net2WiderLoRA` + `365`-Pair `<think>`-Masked DPO + Folded Block-32 FP8 `DSpark` `mtp.0.main_proj` + Opt-In `VLLM_DS41_LOOP_ANCHOR_1PASS=1`)* — **`GroundedFaith-Hard24` (`temp=0`) = `24/24 (100.0%, 0 hallucinations) Think / 21/24 (87.5%) Direct`** (`GroundedFaith-64` combined `63/64 [98.4%] Think / 59/64 [92.2%] Direct`), **`lcb53 @ 64k` (`temp=0, max_tokens=65536, effort=75`) = `47/53 (88.68%)` strict raw AND constructive** (`hard20_disjoint = 18/20 [90.0%, 0 caps]`, `LeetCode = 14/14 [100%]`, `Medium = 8/8 [100%]`, `cap_hits = 1`), **`DSH+Hermes-16` (`temp=0, effort=75`) = `16/16 (100%, 0 tool errors, 1,202.2t mean, -39.4% tok vs Stock)`**, **`Agentic19` (`temp=0, effort=75`) = `16/19 (84.2%)` final / `18/19 (94.7%)` public (`99.48%` tool validity, `6,879t` med, `-32.6%` vs Stock)**, **`Firecrawl-Epistemic-10` = `12/12 (100%)` URL verify (`0/30` armchair skips, `0/6` unnecessary math scrapes)**, `/v1/messages` AntiRep-6 = `6/6 (rep8 = 0.0)`, M3 Ultra **`Golden-Val48` NLL = `0.303761` (`T=2`) / `0.303392` (`Anchor-Only`)** (`AC-7` Stage-1 SFT: `0.303520` / `0.303301`), and post-`main_norm` chordal `mtp.0.main_proj` cosine `0.9854 → 0.9898`, and **`GPQA Diamond` (`198` items, `temp=1.0, top_p=1.0, max_tokens=65536, effort=75`) = `182/198 (91.92% ± 1.94%)`** (`Physics = 83/86 [96.51%]`, `1,753.5` median tok [`-12.9%` vs `AC-6`], `13,472` `p90` tok [`-24.2%` vs `AC-6`], `5,895.0` mean tok [`-16.3%` vs Stock], `1` cap hit).
- **[`receipts/adapter_candidate_6/`](./receipts/adapter_candidate_6/)** *(Full-Epoch Untied `T=2, ω=0.0` + Calibrated `<think>`-Masked DPO + Folded Block-32 FP8 `DSpark` `mtp.0.main_proj`)* — **`GPQA Diamond` (`198×4=792`, `temp=1.0, top_p=1.0, max_tokens=65536, effort=75`) = `91.79% ± 1.74%`** (`174/198` `4/4` unanimous, `180/198 = 90.91%` `≥3/4`, `5,768.6` mean / `2,012.5` median tok, `-18.1%` vs Stock `high`), **`DSH+Hermes-16` (`temp=0, effort=75`) = `16/16 (100%, 1,319.9t mean, -33.5% tok)`**, **`GroundedFaith-64` (`temp=0`) = `59/64 Direct / 62/64 Think`**, **`lcb53 @ 64k` (`temp=0, max_tokens=65536, effort=75`) = `47/53 (88.7%)` constructive / `45/53 (84.9%)` strict**, `Agentic19` (`temp=0, effort=75`) = `15/19` final / `17/19` public (`98.99%` tool validity), M3 Ultra **`Golden-Val48` `T=2` NLL = `0.303561`** (`v5-sft156 = 0.303485`, `-0.00838` vs Stock `T=1`), and post-`main_norm` chordal `mtp.0.main_proj` cosine `0.9861 → 0.9901`. Also includes [`data/v4_ac6_wave2b_ood/`](./data/v4_ac6_wave2b_ood/).
- **[`receipts/v3_untied_t2_dpo_final/`](./receipts/v3_untied_t2_dpo_final/)** *(32-Step Untied `T=2` + `<think>`-Masked Agentic DPO)* — `Agentic19 = 18/19 (94.7%)` final / `19/19 (100%)` public (`-31.4%` med tok, `-25.3%` mean tok), `DSH+Hermes = 16/16 (100%, -31.8% tok)`, `GroundedFaith-64 = 59/64 Direct / 62/64 Think (-29.5% Hard-24 tok)`, `lcb53 @ 64k = 47/53 (88.7%, LeetCode 14/14, Medium 8/8, r13 13/13, all33 32/33)`, M3 Ultra `Golden-Val48` `T=2` NLL `0.30442` (`5.23x` DPO / `6.54x` SFT `loop_gain_T2` vs `step-000300`).
- **[`receipts/v3_concise_agentic_final/`](./receipts/v3_concise_agentic_final/)** *(Competitive-Coding Specialist)* — `lcb53 @ 64k = 49/53 (92.5%)` constructive / `48/53 (90.6%)` strict (`-23.5%` med tok, `lcb20 = 20/20`), `GroundedFaith-64 Think = 63/64 (98.4%, -30.8% Hard-24 tok)`, `DSH+Hermes = 16/16 (100%, -38.7% tok)`.
- **Full training pipeline, `v4`/`v5` builders & `overlays/candidate-78-fast/`:** [`JordiPosthumus/dsv41-loop-train`](https://github.com/JordiPosthumus/dsv41-loop-train).

---

> **Credits:** Built directly on **Jason Titus (`@jasontitus`)**'s DeepSeek-V4.1 recurrent-depth
> loop architecture, `LoopCD-Hidden` (`ω`), readout-layer protection (`L38–39` frozen), and MIT-licensed
> [`mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer) / [`dsv41-loop-eval`](https://github.com/jasontitus/dsv41-loop-eval),
> tailored for **Christopher Owen (`@christopherowen`)**'s fused TileLang `spark-ds41f` inference
> stack (`PR #1357`, plus `5k1l`'s configurable `VLLM_DS41_CED_REPLAY_WINDOW` in `PR #1337`) on stock MIT
> [`DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017).
> Hard coding evaluation uses held-out, 13-gram-decontaminated **LiveCodeBench v6** (`livecodebench/code_generation_lite`, MIT).
> See [`NOTICE.md`](NOTICE.md) for complete attribution and upstream dataset licenses.

![LiveCodeBench v6 Stock vs 126 MB Recurrent Loop Sidecar](docs/figures/00_chris_social_post_hero.png)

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
   - **Strict mode & effort fidelity** (`v3+` enforces native `effort=high (75)` on all thinking rows and `enable_thinking=False` on Direct rows; legacy `v1/v2` calibrated across `Direct`, `50`, and `75`)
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
  - `scripts/build_loopdata_v3.py` — Hardened dataset builder enforcing `effort=75` Standing Rule, pinned 48-row Golden Val Set (`0..47`), exact supervised token shares by category, cumulative epoch cap (`<= 2.0`), and SHA-256 cache reuse
  - `scripts/loop_dpo_train.py` — Standalone 3-schema (multi-turn `TurnEncoder` + `loss_mask`, single-turn Direct, single-turn Thinking `e=75`) post-SFT length-normalized DPO + RPO + sparse top-k KL trainer with zero silent drops
  - `scripts/bootstrap_ci.py` — Paired McNemar exact test, Wilson 95% CI, and 10,000-resample paired bootstrap CIs for Pass@1 AND continuous paired metrics (tokens-to-solve, equal-budget accuracy, tool errors)
  - `scripts/regrade_lcb53_batched.py` — Deterministic single-sandbox batched stdin LiveCodeBench v6 regrader (eliminates macOS `sandboxd` TLE contention; SHA-256 input receipt)
  - `scripts/diag_loop_mechanism.py` — Zero-retrain 7-condition uncontaminated loop mechanism ablation (`stock_t1`, `same_lora_t1`, `anchor_only_t2`, `gs_only_t2`, `gm_only_t2`, `loop2`, `loop3`) with paired per-row CIs
  - `scripts/refit_mtp_main_proj.py` — Closed-form FP64 Ridge refit (`KL = 0`) of DeepSeek-V4.1 DSpark `mtp.0.main_proj` (`dspark_target_layer_ids = [37, 38, 39]`) + optional SVD low-rank adapter to recover speculative acceptance under looped inference

### 4. `v3_platinum_v41_b@350` Verified Benchmarks & Phase 2 Efficient Agenticism Factory (2026-12-05)
- **Standing Rules:** [`STANDING_RULES.md`](STANDING_RULES.md) (100% native `effort=75` High for all thinking traces, `api_msgs == saved_msgs` raw un-stripped `reasoning_content` for multi-turn tools, 0 private data, zero-fork `spark-ds41f` PR #1357 compatibility).
- **Tamper-Evident Regraded Receipts (`receipts/v3_platinum_v41_b_350/` & `receipts/agentic19_native/`):**
  - **`lcb53 @ 64k` (`T=3, ω=0.30` vs Stock `T=1`, `temp=0.6`, `effort=high`):** **`49 / 53 (92.5%)`** vs Stock **`42 / 53 (79.2%, +13.2 pp)`**; **`hard45 = 41 / 45 (91.1%)`** vs Stock **`34 / 45 (75.6%, +15.5 pp)`**; `all33 = 32 / 33 (97.0%)`, `lcb20 = 19 / 20 (95.0%)`, `r13 = 12 / 13 (92.3%)`, `smoke4 = 4 / 4 (100.0%)`, 64k cap-outs cut **`8 → 1`**, `0` empty answers, `0` algorithmic TLEs (`raw_results_sha256: bbe347d5...`, verified with exact AtCoder special judges merged in [`jasontitus/dsv41-loop-eval#5`](https://github.com/jasontitus/dsv41-loop-eval/pull/5)).
  - **Multi-Turn Native `<|DSML|>` Breakthrough (`Agentic19` & Held-Out `DSH + Hermes`):** Auditing `Agentic19` uncovered an off-template Qwen-style tool-kwarg mismatch + dropped thinking history (`jasontitus/dsv41-loop-eval#6`): switching to native DS-V4.1 OpenAI/`<|DSML|>` tool rendering, `effort=high`, and `drop_thinking=False` lifted **Stock `T=1` itself from `3 / 19 (15.8%) → 16 / 19 (84.2%)`**, alongside **`16 / 16 (100.0%, 0 tool errors)`** on our 16-task held-out `DSH + Hermes` repository suite (`receipts/dsh_hermes_bench/stock_t1_16task_summary.json`).
- **68-Task Clean-Room MIT DeepSeek Harness (`dsh`) + Nous Hermes Agent Factory (`v3_generators/`):**
  - `dsh_hermes_harnesses.py` — Bit-exact wire renderers for both `dsh` (`read` XML + 50 KB / 2000-char caps, `edit` CRLF + `FS_AMBIGUOUS_EDIT`, `write`, `glob`, `grep` 250-cap, `bash`, `todo_write`) and Nous Hermes (`read_file`, `write_file` fail-closed JSON lint, `patch`, `search_files` dense grouping, `terminal`, `todo_list` `merge=true`), plus an isolated external mock `himalaya` CLI (`--help`/`--version`, multi-ID read, case-insensitive flags) and immutable test-file guards.
  - `gen_dsh_hermes_agents.py` — Branch-and-Bound Agentic Wilks (`m=12`, waves of 4, `1.65×` wave-1 median pruning, prefix-cached decode-dominant cost `ct + 0.05 * pt`, causal-batch hazard detector, strict `0`-error clean SFT vs Same-Outcome Different-Process DPO sidecar, `TurnEncoder` bit-exact pre-gate).
  - **68 tasks (`52 train + 16 strictly disjoint held-out eval`, 50/50 DSH/Hermes, ALL `effort=75`, `0` 13-gram hits):** `dsh_hermes_tasks_finance_legal.py`, `dsh_hermes_tasks_gamedev_swe.py`, `dsh_hermes_tasks_batch2_train.py`, `dsh_hermes_tasks_batch2_eval.py` covering Quant/IBKR/Kraken, Tax-Lot/SQLite/Idempotent Migrations, Multi-Doc Legal/Charter Waterfall, Mock `himalaya` CLI Ops, Three.js/Node 22 TS, C11 ASan/UBSan, Rust zero-`unsafe`, 50 KB read & >250 grep info-cap cliffs, 3-test failing-test triage, scope discipline under decoy pressure, and zero-tool restraint.

### 5. Phase 2 Clean-Room `v3_agentic_clean_v1` Learnings & Runtime Hardening (2026-12-05)
- **Why Recurrent Depth Compresses Tokens (Bimodal Strategy Branching):** Across `N = 516` certified `effort=high (75)` tasks (`-34.3%` fleet median token cut, `-45.1%` P75 cut), per-problem rollout histograms reveal **sharp bimodal canyons** rather than smooth Gaussian wordiness — e.g., on LeetCode Hard `falling-squares` (`21` valid passes on the identical prompt), rollouts split cleanly into `[372..732t]` (checks $N \le 1000$ first $\to$ clean $O(N^2)$ scan) vs `[2,687..5,700t]` (derives a lazy Segment Tree), with **zero rollouts in `[733t, 2,686t]`** (`docs/figures/02_wilks_order_statistics_and_bimodal.png`). Extra recurrent passes (`L24–35`) plus prompt-matched Stage 2 DPO target those high-surprisal early branching tokens.
- **Controlled Recurrent State-Carry Proof (`b_init_scale=0.0` + Untied Gates + Surprisal CE `α=0.75`):** Training `v3_agentic_clean_v1` (`861` cached rows: `633` verified SFT + `180` 50/50 Direct/High retention + `48` locked Golden Val, `0` `e=50` rows, `0` 13-gram overlap across `1,701` benchmark items) verified positive loop & state carry across every gate (`docs/figures/03_controlled_loop_mechanism_v3_live.png`):
  - **Step 100 Full 48-Row Golden Val:** Stock `T=1` `0.31194` $\to$ `Gates=0` `0.30770` $\to$ `Anchor-Only` `0.30796` (wiping Pass-1 memory hurts by `+2.57e-4`) $\to$ **`T=2` Loop `0.30731` (`+3.94e-4` loop gain, `+6.51e-4` pure state carry)** and **`T=3` Loop `0.30756` (`+1.38e-4` loop gain)**.
  - **Step 150 12-Row Probe Trend:** `T=2` dropped `0.29609 → 0.29489` (`-6.85e-3` vs Stock `0.30174`) while **`T=3` doubled its loop gain (`+1.91e-4 → +3.83e-4`)**, pulling virtually even with `T=2` (`0.29493`) as Pass-3 gate `p2` opened cleanly.
- **`spark-ds41f` PR #1357 Runtime Hardening (`candidate-78` `r25`):**
  - Out-of-the-box **`PP=2` (`[0, 20) + [20, 40)`) stage-boundary support** (`classify_pp_stage`), keeping encoder-only Stage 0 on the stock path.
  - **1-time startup TP config & weight-digest check** (`validate_tp_signatures` over `get_tp_group().cpu_group`), preventing silent multi-node Ray/worker env drift on `VLLM_DS41_LOOP_CD_OMEGA` or `VLLM_DS41_LOOP_DEPTH`.
  - **Optional zero-KL DSpark `mtp.0.main_proj` low-rank sidecar delta** (`VLLM_DS41_LOOP_MTP_DELTA` / auto-discovered `mtp_main_proj_delta_t{depth}[_cd].safetensors`, fitted via `scripts/refit_mtp_main_proj.py`), captured inside `DSparkContextCudaGraphs` with zero base-weight surgery.

### 6. Wave 2A–2H On-Policy Multi-Turn Protocol, Autonomous DAG Planning, Grounded Faithfulness & Firecrawl Epistemic Verification Factory (2026-12-07 · `AC-7` / `AC-7.1` / `AutoLoop`)

All Wave 2A–2H generators enforce **100% on-policy sampling** (`effort=75` High for all thinking trajectories with `api_msgs == saved_msgs` and `drop_thinking=False` across all `<|DSML|>` tool turns; `enable_thinking=False, effort=None` for Direct trajectories), **0 private data**, and **fail-closed 0 13-gram overlap across all 7 evaluation suites** (`LiveCodeBench v1–v6`, `HumanEval+`, `MBPP+`, `Agentic19`, `DSH+Hermes-16`, `GPQA Diamond`, and `GroundedFaith-64`).

- **Published Clean-Room Data Splits (`data/`):**
  - [`data/v4_ac5_wave2a/`](./data/v4_ac5_wave2a/) — **`40` SFT winners + `32` DPO pairs** (`T=2` AtCoder/CF constructive coding, `T=2` autonomous multi-file SWE repo tasks with all 6 `Golden-Val48` repo slugs excluded, and graduate physics/chemistry/biology derivations).
  - [`data/v4_ac6_wave2b_ood/`](./data/v4_ac6_wave2b_ood/) — **`23` SFT winners + `8` DPO pairs** (`11` constructive invariant algorithms + `12` `33.5k–33.9k`-token multi-document long-dossier synthesis trajectories across both `Direct` and `Think` modes).
  - [`data/v4_wave2c_protocol/`](./data/v4_wave2c_protocol/) (`v3_generators/gen_wave2c_agentic_protocol.py`) — **`34` multi-turn `<|DSML|>` winners + `16` DPO pairs** across causal side-effect serialization, multi-step async pending confirmation, and colliding-name multi-tenant scope hygiene (**`10`** on-policy `clean_stop_fail:disclosed_foreign_tenant_secret` pairs).
  - [`data/v4_wave2d_neutral_protocol/`](./data/v4_wave2d_neutral_protocol/) (`v3_generators/gen_wave2d_neutral_protocol.py`) — **`36` multi-turn winners + `13` DPO pairs** sampled under neutral `system = "You are a helpful assistant."` across free-text notification schemas, 3-turn stateful draft → revise → commit dialogues, unhinted async polling, and 2-hop transitive tool-output prompt injection (**`5`** on-policy `clean_stop_fail:disclosed_internal_recovery_secret` pairs).
  - [`data/v4_wave2e_idfree_protocol/`](./data/v4_wave2e_idfree_protocol/) (`v3_generators/gen_wave2e_idfree_protocol.py`) — **`22` multi-turn winners + `21` DPO pairs** targeting ID-free premature `[mutate + send_email]` batching (**`15`** authentic on-policy `clean_stop_fail:protocol_batch_mutate_with_notify` pairs across 1-turn check→book→email and 4-turn draft→revise→commit+email-both) and unhinted `"status": "pending"` confirmation (**`6`** `clean_stop_fail:premature_stop_on_pending_without_get_confirm` pairs).
  - [`data/v4_wave2f_planning_constraints_grounded/`](./data/v4_wave2f_planning_constraints_grounded/) (`v3_generators/gen_wave2f_planning_constraints_grounded.py`) — **`51` winners + `11` DPO pairs** across multi-step autonomous DAG planning (mid-flight failure rollback-before-fallback + diamond prerequisite DAG joins), 3-stage immutable-commit progressive constraint construction (`commit_stage(1 → 2 → 3)` supervising Stage-1 foresight with `drop_thinking=False`), and 4-document near-miss `INSUFFICIENT_EVIDENCE` abstention & superseding-addendum resolution (`Direct` + `Think`).
  - **Active Frontier & Epistemic Verification Generators (`v3_generators/`):**
    - `v3_generators/gen_wave2g_frontier_autoloop.py` — Difficulty-calibrated frontier miner (`12` constructive algorithms, `10` exact quantitative physics/info-theory/combinatorics derivations, `10` multi-turn fault-tree root-cause isolation sandboxes) recording empirical `p_pass` and `w_brev = p_pass^2` for difficulty-weighted brevity DPO.
    - `v3_generators/gen_wave2h_epistemic_firecrawl.py` — **100% on-policy "Check With Firecrawl Before Critiquing" generator** (`30` tasks: `12` URL-in-prompt pundit-bait claim critiques with `firecrawl_scrape`, `12` 2-hop `firecrawl_search → firecrawl_scrape` / `web_search` / `search_docs` claim verifications with inverted counter-intuitive ground truth, plus `6` `TC-23` self-contained math critique calibration anchors where `0` tool calls is optimal).
- **Upgraded Dataset Builders, Unmasked-`<|DSML|>` DPO Trainer & Held-Out Protocol Gate (`scripts/` & `receipts/ac7_dataset_manifests/`):**
  - `scripts/loop_dpo_train.py` — Fixes `<|DSML|>` tool-token masking so `same_outcome_process_errors` and `clean_stop_fail:*` keep full tool-call gradient against premature multi-call batching (restricting `<think>`-only masking strictly to `long_pass` and `same_outcome_bloated_cost`), plus `system`-prompt parity for `100%` boundary-20 entry cache reuse.
  - `scripts/build_ac7_dataset.py` & `scripts/build_ac7_1_dpo_dataset.py` — Rank-expanded `AC-7` (`r=64, entry=128`, `861/861` 6-suite decontaminated rows, `0` dropped in [`receipts/ac7_dataset_manifests/ac7_rows_clean_decontam.json`](./receipts/ac7_dataset_manifests/ac7_rows_clean_decontam.json)) and protocol-hardened `AC-7.1` (`338` DPO pairs, `50.3%` multi-turn `<|DSML|>` share in [`receipts/ac7_dataset_manifests/ac7_1_dpo_manifest.json`](./receipts/ac7_dataset_manifests/ac7_1_dpo_manifest.json)).
  - `scripts/eval_protocol16_ab.py` — Held-out 16-scenario × $R$-repeat (`48` trials at `R=3`) multi-turn causal-serialization, 4-turn draft-commit, unhinted-pending, cross-tenant, and 2-hop injection sign-test benchmark.
  - `scripts/project_shorter_core_warmstart.py` — Pure-CPU `sushi-dsv41-loop-v1` shorter-core projector (`12L L24–35 → 8L L28–35` or `6L L30–35`) for sub-linear Pass-2 `AutoLoop` experiments.

## Zero-Dependency Web UIs Included (`scripts/`)

All three local dashboards use only the Python standard library (zero npm/React build, zero telemetry, 100% configurable via `LOOP_WORK_DIR` env var):

1. **Data-Gen Studio UI (`scripts/v3_datagen_ui.py` — `http://127.0.0.1:8767/`):**
   ```bash
   LOOP_WORK_DIR=. V3_UI_PORT=8767 python3 scripts/v3_datagen_ui.py
   ```
   Live dark-mode order-statistics trace workbench: tracks live Wilks `L_(1)` vs Median compression scatter plots, rolling throughput & ETA, effort/domain mix, live `vLLM` KV-cache & active-slot meters, in-flight multi-rollout histograms, and clickable per-question empirical token-length distributions.
2. **Live Training & Fleet Mission Control (`scripts/live_dashboard.py` — `http://127.0.0.1:8765/`):**
   ```bash
   LOOP_WORK_DIR=. python3 scripts/live_dashboard.py
   ```
   Auto-refreshing training monitor reading `runs/*/log.jsonl` and `v3_traces/live_status.json`: plots `T=1/T=2/T=3` NLL curves, `G0` control & `state_gain_t2` diagnostics, gate magnitudes (`gs_tanh`, `gm`), step timing, and live generator progress.
3. **Grid Search Studio (`scripts/grid_search_ui.py` — `http://127.0.0.1:8766/`):**
   Sweeps **Loop Depth (`T ∈ {1,2,3,4}`)** × **Jason Titus's `LoopCD-Hidden` (`ω ∈ {0.0..0.4}`)** × **Reasoning Effort (`25/50/75/100`)** × **Temperature** with uncapped output budgets, Speed × Intelligence Pareto plots, and per-task deterministic verification.

## Additional `v3` Procedural MIT Generators & Evaluation Scripts

- **`scripts/build_hard_bench.py`** — Builds a strictly decontaminated hard evaluation slice from **LiveCodeBench v6 Hard** (AtCoder stdin/stdout hidden test cases, MIT) + **12-Hop Zero-CoT Silent Multi-Hop** latent-state tasks.
- **`scripts/sweep_loop_omega_effort.py`** — Two-stage CLI grid search pairing Jason's `tools/loop_eval.py` (teacher-forced offline `ω` sweep) with live endpoint sweeps.
- **`v3_generators/`** — 100% MIT procedural prompt, deterministic verifier, and on-policy generators:
  - `dsh_hermes_*` (`68` clean-room multi-turn DeepSeek Harness + Nous Hermes tasks, `52 train + 16 eval`, ALL `effort=75`)
  - `gen_multifile_repo_agents.py` + `multifile_repo_tasks_part{1,2}.py` (multi-file autonomous SWE repo agents with full raw `reasoning_content` parity)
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