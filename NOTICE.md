# Attribution, Credits & License Notice

This repository contains license-clean, reproducible data-generation, verification,
decontamination, and training recipes for **5-target fused-friendly recurrent-depth loop adapters**
targeting `spark-ds41f` (DeepSeek-V4.1-Flash-1017).

## Core Architecture & Engineering Credits

- **Jason Titus (`@jasontitus`):** Inventor/author of the DeepSeek-V4.1 recurrent-depth loop
  architecture (`WorkspaceEntry` per hyper-connection stream, boundary-20 detached stem SFT,
  free `T=1` KL anchor, `sushi-dsv41-loop-v1` adapter layout, and `R5-A@300` proof-of-concept),
  and author of [`jasontitus/mlx-stq-trainer`](https://github.com/jasontitus/mlx-stq-trainer)
  (**MIT License**, evolved from `UnstableLlama/exl3-qlora` and Turboderp's `ExLlamaV3`).
  All training here uses Jason's MIT-licensed `mlx-stq-trainer` engine with native official
  `MXFP4/MXFP8` `mx.gather_qmm` support.
- **Christopher Owen (`@christopherowen`):** Author of
  [`christopherowen/spark-ds41f`](https://github.com/christopherowen/spark-ds41f)
  (**Apache-2.0**), the lossless FP8/MXFP4 TileLang inference stack for DGX Spark whose fused
  kernels (`wo_a + act_quant`, `SiluAndMulWithClamp.forward_mxfp8`, `mhc.pre`) motivated our
  5-target fused-friendly LoRA design (`wq_a, wkv, wq_b, wo_b, shexp_w2`).
- **LoopCD-Hidden:** Contrastive depth extrapolation (`arXiv:2610.02185`) and `beamivalice/sushi#280`.
- **DeepSeek:** Base weights [`deepseek-ai/DeepSeek-V4.1-Flash-1017`](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017)
  (**MIT License**). All synthetic traces in this repo were generated strictly from stock
  unmodified `DeepSeek-V4.1-Flash-1017` (`depth=1`, zero third-party adapters) on `spark-ds41f`
  rings with the **CED 2560-token replay fix applied** (`VLLM_DS41_CED_REPLAY_WINDOW=2560`:
  Ring One on `site-ced-2560-ring1.local.json`; Ring Two on `candidate-78` + `ced78-overlay-v2`).

## Upstream Dataset Provenance & Licenses

Every dataset source included in our training mix was audited before download; sources carrying
ShareAlike (`CC-BY-SA`) or NonCommercial (`CC-BY-NC`) terms were explicitly excluded.

| Bucket | Upstream Prompt / Data Source | Upstream License | Verification Gate |
|---|---|---|---|
| Public verified SFT anchor | [`luvette/DeepSeek-V4.1-Flash-SFT`](https://huggingface.co/datasets/luvette/DeepSeek-V4.1-Flash-SFT) | **CC-BY-4.0** | Upstream `verified=True` + 13-gram decontam |
| Coding (`pass@1` & Best-of-4) | [`newfacade/LeetCodeDataset`](https://huggingface.co/datasets/newfacade/LeetCodeDataset) (`train` split) + stock `DeepSeek-V4.1-Flash-1017` | **Apache-2.0** + **MIT** | Isolated subprocess Python unit-test execution (`rc == 0`), runtime & conciseness selection |
| Olympiad & Competition Math | [`open-r1/OpenR1-Math-220k`](https://huggingface.co/datasets/open-r1/OpenR1-Math-220k) + stock `DeepSeek-V4.1-Flash-1017` | **Apache-2.0** + **MIT** | Exact normalized `\boxed{...}` symbolic/numeric equivalence |
| Grade-School Math | [`openai/gsm8k`](https://huggingface.co/datasets/openai/gsm8k) (`train` split) + stock `DeepSeek-V4.1-Flash-1017` | **MIT** | Exact numeric match against ground truth |
| Synthetic State-Tracking Puzzles | Programmatically generated Python FSM/DP/stack/recurrence tasks + stock `DeepSeek-V4.1-Flash-1017` | **MIT** | Exact Python-executed ground truth (0% contamination possible) |
| Multi-Turn Tool-Use (`run_python`) | `LeetCodeDataset` (`train`) + real sandboxed `run_python` tool loop on stock `DeepSeek-V4.1-Flash-1017` | **Apache-2.0** + **MIT** | Real tool execution + final full unit-test pass (`rc == 0`) |
| Direct-Craft Anti-Slop Prose | Original prompts + Best-of-4 stock `DeepSeek-V4.1-Flash-1017` | **MIT** | Zero AI-slop clichés, repetition filter, lexical richness + burstiness score |
| Direct Concise Comms & False-Premise Traps | Original prompts + Best-of-4 stock `DeepSeek-V4.1-Flash-1017` | **MIT** | Rejects filler preambles/recaps & clichés, verifies false-premise detection, ranks signal density |
| Strict JSON & Multi-Constraint Following | Original schema/constraint specs + Best-of-4 stock `DeepSeek-V4.1-Flash-1017` | **MIT** | Deterministic Python verification (`json.loads` exact schema/types/values, exact sentence/bullet/word/keyword/format checks) |
| Parametric 3D CAD (`build123d`) | Original mechanical part specs + Best-of-4 stock `DeepSeek-V4.1-Flash-1017` | **MIT** | Real OpenCASCADE (`build123d`) execution: valid single solid, exact bbox & closed-form volume |
| Retention (KL-only anchor) | [`HuggingFaceH4/ultrachat_200k`](https://huggingface.co/datasets/HuggingFaceH4/ultrachat_200k) (`train_sft`) + stock `DeepSeek-V4.1-Flash-1017` | **MIT** | On-policy stock Direct & Thinking completions (filtered for fluff/SEO) |
| Classic Public-Domain Literature Close-Reading (`v3`) | 18 pre-1928 public-domain works via official PGLAF mirror (`aleph.pglaf.org`: Austen, Melville, Shelley, Doyle, Poe, Thoreau, Conrad, Twain, Dickens, Wilde, Brontë, Stevenson, Wells, Hawthorne, Woolf, Marcus Aurelius, Epictetus, Mill) + stock `DeepSeek-V4.1-Flash-1017` | **Public Domain** + **MIT** | Exact verbatim quote substring verification (`quote in passage`), 50–165 word completeness/brevity gate, zero chatbot filler, `m = 8` shortest-`<think>` selection |
| `v3` Order-Statistics Concise Traces & On-Policy DPO Triplets | `LeetCodeDataset` (`train`) + `OpenR1-Math-220k` + `v3_generators/` MIT procedural Finance/GameDev + stock `DeepSeek-V4.1-Flash-1017` (`Effort: 75`) | **Apache-2.0** + **MIT** | Strict `m = 20` independent verified passes (`L_(1)` bottom-5% Wilks winner + zero-cost DPO triplets `(chosen=L_(1), rejected_long_pass=L_(m), rejected_fail=longest_clean_fail)`) |

## Decontamination Benchmarks (Excluded Only — Never Trained On)

- `livecodebench/code_generation_lite` (`v1`–`v6`)
- `evalplus/humanevalplus` (**Apache-2.0**)
- `evalplus/mbppplus` (**Apache-2.0**)

All training rows pass both pre-generation and post-build 13-gram word-shingle decontamination
via `mlx-stq-trainer/tools/loop_decontam.py` with SHA-256 receipts stored under `receipts/`.
