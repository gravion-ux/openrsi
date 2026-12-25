# OpenRSI

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/study8677/openrsi?style=social)](https://github.com/study8677/openrsi/stargazers)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/study8677/openrsi/pulls)

**English** | [中文](./README_zh.md)

> An open-source **Recursive Self-Improvement (RSI)** engine — let your AI Agent rewrite its own code, verify in sandboxes, and evolve automatically.

OpenRSI explores how AI systems can improve themselves systematically, verifiably, and safely. Instead of treating "self-improvement" as a single vague concept, OpenRSI separates it into two complementary tracks:

1. **[Harness-RSI](./harness-rsi/README.md)** — Evolving everything *around* the model (agent code, prompts, tools, memory, workflows, and search strategies) while keeping model weights frozen.
2. **[Model-RSI](./model-rsi/README.md)** — Evolving the model's *internal weights* through self-generated trajectories, verifiable rewards, and automated post-training loops.

---

## Start with the evidence

On the 48 CompactBench practice cases (default seed group), the archived scores for v1 and v2.5 are **0.7622 and 0.8059**, a difference of **4.37 percentage points**. The summaries do not identify the exact provider model build. A separate starter comparison shows a limit. The Gen 4 2B model scored **0.6155** with simple truncation and **0.5278** with the evolved compactor. Test the pairing on the intended workload.

| Question | Source files | Scope |
|---|---|---|
| How many more probes earned full credit? | [v1](harness-rsi/reports/cb_practice48_openrsi_v1.summary.json) · [v2.5](harness-rsi/reports/cb_practice48_openrsi_v2_5.summary.json) | 3,535 to 3,624 out of 4,546 probes. The benchmark computes the overall score separately. |
| Does the smaller model benefit? | [Six recorded combinations](model-rsi/reports/flywheel_ablation_4way.json) | Each uses 102 starter probes. Compare within this suite only. |
| Which cases were held out? | [Experiment log](model-rsi/reports/phase4_flywheel_report.md) · [Data loader](model-rsi/model_rsi/tasks/flywheel_data.py) | 36 train, 6 validation and 6 held-out cases. Six cases give limited evidence of generalization. |

```bash
python3 scripts/inspect_results.py --check
(cd model-rsi && uv run --frozen --python 3.12 model-rsi audit-splits)
(cd model-rsi && uv run --frozen --python 3.12 model-rsi audit-holdout)
(cd model-rsi && uv run --frozen --python 3.12 python -m pytest tests -q -rs)
(cd harness-rsi && uv run --frozen --python 3.12 python -m pytest tests -q -rs)
```

The first command reads and validates the archived results offline using only the Python standard library (zero training or live LLM inference), displaying the two Flywheel probe subsets separately:

```text
  Model-RSI Phase 4/4.2 (Flywheel)     gens=5 (promoted=3, rejected=1)
    249-probe subset (Gen 0-3): base=0.5315 peak=0.5928 (Gen 3)
    260-probe subset (Gen 4): held_out=0.5844 (different shuffled subset; no cross-subset delta)
```

The remaining commands use `uv` and Python 3.12 (with network access only for initial dependency installation) to audit case isolation, independent held-out splits, predefined control/ablation pairs, verifiers, and middleware; without raw trajectory exports (`*.traces.jsonl` / `cb_practice48_openrsi_v1.jsonl`), one optional trace test in each suite skips (`2 skipped` total). GPU training is a separate [Colab workflow](model-rsi/colab/).

The frozen export contains 732 rows and 714 original task IDs. Each of 18 IDs covers two different prompts. The loader gives those variants stable prompt-digest suffixes while preserving order, content and split membership. The complete frozen export counts 4,659 probe occurrences separately from the 4,546 practice probes.

---

## Architecture Overview

Both tracks share the same core scientific loop: **Propose → Execute in Sandbox → Verify & Score → Gate & Archive**. Together, they form a dual-loop flywheel:

```mermaid
flowchart TB
    subgraph Outer["Outer Loop: Harness-RSI (Fast, Low-Cost)"]
        H1["Current Harness<br/>(Code / Prompts / Tools / Workflows)"] --> H2["Diagnose Failures &<br/>Propose Patch"]
        H2 --> H3["Isolated Sandbox<br/>Run & Evaluate"]
        H3 --> H4{"Score Improved &<br/>Checks Pass?"}
        H4 -- Yes --> H5["Commit & Archive<br/>New Lineage"]
        H4 -- No --> H6["Rollback & Log<br/>Failure Trace"]
        H5 --> H1
        H6 --> H1
    end

    subgraph Inner["Inner Loop: Model-RSI (Deep, High-Ceiling)"]
        M1["Current Model Weights"] --> M2["Rollout & Self-Play<br/>in Sandbox"]
        M2 --> M3["Automated Verifier<br/>(Tests / Execution / Rubrics)"]
        M3 --> M4["Post-Training<br/>(SFT / DPO / GRPO / RLVR)"]
        M4 --> M5{"Held-Out Eval<br/>Gate Pass?"}
        M5 -- Yes --> M6["Promote Checkpoint"]
        M5 -- No --> M7["Discard & Adjust<br/>Curriculum"]
        M6 --> M1
        M7 --> M1
    end

    H5 -. "Verified trajectories &<br/>distillation data" .-> M3
    M6 -. "Stronger base model<br/>proposes better patches" .-> H2
```

### Why the Dual-Loop Flywheel Matters

- **Harness-RSI feeds Model-RSI**: A stronger harness (better search, verification, and tool use) solves harder problems and produces high-signal, verified trajectories that can be distilled into model weights.
- **Model-RSI feeds Harness-RSI**: A stronger base model diagnoses subtle harness bugs more accurately and writes higher-quality code/prompt mutations in fewer iterations.

---

## Harness-RSI vs. Model-RSI

| Dimension | [Harness-RSI](./harness-rsi/README.md) | [Model-RSI](./model-rsi/README.md) |
| :--- | :--- | :--- |
| **What Evolves** | Agent source code, prompts, tools, memory, routing, search & planning logic | Neural network parameters (LoRA / full weights) |
| **Model Weights** | Frozen (works with closed APIs or open weights) | Updated via automated training loops (requires open weights) |
| **Iteration Cycle** | Minutes to hours | Hours to days |
| **Compute & Cost** | Low — API / inference cost + lightweight sandboxes | High — GPU cluster for rollouts + RL/SFT training |
| **Primary Methods** | Code self-editing, prompt optimization, tool synthesis, evolutionary archive (e.g., MAP-Elites) | Rejection sampling (STaR), RLVR (GRPO/PPO), DPO, self-play curriculum |
| **Rollback & Auditability** | Trivial — `git revert` and human-readable diffs | Heavier — checkpoint versioning and benchmark regression suites |
| **Main Failure Modes** | Overfitting to benchmark tests, reward hacking, brittle patches | Model collapse, catastrophic forgetting, reward hacking |
| **Best Starting Point** | **Start here** — fast feedback, transparent diffs, immediate utility | Build next — once verified tasks and harness trajectories exist |

---

## Design Principles

1. **Verifiable Progress Over Vibes**: Every self-modification must be judged by deterministic execution, unit tests, or strictly isolated evaluation suites—never by an ungrounded self-score alone.
2. **Immutable Evaluator, Mutable Target**: The agent is allowed to edit the target harness or generate training data, never the grading harness or held-out test set.
3. **Sandbox-First Safety**: All candidate code changes and model rollouts execute inside isolated sandboxes with strict resource, network, and time limits.
4. **Lineage & Archive Over Blind Greedy Hill-Climbing**: Keep a versioned tree of candidates so evolution can branch, backtrack, and preserve diverse solutions rather than collapsing into a local optimum.
5. **Reproducible & Open**: Every evolution run should emit inspectable traces, diffs, scores, and seeds.

---

## Verified Results (Harness-RSI MVP, Archived Runs)

Powered locally by `codex exec` via ChatGPT OAuth (`model_reasoning_effort="low"`, zero extra API fee; exact provider model build IDs are not recorded in the archived `.summary.json` files), OpenRSI evolved context compactors from naive baselines:

1. **OpenRSI Context-Compaction Arena (`14k–15k` tokens → `18%` budget, hidden `pytest`)**:
   - Baseline v0 (sliding window) → **`0.000`** on `2` train cases & `1` unseen held-out case (`h1_billing_ledger`)
   - RSI Gen 3 (`harness/compactor.py`) → **`1.000` (`16/16` tests)** on `2` train cases & **`1.000` (`8/8` tests)** on `1` unseen held-out case (`83.3%` train compression)
2. **CompactBench Official Full `practice` Suite (Archived Summaries — `48/48` cases, `seed_group="default"`, ~32k tokens, 8 adversarial families mixed, 4 drift cycles, `4,546` probes, budget `2,048` tokens)**:
   - `OpenRSICompactor` v1 (`0.2.2`, Delta Ledger): `0.7622 [95% CI: 0.7400, 0.7839]` (`3,535/4,546` full-credit, `0` budget violations)
   - `OpenRSICompactor` v2 (`0.2.4`, 2-Pass Audit): `0.7673 [95% CI: 0.7502, 0.7854]` (`3,458/4,546` full-credit — fewer full-credit probes than v1 due to budget eviction, `0` violations)
   - **`OpenRSICompactor` v2.5 (`0.2.5`, Protected Packer)**: **`0.8059 [95% CI: 0.7843, 0.8287]`** (`3,624/4,546` full-credit, **+4.37 points over v1** in archived summaries, Cycle 0→4: `0.8985 → 0.7169`, drift resistance `0.8032`, `0.0%` hallucination, `0` budget violations).
3. **Extreme `1,024`-Token Stress Test (~50× Compression, `practice / stress_1024`, `4` cases, 4 drift cycles, `387` probes, budget `1,024` tokens)**:
   - `built-in:codex-cli` (Codex CLI default): `0.4061 [95% CI: 0.3574, 0.4652]` (`149/387` full-credit, Cycle 0→4: `0.7763 → 0.3250`, stale `11.4%`)
   - **`OpenRSICompactor` v2.5 (`0.2.5`)**: **`0.5770 [95% CI: 0.4842, 0.6457]`** (**+17.09 pts with non-overlapping 95% CIs**, `221/387` full-credit, drift resistance `0.6403` vs `0.3750`, stale `3.8%`, `0` budget violations) — see full tables & charts in [`harness-rsi/reports/cb_leaderboard.md`](./harness-rsi/reports/cb_leaderboard.md).

---

## Experiment Ledger (Models, Seeds, Budgets, Splits & Negative Results)

All metrics below are from **checked-in archived outputs** (no live LLM or GPU runs were executed during offline CI verification). Suites and probe denominators are kept strictly separate.

| Track / Run | Model / Compactor | Seed / Split / Denominator | Budget & Decoding | Outcome (Archived) | Source |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Harness Arena** | `codex exec` (`codex-default`, `low`) + `compactor.py` | 2 train (`16` tests) / 1 held-out (`8` tests), disjoint target files | `18%` budget (`2,275`–`2,816` tok) | Gen 0 `0.000` → Gen 3 `1.000` (`16/16` train, `8/8` HO); Gen 1–2 `invalid` | [`evolution_history.json`](harness-rsi/reports/evolution_history.json) |
| **CB `practice` Full** | `codex exec` (`codex-default`, build ID unlogged) + `OpenRSICompactor` v1 / v2 / v2.5 | `practice`, `seed_group="default"`, `48` cases, `4,546` probes | `2,048` tok/cycle, 4 drift cycles | v1 `0.7622` (`3,535/4,546`) → v2 `0.7673` (`3,458/4,546`) → v2.5 `0.8059` (`3,624/4,546`), `0` violations | [`cb_practice48_openrsi_v1.summary.json`](harness-rsi/reports/cb_practice48_openrsi_v1.summary.json), [`cb_practice48_openrsi_v2.summary.json`](harness-rsi/reports/cb_practice48_openrsi_v2.summary.json), [`cb_practice48_openrsi_v2_5.summary.json`](harness-rsi/reports/cb_practice48_openrsi_v2_5.summary.json) |
| **CB `stress_1024`** | `codex exec` (`codex-default`, build ID unlogged) + `codex-cli` vs v2.5 | `practice`, `seed_group="stress_1024"`, `4` cases, `387` probes | `1,024` tok/cycle, 4 drift cycles | `0.4061` (`149/387`) vs **`0.5770`** (`221/387`, `+17.09` pts), `0` violations | [`cb_stress1024_codex_cli.summary.json`](harness-rsi/reports/cb_stress1024_codex_cli.summary.json), [`cb_stress1024_openrsi_v2_5.summary.json`](harness-rsi/reports/cb_stress1024_openrsi_v2_5.summary.json) |
| **CB Independent Dev** | `codex exec` (`codex-default`) + `OpenRSICompactor` v1 → v2 / v2.5 | `openrsi_dev` (`6` cases, `552` probes); `openrsi_dev_v3` (`6` cases, `570` probes, MD table) | `2,048` tok/cycle, 0 overlap with `default` | `openrsi_dev`: `0.7389` → `0.8096` (`452/552`); `openrsi_dev_v3`: v2 `0.727` → v2.5 `0.769` (`433/570`), v3.0/v3.1 reverted | [`cb_evolution_history.json`](harness-rsi/reports/cb_evolution_history.json), [`cb_leaderboard.md`](harness-rsi/reports/cb_leaderboard.md) |
| **Model-RSI Run 1** | `Qwen/Qwen2.5-1.5B-Instruct` (Colab L4) | `seed=42`; Train `144` CD + `48` MBPP; Val `48`; HO `80` (`56` CD + `24` MBPP); Reg `10` | `temp=0.0`, `max_new_tokens=384` (Reg `160`) | Gen 0 `15.00%` → Gen 5 `18.75%` HO (`31.25%` Val, `90.00%` Reg); Gen 1/6/7 rejected | [`evolution_history.json`](model-rsi/reports/evolution_history.json) |
| **Model-RSI Run 2** | `Qwen/Qwen3.5-2B` (Colab L4, DeltaNet-Safe LoRA) | Train Big-Math L1-2 + KodCode + MBPP; Hard Val `40`; HO `80` (`40` MATH-500 + `40` HE+); Reg `10` | `temp=0.0`, `max_new_tokens=512` | Gen 0 `42.50%` → Gen 3 `48.75%` HO (`37.50%` MATH-500, `60.00%` HE+, `90.00%` Reg); Gen 1 rejected (`-6.25%`) | [`qwen35_2b_evolution_history.json`](model-rsi/reports/qwen35_2b_evolution_history.json) |
| **Phase 4A Flywheel** | `Qwen/Qwen3.5-2B` (Colab T4, DeltaNet-Safe LoRA) | `seed=42`; `48` cases → `36` train / `6` val / `6` HO (`732` rows, `714` raw IDs + SHA-256 prompt digest, `4,659` probes) + `322` train patch rows | Gen 0–3: `max_len=3200`, `256` new tok, `249` HO probes; Gen 4: `max_len=3584`, `384` new tok, `260` HO probes | Gen 0 `53.15%` (`127/249`) → Gen 3 `59.28%` (`141/249`); Gen 2 rejected (`fp16` overflow); Gen 4 `58.44%` (`149/260` — diff. subset) | [`flywheel_evolution_history.json`](model-rsi/reports/flywheel_evolution_history.json) |
| **Phase 4B / 4.2 Starter** | `Qwen/Qwen3.5-2B` (Raw / Gen 3 / Gen 4) × `truncate-last-n` vs `OpenRSICompactor` | `starter`, `seed_group="default"`, `8` cases (`0` overlap with `48` Elite), `102` probes | `2,048` tok/cycle, `default_max_new_tokens=768` (Gen 0/3) / `1024` (Gen 4) | `cell1` `0.5620` (`59/102`), `cell2` `0.4595`, `cell3` `0.5826`, `cell4` `0.4965`, `cell3_gen4` **`0.6155`**, `cell4_gen4` **`0.5278`** (`29/32` valid patches) | [`flywheel_ablation_4way.json`](model-rsi/reports/flywheel_ablation_4way.json) |
| **Phase 5 & 6** | `Qwen/Qwen3.5-2B` (2-Turn Repair & Task Arithmetic) | `seed=42`; runners & offline tests ready | Pending Colab GPU execution | **No GPU experiment archive checked in yet** | [`run_phase5_agentic_debug.py`](model-rsi/colab/run_phase5_agentic_debug.py), [`run_phase6_unified_rsi.py`](model-rsi/colab/run_phase6_unified_rsi.py) |

### Key Negative Results, Rejected Runs & Caveats

1. **Starter Gen 4 + Compactor (`0.5278`) vs Gen 4 + Truncation (`0.6155`)**: On `starter/default` (`102` probes), co-evolution raised `OpenRSICompactor` atomic patch validity from `0%` to `90.62%` (`29/32`) and beat `Raw 2B + Harness` (`0.4595 → 0.5278`, `+6.83` pts), **but `Gen 4 + OpenRSICompactor` (`0.5278`) still trailed `Gen 4 + truncate-last-n` (`0.6155`) by `-8.77` points** (and `Raw 2B + Harness` `0.4595` trailed `Raw 2B + trunc` `0.5620` by `-10.25` pts). Additionally, `full_credit_probes` was not recorded in `flywheel_ablation_4way.json` for the two Gen 4 rows.
2. **Archive-only `practice` comparison & `v2` probe-count regression**: The `0.7622` vs `0.8059` comparison reflects archived `.summary.json` runs (raw `.jsonl` / `.traces.jsonl` logs are not in git). Notably, `v2` (`0.7673`) had *fewer* full-credit probes (`3,458/4,546`) than `v1` (`3,535/4,546`) because budget eviction hurt `decision_override` (`0.9547 → 0.7171`) and `provenance_authority` (`0.9846 → 0.8308`).
3. **Reverted `openrsi_dev_v3` & Model-RSI failed generations**: Prompt rewrites `v3.0` (`0.678`) and `v3.1` (`0.595`) both regressed below `v2` (`0.727`) and were reverted. In Model-RSI, Run 1 rejected Gen 1 (`star_sft`), Gen 6 (`lineage_soup`), and Gen 7 (`pure_rlvr_grpo_v2`), while Gen 3 (`grpo_rlvr`) exposed a length-collapse reward hack (`46.1` tokens, Countdown L1 `0%`) cured by pure-binary RLVR; Run 2 Gen 1 (`all-linear` GRPO) dropped `-6.25%` (`42.50% → 36.25%`) from perturbing DeltaNet `in_proj_a`/`in_proj_b`; Phase 4A Gen 2 DPO failed via T4 `fp16` `GradScaler` overflow (`loss=0.6931`).
4. **Phase 4.2 vs 4A denominator mismatch**: Gen 0–3 evaluated a deterministic 40-batch held-out slice (`249` probes), whereas Phase 4.2 Gen 4 evaluated a shuffled 40-batch slice (`260` probes, `seed=42`) — compare those two numbers with their distinct denominators in mind.

---

## Repository Structure

```text
openrsi/
├── README.md                              # Project overview, architecture & experiment ledger (EN)
├── README_zh.md                           # Project overview & experiment ledger (ZH)
├── .github/workflows/reproducibility.yml  # Offline CI checks (inspect, audit-splits/holdout, pytest)
├── scripts/
│   └── inspect_results.py                 # Stdlib-only archived result & integrity inspector (`--check`)
├── harness-rsi/
│   ├── README.md / README_zh.md           # Harness-RSI architecture & quickstart
│   ├── arena/
│   │   ├── fix-mini-kvstore/              # Harbor sandbox task (nop=0.0, oracle=1.0)
│   │   └── context-compaction/            # Long-horizon compaction benchmark (Train + Held-out)
│   ├── harness/
│   │   ├── compactor.py                   # Evolved deterministic compactor (v1 arena)
│   │   ├── cb_compactor.py                # Evolved Delta Evidence Ledger (CompactBench)
│   │   └── middleware.py                  # SessionCompactionMiddleware
│   ├── evolver/                           # `openrsi` CLI, Codex client, evaluator & RSI engine
│   ├── reports/                           # Evolution curves, archives & CompactBench leaderboard
│   └── tests/                             # Offline middleware, arena split & report integrity tests
└── model-rsi/
    ├── README.md / README_zh.md           # Model-RSI architecture, results & roadmap
    ├── model_rsi/                         # Core protocol, CLI, gating, tasks, trainers & provider
    ├── colab/                             # End-to-end GPU training/evaluation scripts
    ├── data/                              # Frozen flywheel (732 rows) & patch distill (322 rows) exports
    ├── reports/                           # Evolution histories, ablation JSON & plots
    ├── tests/                             # Deterministic verifier, split, holdout & ablation tests
    └── requirements-colab.txt             # GPU training dependencies (for Colab)
```

---

## Roadmap

- [x] **Phase 0 — Specification & Architecture**
  - Dual-track `harness-rsi` and `model-rsi` architecture, interfaces, and safety boundaries.
- [x] **Phase 1 — Harness-RSI MVP**
  - Harbor sandbox task (`fix-mini-kvstore`), long-horizon `context-compaction` arena, `CompactBench` integration via local `codex exec`, automatic keep/rollback gating, and evolution curve plotting.
- [ ] **Phase 2 — Search and live integration**
  [Session middleware](harness-rsi/harness/middleware.py) has tests. MAP-Elites, Pareto tracking and end-to-end live integration remain open.
- [x] **Phase 3 — Model training experiments**
  The [trainers](model-rsi/model_rsi/trainers/) and [experiment record](model-rsi/reports/experiment_summary.md) cover verified examples, training and promotion decisions.
- [x] **Phase 4 / 4.2 — Two-way experiments**
  [Distillation and feedback evaluation](model-rsi/reports/phase4_flywheel_report.md) have recorded results. Check probe counts when comparing generations.
- [ ] **Phase 5 / 6 — Broader validation**
  [Multi-turn repair](model-rsi/colab/run_phase5_agentic_debug.py) and [task merging](model-rsi/colab/run_phase6_unified_rsi.py) have runners. Larger independent evaluations remain open.

---

## Dive Deeper

- Read **[Harness-RSI](./harness-rsi/README.md)** to see how an agent rewrites and verifies its own code and workflows.
- Read **[Model-RSI](./model-rsi/README.md)** to see how models self-improve their weights via verified rollouts and post-training.
