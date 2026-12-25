# OpenRSI

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](./LICENSE)
[![GitHub Stars](https://img.shields.io/github/stars/study8677/openrsi?style=social)](https://github.com/study8677/openrsi/stargazers)
[![PRs Welcome](https://img.shields.io/badge/PRs-welcome-brightgreen.svg)](https://github.com/study8677/openrsi/pulls)

[English](./README.md) | **中文**

> 一个开源的 **递归自我改进（Recursive Self-Improvement, RSI）** 引擎：让 AI Agent 在沙盒里自己改代码、自己验分、自动进化。

OpenRSI 致力于探索如何让 AI 系统以**可验证、可回滚、安全可控**的方式实现持续自我改进。我们不把“自我进化”混为一谈，而是将其清晰地拆分为两条互补的技术主线：

1. **[Harness-RSI（脚手架层自我进化）](./harness-rsi/README_zh.md)** — 冻结底层模型权重，递归进化模型*外围*的一切（Agent 代码、Prompt、工具链、Memory、工作流与搜索策略）。
2. **[Model-RSI（模型层自我进化）](./model-rsi/README_zh.md)** — 通过自生成轨迹、可验证奖励信号与自动化后训练闭环，递归进化模型*自身的参数权重*。

---

## 先看结果，再复现

在同一组 48 个 CompactBench practice 案例上，v1 与 v2.5 的记录得分分别为 **0.7622 和 0.8059**，相差 **4.37 个百分点**。摘要未记录供应商的具体模型版本。在另一组 starter 测试中，Gen 4 的 2B 模型搭配简单截断得分 **0.6155**，搭配进化压缩器得分 **0.5278**。压缩策略对不同模型的效果有差异。

| 想核对的问题 | 原始证据 | 适用范围 |
|---|---|---|
| 改进后多答对了多少题？ | [v1](harness-rsi/reports/cb_practice48_openrsi_v1.summary.json) · [v2.5](harness-rsi/reports/cb_practice48_openrsi_v2_5.summary.json) | 4,546 个探针中，满分数从 3,535 增至 3,624。综合得分另按基准规则计算。 |
| 换成小模型还有效吗？ | [六组组合对照](model-rsi/reports/flywheel_ablation_4way.json) | 每组 102 个 starter 探针，不能与 practice 分数直接比较。 |
| 训练与评估如何隔离？ | [实验记录](model-rsi/reports/phase4_flywheel_report.md) · [数据读取](model-rsi/model_rsi/tasks/flywheel_data.py) | 按案例分为训练 36、验证 6、留出 6。留出集较小，结果只反映此次实验。 |

```bash
python3 scripts/inspect_results.py --check
(cd model-rsi && uv run --frozen --python 3.12 model-rsi audit-splits)
(cd model-rsi && uv run --frozen --python 3.12 model-rsi audit-holdout)
(cd model-rsi && uv run --frozen --python 3.12 python -m pytest tests -q -rs)
(cd harness-rsi && uv run --frozen --python 3.12 python -m pytest tests -q -rs)
```

第一行用 Python 标准库离线读取并校验已提交的结果（不跑训练、不调模型）。其余命令需要 `uv` 和 Python 3.12（仅首次安装依赖需要联网），用于审计样本隔离、独立留出集、预设对照/消融配对、验证器与中间件；由于原始轨迹（`*.traces.jsonl` / `cb_practice48_openrsi_v1.jsonl`）未入库，两个子测试集各有 1 项可选轨迹测试自动跳过（共 `2 skipped`）。重新训练需另行运行 [Colab 实验](model-rsi/colab/)。

历史数据保留了 732 行、714 个原始任务 ID。18 个 ID 各对应两份不同的上下文。读取时仅为这些冲突添加稳定的提示词摘要后缀，保留顺序、原始提示与划分。冻结导出中的 4,659 次探针记录与 practice 的 4,546 个探针分开统计。

---

## 架构总览

两条主线共享同一个科学迭代内核：**提出改进 → 沙盒执行 → 验证打分 → 门控保留/回滚**，并在更高层次上构成双循环飞轮：

```mermaid
flowchart TB
    subgraph Outer["外循环：Harness-RSI（快迭代、低成本）"]
        H1["当前 Harness<br/>（代码 / Prompt / 工具 / 工作流）"] --> H2["分析失败轨迹并<br/>生成修改补丁"]
        H2 --> H3["隔离沙盒<br/>运行与评测"]
        H3 --> H4{"指标提升且<br/>通过校验？"}
        H4 -- 是 --> H5["提交并归档<br/>新进化分支"]
        H4 -- 否 --> H6["自动回滚并记录<br/>失败经验"]
        H5 --> H1
        H6 --> H1
    end

    subgraph Inner["内循环：Model-RSI（深进化、高上限）"]
        M1["当前模型权重"] --> M2["沙盒采样与<br/>Self-Play 探索"]
        M2 --> M3["自动验证器过滤<br/>（单测 / 执行器 / 规则）"]
        M3 --> M4["自动化后训练<br/>（SFT / DPO / GRPO / RLVR）"]
        M4 --> M5{"留出测试集<br/>门控通过？"}
        M5 -- 是 --> M6["晋升为新基座权重"]
        M5 -- 否 --> M7["丢弃并调整<br/>课程难度"]
        M6 --> M1
        M7 --> M1
    end

    H5 -. "高质量可验证轨迹与<br/>蒸馏数据" .-> M3
    M6 -. "更强基座模型<br/>提出更优补丁" .-> H2
```

### 为什么需要双循环飞轮

- **Harness-RSI 反哺 Model-RSI**：更强的脚手架（更好的搜索、验证与工具调用）能解出更难的任务，产出高信噪比的可验证轨迹，直接用于蒸馏或微调模型权重。
- **Model-RSI 反哺 Harness-RSI**：更强的基座模型能更精准地定位脚手架的深层缺陷，用更少的试错轮次写出更高质量的代码与策略补丁。

---

## Harness-RSI 与 Model-RSI 对比

| 维度 | [Harness-RSI](./harness-rsi/README_zh.md) | [Model-RSI](./model-rsi/README_zh.md) |
| :--- | :--- | :--- |
| **进化对象** | Agent 源码、Prompt、工具、Memory、路由、规划与搜索逻辑 | 神经网络参数权重（LoRA / 全量权重） |
| **模型权重** | 冻结（兼容闭源 API 与开源模型） | 通过自动训练闭环更新（需要开源权重） |
| **单轮周期** | 分钟到小时级 | 小时到天级 |
| **成本与算力** | 低 —— 推理 API 成本 + 轻量沙盒 | 高 —— 需要 GPU 集群进行采样与 RL/SFT 训练 |
| **核心方法** | 代码自修改、Prompt 优化、工具合成、进化档案库（如 MAP-Elites） | 拒绝采样（STaR）、可验证强化学习（RLVR / GRPO）、DPO、自博弈课程 |
| **回滚与可审计性** | 极简 —— `git revert` 与人类可读的代码 Diff | 较重 —— Checkpoint 版本管理与全量回归评测 |
| **主要风险** | 过拟合测试集、钻评测空子（Reward Hacking）、补丁脆弱 | 模型坍塌（Model Collapse）、灾难性遗忘、奖励黑客 |
| **推荐切入点** | **优先落地** —— 反馈快、改动透明、立即可用 | **二期跟进** —— 在可验证任务与高质量轨迹就绪后接入 |

---

## 设计原则

1. **只信可验证的结果，不信自我感觉**：每一次自我修改都必须由确定性执行、单元测试或严格隔离的评测集裁决，绝不依赖无依据的模型自打分。
2. **评测不可变，目标可变**：Agent 可以改写目标脚手架或生成训练数据，但永远无权触碰评测代码与留出（Held-out）测试集。
3. **沙盒优先的安全边界**：所有候选代码变更与模型采样均在隔离沙盒中运行，具备严格的资源、网络与超时限制。
4. **基于谱系与档案库进化，而非盲目贪心**：保留多分支进化树，允许回溯与探索多样性，避免陷入局部最优。
5. **全流程可复现与开放**：每次进化运行都输出可检查的轨迹日志、Diff、得分记录与随机种子。

---

## 已验证实验结果（Harness-RSI MVP，历史归档摘要）

基于本机 `codex exec`（ChatGPT OAuth 订阅，`model_reasoning_effort="low"`，零额外 API 费用；归档 `.summary.json` 未记录供应商具体模型版本），OpenRSI 从朴素基线自动进化出上下文压缩器：

1. **自研长任务上下文压缩基准（`14k–15k` tokens → `18%` 硬预算，隐藏 `pytest` 验分）**：
   - Baseline v0（滑动窗口）→ `2` 个 `train` 案例与 `1` 个未见 `held_out` 案例（`h1_billing_ledger`）均为 **`0.000`**
   - RSI Gen 3（`harness/compactor.py`）→ `2` 个 `train` 案例 **`1.000`（16/16 单测）**，未见 `held_out` 案例 **`1.000`（8/8 单测，训练集压缩率 83.3%）**
2. **CompactBench 官方全量 `practice`（历史归档摘要 — `48/48` 题、`seed_group="default"`、~32k tokens、8 大对抗家族混合、4 轮连续漂移、`4,546` 道探针、预算 `2,048` tokens）**：
   - `OpenRSICompactor` v1（`0.2.2`，增量证据账本）：`0.7622 [95% CI: 0.7400, 0.7839]`（`3,535/4,546` 满分，`0` 违规）
   - `OpenRSICompactor` v2（`0.2.4`，二段自检账本）：`0.7673 [95% CI: 0.7502, 0.7854]`（`3,458/4,546` 满分——因预算驱逐，满分探针少于 v1，`0` 违规）
   - **`OpenRSICompactor` v2.5（`0.2.5`，高密度保护打包）**：**`0.8059 [95% CI: 0.7843, 0.8287]`**（`3,624/4,546` 满分，**归档摘要较 v1 提升 +4.37 个百分点**，第 0→4 轮 `0.8985 → 0.7169`，抗漂移 `0.8032`，`0.0%` 幻觉、`0` 预算违规）。
3. **极限 `1,024`-Token 压测（~50× 压缩比，`practice / stress_1024`，`4` 题，4 轮漂移，`387` 道探针，预算 `1,024` tokens）**：
   - `built-in:codex-cli`（Codex CLI 默认压缩）：`0.4061 [95% CI: 0.3574, 0.4652]`（`149/387` 满分，第 0→4 轮 `0.7763 → 0.3250`，旧答案率 `11.4%`）
   - **`OpenRSICompactor` v2.5（`0.2.5`）**：**`0.5770 [95% CI: 0.4842, 0.6457]`**（**领先 +17.09 个百分点且 95% CI 不重叠**，`221/387` 满分，抗漂移 `0.6403` vs `0.3750`，旧答案率 `3.8%`，`0` 预算违规）—— 完整数据与图表见 [`harness-rsi/reports/cb_leaderboard.md`](./harness-rsi/reports/cb_leaderboard.md)。

---

## 实验总账（模型版本、随机种子、预算、分母、划分与负向结果）

以下数据均来自**仓库内已提交的历史归档产物**（离线 CI 不运行真实 LLM 或 GPU 评测），不同套件与探针分母严格分开统计、绝不混并。

| 主线 / 实验 | 模型 / 压缩器 | 种子 / 划分 / 分母 | 预算与解码口径 | 归档结果 | 原始文件 |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Harness 自研基准** | `codex exec`（`codex-default`, `low`）+ `compactor.py` | 2 train（`16` 测例）/ 1 held-out（`8` 测例），目标文件互斥 | `18%` 预算（`2,275`–`2,816` tok） | Gen 0 `0.000` → Gen 3 `1.000`（`16/16` train, `8/8` HO）；Gen 1–2 `invalid` | [`evolution_history.json`](harness-rsi/reports/evolution_history.json) |
| **CB `practice` 全量** | `codex exec`（`codex-default`，未记录 build ID）+ `OpenRSICompactor` v1/v2/v2.5 | `practice`, `seed_group="default"`, `48` 题, `4,546` 探针 | `2,048` tok/轮，4 轮漂移 | v1 `0.7622` (`3,535/4,546`) → v2 `0.7673` (`3,458/4,546`) → v2.5 `0.8059` (`3,624/4,546`)，`0` 违规 | [`cb_practice48_openrsi_v1.summary.json`](harness-rsi/reports/cb_practice48_openrsi_v1.summary.json), [`cb_practice48_openrsi_v2.summary.json`](harness-rsi/reports/cb_practice48_openrsi_v2.summary.json), [`cb_practice48_openrsi_v2_5.summary.json`](harness-rsi/reports/cb_practice48_openrsi_v2_5.summary.json) |
| **CB `stress_1024`** | `codex exec`（`codex-default`，未记录 build ID）+ `codex-cli` vs v2.5 | `practice`, `seed_group="stress_1024"`, `4` 题, `387` 探针 | `1,024` tok/轮，4 轮漂移 | `0.4061` (`149/387`) vs **`0.5770`** (`221/387`, `+17.09` pts)，`0` 违规 | [`cb_stress1024_codex_cli.summary.json`](harness-rsi/reports/cb_stress1024_codex_cli.summary.json), [`cb_stress1024_openrsi_v2_5.summary.json`](harness-rsi/reports/cb_stress1024_openrsi_v2_5.summary.json) |
| **CB 独立开发集** | `codex exec`（`codex-default`）+ `OpenRSICompactor` v1→v2/v2.5 | `openrsi_dev`（`6` 题, `552` 探针）；`openrsi_dev_v3`（`6` 题, `570` 探针，见榜单表） | `2,048` tok/轮，与 `default` 零重叠 | `openrsi_dev`: `0.7389` → `0.8096` (`452/552`)；`openrsi_dev_v3`: v2 `0.727` → v2.5 `0.769` (`433/570`)，v3.0/v3.1 回滚 | [`cb_evolution_history.json`](harness-rsi/reports/cb_evolution_history.json), [`cb_leaderboard.md`](harness-rsi/reports/cb_leaderboard.md) |
| **Model-RSI 实验 1** | `Qwen/Qwen2.5-1.5B-Instruct`（Colab L4） | `seed=42`；Train `144` CD + `48` MBPP；Val `48`；HO `80`（`56` CD + `24` MBPP）；Reg `10` | `temp=0.0`, `max_new_tokens=384`（Reg `160`） | Gen 0 `15.00%` → Gen 5 `18.75%` HO（Val `31.25%`, Reg `90.00%`）；Gen 1/6/7 被拒 | [`evolution_history.json`](model-rsi/reports/evolution_history.json) |
| **Model-RSI 实验 2** | `Qwen/Qwen3.5-2B`（Colab L4, DeltaNet-Safe LoRA） | Train Big-Math L1-2 + KodCode + MBPP；Hard Val `40`；HO `80`（`40` MATH-500 + `40` HE+）；Reg `10` | `temp=0.0`, `max_new_tokens=512` | Gen 0 `42.50%` → Gen 3 `48.75%` HO（MATH-500 `37.50%`, HE+ `60.00%`, Reg `90.00%`）；Gen 1 被拒 (`-6.25%`) | [`qwen35_2b_evolution_history.json`](model-rsi/reports/qwen35_2b_evolution_history.json) |
| **Phase 4A 飞轮** | `Qwen/Qwen3.5-2B`（Colab T4, DeltaNet-Safe LoRA） | `seed=42`；`48` 案例 → `36` train / `6` val / `6` HO（`732` 行, `714` 原始 ID + SHA-256 提示词摘要, `4,659` 探针）+ `322` train 补丁样本 | Gen 0–3: `max_len=3200`, `256` new tok, `249` HO 探针；Gen 4: `max_len=3584`, `384` new tok, `260` HO 探针 | Gen 0 `53.15%` (`127/249`) → Gen 3 `59.28%` (`141/249`)；Gen 2 被拒（`fp16` 溢出）；Gen 4 `58.44%` (`149/260`，分母不同) | [`flywheel_evolution_history.json`](model-rsi/reports/flywheel_evolution_history.json) |
| **Phase 4B/4.2 Starter** | `Qwen/Qwen3.5-2B`（Raw / Gen 3 / Gen 4）× `truncate-last-n` vs `OpenRSICompactor` | `starter`, `seed_group="default"`, `8` 题（与 `48` Elite 零重叠）, `102` 探针 | `2,048` tok/轮，`default_max_new_tokens=768`（Gen 0/3）/ `1024`（Gen 4） | `cell1` `0.5620` (`59/102`), `cell2` `0.4595`, `cell3` `0.5826`, `cell4` `0.4965`, `cell3_gen4` **`0.6155`**, `cell4_gen4` **`0.5278`** (`29/32` 合法补丁) | [`flywheel_ablation_4way.json`](model-rsi/reports/flywheel_ablation_4way.json) |
| **Phase 5 & 6** | `Qwen/Qwen3.5-2B`（多轮自修复与 Task Arithmetic） | `seed=42`；训练脚本与离线单测已就绪 | 待在 Colab GPU 执行 | **暂无已入库的 GPU 实验结果归档** | [`run_phase5_agentic_debug.py`](model-rsi/colab/run_phase5_agentic_debug.py), [`run_phase6_unified_rsi.py`](model-rsi/colab/run_phase6_unified_rsi.py) |

### 关键负向结果、被拒代次与口径限制

1. **Starter 上 Gen 4 + 压缩器（`0.5278`）低于 Gen 4 + 简单截断（`0.6155`）**：在 `starter/default`（`102` 探针）上，联合进化把 `OpenRSICompactor` 原子补丁合法率从 `0%` 提升至 `90.62%`（`29/32`），相比 `Raw 2B + Harness`（`0.4595 → 0.5278`）提升了 `+6.83` 个百分点；**但 `Gen 4 + OpenRSICompactor`（`0.5278`）仍比 `Gen 4 + truncate-last-n`（`0.6155`）低 `-8.77` 个百分点**（`Raw 2B + Harness` `0.4595` 也比 `Raw 2B + 截断` `0.5620` 低 `-10.25` 个百分点）。此外，Gen 4 两组在 `flywheel_ablation_4way.json` 中未记录 `full_credit_probes`。
2. **`practice` 的 `0.7622` vs `0.8059` 仅反映历史归档差异**：两项数值均来自已归档 `.summary.json`（原始 `.jsonl` / `.traces.jsonl` 未入库）。同时 `v2`（`0.7673`）的满分探针数（`3,458/4,546`）反而少于 `v1`（`3,535/4,546`），原因是预算驱逐导致 `decision_override`（`0.9547 → 0.7171`）与 `provenance_authority`（`0.9846 → 0.8308`）失分。
3. **`openrsi_dev_v3` 回滚与 Model-RSI 被拒代次**：`v3.0` 重写提示词（`0.678`）与 `v3.1` 无序格式（`0.595`）均低于 `v2`（`0.727`）并被回滚；Model-RSI 实验 1 拒绝了 Gen 1（`star_sft`）、Gen 6（`lineage_soup`）与 Gen 7（`pure_rlvr_grpo_v2`），且 Gen 3 暴露了格式奖励导致的“长度坍塌”奖励黑客（平均 `46.1` tokens，Countdown L1 掉至 `0%`）；实验 2 Gen 1（`all-linear` GRPO）因扰动 DeltaNet `in_proj_a`/`in_proj_b` 掉分 `-6.25%`（`42.50% → 36.25%`）；Phase 4A Gen 2 DPO 因 T4 `fp16` `GradScaler` 溢出（`loss=0.6931`）被拒。
4. **Phase 4.2 与 4A 留出集分母差异**：Gen 0–3 评测的是固定间隔 40 批次子集（`249` 探针），而 Phase 4.2 Gen 4 评测的是 `seed=42` 打乱后的 40 批次子集（`260` 探针），两者分母不同，不能直接按同分母同比相减。

---

## 仓库结构

```text
openrsi/
├── README.md                              # 项目总览、架构与实验总账（英文）
├── README_zh.md                           # 项目总览与实验总账（中文）
├── .github/workflows/reproducibility.yml  # 离线复现 CI（inspect、audit-splits/holdout、pytest）
├── scripts/
│   └── inspect_results.py                 # 零依赖归档结果与一致性检查脚本（支持 `--check`）
├── harness-rsi/
│   ├── README.md / README_zh.md           # Harness-RSI 架构说明与快速上手
│   ├── arena/
│   │   ├── fix-mini-kvstore/              # Harbor 沙盒任务（nop=0.0, oracle=1.0）
│   │   └── context-compaction/            # 长任务上下文压缩评测集（Train + Held-out）
│   ├── harness/
│   │   ├── compactor.py                   # 自动进化后的确定性压缩器（v1 评测集）
│   │   ├── cb_compactor.py                # 自动进化后的增量证据账本（CompactBench）
│   │   └── middleware.py                  # SessionCompactionMiddleware 会话中间件
│   ├── evolver/                           # `openrsi` CLI、Codex 适配器、评测器与进化引擎
│   ├── reports/                           # 进化曲线、谱系归档与 CompactBench 对比榜单
│   └── tests/                             # 离线中间件、基准划分与归档报告校验单测
└── model-rsi/
    ├── README.md / README_zh.md           # Model-RSI 架构说明、实验结果与路线图
    ├── model_rsi/                         # 统一协议、CLI、门控、任务验证器、训练器与 Provider
    ├── colab/                             # Colab GPU 端到端训练与评测脚本
    ├── data/                              # 冻结飞轮导出集（732 行）与补丁蒸馏集（322 行）
    ├── reports/                           # 进化账本 JSON、消融矩阵 JSON 与曲线图
    ├── tests/                             # 确定性验证器、划分隔离、留出审计与消融对比单测
    └── requirements-colab.txt             # GPU 训练依赖（Colab）
```

---

## 路线图（Roadmap）

- [x] **Phase 0 — 架构设计与规范**
  - 明确 `harness-rsi` 与 `model-rsi` 的双轨架构、核心接口与安全边界。
- [x] **Phase 1 — Harness-RSI 最小闭环（MVP）**
  - 完成 Harbor 沙盒任务（`fix-mini-kvstore`）、长任务上下文压缩基准、CompactBench 接入（本机 `codex exec`）、自动保留/回滚门控与进化曲线绘制。
- [ ] **Phase 2 — 多分支搜索与实时接入**
  [会话压缩中间件](harness-rsi/harness/middleware.py) 已有测试。MAP-Elites、多目标档案与实时接入仍待验收。
- [x] **Phase 3 — 模型训练实验**
  [训练实现](model-rsi/model_rsi/trainers/)和[实验记录](model-rsi/reports/experiment_summary.md)已提交，支持复查训练、筛选与晋升过程。
- [x] **Phase 4 / 4.2 — 双向实验**
  已记录[轨迹蒸馏与反向评测](model-rsi/reports/phase4_flywheel_report.md)。不同代次的探针数量有差异，详情见报告。
- [ ] **Phase 5 / 6 — 扩大验证范围**
  已提供[多轮修复](model-rsi/colab/run_phase5_agentic_debug.py)与[多任务合并](model-rsi/colab/run_phase6_unified_rsi.py)脚本，仍需在更多独立案例上复核。

---

## 深入了解

- 阅读 **[Harness-RSI](./harness-rsi/README_zh.md)**：了解 Agent 如何在沙盒中自主改写代码、工具与工作流并完成验分。
- 阅读 **[Model-RSI](./model-rsi/README_zh.md)**：了解模型如何通过可验证采样与自动化后训练实现权重级自我进化。
