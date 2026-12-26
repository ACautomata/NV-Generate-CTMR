---
status: accepted
---

# 采用 Ordo 模板并确定包布局

仓库完整采用 [Ordo](https://github.com/ACautomata/Ordo) 模板，统一任务入口、Git Flow、Python 规则与 AI 审查，同时把 ADR-0001 规划的 `src/nvgenerate/` 核心库落为实际包布局。

## 决策

- 以 Ordo `main` 分支原版文件为准：`Makefile`、`.githooks/`（含 `lib/lint_git.py`、`lib/lint_python.py`）、`gitflow.toml`、`python-rules.toml`、`.github/` 工作流与审查工具、`.claude/` 配置、`tests/` 与 `docs/agents/`。模板自带的 `GLOSSARY.md` 占位不覆盖本仓库已有术语表。
- 移除自研 GitFlow 工具 `scripts/lint_git.py`、`scripts/setup_repo.py`、`scripts/close_linked_issues.py` 与 `.pre-commit-config.yaml`；仓库任务一律通过 `make` 目标执行。
- 包布局按内层（业务模块）与外层（适配器）分离，发行包名 `nv-generate-ctmr`，导入名 `nvgenerate`，使用 `src` 布局。
- `scripts/` 目录最终移除：业务代码迁入 `src/nvgenerate/` 对应模块，命令行入口通过 `[project.scripts]` 与 `make` 目标提供。`configs/` 与标签 JSON 留在仓库根目录作为可编辑配置，由不依赖当前工作目录的解析器定位。
- PEP 621 `pyproject.toml` 是依赖与工具配置的唯一来源，原 `requirements.txt` 的依赖迁入 `[project] dependencies`，开发工具放在可选 `dev` 依赖组。
- `notebooks/` 作为顶层可导入包与 `src/nvgenerate` 一起打包，notebook 通过该包定位仓库路径。
- Ruff、ruff-format 与 markdownlint 保留为 `Makefile` 目标（`make lint`、`make format`、`make markdownlint`），不再使用 pre-commit 框架。

## 包布局

```text
src/nvgenerate/
  adapter/       # MONAI/Torch 模型构建、配置加载、权重下载、文件 IO、分布式运行、CLI、绘图
  mask/          # mask 扩散采样、增强、检索、质量检查
  image/         # 无条件图像扩散与 image-from-mask 条件核心
  controlnet/    # ControlNet 训练与批量推理
  training/      # 扩散 UNet 训练、latent 预计算、VAE 变换与训练辅助
  evaluation/    # 2.5D FID 评估
```

ADR-0001 中规划的 `rflow/`、`vp_diffusion/`、`post_training/` 仍为计划模块，暂不创建。

## 与 ADR-0001 的关系

本 ADR 修订 ADR-0001 的目录结构章节，以及其中“`scripts/` 作为现有命令和薄入口”的约定：`scripts/` 不再保留，`src/nvgenerate/` 下的业务模块直接拥有实现，命令行入口由 `adapter` 提供。ADR-0001 的其余决策（内外层依赖只指向内层、可安装核心库、核心数学测试不自动下载权重等）继续有效；ADR-0001 原文保留。

## 后果

仓库流程与 Ordo 模板保持一致，升级模板时可直接对照替换；代价是采用 Ordo 的严格 Python 规则（`python-rules.toml`），现有 `scripts/` 代码必须按业务模块重构为类式实现后才能通过 `make lint`。在迁移完成前，`make lint` 与 `tests/test_repo_layout.py` 会报告 `scripts/` 的遗留问题，这是预期中的中间状态。
