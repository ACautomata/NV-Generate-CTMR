---
status: accepted
---

# 核心逻辑采用 src layout 与内外层分离

> 修订说明：本 ADR 的目录结构与“`scripts/` 作为薄入口”的约定已被 [ADR-0005](0005-ordo-template-and-package-layout.md) 修订（`scripts/` 不再保留，命令入口迁入 `src/nvgenerate/` 的 `adapter`）。原文保留，其余决策仍然有效。

为支持 RFlow、VP-DDPM、随机轨迹策略和医学 RLVR，项目将新增发行包名 `nv-generate-ctmr`、导入名 `nvgenerate` 的可安装核心库。核心逻辑放在 `src/nvgenerate/`，不把业务规则继续堆入 `scripts/`；本轮只记录设计，不创建实现。

## 结构

```text
src/nvgenerate/
  rflow/                 # RFlow 路径、velocity/score 与 SDE 转移
  vp_diffusion/          # VP-SDE、DDPM epsilon/score 与离散转移
  post_training/         # 轨迹、log-probability、GRPO/PPO 与奖励规则
  adapter/               # MONAI、Torch、NIfTI 与 CLI 接入
scripts/                 # 现有命令和薄入口
tests/                   # Python 单元、数值和训练机制测试
proofs/                  # Lean 随机过程与边缘等价证明
docs/adr/                # 已接受的设计边界
```

内层按共享领域模型划分业务模块：模型文件拥有路径、参数换算和奖励规则，用例文件编排 rollout 与更新，接口文件声明策略、verifier 和 segmenter 等端口。外层实现 MONAI/Torch、文件系统和命令行适配，依赖只指向内层。

## 运行与兼容约定

- Python 要求保持 `>=3.11`；打包配置采用 `src` 包发现。
- 默认安装保留现有 Torch/MONAI 等运行依赖，另设开发测试依赖。
- 原推理路径默认行为不变；SDE 与 RL 通过独立配置和薄适配器启用，不向长函数持续堆叠布尔参数。
- 核心数学测试不得自动下载模型权重；真实权重测试是独立、显式触发的集成测试。
- 现有 MONAI RFlow 的时间量化、`next_timestep=int()` 和 mask 末步差异不能进入数学内核。数学内核采用显式 float32 连续时间网格；如需兼容模式，单独实现并测试。

## 后果

这会改变仓库当前“no installable package”的状态，并引入正式打包与测试配置。换来的是 RFlow/DDPM 公式、RL 用例和外部依赖可以独立验证，Lean 定义也能与明确的 Python 函数建立映射，而不是与推理脚本中的局部代码对应。
