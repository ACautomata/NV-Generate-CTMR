---
status: accepted
---

# 医学 RLVR 采用研究级规则与代理奖励

项目将 RLVR 限定为研究级、可复现的程序化奖励与验证，不把“自动可算”解释为临床正确。优先支持用户 mask 到 RFlow-CT，再支持尺寸条件到 RFlow-mask；image-only CT/MR 暂不构造缺乏条件的单样本真实性奖励。

## 证据边界

已有一手资料支持技术可行性，但没有形成严格、统一的医学体素 RLVR 标准：

| 工作 | 状态 | 与本项目相关的证据 | 不能推出的结论 |
| --- | --- | --- | --- |
| [DDPO](https://proceedings.iclr.cc/paper_files/paper/2024/hash/14f75513f0f1ca01de1e826b52e6b840-Abstract-Conference.html) | ICLR 2024 | DDPM reverse sampling 本身可写成多步 MDP，逐步高斯密度支持 RL | 必须先转连续 SDE；医学有效 |
| [Flow-GRPO](https://proceedings.neurips.cc/paper_files/paper/2025/hash/3a10c46572628d58cb44fb705f25cbbf-Abstract-Conference.html) | NeurIPS 2025 | ODE 转同边缘 reverse-SDE、逐步 ratio、组内相对优势 | 有限步或学习 score 下精确无损 |
| [RL4Med-DDPO](https://doi.org/10.1007/978-3-032-04965-0_45) | MICCAI 2025 | 2D 医学扩散用冻结分类器奖励做 DDPO | 分类器奖励是临床真值 |
| [CONFLUX](https://arxiv.org/html/2607.02998v2) | 2026 SASHIMI workshop | 3D chest CT rectified flow 采用 SDE rollout 与 Flow-GRPO | 提升充分或已完成临床验证 |
| [PRISM](https://arxiv.org/html/2609.05028v1) | 2026 预印本 | 条件医学图像使用 Dice、结构和外观等组合自动奖励 | 已是 3D CT/MR 严格 RLVR |
| [3D MRI multi-scale reward](https://arxiv.org/html/2603.06173) | 2026 MLMI workshop | 3D 医学扩散可用 PPO 与学习式多尺度奖励 | FID 奖励网络是可判定 verifier |

Med-RLVR、MRG-R1、MARL-Rad、MedMO 等文本、报告或定位工作只作为“医学自动奖励”的旁证，不能作为体素生成有效的直接证据。当前未核到明确命名 RLVR、针对 CT/MR 跨模态转换或超分扩散/flow 后训练的一手方案。MedGRPO 仅使用已核验的 NeurIPS 2026 官方摘要，未取得全文奖励公式，不补写细节。

物理一致性也不能凭空引入：没有原始 k-space、sinogram 和准确 forward operator 时，不能声称物理测量验证。SPIRiT-Diffusion 等是重建/采样约束，不是本项目的 RLVR 先例。

## 仓库任务矩阵

| 任务 | 本轮规划 | 可用验证信号 | 主要限制 |
| --- | --- | --- | --- |
| 用户 mask → RFlow-CT / DDPM-CT | 首个端到端 RLVR 用例 | 必需器官存在、区域 HU 范围、形状、spacing、有限性；可选外部分割 Dice | mask 一致不保证病理真实 |
| 尺寸/人口学条件 → RFlow-mask | 第二用例 | 标签存在/缺失、词表、连通性、非空体积 | 归一化 size 到物理体积的映射未由代码定义 |
| image-only CT | 仅评估，不构造伪真值奖励 | 导出约束、分布级 FID、未来独立质量模型 | 无逐样本条件真值，许多范围约束由后处理保证 |
| image-only 非脑/脑 MR | 仅评估，不构造伪真值奖励 | 几何、模态条件、未来独立质量模型 | 无 mask/测量真值；不支持把强度范围当解剖验证 |
| MR→CT、cross-sequence MR、超分、图像分割 | 不在仓库现有实现范围内 | 无 | 当前仓库没有对应模型或完整入口，不宣称已接入 |

FID 是分布级指标，不作为单样本即时奖励。仓库没有 DICOM 读写，因此不设计虚构的 DICOM verifier。

## verifier 规则

1. 同时区分 raw decoded volume 和 final exported volume。训练奖励不包含由截断、背景强制赋值等确定性后处理平凡保证的信号。
2. 新内建 verifier 使用完整肺标签 `{28, 29, 30, 31, 32}`；必需器官缺失是明确失败，不能复用现有 `quality_check.py` 缺失器官时“不异常”的行为。旧推理 QC 默认行为保持不变。
3. HU 越界转换为有界软惩罚；格式、形状和必需条件失败单独记录。每个样本返回结构化 `VerificationResult`，硬失败给固定最低奖励，不静默丢弃失败 rollout。
4. 外部分割器通过端口接入，默认不下载模型。fake segmenter 用于规则测试；真实 NV-Segment-CT/TotalSegmentator 集成必须单独运行后才可报告通过。
5. mask 尺寸回归只有在发布条件统计表能确定归一化映射后才启用。标签存在、禁止肿瘤、连通性和非空体积不依赖该映射。
6. 同组奖励全相同时 GRPO 优势为零；不制造梯度或宣称学习发生。

学习式分割器、分类器或 VLM 奖励始终标为 learned proxy reward，不与规则/参考/物理约束混称。奖励与评价不得循环复用同一模型。

## 评价与安全边界

真实实验至少需要未参与奖励的检查、多样性/重复性检查和独立真实测试集上的任务指标。使用外部分割器作奖励时，需要不同检查或未参与奖励的专家抽查。训练 reward 上升、FID 改善或下游分类提升都不等于临床有效。

合成不自动等于匿名。后续真实数据实验应包含患者级隔离、最近邻/记忆检查、成员推断与多样性审计；相关风险参考 [Dar 等人的医学 latent diffusion 记忆研究](https://doi.org/10.1038/s41551-025-01468-8)。本轮规划不声称完成隐私认证、医生 reader study 或临床验证。
