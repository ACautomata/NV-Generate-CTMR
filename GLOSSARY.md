# NV-Generate-CTMR

本项目的领域术语。只描述概念，不描述实现。

## 成像与模型

**CT**:
Computed Tomography，计算机断层扫描；本项目生成和处理的主要医学影像模态。

**MR**:
Magnetic Resonance，磁共振；与 CT 区分，项目名中的 `CTMR` 表示同时覆盖 CT/MR 的生成场景。

**Diffusion model**:
扩散模型，通过逐步去噪生成影像的模型；不要与用于图像重建或分类的普通 U-Net 混称。

**Latent space**:
潜在空间，VAE 编码后的低维表示空间；扩散模型在其中进行训练和推理。

**VAE**:
Variational Autoencoder，变分自编码器，用于在影像空间与 latent space 之间转换。

**Mask**:
分割掩码，描述器官、病灶或身体区域的标注；可作为生成影像的条件，也可作为生成结果。

**Condition / Conditioning**:
条件 / 条件引导，输入模型以约束生成结果的信息，例如 mask；与无条件生成区分。

**ControlNet**:
向扩散模型加入空间条件控制的网络，用于 image-from-mask 等条件生成任务。

## 生成过程

**Probability-flow ODE**:
定义与扩散或流模型各时间边缘分布相容的确定性连续轨迹；它不是某一次离散采样的更新公式。
_Avoid_: ODE 采样器、确定性 rollout

**Stochastic rollout**:
以随机微分方程的离散转移产生训练轨迹的策略采样过程；单条轨迹不要求复现确定性采样。
_Avoid_: ODE 轨迹、加噪推理

**Marginal-distribution equivalence**:
两个连续过程在相同初始分布下，于每个时间点具有相同状态分布的性质；它不表示路径相同、离散更新相同或后训练效果相同。
_Avoid_: ODE 与 SDE 等价、轨迹等价、临床有效性

**Discrete Gaussian policy**:
连续随机过程经选定步长离散后形成的条件高斯转移，是强化学习计算动作概率的对象；它不与连续过程共享全部精确性质。
_Avoid_: 连续 SDE 本身、精确边缘等价采样器

**RFlow velocity**:
线性插值生成路径在采样方向上的条件速度期望，由干净 latent 与噪声之差表示；它不同于 DDPM 的噪声预测。
_Avoid_: epsilon、score、去噪方向向量

**Variance-preserving SDE**:
前向加噪时保持信号系数平方与噪声方差之和守恒的随机过程；DDPM 是其一种离散化视角。
_Avoid_: RFlow SDE、DDPM ancestral 更新本身

## 医学后训练

**Verifiable reward**:
由预先声明的 verifier 对生成结果计算的奖励；自动计算或规则通过不等于结果具有临床正确性。
_Avoid_: 临床验证、真值奖励、医学正确性证明

**Rule-based verifier**:
依据显式条件、参考标注或测量模型判定生成结果的程序化规则；其结论仅限所表达的约束。
_Avoid_: 临床证明、通用真实性判断

**Learned proxy reward**:
由冻结分割器、分类器或其他学习模型自动计算的奖励信号；自动计算不使其成为规则真值。
_Avoid_: 严格 verifier、临床真值

## 项目边界

**Core library**:
项目负责生成过程、轨迹策略与可验证奖励规则的可安装业务核心，统一使用 `nvgenerate` 作为导入名称，与命令行及第三方框架接入分离。
_Avoid_: scripts 中的核心规则、推理脚本工具函数、nv_generate_ctmr、nvgeneratectmr
