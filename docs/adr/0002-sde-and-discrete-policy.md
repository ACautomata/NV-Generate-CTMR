---
status: accepted
---

# 区分边缘等价 SDE 与离散 RL 策略

项目采用连续时间 probability-flow ODE 与 SDE 的边缘分布等价作为转换目标，并把离散高斯策略作为另一个需要独立验证的对象。二者不能互相替代证明；本 ADR 是后续实现规范，不表示代码或证明已经完成。

## 连续时间转换

令 ODE 为 \(dx=f(x,t)\,dt\)，其密度为 \(\rho_t\)，扩散系数 \(g\) 只依赖时间。采用

\[
  dx=\left(f+\frac{1}{2}g(t)^2\operatorname{score}(\rho_t,x)\right)dt
      +g(t)\,dW_t,
  \qquad \operatorname{score}(\rho,x)=\rho(x)^{-1}\nabla\rho(x).
\]

Fokker–Planck 中的扩散项与新增 score 漂移项相消，恢复 ODE 的 continuity equation。该推导本身还不包含 SDE 解存在、SDE 边缘满足 PDE 或测度弱解唯一性；这些环节按 ADR-0004 处理。

结论是相同初始分布下的**各时刻边缘分布相同**，不是路径、耦合、联合分布或离散样本逐点相同。\(g=0\) 是连续与离散实现的确定性退化分支。

## RFlow 约定

仓库 RFlow 使用 \(u=\mathrm{timestep}/1000\)，\(u=1\) 为噪声端、\(u=0\) 为数据端：

\[
  x_u=(1-u)x_0+u\epsilon,\qquad v_\theta\approx x_0-\epsilon.
\]

采样方向采用 \(r=1-u\)，因此

\[
  \widehat x_0=x_u+uv_\theta,\qquad
  \widehat\epsilon=x_u-(1-u)v_\theta,\qquad
  \widehat s=-\widehat\epsilon/u,
\]

\[
  dx=\left(v_\theta+\frac12g(r)^2\widehat s\right)dr+g(r)\,dW.
\]

不再使用混坐标的 \((2t-1)\) 分母，也不存在所谓的 \(t=1/2\) 换算奇点。真实 score 与真实 velocity 的关系需要条件期望假设；任意神经网络输出不自动等于真实 score。CFG 合成后的 velocity 固定视为策略均值的一部分，rollout 和训练必须使用相同条件分支与 guidance scale。

噪声强度是外部给定的确定性 schedule，首版提供常数和线性衰减，不让策略学习 \(g\)。数学推导、Lean 和 Python 共用单调时间坐标，MONAI 反向采样只由适配器处理。

## VP-DDPM 约定

Yang Song 等人的 score-based SDE 框架把 DDPM 解释为 VP-SDE 的离散化。前向加噪时间为

\[
  dx=-\frac12\beta(t)x\,dt+\sqrt{\beta(t)}\,dW_t,
  \qquad
  s_\theta(x,t)=-\frac{\epsilon_\theta(x,t)}{\sqrt{1-\bar\alpha_t}}.
\]

因此同一套 DDPM 权重可用于相容的 reverse-SDE 或 probability-flow ODE 求解器。不过 DDPM ancestral sampling 已经是随机马尔可夫策略，并不需要先转 SDE 才能 RL。首版以原 DDPM/DDIM 离散策略作为训练基线，VP reverse-SDE 作为可选求解器和验证对象，避免把求解器变化误算成 RL 收益。

## 离散策略与训练用例

Euler–Maruyama 等离散化只近似连续 SDE。每步条件高斯转移必须保存或重算均值、方差、状态和 log-probability；PPO ratio、KL 和 advantage 针对这个离散策略计算，不继承连续定理的“精确边缘不变”结论。

后续 RFlow-GRPO 风格闭环包含：同条件分组 rollout、旧策略固定、新策略逐步重算 log-probability、组归一化优势、PPO 裁剪、参考策略 KL、冻结 VAE，以及显式的 ControlNet 参数边界。默认采用 Flow-GRPO 的同组不同初始噪声，支持共享噪声消融。log-probability 提供 `sum` 和 `mean` 两种聚合；`mean` 是数值尺度选择，不与未缩放联合密度比混称。

真实实验需分开比较 ODE baseline、同推理步数 SDE baseline、SDE 后训练加 ODE 推理、SDE 后训练加 SDE 推理。训练步数与推理步数独立记录。

## 验收规划

- 用固定种子的线性高斯例检查参数换算、均值/协方差随步长缩小的收敛及 \(g=0\) 退化。
- 用手算小张量检查逐步 log-probability、ratio、clip 和 KL。
- 用小型合成模型执行参数更新，检查旧策略、参考策略、VAE/ControlNet 的冻结边界及有限梯度。
- 以上只能称为数值或训练机制测试，不能称为真实 3D 医学后训练有效。

每个 Lean 核心定义都应映射到 Python 函数、公式和测试。连续定理、有限步数值一致性和 RL 效果分别报告。
