---
status: accepted
---

# 补齐随机分析并分离条件定理与端到端高斯实例

Lean 证明不能停在“两个 PDE 右端相同”就宣称 ODE 与 SDE 边缘等价。项目将补齐目标所需的随机分析环节，并把通用条件定理、真正端到端的线性高斯实例和仓库网络参数化分开验收。本 ADR 记录证明计划，不表示任何定理已经编译或机检通过。

## 依赖与审计

证明项目放在 `proofs/`，固定使用：

- Lean `4.36.0-rc2`；
- Mathlib commit `6135ffb78e8bcd3fcc8ec02f3f82ea0b0737358b`；
- `RemyDegenne/brownian-motion` commit `8fd8dc52830cdd07cf9cc8eadd533e284425fa6f`；
- 该 Brownian 提交锁定的传递依赖，不跟随默认分支。

外部 Brownian 项目采用 Apache-2.0，与本仓库许可证一致。本机已有 Lean 4.37.1，但证明项目应通过 `elan` 使用锁定工具链，不能因本机版本较新就升级依赖。

CI 需执行锁定版本的 `lake build`、禁止 `sorry`/`admit`/自定义 `axiom` 的源码审计，以及关键声明的 `#print axioms`。只允许标准逻辑公理 `propext`、`Classical.choice`、`Quot.sound`。审计必须覆盖实际导入与声明依赖闭包，尤其是 `isBrownianReal_brownian` 和 `hasLaw_brownian_eval`；对 Brownian 主构造链的初步源码抽查不是传递公理审计。

外部项目的 `IteratedLogarithm`、随机积分等其他模块仍有占位证明，不能声称整个项目无 `sorry`。本项目只导入已审计的 Brownian 构造模块；若所需声明的传递依赖含占位证明，就必须先补齐，不能用项目级白名单掩盖。复制或再分发外部源码时保留 Apache-2.0 许可、版权与修改标记；`LICENSE.weights` 的非商业限制针对模型权重，不改变新 Lean 源码许可。

## 通用条件定理

对有限维实内积空间中的 \(f,g,\rho\)，固定

\[
  \operatorname{score}(\rho,x)=\rho(x)^{-1}\nabla\rho(x),
  \qquad
  b=f+\frac12g^2\operatorname{score}(\rho).
\]

第一层机检证明：

\[
  -\operatorname{div}(\rho b)+\frac12g^2\Delta\rho
  =-\operatorname{div}(\rho f).
\]

该定理只表示同一光滑密度若满足 ODE continuity equation，也满足修正漂移对应的 Fokker–Planck 方程。它不能单独命名为边缘等价定理。

通用边缘等价还需建立：

1. Brownian 自然滤过、独立增量、鞅性质及所需通常条件；
2. 至少覆盖确定性和必要可预测被积函数的随机积分、Itô 等距、连续修正与 Itô 公式；
3. 明确正则性、线性增长或局部化条件下的 SDE 强解；
4. 由 Itô 公式和期望局部鞅项消去得到弱 Fokker–Planck；
5. ODE flow 对应的弱 transport/continuity 解；
6. 相同初值下所选测度值弱解的唯一性。

“两个过程都满足同一 PDE”没有唯一性时不能推出边缘相同。通用定理可以保留明确数学假设，但每个具体实例必须证明这些假设，不能把目标边缘律、目标前向核或目标唯一性作为前提。优先只建设目标所需理论，不重建无关的完整随机分析库。

## 非循环端到端高斯实例

采用显式随机过程构造，避免把通用弱解唯一性当作实例的隐藏前提。取 \(K>0\)、光滑 \(m(t)\)、\(v(t)>0\)，令

\[
  A(t)=\sqrt{\frac{v(t)}{K+t}},
  \qquad
  X_t=m(t)+A(t)(Y+W_t),
\]

其中 \(Y\sim\mathcal N(0,K)\) 与整条实 Brownian 路径 \(W\) 独立；实现时在乘积概率空间组合高斯初值与 Wiener 测度，并证明坐标投影的独立性。高斯仿射变换与独立和直接给出

\[
  \operatorname{Law}(X_t)=\mathcal N(m(t),A(t)^2(K+t))
  =\mathcal N(m(t),v(t)).
\]

对简单阶梯系数先定义初等 Brownian 积分

\[
  \mathcal I_h(t)=\sum_i h_i\bigl(W_{t_i\wedge t}-W_{t_{i-1}\wedge t}\bigr).
\]

对 \(C^1\) 确定性被积函数，再用区间分部积分证明它等于逐路径表达式

\[
  \int_0^t A(s)\,dW_s
  =A(t)W_t-A(0)W_0-\int_0^t A'(s)W_s\,ds.
\]

SDE 解必须定义为相应积分恒等式；仅定义上述普通区间积分并使用非正式微分记号，不足以声称构造了 SDE 解。由恒等式直接从 \(X\) 的定义验证

\[
  dX_t=\left(m'(t)+a(t)(X_t-m(t))\right)dt+A(t)\,dW_t,
  \qquad a=A'/A,
\]

而不是假设 \(X\) 有目标 SDE 的高斯转移核。

对应 probability-flow ODE 漂移为

\[
  f(t,x)=m'(t)+\frac{v'(t)}{2v(t)}(x-m(t)),
  \qquad
  \operatorname{score}(\rho_t,x)=-\frac{x-m(t)}{v(t)},
\]

并满足 \(b=f+\frac12A^2\operatorname{score}(\rho)\)。显式仿射流

\[
  \Phi_{s,t}(x)=m(t)+\sqrt{\frac{v(t)}{v(s)}}(x-m(s))
\]

满足该 ODE，并通过高斯 pushforward 给出同一个 \(\mathcal N(m(t),v(t))\)。ODE 与 SDE 必须对齐同一初值：令 \(\xi=X_0=m_0+A_0Y\)，ODE 从 \(\xi\) 出发，而不是未经说明地改用 \(m_0+Y\)。顶层端到端定理因此分别推出 SDE 过程与 ODE 过程的全部时间边缘，不使用“假设 \(X_t\) 已有目标分布”或“假设未知前向核来自目标 SDE”的循环前提。

该实例仍需要新证阶梯 Brownian 积分与分部积分表达式一致、乘积空间上的过程独立性、Brownian 与高斯独立和、SDE 积分方程验证和 ODE 仿射流等引理。它不需要证明任意 \(C^1\) Wiener 积分的高斯律：这里的高斯边缘直接来自显式 \(Y+W_t\)。在完成编译前不得称为已机检。

## RFlow 与 VP 实例

本节高斯构造统一使用从数据到噪声的正向时间 `t`。RFlow 对应 `u=t`，仓库实际采样方向是 `r=1-t`；VP 实例也先写前向加噪方向。ADR-0002 的采样方向漂移由时间反转得到，不能直接把两个方向的公式相加或比较符号。

RFlow 取

\[
  m(t)=(1-t)m_0,\qquad v(t)=(1-t)^2v_0+t^2,\qquad K=v_0,
\]

并机检真实线性高斯插值下的 velocity、条件期望、epsilon 和 score 关系。时间坐标与 ADR-0002 一致，不能混用噪声端和采样端符号。

VP 实例取 \(\beta(t)=1/(t+1)\)，因此

\[
  m(t)=\frac{m_0}{\sqrt{t+1}},\qquad
  v(t)=\frac{v_0+t}{t+1},\qquad K=v_0,\qquad A(t)=\frac1{\sqrt{t+1}}.
\]

这是 VP 家族的完整解析实例，不是仓库 `scaled_linear_beta` 离散 schedule 的逐值形式化。通用 VP epsilon-score-drift 换算另行机检；真实仓库 schedule 与网络近似误差由 Python 规范和测试覆盖，不能在 Lean 结论中省略这层区别。

## 文件与完成口径

规划分为 `FokkerPlanck.lean`、`GaussianProcess.lean`、`RFlow.lean`、`VPSDE.lean` 和顶层 `EndToEnd.lean`。顶层只汇总非循环、完整证明的实例；带适定性或唯一性前提的通用定理保留在名称和文档中。

最终报告分别列出“已实现、已测试、已 Lean 机检、仅有条件成立、未实际运行”。若通用路线仍有缺口，必须报告部分完成，不能用高斯实例冒充任意非线性神经 SDE 的无条件证明。Lean 保证的是所写定理在锁定内核与依赖公理基础上成立，不自动保证 Python 一致、离散求解器精确、RL 收敛或医学奖励有效。
