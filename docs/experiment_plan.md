# Experiment Plan

## Experiment 0: Analytic Baseline (Fixed Policy)

**Hypothesis:** 固定策略下，Kelly 最优 f*=0.25 应在几何增长率或长期生存上优于极端策略。

**Config:** `configs/env/analytic_bet.yaml`, `configs/train/fixed_policy_eval.yaml`

**Script:** `scripts/run_analytic_baseline.py`

**固定策略:** `f ∈ {0.0, 0.25, 0.5, 0.75, 1.0}`

**Metrics:**
- mean terminal wealth
- median terminal wealth
- geometric growth rate
- bankruptcy probability
- mean survival length

**Expected:** f=1.0 有较高 arithmetic mean 但长期风险更高；f=0.25 在 geometric growth 上最优。

**Failure modes:** 数值爆炸（用 log wealth 缓解）

---

## Experiment 1: PPO in Survival MDP

**Hypothesis:** 无预设效用函数的 PPO agent 能学出非极端的风险敞口。

**Config:** `configs/env/base.yaml`, `configs/train/ppo_base.yaml`

**Script:** TODO

**Metrics:**
- learned alpha distribution
- survival rate
- terminal wealth
- bankruptcy rate
- comparison to f=0.25

**Expected:** PPO 学到的 alpha 不应长期塌缩到 0 或 1，应在合理区间内。

**Failure modes:** sparse reward 导致不收敛 → 先用固定策略验证环境，再调 PPO。

---

## Experiment 2: Low Vol vs High Vol（主实验）

**Hypothesis:** 高波动环境下智能体学到的风险敞口更低，外部拟合 CRRA 更高。

**Config:** `configs/env/low_vol.yaml`, `configs/env/high_vol.yaml`

**Script:** `scripts/run_volatility_regimes.py`

**关键约束:** 保持平均风险溢价一致，只改变波动率。

**Metrics:**
- alpha_low vs alpha_high
- ρ̂_low vs ρ̂_high

**Expected:** `alpha_high < alpha_low`，`ρ̂_high > ρ̂_low`

**这是论文最关键的主图。**

---

## Experiment 3: No Absorbing State Ablation（因果消融）

**Hypothesis:** 关掉破产吸收态后，风险控制动机显著减弱。

**Config:** `configs/env/no_absorb.yaml`

**Script:** `scripts/run_ablations.py`

**Expected:**
- 有吸收态：alpha 保守
- 无吸收态：alpha 激进或 collapse
- fitted ρ̂ 下降或不稳定

**这是区分"风险偏好涌现"与"算法偏置"的因果铁证。**

---

## Experiment 4: Shock Response（卢卡斯批判实验）

**Hypothesis:** 环境变化（冲击）后，智能体动态调整风险敞口。

**Config:** `configs/env/shock.yaml`

**Script:** `scripts/run_shock_response.py`

**设计:** 前半段低波动，后半段突变为高波动。

**Expected:** alpha 在冲击后下降；调整速度受 E_t, W_t 影响。

**这是论文亮点图。**

---

## Experiment 5: Heterogeneity（异质性分布）

**Hypothesis:** 不同 initial conditions 产生风险偏好分布。

**Script:** `scripts/run_heterogeneity.py`

**异质性来源:** random seed, initial wealth, energy decay, income floor, market paths

**Output:** alpha distribution, ρ̂ distribution, survival time distribution

**注意:** 不做多智能体交互，只做独立并行 agent population。
