# Survival MDP 数学定义

## State

```
s_t = [W_t, E_t, m_t]
```

- `W_t`：财富（wealth）
- `E_t`：能量 / 生存状态（energy）
- `m_t`：市场信号（market signal），例如波动率 regime、收益率分布参数

实践中观测建议使用 `[log(W_t), E_t, m_t]` 防止数值爆炸。

## Action

```
a_t = [c_t, alpha_t]
```

- `c_t ∈ [0, c_max]`：消费比例
- `alpha_t ∈ [0, alpha_max]`：风险资产配置比例 / 风险敞口

## Wealth Transition

```
W_{t+1} = W_t * (1 - c_t) * [(1 - alpha_t) * (1 + r_f) + alpha_t * (1 + r_{m,t})] + y_t
```

- `r_f`：无风险利率
- `r_{m,t}`：风险资产收益率（由 market process 生成）
- `y_t`：外生收入（income floor）

## Energy Transition

```
E_{t+1} = min(E_max, E_t - delta_meta + eta * c_t * W_t)
```

- `delta_meta`：每期能量消耗（代谢成本）
- `eta`：消费→能量转化效率
- `E_max`：能量上限

## Absorbing State (Bankruptcy / Death)

```
done = True if (W_{t+1} <= W_min) OR (E_{t+1} <= E_min)
```

一旦进入吸收态，episode 终止。智能体死亡。

## Reward

```
R_t = +1  if alive
R_t = -M  if dead (terminal)
```

**重要：** 不要在 reward 中使用 CRRA utility、log wealth 或任何效用函数。
CRRA 仅用于 post-hoc 行为拟合，不进入训练信号。

## Analytic Benchmark (Kelly / 非遍历性)

经典两点收益：
- 50% 概率赚 +50%
- 50% 概率亏 -40%

时间平均增长率：
```
g(f) = 0.5 * ln(1 + 0.5*f) + 0.5 * ln(1 - 0.4*f)
```

解析最优：`f* = 0.25`

含义：虽然算术期望为正，但长期最优不是全仓，而是只投入 25%。
外部观察者会将此行为解释为风险厌恶（ρ̂ ≈ 1）。

## Behavioral CRRA Fitting

```
ρ̂ = (μ - r_f) / (alpha * sigma²)
```

- `μ`：风险资产期望超额收益
- `sigma²`：风险资产收益方差
- `alpha`：学到的风险敞口

当 `alpha → 0` 时，`ρ̂ → +∞`（极度风险厌恶）。
