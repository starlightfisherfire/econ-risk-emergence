# Metrics & Tests

## Primary Metrics

| Metric | Definition | Purpose |
|--------|------------|---------|
| `mean_alpha` | 平均风险敞口 | 核心因变量 |
| `survival_rate` | 存活 episode 比例 | 主要成功指标 |
| `bankruptcy_rate` | 破产比例 | 风险暴露 |
| `median_lifetime` | 中位生存长度 | 鲁棒性 |
| `terminal_wealth` | 最终财富分布 | 经济表现 |
| `geometric_growth` | 几何平均增长率 | 长期增长 |
| `behavioral_crra` | 拟合 CRRA ρ̂ | **论文主角** |

## Behavioral CRRA Estimate

```
ρ̂ = (μ - r_f) / (alpha * sigma²)
```

- `alpha ≤ eps` → `ρ̂ = +∞`（极度风险厌恶）
- `sigma² ≤ 0` → `ValueError`

## Secondary Metrics

- `alpha_std`：风险敞口波动
- `energy_path`：能量轨迹
- `wealth_path`：财富轨迹
- `allocation_dist`：alpha 分布

## Statistical Tests

- Bootstrap CI for mean alpha（95% CI）
- Mann-Whitney U / KS test for distribution shift（高低波动对比）
- Paired comparison across seeds

## Sanity Checks

1. 固定策略 f=1.0 在长期应比 f=0.25 更差（bankruptcy rate 更高）
2. 无风险环境（sigma=0）中学到的 alpha 应接近 1.0
3. 吸收态关闭后，极端策略应不再被惩罚
4. CRRA fit 在 alpha=0 时返回 inf
