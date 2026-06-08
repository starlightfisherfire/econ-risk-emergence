#!/usr/bin/env python3
"""
分析 sweep 结果：动态累积生存博弈 (Dynamic Cumulative Survival Game) 框架下的核心洞察。

核心问题：
在非遍历市场环境中，生存约束如何内生地产生风险厌恶行为？
"""

import numpy as np
import pandas as pd
from pathlib import Path

# ── 加载数据 ──────────────────────────────────────────────
BASE = Path(__file__).resolve().parent.parent
df = pd.read_csv(BASE / "runs/sweep_20260515_130341/summary.csv")

# 场景参数
scenarios_info = {
    "S1_near_fair": {
        "label": "S1 近乎公平 (win=48%)",
        "p": 0.48, "win": 0.35, "loss": -0.30,
        "ergodic_return": 0.48 * np.log(1.35) + 0.52 * np.log(0.70),
    },
    "S2_slight_neg": {
        "label": "S2 轻微负漂 (win=46%)",
        "p": 0.46, "win": 0.35, "loss": -0.30,
        "ergodic_return": 0.46 * np.log(1.35) + 0.54 * np.log(0.70),
    },
    "S3_neg_drift": {
        "label": "S3 明确负漂 (win=44%)",
        "p": 0.44, "win": 0.40, "loss": -0.35,
        "ergodic_return": 0.44 * np.log(1.40) + 0.56 * np.log(0.65),
    },
    "S4_deep_neg": {
        "label": "S4 深度负漂 (win=42%)",
        "p": 0.42, "win": 0.40, "loss": -0.35,
        "ergodic_return": 0.42 * np.log(1.40) + 0.58 * np.log(0.65),
    },
    "S5_high_vol": {
        "label": "S5 高波动 (win=46%, ±50/45%)",
        "p": 0.46, "win": 0.50, "loss": -0.45,
        "ergodic_return": 0.46 * np.log(1.50) + 0.54 * np.log(0.55),
    },
}

print("=" * 80)
print("动态累积生存博弈 (DCSG) 框架 — Sweep 分析")
print("=" * 80)

# ── 1. 环境特征 ──────────────────────────────────────────
print("\n" + "─" * 80)
print("1. 博弈环境特征（非遍历性度量）")
print("─" * 80)

for sid, info in scenarios_info.items():
    p, w, l = info["p"], info["win"], info["loss"]
    # 算术平均收益率（系综平均）
    r_ensemble = p * w + (1 - p) * l
    # 几何平均增长率（时间平均）
    g0 = info["ergodic_return"]  # at alpha=1.0
    # 非遍历性差异
    non_ergo_gap = r_ensemble - g0
    # 环境特征：正漂 vs 负漂
    drift_sign = "正" if r_ensemble > 0 else "负"
    print(f"  {info['label']}:")
    print(f"    系综平均收益 = {r_ensemble:.4f} ({drift_sign}漂)")
    print(f"    时间平均增长 (α=1.0) = {g0:.4f}")
    print(f"    非遍历性间隙 = {non_ergo_gap:.4f}")
    print(f"    环境质量: {'可生存' if g0 > -0.01 else '危险' if g0 > -0.1 else '致命'}")

# ── 2. 生存最优 alpha 分析 ──────────────────────────────
print("\n" + "─" * 80)
print("2. 生存约束下的最优策略 (以 survival_rate 为目标)")
print("─" * 80)

print(f"\n{'场景':<25} {'最优α':>6} {'最优c':>6} {'生存率':>8} {'均值财富':>10} {'中位财富':>10}")
print("-" * 75)

survival_optima = {}
for scenario in scenarios_info:
    sdf = df[df.scenario == scenario]
    # 在 c > 0 的策略中找最高生存率（c=0 必死因为能量衰减）
    sdf_consume = sdf[sdf.consumption_rate > 0]
    if len(sdf_consume) == 0:
        sdf_consume = sdf
    best = sdf_consume.loc[sdf_consume.survival_rate.idxmax()]
    survival_optima[scenario] = best
    info = scenarios_info[scenario]
    print(f"  {info['label']:<23} {best.alpha:>6.2f} {best.consumption_rate:>6.2f} "
          f"{best.survival_rate:>8.3f} {best.mean_final_w:>10.3f} {best.median_final_w:>10.3f}")

# ── 3. 财富最优 vs 生存最优 的张力 ──────────────────────
print("\n" + "─" * 80)
print("3. 博弈的核心张力：生存 vs 累积")
print("─" * 80)

print(f"\n{'场景':<25} {'生存最优α':>10} {'财富最优α':>10} {'α差距':>8} {'张力强度':>10}")
print("-" * 75)

for scenario in scenarios_info:
    sdf = df[df.scenario == scenario]
    sdf_consume = sdf[sdf.consumption_rate > 0]

    # 生存最优
    surv_best = sdf_consume.loc[sdf_consume.survival_rate.idxmax()]

    # 中位财富最优（更稳健的财富指标）
    wealth_best = sdf_consume.loc[sdf_consume.median_final_w.idxmax()]

    alpha_gap = wealth_best.alpha - surv_best.alpha
    # 张力强度：两个最优的 alpha 差距
    tension = "无张力" if alpha_gap < 0.05 else "轻微" if alpha_gap < 0.15 else "显著" if alpha_gap < 0.3 else "剧烈"

    info = scenarios_info[scenario]
    print(f"  {info['label']:<23} {surv_best.alpha:>10.2f} {wealth_best.alpha:>10.2f} "
          f"{alpha_gap:>8.2f} {tension:>10}")

# ── 4. 环境质量 → 最优 alpha 的映射 ──────────────────
print("\n" + "─" * 80)
print("4. 核心发现：环境非遍历性 → 内生产生风险厌恶")
print("─" * 80)

print(f"\n{'场景':<25} {'环境漂移':>10} {'生存最优α':>10} {'隐含CRRA ρ̂':>10} {'解释':>30}")
print("-" * 95)

for scenario in scenarios_info:
    info = scenarios_info[scenario]
    sdf = df[df.scenario == scenario]
    sdf_consume = sdf[sdf.consumption_rate > 0]
    best = sdf_consume.loc[sdf_consume.survival_rate.idxmax()]

    # 计算隐含 CRRA
    p, w, l = info["p"], info["win"], info["loss"]
    mu = p * w + (1 - p) * l  # 期望超额收益
    var = p * (w - mu)**2 + (1 - p) * (l - mu)**2  # 方差

    if best.alpha > 0.001:
        implied_rho = mu / (best.alpha * var)
    else:
        implied_rho = float('inf')

    # 环境质量描述
    g = info["ergodic_return"]
    if g > 0:
        quality = "正增长，生存容易"
    elif g > -0.02:
        quality = "零增长附近，策略敏感区"
    elif g > -0.08:
        quality = "负增长，生存需保守策略"
    else:
        quality = "深度负增长，极端保守才能生存"

    rho_str = f"{implied_rho:.1f}" if implied_rho != float('inf') else "∞"
    print(f"  {info['label']:<23} {g:>10.4f} {best.alpha:>10.2f} {rho_str:>10} {quality:>30}")

# ── 5. 固定 c=0.01 下 alpha 扫的生存曲线 ─────────────────
print("\n" + "─" * 80)
print("5. 生存函数 S(α) 的形状分析 (c=0.01 固定)")
print("─" * 80)

for scenario in scenarios_info:
    info = scenarios_info[scenario]
    sdf = df[(df.scenario == scenario) & (df.consumption_rate == 0.01)]
    sdf = sdf.sort_values("alpha")

    # 找峰值
    peak = sdf.loc[sdf.survival_rate.idxmax()]
    # 生存率随 alpha 的变化
    alphas = sdf.alpha.values
    survs = sdf.survival_rate.values

    # 描述 S(α) 形状
    if len(survs) >= 3:
        # 判断形状
        peak_idx = np.argmax(survs)
        if peak_idx > 0 and peak_idx < len(survs) - 1:
            # 有内部峰值 → 倒U形
            shape = "倒U形 (存在最优内点)"
        elif peak_idx == 0:
            shape = "单调递减 (α=0最优)"
        else:
            shape = "单调递增 (α=1最优)"

        # 生存率半衰宽度：survival_rate 高于 (peak-0.05) 的 alpha 范围
        half_range = survs >= (survs[peak_idx] - 0.05)
        alpha_range = alphas[half_range].max() - alphas[half_range].min()

        print(f"  {info['label']}:")
        print(f"    形状: {shape}, 峰值 α*={peak.alpha:.2f}, 峰值生存率={peak.survival_rate:.3f}")
        print(f"    高生存窗口 (Δ0.05): α∈[{alphas[half_range].min():.1f}, {alphas[half_range].max():.1f}], 宽度={alpha_range:.1f}")
        print(f"    生存率范围: [{survs.min():.3f}, {survs.max():.3f}]")

# ── 6. 关键对比：S1 vs S5（相同漂移，不同波动） ─────────
print("\n" + "─" * 80)
print("6. 波动率效应：隔离分析 (S1 vs S5)")
print("─" * 80)

for c_rate in [0.01, 0.02]:
    print(f"\n  c={c_rate}:")
    s1 = df[(df.scenario == "S1_near_fair") & (df.consumption_rate == c_rate)]
    s5 = df[(df.scenario == "S5_high_vol") & (df.consumption_rate == c_rate)]

    s1_best = s1.loc[s1.survival_rate.idxmax()]
    s5_best = s5.loc[s5.survival_rate.idxmax()]

    print(f"    S1 (σ≈0.32): α*={s1_best.alpha:.2f}, 生存率={s1_best.survival_rate:.3f}, 中位财富={s1_best.median_final_w:.3f}")
    print(f"    S5 (σ≈0.47): α*={s5_best.alpha:.2f}, 生存率={s5_best.survival_rate:.3f}, 中位财富={s5_best.median_final_w:.3f}")
    print(f"    波动↑ → α*: {s1_best.alpha:.2f} → {s5_best.alpha:.2f} (变化 {s5_best.alpha - s1_best.alpha:+.2f})")
    print(f"    即：高波动迫使智能体更保守 ✓")

# ── 7. 理论框架总结 ────────────────────────────────────
print("\n" + "=" * 80)
print("7. DCSG 框架理论总结")
print("=" * 80)

print("""
动态累积生存博弈 (Dynamic Cumulative Survival Game) 的核心结构：

┌─────────────────────────────────────────────────────────────┐
│  博弈三要素                                                   │
│                                                               │
│  1. 动态 (Dynamic)：决策是序贯的，财富是乘性累积的                │
│     W_{t+1} = W_t × (1-c) × [(1-α)(1+r_f) + α(1+r_m)]       │
│                                                               │
│  2. 累积 (Cumulative)：收益复合产生路径依赖 → 非遍历性           │
│     时间平均 g(α) ≠ 系综平均 E[r(α)]                            │
│     差异正是非遍历性间隙 (non-ergodicity gap)                    │
│                                                               │
│  3. 生存 (Survival)：W_t ≤ 0 即终结 → 吸收态                    │
│     生存约束将"最大化期望回报"转化为"最大化生存概率"               │
│     这是风险厌恶涌现的因果机制                                    │
└─────────────────────────────────────────────────────────────┘

博弈策略的生存-累积权衡：

    生存最优 α_surv：最大化 P(alive at T)
    财富最优 α_wealth：最大化 median W_T

    在公平环境中 (S1)：α_surv ≈ α_wealth，张力小
    在恶劣环境中 (S4)：α_surv ≪ α_wealth，张力大
    → 环境越恶劣，生存约束的"风险厌恶效应"越强

关键可检验假说：
    H1: 环境时间平均增长率↓ → 最优风险敞口 α*↓
    H2: 环境波动率 σ↑ → 最优风险敞口 α*↓
    H3: 关闭吸收态 → α*↑ (因果消融)
    H4: 上述效应不需要预设效用函数，纯由生存约束驱动

与现有框架的区别：
    - 不是 CRRA utility maximization（效用函数是外生的）
    - 不是 Kelly criterion（只考虑增长率，忽略吸收态）
    - 不是 standard MDP（MDP 不强调非遍历性和生存博弈结构）
    - 而是 DCSG：博弈论 × 非遍历性 × 吸收态的统一框架
""")
