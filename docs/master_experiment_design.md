# Master Experiment Design

> 完整实验方案：统一方向一（风险偏好涌现）和方向二（角色分工涌现）
> 设计原则：不跑重训练，复用已有代码，输出可直接用于论文的图表和表格

---

## 一、实验逻辑

### 核心假设
两个方向共享同一个因果机制：
```
生存约束（吸收态 + 死亡惩罚）→ 非遍历性压力 → 适应性行为涌现
                                            ├── 方向一：风险控制（α 选择）
                                            └── 方向二：任务分工（effort 分配）
```

### 关键交叉问题
1. **生存压力强度是否同时驱动风险管理和分工？** 改变 death_penalty，同时观察 D1 的 α 和 D2 的 specialization index。
2. **吸收态是否在两个方向中都是行为锚定的必要条件？** 关掉吸收态，看 D1 的 α 和 D2 的 specialization index 是否都失去方向。
3. **多智能体竞争是否改变个体的风险行为？** 比较 D1 单智能体 vs D2 多智能体在相同环境参数下的生存策略差异。

---

## 二、实验矩阵

### M1: Direction 1 Consolidation
- **目的**: 用统一框架和统计口径重跑 D1 关键实验
- **内容**:
  - E2 Death Penalty: dp ∈ {-10, -50, -100, -200} × 3 seeds
  - Absorption Ablation: dp ∈ {-10, -100, -500, -1000} × with/without absorb × 3 seeds
  - Shock Response: pre-shock low_vol → post-shock high_vol
- **所用模块**: `src/envs/survival_mdp.py`, `src/agents/ppo_agent.py`
- **预期时间**: ~2 min (reduced episodes for analysis, not full training)

### M2: Direction 2 Full Matrix
- **目的**: 系统性跑 Direction 2 的 base + ablation 矩阵
- **内容**:
  - base (trait + switch_cost + GA)
  - no_trait (trait_dim=0)
  - no_switch_cost (switch_cost=0)
  - no_ga (GA disabled, random frozen traits)
  - 每种 × 3 seeds
- **所用模块**: `src/envs/division_of_labor_env.py`, `src/evolution/`
- **预期时间**: ~3-5 min

### M3: Switch Cost Sensitivity
- **目的**: 找分工涌现的 switch_cost 相变点
- **内容**: switch_cost ∈ {0.01, 0.05, 0.1, 0.2, 0.5}，固定其他参数
- **关键指标**: specialization_mean 随 switch_cost 的变化曲线
- **预期时间**: ~2-3 min

### M4: Cross-Direction — Survival Pressure
- **目的**: 同一 death_penalty 下，D1 α 和 D2 specialization 是否协同变化？
- **内容**:
  - D1: dp ∈ {-10, -50, -100} 下的学到的 α
  - D2: 对应 dp ∈ {-10, -50, -100} 下的 specialization_mean
  - 对比两组曲线的形状
- **所用模块**: D1 survival_mdp + D2 division_of_labor_env
- **预期时间**: ~1-2 min

### M5: Cross-Direction — Absorption Dependency
- **目的**: 关闭吸收态后，D1 和 D2 的行为是否都失去锚定？
- **内容**:
  - D1: with vs without absorb (α 的稳定性和收敛方向)
  - D2: with vs without absorb (specialization 的稳定性)
- **所用模块**: D1 disable_absorbing_state + D2 对应环境修改
- **预期时间**: ~1-2 min

---

## 三、输出结构

```
runs/master_experiment_TIMESTAMP/
├── README.md                    # 实验摘要
├── master_config.yaml           # 总配置
├── M1_direction1_consolidation/
│   ├── e2_death_penalty.csv     # dp vs α 表
│   ├── absorption_ablation.csv  # with/without absorb 对比
│   └── shock_response.csv
├── M2_direction2_matrix/
│   ├── base/
│   ├── no_trait/
│   ├── no_switch_cost/
│   └── no_ga/
├── M3_switch_cost_sensitivity/
│   └── sensitivity.csv
├── M4_cross_survival_pressure/
│   └── comparison.csv
├── M5_cross_absorption_dependency/
│   └── comparison.csv
├── figures/
│   ├── M1_death_penalty_monotonic.png
│   ├── M2_specialization_comparison.png
│   ├── M3_switch_cost_phase.png
│   ├── M4_survival_pressure_cross.png
│   └── M5_absorption_dependency_cross.png
└── report.json                  # 机器可读的完整结果
```

---

## 四、关键对比和预期发现

### 如果 claim 成立，应观察到：

| 预测 | 对应实验 | 可证伪条件 |
|------|---------|-----------|
| D1 α 随 dp 单调递减 | M1 | α 不随 dp 变化或非单调 |
| D2 specialization 随 dp 增加而增加（生存压力 ↑ → 更需要分工） | M4 | specialization 与 dp 无关 |
| 关闭吸收态 → D1 α 失去锚定 | M1 | α 仍然稳定在合理区间 |
| 关闭吸收态 → D2 specialization 失去方向 | M5 | specialization 仍然稳定 |
| switch_cost 存在相变阈值 | M3 | specialization 随 switch_cost 线性变化 |
| D2 有 GA 的分工显著 > D2 无 GA | M2 | 无显著差异 |

### 如果 claim 部分不成立的可能原因：

| 观察 | 可能解释 |
|------|---------|
| D2 无论怎么调都不分工 | 任务互补性不足、skill 映射太弱、GA 选择压力不够 |
| 分工出现但福利下降 | 角色极化 ≠ 系统效率提升，过度专业化增加脆弱性 |
| D1 和 D2 的行为无关联 | 两个涌现机制的驱动因素不同，不能简单统一 |

---

## 五、当前限制

1. **PPO 训练**：M1 需要 PPO 训练，当前 D1 的 PPO 训练可能需要数分钟。M1 默认用 pre-computed 结果或 reduced episodes 模式。
2. **种子数量**：3 seeds 提供初步的 mean±std，但 5+ seeds 更好。可在后续增加。
3. **D2 的 PPO 集成**：当前 D2 默认用 scripted/random policy。完整 PPO 集成是后续工作。
4. **统计分析**：当前只做描述性统计（mean, std）。正式的假设检验（t-test, ANOVA）留到论文写作阶段。

---

## 六、使用方法

```bash
# 运行完整实验矩阵（约 15 分钟）
python scripts/run_master_experiment.py --all

# 只跑单个模块
python scripts/run_master_experiment.py --module M1
python scripts/run_master_experiment.py --module M2

# Dry run（只打印计划，不执行）
python scripts/run_master_experiment.py --all --dry-run

# 生成报告
python scripts/generate_experiment_report.py runs/master_experiment_TIMESTAMP/
```
