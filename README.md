# Econ RL: Risk Emergence

> **Risk aversion emerges endogenously from RL agents optimizing survival in non-ergodic economies — no utility function, no risk preference pre-specified.**

> **一句话：** 在非遍历生存约束 + 破产吸收态的经济环境中，RL 智能体无预设效用函数地学出风险厌恶——风险偏好作为最优生存策略的行为表征而内生涌现。

## Core Claim

In a non-ergodic economic environment with multiplicative asset dynamics and an absorbing bankruptcy state, RL agents — **without any prespecified utility function or risk preference coefficient** — learn to control risk exposure by maximizing long-run survival returns. The resulting strategy is externally fittable as behaviorally equivalent to risk aversion.

在带有乘性资产动态与破产吸收态的非遍历经济环境中，即使不预设效用函数和风险偏好系数，RL 智能体也会通过最大化长期生存回报，学习出控制风险敞口的稳定策略；该策略可被外部拟合为行为等价的风险厌恶。

## 当前不做什么 / Non-Goals

- ❌ Multi-agent RL (MARL)
- ❌ Spatial general equilibrium
- ❌ Endogenous price matching
- ❌ World-model predictor (future extension only)

## 项目结构 / Project Structure

```
src/
├── agents/        # RL agents (fixed policies, PPO, etc.)
├── analysis/      # Analysis tools (CRRA fitting, etc.)
├── envs/          # Environments (survival MDP, market process)
├── experiments/   # Experiment framework
└── utils/         # Utilities (config, etc.)

docs/              # Design docs, math formulation, experiment plans
scripts/           # Experiment runner scripts
configs/           # YAML configs for experiments
```

## 项目真相源

| 文档 | 用途 |
|------|------|
| `docs/project_claim.md` | 核心 claim 与范围边界 |
| `docs/math_formulation.md` | Survival MDP 数学定义 |
| `docs/experiment_plan.md` | 实验设计与假设 |
| `docs/current_status.md` | 当前进度 |
| `docs/next_actions.md` | 下一步行动 |
| `docs/ai_handoff.md` | AI 工具进入协议 |

## 手动命令（只写出，不自动执行）

```bash
# 测试
pytest tests/ -v

# 解析基准
python scripts/run_analytic_baseline.py --config configs/env/analytic_bet.yaml

# 波动率 regime
python scripts/run_volatility_regimes.py --low configs/env/low_vol.yaml --high configs/env/high_vol.yaml

# 冲击响应
python scripts/run_shock_response.py --config configs/env/shock.yaml

# Git
git status
git diff --stat
```
