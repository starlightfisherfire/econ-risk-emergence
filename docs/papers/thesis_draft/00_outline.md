# 基于强化学习自适应策略的风险偏好内生涌现研究

> **目标期刊：** Journal of Economic Behavior & Organization (JEBO) / Computational Economics
> **论文类型：** 计算实验论文，~8000-10000 词
> **当前状态：** 📐 热启动，环境+baseline 就绪，PPO 待实现

---

## 摘要

**TODO when experiments complete.**

```
关键词：风险偏好，内生涌现，强化学习，非遍历性，吸收态，CRRA
JEL: C63, D81, D91, G11
```

---

## 第1章 绪论

### 1.1 研究背景
- 传统经济学：风险偏好（CRRA ρ）设为外生参数
- 问题：无法解释环境中风险偏好为何变化
- Lucas critique：环境变化 → 偏好应变化 → 固定参数政策评估失效

### 1.2 研究问题
在带有乘性资产动态、能量消耗与破产吸收态的非遍历经济环境中，不预设效用函数和风险偏好系数的 RL 智能体，是否会通过最大化长期生存回报，学习出稳定的风险敞口控制策略？

### 1.3 研究思路
Survival MDP + PPO + CRRA 行为拟合

### 1.4 创新点
1. 风险偏好从外生参数改写为策略学习结果
2. 非遍历性、破产吸收态、RL 同在一个计算实验闭环
3. 环境变化解释行为等价风险偏好的动态变化
4. 消融实验区分"风险偏好涌现"与"算法偏置"

---

## 第2章 文献综述

### 2.1 风险偏好与预期效用理论
- Von Neumann-Morgenstern, Arrow-Pratt
- CRRA parameterization
- Prospect Theory

### 2.2 非遍历经济学与 Kelly 判据
- Kelly (1956): optimal betting fraction
- Peters & Gell-Mann (2016): ergodicity economics
- Key: time-average ≠ ensemble-average under multiplicative dynamics

### 2.3 Agent-Based Computational Economics
- Tesfatsion (2006)
- LeBaron (2006)

### 2.4 强化学习经济模拟
- Charpentier et al. (2021)
- RL with survival constraints

### 2.5 现有研究不足
- 偏好参数外生
- 规则硬编码
- 缺少动态策略调整

---

## 第3章 模型设定与理论机制

### 3.1 Survival MDP 定义
```
状态: s_t = [W_t, E_t, m_t]
动作: a_t = [c_t, α_t]
转移: W_{t+1} = W_t(1-c_t)[(1-α_t)(1+r_f) + α_t(1+r_{m,t})] + y_t
      E_{t+1} = min(E_max, E_t - δ_meta + η·c_t·W_t)
吸收态: done = 1(W_{t+1} ≤ W_min or E_{t+1} ≤ E_min)
奖励: alive +1, death -M
```

### 3.2 破产吸收态与非遍历性
- 吸收态使系统非遍历：一次死亡 = 路径终结
- 时间平均 ≠ 系综平均
- 这是风险厌恶涌现的核心机制

### 3.3 行为等价 CRRA 拟合方法
```
ρ̂ = (μ - r_f) / (α · σ²)
```
- 仅用于 post-hoc 行为解释
- 不进入训练信号

### 3.4 解析基准：两点收益与 Kelly 最优
```
g(f) = 0.5·ln(1+0.5f) + 0.5·ln(1-0.4f)
f* = 0.25
```
- 长期最优不是全仓，外部观察解释为风险厌恶

---

## 第4章 实验设计与结果

### 4.1 实验0：解析基准与固定策略 sanity check
- 固定策略：f ∈ {0, 0.25, 0.5, 0.75, 1.0}
- 指标：终端财富、破产率、生存长度、几何增长率
- 预期：f=0.25 在几何增长上最优

### 4.2 实验1：Survival MDP 中的 RL 策略学习
- PPO agent，无效用函数 reward
- 学到的 α 分布 vs 固定策略 f=0.25
- 预期：PPO 不塌缩到 α=0 或 α=1

### 4.3 实验2：低波动 vs 高波动（主实验）
- 环境 A：σ=0.10（低波）
- 环境 B：σ=0.30（高波）
- 保持 μ 一致（μ=0.05）
- **预期：α_high < α_low，ρ̂_high > ρ̂_low**

### 4.4 实验3：吸收态消融（因果消融）
- 关闭破产/死亡吸收态
- 其他条件不变
- **预期：无吸收态 → α 更激进，ρ̂ 下降**

### 4.5 实验4：冲击响应
- 前半段低波动，后半段突变为高波动
- **预期：α 在冲击后下降**

### 4.6 实验5：异质性分布
- 不同 seed / 初始财富 / 收入 floor
- **产出：α 分布，ρ̂ 分布，生存时间分布**

---

## 第5章 结论与展望

### 5.1 主要结论
- RL 智能体在生存约束下学出类风险厌恶行为
- 行为等价 CRRA 随环境波动率变化
- 吸收态是关键因果机制

### 5.2 对风险偏好内生性的解释
- 风险偏好不必须是外生参数
- 它是生存约束 + 策略学习 + 非遍历环境的结果

### 5.3 局限
- 单智能体，无一般均衡
- 简单资产（两点收益/高斯）
- PPO 算法稳定性

### 5.4 展望
- 多智能体交互
- 一般均衡价格形成
- 真实金融数据校准
- 具身智能中的风险敏感控制

---

## 参考文献

**TODO: compile BibTeX**

---

## 附录

### A. Survival MDP 实现
- `src/envs/survival_mdp.py`

### B. CRRA 拟合公式
- `src/analysis/fit_crra.py`

### C. 配置参数表
- `configs/env/`

---

**数据待填入：** 全部 6 个实验结果、图表、统计检验。
