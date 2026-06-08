# Direction 2: Division of Labor — Design Document

## 1. Relationship to Direction 1

方向二（内生角色分化与社会分工的涌现）建立在方向一（生存约束 / 风险偏好涌现）的基础上，不是推倒重来：

| 方面 | 方向一 | 方向二 |
|------|--------|--------|
| 环境 | Survival MDP：单一资产、单一消费 | DivisionOfLaborEnv：双商品、双任务生产 |
| 智能体 | 单智能体 PPO | 多智能体 PPO（N agents，共享或独立策略） |
| 状态 | wealth, energy, signal | + inventory_A, inventory_B, trait z_i |
| 核心机制 | 风险分配（allocation α） | 任务分配（effort_A, effort_B）+ 角色分化 |
| 分析工具 | CRRA post-hoc fitting | 分工指标（specialization, clustering, Gini） |
| 外层循环 | 无 | GA evolution over trait vector z_i |

方向一的 Survival MDP、PPO agent、market process 工具链全部保留，方向二通过 adapter 复用。

## 2. Why z_i Is a Trait, Not a Hand-Specified Role

- `z_i` 是一个低维实数向量（默认 2-4 维），代表先天"禀赋差异"。
- `z_i` 在内层 PPO 学习中**冻结不变**，只作为 policy 输入：`π(a | obs, z_i)`。
- `z_i` 对生产函数的影响通过 `skill_A = f(z_i)` 和 `skill_B = f(z_i)` 间接实现。
- 外层 GA **不指定谁该干什么**，只通过 fitness（生存 + 财富 + 贡献）对 z_i 做选择。
- **角色是行为统计的事后分类结果，不是预设标签。**

## 3. Why We Do NOT Reward "Division of Labor" Directly

- 分工如果出现，应该是**生存约束下的自发最优策略**，而非人为诱导。
- 直接在 reward 里奖励"专业化"会导致循环论证：我们声称分工涌现，但 reward 已经预设了分工是好的。
- fitness 只包含通用指标：survival steps, log final wealth, task contribution（群体层面）。
- 没有任何 reward 项涉及 specialization index、role label、或 trait diversity。

## 4. Criteria for Emergent Division of Labor

分工涌现的判据（事后分析，不进入训练）：

1. **Trait specialization**：trait vector 在种群中的分布从初始的集中/均匀变为多峰/分散。
   - `trait_bimodality_proxy` > 阈值
   - `mean_pairwise_trait_distance` 随时间增加

2. **Behavioral specialization**：
   - `population_specialization_mean` 显著 > 0（个体在 A/B 生产上分化）
   - 个体 `specialization_index` 的分布尾部长

3. **Role clustering**：
   - KMeans 或阈值分类能稳定识别 ≥2 个角色簇
   - 角色簇在 production_share_A、wealth、survival 上差异显著

4. **Welfare improvement**：
   - 分工群体 vs. 禁止分工群体的总产出或生存率有正差异
   - Gini 系数变化可以上升或下降（不做预设）

## 5. Main Ablations

| Ablation | 控制变量 | 预期对比 |
|----------|----------|----------|
| `no_trait` | 移除 z_i，policy 只以 obs 为输入 | 验证 trait 是否是分工的充分条件 |
| `no_switch_cost` | switch_cost = 0 | 验证任务刚性是否驱动分化 |
| `no_ga` | 移除 GA 外层，z_i 随机初始化不变 | 验证 selection 压力是否必要 |

## 6. Current Limitations and Future Extensions

**当前未实现：**
- 真正的交易市场（方向三）
- 空间局部撮合（只在全局平均做简单 pairwise exchange）
- 价格内生 / 一般均衡
- cognitive load penalty（使用简单的 switch_cost 代替）
- JAX 加速（当前纯 NumPy）

**后续扩展方向：**
- 空间网络结构 + 局部交易
- 更复杂的 trait → skill 映射（非线性神经网络）
- 多种族演化、生态位竞争
- 引入信息不对称和信誉机制
- 方向三：价格形成与市场结构涌现
