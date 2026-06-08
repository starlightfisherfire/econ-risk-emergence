# 去中心化空间市场设计文档

## 1. 为什么方向三必须剥离全局撮合者

方向一和方向二建立了智能体的生存约束、风险偏好涌现、trait vector 和社会分工机制。但这些实验中的市场要么是全局撮合（所有智能体可以互相交易），要么根本没有市场（纯生产/消费）。方向三的核心研究问题是：

> **在没有瓦尔拉斯拍卖者（Walrasian auctioneer）、没有全局撮合、没有全局价格公告的条件下**，具备生存压力和角色分工的智能体，能否仅通过**局部观察、局部报价、短程交易和空间移动**，自发形成去中心化的市场均衡？

这个问题的意义在于：
1. **现实市场是去中心化的**：没有单一价格，信息不对称，交易有摩擦
2. **瓦尔拉斯拍卖者是一个数学虚构**：它假设存在一个全知全能的中央定价者，但现实中不存在
3. **涌现 vs 设计**：我们关心的是市场结构是否从个体行为**自发涌现**，而非被全局机制**设计**出来
4. **与方向一/二形成完整故事**：方向一研究"为什么交易"，方向二研究"谁来交易什么"，方向三研究"在哪里交易、价格如何形成"

因此，方向三的实验环境必须以**局部匹配**为核心，全局撮合仅作为 oracle baseline 用于比较。

## 2. Local Matching vs Walrasian/Global Matching

### Walrasian Matching（全局拍卖者）
- 假设：所有智能体向一个中央拍卖者提交供需函数
- 拍卖者找到使总供需平衡的均衡价格向量
- 所有交易在同一价格下执行
- 信息是完美的、对称的

### Global Matching（全局撮合，非瓦尔拉斯）
- 所有智能体的 bid/ask 在同一订单簿中
- 撮合按价格优先、时间优先
- 交易者可以跨越任意空间距离
- 没有空间摩擦

### Local Matching（我们的方向三）
- 智能体只能与距离 ≤ `max_trade_radius` 的其他智能体交易
- 没有中央订单簿，没有全局价格发现机制
- 每对交易者之间产生**交易成本**（与距离正相关）
- 价格通过双边议价形成
- 信息是局部的、不对称的

关键区别总结：

| 特性 | Walrasian | Global Matching | Local Matching (Ours) |
|------|-----------|-----------------|----------------------|
| 定价者 | 中央拍卖者 | 订单簿 | 双边议价 |
| 空间 | 无 | 无 | 2D 欧几里得 |
| 交易成本 | 0 | 0 | kappa * d 或 kappa * d² |
| 价格 | 单一 | 单一（最优价） | 分散 |
| 一价定律 | 自动成立 | 近似成立 | 需要被检验 |

## 3. 交易成本如何进入成交条件

### 交易成本函数
```
c_ij = kappa * d_ij          (线性模式)
c_ij = kappa * d_ij^2        (凸模式)
```
其中 `d_ij = ||pos_i - pos_j||` 是两智能体之间的欧几里得距离。

### 成交条件
交易 (buyer i, seller j, good g) 成立当且仅当：
1. `d_ij <= max_trade_radius`（空间可达）
2. `bid_price_i >= ask_price_j + c_ij`（买方出价覆盖卖方要价+交易成本）
3. `buyer_wealth_i >= clearing_price * quantity`（买方有足够资金）
4. `seller_inventory_j >= quantity`（卖方有足够库存）

### 清算价格
```
clearing_price = (bid_price_i + ask_price_j + c_ij) / 2
```
这是对称 Nash 议价解：买卖双方各承担一半的交易成本。

### 经济含义
- **交易成本是"死重损失"**：它被消耗（支付给"市场基础设施"），不归买方也不归卖方
- **空间距离产生价格梯度**：即使买卖双方估值相同，远的交易对出清价更高
- **摩擦越大，套利越困难**，价格离散度越高

## 4. 为什么 Price Variance 只能作为"一价定律 Proxy"

一价定律（Law of One Price, LOP）声称：在无摩擦、无套利限制的有效市场中，同一商品应有单一价格。这是**一般均衡**的推论，不是一个可以直接测量的统计量。

在我们的去中心化空间市场中：
- **Price variance 下降**是 LOP 的必要条件，但不是充分条件
- 即使 variance 很低，仍可能存在系统性区域价格差异（如城市 vs 乡村）
- LOP 需要额外假设：无交易成本、完全信息、自由套利——我们的实验恰恰在违背这些假设
- 因此我们将 price variance 的下行趋势称为 **"weak convergence signal"**（弱收敛信号），而非"一价定律证明"

具体地：
```
Weak convergence signal:
  IF price_variance(t) < threshold 
  AND price_variance(t-10..t) 的标准差 < stability_threshold
  THEN 记录为 "观察到价格趋同趋势"
  
NOT: "一价定律成立"或"一般均衡达到"
```

## 5. 为什么 Spatial Agglomeration 需要单独指标

空间集聚（城市-乡村结构的形成）是去中心化市场的**结构涌现**现象，它不能从价格指标中直接读取。

即使价格方差很低（看起来像 LOP），空间结构可能非常不同：
- **分散均匀**：所有区域价格相同，无集聚
- **单中心集聚**：一个交易枢纽，边缘区域价格略高/低
- **多中心集聚**：多个区域中心，中心间有套利流
- **区域分割**：多个独立市场，区域间无交易

我们需要独立指标：
1. **密度网格（density grid）**：智能体在空间中的分布
2. **聚类数量（cluster count）**：利用最近邻连通性识别集聚区
3. **区域交易份额（top region trade share）**：top-k 区域占据的交易百分比
4. **Moran's I proxy**：空间自相关指标（本阶段用简化版本）
5. **交易网络结构**：度分布、中心化程度、最大连通分量

这些指标共同回答："市场是均匀的还是集聚的？集聚在那里？为什么？"

## 6. 与方向一/二的接口关系

```
方向一（生存约束 + 风险偏好）
  ├── 提供：agent survival dynamics, CRRA 参数
  ├── 提供：reward shaping 经验
  └── 方向三复用：basic_metabolism, energy_decay, bankruptcy_threshold

方向二（trait vector + 角色分工）
  ├── 提供：trait vector z_i, skill profiles
  ├── 提供：population_summary.csv 接口
  └── 方向三复用：load_population_from_division_run() 接口

方向三（空间市场 + 去中心化均衡）
  ├── 新增：2D 位置、局部观察、交易半径
  ├── 新增：交易成本、双边议价
  ├── 新增：空间移动
  └── 独立于方向一/二的核心实现，不修改其文件
```

### Checkpoint/Population Loader 接口
```python
# 方向二 → 方向三
env.load_population_from_division_run("path/to/population_summary.csv")
# 如果文件不存在，返回空列表，smoke 使用随机初始化
# 不阻塞方向三的独立运行
```

## 7. 当前实现的局限性（诚实声明）

1. **无学习型策略**：smoke 使用 scripted local arbitrage，不是 RL 训练出的策略
2. **简单生产模型**：仅衰减库存，无基于 trait/skill 的生产函数
3. **无战略行为**：agent 不进行策略性定价或欺骗，只是报价
4. **小规模**：smoke 用 16 agent / 50 steps，main 用 64 agent / 200 steps
5. **简化指标**：Moran's I 用 proxy，未实现完整空间计量
6. **Torus 边界**：使用周期性边界条件（torus），可能影响集聚测量

这些将在后续迭代中逐步完善。
