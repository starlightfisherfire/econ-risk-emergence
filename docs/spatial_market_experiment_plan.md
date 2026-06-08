# 空间市场实验计划

## 1. 实验阶段

### Phase 1: Smoke Test（当前阶段）
- **规模**: 16 agents, 50 steps, 5x5 world
- **策略**: Scripted local arbitrage（简单规则：向中心移动，位置差异化报价）
- **配置**: `configs/spatial_market/smoke.yaml`
- **目标**: 
  - 验证环境不崩（无 NaN/Inf）
  - 验证交易仅发生在 max_trade_radius 内
  - 验证资金/库存守恒
  - 验证指标可计算
  - 1 分钟内完成

### Phase 2: Small Scale
- **规模**: 64 agents, 200 steps, 10x10 world
- **策略**: Scripted local arbitrage + random baseline
- **配置**: `configs/spatial_market/base.yaml`
- **目标**: 观察基线行为，验证指标的时间序列趋势

### Phase 3: Main Scale
- **规模**: 256-1024 agents, 500-1000 steps
- **策略**: 从方向二加载 trait/role，使用学习型策略（PPO 或 GA+PPO）
- **配置**: 主实验配置
- **目标**: 检验去中心化市场均衡的涌现

### Phase 4: Ablation Matrix
见下方消融矩阵。

## 2. Ablation Matrix

| 消融实验 | 配置 | 检验假设 | 预期结果 |
|----------|------|----------|----------|
| Random agents | `ablation_random_agents.yaml` | 环境稳定性 | 价格方差大，无收敛趋势 |
| Zero friction | `ablation_zero_friction.yaml` | 摩擦对价格离散的影响 | 价格方差收敛更快 |
| High friction | kappa=0.5（待创建） | 摩擦导致市场分割 | 区域价格分割，方差缓慢下降 |
| Global matching oracle | `ablation_global_matching.yaml` | 局部 vs 全局 | 全局撮合下价格方差最低（上界） |
| No mobility | `ablation_no_mobility.yaml` | 空间移动对集聚的作用 | 无集聚形成，但交易网络仍可能稀疏连接 |
| Small observation | R=0.5（待创建） | 观察半径对市场效率的影响 | 匹配率低，交易稀少 |
| Large observation | R=5.0（待创建） | 信息充分时的行为 | 价格趋同更快 |
| Convex cost | cost_mode=convex（待创建） | 成本函数形状的影响 | 远距离交易极度抑制，局部市场更独立 |

## 3. 成功判据

### Smoke Test 成功判据
- [ ] 环境 reset 返回正确 shape
- [ ] step 不产生 NaN/Inf
- [ ] 所有交易距离 <= max_trade_radius
- [ ] 资金+库存总值不增加（守恒检查）
- [ ] 所有指标可计算并返回合理值
- [ ] 所有消融配置可加载

### Small Scale 成功判据
- [ ] Scripted local arbitrage 产生持续交易流
- [ ] 价格方差在 200 步内有下降趋势
- [ ] 生存率 > 50%（200 步后）
- [ ] 交易网络形成非平凡结构（非全连通也非完全无连接）

### Main Scale 成功判据
- [ ] 在合理摩擦参数下，价格方差随时间下降
- [ ] 空间集聚指标显示集聚趋势（如 cluster_count 下降）
- [ ] 交易网络呈现中心化结构
- [ ] Global matching oracle 的价格方差低于 local matching（验证摩擦的作用）
- [ ] No mobility 条件下集聚弱于有移动条件（验证空间移动的作用）

## 4. 失败解释

如果实验没有观察到预期趋势，以下是可能的解释：

### 市场流动性枯竭
- **现象**: 几乎没有交易发生
- **原因**: 
  - ask 太高 / bid 太低（价格预期差距大）
  - 智能体过于分散（observation_radius 太小无法发现对方）
  - 初始库存耗尽后无法补充（生产机制太弱）
- **调试**: 增大 observation_radius、降低 metabolism、增加初始库存

### Friction 太大
- **现象**: 交易量低，价格方差高
- **原因**: 交易成本吃掉大部分贸易收益
- **调试**: 降低 kappa，或切换到 convex cost 模式

### Observation Radius 太小
- **现象**: 匹配率极低，智能体"孤独死亡"
- **原因**: 智能体视野不足以发现交易伙伴
- **调试**: 增大 R，或增加智能体密度（n_agents/world_size²）

### 交易报价策略未学习
- **现象**: 使用 scripted 策略时，bid/ask 价差太大，无法 match
- **原因**: 固定规则不适用于所有配置
- **调试**: 调整 scripted 策略参数，或等待 RL 训练

### 移动成本过高
- **现象**: 智能体不敢移动，空间分布冻结
- **原因**: movement_cost 相对于贸易收益太大
- **调试**: 降低 movement_cost

### 局部市场被初始条件锁死
- **现象**: 价格不收敛，但方差也不上升
- **原因**: 初始位置和库存导致多个不可合并的局部均衡
- **调试**: 增加 mobility、扩展 observation_radius、使用不同 seed

## 5. 实验运行流程

### Smoke Test
```bash
cd /home/brucewu/econ_risk_emergence
python scripts/run_spatial_market_smoke.py --config configs/spatial_market/smoke.yaml
```

### Small Scale Experiment
```bash
python scripts/run_spatial_market_experiment.py --config configs/spatial_market/base.yaml
```

### Ablation Run
```bash
python scripts/run_spatial_market_experiment.py --config configs/spatial_market/ablation_zero_friction.yaml
python scripts/run_spatial_market_experiment.py --config configs/spatial_market/ablation_global_matching.yaml
python scripts/run_spatial_market_experiment.py --config configs/spatial_market/ablation_no_mobility.yaml
python scripts/run_spatial_market_experiment.py --config configs/spatial_market/ablation_random_agents.yaml
```

### Analysis
```bash
python src/analysis/analyze_spatial_market_results.py --run_dir runs/spatial_market_smoke_TIMESTAMP
python scripts/plot_spatial_market_results.py --run_dir runs/spatial_market_smoke_TIMESTAMP
```

## 6. 测试

```bash
# Smoke tests
pytest tests/test_spatial_market_env_smoke.py -v
pytest tests/test_spatial_matching.py -v
pytest tests/test_bargaining.py -v
pytest tests/test_market_metrics.py -v
pytest tests/test_spatial_metrics.py -v

# Compilation check
python -m py_compile src/envs/spatial_market_env.py
python -m py_compile src/markets/spatial_matching.py
python -m py_compile src/markets/bargaining.py
```

## 7. 与方向二的集成计划

1. **当前阶段（Phase 1-2）**: 使用随机 trait 和 scripted policy
2. **Phase 3**: 从方向二的 `population_summary.csv` 加载 trait/role 分布
3. **未来**: 联合训练（方向二生产 trait → 方向三空间市场配置 → 反馈适应度）

## 8. 迭代计划

- **v0.1** (当前): 环境骨架 + 局部撮合 + smoke test
- **v0.2**: 完善生产函数，添加生产/消费 choice
- **v0.3**: 集成 RL 策略（PPO）
- **v0.4**: 联合方向二训练
- **v1.0**: 完整消融矩阵 + 论文结果
