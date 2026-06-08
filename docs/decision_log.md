# Decision Log

| Date | Decision | Rationale |
|------|----------|-----------|
| 2026-05-15 | Survival MDP as main framework | 最小可复现环境，非遍历+吸收态 |
| 2026-05-15 | PPO as RL algorithm | 标准、稳定、广泛使用 |
| 2026-05-15 | CRRA fitting post-hoc only | 不在 reward 中预设效用函数 |
| 2026-05-15 | Single agent only | 避免 MARL 非平稳性 |
| 2026-05-15 | No general equilibrium | Scope control；未来扩展 |
| 2026-05-15 | Kelly two-point return as analytic baseline | 提供理论最优参照 |
| 2026-05-15 | Fixed policy eval before PPO | 先验证环境，再训练 |
