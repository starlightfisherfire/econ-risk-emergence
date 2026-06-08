# Direction 2: Division of Labor — Experiment Plan

## 1. Smoke Test

```bash
python scripts/run_division_smoke.py --config configs/division_of_labor/smoke.yaml
```

- N=8 agents, T=50 steps, 2 GA generations
- Random policy (no PPO training in smoke)
- All metrics computed from rollout
- Output: `runs/division_smoke_TIMESTAMP/`

## 2. Small Experiment

```bash
python scripts/run_division_experiment.py --config configs/division_of_labor/base.yaml
```

- N=16 agents, T=200 steps, 10 GA generations
- Random or scripted policy baseline
- Trait dim=2
- Collect full metrics per generation
- Run with and without trait_ga for comparison

## 3. Main Experiment

```bash
python scripts/run_division_experiment.py --config configs/division_of_labor/base.yaml --ppo
```

- Full PPO inner loop + GA outer loop
- N=32 agents, T=500 steps, 50 GA generations
- Multi-seed (≥3 seeds)
- Full metrics + visualization

## 4. Ablation Matrix

| Experiment | Config | trait | switch_cost | GA | Expected Comparison |
|------------|--------|-------|-------------|-----|---------------------|
| Base | base.yaml | ✓ | ✓ | ✓ | Full system |
| No trait | ablation_no_trait.yaml | ✗ | ✓ | ✓ | trait 必要性 |
| No switch cost | ablation_no_switch_cost.yaml | ✓ | ✗ | ✓ | 任务刚性必要性 |
| No GA | ablation_no_ga.yaml | ✓ | ✓ | ✗ | selection 压力必要性 |

## 5. Expected Outputs

Per run:
- `config.yaml` — snapshot of used config
- `metrics.json` — all specialization, welfare, productivity metrics per generation
- `population_summary.csv` — per-agent traits, skills, behaviors, fitness
- `role_counts.json` — cluster sizes per generation
- `figures/` — trait distribution, specialization over time, Gini, survival

## 6. Interpreting Different Outcomes

### If no division of labor emerges:
- Switch_cost may be too low to create task rigidity
- Tasks may not be complementary enough (e.g., if skill_A and skill_B are perfectly correlated)
- Trait → skill mapping may be too weak (no real advantage to specialize)
- GA selection pressure may be insufficient (population too small, generations too few)
- The fitness function may not penalize generalists enough

### If division of labor emerges but welfare decreases:
- Role polarization may create fragility (e.g., all A-producers die if A becomes unprofitable)
- Coordination costs (simplified as switch_cost) may outweigh gains from specialization
- The specific GA fitness weights (beta, gamma) may drive specialization beyond the optimum
- Specialization ≠ efficiency in all environments

### If division of labor emerges even without traits (no_trait ablation):
- The environment itself (production function structure, survival constraint) may be sufficient to induce behavioral differentiation
- Trait vector may not be necessary for the emergence of roles
- This is still a valid finding: it shows that role differentiation can emerge from environmental structure alone
- Would suggest that traits serve as "amplifiers" rather than "generators" of specialization
