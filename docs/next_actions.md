# Next Actions — Updated 2026-05-21

## Immediate (this week)
- [ ] Run small Direction 2 experiment: `python scripts/run_division_experiment.py --config configs/division_of_labor/base.yaml`
- [ ] Run Direction 1 Experiment 4 (Shock Response): `python scripts/run_shock_response.py`
- [ ] Generate figures from Direction 2 smoke runs

## Short-term (1-2 weeks)
- [ ] Run full Direction 2 ablation matrix (base/no_trait/no_switch_cost/no_ga)
- [ ] Integrate PPO training into Direction 2 inner loop
- [ ] Generate Direction 2 figures: trait evolution, specialization over time, role clustering
- [ ] Write Chapter 4 (Experiments) based on `docs/paper_narrative.md`

## Medium-term (2-4 weeks)
- [ ] Statistical analysis: multi-seed Direction 2 experiments with confidence intervals
- [ ] Write Chapter 1 (Introduction) and Chapter 3 (Model)
- [ ] Complete Chapter 2 (Literature Review)
- [ ] First full draft for advisor review

## Deferred (nice to have)
- [ ] Direction 2 with larger population (N=64+) and more generations (100+)
- [ ] Direction 2 with PPO + GA full training
- [ ] Direction 3: Price formation and market structure emergence
- [ ] JAX acceleration for core step functions
