# Current Status

**Date:** 2026-05-21
**Phase:** Full Experimentation — Master Experiment Design Complete

## Direction 1 (Risk Preference Emergence)
- ✅ All experiments through Absorption Ablation complete
- ✅ Shock Response code ready, not yet run

## Direction 2 (Division of Labor)
- ✅ Full code skeleton built and tested (75/75 pytest, 7/7 smoke)
- ✅ Design documents written
- ✅ Configs: base + 3 ablations + smoke

## Master Experiment Framework — NEW
- ✅ Design document: `docs/master_experiment_design.md`
- ✅ Runner script: `scripts/run_master_experiment.py` (5 modules, dry-run tested, M1/M4 validated)
- ✅ Report generator: `scripts/generate_experiment_report.py` (summary + LaTeX tables + figures)
- 🔜 Full execution: pending (code written, not yet run at scale)

## Key Results Summary
1. **D1 E2 Death Penalty**: Clean monotonic chain: dp -10→α=0.82, -200→α=0.25
2. **D1 Absorption Ablation**: WITHOUT absorb → α drifts; WITH absorb → α constrained
3. **D2 Skeleton**: Full codebase ready, 75 tests passing
4. **Master Experiment**: 5-module orchestration framework ready for execution

## Current Blocker
- None. Master experiment code is written and validated. Ready to run.

## Next Best Action
1. Run `python scripts/run_master_experiment.py --all` (≈15 min, CPU only)
2. Run D1 Shock Response separately
3. Fix PPO seed reproducibility for reliable training
