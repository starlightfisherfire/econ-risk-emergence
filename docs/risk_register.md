# Risk Register

| Risk | Probability | Impact | Mitigation |
|------|:--:|:--:|------|
| Multiplicative wealth → numerical explosion | High | High | Use log_wealth in obs; keep raw wealth in info only |
| Absorbing state → sparse reward, unstable PPO | Medium | High | Fixed-policy baseline first; alive/death reward only, no utility shaping |
| Agent collapses to alpha=0 | Medium | Medium | Check living cost, risk premium; verify no-investment isn't trivially viable |
| Overclaiming on risk aversion origin | Medium | High | Use "behavioral equivalent risk aversion" not "true psychological preference" |
| Scope creep (MARL, GE, world model) | High | Medium | Explicit scope boundary in project_claim.md; future work only |
| Sparse reward → zero gradient | Low | Medium | Sufficient env steps; alive=+1 signal with long horizon |
| Mis-specified volatility comparison | Medium | High | Keep mean risk premium identical across low/high vol configs |
