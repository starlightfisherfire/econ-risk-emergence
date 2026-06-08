# AI Handoff

## When Starting

1. Read `docs/current_status.md`
2. Read `docs/project_claim.md`
3. Read `docs/math_formulation.md`
4. Read `docs/next_actions.md`
5. Do only the next small action unless user asks otherwise

## Forbidden

- ❌ No long training
- ❌ No background process（nohup / tmux / &）
- ❌ No MARL
- ❌ No endogenous pricing engine
- ❌ No scope expansion beyond single-agent Survival MDP
- ❌ No CRRA/utility in reward function

## Coding Rules

- **Math truth source:** `docs/math_formulation.md`
- **Experiment truth source:** `docs/experiment_plan.md`
- State variable names: `wealth`, `energy`, `signal`
- Action variable names: `consumption`, `allocation` / `alpha`
- Observation for agent: use `log_wealth` not raw `wealth`
- Config loading: use `src/utils/config.py`

## Permissions

Follow `~/research_system/global_agent_rules.md` — two modes only:
- READ_ONLY（只分析/给建议）
- READ_WRITE（修改/创建/删除/运行实验）
