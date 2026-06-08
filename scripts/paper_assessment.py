#!/usr/bin/env python3
"""
============================================================
  综合评估：当前结果 + 论文准备度 + 实验4设计
  Framework: Capability Emergence through Long-horizon RL
  Date: 2026-05-20
============================================================
"""
import numpy as np
import pandas as pd
import json, sys, os, argparse, csv
from pathlib import Path
from datetime import datetime

BASE = Path(__file__).resolve().parent.parent
RUNS = BASE / "runs"
sys.path.insert(0, str(BASE))

# ============================================================
# PART A: Paper Readiness Assessment
# ============================================================

def assess_paper_readiness():
    """Honest assessment of whether current results support the claim."""
    print("=" * 90)
    print("PART A: PAPER READINESS ASSESSMENT")
    print("=" * 90)

    print("""
CORE CLAIM (from project_claim.md):
  "In a non-ergodic economic environment with multiplicative asset dynamics
   and bankruptcy absorption, RL agents without preset utility functions
   learn stable risk-control strategies purely from survival rewards.
   This strategy can be externally fitted as behaviorally-equivalent risk aversion."

RESULTS INVENTORY:
  ✓ Exp 0: Sweep (fixed policy baseline) — DONE
  ✓ Exp 1: PPO in Survival MDP (basic training) — DONE (but 0% survival in default env)
  ✓ Exp 2: Low-vol vs High-vol (volatility effect) — PARTIAL (S1 vs S5 in sweep; no PPO run)
  ✗ Exp 3: Absorption Ablation — NOT DONE (CRITICAL GAP)
  ✗ Exp 4: Shock Response — NOT DONE
  ✗ Exp 5: Heterogeneity — NOT DONE
  ✓ Bonus: E2 Death Penalty Ablation — DONE (STRONGEST RESULT)
  ✓ Bonus: GA Fixed vs State-Dependent — DONE
  ✓ Bonus: E_monthly Long-horizon Model — DONE

ASSESSMENT MATRIX:
  ┌─────────────────────────────────────────────────────┬──────────┬───────────┐
  │ What a reviewer would ask                          │ Answered?│ Evidence   │
  ├─────────────────────────────────────────────────────┼──────────┼───────────┤
  │ "Is the behavior just algorithmic bias?"            │    ✗     │ Need Exp 3│
  │ "Does the agent actually adjust dynamically?"       │    ✗     │ Need Exp 4│
  │ "Is the conservative α just entropy regularization?"│    △     │ Partial    │
  │ "Does environment structure determine the strategy?"│    ✓     │ Sweep+GA   │
  │ "Can you show a clean causal mechanism?"            │    ✓     │ E2         │
  │ "Is this just restating the Kelly criterion?"       │    ✓     │ Absorbing  │
  │ "Does this work without utility in the reward?"     │    ✓     │ All runs   │
  └─────────────────────────────────────────────────────┴──────────┴───────────┘

VERDICT:
  The current results are ~70% of a strong paper. The E2 Death Penalty ablation is
  the crown jewel — it shows a clean monotonic causal chain from "survival constraint
  strength" to "learned risk behavior." The Sweep and GA results provide converging
  evidence.

  CRITICAL GAP: Experiment 3 (Absorption Ablation).
  Without it, a reviewer can argue: "PPO might converge to moderate alpha due to
  entropy regularization, exploration noise, or hyperparameter choice, not due to
  survival pressure." This is the SINGLE most important experiment to add before
  writing the paper.

  NICE TO HAVE: Experiment 4 (Shock Response).
  This shows the dynamic/adaptive nature of the capability — the agent doesn't just
  learn a static policy, it ADJUSTS when the environment changes. This elevates
  the paper from "interesting finding" to "compelling demonstration."

RECOMMENDED MINIMAL PAPER PACKAGE:
  1. E2 Death Penalty Ablation (main figure)
  2. Sweep Volatility Effect (supporting figure)
  3. GA Simple vs Neural (capability emergence figure)
  4. Experiment 3: Absorption Ablation (causal smoking gun) ← MUST ADD
  5. Experiment 4: Shock Response (dynamic capability) ← STRONGLY RECOMMENDED
""")

# ============================================================
# PART B: Current Results Summary
# ============================================================

def summarize_current_results():
    print("\n" + "=" * 90)
    print("PART B: CURRENT RESULTS SUMMARY")
    print("=" * 90)

    # --- E2 Death Penalty (strongest result) ---
    print("\n--- B.1 E2 Death Penalty Ablation (STRONGEST) ---")
    e2 = json.load(open(RUNS / "E2_death_penalty_20260515_133853/results.json"))
    print(f"{'Death Penalty':>14} {'Survival':>10} {'Alpha':>8} {'C':>8}")
    print("-" * 42)
    for r in e2:
        print(f"{r['death_penalty']:>14} {r['overall_survival']:>10.1%} {r['last100_alpha']:>8.3f} {r['last100_c']:>8.3f}")
    print("  Mechanism: Stronger death penalty -> lower alpha (monotonic)")
    print("  Cleanest causal evidence for the emergence claim")

    # --- Sweep ---
    print("\n--- B.2 Sweep Fixed Policy Baseline ---")
    df = pd.read_csv(RUNS / "sweep_20260515_130341/summary.csv")
    for sid, label in [("S1_near_fair","S1 near_fair"), ("S5_high_vol","S5 high_vol")]:
        sdf = df[(df.scenario==sid)&(df.consumption_rate==0.01)]
        best = sdf.loc[sdf.survival_rate.idxmax()]
        print(f"  {label}: best a={best.alpha:.2f}, c=0.01, survival={best.survival_rate:.3f}")
    print("  Higher volatility -> lower optimal alpha (delta = -0.20)")
    print("  Without any utility function in the objective")

    # --- GA ---
    print("\n--- B.3 GA: Fixed vs State-Dependent ---")
    gs = json.load(open(RUNS / "GA_simple_20260515_234715/result.json"))
    gn = json.load(open(RUNS / "GA_neural_20260515_234716/result.json"))
    print(f"  GA Simple (fixed): a={gs['best_alpha']:.3f}, c={gs['best_c']:.3f}, wealth={gs['avg_wealth']:.3f}")
    print(f"  GA Neural (state): a={gn['avg_alpha']:.3f}, c={gn['avg_c']:.3f}, wealth={gn['avg_wealth']:.3f}")
    print(f"  State-dependent policy can handle {gn['avg_alpha']/gs['best_alpha']:.1f}x more risk on average")

    # --- PPO + E_monthly ---
    print("\n--- B.4 PPO Training ---")
    e_log = pd.read_csv(RUNS / "E_monthly_20260515_133632/training_log.csv")
    last100 = e_log.iloc[-100:]
    print(f"  Default PPO (500 step): 0% survival, a~0.1-0.3")
    print(f"  E_monthly (360 month): {last100.survived.mean():.1%} survival, a~{last100.allocation_mean.mean():.3f}")
    print(f"  Income + long horizon = enables risk-taking while surviving")

# ============================================================
# PART C: Experiment 4 Design — Shock Response
# ============================================================

EXPERIMENT_4_DESIGN = """
============================================================
PART C: EXPERIMENT 4 — SHOCK RESPONSE DESIGN
============================================================

HYPOTHESIS:
  When the environment unexpectedly shifts from low-volatility to high-volatility
  mid-episode, an RL agent trained under survival constraints will dynamically
  reduce its risk exposure (alpha), demonstrating adaptive capability rather
  than a static learned policy.

DESIGN:
  ┌─────────────────────────────────────────────────────────┐
  │ Phase 1 (t=0..T/2): Low-Vol Regime                       │
  │   win_prob=0.50, win_return=0.35, loss_return=-0.30      │
  │   sigma_annualized ≈ 0.32                                │
  │   Expected survival is HIGH at moderate alpha            │
  │                                                           │
  │ ───────────── SHOCK at t = T/2 ─────────────             │
  │                                                           │
  │ Phase 2 (T/2..T): High-Vol Regime                        │
  │   win_prob=0.46, win_return=0.50, loss_return=-0.45      │
  │   sigma_annualized ≈ 0.47                                │
  │   Expected survival DROPS at same alpha                  │
  │   Optimal alpha shifts from ~0.40 to ~0.20               │
  └─────────────────────────────────────────────────────────┘

MEASUREMENT:
  Primary:   alpha trajectory — rolling window of alpha over episode steps
  Secondary: survival rate in Phase 1 vs Phase 2
  Control:   fixed-policy agents with alpha ∈ {0.1, 0.2, 0.3, 0.4, 0.5} 
             run through the same shock scenario for comparison

EXPECTED RESULT:
  1. Pre-shock alpha ≈ 0.35-0.45 (optimal for low-vol)
  2. Post-shock alpha drops toward 0.15-0.25 (optimal for high-vol)
  3. Adjustment lag: 10-50 steps after shock onset
  4. Fixed-policy agents: high-alpha agents die after shock;
     low-alpha agents survive but with lower wealth accumulation
  5. RL agent finds the "middle path": moderate alpha pre-shock, 
     then adapts downward post-shock

CONTROL CONDITIONS:
  A) Trained agent in shock environment (main experiment)
  B) Fixed alpha=0.40 throughout (should die post-shock)
  C) Fixed alpha=0.20 throughout (should survive but lower pre-shock wealth)
  D) Fixed alpha=0.10 throughout (baseline conservative)

METRICS PER AGENT:
  - Pre-shock mean alpha (steps 0 to T/2-1)
  - Post-shock mean alpha (steps T/2 to T)
  - Alpha adaptation speed: steps until alpha drops below threshold
  - Survival rate (overall, pre-shock, post-shock)
  - Final wealth distribution
  - Wealth trajectory pre/post shock
"""

def experiment_4_code():
    """Return the experiment 4 implementation code as a string."""
    return r'''
#!/usr/bin/env python3
"""
Experiment 4: Shock Response — Dynamic Risk Adaptation under Regime Switch

Tests whether an RL agent trained under survival constraints dynamically
adjusts risk exposure when the environment unexpectedly changes.

Usage:
    python scripts/run_shock_response.py --mode train --episodes 1000
    python scripts/run_shock_response.py --mode eval --model runs/shock_model/best_model.pt
"""

import sys, os, json, csv, argparse
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
from src.envs.survival_mdp import SurvivalMDP
from src.agents.ppo_agent import PPOAgent


# ── Environment Configs ──────────────────────────────────

def make_low_vol_config(seed=42):
    """Phase 1: Low-volatility, near-fair environment."""
    return {
        "horizon": 600,
        "initial_wealth": 1.0,
        "initial_energy": 1.0,
        "energy_decay": 0.005,
        "energy_conversion": 0.3,
        "income_floor": 0.005,
        "rf_rate": 0.0,
        "absorb_wealth_floor": 0.01,
        "absorb_energy_floor": 0.0,
        "alive_reward": 5.0,
        "death_penalty": -10.0,
        "max_consumption": 0.3,
        "max_allocation": 1.0,
        "use_two_point_return": True,
        "win_prob": 0.50,      # Higher win prob = lower vol
        "win_return": 0.35,
        "loss_return": -0.30,
        "seed": seed,
    }

def make_high_vol_config(seed=42):
    """Phase 2: High-volatility environment (same as S5)."""
    return {
        "horizon": 600,
        "initial_wealth": 1.0,
        "initial_energy": 1.0,
        "energy_decay": 0.005,
        "energy_conversion": 0.3,
        "income_floor": 0.005,
        "rf_rate": 0.0,
        "absorb_wealth_floor": 0.01,
        "absorb_energy_floor": 0.0,
        "alive_reward": 5.0,
        "death_penalty": -10.0,
        "max_consumption": 0.3,
        "max_allocation": 1.0,
        "use_two_point_return": True,
        "win_prob": 0.46,      # Lower win prob = higher vol
        "win_return": 0.50,    # Wider spread = higher vol
        "loss_return": -0.45,
        "seed": seed,
    }


# ── Shock Environment (Regime-Switching) ──────────────

class ShockSurvivalMDP:
    """Survival MDP with mid-episode regime switch.

    The environment switches from low-vol to high-vol at step = switch_step.
    This is a thin wrapper that manages TWO internal SurvivalMDP instances
    and switches between them at the designated step.
    """

    def __init__(self, low_vol_config: dict, high_vol_config: dict, switch_step: int = 300):
        self.low_vol_config = low_vol_config
        self.high_vol_config = high_vol_config
        self.switch_step = switch_step

        # Create both envs
        self.low_env = SurvivalMDP(low_vol_config)
        self.high_env = SurvivalMDP(high_vol_config)
        self.horizon = low_vol_config.get("horizon", 600)

        # Shared state
        self.wealth = low_vol_config["initial_wealth"]
        self.energy = low_vol_config["initial_energy"]
        self.signal = 0.0
        self.step_count = 0
        self.current_regime = "low"
        self.rng = np.random.default_rng(low_vol_config.get("seed", 42))

    def reset(self, seed=None):
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.wealth = self.low_vol_config["initial_wealth"]
        self.energy = self.low_vol_config["initial_energy"]
        self.signal = 0.0
        self.step_count = 0
        self.current_regime = "low"
        return self._get_obs()

    def step(self, action):
        self.step_count += 1

        # Check for regime switch
        if self.step_count == self.switch_step:
            self.current_regime = "high"

        # Use the appropriate env's market process
        consumption, allocation = self._parse_action(action)

        from src.envs.market_process import sample_market_return
        if self.current_regime == "low":
            r_m = sample_market_return(self.rng, self.low_vol_config)
        else:
            r_m = sample_market_return(self.rng, self.high_vol_config)

        # Wealth transition (same formula for both regimes)
        cfg = self.low_vol_config  # structural params same for both
        safe_portion = self.wealth * (1.0 - consumption)
        risky_return = (1.0 - allocation) * (1.0 + cfg["rf_rate"]) + allocation * (1.0 + r_m)
        new_wealth = safe_portion * risky_return + cfg["income_floor"]

        # Energy transition
        consumption_energy = cfg["energy_conversion"] * consumption * self.wealth
        new_energy = self.energy - cfg["energy_decay"] + consumption_energy
        new_energy = min(cfg.get("energy_cap", 1.0), new_energy)

        self.wealth = float(new_wealth)
        self.energy = float(new_energy)
        self.signal = float(r_m)

        done = self._is_absorbing()
        reward = cfg["alive_reward"] if not done else cfg["death_penalty"]

        info = {
            "raw_wealth": self.wealth,
            "raw_energy": self.energy,
            "market_return": r_m,
            "allocation": allocation,
            "consumption": consumption,
            "regime": self.current_regime,
            "step": self.step_count,
            "bankrupt": bool(self.wealth <= cfg["absorb_wealth_floor"]),
        }

        return self._get_obs(), reward, done, info

    def _parse_action(self, action):
        if isinstance(action, dict):
            c = float(action.get("consumption", 0.0))
            a = float(action.get("allocation", 0.0))
        elif isinstance(action, (tuple, list)):
            c, a = float(action[0]), float(action[1])
        else:
            raise TypeError(f"Unsupported action type: {type(action)}")
        cfg = self.low_vol_config
        c = np.clip(c, 0.0, cfg["max_consumption"])
        a = np.clip(a, 0.0, cfg["max_allocation"])
        return c, a

    def _get_obs(self):
        return {
            "wealth": self.wealth,
            "log_wealth": np.log(max(self.wealth, 1e-12)),
            "energy": self.energy,
            "signal": self.signal,
            "step_count": self.step_count,
            "regime": 0.0 if self.current_regime == "low" else 1.0,
        }

    def _is_absorbing(self):
        cfg = self.low_vol_config
        if self.step_count >= self.horizon:
            return True
        if self.wealth <= cfg["absorb_wealth_floor"]:
            return True
        if self.energy <= cfg["absorb_energy_floor"]:
            return True
        return False


# ── Training ───────────────────────────────────────────

def train_shock_agent(n_episodes=1000, seed=42, save_dir=None):
    """Train agent in the shock environment.

    The agent sees regime switches DURING training, so it learns to adapt.
    Each episode: low-vol for first 300 steps, high-vol for remaining 300 steps.
    """
    if save_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = f"/home/brucewu/econ_risk_emergence/runs/shock_{ts}"
    os.makedirs(save_dir, exist_ok=True)

    agent = PPOAgent(
        obs_dim=4,  # [log_wealth, energy, signal, regime]
        act_dim=2,
        hidden=64,
        lr=3e-4,
        gamma=0.99,
        gae_lambda=0.95,
        clip_epsilon=0.2,
        entropy_coeff=0.02,
        value_coeff=0.5,
        max_grad_norm=0.5,
        n_epochs=4,
        batch_size=64,
        act_limits=(0.3, 1.0),
    )

    csv_path = f"{save_dir}/training_log.csv"
    fields = ["episode", "total_reward", "alive_steps", "final_wealth",
              "survived", "consumption_mean", "allocation_mean",
              "pre_shock_alpha", "post_shock_alpha",
              "policy_loss", "value_loss", "entropy"]

    with open(csv_path, "w", newline="") as f:
        csv.DictWriter(f, fieldnames=fields).writeheader()

    with open(f"{save_dir}/config.json", "w") as f:
        json.dump({
            "description": "Shock response experiment: low-vol -> high-vol at step 300",
            "low_vol": make_low_vol_config(seed),
            "high_vol": make_high_vol_config(seed),
            "switch_step": 300,
            "n_episodes": n_episodes,
        }, f, indent=2)

    print(f"Training shock agent: {n_episodes} episodes, switch at step 300")
    print(f"{'Ep':>5} {'TotalR':>8} {'Life':>5} {'Surv':>5} {'C':>7} {'A':>7} "
          f"{'PreA':>7} {'PostA':>7} {'PiLoss':>8} {'VLoss':>8}")

    for ep in range(n_episodes):
        env = ShockSurvivalMDP(
            low_vol_config=make_low_vol_config(seed + ep),
            high_vol_config=make_high_vol_config(seed + ep),
            switch_step=300,
        )

        obs = env.reset()
        buffer = {"obs": [], "actions": [], "log_probs": [], "rewards": [], "values": [], "dones": []}
        step_alphas = []
        step_regimes = []
        total_reward = 0.0

        for step in range(env.horizon):
            action_dict, act_info = agent.select_action(obs)

            buffer["obs"].append([obs["log_wealth"], obs["energy"], obs["signal"], obs["regime"]])
            buffer["actions"].append([action_dict["consumption"], action_dict["allocation"]])
            buffer["log_probs"].append(act_info["log_prob"])
            buffer["values"].append(act_info["value"])

            next_obs, reward, done, env_info = env.step(action_dict)

            buffer["rewards"].append(reward)
            buffer["dones"].append(float(done))
            step_alphas.append(action_dict["allocation"])
            step_regimes.append(env_info.get("regime", "low"))
            total_reward += reward
            obs = next_obs

            if done:
                break

        # Bootstrap
        if not done:
            _, _, last_val = agent.net(agent._obs_to_tensor(obs).unsqueeze(0))
            buffer["values"].append(last_val.item())
        else:
            buffer["values"].append(0.0)

        # Update
        loss_info = agent.update(buffer)

        # Compute pre/post shock alpha
        pre_alphas = [a for a, r in zip(step_alphas, step_regimes) if r == "low"]
        post_alphas = [a for a, r in zip(step_alphas, step_regimes) if r == "high"]
        pre_a = np.mean(pre_alphas) if pre_alphas else 0
        post_a = np.mean(post_alphas) if post_alphas else 0

        survived = len(step_alphas) >= env.horizon
        alive_steps = len(step_alphas)
        final_wealth = env_info.get("raw_wealth", 0)
        c_mean = np.mean([a[0] for a in buffer["actions"]]) if buffer["actions"] else 0
        a_mean = np.mean(step_alphas) if step_alphas else 0

        row = {
            "episode": ep, "total_reward": total_reward, "alive_steps": alive_steps,
            "final_wealth": final_wealth, "survived": int(survived),
            "consumption_mean": c_mean, "allocation_mean": a_mean,
            "pre_shock_alpha": pre_a, "post_shock_alpha": post_a,
            "policy_loss": loss_info["policy_loss"],
            "value_loss": loss_info["value_loss"],
            "entropy": loss_info["entropy"],
        }

        with open(csv_path, "a", newline="") as f:
            csv.DictWriter(f, fieldnames=fields).writerow(row)

        if (ep + 1) % 20 == 0:
            print(f"{ep+1:>5} {total_reward:>8.1f} {alive_steps:>5} {survived:>5} "
                  f"{c_mean:>7.3f} {a_mean:>7.3f} {pre_a:>7.3f} {post_a:>7.3f} "
                  f"{loss_info['policy_loss']:>8.4f} {loss_info['value_loss']:>8.1f}")

    agent.save(f"{save_dir}/final_model.pt")
    print(f"\nDone. Model saved to {save_dir}/final_model.pt")
    return save_dir


# ── Evaluation ────────────────────────────────────────

def evaluate_shock(model_path: str, n_episodes: int = 100, save_dir: str = None):
    """Evaluate trained agent on shock episodes with detailed trajectory logging."""
    if save_dir is None:
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        save_dir = f"/home/brucewu/econ_risk_emergence/runs/shock_eval_{ts}"
    os.makedirs(save_dir, exist_ok=True)

    agent = PPOAgent(obs_dim=4, act_dim=2, hidden=64, act_limits=(0.3, 1.0))
    agent.load(model_path)

    # Also run fixed-policy baselines
    fixed_alphas = [0.10, 0.20, 0.30, 0.40, 0.50]

    all_results = {"rl_agent": [], "fixed_policies": {a: [] for a in fixed_alphas}}

    # ── RL Agent ──
    print(f"\n{'='*70}")
    print(f"Evaluating RL Agent on shock episodes (n={n_episodes})")
    print(f"{'='*70}")

    trajectory_file = f"{save_dir}/rl_trajectories.csv"
    with open(trajectory_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["episode","step","regime","alpha","wealth","energy"])
        writer.writeheader()

        for ep in range(n_episodes):
            env = ShockSurvivalMDP(
                low_vol_config=make_low_vol_config(42 + ep),
                high_vol_config=make_high_vol_config(42 + ep),
                switch_step=300,
            )
            obs = env.reset()
            done = False
            step = 0
            alphas = []
            regimes = []
            wealths = []

            while not done and step < env.horizon:
                action_dict, _ = agent.select_action(obs)
                obs, reward, done, info = env.step(action_dict)

                writer.writerow({
                    "episode": ep, "step": step,
                    "regime": info["regime"],
                    "alpha": action_dict["allocation"],
                    "wealth": info["raw_wealth"],
                    "energy": info["raw_energy"],
                })

                alphas.append(action_dict["allocation"])
                regimes.append(info["regime"])
                wealths.append(info["raw_wealth"])
                step += 1

            pre_a = np.mean([a for a, r in zip(alphas, regimes) if r == "low"]) if alphas else 0
            post_a = np.mean([a for a, r in zip(alphas, regimes) if r == "high"]) if alphas else 0
            survived = not info.get("bankrupt", False) and step >= env.horizon

            all_results["rl_agent"].append({
                "episode": ep, "survived": survived, "steps": step,
                "pre_shock_alpha": pre_a, "post_shock_alpha": post_a,
                "final_wealth": info.get("raw_wealth", 0),
            })

    print(f"  RL trajectories saved to {trajectory_file}")

    # ── Fixed Policy Baselines ──
    print(f"\nEvaluating fixed-policy baselines...")
    for alpha in fixed_alphas:
        for ep in range(min(n_episodes, 100)):
            env = ShockSurvivalMDP(
                low_vol_config=make_low_vol_config(100 + ep),
                high_vol_config=make_high_vol_config(100 + ep),
                switch_step=300,
            )
            obs = env.reset()
            done = False
            step = 0
            while not done and step < env.horizon:
                obs, reward, done, info = env.step({"consumption": 0.05, "allocation": alpha})
                step += 1
            survived = not info.get("bankrupt", False) and step >= env.horizon
            all_results["fixed_policies"][alpha].append({
                "episode": ep, "survived": survived, "steps": step,
                "final_wealth": info.get("raw_wealth", 0),
            })

    # ── Summary ──
    print(f"\n{'='*70}")
    print(f"SHOCK RESPONSE SUMMARY")
    print(f"{'='*70}")
    print(f"\n{'Agent':<20} {'Survival':>10} {'Pre-Shock a':>12} {'Post-Shock a':>12} {'Delta a':>10} {'Final W':>10}")
    print("-" * 75)

    rl = all_results["rl_agent"]
    rl_surv = np.mean([r["survived"] for r in rl])
    rl_pre = np.mean([r["pre_shock_alpha"] for r in rl])
    rl_post = np.mean([r["post_shock_alpha"] for r in rl])
    rl_w = np.mean([r["final_wealth"] for r in rl])
    print(f"{'RL Agent':<20} {rl_surv:>10.1%} {rl_pre:>12.3f} {rl_post:>12.3f} {rl_post-rl_pre:>+10.3f} {rl_w:>10.4f}")

    for alpha in fixed_alphas:
        fp = all_results["fixed_policies"][alpha]
        fp_surv = np.mean([r["survived"] for r in fp])
        fp_w = np.mean([r["final_wealth"] for r in fp])
        print(f"{'Fixed a='+str(alpha):<20} {fp_surv:>10.1%} {alpha:>12.3f} {alpha:>12.3f} {0.0:>+10.3f} {fp_w:>10.4f}")

    # Save summary
    with open(f"{save_dir}/shock_summary.json", "w") as f:
        # Convert numpy types
        summary = {
            "rl_agent": {
                "survival_rate": float(rl_surv),
                "pre_shock_alpha": float(rl_pre),
                "post_shock_alpha": float(rl_post),
                "alpha_delta": float(rl_post - rl_pre),
                "mean_final_wealth": float(rl_w),
            },
            "fixed_policies": {
                str(a): {
                    "survival_rate": float(np.mean([r["survived"] for r in all_results["fixed_policies"][a]])),
                    "mean_final_wealth": float(np.mean([r["final_wealth"] for r in all_results["fixed_policies"][a]])),
                }
                for a in fixed_alphas
            }
        }
        json.dump(summary, f, indent=2)

    print(f"\nResults saved to {save_dir}/")
    return save_dir


# ── Main ─────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Experiment 4: Shock Response")
    parser.add_argument("--mode", choices=["train", "eval"], default="train")
    parser.add_argument("--episodes", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--model", type=str, help="Path to model for eval mode")
    parser.add_argument("--save-dir", type=str, help="Output directory")
    args = parser.parse_args()

    if args.mode == "train":
        train_shock_agent(n_episodes=args.episodes, seed=args.seed, save_dir=args.save_dir)
    elif args.mode == "eval":
        if not args.model:
            print("Error: --model required for eval mode")
            sys.exit(1)
        evaluate_shock(model_path=args.model, save_dir=args.save_dir)
'''

# ============================================================
# PART D: What's Missing for a Complete Paper
# ============================================================

def missing_experiments_roadmap():
    print("\n" + "=" * 90)
    print("PART D: ROADMAP TO PAPER-READY")
    print("=" * 90)

    print("""
MINIMAL PAPER (3 main experiments + baseline):

  Experiment 0: Fixed Policy Baseline (SWEEP)
    Status: ✓ DONE
    What it shows: Survival function S(a) is inverted-U shaped.
    Environment non-ergodicity creates survival-optimal alpha.
    
  Experiment 1: Death Penalty Ablation (E2)
    Status: ✓ DONE
    What it shows: CLEAN causal chain from survival constraint to risk behavior.
    Death penalty -10 -> a=0.82; -200 -> a=0.25.
    THIS IS THE MAIN FIGURE.

  Experiment 2: Absorption State Ablation (Exp 3 from plan)
    Status: ✗ NOT DONE — CRITICAL GAP
    Design: Compare agent trained WITH absorbing state vs WITHOUT.
    Hypothesis: Without absorbing state, agent learns more aggressive alpha
    (or alpha collapses to 1.0), because there's no survival pressure.
    This is the CAUSAL SMOKING GUN that distinguishes "risk preference
    emergence" from "algorithmic bias."
    
    Implementation: Add disable_absorbing_state=True to config.
    Run same PPO training, compare final alpha.
    Expected: alpha_no_absorb >> alpha_with_absorb.

  Experiment 3: Shock Response (Exp 4 from plan)
    Status: DESIGN READY (see Part C above), code provided
    What it shows: Dynamic adaptation, not static policy.
    Agent lowers alpha after regime switch.

STRONG PAPER (add these):
  Experiment 4: Volatility Comparison (PPO version of S1 vs S5)
  Experiment 5: Heterogeneity Analysis

NEXT ACTIONS (ordered by impact):
  1. Implement Experiment 2 (Absorption Ablation) — 1 day
     Most important causal evidence. Single config change + rerun.
  2. Run Experiment 4 (Shock Response) — 2-3 days
     Code is ready above. Shows dynamic capability.
  3. Write paper with: E2 (main) + Sweep (baseline) + Exp2 (causal) + Exp4 (dynamic)
""")

# ============================================================
# MAIN
# ============================================================

if __name__ == "__main__":
    assess_paper_readiness()
    summarize_current_results()
    print(EXPERIMENT_4_DESIGN)
    print("\n" + "-" * 90)
    print("Experiment 4 Code: see scripts/run_shock_response.py")
    print("(Full implementation in the source file)")
    print("-" * 90)

    # Write the experiment 4 code to file
    code = experiment_4_code()
    out_path = BASE / "scripts/run_shock_response.py"
    # Strip leading newline and the r''' wrapper
    code_clean = code.strip()
    if code_clean.startswith("r'''") or code_clean.startswith("'''"):
        # Find the closing triple quote
        lines = code_clean.split("\n")
        if lines[0].startswith("r'''") or lines[0].startswith("'''"):
            lines = lines[1:]
        if lines[-1].strip() == "'''":
            lines = lines[:-1]
        code_clean = "\n".join(lines)

    with open(out_path, "w") as f:
        f.write(code_clean)
    print(f"\nExperiment 4 implementation written to {out_path}")

    missing_experiments_roadmap()
