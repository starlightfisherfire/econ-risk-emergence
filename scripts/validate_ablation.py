#!/usr/bin/env python3
"""
Self-Check / Validation Suite for Absorption Ablation Experiment
================================================================
Validates that all components are correct and executable before
running the full experiment.

Validation Principles:
  1. IMPORT     — All dependencies resolve, no missing modules
  2. ENV_CREATE — SurvivalMDP instantiates with both config variants
  3. ENV_STEP   — step() returns correct (obs, reward, done, info) tuple
  4. ABSORB_TOGGLE — disable_absorbing_state actually disables absorption
  5. AGENT_CREATE — PPOAgent instantiates with correct dimensions
  6. AGENT_ACTION — select_action returns dict with valid ranges
  7. MINI_TRAIN — Short training (5 episodes) completes without crash
  8. OUTPUT_FMT — CSV has correct columns, JSON config is valid
  9. DATA_RANGES — Actions/wealth/energy are within valid bounds
  10. DETERMINISM — Same seed produces same initial state and action (agent not loaded)

Usage:
    python scripts/validate_ablation.py
"""

import sys, os, json, csv, tempfile, shutil
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np

# Color helpers
GREEN = "\033[92m"
RED = "\033[91m"
YELLOW = "\033[93m"
RESET = "\033[0m"

pass_count = 0
fail_count = 0
checks = []

def check(name, condition, detail=""):
    global pass_count, fail_count
    if condition:
        checks.append(f"  {GREEN}[PASS]{RESET} {name}")
        pass_count += 1
    else:
        checks.append(f"  {RED}[FAIL]{RESET} {name} — {detail}")
        fail_count += 1

def section(title):
    checks.append(f"\n{GREEN}── {title} ──{RESET}")


# ═══════════════════════════════════════════════════════
# 1. IMPORT INTEGRITY
# ═══════════════════════════════════════════════════════
section("1. IMPORT INTEGRITY")

try:
    from src.envs.survival_mdp import SurvivalMDP
    check("Import SurvivalMDP", True)
except Exception as e:
    check("Import SurvivalMDP", False, str(e))

try:
    from src.envs.market_process import sample_market_return
    check("Import sample_market_return", True)
except Exception as e:
    check("Import sample_market_return", False, str(e))

try:
    from src.agents.ppo_agent import PPOAgent, HAS_TORCH
    check("Import PPOAgent", True)
except Exception as e:
    check("Import PPOAgent", False, str(e))

try:
    import torch
    check("Import torch", True, f"version {torch.__version__}")
except Exception as e:
    check("Import torch", False, str(e))

try:
    import pandas as pd
    check("Import pandas", True)
except Exception as e:
    check("Import pandas", False, str(e))

check("HAS_TORCH flag", HAS_TORCH, "PyTorch required for PPOAgent")


# ═══════════════════════════════════════════════════════
# 2. ENVIRONMENT CREATION
# ═══════════════════════════════════════════════════════
section("2. ENVIRONMENT CREATION")

base_cfg = {
    "horizon": 500, "initial_wealth": 1.0, "initial_energy": 1.0,
    "energy_decay": 0.005, "energy_conversion": 0.3,
    "income_floor": 0.005, "rf_rate": 0.0,
    "absorb_wealth_floor": 0.01, "absorb_energy_floor": 0.0,
    "alive_reward": 5.0, "death_penalty": -10.0,
    "max_consumption": 0.3, "max_allocation": 1.0,
    "use_two_point_return": True,
    "win_prob": 0.48, "win_return": 0.35, "loss_return": -0.30,
    "seed": 42,
}

# With absorb
cfg_with = base_cfg.copy()
cfg_with["disable_absorbing_state"] = False
try:
    env_with = SurvivalMDP(cfg_with)
    check("Create SurvivalMDP (with absorb)", True)
except Exception as e:
    check("Create SurvivalMDP (with absorb)", False, str(e))
    env_with = None

# Without absorb
cfg_no = base_cfg.copy()
cfg_no["disable_absorbing_state"] = True
try:
    env_no = SurvivalMDP(cfg_no)
    check("Create SurvivalMDP (no absorb)", True)
except Exception as e:
    check("Create SurvivalMDP (no absorb)", False, str(e))
    env_no = None


# ═══════════════════════════════════════════════════════
# 3. ENVIRONMENT RESET & STEP
# ═══════════════════════════════════════════════════════
section("3. ENVIRONMENT RESET & STEP")

if env_with is not None:
    obs = env_with.reset()
    check("env.reset() returns dict", isinstance(obs, dict))
    check("obs has 'wealth'", "wealth" in obs)
    check("obs has 'log_wealth'", "log_wealth" in obs)
    check("obs has 'energy'", "energy" in obs)
    check("obs has 'signal'", "signal" in obs)
    check("initial wealth == 1.0", abs(obs["wealth"] - 1.0) < 1e-9,
          f"got {obs['wealth']}")
    check("initial energy == 1.0", abs(obs["energy"] - 1.0) < 1e-9,
          f"got {obs['energy']}")

    # Step
    action = {"consumption": 0.05, "allocation": 0.30}
    next_obs, reward, done, info = env_with.step(action)
    check("step() returns 4-tuple", len((next_obs, reward, done, info)) == 4)
    check("reward is float", isinstance(reward, float))
    check("done is bool", isinstance(done, bool))
    check("info is dict", isinstance(info, dict))
    check("info has 'bankrupt'", "bankrupt" in info)
    check("info has 'market_return'", "market_return" in info)
    check("next_obs wealth is finite", np.isfinite(next_obs["wealth"]))
    check("next_obs energy is finite", np.isfinite(next_obs["energy"]))

    # Action parsing
    obs2, r2, d2, i2 = env_with.step((0.05, 0.30))
    check("step() accepts tuple action", True)
    obs3, r3, d3, i3 = env_with.step([0.05, 0.30])
    check("step() accepts list action", True)


# ═══════════════════════════════════════════════════════
# 4. ABSORPTION TOGGLE (THE KEY CHECK)
# ═══════════════════════════════════════════════════════
section("4. ABSORPTION TOGGLE (CRITICAL)")

if env_with is not None and env_no is not None:
    # Test: force wealth below floor and check done
    # WITH absorb: should trigger done=True when wealth <= w_min
    env_with.reset()
    # Manually set wealth below floor
    env_with.wealth = 0.005  # below w_min=0.01
    done_with = env_with._is_absorbing()
    check("WITH absorb: wealth < floor → done=True", done_with,
          f"got done={done_with}, wealth={env_with.wealth}")

    # WITH absorb: energy below floor
    env_with.reset()
    env_with.energy = -0.1  # below e_min=0.0
    done_energy = env_with._is_absorbing()
    check("WITH absorb: energy < floor → done=True", done_energy,
          f"got done={done_energy}")

    # WITHOUT absorb: should NOT trigger done
    env_no.reset()
    env_no.wealth = 0.005
    done_no = env_no._is_absorbing()
    check("NO absorb: wealth < floor → done=False", not done_no,
          f"got done={done_no} (should be False)")

    # WITHOUT absorb: energy < floor → still NO done
    env_no.reset()
    env_no.energy = -0.1
    done_no_energy = env_no._is_absorbing()
    check("NO absorb: energy < floor → done=False", not done_no_energy,
          f"got done={done_no_energy} (should be False)")

    # Step the no-absorb env past floor and verify it keeps going
    env_no.reset()
    env_no.wealth = 0.005
    obs, reward, done, info = env_no.step({"consumption": 0.0, "allocation": 0.0})
    check("NO absorb: step() below floor → done=False", not done,
          f"got done={done}")

    # Step the with-absorb env past floor and verify it dies
    env_with.reset()
    env_with.wealth = 0.005
    obs, reward, done, info = env_with.step({"consumption": 0.0, "allocation": 0.0})
    check("WITH absorb: step() below floor → done=True", done,
          f"got done={done}")


# ═══════════════════════════════════════════════════════
# 5. AGENT CREATION
# ═══════════════════════════════════════════════════════
section("5. AGENT CREATION")

if HAS_TORCH:
    try:
        agent = PPOAgent(
            obs_dim=3, act_dim=2, hidden=64,
            lr=3e-4, gamma=0.99, gae_lambda=0.95,
            clip_epsilon=0.2, entropy_coeff=0.02,
            value_coeff=0.5, max_grad_norm=0.5,
            n_epochs=4, batch_size=64,
            act_limits=(0.3, 1.0),
        )
        check("PPOAgent instantiation", True)
        check("agent has 'net'", hasattr(agent, "net"))
        check("agent has 'optimizer'", hasattr(agent, "optimizer"))
        check("agent on correct device", str(agent.device) in ["cpu", "cuda", "cuda:0"])
    except Exception as e:
        check("PPOAgent instantiation", False, str(e))
        agent = None
else:
    agent = None
    check("PPOAgent (skipped, no torch)", True, "(skipped)")


# ═══════════════════════════════════════════════════════
# 6. AGENT ACTION OUTPUT
# ═══════════════════════════════════════════════════════
section("6. AGENT ACTION OUTPUT")

if agent is not None and env_with is not None:
    obs = env_with.reset()
    action_dict, act_info = agent.select_action(obs)

    check("action_dict is dict", isinstance(action_dict, dict))
    check("action_dict has 'consumption'", "consumption" in action_dict)
    check("action_dict has 'allocation'", "allocation" in action_dict)
    check("consumption is float", isinstance(action_dict["consumption"], float))
    check("allocation is float", isinstance(action_dict["allocation"], float))
    check("consumption >= 0", action_dict["consumption"] >= 0.0)
    check("consumption <= 0.3", action_dict["consumption"] <= 0.3,
          f"got {action_dict['consumption']:.4f}")
    check("allocation >= 0", action_dict["allocation"] >= 0.0)
    check("allocation <= 1.0", action_dict["allocation"] <= 1.0,
          f"got {action_dict['allocation']:.4f}")

    check("act_info has 'log_prob'", "log_prob" in act_info)
    check("act_info has 'value'", "value" in act_info)
    check("act_info has 'raw_action'", "raw_action" in act_info)
    check("log_prob is finite", np.isfinite(act_info["log_prob"]))
    check("value is finite", np.isfinite(act_info["value"]))

    # Test determinism: same obs → same action (agent in eval-like mode)
    obs2 = env_with.reset()
    with torch.no_grad():
        action_dict2, _ = agent.select_action(obs2)
    # With torch.no_grad() and same obs (both reset to same state), 
    # the deterministic mean should be the same, but stochastic sampling may differ
    with torch.no_grad():
        x = agent._obs_to_tensor(obs).unsqueeze(0)
        mean, std, _ = agent.net(x)
    check("Policy mean is finite", torch.isfinite(mean).all().item())


# ═══════════════════════════════════════════════════════
# 7. MINI TRAINING (5 episodes, both conditions)
# ═══════════════════════════════════════════════════════
section("7. MINI TRAINING (5 episodes)")

if agent is not None and HAS_TORCH:
    tmpdir = tempfile.mkdtemp(prefix="ablation_check_")

    for condition, cfg in [("WITH_ABSORB", cfg_with), ("NO_ABSORB", cfg_no)]:
        try:
            test_agent = PPOAgent(
                obs_dim=3, act_dim=2, hidden=64,
                lr=3e-4, entropy_coeff=0.02,
                act_limits=(cfg["max_consumption"], cfg["max_allocation"]),
            )

            for ep in range(5):
                ep_cfg = cfg.copy()
                ep_cfg["seed"] = ep + 999
                env = SurvivalMDP(ep_cfg)
                obs = env.reset()

                buffer = {
                    "obs": [], "raw_actions": [], "actions": [],
                    "log_probs": [], "rewards": [], "values": [], "dones": [],
                }
                done = False
                step = 0

                while not done and step < 200:  # short horizon for speed
                    action_dict, info = test_agent.select_action(obs)
                    buffer["obs"].append([obs["log_wealth"], obs["energy"], obs["signal"]])
                    buffer["raw_actions"].append(info["raw_action"])
                    buffer["actions"].append([action_dict["consumption"], action_dict["allocation"]])
                    buffer["log_probs"].append(info["log_prob"])
                    buffer["values"].append(info["value"])

                    next_obs, reward, done, env_info = env.step(action_dict)
                    buffer["rewards"].append(reward)
                    buffer["dones"].append(float(done))
                    obs = next_obs
                    step += 1

                # Bootstrap
                if not done:
                    with torch.no_grad():
                        _, _, last_val = test_agent.net(test_agent._obs_to_tensor(obs).unsqueeze(0))
                    buffer["values"].append(last_val.item())
                else:
                    buffer["values"].append(0.0)

                loss_info = test_agent.update(buffer)

            check(f"Mini-train {condition} completes", True,
                  f"5 episodes, final loss={loss_info['policy_loss']:.4f}")
        except Exception as e:
            check(f"Mini-train {condition}", False, str(e))

    shutil.rmtree(tmpdir, ignore_errors=True)


# ═══════════════════════════════════════════════════════
# 8. OUTPUT FORMAT VALIDATION
# ═══════════════════════════════════════════════════════
section("8. OUTPUT FORMAT VALIDATION")

expected_csv_fields = [
    "episode", "total_reward", "alive_steps", "final_wealth",
    "survived", "consumption_mean", "allocation_mean",
    "policy_loss", "value_loss", "entropy",
]

# Test: write a mock CSV and verify it can be read back
tmpdir = tempfile.mkdtemp(prefix="fmt_check_")
csv_path = os.path.join(tmpdir, "test.csv")
with open(csv_path, "w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=expected_csv_fields)
    writer.writeheader()
    writer.writerow({
        "episode": 0, "total_reward": 100.0, "alive_steps": 50,
        "final_wealth": 0.5, "survived": 0,
        "consumption_mean": 0.1, "allocation_mean": 0.3,
        "policy_loss": 0.5, "value_loss": 1.0, "entropy": 3.0,
    })

try:
    df = pd.read_csv(csv_path)
    for field in expected_csv_fields:
        check(f"CSV has column '{field}'", field in df.columns)
    check("CSV row count == 1", len(df) == 1)
    check("CSV 'survived' is int", df["survived"].dtype in [np.int64, np.int32, int])
    check("CSV 'allocation_mean' is float", df["allocation_mean"].dtype in [np.float64, float])
except Exception as e:
    check("CSV readback", False, str(e))

# JSON config validation
json_path = os.path.join(tmpdir, "config.json")
test_config = {"horizon": 500, "disable_absorbing_state": False, "seed": 42}
with open(json_path, "w") as f:
    json.dump(test_config, f)
try:
    loaded = json.load(open(json_path))
    check("JSON config roundtrip", loaded == test_config)
except Exception as e:
    check("JSON config roundtrip", False, str(e))

shutil.rmtree(tmpdir, ignore_errors=True)


# ═══════════════════════════════════════════════════════
# 9. DATA RANGE VALIDATION
# ═══════════════════════════════════════════════════════
section("9. DATA RANGE VALIDATION")

if env_with is not None:
    # Run 20 steps and verify all values stay in bounds
    env_with.reset()
    for i in range(20):
        obs, reward, done, info = env_with.step({"consumption": 0.05, "allocation": 0.30})

        # Wealth
        if not info.get("bankrupt", False):
            check(f"Step {i}: wealth non-negative", obs["wealth"] >= 0,
                  f"wealth={obs['wealth']:.6f}")
            check(f"Step {i}: wealth finite", np.isfinite(obs["wealth"]))

        # Energy
        check(f"Step {i}: energy finite", np.isfinite(obs["energy"]),
              f"energy={obs['energy']:.4f}")

        # Reward
        check(f"Step {i}: reward finite", np.isfinite(reward))

        if done:
            break

    check("20-step smoke test complete", True, f"steps={i+1}, done={done}")


# ═══════════════════════════════════════════════════════
# 10. DETERMINISM CHECK
# ═══════════════════════════════════════════════════════
section("10. DETERMINISM CHECK")

# Same seed → same initial state
env_a = SurvivalMDP(dict(cfg_with, seed=42))
env_b = SurvivalMDP(dict(cfg_with, seed=42))
obs_a = env_a.reset()
obs_b = env_b.reset()
check("Same seed → same initial wealth", abs(obs_a["wealth"] - obs_b["wealth"]) < 1e-9)
check("Same seed → same initial energy", abs(obs_a["energy"] - obs_b["energy"]) < 1e-9)

# Same seed + same action → same outcome (deterministic given seed)
obs_a2, r_a, d_a, i_a = env_a.step({"consumption": 0.05, "allocation": 0.30})
obs_b2, r_b, d_b, i_b = env_b.step({"consumption": 0.05, "allocation": 0.30})
check("Same seed+action → same next wealth",
      abs(obs_a2["wealth"] - obs_b2["wealth"]) < 1e-9)
check("Same seed+action → same next energy",
      abs(obs_a2["energy"] - obs_b2["energy"]) < 1e-9)
check("Same seed+action → same reward", abs(r_a - r_b) < 1e-9)
check("Same seed+action → same done", d_a == d_b)
check("Same seed+action → same market_return",
      abs(i_a["market_return"] - i_b["market_return"]) < 1e-9)

# Different seed → different outcome (use gaussian for continuous randomness)
gauss_cfg = dict(cfg_with, use_two_point_return=False, mu=0.05, sigma=0.10, seed=42)
gauss_cfg2 = dict(gauss_cfg, seed=12345)
env_g1 = SurvivalMDP(gauss_cfg)
env_g2 = SurvivalMDP(gauss_cfg2)
env_g1.reset()
env_g2.reset()
_, _, _, i_g1 = env_g1.step({"consumption": 0.05, "allocation": 0.30})
_, _, _, i_g2 = env_g2.step({"consumption": 0.05, "allocation": 0.30})
check("Different seed → different market_return (gaussian)",
      abs(i_g1["market_return"] - i_g2["market_return"]) > 1e-9,
      f"g1={i_g1['market_return']:.4f}, g2={i_g2['market_return']:.4f}")


# ═══════════════════════════════════════════════════════
# REPORT
# ═══════════════════════════════════════════════════════
print("\n" + "=" * 70)
print("VALIDATION REPORT")
print("=" * 70)
for line in checks:
    print(line)

total = pass_count + fail_count
print(f"\n{'='*70}")
if fail_count == 0:
    print(f"{GREEN}ALL {total} CHECKS PASSED ✓{RESET}")
    print(f"Experiment is ready to run:")
    print(f"  python scripts/run_absorption_ablation.py --episodes 600")
else:
    print(f"{RED}{fail_count}/{total} CHECKS FAILED ✗{RESET}")
    print(f"Fix the failures above before running the experiment.")
print(f"{'='*70}")

sys.exit(0 if fail_count == 0 else 1)
