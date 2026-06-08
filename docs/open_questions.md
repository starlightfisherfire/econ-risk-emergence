# Open Questions

- How to set high-vol and low-vol while preserving mean risk premium? (Use identical μ, vary σ)
- Which PPO implementation? (Stable-Baselines3 vs CleanRL vs custom)
- What is the cleanest CRRA fitting method for two-point returns?
- Should energy be included in all experiments or only main Survival MDP?
- What is the correct death penalty magnitude M? (Too small → ignored; Too large → excessively conservative)
- How many episodes/steps needed for stable PPO convergence?
- Should we use RNN/LSTM policy for partially observable settings?
- How to handle the zero-allocation edge case in CRRA fitting? (Return inf)
