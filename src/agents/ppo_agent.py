"""Minimal PPO agent for SurvivalMDP (no gym dependency).

Uses PyTorch for gradient computation.
Observation: [log_wealth, energy, signal]
Action: [consumption, allocation] (continuous, clipped to [0, max])
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torch.optim as optim
    HAS_TORCH = True
except ImportError:
    HAS_TORCH = False


if HAS_TORCH:
    class PolicyValueNet(nn.Module):
        """Shared backbone with separate policy (Gaussian) and value heads."""

        def __init__(self, obs_dim: int = 3, act_dim: int = 2, hidden: int = 64):
            super().__init__()
            self.shared = nn.Sequential(
                nn.Linear(obs_dim, hidden),
                nn.Tanh(),
                nn.Linear(hidden, hidden),
                nn.Tanh(),
            )
            self.policy_mean = nn.Linear(hidden, act_dim)
            self.policy_log_std = nn.Parameter(torch.zeros(act_dim))
            self.value_head = nn.Sequential(
                nn.Linear(hidden, hidden // 2),
                nn.Tanh(),
                nn.Linear(hidden // 2, 1),
            )

        def forward(self, x):
            h = self.shared(x)
            mean = self.policy_mean(h)
            std = torch.exp(self.policy_log_std)
            value = self.value_head(h).squeeze(-1)
            return mean, std, value


class PPOAgent:
    """PPO agent with clipped surrogate objective."""

    def __init__(
        self,
        obs_dim: int = 3,
        act_dim: int = 2,
        hidden: int = 64,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_epsilon: float = 0.2,
        entropy_coeff: float = 0.01,
        value_coeff: float = 0.5,
        max_grad_norm: float = 0.5,
        n_epochs: int = 4,
        batch_size: int = 64,
        act_limits: tuple | None = None,
        device: str = "cpu",
    ):
        if not HAS_TORCH:
            raise ImportError("PyTorch required: pip install torch")

        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_epsilon = clip_epsilon
        self.entropy_coeff = entropy_coeff
        self.value_coeff = value_coeff
        self.max_grad_norm = max_grad_norm
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.act_limits = act_limits  # (consumption_max, allocation_max)
        self.device = torch.device(device)

        self.net = PolicyValueNet(obs_dim, act_dim, hidden).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)

    def _obs_to_tensor(self, obs: dict) -> torch.Tensor:
        """Convert observation dict to tensor."""
        arr = np.array([
            obs["log_wealth"],
            obs["energy"],
            obs["signal"],
        ], dtype=np.float32)
        return torch.from_numpy(arr).to(self.device)

    def select_action(self, obs: dict) -> tuple[dict, dict]:
        """Select action, return (action_dict, info_for_buffer)."""
        x = self._obs_to_tensor(obs).unsqueeze(0)
        with torch.no_grad():
            mean, std, value = self.net(x)

        dist = torch.distributions.Normal(mean, std)
        raw_action = dist.sample()
        log_prob = dist.log_prob(raw_action).sum(dim=-1)

        # Apply sigmoid + scale to get actions in [0, max]
        action = torch.sigmoid(raw_action)

        # Scale to limits
        if self.act_limits is not None:
            c_max, a_max = self.act_limits
            consumption = action[0, 0].item() * c_max
            allocation = action[0, 1].item() * a_max
        else:
            consumption = action[0, 0].item()
            allocation = action[0, 1].item()

        action_dict = {
            "consumption": consumption,
            "allocation": allocation,
        }
        info = {
            "raw_action": raw_action.cpu().numpy(),
            "log_prob": log_prob.item(),
            "value": value.item(),
        }
        return action_dict, info

    def compute_gae(self, rewards, values, dones):
        """Compute Generalized Advantage Estimation."""
        T = len(rewards)
        advantages = np.zeros(T, dtype=np.float32)
        last_gae = 0.0

        for t in reversed(range(T)):
            if t == T - 1:
                next_value = 0.0
            else:
                next_value = values[t + 1]
            next_non_terminal = 1.0 - dones[t]
            delta = rewards[t] + self.gamma * next_value * next_non_terminal - values[t]
            advantages[t] = last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae

        returns = advantages + np.array(values[:T], dtype=np.float32)
        return advantages, returns

    def update(self, buffer: dict) -> dict:
        """Run PPO update on collected trajectory buffer.

        Buffer keys: obs, actions, log_probs, rewards, values, dones
        Returns: loss dict
        """
        obs_arr = np.array(buffer["obs"], dtype=np.float32)
        act_arr = np.array(buffer["actions"], dtype=np.float32)
        old_log_probs = np.array(buffer["log_probs"], dtype=np.float32)
        rewards = buffer["rewards"]
        values = buffer["values"]
        dones = buffer["dones"]

        advantages, returns = self.compute_gae(rewards, values, dones)

        # Normalize advantages
        adv_mean = advantages.mean()
        adv_std = advantages.std() + 1e-8
        advantages = (advantages - adv_mean) / adv_std

        # Convert to tensors
        obs_t = torch.from_numpy(obs_arr).to(self.device)
        act_t = torch.from_numpy(act_arr).to(self.device)
        old_lp_t = torch.from_numpy(old_log_probs).to(self.device)
        adv_t = torch.from_numpy(advantages).to(self.device)
        ret_t = torch.from_numpy(returns).to(self.device)

        total_loss_info = {"policy_loss": 0, "value_loss": 0, "entropy": 0}
        n_samples = len(obs_arr)

        for _ in range(self.n_epochs):
            indices = np.random.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                end = min(start + self.batch_size, n_samples)
                idx = indices[start:end]

                mb_obs = obs_t[idx]
                mb_act = act_t[idx]
                mb_old_lp = old_lp_t[idx]
                mb_adv = adv_t[idx]
                mb_ret = ret_t[idx]

                mean, std, values_pred = self.net(mb_obs)
                dist = torch.distributions.Normal(mean, std)

                # Convert sigmoid-scaled actions back to raw actions for log_prob eval
                # Since we applied sigmoid in select_action, invert it for log_prob
                # Actually, we stored raw_action in buffer, use that directly
                mb_act_raw = torch.from_numpy(
                    np.array([buffer["raw_actions"][i] for i in idx], dtype=np.float32)
                ).to(self.device)

                new_log_probs = dist.log_prob(mb_act_raw).sum(dim=-1)
                entropy = dist.entropy().sum(dim=-1).mean()

                ratio = torch.exp(new_log_probs - mb_old_lp)
                surr1 = ratio * mb_adv
                surr2 = torch.clamp(ratio, 1 - self.clip_epsilon, 1 + self.clip_epsilon) * mb_adv
                policy_loss = -torch.min(surr1, surr2).mean()

                value_loss = nn.functional.mse_loss(values_pred, mb_ret)
                loss = policy_loss + self.value_coeff * value_loss - self.entropy_coeff * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                total_loss_info["policy_loss"] += policy_loss.item()
                total_loss_info["value_loss"] += value_loss.item()
                total_loss_info["entropy"] += entropy.item()

        n_updates = self.n_epochs * max(1, n_samples // self.batch_size)
        for k in total_loss_info:
            total_loss_info[k] /= max(n_updates, 1)

        return total_loss_info

    def save(self, path: str):
        torch.save(self.net.state_dict(), path)

    def load(self, path: str):
        self.net.load_state_dict(torch.load(path, map_location=self.device))
