from __future__ import annotations

import numpy as np
import torch

from src.config import clone_config, load_config
from src.policies.ppo import ActorCritic
from src.rl.ppo_trainer import PPOTrainer, continuous_time_gae


def test_ppo_action_mask_is_applied_before_sampling():
    model = ActorCritic(4, 3, [8])
    for parameter in model.parameters():
        torch.nn.init.constant_(parameter, 0.0)
    states = torch.zeros((1, 4))
    mask = torch.tensor([[True, False, True]])
    distribution = model.distribution(states, mask)
    assert distribution.probs[0, 1].item() == 0.0
    assert set(distribution.sample((200,)).flatten().tolist()) <= {0, 2}


def test_continuous_time_gae_uses_dt_and_bootstrap():
    rewards = np.asarray([1.0, 2.0])
    values = np.asarray([0.5, 0.25])
    delta_ts = np.asarray([0.1, 0.2])
    advantages, returns, gammas, lambdas = continuous_time_gae(
        rewards, values, next_value=0.75, delta_ts=delta_ts,
        rho=1.0, gae_lambda=0.95, time_unit_s=1.0)
    last_delta = 2.0 + np.exp(-0.2) * 0.75 - 0.25
    first_delta = 1.0 + np.exp(-0.1) * 0.25 - 0.5
    expected_first = first_delta + np.exp(-0.1) * (0.95 ** 0.1) * last_delta
    np.testing.assert_allclose(advantages, [expected_first, last_delta], rtol=1e-6)
    np.testing.assert_allclose(returns, advantages + values, rtol=1e-6)
    assert gammas[0] != gammas[1]
    assert lambdas[0] != lambdas[1]


def test_ppo_rollout_is_truncated_and_bootstrapped_without_drain():
    config = clone_config(load_config("configs/base.yaml"))
    config["ppo"]["rollout_duration_s"] = 0.1
    config["ppo"]["bootstrap_margin_s"] = 0.2
    trainer = PPOTrainer(config, seed=7)
    trainer._initialize()
    rollout = trainer._collect_rollout(144.0, workload_seed=7001)
    assert rollout.truncated is True
    assert rollout.terminated is False
    assert len(rollout.rewards) > 0
    assert np.isfinite(rollout.next_value)
    assert np.all(rollout.delta_ts > 0.0)
    assert rollout.delta_ts.max() != rollout.delta_ts.min()
