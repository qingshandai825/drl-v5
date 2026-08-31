import json

import pandas as pd
import torch

from src.config import load_config
from src.experiments.credit_to_update_alignment_audit import (
    _direction_verdict,
    credit_alignment,
    gradient_audit,
    normalization_audit,
)
from src.policies.global_batch_aware_ppo import GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder


def test_direction_verdict_uses_half_probability_boundary():
    assert _direction_verdict(0.51, 0.70) is True
    assert _direction_verdict(0.20, 0.49) is False
    assert _direction_verdict(0.40, 0.60) == "Inconclusive"


def test_normalization_audit_detects_sign_flip():
    recovered = pd.DataFrame([
        {"state_id": "a", "replica": 1, "seed": 1, "decision_index": 0,
         "task_id": "T0", "rollout_sample_count": 2, "advantage_mean": 2.0,
         "advantage_std": 1.0, "normalization_epsilon": 1e-8,
         "raw_gae_advantage": 1.0, "training_advantage": -1.0},
    ])
    result = normalization_audit(recovered)
    assert bool(result.iloc[0].ADVANTAGE_SIGN_FLIPPED_BY_NORMALIZATION)


def test_credit_alignment_classifies_false_reinforcement_and_suppression():
    oracle = pd.DataFrame([
        {"state_id": "reinforce", "replica": 1, "oracle_centered_advantage": -1.0,
         "objective_tie_tolerance": 1e-9, "ORACLE_INDIFFERENT": False,
         "raw_gae_advantage": 1.0, "training_advantage": 1.0},
        {"state_id": "suppress", "replica": 1, "oracle_centered_advantage": 1.0,
         "objective_tie_tolerance": 1e-9, "ORACLE_INDIFFERENT": False,
         "raw_gae_advantage": -1.0, "training_advantage": -1.0},
    ])
    result = credit_alignment(oracle).set_index("state_id")
    assert result.loc["reinforce", "credit_classification"] == "FALSE_REINFORCEMENT"
    assert result.loc["suppress", "credit_classification"] == "FALSE_SUPPRESSION"


def test_first_pass_policy_gradient_follows_training_credit_without_step():
    config = load_config("configs/base.yaml")
    encoder = GlobalBatchAwareEncoder(config)
    torch.manual_seed(7)
    model = GlobalBatchAwareActorCritic(
        encoder.node_feature_size, encoder.critic_feature_size,
        list(config["ppo"]["hidden_sizes"]))
    nodes = torch.zeros((9, encoder.node_feature_size), dtype=torch.float32)
    mask = torch.ones(9, dtype=torch.bool)
    with torch.no_grad():
        distribution = model.distribution(nodes.unsqueeze(0), mask.unsqueeze(0))
        old_log_prob = float(distribution.log_prob(torch.tensor([0])).item())
    recovered = pd.DataFrame([{
        "state_id": "s", "replica": 1, "seed": 1, "decision_index": 0,
        "task_id": "T0", "chosen_action": 0, "old_log_prob": old_log_prob,
        "training_advantage": 1.0, "node_features": json.dumps(nodes.tolist()),
        "action_mask": json.dumps(mask.tolist()),
    }])
    oracle = pd.DataFrame([{
        "state_id": "s", "oracle_centered_advantage": 1.0,
        "objective_tie_tolerance": 1e-9, "ORACLE_INDIFFERENT": False,
    }])
    before = {name: tensor.detach().clone() for name, tensor in model.state_dict().items()}
    result = gradient_audit(recovered, oracle, {("combined", 1): model}, config).iloc[0]
    assert result.probability_ratio == 1.0
    assert result.ACTUAL_GRADIENT_DIRECTION == 1
    assert result.gradient_follows_training_credit == 1.0
    assert all(torch.equal(before[name], tensor) for name, tensor in model.state_dict().items())
