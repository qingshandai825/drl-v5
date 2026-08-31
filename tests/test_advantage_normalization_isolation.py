import copy

import numpy as np
import torch

from src.experiments.advantage_normalization_isolation import (
    NORMALIZATION_EPS,
    preprocess_advantages,
    semantics_audit,
)
from src.rl.global_batch_aware_ppo_trainer import GlobalRollout


def _rollout():
    raw = np.asarray([-3.0, -1.0, 2.0, 7.0], np.float32)
    return GlobalRollout(
        node_features=np.zeros((4, 9, 30), np.float32),
        critic_features=np.zeros((4, 277), np.float32),
        masks=np.ones((4, 9), bool), actions=np.asarray([0, 1, 2, 3], np.int64),
        log_probs=np.asarray([-2.0] * 4, np.float32), values=np.zeros(4, np.float32),
        rewards=np.asarray([1.0, 2.0, 3.0, 4.0], np.float32),
        delta_ts=np.asarray([.01, .02, .03, .04], np.float64),
        advantages=raw, returns=np.asarray([1.0, 2.0, 3.0, 4.0], np.float32),
        next_value=0.0, holding_cost=0.0, deadline_misses=0)


def test_current_center_scale_matches_legacy_expression_exactly():
    raw = torch.tensor([-3.0, -1.0, 2.0, 7.0], dtype=torch.float32)
    expected = (raw - raw.mean()) / (raw.std(unbiased=False) + NORMALIZATION_EPS)
    actual = preprocess_advantages(raw, "CURRENT_CENTER_SCALE")
    assert torch.equal(actual, expected)


def test_scale_only_preserves_every_nonzero_raw_sign():
    raw = torch.tensor([-3.0, -1.0, 0.0, 2.0, 7.0], dtype=torch.float32)
    actual = preprocess_advantages(raw, "SCALE_ONLY")
    nonzero = raw != 0
    assert torch.equal(torch.sign(actual[nonzero]), torch.sign(raw[nonzero]))


def test_raw_mode_is_exact_identity():
    raw = torch.tensor([-3.0, -1.0, 0.0, 2.0, 7.0], dtype=torch.float32)
    assert torch.equal(preprocess_advantages(raw, "RAW"), raw)


def test_advantage_modes_do_not_mutate_rollout_training_targets_or_inputs():
    rollout = _rollout()
    before = {name: copy.deepcopy(getattr(rollout, name)) for name in (
        "returns", "rewards", "delta_ts", "critic_features", "node_features",
        "actions", "log_probs")}
    frame, correct = semantics_audit(rollout)
    assert correct
    assert frame.ADVANTAGE_MODE_IMPLEMENTATION_CORRECT.all()
    for name, expected in before.items():
        assert np.array_equal(getattr(rollout, name), expected)
