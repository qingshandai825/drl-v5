import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments.counterfactual_action_value_estimator import (
    CounterfactualValueEstimator,
    _node_features,
    grouped_split,
    prediction_state_metrics,
)
from src.experiments.global_ppo_network_delayed_credit_diagnosis import _diagnostic_config
from src.policies.global_batch_aware_ppo import GlobalBatchAwareEncoder, NODE_FEATURE_NAMES


def test_estimator_is_simple_scalar_mlp():
    model = CounterfactualValueEstimator(279)
    output = model(torch.zeros(4, 279))
    assert output.shape == (4,)
    linear = [layer for layer in model.modules() if isinstance(layer, torch.nn.Linear)]
    assert [(layer.in_features, layer.out_features) for layer in linear] == [
        (279, 128), (128, 128), (128, 1)]


def test_reconstructed_observation_has_current_ppo_shape_and_range():
    samples = pd.read_pickle("outputs/stratified_attribution_sample_expansion/stratified_samples.pkl")
    encoder = GlobalBatchAwareEncoder(_diagnostic_config(load_config("configs/base.yaml")))
    features = _node_features(samples.iloc[0], encoder)
    assert features.shape == (9, len(NODE_FEATURE_NAMES))
    assert np.isfinite(features).all()
    assert (features >= 0).all() and (features <= 1).all()


def test_perfect_oracle_prediction_has_perfect_ranking_and_zero_regret():
    objectives = np.arange(9, 0, -1, dtype=float)
    advantages = objectives.mean() - objectives
    frame = pd.DataFrame({
        "state_id": ["s"] * 9, "candidate_action": np.arange(9),
        "replica": [1] * 9, "seed": [1] * 9, "task_type": ["resnet"] * 9,
        "A_oracle": advantages, "oracle_J": objectives, "A_hat": advantages,
        "regime_control": [True] * 9, "regime_high_batch": [False] * 9,
        "regime_high_queue": [False] * 9, "regime_network_tradeoff": [False] * 9,
        "regime_compute_tradeoff": [False] * 9, "regime_high_coupling": [False] * 9,
    })
    row = prediction_state_metrics(frame, "A_hat", "TEST").iloc[0]
    assert row.PAIRWISE_CONCORDANCE == 1.0
    assert row.SPEARMAN_RHO == 1.0
    assert row.TOP1_AGREEMENT == 1.0
    assert row.NORMALIZED_REGRET == 0.0
    assert row.SIGN_ACCURACY == 1.0


def test_grouped_split_keeps_adjacent_components_and_exact_state_counts():
    samples = pd.read_pickle("outputs/stratified_attribution_sample_expansion/stratified_samples.pkl")
    split = grouped_split(samples)
    assert split.split.value_counts().to_dict() == {"train": 360, "validation": 120, "test": 120}
    assert split.groupby("trace_group_id").split.nunique().max() == 1
    assert (split.groupby(["split", "replica"]).size() > 0).all()
