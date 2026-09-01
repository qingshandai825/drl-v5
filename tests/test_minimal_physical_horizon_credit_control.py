import numpy as np
import pandas as pd

from src.experiments.minimal_physical_horizon_credit_control import (
    _metric_values,
    _pairwise_concordance,
    _normalize,
)


def test_pairwise_concordance_rewards_oracle_order():
    assert _pairwise_concordance([3, 2, 1], [3, 2, 1]) == 1.0
    assert _pairwise_concordance([1, 2, 3], [3, 2, 1]) == 0.0


def test_normalization_matches_population_std_semantics():
    normalized, mean, std = _normalize(np.array([1.0, 2.0, 3.0]))
    assert np.isclose(mean, 2.0)
    assert np.isclose(std, np.std([1.0, 2.0, 3.0], ddof=0))
    assert np.isclose(normalized.mean(), 0.0)
    assert np.isclose(normalized.std(ddof=0), 1.0)


def test_false_credit_sign_semantics():
    frame = pd.DataFrame({
        "raw_credit": [1.0, -1.0, 1.0, -1.0],
        "normalized_training_credit": [1.0, -1.0, 1.0, -1.0],
        "oracle_advantage": [1.0, -1.0, -1.0, 1.0],
        "oracle_sign": [1, -1, -1, 1],
        "normalized_chosen_regret": [0.0, 0.0, 1.0, 1.0],
        "credit_boundary_censored": [False] * 4,
    })
    metrics = _metric_values(frame)
    assert metrics["NORMALIZED_CREDIT_SIGN_ACCURACY"] == 0.5
    assert metrics["FALSE_REINFORCEMENT_RATE"] == 0.25
    assert metrics["FALSE_SUPPRESSION_RATE"] == 0.25
