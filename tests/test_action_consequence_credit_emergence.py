import numpy as np
import pandas as pd

from src.experiments.action_consequence_credit_emergence_analysis import (
    _pairwise_concordance, state_metric_rows,
)


def test_pairwise_concordance_uses_larger_return_for_lower_cost():
    objectives = np.array([3.0, 2.0, 1.0])
    returns = np.array([-3.0, -2.0, -1.0])
    assert _pairwise_concordance(returns, objectives, 1e-12) == 1.0


def test_action_centered_sign_semantics_match_oracle():
    rows = []
    for action, (score, objective) in enumerate(((1.0, 1.0), (-1.0, 3.0))):
        rows.append({"scenario": "combined", "state_id": "s", "replica": 1,
            "horizon_kind": "decision", "horizon": "1", "forced_action": action,
            "action_centered_return": score, "oracle_advantage": score,
            "oracle_J": objective, "objective_tie_tolerance": 1e-12,
            "boundary_crossed": False})
    metrics = state_metric_rows(pd.DataFrame(rows)).iloc[0]
    assert metrics.sign_accuracy == 1.0
    assert metrics.pairwise_concordance == 1.0
    assert metrics.normalized_regret == 0.0
