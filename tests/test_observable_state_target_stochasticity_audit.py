from __future__ import annotations

import numpy as np
import pandas as pd

from src.experiments import observable_state_target_stochasticity_audit as audit


def test_select_states_is_fixed_and_balanced():
    rows = []
    for replica in (1, 2, 3):
        for index in range(40):
            rows.append({"state_id": f"r{replica}-{index}", "replica": replica,
                "seed": 80000 + replica, "decision_index": index, "task_id": f"T{index:07d}",
                "task_type": "resnet" if index % 2 else "bert",
                **{flag: bool((index + offset) % 3) for offset, flag in enumerate(audit.REGIMES.values())}})
    source = pd.DataFrame(rows)
    first = audit.select_states(source)
    second = audit.select_states(source)
    assert first.state_id.tolist() == second.state_id.tolist()
    assert first.groupby("replica").size().to_dict() == {1: 30, 2: 30, 3: 30}


def test_ranking_agreement_exact_reverse_and_equal():
    values = np.arange(9.0)
    assert audit._rank_agreement(values, values) == 1.0
    assert audit._rank_agreement(values, values[::-1]) == 0.0


def test_splice_keeps_prefix_and_changes_only_strict_future():
    base = [{"time": 0.0, "id": "x", "value": 1.0},
            {"time": 2.0, "id": "x", "value": 2.0},
            {"time": 6.0, "id": "x", "value": 1.0}]
    alternate = [{"time": 0.0, "id": "x", "value": 1.0},
                 {"time": 2.0, "id": "x", "value": 3.0},
                 {"time": 6.0, "id": "x", "value": 1.0}]
    result = audit._splice_rows(base, alternate, 2.0)
    assert result[:2] == base[:2]
    assert result[2:] == alternate[2:]


def test_target_analysis_recovers_expected_values(tmp_path):
    states = pd.DataFrame([{"state_id": "s", "replica": 1, "seed": 1,
        "decision_index": 1, "task_id": "T0000001", "task_type": "resnet",
        **{flag: True for flag in audit.REGIMES.values()}}])
    probabilities = str([1 / 9] * 9)
    rows = []
    for omega in range(1, audit.K_REALIZATIONS + 1):
        for action in range(9):
            rows.append({"state_id": "s", "omega": omega, "forced_action": action,
                         "objective_j": action + omega, "probabilities": probabilities})
    expected, variance, stability, convergence = audit.analyze_targets(
        pd.DataFrame(rows), states, tmp_path)
    assert np.allclose(expected.sort_values("forced_action").J_mean, np.arange(9) + 4.5)
    assert variance.ACTION_SIGNAL_VARIANCE.iloc[0] > 0
    assert stability.PAIRWISE_FLIP_RATE.iloc[0] == 0
    assert convergence.K_used.tolist() == list(audit.CONVERGENCE_K)
