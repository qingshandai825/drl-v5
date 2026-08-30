import numpy as np
import pandas as pd

from src.experiments.counterfactual_action_causality_audit import (
    build_sampling_manifest,
    safety_margin_bin,
)
from src.experiments.counterfactual_action_causality_pipeline import (
    _seed_population_summary,
)


def test_safety_margin_bins_have_frozen_boundaries():
    assert safety_margin_bin(None) == "no bypass"
    assert safety_margin_bin(np.nan) == "no bypass"
    assert safety_margin_bin(-1e-9) == "<0"
    assert safety_margin_bin(0.0) == "0-20ms"
    assert safety_margin_bin(0.019999) == "0-20ms"
    assert safety_margin_bin(0.020) == "20-50ms"
    assert safety_margin_bin(0.050) == "50-100ms"
    assert safety_margin_bin(0.100) == ">100ms"


def test_sampling_manifest_is_stable_and_uses_pre_action_strata():
    census = pd.DataFrame({
        "decision_id": [f"d{i}" for i in range(7)],
        "scenario": ["static"] * 7,
        "arrival_rate_tasks_per_second": [260] * 7,
        "environment_seed": [63001] * 7,
        "ppo_action": ["RESNET_BATCH"] * 7,
        "safety_margin_bin": ["<0"] * 7,
    })
    first = build_sampling_manifest(census)
    second = build_sampling_manifest(census.sample(frac=1, random_state=5))
    selected_first = set(first.loc[first.selected_for_long_horizon, "decision_id"])
    selected_second = set(second.loc[second.selected_for_long_horizon, "decision_id"])
    assert selected_first == selected_second
    assert len(selected_first) == 2
    assert np.allclose(first.sampling_probability, 2 / 7)
    assert np.allclose(first.sampling_weight, 7 / 2)


def test_objective_mismatch_rate_excludes_mixed_failure():
    oracle = pd.DataFrame({
        "environment_seed": [63001, 63001],
        "ppo_action": ["RESNET_BATCH", "RESNET_BATCH"],
        "sampling_weight": [1.0, 1.0],
        "ppo_oracle_correct": [True, False],
        "original_objective_regret": [0.0, 4.0],
        "original_safety_oracle_disagree": [True, True],
        "safe_matches_ppo": [False, False],
        "safe_matches_original_oracle": [False, True],
        "safe_matches_safety_oracle": [True, True],
        "delta_j_batch_vs_fifo": [2.0, -4.0],
        "bypassed_misses_caused": [1, 1],
        "other_misses_prevented": [2, 0],
        "bypassed_misses_prevented": [0, 0],
        "has_avoidable_tail_harm": [True, True],
        "causality_type": ["TYPE_B_OBJECTIVE_TAIL_MISMATCH_CANDIDATE",
                           "TYPE_C_MIXED_FAILURE"],
    })
    row = _seed_population_summary(oracle).iloc[0]
    assert row.credit_candidate_rate == 0.5
    assert row.objective_mismatch_candidate_rate == 0.5
