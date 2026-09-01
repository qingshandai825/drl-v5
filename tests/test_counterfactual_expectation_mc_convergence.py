from __future__ import annotations

import numpy as np

from src.experiments import counterfactual_expectation_mc_convergence as audit


def test_rank_metrics_exact_reverse_and_regret():
    reference = np.arange(9.0)
    exact = audit._rank_metrics(reference, reference)
    reverse = audit._rank_metrics(reference[::-1], reference)
    assert exact["PAIRWISE_CONCORDANCE"] == 1.0
    assert exact["TOP1_AGREEMENT"] == 1.0
    assert exact["NORMALIZED_REGRET"] == 0.0
    assert reverse["PAIRWISE_CONCORDANCE"] == 0.0
    assert reverse["NORMALIZED_REGRET"] == 1.0


def test_clear_pair_definition_uses_reference_uncertainty():
    reference = np.arange(9.0)
    small_se = np.full(9, 0.01)
    large_se = np.full(9, 100.0)
    clear = audit._rank_metrics(reference, reference, small_se)
    tied = audit._rank_metrics(reference, reference, large_se)
    assert clear["CLEAR_PAIR_COUNT"] == 36
    assert clear["CLEAR_PAIRWISE_CONCORDANCE"] == 1.0
    assert tied["CLEAR_PAIR_COUNT"] == 0
    assert np.isnan(tied["CLEAR_PAIRWISE_CONCORDANCE"])


def test_nested_k_plan_only_appends_after_legacy_k8():
    assert audit.K_VALUES == (8, 12, 16, 24, 32)
    assert audit.NEW_OMEGAS == tuple(range(9, 33))
    assert set(range(1, 9)).isdisjoint(audit.NEW_OMEGAS)
