import numpy as np

from src.experiments.td_gae_credit_source_isolation import (
    future_td_contributions, one_step_td, transition_class,
)


def test_one_step_td_uses_bootstrap_at_rollout_boundary():
    rewards = np.array([1.0, 2.0]); values = np.array([.5, .7])
    gammas = np.array([.9, .8])
    actual = one_step_td(rewards, values, 1.2, gammas)
    np.testing.assert_allclose(actual, [1.0 + .9 * .7 - .5, 2.0 + .8 * 1.2 - .7])


def test_future_td_contributions_reconstruct_recursive_gae():
    td = np.array([1.0, -2.0, 3.0]); products = np.array([.5, .25, .1])
    contributions = future_td_contributions(td, products, 0)
    np.testing.assert_allclose(contributions, [1.0, -1.0, .375])
    assert np.isclose(contributions.sum(), 1.0 + .5 * (-2.0 + .25 * 3.0))


def test_transition_categories_are_exhaustive():
    assert transition_class(True, True) == "STAYS_CORRECT"
    assert transition_class(True, False) == "CORRECT_TO_WRONG"
    assert transition_class(False, True) == "WRONG_TO_CORRECT"
    assert transition_class(False, False) == "STAYS_WRONG"
    assert transition_class(True, True, True) == "ORACLE_INDIFFERENT"
