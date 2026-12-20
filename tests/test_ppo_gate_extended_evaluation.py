import numpy as np
import pandas as pd
import pytest

from src.experiments import ppo_gate_extended_evaluation as ev


@pytest.fixture
def episodes():
    # Reuse the historical rows as a zero-training-effect fixture.
    data = pd.read_csv(ev.cmp.OUTPUT / "final/episode_summary.csv")
    sample = data[data.algorithm.isin(["PPO", "PPO-Gate", "RR"])].copy()
    sample["horizon"] = np.where(sample.algorithm == "RR", 0, 144)
    return sample


def test_paired_grid_and_shared_rr(episodes):
    raw = ev.matched_data(episodes)
    assert len(raw) == 640
    assert len(raw.query("algorithm == 'RR'")) == 40
    cells = ev.paired(raw)
    zero = cells.query("method == 'PPO-144' and baseline == 'PPO-72'")
    assert len(zero) == len(ev.cmp.METRICS) * 4
    assert (zero[["difference", "lower95", "upper95"]] == 0).all().all()
    delta = cells.query("rate == 300 and method == 'PPO-Gate-144' and baseline == 'RR' "
                        "and metric == 'slo_goodput'")
    assert delta.difference.item() == pytest.approx(252.17833333333334 - 118.865)


def test_reject_mismatches(episodes):
    with pytest.raises(ValueError, match="Incomplete"):
        ev.matched_data(episodes.iloc[1:])
    with pytest.raises(ValueError, match="Unpaired"):
        ev.matched_data(pd.concat([episodes, episodes.iloc[:1]]))
    episodes.loc[episodes.index[0], "trace_hash"] = "different"
    with pytest.raises(ValueError, match="Unpaired"):
        ev.matched_data(episodes)


def test_reject_changed_rr(episodes):
    episodes.loc[episodes.algorithm == "RR", "slo_goodput"] += 0.1
    with pytest.raises(AssertionError):
        ev.matched_data(episodes)
