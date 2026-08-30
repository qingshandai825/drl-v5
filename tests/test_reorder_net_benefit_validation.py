import pandas as pd

from src.experiments.reorder_net_benefit_validation import (
    _mean_ci,
    _paired_long,
)


def test_ten_seed_ci_uses_paired_sample_standard_error():
    values = list(range(10))
    mean, std, ci = _mean_ci(values)
    assert mean == 4.5
    assert std > 0
    assert abs(ci - 2.262 * std / (10 ** 0.5)) < 1e-12


def test_paired_difference_is_reorder_minus_same_seed_fifo():
    rows = []
    for seed, fifo, reorder in [(31001, 1.0, 1.5), (31002, 2.0, 1.75)]:
        for policy, value in (("ba_greedy_fifo", fifo),
                              ("ba_greedy_reorder", reorder)):
            rows.append({
                "scenario": "static", "arrival_rate_tasks_per_second": 260,
                "environment_seed": seed, "policy": policy, "metric_x": value,
            })
    raw, summary = _paired_long(pd.DataFrame(rows), ["metric_x"])
    assert list(raw.sort_values("environment_seed").paired_difference) == [0.5, -0.25]
    assert summary.iloc[0].mean_paired_difference == 0.125
    assert summary.iloc[0].pairs == 2


def test_task_type_key_is_preserved_in_paired_summary():
    rows = []
    for policy, value in (("ba_greedy_fifo", 0.2),
                          ("ba_greedy_reorder", 0.1)):
        rows.append({
            "scenario": "combined", "arrival_rate_tasks_per_second": 280,
            "environment_seed": 31001, "task_type": "bert",
            "policy": policy, "violation_rate": value,
        })
    _, summary = _paired_long(
        pd.DataFrame(rows), ["violation_rate"], extra_keys=("task_type",))
    assert summary.iloc[0].task_type == "bert"
    assert abs(summary.iloc[0].mean_paired_difference + 0.1) < 1e-12
