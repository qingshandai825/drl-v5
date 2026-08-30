import pandas as pd

from src.experiments.reorder_net_benefit_validation import (
    PRIMARY_RATES,
    _evidence_flags,
)


def test_existing_fifo_starvation_is_not_attributed_to_reorder_when_paired_effect_drops():
    cells = [(scenario, rate) for scenario in ("static", "combined")
             for rate in PRIMARY_RATES]
    batch = pd.DataFrame([
        {"scenario": scenario, "arrival_rate_tasks_per_second": rate,
         "metric": "tasks_processed_in_batch_ratio", "mean_paired_difference": 0.01,
         "ci95_lower": 0.001, "ci95_paired_difference": 0.009}
        for scenario, rate in cells
    ])
    performance = pd.DataFrame([
        {"scenario": scenario, "arrival_rate_tasks_per_second": rate,
         "metric": "slo_goodput", "mean_paired_difference": 1.0,
         "ci95_paired_difference": 0.5, "ci95_lower": 0.5}
        for scenario, rate in cells
    ])
    bypass_pairs = pd.DataFrame([
        {"scenario": scenario, "arrival_rate_tasks_per_second": rate,
         "metric": metric, "mean_paired_difference": difference,
         "ci95_lower": difference - 0.1, "ci95_paired_difference": 0.1}
        for scenario, rate in cells
        for metric, difference in (("starvation_count", -10.0), ("max_task_wait", -0.01))
    ])
    task_pairs = pd.DataFrame([
        {"scenario": scenario, "arrival_rate_tasks_per_second": rate,
         "task_type": task_type, "metric": "violation_rate",
         "mean_paired_difference": -0.01, "ci95_lower": -0.02,
         "ci95_paired_difference": 0.01}
        for scenario, rate in cells for task_type in ("resnet", "bert")
    ])
    flags = _evidence_flags(performance, batch, bypass_pairs, task_pairs)
    assert flags["no_additional_starvation"] is True
    assert flags["SAFE_REORDER_BEHAVIOR"] is True
    assert flags["QUEUE_REORDER_NET_BENEFIT"] is True
