import pandas as pd

from src.experiments.high_load_batch_opportunity_scan import (
    _diagnostic_regions,
    _representative_rates,
)


def test_rate_is_not_recommended_when_either_scenario_is_unstable():
    regions = pd.DataFrame([
        {"scenario": "static", "arrival_rate_tasks_per_second": 320,
         "diagnostic_region": "REORDER_RELEVANT"},
        {"scenario": "combined", "arrival_rate_tasks_per_second": 320,
         "diagnostic_region": "REORDER_RELEVANT"},
        {"scenario": "static", "arrival_rate_tasks_per_second": 340,
         "diagnostic_region": "REORDER_RELEVANT"},
        {"scenario": "combined", "arrival_rate_tasks_per_second": 340,
         "diagnostic_region": "OVERLOADED_UNSTABLE"},
    ])
    assert _representative_rates(regions) == [320]


def test_large_measurement_growth_and_severe_performance_marks_unstable():
    rows = []
    for rate, queue, p95, cross, cross_count, growth, slope, violation, p99 in [
        (180, 1.2, 2.0, 0.0, 0.0, 0.0, 0.0, 0.01, 0.10),
        (340, 20.0, 43.0, 0.65, 3000.0, 220.0, 14.0, 0.89, 1.10),
    ]:
        rows.append({
            "scenario": "combined", "arrival_rate_tasks_per_second": rate,
            "mean_queue_length_mean": queue, "p95_queue_length_mean": p95,
            "CROSS_BARRIER_OPPORTUNITY_RATE_mean": cross,
            "cross_barrier_batch_available_count_mean": cross_count,
            "type_count_sufficient_rate_mean": cross,
            "queue_growth_slope_mean": slope, "queue_growth_slope_ci95": 35.0,
            "measurement_queue_growth_mean": growth,
            "violation_rate_mean": violation, "p99_e2e_mean": p99,
        })
    result = _diagnostic_regions(pd.DataFrame(rows))
    region = result.loc[
        result.arrival_rate_tasks_per_second == 340, "diagnostic_region"].iloc[0]
    assert region == "OVERLOADED_UNSTABLE"
