import pandas as pd

from src.experiments.high_load_batch_opportunity_scan import (
    QUEUE_BINS,
    _queue_growth,
    _scan_distribution,
)
from src.experiments.reorder_opportunity_audit import queue_length_bin


def test_queue_growth_uses_measurement_start_midpoint_end_and_linear_slope():
    samples = pd.DataFrame({
        "measurement_elapsed_s": [0.0, 5.0, 10.0, 15.0, 20.0],
        "total_waiting_queue_length": [1, 6, 11, 16, 21],
    })
    result = _queue_growth(samples)
    assert result["queue_length_at_measurement_start"] == 1
    assert result["queue_length_at_measurement_midpoint"] == 11
    assert result["queue_length_at_measurement_end"] == 21
    assert result["measurement_queue_growth"] == 20
    assert abs(result["queue_growth_slope"] - 1.0) < 1e-12


def test_scan_distribution_keeps_zero_count_buckets_per_seed():
    decisions = pd.DataFrame({
        "scenario": ["static"] * 3,
        "arrival_rate_tasks_per_second": [220] * 3,
        "environment_seed": [31001] * 3,
        "queue_length": [1, 2, 5],
    })
    result = _scan_distribution(decisions, "queue_length", QUEUE_BINS, queue_length_bin)
    assert list(result.bucket) == list(QUEUE_BINS)
    assert result["count"].sum() == 3
    assert abs(result["ratio"].sum() - 1.0) < 1e-12
    assert result.loc[result.bucket == ">=32", "count"].iloc[0] == 0


def test_empty_growth_trace_is_well_defined():
    result = _queue_growth(pd.DataFrame())
    assert result["queue_sample_count"] == 0
    assert result["measurement_queue_growth"] == 0.0
    assert result["queue_growth_slope"] == 0.0
