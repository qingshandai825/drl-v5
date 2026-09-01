import numpy as np

from src.experiments.minimal_task_linked_credit_attribution_audit import (
    _node_window_metrics,
    _pairwise,
)


def test_pairwise_follows_lower_objective():
    assert _pairwise([3, 2, 1], [1, 2, 3], 1e-12) == 1.0
    assert _pairwise([1, 2, 3], [1, 2, 3], 1e-12) == 0.0


def test_node_window_integrals_historical_and_future_work():
    branch = {
        "tasks": [
            {"node_id": "N1", "arrival_time": 0.0, "node_arrival_time": 0.1,
             "compute_start_time": 0.5, "finish_time": 1.0,
             "deadline_time": 0.7, "deadline_miss": True, "batch_size": 1},
            {"node_id": "N1", "arrival_time": 0.6, "node_arrival_time": 0.7,
             "compute_start_time": 0.8, "finish_time": 0.9,
             "deadline_time": 1.1, "deadline_miss": False, "batch_size": 4},
        ],
        "batches": [
            {"node_id": "N1", "batch_size": 4, "start": 0.8, "finish": 0.9,
             "measurement_task_count": 1},
        ],
    }
    metrics = _node_window_metrics(branch, "N1", 0.4, 0.9, alpha=2.0, beta=3.0)
    assert np.isclose(metrics["holding_cost"], 0.8)
    assert metrics["deadline_misses"] == 1
    assert np.isclose(metrics["queue_area"], 0.2)
    assert np.isclose(metrics["gpu_busy_time"], 0.1)
    assert metrics["batch4_tasks"] == 1
    assert np.isclose(metrics["objective_cost"], 4.6)
