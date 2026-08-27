from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
import numpy as np
import pytest

from src.config import load_config
from src.experiments.formal_v1 import run_formal_v1
from src.experiments.scenarios import build_scenario
from src.metrics.behavior import assignment_behavior


@pytest.fixture
def config():
    cfg = deepcopy(load_config(Path(__file__).parents[1] / "configs/base.yaml"))
    cfg["experiment"]["warmup_s"] = 0.1
    cfg["experiment"]["measurement_s"] = 0.5
    cfg["ddqn"]["hidden_sizes"] = [16]
    cfg["ddqn"]["batch_size"] = 8
    cfg["ddqn"]["replay_capacity"] = 500
    cfg["ddqn"]["target_update_interval"] = 20
    cfg["ddqn"]["learning_frequency"] = 2
    cfg["experiment"]["formal_v1"]["load_ratios"] = [0.6]
    cfg["experiment"]["formal_v1"]["msl_rates"] = [108]
    return cfg


@pytest.mark.parametrize("scenario,network_on,compute_on", [
    ("static", False, False), ("network", True, False),
    ("compute", False, True), ("combined", True, True),
])
def test_scenario_switches_are_independent(config, scenario, network_on, compute_on):
    network, compute, metadata = build_scenario(config, scenario, 4242)
    assert metadata["network_disturbance"] is network_on
    assert metadata["compute_disturbance"] is compute_on
    assert any(float(row["time"]) > 0 for row in network) is network_on
    assert any(float(row["time"]) > 0 for row in compute) is compute_on


def test_assignment_ratios_sum_to_one():
    tasks = pd.DataFrame([
        {"node_id": "N1", "center_id": "C1", "dispatch_time": 1.0},
        {"node_id": "N2", "center_id": "C1", "dispatch_time": 2.0},
        {"node_id": "N3", "center_id": "C2", "dispatch_time": 3.0},
    ])
    nodes = pd.DataFrame([
        {"node_id": "N1", "gpu_type": "A100"}, {"node_id": "N2", "gpu_type": "T4"},
        {"node_id": "N3", "gpu_type": "T4"},
    ])
    result = assignment_behavior(tasks, nodes, "greedy", {"scenario": "static"})
    overall = result[result.phase == "overall"]
    assert all(value == pytest.approx(1.0) for value in overall.groupby("dimension").assignment_ratio.sum())


def test_formal_smoke_records_correct_load_and_report(config, tmp_path):
    summary, msl = run_formal_v1(config, tmp_path, train_episodes=4)
    expected = config["reference_load"]["lambda_ref_rr"] * 0.6
    assert np.allclose(summary.actual_arrival_rate.to_numpy(), expected)
    assert set(summary.scenario) == {"static", "network", "compute", "combined"}
    assert set(summary.policy) == {"round_robin", "least_queue", "greedy", "ddqn"}
    assert (tmp_path / "experiment_report.md").exists()
    assert (tmp_path / "training" / "training_log.csv").exists()
    assert not msl.empty
