from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
import pytest

from src.config import load_config
from src.core.network import StepTrace
from src.core.simulator import Simulator
from src.core.task import Task
from src.policies import GreedyPolicy, RoundRobinPolicy
from src.rl.reward import HoldingCostTracker
from src.workload.dynamics import default_compute_trace, default_network_trace, write_rows
from src.workload.trace import WorkloadRecord, file_sha256, generate_workload_trace, write_workload_trace


@pytest.fixture
def config():
    cfg = load_config(Path(__file__).parents[1] / "configs/base.yaml")
    cfg = deepcopy(cfg)
    cfg["experiment"]["warmup_s"] = 0.0
    cfg["experiment"]["measurement_s"] = 2.0
    return cfg


def run(config, records, policy=None, network=None, compute=None):
    return Simulator(config, records, policy or RoundRobinPolicy(), network, compute).run(1.0)


def test_e2e_decomposition_and_idle_queue_wait(config):
    result = run(config, [WorkloadRecord("T0", 0.0, "resnet", 1.0)])
    row = result.tasks.iloc[0]
    assert row.queue_wait == pytest.approx(0.0)
    assert row.e2e_latency == pytest.approx(row.network_delay + row.queue_wait + row.compute_time)


def test_queue_grows_for_multiple_tasks_on_one_node(config):
    for center in config["topology"]["centers"]:
        for node in center["nodes"]:
            node["supported_task_types"] = ["bert"]
    config["topology"]["centers"][0]["nodes"][0]["supported_task_types"] = ["resnet", "bert"]
    records = [WorkloadRecord(f"T{i}", i * 0.0001, "resnet", 1.0) for i in range(5)]
    result = run(config, records, GreedyPolicy(),
                 [{"time": 0, "center_id": c["center_id"], "network_delay_s": 0}
                  for c in config["topology"]["centers"]])
    assert result.nodes.max_queue_depth.max() >= 1


def test_greedy_accounts_for_inflight_committed_work(config):
    sim = Simulator(config, [])
    greedy = GreedyPolicy()
    first = Task("T0", "resnet", 0.0, 1.0)
    second = Task("T1", "resnet", 0.0, 1.0)
    first_node = greedy.select_node(first, sim)
    sim.dispatch(first, first_node)
    assert sim.nodes[first_node].queue_depth == 0
    assert sim.nodes[first_node].in_flight_count == 1
    assert sim.committed_backlog(first_node) == pytest.approx(0.018)
    second_node = greedy.select_node(second, sim)
    assert second_node != first_node


def test_slowdown_multiplies_service_time(config):
    compute = default_compute_trace(config, False)
    compute = [{**row, "slowdown_factor": 1.5} for row in compute]
    result = run(config, [WorkloadRecord("T0", 0.0, "resnet", 1.0)], compute=compute)
    assert result.tasks.iloc[0].compute_time == pytest.approx(0.018 * 1.5)


def test_network_step_trace():
    trace = StepTrace([(0, 0.005), (20, 0.020), (30, 0.005)], 0.005)
    assert trace.value_at(19.9) == pytest.approx(0.005)
    assert trace.value_at(20) == pytest.approx(0.020)
    assert trace.value_at(31) == pytest.approx(0.005)


def test_deadline_miss_happens_once_before_finish(config):
    result = run(config, [WorkloadRecord("T0", 0.0, "resnet", 0.001)])
    assert result.deadline_misses == 1
    assert bool(result.tasks.iloc[0].slo_missed)


def test_holding_cost_known_integral():
    tracker = HoldingCostTracker(10, 0.0)
    tracker.update(0.005, 8)
    tracker.update(0.008)
    assert tracker.cost == pytest.approx(0.074)


def test_action_mask_prevents_invalid_selection(config):
    config["topology"]["centers"][0]["nodes"][0]["supported_task_types"] = ["bert"]
    sim = Simulator(config, [])
    task = __import__("src.core.task", fromlist=["Task"]).Task("T", "resnet", 0, 1)
    assert not sim.valid_node_mask(task)[0]
    with pytest.raises(ValueError):
        sim.dispatch(task, 0)


def test_reproducible_same_seed_trace_and_result(config):
    workload_a = generate_workload_trace(10, 1, {"resnet": 1}, {"resnet": 1}, 7)
    workload_b = generate_workload_trace(10, 1, {"resnet": 1}, {"resnet": 1}, 7)
    a = run(config, workload_a).tasks
    b = run(config, workload_b).tasks
    pd.testing.assert_frame_equal(a, b)


def test_policy_trace_hashes_are_identical(config, tmp_path):
    workload = generate_workload_trace(5, 1, {"resnet": 1}, {"resnet": 1}, 3)
    network = default_network_trace(config)
    compute = default_compute_trace(config)
    hashes = []
    for policy in ("rr", "greedy"):
        folder = tmp_path / policy
        write_workload_trace(workload, folder / "workload.csv")
        write_rows(network, folder / "network.csv")
        write_rows(compute, folder / "compute.csv")
        hashes.append(tuple(file_sha256(folder / name) for name in
                            ("workload.csv", "network.csv", "compute.csv")))
    assert hashes[0] == hashes[1]
