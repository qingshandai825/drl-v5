from __future__ import annotations

from collections import deque
from copy import deepcopy
from inspect import getsource
from pathlib import Path

import pytest

from src.config import load_config
from src.core.compute_node import ComputeNode
from src.core.network import StepTrace
from src.core.simulator import Simulator
from src.core.task import Task
from src.policies import GreedyPolicy, LeastQueuePolicy, RoundRobinPolicy
from src.policies.base import Policy
from src.workload.trace import WorkloadRecord


class FixedNodePolicy(Policy):
    name = "fixed_node_validation"

    def select_node(self, task, simulator) -> int:
        return 0


@pytest.fixture
def batch_config():
    root = Path(__file__).parents[1]
    config = deepcopy(load_config(root / "configs/base.yaml"))
    config["benchmark_file"] = str(
        root / "tests/fixtures/synthetic_batch_validation.csv")
    config["batch"] = {"enabled": True, "max_batch_size": 4}
    config["experiment"]["warmup_s"] = 0.0
    config["experiment"]["measurement_s"] = 0.20
    for center in config["topology"]["centers"]:
        center["base_network_delay_s"] = 0.0
    return config


def task(task_id: str, task_type: str) -> Task:
    return Task(task_id, task_type, 0.0, 1.0)


def node_with(sequence: list[tuple[str, str]]) -> ComputeNode:
    node = ComputeNode("N1", "C1", "A100", {"resnet", "bert"}, StepTrace(None, 1.0))
    node.queue = deque(task(task_id, task_type) for task_id, task_type in sequence)
    return node


def pop_all(node: ComputeNode) -> list[list[str]]:
    result = []
    while node.queue:
        result.append([item.task_id for item in node.pop_next_execution_unit(4)])
    return result


def run_batch(config, records):
    return Simulator(config, records, FixedNodePolicy()).run(1.0)


def test_01_four_same_type_head_tasks_form_batch4():
    node = node_with([(f"R{i}", "resnet") for i in range(1, 5)])
    assert pop_all(node) == [["R1", "R2", "R3", "R4"]]


def test_02_mixed_four_task_prefix_executes_only_fifo_head():
    node = node_with([("R1", "resnet"), ("R2", "resnet"),
                      ("R3", "resnet"), ("B1", "bert")])
    assert [item.task_id for item in node.pop_next_execution_unit(4)] == ["R1"]
    assert [item.task_id for item in node.queue] == ["R2", "R3", "B1"]


def test_03_three_same_type_tasks_do_not_wait_for_fourth():
    node = node_with([(f"R{i}", "resnet") for i in range(1, 4)])
    assert [item.task_id for item in node.pop_next_execution_unit(4)] == ["R1"]


def test_04_fifo_barrier_then_later_batch():
    node = node_with([("R1", "resnet"), ("B1", "bert"),
                      ("R2", "resnet"), ("R3", "resnet"),
                      ("R4", "resnet"), ("R5", "resnet")])
    assert pop_all(node) == [["R1"], ["B1"], ["R2", "R3", "R4", "R5"]]


def test_05_two_consecutive_type_runs_form_two_fifo_batches():
    node = node_with([(f"R{i}", "resnet") for i in range(1, 5)]
                     + [(f"B{i}", "bert") for i in range(1, 5)])
    assert pop_all(node) == [["R1", "R2", "R3", "R4"],
                             ["B1", "B2", "B3", "B4"]]


def test_06_arrival_during_batch_waits_for_serial_gpu(batch_config):
    records = [WorkloadRecord("B0", 0.0, "bert", 1.0)]
    records += [WorkloadRecord(f"R{i}", 0.001, "resnet", 1.0) for i in range(1, 5)]
    records.append(WorkloadRecord("B1", 0.030, "bert", 1.0))
    result = run_batch(batch_config, records)
    batches = result.batches.sort_values("batch_start_time").reset_index(drop=True)
    assert list(batches.batch_size) == [1, 4, 1]
    assert batches.loc[2, "batch_start_time"] >= batches.loc[1, "batch_finish_time"]


def test_07_batch_members_share_start_and_finish(batch_config):
    records = [WorkloadRecord("B0", 0.0, "bert", 1.0)]
    records += [WorkloadRecord(f"R{i}", 0.001, "resnet", 1.0) for i in range(1, 5)]
    result = run_batch(batch_config, records)
    members = result.tasks[result.tasks.task_id.str.startswith("R")]
    assert members.compute_start_time.nunique() == 1
    assert members.finish_time.nunique() == 1


def test_08_batch_profile_lookup_is_explicit_and_distinct(batch_config):
    simulator = Simulator(batch_config, [])
    single = simulator.base_service_time("resnet", "A100", 1)
    batch = simulator.base_service_time("resnet", "A100", 4)
    assert single == pytest.approx(0.010)
    assert batch == pytest.approx(0.025)
    assert batch > single
    assert batch / 4 < single
    missing = deepcopy(batch_config)
    missing["benchmark_file"] = str(
        Path(__file__).parents[1] / "tests/fixtures/missing_batch4_validation.csv")
    with pytest.raises(ValueError, match="batch_size=4"):
        Simulator(missing, [])


def test_09_fifo_wait_can_still_miss_original_slo(batch_config):
    records = [WorkloadRecord("B0", 0.0, "bert", 1.0),
               WorkloadRecord("R1", 0.001, "resnet", 0.005)]
    result = run_batch(batch_config, records)
    row = result.tasks[result.tasks.task_id == "R1"].iloc[0]
    assert bool(row.slo_missed)
    assert row.e2e_latency > row.slo


def test_10_drain_flushes_sub_batch_fifo_without_waiting(batch_config):
    batch_config["experiment"]["measurement_s"] = 0.010
    records = [WorkloadRecord("B0", 0.0, "bert", 1.0)]
    records += [WorkloadRecord(f"R{i}", 0.001, "resnet", 1.0) for i in range(1, 4)]
    result = run_batch(batch_config, records)
    assert result.summary["drained"]
    assert len(result.tasks) == 4
    assert result.tasks.finish_time.notna().all()
    assert list(result.batches.batch_size) == [1, 1, 1, 1]


def test_11_baseline_node_selection_is_batch_unaware(batch_config):
    no_batch = deepcopy(batch_config)
    no_batch["batch"]["enabled"] = False
    task_under_test = task("T", "resnet")
    for policy_type in (RoundRobinPolicy, LeastQueuePolicy, GreedyPolicy):
        assert "batch" not in getsource(policy_type).lower()
        with_batch_policy = policy_type()
        no_batch_policy = policy_type()
        with_batch_policy.reset()
        no_batch_policy.reset()
        with_batch_choice = with_batch_policy.select_node(
            task_under_test, Simulator(batch_config, []))
        no_batch_choice = no_batch_policy.select_node(
            task_under_test, Simulator(no_batch, []))
        assert with_batch_choice == no_batch_choice


def test_12_fifo_never_reorders_across_different_type_barrier():
    node = node_with([("R1", "resnet"), ("R2", "resnet"),
                      ("R3", "resnet"), ("B1", "bert"),
                      ("R4", "resnet"), ("R5", "resnet"),
                      ("R6", "resnet"), ("R7", "resnet")])
    assert pop_all(node) == [["R1"], ["R2"], ["R3"], ["B1"],
                             ["R4", "R5", "R6", "R7"]]
