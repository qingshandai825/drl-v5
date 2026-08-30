from __future__ import annotations

from collections import deque
from copy import deepcopy
from pathlib import Path

import pytest

from src.config import load_config
from src.core.queue_control import LocalBatchAction, QueueControlSimulator
from src.core.task import Task
from src.policies.batch_aware_greedy import BatchAwareGreedyFIFO
from src.policies.safe_batch_reorder import SafeBatchReorderHeuristic


@pytest.fixture
def simulator():
    root = Path(__file__).parents[1]
    config = deepcopy(load_config(root / "configs/base.yaml"))
    config["benchmark_file"] = str(root / "tests/fixtures/synthetic_batch_validation.csv")
    config["batch"] = {"enabled": True, "max_batch_size": 4,
                       "queue_control_mode": "batch_reorder"}
    for center in config["topology"]["centers"]:
        center["base_network_delay_s"] = 0.0
    return QueueControlSimulator(config, [], queue_control_mode="batch_reorder")


def queued(task_id, task_type, sequence, slack=1.0, entered=0.0):
    task = Task(task_id, task_type, 0.0, slack)
    task.node_arrival_time = entered
    task.queue_enter_time = entered
    task.original_fifo_sequence_number = sequence
    return task


def test_batch_aware_greedy_benefit_has_profile_time_units(simulator):
    simulator.nodes[0].queue = deque(
        queued(f"R{i}", "resnet", i) for i in range(3))
    task = Task("arrival", "resnet", 0.0, 1.0)
    policy = BatchAwareGreedyFIFO()
    row = policy.candidate_cost(task, simulator, 0)
    assert row["same_type_waiting_count"] == 3
    assert row["same_type_committed_count"] == 3
    assert row["batch_available_after_dispatch"]
    assert row["batch_fill_ratio_after_dispatch"] == 1.0
    assert row["batch_per_task_saving"] == pytest.approx(0.010 - 0.025 / 4)
    assert row["batch_routing_benefit"] == pytest.approx(row["batch_per_task_saving"])
    assert row["cost"] == pytest.approx(row["base_cost"] - row["batch_routing_benefit"])


def test_fifo_mode_denies_batch_aware_router_local_reorder(simulator):
    fifo = QueueControlSimulator(simulator.config, [], queue_control_mode="fifo")
    fifo.nodes[0].queue = deque([
        queued("R1", "resnet", 0), queued("B1", "bert", 1),
        queued("R2", "resnet", 2), queued("R3", "resnet", 3),
        queued("R4", "resnet", 4)])
    assert fifo.local_action_mask(0).tolist() == [True, False, False]
    assert [task.task_id for task in fifo.select_execution_unit(0)] == ["R1"]


def test_safe_heuristic_uses_fifo_when_no_full_type_batch(simulator):
    simulator.nodes[0].queue = deque([
        queued("B1", "bert", 0), queued("R1", "resnet", 1),
        queued("R2", "resnet", 2), queued("R3", "resnet", 3)])
    assert SafeBatchReorderHeuristic().select_action(
        simulator, 0) == LocalBatchAction.FIFO_HEAD


def test_safe_heuristic_blocks_immediate_bypass_deadline_risk(simulator):
    simulator.nodes[0].queue = deque([
        queued("R1", "resnet", 0), queued("B1", "bert", 1, slack=0.010),
        queued("R2", "resnet", 2), queued("R3", "resnet", 3),
        queued("R4", "resnet", 4)])
    heuristic = SafeBatchReorderHeuristic()
    assert heuristic.select_action(simulator, 0) == LocalBatchAction.FIFO_HEAD
    candidate = heuristic.decision_trace[-1]["candidates"][0]
    assert candidate["bypassed_task_ids"] == ["B1"]
    assert candidate["immediate_deadline_risk"]


def test_safe_heuristic_allows_safe_full_batch(simulator):
    simulator.nodes[0].queue = deque([
        queued("R1", "resnet", 0), queued("B1", "bert", 1, slack=1.0),
        queued("R2", "resnet", 2), queued("R3", "resnet", 3),
        queued("R4", "resnet", 4)])
    assert SafeBatchReorderHeuristic().select_action(
        simulator, 0) == LocalBatchAction.RESNET_BATCH


def test_two_safe_batches_choose_larger_compute_saving(simulator):
    simulator.nodes[0].queue = deque([
        item for index in range(4)
        for item in (queued(f"R{index}", "resnet", 2 * index),
                     queued(f"B{index}", "bert", 2 * index + 1))])
    assert SafeBatchReorderHeuristic().select_action(
        simulator, 0) == LocalBatchAction.BERT_BATCH


def test_equal_saving_uses_oldest_wait_then_fixed_type_order(simulator):
    simulator.env.run(until=0.2)
    simulator.nodes[0].queue = deque([
        item for index in range(4)
        for item in (queued(f"R{index}", "resnet", 2 * index, entered=0.1),
                     queued(f"B{index}", "bert", 2 * index + 1, entered=0.0))])
    simulator.base_service_time = lambda task_type, gpu_type, batch_size=1: (
        0.01 if batch_size == 1 else 0.02)
    heuristic = SafeBatchReorderHeuristic()
    assert heuristic.select_action(simulator, 0) == LocalBatchAction.BERT_BATCH
    for task in simulator.nodes[0].queue:
        task.queue_enter_time = 0.0
    assert heuristic.select_action(simulator, 0) == LocalBatchAction.RESNET_BATCH
