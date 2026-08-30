from __future__ import annotations

from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest

from src.config import load_config
from src.core.queue_control import LocalBatchAction, QueueControlSimulator
from src.core.task import Task
from src.policies.base import Policy
from src.workload.trace import WorkloadRecord


class FixedNodePolicy(Policy):
    name = "fixed_node"

    def select_node(self, task, simulator) -> int:
        return 0


def prefer_resnet(observation, mask):
    return (LocalBatchAction.RESNET_BATCH if mask[LocalBatchAction.RESNET_BATCH]
            else LocalBatchAction.FIFO_HEAD)


@pytest.fixture
def config():
    root = Path(__file__).parents[1]
    cfg = deepcopy(load_config(root / "configs/base.yaml"))
    cfg["benchmark_file"] = str(root / "tests/fixtures/synthetic_batch_validation.csv")
    cfg["batch"] = {"enabled": True, "max_batch_size": 4,
                    "queue_control_mode": "batch_reorder",
                    "starvation_threshold_s": 0.020}
    cfg["experiment"]["warmup_s"] = 0.0
    cfg["experiment"]["measurement_s"] = 0.10
    for center in cfg["topology"]["centers"]:
        center["base_network_delay_s"] = 0.0
    return cfg


def queued(task_id: str, task_type: str, sequence: int, arrival: float = 0.0,
           slo: float = 1.0) -> Task:
    task = Task(task_id, task_type, arrival, slo)
    task.node_arrival_time = arrival
    task.queue_enter_time = arrival
    task.original_fifo_sequence_number = sequence
    return task


def simulator_with(config, sequence, mode="batch_reorder", controller=None):
    sim = QueueControlSimulator(config, [], queue_control_mode=mode,
                                local_controller=controller)
    sim.nodes[0].queue = deque(queued(task_id, task_type, i)
                               for i, (task_id, task_type) in enumerate(sequence))
    return sim


def ids(tasks):
    return [task.task_id for task in tasks]


def test_01_baseline_fifo_barrier(config):
    sim = simulator_with(config, [("R1", "resnet"), ("R2", "resnet"),
                                  ("B1", "bert"), ("R3", "resnet"),
                                  ("R4", "resnet")], mode="fifo")
    assert ids(sim.select_execution_unit(0)) == ["R1"]
    assert ids(sim.nodes[0].queue) == ["R2", "B1", "R3", "R4"]


def test_02_proposed_crosses_barrier_only_for_full_batch(config):
    sim = simulator_with(config, [("R1", "resnet"), ("R2", "resnet"),
                                  ("B1", "bert"), ("R3", "resnet"),
                                  ("R4", "resnet")])
    assert sim.local_action_mask(0).tolist() == [True, True, False]
    assert ids(sim.select_execution_unit(0, LocalBatchAction.RESNET_BATCH)) == [
        "R1", "R2", "R3", "R4"]
    assert ids(sim.nodes[0].queue) == ["B1"]


def test_03_same_type_relative_order_is_preserved(config):
    sim = simulator_with(config, [("R1", "resnet"), ("B1", "bert"),
                                  ("R2", "resnet"), ("B2", "bert"),
                                  ("R3", "resnet"), ("R4", "resnet")])
    assert ids(sim.select_execution_unit(0, "RESNET_BATCH")) == ["R1", "R2", "R3", "R4"]
    assert ids(sim.nodes[0].queue) == ["B1", "B2"]


def test_04_sub_batch_reorder_is_invalid_and_cannot_wait(config):
    sim = simulator_with(config, [("B1", "bert"), ("R1", "resnet"),
                                  ("R2", "resnet"), ("R3", "resnet")])
    assert sim.local_action_mask(0).tolist() == [True, False, False]
    with pytest.raises(ValueError, match="Invalid local action"):
        sim.select_execution_unit(0, LocalBatchAction.RESNET_BATCH)
    assert ids(sim.select_execution_unit(0, LocalBatchAction.FIFO_HEAD)) == ["B1"]


def test_05_both_types_have_independent_valid_actions(config):
    sequence = [("R1", "resnet"), ("B1", "bert"), ("R2", "resnet"),
                ("B2", "bert"), ("R3", "resnet"), ("B3", "bert"),
                ("R4", "resnet"), ("B4", "bert")]
    sim = simulator_with(config, sequence)
    assert sim.local_action_mask(0).tolist() == [True, True, True]
    for action, expected in ((LocalBatchAction.FIFO_HEAD, ["R1"]),
                             (LocalBatchAction.RESNET_BATCH, ["R1", "R2", "R3", "R4"]),
                             (LocalBatchAction.BERT_BATCH, ["B1", "B2", "B3", "B4"])):
        candidate = simulator_with(config, sequence)
        assert ids(candidate.select_execution_unit(0, action)) == expected


def test_06_fifo_head_is_always_valid_when_idle_queue_nonempty(config):
    for sequence in [(("B1", "bert"),), tuple((f"R{i}", "resnet") for i in range(4))]:
        sim = simulator_with(config, list(sequence))
        assert bool(sim.local_action_mask(0)[LocalBatchAction.FIFO_HEAD])


def test_07_current_batch_cannot_be_preempted(config):
    sim = simulator_with(config, [(f"R{i}", "resnet") for i in range(1, 5)])
    sim.nodes[0].current_batch = [queued("ACTIVE", "bert", -1)]
    before = ids(sim.nodes[0].queue)
    assert sim.local_action_mask(0).tolist() == [False, False, False]
    assert sim.select_execution_unit(0, LocalBatchAction.RESNET_BATCH) == []
    assert ids(sim.nodes[0].queue) == before


def test_08_fifo_baseline_cannot_invoke_reorder(config):
    called = False

    def malicious(observation, mask):
        nonlocal called
        called = True
        return LocalBatchAction.RESNET_BATCH

    sim = simulator_with(config, [("R1", "resnet"), ("B1", "bert"),
                                  ("R2", "resnet"), ("R3", "resnet"),
                                  ("R4", "resnet")], mode="fifo", controller=malicious)
    assert sim.local_action_mask(0).tolist() == [True, False, False]
    assert ids(sim.select_execution_unit(0)) == ["R1"]
    assert not called


def test_09_reorder_preserves_slo_age_and_records_bypass(config):
    records = [WorkloadRecord("B0", 0.000, "bert", 1.0),
               WorkloadRecord("B1", 0.001, "bert", 0.005)]
    records += [WorkloadRecord(f"R{i}", 0.001, "resnet", 1.0) for i in range(1, 5)]
    sim = QueueControlSimulator(config, records, FixedNodePolicy(),
                                queue_control_mode="batch_reorder",
                                local_controller=prefer_resnet)
    result = sim.run(1.0)
    b1 = result.tasks[result.tasks.task_id == "B1"].iloc[0]
    assert bool(b1.slo_missed)
    assert b1.bypassed_count == 1
    assert b1.total_bypassed_wait > 0
    assert b1.queue_enter_time == pytest.approx(0.001)


def test_10_drain_completes_all_reordered_and_fifo_tail_tasks(config):
    config["experiment"]["measurement_s"] = 0.010
    records = [WorkloadRecord("B0", 0.0, "bert", 1.0)]
    records += [WorkloadRecord(task_id, 0.001, task_type, 1.0) for task_id, task_type in
                [("R1", "resnet"), ("B1", "bert"), ("R2", "resnet"),
                 ("R3", "resnet"), ("R4", "resnet")]]
    result = QueueControlSimulator(
        config, records, FixedNodePolicy(), queue_control_mode="batch_reorder",
        local_controller=prefer_resnet).run(1.0)
    assert result.summary["drained"]
    assert result.tasks.finish_time.notna().all()
    assert len(result.tasks) == len(records)


def test_11_no_arbitrary_single_task_priority_action(config):
    sim = simulator_with(config, [("B1", "bert"), ("R1", "resnet"), ("B2", "bert")])
    assert list(LocalBatchAction) == [LocalBatchAction.FIFO_HEAD,
                                      LocalBatchAction.RESNET_BATCH,
                                      LocalBatchAction.BERT_BATCH]
    assert sim.local_action_mask(0).tolist() == [True, False, False]


def test_12_fifo_mode_is_backward_compatible(config):
    sequence = [("R1", "resnet"), ("B1", "bert"), ("R2", "resnet"),
                ("R3", "resnet"), ("R4", "resnet"), ("R5", "resnet")]
    sim = simulator_with(config, sequence, mode="fifo")
    units = []
    while sim.nodes[0].queue:
        units.append(ids(sim.select_execution_unit(0)))
    assert units == [["R1"], ["B1"], ["R2", "R3", "R4", "R5"]]


def test_local_observation_values_and_global_visibility(config):
    sim = simulator_with(config, [("B1", "bert"), ("R1", "resnet"),
                                  ("R2", "resnet"), ("R3", "resnet"),
                                  ("R4", "resnet")])
    sim.env.run(until=0.25)
    local = sim.local_observation(0)
    assert local["waiting_resnet_count"] == 4
    assert local["waiting_bert_count"] == 1
    assert local["oldest_resnet_wait"] == pytest.approx(0.25)
    assert local["fifo_head_type"] == "bert"
    assert local["fifo_head_wait"] == pytest.approx(0.25)
    assert local["resnet_batch_available"]
