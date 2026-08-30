from collections import deque

from src.config import clone_config, load_config
from src.core.batch_observation import batch_aware_observation
from src.core.compute_node import ComputeNode
from src.core.network import StepTrace
from src.core.simulator import Simulator
from src.core.task import Task
from src.workload.trace import WorkloadRecord


def _task(task_id: str, task_type: str) -> Task:
    return Task(task_id, task_type, 0.0, 0.2, True)


def test_tail_run_uses_delivered_fifo_suffix_only():
    node = ComputeNode("N", "C", "A100", {"resnet", "bert"}, StepTrace(None, 1.0))
    node.queue = deque([_task("b", "bert"), _task("r1", "resnet"), _task("r2", "resnet")])
    assert node.tail_same_type_run_length("resnet") == 2
    assert node.tail_same_type_run_length("bert") == 0


def test_inflight_is_visible_but_not_inserted_into_fifo():
    config = clone_config(load_config("configs/base.yaml"))
    config["batch"]["enabled"] = True
    config["experiment"]["warmup_s"] = 0.0
    config["experiment"]["measurement_s"] = 1.0
    workload = [WorkloadRecord("t0", 0.0, "resnet", 0.2),
                WorkloadRecord("t1", 0.001, "resnet", 0.2)]
    sim = Simulator(config, workload, None)
    sim.start()
    first = sim.env.run(until=sim.arrival_store.get())
    sim.dispatch(first, 0)
    second = sim.env.run(until=sim.arrival_store.get())
    observed = batch_aware_observation(sim, second)["nodes"][0]
    assert observed["same_type_inflight_committed_count"] == 1
    assert observed["tail_same_type_run_length"] == 0
    assert observed["post_dispatch_tail_fill_ratio"] == 0.25
    assert observed["batch_aware_committed_tail_potential"] == 0.5
    assert len(sim.nodes[0].queue) == 0
