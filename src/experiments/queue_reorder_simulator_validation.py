from __future__ import annotations

import argparse
from collections import deque
from copy import deepcopy
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.core.queue_control import LocalBatchAction, QueueControlSimulator
from src.core.task import Task
from src.policies.base import Policy
from src.workload.trace import WorkloadRecord


class FixedNodePolicy(Policy):
    name = "fixed_node_validation"

    def select_node(self, task, simulator) -> int:
        return 0


def prefer_resnet(observation, mask):
    return (LocalBatchAction.RESNET_BATCH if mask[LocalBatchAction.RESNET_BATCH]
            else LocalBatchAction.FIFO_HEAD)


def _config() -> dict:
    root = Path(__file__).parents[2]
    config = deepcopy(load_config(root / "configs/base.yaml"))
    config["benchmark_file"] = str(root / "tests/fixtures/synthetic_batch_validation.csv")
    config["batch"] = {"enabled": True, "max_batch_size": 4,
                       "queue_control_mode": "batch_reorder",
                       "starvation_threshold_s": 0.020}
    config["experiment"]["warmup_s"] = 0.0
    config["experiment"]["measurement_s"] = 0.10
    for center in config["topology"]["centers"]:
        center["base_network_delay_s"] = 0.0
    return config


def _task(task_id: str, task_type: str, sequence: int, slo: float = 1.0) -> Task:
    task = Task(task_id, task_type, 0.0, slo)
    task.node_arrival_time = 0.0
    task.queue_enter_time = 0.0
    task.original_fifo_sequence_number = sequence
    return task


def _sim(config, sequence, mode="batch_reorder", controller=None):
    simulator = QueueControlSimulator(config, [], queue_control_mode=mode,
                                      local_controller=controller)
    simulator.nodes[0].queue = deque(
        _task(task_id, task_type, index)
        for index, (task_id, task_type) in enumerate(sequence))
    return simulator


def _ids(tasks):
    return [task.task_id for task in tasks]


def _trace(config, case, sequence, action, mode="batch_reorder"):
    simulator = _sim(config, sequence, mode)
    observation = simulator.local_observation(0)
    mask = simulator.local_action_mask(0).tolist()
    before = _ids(simulator.nodes[0].queue)
    execution = simulator.select_execution_unit(0, action)
    return {
        "case": case, "mode": mode, "queue_before": " ".join(before),
        "local_observation_fifo_head": observation["fifo_head_type"],
        "action_mask": str(mask), "action": LocalBatchAction(action).name,
        "execution_unit": " ".join(_ids(execution)),
        "batch_size": len(execution),
        "queue_after": " ".join(_ids(simulator.nodes[0].queue)) or "[]",
    }


def _markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)"
    columns = list(frame.columns)
    rows = ["| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(str(value) for value in values) + " |")
    return "\n".join(rows)


def run_validation(output_dir: str | Path = "outputs/queue_reorder_simulator_validation"):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = _config()
    traces = pd.DataFrame([
        _trace(config, "fifo_barrier",
               [("R1", "resnet"), ("R2", "resnet"), ("B1", "bert"),
                ("R3", "resnet"), ("R4", "resnet")],
               LocalBatchAction.FIFO_HEAD, "fifo"),
        _trace(config, "resnet_cross_barrier",
               [("R1", "resnet"), ("R2", "resnet"), ("B1", "bert"),
                ("R3", "resnet"), ("R4", "resnet")],
               LocalBatchAction.RESNET_BATCH),
        _trace(config, "resnet_relative_order",
               [("R1", "resnet"), ("B1", "bert"), ("R2", "resnet"),
                ("B2", "bert"), ("R3", "resnet"), ("R4", "resnet")],
               LocalBatchAction.RESNET_BATCH),
        _trace(config, "bert_cross_barrier",
               [("R1", "resnet"), ("B1", "bert"), ("R2", "resnet"),
                ("B2", "bert"), ("B3", "bert"), ("B4", "bert")],
               LocalBatchAction.BERT_BATCH),
        _trace(config, "sub_batch_falls_back_fifo",
               [("B1", "bert"), ("R1", "resnet"), ("R2", "resnet"),
                ("R3", "resnet")], LocalBatchAction.FIFO_HEAD),
        _trace(config, "both_types_available_choose_bert",
               [("R1", "resnet"), ("B1", "bert"), ("R2", "resnet"),
                ("B2", "bert"), ("R3", "resnet"), ("B3", "bert"),
                ("R4", "resnet"), ("B4", "bert")],
               LocalBatchAction.BERT_BATCH),
    ])
    traces.to_csv(output / "queue_transition_traces.csv", index=False)

    records = [WorkloadRecord("B0", 0.000, "bert", 1.0),
               WorkloadRecord("B1", 0.001, "bert", 0.005)]
    records += [WorkloadRecord(f"R{i}", 0.001, "resnet", 1.0) for i in range(1, 5)]
    integration = QueueControlSimulator(
        config, records, FixedNodePolicy(), queue_control_mode="batch_reorder",
        local_controller=prefer_resnet)
    result = integration.run(1.0)
    b1 = result.tasks[result.tasks.task_id == "B1"].iloc[0]
    result.tasks.to_csv(output / "bypass_slo_trace.csv", index=False)
    pd.DataFrame(integration.local_decision_trace).to_csv(
        output / "local_decision_trace.csv", index=False)
    queue_metrics = pd.DataFrame([{key: result.summary[key] for key in (
        "reorder_batch_count", "reorder_batch_task_count", "fifo_batch_count",
        "bypassed_task_count", "mean_bypassed_wait", "p95_bypassed_wait",
        "max_bypassed_wait", "bypassed_task_violation_rate", "max_task_wait",
        "starvation_count")}])
    queue_metrics.to_csv(output / "queue_control_metrics.csv", index=False)

    observation_sim = _sim(config, [("B1", "bert"), ("R1", "resnet"),
                                    ("R2", "resnet"), ("R3", "resnet"),
                                    ("R4", "resnet")])
    observation_sim.env.run(until=0.025)
    local_observation = pd.DataFrame([observation_sim.local_observation(0)])
    local_observation.to_csv(output / "local_observation_example.csv", index=False)

    busy_sim = _sim(config, [(f"R{i}", "resnet") for i in range(1, 5)])
    busy_sim.nodes[0].current_batch = [_task("ACTIVE", "bert", -1)]
    busy_before = _ids(busy_sim.nodes[0].queue)
    non_preemptive = (
        not busy_sim.local_action_mask(0).any()
        and busy_sim.select_execution_unit(0, LocalBatchAction.RESNET_BATCH) == []
        and _ids(busy_sim.nodes[0].queue) == busy_before)

    controller_called = [False]
    def forbidden_reorder(observation, mask):
        controller_called[0] = True
        return LocalBatchAction.RESNET_BATCH
    baseline_sim = _sim(
        config, [("R1", "resnet"), ("B1", "bert"), ("R2", "resnet"),
                 ("R3", "resnet"), ("R4", "resnet")],
        mode="fifo", controller=forbidden_reorder)
    baseline_mask = baseline_sim.local_action_mask(0).tolist()
    baseline_unit = _ids(baseline_sim.select_execution_unit(0))
    baseline_authority_limited = (
        baseline_mask == [True, False, False]
        and baseline_unit == ["R1"] and not controller_called[0])

    checks = [
        ("Baseline FIFO barrier", traces.iloc[0].execution_unit == "R1"),
        ("Proposed full Batch crosses barrier",
         traces.iloc[1].execution_unit == "R1 R2 R3 R4" and traces.iloc[1].queue_after == "B1"),
        ("Same-type relative order preserved", traces.iloc[2].execution_unit == "R1 R2 R3 R4"),
        ("Sub-B reorder invalid; FIFO proceeds", traces.iloc[4].execution_unit == "B1"),
        ("Both task types expose valid Batch actions", traces.iloc[5].action_mask == "[True, True, True]"),
        ("FIFO_HEAD always valid for idle non-empty queue",
         all(str(mask).startswith("[True") for mask in traces.action_mask)),
        ("Current Batch cannot be preempted", non_preemptive),
        ("Baseline controller has no reorder authority", baseline_authority_limited),
        ("SLO age preserved through bypass",
         bool(b1.slo_missed) and b1.bypassed_count == 1 and b1.queue_enter_time == 0.001),
        ("Drain completes all tasks", result.tasks.finish_time.notna().all()),
        ("No arbitrary single-task priority action", len(LocalBatchAction) == 3),
        ("FIFO backward compatibility",
         traces.iloc[0].execution_unit == "R1" and traces.iloc[0].queue_after == "R2 B1 R3 R4"),
    ]
    tests = pd.DataFrame([{"test": index, "check": name,
                           "result": "PASS" if passed else "FAIL"}
                          for index, (name, passed) in enumerate(checks, 1)])
    tests.to_csv(output / "deterministic_test_results.csv", index=False)
    ready = bool((tests.result == "PASS").all())

    report = f"""# Restricted Queue-Reorder Simulator Validation

## Verdict

`QUEUE_REORDER_SIMULATOR_READY = {ready}`

No PPO was trained. Reward, CT-GAE, Critic, SLO, workload, topology, Batch efficiency,
and benchmark profiles were not changed.

## 1. Control-space definition

The system now has two distinct decision epochs:

1. `TASK_ARRIVAL`: the global policy selects a destination Node.
2. `LOCAL_BATCH_DECISION`: only when a GPU is idle and its waiting queue is non-empty,
   the local controller selects one execution unit.

`queue_control_mode=fifo` preserves the validated strict FIFO backend. Its only local
action is `FIFO_HEAD`. `queue_control_mode=batch_reorder` exposes exactly three actions:
`FIFO_HEAD`, `RESNET_BATCH`, and `BERT_BATCH`. It never exposes a queue permutation or
an arbitrary single-task priority action.

## 2. Baseline and Proposed authority

Baselines may observe queue composition, Batch availability, network, GPU, slowdown,
and backlog for global Node routing, but their local queue action is fixed to
`FIFO_HEAD`. This is the experimental baseline control-space definition; it is not a
claim that traditional algorithms are theoretically unable to reorder.

Proposed has the same global routing opportunity plus restricted local authority: a
type Batch action extracts only the earliest four waiting tasks of that type, preserving
their relative FIFO order. It cannot preempt, wait for future arrivals, form Batch-2/3,
or promote a single task.

## 3. Local action mask

- Empty queue or busy GPU: `[False, False, False]`; no local decision epoch.
- Idle non-empty FIFO mode: `[True, False, False]`.
- Idle batch-reorder mode: `FIFO_HEAD=True`; each type action is true iff its waiting
  count is at least B=4.

## 4. Deterministic tests

{_markdown(tests)}

## 5. Complete queue transition traces

{_markdown(traces)}

## 6. Bypass and SLO trace

Task B1 kept `arrival_time={float(b1.arrival_time):.3f}`,
`queue_enter_time={float(b1.queue_enter_time):.3f}`, and its original FIFO sequence.
It was bypassed {int(b1.bypassed_count)} time(s), accumulated
{float(b1.total_bypassed_wait):.3f}s bypass delay, and `slo_missed={bool(b1.slo_missed)}`.
Reordering did not reset age, slack, deadline, or waiting time.

{_markdown(result.tasks)}

## 7. Bypass/starvation metrics

{_markdown(queue_metrics)}

The starvation threshold is diagnostic only and never changes scheduling or Reward.

## 8. Local observation example

{_markdown(local_observation)}

No sequence embedding, attention, LSTM, GNN, or future-task prediction is present.

## 9. Backward compatibility

The original `Simulator` and `ComputeNode.pop_next_execution_unit` remain the FIFO
backend. Existing RR, Least Queue, Original Greedy, and Uniform Random implementations
were not changed. In FIFO queue-control mode even a supplied local reorder controller is
not called, so baseline authority cannot escape the fixed `FIFO_HEAD` action.

## 10. Stop condition

Deterministic interface validation is complete. No PPO training, formal load sweep, or
MSL experiment was run.
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    print(tests.to_string(index=False))
    print(f"QUEUE_REORDER_SIMULATOR_READY = {ready}")
    return tests


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/queue_reorder_simulator_validation")
    args = parser.parse_args()
    run_validation(args.output_dir)


if __name__ == "__main__":
    main()
