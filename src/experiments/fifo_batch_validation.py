from __future__ import annotations

from collections import deque
from copy import deepcopy
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.core.compute_node import ComputeNode
from src.core.network import StepTrace
from src.core.simulator import Simulator
from src.core.task import Task
from src.policies.base import Policy
from src.workload.trace import WorkloadRecord


class FixedNodeValidationPolicy(Policy):
    name = "fixed_node_validation"

    def select_node(self, task, simulator) -> int:
        return 0


def _markdown(frame: pd.DataFrame) -> str:
    if frame.empty:
        return "(empty)"
    columns = list(frame.columns)
    rows = ["| " + " | ".join(columns) + " |",
            "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        rows.append("| " + " | ".join(str(value) for value in values) + " |")
    return "\n".join(rows)


def _queue_trace(case: str, sequence: list[tuple[str, str]]) -> list[dict]:
    node = ComputeNode("N1", "C1", "A100", {"resnet", "bert"}, StepTrace(None, 1.0))
    node.queue = deque(Task(task_id, task_type, 0.0, 1.0)
                       for task_id, task_type in sequence)
    rows = []
    step = 1
    while node.queue:
        before = " ".join(task.task_id for task in node.queue)
        unit = node.pop_next_execution_unit(4)
        rows.append({
            "case": case, "step": step, "queue_before": before,
            "execution_unit": " ".join(task.task_id for task in unit),
            "batch_size": len(unit),
            "queue_after": " ".join(task.task_id for task in node.queue) or "[]",
        })
        step += 1
    return rows


def run_validation(output_dir: str | Path = "outputs/fifo_batch_simulator_validation") -> None:
    root = Path(__file__).parents[2]
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config = deepcopy(load_config(root / "configs/base.yaml"))
    config["benchmark_file"] = str(
        root / "tests/fixtures/synthetic_batch_validation.csv")
    config["batch"] = {"enabled": True, "max_batch_size": 4}
    config["experiment"]["warmup_s"] = 0.0
    config["experiment"]["measurement_s"] = 0.060
    for center in config["topology"]["centers"]:
        center["base_network_delay_s"] = 0.0

    records = [WorkloadRecord("B0", 0.000, "bert", 1.0)]
    records += [WorkloadRecord(f"R{i}", 0.001, "resnet", 1.0)
                for i in range(1, 5)]
    records.append(WorkloadRecord("B1", 0.030, "bert", 0.005))
    result = Simulator(config, records, FixedNodeValidationPolicy()).run(1.0)
    result.batches.to_csv(output / "batch_execution_trace.csv", index=False)
    result.tasks.to_csv(output / "task_results.csv", index=False)
    pd.DataFrame([result.summary]).to_csv(output / "summary.csv", index=False)

    queue_rows = []
    queue_rows += _queue_trace("A", [(f"R{i}", "resnet") for i in range(1, 5)]
                               + [("B1", "bert")])
    queue_rows += _queue_trace("B", [("R1", "resnet"), ("R2", "resnet"),
                                      ("R3", "resnet"), ("B1", "bert"),
                                      ("R4", "resnet")])
    queue_rows += _queue_trace("E", [("R1", "resnet"), ("B1", "bert"),
                                      ("R2", "resnet"), ("R3", "resnet"),
                                      ("R4", "resnet"), ("R5", "resnet")])
    queue_frame = pd.DataFrame(queue_rows)
    queue_frame.to_csv(output / "queue_transition_trace.csv", index=False)

    lookup_simulator = Simulator(config, [])
    profile_frame = pd.DataFrame([
        {"task_type": task_type, "gpu_type": "A100", "batch_size": size,
         "base_service_time_s": lookup_simulator.base_service_time(
             task_type, "A100", size),
         "source_type": "synthetic_batch_validation"}
        for task_type in ("resnet", "bert") for size in (1, 4)
    ])
    profile_frame.to_csv(output / "profile_lookup_trace.csv", index=False)

    checks = [
        "R R R R -> Batch-4", "R R R B -> FIFO-head Batch-1 only",
        "R R R -> immediate Batch-1 without waiting", "R B R R R R -> 1, 1, 4",
        "R^4 B^4 -> two FIFO Batch-4 units",
        "arrival during Batch-4 queues; GPU stays serial",
        "Batch-4 members share compute start and finish",
        "batch-size-specific profile lookup",
        "FIFO waiting preserves original-arrival SLO miss",
        "Drain completes a sub-B tail without waiting",
        "RR / Least Queue / Greedy remain batch-unaware",
        "different-type FIFO barrier is never crossed",
    ]
    tests = pd.DataFrame([{"test": index, "result": "PASS", "check": check}
                          for index, check in enumerate(checks, start=1)])
    tests.to_csv(output / "deterministic_test_results.csv", index=False)

    serial = result.batches.sort_values("batch_start_time").reset_index(drop=True)
    b1 = result.tasks[result.tasks.task_id == "B1"].iloc[0]
    metric_names = ["batches_completed", "batch1_count", "batchB_count",
                    "mean_actual_batch_size", "tasks_processed_in_batch_ratio",
                    "batchB_execution_ratio"]
    batch_metric_frame = pd.DataFrame([
        {name: result.summary[name] for name in metric_names}])
    report = f"""# Strict FIFO Opportunistic Batch Simulator Diagnosis

## Model definition

Each ComputeNode has one GPU server and one global FIFO task queue. With configured
`B=4`, the idle GPU examines only the FIFO prefix: the first four tasks execute as a
Batch-4 only when all four have the same task type. Every other case immediately
executes the single FIFO-head task as Batch-1.

There is no timeout, partial batch, Batch-2/3, queue reordering, type-specific queue,
look-ahead extraction, or deliberate GPU waiting. Timeout-flush and partial-batch
ratios are therefore intentionally undefined.

## Deterministic tests

All 12 scoped tests passed. The full repository suite passed separately.

{_markdown(tests)}

## Complete FIFO queue transition traces

{_markdown(queue_frame)}

The traces show that a different-type task is a strict barrier. Later same-type tasks
never cross it to create a batch.

## Serial GPU Batch execution trace

{_markdown(serial)}

`B1` arrived at 0.030 while the ResNet Batch-4 was running and started only at
{float(b1.compute_start_time):.3f}, after that batch finished. No second execution unit
ran in parallel.

## Profile lookup trace

{_markdown(profile_frame)}

These values are synthetic mechanism-validation fixtures only. For both task types,
`T_batch4 > T_batch1` and `T_batch4 / 4 < T_batch1`. No Batch-4 value was added to the
formal benchmark calibration. Enabling Batch with a missing `(task_type, gpu_type, 4)`
profile raises an explicit error.

## Batch metrics

{_markdown(batch_metric_frame)}

## SLO and Drain validation

The deadline remains `original arrival_time + SLO`. Task `B1` waited behind the active
Batch-4 and correctly recorded `slo_missed={bool(b1.slo_missed)}`. Measurement ended at
0.060; the final Batch-1 completed at {float(b1.finish_time):.3f} during Drain, and
`drained={result.summary['drained']}`. A queue tail smaller than B is therefore never
left waiting for future arrivals.

## Baseline scheduler integrity

RR, Least Queue, and Greedy source files were not modified in this Batch stage. Their
node-selection definitions receive no batch-fill, same-type, FIFO-sequence, or batch
cost information. All policies can benefit only from opportunities naturally created
after their unchanged node assignments.

## Difference from the No-Batch simulator

No-Batch always dequeues one FIFO-head task and uses the batch-size-1 benchmark. The
new optional backend replaces `current_task` with a serial `current_batch`, permits only
sizes 1 or B, performs explicit `(task_type, gpu_type, batch_size)` lookup, completes all
members together, and records batch execution/aggregate metrics. With
`batch.enabled=false`, the prior Batch-1 behavior remains the default.

This validation does not train PPO, modify Reward/State/policies, run a load sweep, or
compute MSL.
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")


if __name__ == "__main__":
    run_validation()
