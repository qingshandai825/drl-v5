from __future__ import annotations

import numpy as np
import pandas as pd


def build_task_results(tasks) -> pd.DataFrame:
    rows = []
    for task in tasks:
        if not task.measurement_eligible or task.finish_time is None:
            continue
        rows.append({
            "task_id": task.task_id, "task_type": task.task_type, "arrival_time": task.arrival_time,
            "dispatch_time": task.dispatch_time,
            "center_id": task.assigned_center_id, "node_id": task.assigned_node_id,
            "network_delay": task.network_delay, "queue_wait": task.queue_wait,
            "compute_start_time": task.compute_start_time, "finish_time": task.finish_time,
            "compute_time": task.compute_time, "e2e_latency": task.e2e_latency,
            "slo": task.slo_s, "slo_met": bool(task.slo_met), "slo_missed": task.slo_missed,
            "batch_size": task.batch_size,
        })
    return pd.DataFrame(rows)


def build_batch_results(nodes) -> pd.DataFrame:
    rows = []
    for node in nodes:
        for batch in node.batch_history:
            rows.append({
                "batch_size": batch.batch_size, "task_type": batch.task_type,
                "node_id": batch.node_id, "gpu_type": batch.gpu_type,
                "batch_start_time": batch.batch_start_time,
                "batch_finish_time": batch.batch_finish_time,
                "task_ids": ",".join(batch.task_ids),
                "measurement_task_count": batch.measurement_task_count,
            })
    return pd.DataFrame(rows)


def build_batch_summary(batches: pd.DataFrame, max_batch_size: int) -> dict:
    empty = {"batches_completed": 0, "batch1_count": 0, "batchB_count": 0,
             "mean_actual_batch_size": 0.0, "tasks_processed_in_batch_ratio": 0.0,
             "batchB_execution_ratio": 0.0}
    if batches.empty:
        return empty
    measured = batches[batches.measurement_task_count > 0]
    if measured.empty:
        return empty
    batch1 = int((measured.batch_size == 1).sum())
    batch_b = int((measured.batch_size == max_batch_size).sum()) if max_batch_size > 1 else 0
    completed_tasks = int(measured.measurement_task_count.sum())
    batched_tasks = int(measured.loc[
        measured.batch_size == max_batch_size, "measurement_task_count"].sum()
    ) if max_batch_size > 1 else 0
    return {
        "batches_completed": int(len(measured)), "batch1_count": batch1,
        "batchB_count": batch_b,
        "mean_actual_batch_size": float(measured.batch_size.mean()),
        "tasks_processed_in_batch_ratio": float(batched_tasks / max(completed_tasks, 1)),
        "batchB_execution_ratio": float(batch_b / len(measured)),
    }


def build_node_results(nodes, measurement_s: float) -> pd.DataFrame:
    return pd.DataFrame([{"node_id": n.node_id, "center_id": n.center_id, "gpu_type": n.gpu_type,
                          "utilization": min(1.0, n.busy_time / max(measurement_s, 1e-12)),
                          "mean_queue_depth": n.queue_depth_area / max(measurement_s, 1e-12),
                          "max_queue_depth": n.max_queue_depth, "assigned_tasks": n.assigned_count}
                         for n in nodes])


def build_summary(tasks: pd.DataFrame, nodes: pd.DataFrame, arrival_rate: float, policy: str,
                  measurement_s: float, load_ratio: float | None = None,
                  lambda_ref_rr: float | None = None, scenario: str | None = None,
                  drain_time: float = 0.0, batches: pd.DataFrame | None = None,
                  max_batch_size: int = 1) -> dict:
    batch_metrics = build_batch_summary(pd.DataFrame() if batches is None else batches,
                                        max_batch_size)
    if tasks.empty:
        result = {"arrival_rate": arrival_rate, "actual_arrival_rate": arrival_rate,
                  "lambda_ref_rr": lambda_ref_rr, "load_ratio": load_ratio,
                  "scenario": scenario, "policy": policy,
                  "slo_goodput": 0.0, "violation_rate": 0.0, "mean_e2e": 0.0,
                  "p95_e2e": 0.0, "p99_e2e": 0.0, "mean_queue_wait": 0.0,
                  "p95_queue_wait": 0.0, "throughput": 0.0, "mean_utilization": 0.0,
                  "max_queue_depth": 0, "mean_queue_depth": 0.0,
                  "drain_time": drain_time, "drained": True}
        result.update(batch_metrics)
        return result
    met = tasks["slo_met"].astype(bool)
    result = {
        "arrival_rate": arrival_rate, "actual_arrival_rate": arrival_rate,
        "lambda_ref_rr": lambda_ref_rr, "load_ratio": load_ratio,
        "scenario": scenario, "policy": policy,
        "slo_goodput": float(met.sum() / measurement_s), "violation_rate": float(1.0 - met.mean()),
        "mean_e2e": float(tasks.e2e_latency.mean()), "p95_e2e": float(np.percentile(tasks.e2e_latency, 95)),
        "p99_e2e": float(np.percentile(tasks.e2e_latency, 99)),
        "mean_queue_wait": float(tasks.queue_wait.mean()), "p95_queue_wait": float(np.percentile(tasks.queue_wait, 95)),
        "throughput": float(len(tasks) / measurement_s), "mean_utilization": float(nodes.utilization.mean()),
        "max_queue_depth": int(nodes.max_queue_depth.max()),
        "mean_queue_depth": float(nodes.mean_queue_depth.mean()),
        "drain_time": float(drain_time), "drained": True,
    }
    result.update(batch_metrics)
    return result
