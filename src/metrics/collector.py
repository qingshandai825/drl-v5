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
            "compute_time": task.compute_time, "e2e_latency": task.e2e_latency,
            "slo": task.slo_s, "slo_met": bool(task.slo_met), "slo_missed": task.slo_missed,
        })
    return pd.DataFrame(rows)


def build_node_results(nodes, measurement_s: float) -> pd.DataFrame:
    return pd.DataFrame([{"node_id": n.node_id, "center_id": n.center_id, "gpu_type": n.gpu_type,
                          "utilization": min(1.0, n.busy_time / max(measurement_s, 1e-12)),
                          "mean_queue_depth": n.queue_depth_area / max(measurement_s, 1e-12),
                          "max_queue_depth": n.max_queue_depth, "assigned_tasks": n.assigned_count}
                         for n in nodes])


def build_summary(tasks: pd.DataFrame, nodes: pd.DataFrame, arrival_rate: float, policy: str,
                  measurement_s: float, load_ratio: float | None = None,
                  lambda_ref_rr: float | None = None, scenario: str | None = None,
                  drain_time: float = 0.0) -> dict:
    if tasks.empty:
        return {"arrival_rate": arrival_rate, "actual_arrival_rate": arrival_rate,
                "lambda_ref_rr": lambda_ref_rr, "load_ratio": load_ratio,
                "scenario": scenario, "policy": policy,
                "slo_goodput": 0.0, "violation_rate": 0.0, "mean_e2e": 0.0,
                "p95_e2e": 0.0, "p99_e2e": 0.0, "mean_queue_wait": 0.0,
                "p95_queue_wait": 0.0, "throughput": 0.0, "mean_utilization": 0.0,
                "max_queue_depth": 0, "mean_queue_depth": 0.0,
                "drain_time": drain_time, "drained": True}
    met = tasks["slo_met"].astype(bool)
    return {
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
