from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.experiments.scenarios import build_scenario


TRAIN_WORKLOAD_SEEDS = tuple(range(78001, 78013))
TRAIN_DURATION = 8.0
WINDOWS = {"network": [2.0, 6.0], "compute": [2.0, 6.0]}


def _step_values(rows: list[dict], id_key: str, value_key: str,
                 item_id: str, times: np.ndarray) -> np.ndarray:
    selected = sorted((float(row["time"]), float(row[value_key]))
                      for row in rows if str(row[id_key]) == item_id)
    values = np.empty(len(times), dtype=float)
    cursor, current = 0, selected[0][1]
    for index, time in enumerate(times):
        while cursor + 1 < len(selected) and selected[cursor + 1][0] <= time:
            cursor += 1
            current = selected[cursor][1]
        values[index] = current
    return values


def run(config: dict, output_dir: str):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cfg = clone_config(config)
    cfg["batch"]["enabled"] = True
    times = np.linspace(0.0, TRAIN_DURATION, 801)
    centers = cfg["topology"]["centers"]
    center_to_nodes = {
        str(center["center_id"]): [str(node["node_id"]) for node in center["nodes"]]
        for center in centers
    }
    network_samples, compute_samples = [], []
    network_changes, compute_changes = [], []
    for workload_seed in TRAIN_WORKLOAD_SEEDS:
        disturbance_seed = workload_seed + 100000
        network, compute, _ = build_scenario(
            cfg, "combined", disturbance_seed, WINDOWS)
        for center_id, node_ids in center_to_nodes.items():
            values = _step_values(network, "center_id", "network_delay_s", center_id, times)
            changes = sum(1 for row in network
                          if str(row["center_id"]) == center_id and float(row["time"]) > 0)
            network_changes.append({
                "workload_seed": workload_seed, "disturbance_seed": disturbance_seed,
                "center_id": center_id, "state_changes": changes,
            })
            for node_id in node_ids:
                network_samples.extend({
                    "workload_seed": workload_seed, "disturbance_seed": disturbance_seed,
                    "center_id": center_id, "node_id": node_id, "time": float(time),
                    "network_delay_s": float(value),
                } for time, value in zip(times, values))
        for center in centers:
            center_id = str(center["center_id"])
            for node in center["nodes"]:
                node_id = str(node["node_id"])
                values = _step_values(compute, "node_id", "slowdown_factor", node_id, times)
                changes = sum(1 for row in compute
                              if str(row["node_id"]) == node_id and float(row["time"]) > 0)
                compute_changes.append({
                    "workload_seed": workload_seed, "disturbance_seed": disturbance_seed,
                    "center_id": center_id, "node_id": node_id,
                    "state_transitions": changes,
                })
                compute_samples.extend({
                    "workload_seed": workload_seed, "disturbance_seed": disturbance_seed,
                    "center_id": center_id, "node_id": node_id, "time": float(time),
                    "slowdown_factor": float(value),
                } for time, value in zip(times, values))
    network_frame = pd.DataFrame(network_samples)
    change_frame = pd.DataFrame(network_changes)
    rows = []
    for (center_id, node_id), group in network_frame.groupby(["center_id", "node_id"]):
        values = group.network_delay_s.to_numpy(float)
        rows.append({
            "center_id": center_id, "node_id": node_id,
            "training_traces": len(TRAIN_WORKLOAD_SEEDS),
            "mean_network_delay_s": float(values.mean()),
            "std_network_delay_s": float(values.std(ddof=0)),
            "min_network_delay_s": float(values.min()),
            "max_network_delay_s": float(values.max()),
            "p5_network_delay_s": float(np.percentile(values, 5)),
            "p50_network_delay_s": float(np.percentile(values, 50)),
            "p95_network_delay_s": float(np.percentile(values, 95)),
            "number_of_delay_state_changes": int(
                change_frame[change_frame.center_id.eq(center_id)].state_changes.sum()),
        })
    network_summary = pd.DataFrame(rows)
    network_summary.to_csv(output / "combined_network_trace_summary.csv", index=False)

    compute_frame = pd.DataFrame(compute_samples)
    compute_change_frame = pd.DataFrame(compute_changes)
    compute_rows = []
    for (center_id, node_id), group in compute_frame.groupby(["center_id", "node_id"]):
        values = group.slowdown_factor.to_numpy(float)
        compute_rows.append({
            "center_id": center_id, "node_id": node_id,
            "training_traces": len(TRAIN_WORKLOAD_SEEDS),
            "normal_fraction": float(np.mean(np.isclose(values, 1.0))),
            "busy_fraction": float(np.mean(values > 1.0)),
            "min_slowdown": float(values.min()), "max_slowdown": float(values.max()),
            "state_transition_count": int(compute_change_frame[
                compute_change_frame.node_id.eq(node_id)].state_transitions.sum()),
        })
    compute_summary = pd.DataFrame(compute_rows)
    compute_summary.to_csv(output / "compute_dynamic_summary.csv", index=False)
    variation = bool(
        (network_summary.std_network_delay_s > 0).all()
        and ((network_summary.max_network_delay_s
              - network_summary.min_network_delay_s) >= .0199).all()
        and (network_summary.number_of_delay_state_changes > 0).all())
    pd.DataFrame([{
        "NETWORK_VARIATION_SUFFICIENT_FOR_LEARNING": variation,
        "training_trace_count": len(TRAIN_WORKLOAD_SEEDS),
        "network_window_start_s": WINDOWS["network"][0],
        "network_window_end_s": WINDOWS["network"][1],
        "minimum_node_std_s": network_summary.std_network_delay_s.min(),
        "minimum_node_range_s": (
            network_summary.max_network_delay_s - network_summary.min_network_delay_s).min(),
        "minimum_node_state_changes": network_summary.number_of_delay_state_changes.min(),
    }]).to_csv(output / "variation_audit_verdict.csv", index=False)
    return variation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/global_ppo_dynamic_network_diagnosis")
    args = parser.parse_args()
    print({"NETWORK_VARIATION_SUFFICIENT_FOR_LEARNING": run(
        load_config(args.config), args.output_dir)})


if __name__ == "__main__":
    main()
