from __future__ import annotations

import pandas as pd


def assignment_behavior(tasks: pd.DataFrame, nodes: pd.DataFrame, policy: str,
                        scenario_metadata: dict | None = None) -> pd.DataFrame:
    columns = ["policy", "scenario", "phase", "dimension", "target",
               "assigned_tasks", "assignment_ratio"]
    if tasks.empty:
        return pd.DataFrame(columns=columns)
    metadata = scenario_metadata or {}
    scenario = str(metadata.get("scenario", "unknown"))
    frame = tasks.merge(nodes[["node_id", "gpu_type"]], on="node_id", how="left")
    window = metadata.get("disturbance_window")
    if window:
        start, end = float(window["start"]), float(window["end"])
        frame["phase"] = "during"
        frame.loc[frame.dispatch_time < start, "phase"] = "before"
        frame.loc[frame.dispatch_time >= end, "phase"] = "after"
    else:
        frame["phase"] = "all"
    rows = []
    phase_frames = [("overall", frame)] + list(frame.groupby("phase", sort=False))
    for phase, phase_frame in phase_frames:
        for dimension, source in (("node", "node_id"), ("center", "center_id"), ("gpu", "gpu_type")):
            counts = phase_frame[source].value_counts(dropna=False)
            total = int(counts.sum())
            for target, count in counts.items():
                rows.append({"policy": policy, "scenario": scenario, "phase": phase,
                             "dimension": dimension, "target": str(target),
                             "assigned_tasks": int(count),
                             "assignment_ratio": float(count / total)})
    return pd.DataFrame(rows, columns=columns)
