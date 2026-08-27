from __future__ import annotations

import csv
from pathlib import Path
import numpy as np


def write_rows(rows: list[dict], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0]) if rows else []
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def read_rows(path: str | Path) -> list[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def default_network_trace(config: dict, enabled: bool = True, seed: int = 0) -> list[dict]:
    rows: list[dict] = []
    centers = config["topology"]["centers"]
    affected = seed % len(centers)
    rng = np.random.default_rng(seed)
    start = 40.0 + (float(rng.uniform(-5.0, 5.0)) if seed else 0.0)
    for i, center in enumerate(centers):
        base = float(center["base_network_delay_s"])
        cid = str(center["center_id"])
        rows.append({"time": 0.0, "center_id": cid, "network_delay_s": base})
        if enabled and i == affected:
            rows.extend([{"time": start, "center_id": cid, "network_delay_s": base + 0.020},
                         {"time": start + 30.0, "center_id": cid, "network_delay_s": base}])
    return rows


def default_compute_trace(config: dict, enabled: bool = True, seed: int = 0) -> list[dict]:
    normal = float(config["compute_dynamics"]["normal_factor"])
    busy = float(config["compute_dynamics"]["busy_factor"])
    rows: list[dict] = []
    nodes = list(n for c in config["topology"]["centers"] for n in c["nodes"])
    rng = np.random.default_rng(seed)
    affected = set(rng.choice(len(nodes), size=max(1, len(nodes) // 3), replace=False).tolist()) if seed else {0, 3, 6}
    start = 50.0 + (float(rng.uniform(-5.0, 5.0)) if seed else 0.0)
    for i, node in enumerate(nodes):
        nid = str(node["node_id"])
        rows.append({"time": 0.0, "node_id": nid, "slowdown_factor": normal})
        if enabled and i in affected:
            rows.extend([{"time": start, "node_id": nid, "slowdown_factor": busy},
                         {"time": start + 30.0, "node_id": nid, "slowdown_factor": normal}])
    return rows
