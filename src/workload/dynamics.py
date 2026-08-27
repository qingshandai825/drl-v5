from __future__ import annotations

import csv
from pathlib import Path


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


def default_network_trace(config: dict, enabled: bool = True) -> list[dict]:
    rows: list[dict] = []
    for i, center in enumerate(config["topology"]["centers"]):
        base = float(center["base_network_delay_s"])
        cid = str(center["center_id"])
        rows.append({"time": 0.0, "center_id": cid, "network_delay_s": base})
        if enabled and i == 0:
            rows.extend([{"time": 40.0, "center_id": cid, "network_delay_s": 0.025},
                         {"time": 70.0, "center_id": cid, "network_delay_s": base}])
    return rows


def default_compute_trace(config: dict, enabled: bool = True) -> list[dict]:
    normal = float(config["compute_dynamics"]["normal_factor"])
    busy = float(config["compute_dynamics"]["busy_factor"])
    rows: list[dict] = []
    for i, node in enumerate(n for c in config["topology"]["centers"] for n in c["nodes"]):
        nid = str(node["node_id"])
        rows.append({"time": 0.0, "node_id": nid, "slowdown_factor": normal})
        if enabled and i % 3 == 0:
            start = 50.0 + (i % 2) * 5.0
            rows.extend([{"time": start, "node_id": nid, "slowdown_factor": busy},
                         {"time": start + 30.0, "node_id": nid, "slowdown_factor": normal}])
    return rows

