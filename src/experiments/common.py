from __future__ import annotations

import hashlib
import json
from pathlib import Path

import pandas as pd
import yaml
from src.metrics.behavior import assignment_behavior

from src.core.simulator import Simulator
from src.workload.dynamics import write_rows
from src.workload.trace import file_sha256, write_workload_trace


def save_run(output_dir: str | Path, config: dict, workload, network_rows, compute_rows,
             result, extra_manifest: dict | None = None) -> None:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    clean_cfg = {k: v for k, v in config.items() if k != "config_path"}
    if extra_manifest:
        clean_cfg = {**clean_cfg, "run": dict(extra_manifest)}
    with (out / "config_snapshot.yaml").open("w", encoding="utf-8") as fh:
        yaml.safe_dump(clean_cfg, fh, sort_keys=False)
    write_workload_trace(workload, out / "workload_trace.csv")
    write_rows(network_rows, out / "network_trace.csv")
    write_rows(compute_rows, out / "compute_trace.csv")
    manifest = {name: file_sha256(out / name) for name in
                ("workload_trace.csv", "network_trace.csv", "compute_trace.csv")}
    manifest.update(extra_manifest or {})
    (out / "trace_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result.tasks.to_csv(out / "task_results.csv", index=False)
    result.nodes.to_csv(out / "node_results.csv", index=False)
    assignment_behavior(result.tasks, result.nodes, result.summary["policy"], extra_manifest).to_csv(
        out / "assignment_behavior.csv", index=False)
    pd.DataFrame([result.summary]).to_csv(out / "summary.csv", index=False)
    (out / "summary.json").write_text(json.dumps(result.summary, indent=2), encoding="utf-8")


def rows_hash(rows: list[dict]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
