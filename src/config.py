from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pandas as pd
import yaml


def load_yaml(path: str | Path) -> dict:
    with Path(path).open(encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def load_config(path: str | Path) -> dict:
    path = Path(path).resolve()
    cfg = load_yaml(path)
    root = path.parent.parent
    for key, target in (("topology_file", "topology"), ("workload_file", "workload"),
                        ("experiment_file", "experiment")):
        nested = Path(cfg[key])
        if not nested.is_absolute():
            nested = root / nested
        cfg[target] = load_yaml(nested)
    benchmark = Path(cfg["benchmark_file"])
    if not benchmark.is_absolute():
        benchmark = root / benchmark
    cfg["benchmark_file"] = str(benchmark.resolve())
    cfg["config_path"] = str(path)
    return cfg


def benchmark_table(cfg: dict) -> dict[tuple[str, str], float]:
    frame = pd.read_csv(cfg["benchmark_file"])
    frame = frame[frame.batch_size == 1]
    if frame.empty:
        raise ValueError("benchmark profile must contain batch_size=1 rows")
    required = {"task_type", "gpu_type", "base_service_time_s", "source_type"}
    if not required.issubset(frame.columns) or frame.source_type.isna().any():
        raise ValueError("benchmark rows require service time and explicit source_type")
    return {(str(r.task_type), str(r.gpu_type)): float(r.base_service_time_s) for r in frame.itertuples()}


def clone_config(cfg: dict) -> dict:
    return deepcopy(cfg)

