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


def batch_benchmark_table(cfg: dict) -> dict[tuple[str, str, int], float]:
    frame = pd.read_csv(cfg["benchmark_file"])
    required = {"task_type", "gpu_type", "batch_size", "base_service_time_s", "source_type"}
    if not required.issubset(frame.columns) or frame.source_type.isna().any():
        raise ValueError("benchmark rows require batch size, service time, and explicit source_type")
    if frame.empty or (frame.batch_size.astype(int) < 1).any():
        raise ValueError("benchmark profile must contain positive batch_size rows")
    return {(str(row.task_type), str(row.gpu_type), int(row.batch_size)):
            float(row.base_service_time_s) for row in frame.itertuples()}


def benchmark_table(cfg: dict) -> dict[tuple[str, str], float]:
    profiles = batch_benchmark_table(cfg)
    batch_one = {(task_type, gpu_type): service for
                 (task_type, gpu_type, batch_size), service in profiles.items()
                 if batch_size == 1}
    if not batch_one:
        raise ValueError("benchmark profile must contain batch_size=1 rows")
    return batch_one


def clone_config(cfg: dict) -> dict:
    return deepcopy(cfg)
