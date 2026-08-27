from __future__ import annotations

import csv
import hashlib
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class WorkloadRecord:
    task_id: str
    arrival_time: float
    task_type: str
    slo_s: float


def generate_workload_trace(arrival_rate: float, duration_s: float, task_mix: dict[str, float],
                            slo_s: dict[str, float], seed: int) -> list[WorkloadRecord]:
    rng = np.random.default_rng(seed)
    kinds = list(task_mix)
    probs = np.asarray([task_mix[k] for k in kinds], dtype=float)
    probs /= probs.sum()
    records: list[WorkloadRecord] = []
    now = 0.0
    while True:
        now += float(rng.exponential(1.0 / arrival_rate))
        if now >= duration_s:
            break
        kind = str(rng.choice(kinds, p=probs))
        records.append(WorkloadRecord(f"T{len(records):07d}", now, kind, float(slo_s[kind])))
    return records


def write_workload_trace(records: list[WorkloadRecord], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(asdict(records[0]).keys()) if records else
                                ["task_id", "arrival_time", "task_type", "slo_s"])
        writer.writeheader()
        writer.writerows(asdict(record) for record in records)


def read_workload_trace(path: str | Path) -> list[WorkloadRecord]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        return [WorkloadRecord(row["task_id"], float(row["arrival_time"]), row["task_type"], float(row["slo_s"]))
                for row in csv.DictReader(fh)]


def file_sha256(path: str | Path) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()

