from __future__ import annotations

import numpy as np


class StateEncoder:
    def __init__(self, config: dict):
        self.task_types = list(config["workload"]["task_mix"])
        self.gpu_types = sorted({str(n["gpu_type"]) for c in config["topology"]["centers"] for n in c["nodes"]})
        self.max_slo = max(map(float, config["workload"]["slo_s"].values()))

    def encode(self, observation: dict) -> np.ndarray:
        values = [float(observation["task_type"] == kind) for kind in self.task_types]
        values.append(float(observation["normalized_slo"]) / self.max_slo)
        values.extend(float(x) for x in observation["center_network_delays"])
        for node in observation["nodes"]:
            values.extend(float(node["gpu_type"] == gpu) for gpu in self.gpu_types)
            values.extend([float(node["slowdown_factor"]), float(node["queue_depth"]),
                           float(node["estimated_backlog"]), float(node["busy"])])
        return np.asarray(values, dtype=np.float32)

