from __future__ import annotations

import numpy as np


class StateEncoder:
    """DDQN-only encoder; simulator and rule policies keep raw observables."""

    def __init__(self, config: dict):
        self.task_types = list(config["workload"]["task_mix"])
        self.gpu_types = sorted({str(n["gpu_type"]) for c in config["topology"]["centers"] for n in c["nodes"]})
        self.max_slo = max(map(float, config["workload"]["slo_s"].values()))
        scales = config["ddqn"]["state_normalization"]
        self.network_scale = float(scales["network_delay_scale_s"])
        self.queue_scale = float(scales["queue_depth_scale"])
        self.backlog_scale = float(scales["committed_backlog_scale_s"])
        self.normal_slowdown = float(config["compute_dynamics"]["normal_factor"])
        self.busy_slowdown = float(config["compute_dynamics"]["busy_factor"])

    @staticmethod
    def _clip_ratio(value: float, scale: float) -> float:
        return float(np.clip(value / max(scale, 1e-12), 0.0, 1.0))

    @staticmethod
    def _soft_scale(value: float, scale: float) -> float:
        value = max(0.0, float(value))
        return value / (value + max(scale, 1e-12))

    def encode(self, observation: dict) -> np.ndarray:
        values = [float(observation["task_type"] == kind) for kind in self.task_types]
        values.append(self._clip_ratio(float(observation["normalized_slo"]), self.max_slo))
        values.extend(self._clip_ratio(float(x), self.network_scale)
                      for x in observation["center_network_delays"])
        slowdown_span = max(self.busy_slowdown - self.normal_slowdown, 1e-12)
        for node in observation["nodes"]:
            values.extend(float(node["gpu_type"] == gpu) for gpu in self.gpu_types)
            slowdown = np.clip((float(node["slowdown_factor"]) - self.normal_slowdown) /
                               slowdown_span, 0.0, 1.0)
            values.extend([float(slowdown),
                           self._soft_scale(node["queue_depth"], self.queue_scale),
                           self._soft_scale(node["committed_backlog"], self.backlog_scale),
                           float(node["busy"])])
        encoded = np.asarray(values, dtype=np.float32)
        if not np.all(np.isfinite(encoded)) or encoded.min() < 0.0 or encoded.max() > 1.0:
            raise ValueError("Normalized DDQN state must be finite and within [0, 1]")
        return encoded
