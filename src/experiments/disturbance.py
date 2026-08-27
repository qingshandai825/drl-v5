from __future__ import annotations

from src.workload.dynamics import default_compute_trace, default_network_trace


def build_disturbance_traces(config: dict, network: bool = True, compute: bool = True):
    """Return deterministic step traces for network/compute disturbance experiments."""
    return default_network_trace(config, network), default_compute_trace(config, compute)

