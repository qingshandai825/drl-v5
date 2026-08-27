from __future__ import annotations

from src.workload.dynamics import default_compute_trace, default_network_trace

SCENARIOS = ("static", "network", "compute", "combined")


def build_scenario(config: dict, scenario: str, seed: int = 0):
    if scenario not in SCENARIOS:
        raise ValueError(f"Unknown scenario {scenario!r}; expected one of {SCENARIOS}")
    network_on = scenario in ("network", "combined")
    compute_on = scenario in ("compute", "combined")
    network = default_network_trace(config, network_on, seed)
    compute = default_compute_trace(config, compute_on, seed)
    starts = []
    ends = []
    if network_on:
        changed = [r for r in network if float(r["time"]) > 0]
        starts.append(min(float(r["time"]) for r in changed))
        ends.append(max(float(r["time"]) for r in changed))
    if compute_on:
        changed = [r for r in compute if float(r["time"]) > 0]
        starts.append(min(float(r["time"]) for r in changed))
        ends.append(max(float(r["time"]) for r in changed))
    window = None if not starts else {"start": min(starts), "end": max(ends)}
    metadata = {
        "scenario": scenario,
        "network_disturbance": network_on,
        "compute_disturbance": compute_on,
        "disturbance_window": window,
        "trace_seed": seed,
    }
    return network, compute, metadata
