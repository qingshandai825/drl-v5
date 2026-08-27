from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments.common import save_run
from src.policies import RoundRobinPolicy
from src.workload.dynamics import default_compute_trace, default_network_trace
from src.workload.trace import generate_workload_trace


def run_capacity_scan(config: dict, output_dir: str | Path = "outputs/capacity_scan") -> tuple[float, pd.DataFrame]:
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    scan = config["experiment"]["capacity_scan"]
    duration = float(config["experiment"]["warmup_s"] + config["experiment"]["measurement_s"])
    network = default_network_trace(config, enabled=False)
    compute = default_compute_trace(config, enabled=False)
    summaries = []
    for rate in map(float, scan["rates"]):
        workload = generate_workload_trace(rate, duration, config["workload"]["task_mix"],
                                           config["workload"]["slo_s"], int(config["seed"]))
        result = Simulator(config, workload, RoundRobinPolicy(), network, compute).run(rate)
        save_run(out / f"rate_{rate:g}", config, workload, network, compute, result,
                 {"disturbances_enabled": False, "seed": config["seed"]})
        summaries.append(result.summary)
    frame = pd.DataFrame(summaries)
    baseline_q = max(float(frame.iloc[0].mean_queue_wait), 1e-6)
    baseline_p95 = max(float(frame.iloc[0].p95_e2e), 1e-6)
    saturated = frame[(frame.mean_utilization >= float(scan["utilization_threshold"])) |
                      ((frame.mean_queue_wait >= baseline_q * float(scan["queue_wait_growth_factor"])) &
                       (frame.p95_e2e >= baseline_p95 * float(scan["p95_growth_factor"])))]
    lambda_sat = float(saturated.iloc[0].arrival_rate if not saturated.empty else frame.iloc[-1].arrival_rate)
    frame.to_csv(out / "capacity_scan.csv", index=False)
    (out / "lambda_sat.json").write_text(json.dumps({"lambda_sat": lambda_sat}, indent=2), encoding="utf-8")
    return lambda_sat, frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="outputs/capacity_scan")
    args = parser.parse_args()
    value, frame = run_capacity_scan(load_config(args.config), args.output_dir)
    print(frame.to_string(index=False))
    print(f"lambda_sat={value:g} tasks/s")


if __name__ == "__main__":
    main()
