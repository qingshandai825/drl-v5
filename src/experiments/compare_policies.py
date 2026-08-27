from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments.capacity_scan import run_capacity_scan
from src.experiments.common import save_run
from src.policies import GreedyPolicy, LeastQueuePolicy, RoundRobinPolicy
from src.policies.ddqn import DDQNPolicy
from src.rl.trainer import DDQNTrainer
from src.workload.dynamics import default_compute_trace, default_network_trace
from src.workload.trace import generate_workload_trace, write_workload_trace


def compare(config: dict, load_ratio: float, output_dir: str | Path,
            lambda_sat: float | None = None) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if lambda_sat is None:
        saturation_file = Path("outputs/capacity_scan/lambda_sat.json")
        if saturation_file.exists():
            lambda_sat = float(json.loads(saturation_file.read_text(encoding="utf-8"))["lambda_sat"])
        else:
            lambda_sat, _ = run_capacity_scan(config)
    rate = float(lambda_sat) * float(load_ratio)
    duration = float(config["experiment"]["warmup_s"] + config["experiment"]["measurement_s"])
    workload = generate_workload_trace(rate, duration, config["workload"]["task_mix"],
                                       config["workload"]["slo_s"], int(config["seed"]))
    training_workload = generate_workload_trace(rate, duration, config["workload"]["task_mix"],
                                                config["workload"]["slo_s"], int(config["seed"]) + 100_000)
    network = default_network_trace(config, enabled=True)
    compute = default_compute_trace(config, enabled=True)

    checkpoint = Path(config["ddqn"]["checkpoint"])
    trainer = DDQNTrainer(config)
    model = trainer.train(training_workload, network, compute)
    trainer.save(checkpoint)
    write_workload_trace(training_workload, output / "ddqn_training_workload_trace.csv")
    policies = [RoundRobinPolicy(), LeastQueuePolicy(), GreedyPolicy(), DDQNPolicy(config, model=model)]
    summaries = []
    expected_hashes = None
    for policy in policies:
        result = Simulator(config, workload, policy, network, compute).run(rate, load_ratio)
        run_dir = output / policy.name
        save_run(run_dir, config, workload, network, compute, result,
                 {"lambda_sat": lambda_sat, "load_ratio": load_ratio, "seed": config["seed"]})
        manifest = json.loads((run_dir / "trace_manifest.json").read_text(encoding="utf-8"))
        hashes = {k: v for k, v in manifest.items() if k.endswith(".csv")}
        if expected_hashes is None:
            expected_hashes = hashes
        elif hashes != expected_hashes:
            raise RuntimeError("Policy runs did not replay identical traces")
        summaries.append(result.summary)
    frame = pd.DataFrame(summaries)
    frame.to_csv(output / "summary.csv", index=False)
    (output / "summary.json").write_text(frame.to_json(orient="records", indent=2), encoding="utf-8")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--load-ratio", required=True, type=float)
    parser.add_argument("--lambda-sat", type=float)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    output = args.output_dir or f"outputs/compare_{args.load_ratio:g}"
    frame = compare(load_config(args.config), args.load_ratio, output, args.lambda_sat)
    columns = ["policy", "slo_goodput", "violation_rate", "p95_e2e", "p99_e2e", "mean_queue_wait"]
    print(frame[columns].to_string(index=False))


if __name__ == "__main__":
    main()
