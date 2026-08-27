from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments.capacity_scan import run_rr_reference_scan
from src.experiments.common import save_run
from src.experiments.scenarios import SCENARIOS, build_scenario
from src.policies import GreedyPolicy, LeastQueuePolicy, RoundRobinPolicy
from src.policies.ddqn import DDQNPolicy
from src.rl.trainer import DDQNTrainer
from src.workload.trace import generate_workload_trace


def resolve_lambda_ref_rr(config: dict, supplied: float | None = None) -> float:
    if supplied is not None:
        return float(supplied)
    configured = config.get("reference_load", {}).get("lambda_ref_rr")
    if configured is not None:
        return float(configured)
    reference_file = Path("outputs/rr_reference_scan/lambda_ref_rr.json")
    if reference_file.exists():
        return float(json.loads(reference_file.read_text(encoding="utf-8"))["lambda_ref_rr"])
    value, _ = run_rr_reference_scan(config)
    return value


def compare(config: dict, load_ratio: float, output_dir: str | Path,
            lambda_ref_rr: float | None = None, scenario: str = "combined",
            ddqn_model=None, test_seed: int | None = None) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    reference = resolve_lambda_ref_rr(config, lambda_ref_rr)
    actual_rate = reference * float(load_ratio)
    tolerance = float(config.get("reference_load", {}).get("tolerance", 1e-9))
    assert abs(actual_rate - reference * float(load_ratio)) < tolerance
    seed = int(test_seed if test_seed is not None else
               config["experiment"].get("formal_v1", {}).get("test_seed", config["seed"]))
    duration = float(config["experiment"]["warmup_s"] + config["experiment"]["measurement_s"])
    workload = generate_workload_trace(actual_rate, duration, config["workload"]["task_mix"],
                                       config["workload"]["slo_s"], seed)
    network, compute, scenario_meta = build_scenario(config, scenario, seed)
    if ddqn_model is None:
        trainer = DDQNTrainer(config)
        ddqn_model = trainer.train_curriculum(reference, output / "training")
        trainer.save(output / "training" / "ddqn.pt")
    policies = [RoundRobinPolicy(), LeastQueuePolicy(), GreedyPolicy(),
                DDQNPolicy(config, model=ddqn_model)]
    summaries = []
    expected_hashes = None
    metadata = {**scenario_meta, "lambda_ref_rr": reference, "load_ratio": float(load_ratio),
                "actual_arrival_rate": actual_rate, "test_seed": seed}
    for policy in policies:
        result = Simulator(config, workload, policy, network, compute).run(
            actual_rate, float(load_ratio), reference, scenario)
        assert abs(float(result.summary["actual_arrival_rate"]) - reference * float(load_ratio)) < tolerance
        run_dir = output / policy.name
        save_run(run_dir, config, workload, network, compute, result, metadata)
        manifest = json.loads((run_dir / "trace_manifest.json").read_text(encoding="utf-8"))
        hashes = {k: v for k, v in manifest.items() if k.endswith(".csv")}
        if expected_hashes is None:
            expected_hashes = hashes
        elif hashes != expected_hashes:
            raise RuntimeError("Policy runs did not replay identical evaluation traces")
        summaries.append(result.summary)
    frame = pd.DataFrame(summaries)
    frame.to_csv(output / "summary.csv", index=False)
    (output / "summary.json").write_text(frame.to_json(orient="records", indent=2), encoding="utf-8")
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--load-ratio", required=True, type=float)
    parser.add_argument("--lambda-ref-rr", type=float)
    parser.add_argument("--scenario", choices=SCENARIOS, default="combined")
    parser.add_argument("--test-seed", type=int)
    parser.add_argument("--output-dir")
    args = parser.parse_args()
    output = args.output_dir or f"outputs/compare_{args.scenario}_{args.load_ratio:g}"
    frame = compare(load_config(args.config), args.load_ratio, output, args.lambda_ref_rr,
                    args.scenario, test_seed=args.test_seed)
    columns = ["scenario", "actual_arrival_rate", "policy", "slo_goodput", "violation_rate",
               "p95_e2e", "p99_e2e", "mean_queue_wait"]
    print(frame[columns].to_string(index=False))


if __name__ == "__main__":
    main()
