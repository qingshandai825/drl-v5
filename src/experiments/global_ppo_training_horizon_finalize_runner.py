from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.experiments import global_ppo_training_horizon_finalize as finalizer
from src.experiments import global_ppo_training_horizon_scan as scan


def _gaps(development: pd.DataFrame) -> pd.DataFrame:
    random_row = development[development.policy.eq("uniform_random")].iloc[0]
    greedy_row = development[development.policy.eq("batch_aware_greedy")].iloc[0]
    rows = []
    for horizon in scan.HORIZONS:
        ppo = development[development.policy.eq("ppo") & development.horizon.eq(horizon)].iloc[0]
        rows.append({
            "horizon": horizon,
            "goodput_gap_closure": (
                (ppo.slo_goodput_mean - random_row.slo_goodput_mean)
                / (greedy_row.slo_goodput_mean - random_row.slo_goodput_mean)),
            "violation_gap_closure": (
                (random_row.violation_rate_mean - ppo.violation_rate_mean)
                / (random_row.violation_rate_mean - greedy_row.violation_rate_mean)),
            "p99_gap_closure": (
                (random_row.p99_e2e_mean - ppo.p99_e2e_mean)
                / (random_row.p99_e2e_mean - greedy_row.p99_e2e_mean)),
        })
    return pd.DataFrame(rows)


def run(output_dir: str):
    output = Path(output_dir)
    development = finalizer.rebuild_development(output)
    gaps = _gaps(development)
    gaps.to_csv(output / "gap_closure.csv", index=False)
    finalizer.checkpoint_manifest(output)
    config_source = json.loads(pd.read_csv(output / "horizon_config.csv").iloc[0].ppo_config_json)
    validation = pd.read_csv(output / "horizon_validation_summary.csv")
    fixed_validation = pd.read_csv(output / "replica_horizon_validation.csv")
    synthetic = pd.read_csv(output / "synthetic_sensitivity.csv")
    real = pd.read_csv(output / "in_distribution_sensitivity.csv")
    updates = pd.read_csv(output / "update_magnitude.csv")
    return scan.verdict_and_report(
        output, config_source, validation, development, gaps,
        synthetic, real, updates, fixed_validation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/global_ppo_training_horizon_scan")
    args = parser.parse_args()
    print(run(args.output_dir))


if __name__ == "__main__":
    main()
