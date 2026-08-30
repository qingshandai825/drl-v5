from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.experiments import global_ppo_training_horizon_scan as scan


METRICS = ("slo_goodput", "violation_rate", "p99_e2e", "mean_queue_wait",
           "mean_queue_depth", "max_queue_depth")


def _mean_ci(values) -> tuple[float, float]:
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    mean = float(values.mean())
    ci = 0.0 if len(values) == 1 else float(1.96 * values.std(ddof=1) / np.sqrt(len(values)))
    return mean, ci


def rebuild_development(output: Path) -> pd.DataFrame:
    raw = pd.read_csv(output / "development_runs.csv")
    parsed = raw.policy.str.extract(r"ppo_r(?P<replica>\d+)_h(?P<horizon>\d+)")
    ppo_mask = parsed.replica.notna()
    raw.loc[ppo_mask, "replica"] = parsed.loc[ppo_mask, "replica"].astype(int)
    raw.loc[ppo_mask, "horizon"] = parsed.loc[ppo_mask, "horizon"].astype(int)
    raw.loc[ppo_mask, "policy"] = "ppo"
    raw.to_csv(output / "development_runs.csv", index=False)
    rows = []
    baseline_names = ("uniform_random", "original_greedy", "batch_aware_greedy")
    for policy in baseline_names:
        group = raw[raw.policy.eq(policy)]
        row = {"policy": policy, "horizon": np.nan, "runs": len(group), "replicas": 0}
        for metric in METRICS:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    for horizon in scan.HORIZONS:
        group = raw[raw.policy.eq("ppo") & raw.horizon.eq(horizon)]
        row = {"policy": "ppo", "horizon": horizon, "runs": len(group),
               "replicas": int(group.replica.nunique())}
        for metric in METRICS:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(output / "horizon_development_summary.csv", index=False)
    return summary


def gap_closure(development: pd.DataFrame) -> pd.DataFrame:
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
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "gap_closure.csv", index=False)
    return frame


def checkpoint_manifest(output: Path) -> None:
    rows = []
    for replica in scan.REPLICAS:
        for horizon in scan.HORIZONS:
            fixed = output / f"replica_{replica}_horizon_{horizon}.pt"
            best = output / f"replica_{replica}_horizon_{horizon}_best_so_far.pt"
            payload = torch.load(best, map_location="cpu", weights_only=True)
            rows.append({
                "replica": replica, "horizon": horizon,
                "fixed_checkpoint": str(fixed), "best_so_far_checkpoint": str(best),
                "best_so_far_selected_rollout": payload["selected_rollout"],
                "best_so_far_validation_return": payload["validation_return"],
            })
    pd.DataFrame(rows).to_csv(output / "checkpoint_manifest.csv", index=False)


def run(output_dir: str):
    output = Path(output_dir)
    development = rebuild_development(output)
    gaps = gap_closure(development)
    checkpoint_manifest(output)
    config_row = pd.read_csv(output / "horizon_config.csv").iloc[0]
    config_source = json.loads(config_row.ppo_config_json)
    validation = pd.read_csv(output / "horizon_validation_summary.csv")
    fixed_validation = pd.read_csv(output / "replica_horizon_validation.csv")
    synthetic = pd.read_csv(output / "synthetic_sensitivity.csv")
    real = pd.read_csv(output / "in_distribution_sensitivity.csv")
    updates = pd.read_csv(output / "update_magnitude.csv")
    return scan.verdict_and_report(output, config_source, validation, development, gaps,
                                   synthetic, real, updates, fixed_validation)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/global_ppo_training_horizon_scan")
    args = parser.parse_args()
    print(run(args.output_dir))


if __name__ == "__main__":
    main()
