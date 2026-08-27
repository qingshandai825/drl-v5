from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.experiments.compare_policies import compare, resolve_lambda_ref_rr
from src.experiments.formal_v1 import _generate_report
from src.policies.ddqn import DDQNPolicy


def run_msl(config: dict, formal_dir: str | Path = "outputs/formal_v1", force: bool = False) -> pd.DataFrame:
    output = Path(formal_dir)
    formal = config["experiment"]["formal_v1"]
    reference = resolve_lambda_ref_rr(config)
    model = DDQNPolicy(config, checkpoint=output / "ddqn.pt").model
    scenario = str(formal["msl_scenario"])
    seed = int(formal["test_seed"])
    frames = []
    for rate in map(float, formal["msl_rates"]):
        ratio = rate / reference
        run_dir = output / "msl" / scenario / f"rate_{rate:g}"
        summary_file = run_dir / "summary.csv"
        if summary_file.exists() and not force:
            frame = pd.read_csv(summary_file)
        else:
            frame = compare(config, ratio, run_dir, reference, scenario, model, seed)
        frames.append(frame)
    runs = pd.concat(frames, ignore_index=True)
    runs.to_csv(output / "msl_sweep.csv", index=False)
    threshold = float(formal["slo_satisfaction_threshold"])
    max_drain = float(formal["max_drain_s"])
    rates = list(map(float, formal["msl_rates"]))
    rows = []
    for policy, group in runs.groupby("policy"):
        sustainable = group[((1.0 - group.violation_rate) >= threshold) &
                            group.drained.astype(bool) & (group.drain_time <= max_drain)]
        value = float(sustainable.actual_arrival_rate.max()) if not sustainable.empty else float("nan")
        rows.append({"scenario": scenario, "policy": policy,
                     "maximum_sustainable_load": value,
                     "slo_satisfaction_threshold": threshold, "max_drain_s": max_drain,
                     "below_scan_min": bool(sustainable.empty),
                     "censored_at_max_rate": bool(not sustainable.empty and value == max(rates))})
    msl = pd.DataFrame(rows)
    msl.to_csv(output / "maximum_sustainable_load.csv", index=False)
    validation = json.loads((output / "validation" / "summary.json").read_text(encoding="utf-8"))
    _generate_report(output, reference, config, pd.read_csv(output / "formal_summary.csv"),
                     pd.read_csv(output / "formal_node_results.csv"),
                     pd.read_csv(output / "assignment_behavior.csv"), msl,
                     pd.read_csv(output / "training" / "training_log.csv"), validation)
    return msl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--formal-dir", default="outputs/formal_v1")
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    print(run_msl(load_config(args.config), args.formal_dir, args.force).to_string(index=False))


if __name__ == "__main__":
    main()
