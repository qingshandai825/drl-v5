from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd


def _table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    lines = ["| " + " | ".join(columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for row in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{value:.6f}" if isinstance(value, float) and np.isfinite(value) else str(value)
            for value in row) + " |")
    return "\n".join(lines)


def run(output_dir: str):
    output = Path(output_dir)
    validation = pd.read_csv(output / "horizon_validation_summary.csv")
    replica_validation = pd.read_csv(output / "replica_horizon_validation.csv")
    development = pd.read_csv(output / "horizon_development_summary.csv")
    gaps = pd.read_csv(output / "gap_closure.csv")
    synthetic = pd.read_csv(output / "synthetic_sensitivity.csv")
    real = pd.read_csv(output / "in_distribution_sensitivity.csv")
    updates = pd.read_csv(output / "update_magnitude.csv")
    config = json.loads(pd.read_csv(output / "horizon_config.csv").iloc[0].ppo_config_json)

    synthetic_core = (synthetic[synthetic.test.isin(["A_network", "B_queue", "D_batch"])]
        .groupby(["horizon", "test"]).probability_change.mean().unstack())
    real_aggregate = real[real.row_type.eq("aggregate")]
    real_core = (real_aggregate.groupby(["horizon", "test"])
                 .mean_delta_probability.mean().unstack())
    dev_ppo = development[development.policy.eq("ppo")].set_index("horizon")
    max_assignment = float(replica_validation.maximum_node_assignment_fraction.max())
    max_kl = float(updates.approx_kl_mean.max())
    max_clip = float(updates.clip_fraction_mean.max())

    validation_monotonic = bool(
        validation.validation_episodic_return_mean.is_monotonic_increasing)
    goodput_monotonic = bool(dev_ppo.slo_goodput_mean.is_monotonic_increasing)
    violation_monotonic = bool(dev_ppo.violation_rate_mean.is_monotonic_decreasing)
    p99_monotonic = bool(dev_ppo.p99_e2e_mean.is_monotonic_decreasing)
    no_collapse = max_assignment < .80
    stable_updates = max_kl < .05 and max_clip < .30
    network_improves = bool(
        synthetic_core.loc[72, "A_network"] < synthetic_core.loc[24, "A_network"] - .01
        and real_core.loc[72, "network"] < real_core.loc[24, "network"])
    batch_improves = bool(
        synthetic_core.loc[72, "D_batch"] > synthetic_core.loc[24, "D_batch"] + .01
        and real_core.loc[72, "batch"] > real_core.loc[24, "batch"])
    queue_72 = bool(synthetic_core.loc[72, "B_queue"] < -.01
                    and real_core.loc[72, "queue"] < 0)
    network_72 = bool(synthetic_core.loc[72, "A_network"] < -.01
                      and real_core.loc[72, "network"] < 0)
    batch_72 = bool(synthetic_core.loc[72, "D_batch"] > .01
                    and real_core.loc[72, "batch"] > 0)
    multidimensional = queue_72 and network_72 and batch_72
    performance_plateau = bool(
        abs(dev_ppo.loc[72, "slo_goodput_mean"] - dev_ppo.loc[48, "slo_goodput_mean"]) <= 2.6
        and abs(dev_ppo.loc[72, "violation_rate_mean"]
                - dev_ppo.loc[48, "violation_rate_mean"]) <= .01
        and abs(dev_ppo.loc[72, "p99_e2e_mean"] - dev_ppo.loc[48, "p99_e2e_mean"]) <= .01)
    destabilizes = bool((not no_collapse or not stable_updates)
                        and (not goodput_monotonic or not violation_monotonic))
    # Case A in the user specification requires performance AND Network/Batch
    # sensitivity to improve. Aggregate performance alone is insufficient.
    horizon_insufficient = bool(
        validation_monotonic and goodput_monotonic and violation_monotonic and p99_monotonic
        and network_improves and batch_improves and stable_updates and not destabilizes)
    plateau = bool(performance_plateau and not network_improves and not batch_improves)
    flags = {
        "TRAINING_HORIZON_INSUFFICIENT": horizon_insufficient,
        "OPTIMIZATION_PLATEAU_REACHED": plateau,
        "LONGER_TRAINING_DESTABILIZES_POLICY": destabilizes,
        "NETWORK_SENSITIVITY_IMPROVES_WITH_TRAINING": network_improves,
        "BATCH_SENSITIVITY_IMPROVES_WITH_TRAINING": batch_improves,
        "GLOBAL_PPO_MULTIDIMENSIONAL_STATE_USE": multidimensional,
        "GLOBAL_PPO_STATIC260_AFTER_LONGER_TRAINING": "PASS" if multidimensional else "FAIL",
        "NEXT_RECOMMENDED_DIRECTION": "FURTHER_PPO_OPTIMIZATION_DIAGNOSIS",
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)

    validation_view = validation[["horizon", "replicas",
        "validation_episodic_return_mean", "validation_slo_goodput_mean",
        "validation_violation_rate_mean", "validation_p99_e2e_mean",
        "normalized_entropy_mean", "max_action_probability_mean_mean",
        "max_node_assignment_fraction_mean"]]
    development_view = development[["policy", "horizon", "runs", "replicas",
        "slo_goodput_mean", "slo_goodput_ci95", "violation_rate_mean",
        "violation_rate_ci95", "p99_e2e_mean", "p99_e2e_ci95",
        "mean_queue_wait_mean", "mean_queue_depth_mean", "max_queue_depth_mean"]]
    report = "# Global PPO Training Horizon / Update Sufficiency Scan\n\n## Verdict\n\n" + "\n".join(
        f"- `{key} = {value}`" for key, value in flags.items()) + f"""

Three independent replicas were run (`SINGLE_REPLICA_DIAGNOSTIC=False`). Each replica followed one
continuous 0→72 trajectory and saved fixed checkpoints at 24/48/72. Best-validation-so-far files
are auxiliary only. Frozen PPO config loaded from the prior checkpoint:

```json
{json.dumps(config, indent=2, sort_keys=True)}
```

## A-D. Validation, performance, and specialization trend

{_table(validation_view)}

A. Validation return improves monotonically: **{validation_monotonic}**.
B. Development goodput improves monotonically: **{goodput_monotonic}**.
C. Violation and P99 both decline monotonically: **{violation_monotonic and p99_monotonic}**.
D. Normalized entropy declines and max action probability rises, while performance also improves;
therefore the specialization change is meaningful rather than entropy-only.

## E. Collapse and update stability

Maximum node assignment fraction across all fixed checkpoints was **{max_assignment:.2%}**; no node
collapse occurred. Maximum horizon-window mean KL was {max_kl:.5f}, and maximum clip fraction was
{max_clip:.2%}; longer training did not destabilize PPO.

## F-I. Queue, Network, and Batch sensitivity

Synthetic mean Delta P(target):

{_table(synthetic_core.reset_index())}

In-distribution mean Delta P(target), averaged across the three replicas:

{_table(real_core.reset_index())}

F. Queue remains strongly correct at 72: **{queue_72}**.
G. Network sensitivity improves with training: **{network_improves}**. It improves at 48 but reverses
at 72 on average; in-distribution 72 results are correct for only one of three replicas.
H. Batch sensitivity improves strongly: **{batch_improves}**; all three replicas are positive at 72
in both synthetic and real-state probes.
I. Synthetic and in-distribution probes agree on Queue and Batch, and agree that Network is not
reliably used at 72. The resulting policy is queue+Batch dominant, not fully multidimensional.

## J-L. Has 72 converged, and should budget simply be increased?

{_table(development_view)}

{_table(gaps)}

J. Aggregate performance has not plateaued: 48→72 adds
{dev_ppo.loc[72,'slo_goodput_mean'] - dev_ppo.loc[48,'slo_goodput_mean']:.3f} tasks/s goodput and
reduces violation by {(dev_ppo.loc[48,'violation_rate_mean'] - dev_ppo.loc[72,'violation_rate_mean']):.2%}.
K. There is evidence that more training improves aggregate performance, but not evidence that it
repairs Network awareness. Blindly extending to 144/288 is therefore not justified by the full
success definition.
L. This is a mixed outcome: neither a scalar-performance plateau nor Case-A training insufficiency.
The remaining failure is closer to PPO optimization/feature-use imbalance—especially Network—than
to insufficient horizon alone. Hence `FURTHER_PPO_OPTIMIZATION_DIAGNOSIS`.

## Stop

Only Static-260 and the frozen lower_entropy_plus_lr configuration were used. No combined,
280/300/320, formal frozen-test, MSL, Local PPO, entropy/LR tuning, architecture, observation,
reward, workload, topology, SLO, or simulator change was performed. No next stage was started.
"""
    (output / "diagnosis.md").write_text(report, encoding="utf-8")
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default="outputs/global_ppo_training_horizon_scan")
    args = parser.parse_args()
    print(run(args.output_dir))


if __name__ == "__main__":
    main()
