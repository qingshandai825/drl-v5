from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.global_batch_aware_ppo_diagnosis import (
    TrackedBatchAwareGreedy, _mean_ci,
)
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwarePPOPolicy
from src.policies.queue_lyapunov_safety_filter import (
    SafetyFilterConfig, SafetyFilteredPPOPolicy, SnapshotRecordingPolicy,
)
from src.rl.global_batch_aware_ppo_trainer import (
    FORMAL_FROZEN_TEST_SEEDS, GLOBAL_DEVELOPMENT_TEST_SEEDS,
    SafeReorderGlobalSimulator,
)
from src.workload.trace import generate_workload_trace


RATE = 260.0
SCENARIO = "combined"
# The Combined-260 P99 explosion is replica-3-specific and lives in the
# gradient-clipping-isolation experiment (the horizon-scan replica-3 checkpoint
# was trained on Static-260 only and generalizes cleanly to Combined-260). This
# frozen replica-3 checkpoint reproduces the documented explosion (p99 ~6-11 s,
# max queue depth up to ~550) and is the object the safety filter must fix.
DEFAULT_CHECKPOINT = Path(
    "outputs/global_ppo_gradient_clipping_isolation/"
    "joint_clip_current_replica_3_horizon_72.pt")
WARMUP_S = 5.0
MEASUREMENT_S = 20.0
DURATION = 25.0
WINDOWS = {"network": [8.0, 16.0], "compute": [8.0, 16.0]}
N_NODES = 9
LAMBDA_REF_RR = 180.0

# Threshold labels -> SafetyFilterConfig overrides. max_normalized_backlog is
# expressed in SLO-windows of committed drain time (committed_backlog / slo_s).
THRESHOLDS = {
    "loose": {"max_normalized_backlog": 2.0},
    "medium": {"max_normalized_backlog": 1.0},
    "tight": {"max_normalized_backlog": 0.5},
}
OPERATING_THRESHOLD = "medium"

SCAN_SEEDS = tuple(GLOBAL_DEVELOPMENT_TEST_SEEDS[:5])   # 73001..73005
ABLATION_SEEDS = tuple(GLOBAL_DEVELOPMENT_TEST_SEEDS[5:])  # 73006..73010
FINAL_SEEDS = tuple(sorted(FORMAL_FROZEN_TEST_SEEDS))  # 100001..100010

PRIMARY_METRICS = ("slo_goodput", "violation_rate", "p95_e2e", "p99_e2e",
                   "mean_queue_wait", "mean_queue_depth", "max_queue_depth")
DECISION_METRICS = ("intervention_rate", "mean_continuous_intervention",
                    "max_continuous_intervention", "positive_lyapunov_drift_ratio",
                    "max_normalized_backlog", "over_threshold_decision_fraction",
                    "mean_delta_L_chosen", "max_delta_L_chosen")


def _experiment_config(base: dict, checkpoint: Path) -> tuple[dict, dict]:
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "ppo" not in payload:
        raise ValueError("Checkpoint does not contain the frozen PPO config")
    cfg = clone_config(base)
    cfg["ppo"].update(copy.deepcopy(payload["ppo"]))
    cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    return cfg, payload


def _evaluation_config(config: dict) -> tuple[dict, float]:
    cfg = clone_config(config)
    cfg["experiment"]["warmup_s"] = WARMUP_S
    cfg["experiment"]["measurement_s"] = MEASUREMENT_S
    return cfg, DURATION


def _smoke_config(config: dict) -> tuple[dict, float]:
    cfg = clone_config(config)
    cfg["experiment"]["warmup_s"] = 1.0
    cfg["experiment"]["measurement_s"] = 3.0
    return cfg, 4.0


def _greedy_policy() -> SnapshotRecordingPolicy:
    return SnapshotRecordingPolicy("batch_aware_greedy", TrackedBatchAwareGreedy())


def _filtered_ppo_policy(cfg: dict, checkpoint: Path, mode: str, seed: int,
                         thresholds: dict) -> SafetyFilteredPPOPolicy:
    inner = GlobalBatchAwarePPOPolicy(
        cfg, checkpoint=checkpoint, deterministic=False,
        sampling_seed=seed + 300000, horizon_s=DURATION)
    return SafetyFilteredPPOPolicy(
        inner, TrackedBatchAwareGreedy(), SafetyFilterConfig(mode=mode, **thresholds))


def _contiguous_lengths(mask: np.ndarray) -> list[int]:
    lengths, run = [], 0
    for value in mask:
        if value:
            run += 1
        elif run:
            lengths.append(run)
            run = 0
    if run:
        lengths.append(run)
    return lengths


def _series_metrics(times, lyapunov, max_nb, over_threshold, intervened) -> dict:
    times = list(times); lyapunov = list(lyapunov)
    max_nb = list(max_nb); over_threshold = list(over_threshold)
    intervened = list(intervened)
    n = len(times)
    if n == 0:
        return {key: np.nan for key in DECISION_METRICS}
    drift = float(np.mean(np.diff(np.asarray(lyapunov, float)) > 0)) if n > 1 else np.nan
    lengths = _contiguous_lengths(np.asarray(intervened, bool))
    return {
        "intervention_rate": float(np.mean(intervened)),
        "mean_continuous_intervention": float(np.mean(lengths)) if lengths else 0.0,
        "max_continuous_intervention": float(max(lengths)) if lengths else 0.0,
        "positive_lyapunov_drift_ratio": drift,
        "max_normalized_backlog": float(np.nanmax(np.asarray(max_nb, float))),
        "over_threshold_decision_fraction": float(np.mean(over_threshold)),
        "mean_delta_L_chosen": np.nan,
        "max_delta_L_chosen": np.nan,
    }


def _node_nb(record: dict, index: int) -> float:
    return float(record.get(f"node_{index}_normalized_backlog", np.nan))


def _decision_metrics(decision_log: list[dict]) -> dict:
    measured = [d for d in decision_log if d.get("measurement_eligible")]
    times = [d["time"] for d in measured]
    lyapunov = [d["L_before"] for d in measured]
    max_nb = [np.nanmax([_node_nb(d, i) for i in range(N_NODES)]) for d in measured]
    over = [bool(d["any_node_over_threshold"]) for d in measured]
    intervened = [bool(d["intervened"]) for d in measured]
    metrics = _series_metrics(times, lyapunov, max_nb, over, intervened)
    delta = np.asarray([d["delta_L_chosen"] for d in measured], float)
    metrics["mean_delta_L_chosen"] = float(delta.mean()) if len(delta) else np.nan
    metrics["max_delta_L_chosen"] = float(delta.max()) if len(delta) else np.nan
    return metrics


def _snapshot_metrics(records: list[dict]) -> dict:
    measured = [r for r in records if r.get("measurement_eligible")]
    times = [r["time"] for r in measured]
    lyapunov = [r["L"] for r in measured]
    max_nb = [max(node["normalized_backlog"] for node in r["nodes"]) for r in measured]
    over = [any(node["normalized_backlog"] >= 1.0 for node in r["nodes"]) for r in measured]
    intervened = [False] * len(measured)
    return _series_metrics(times, lyapunov, max_nb, over, intervened)


def _policy_metrics(policy) -> dict:
    if isinstance(policy, SafetyFilteredPPOPolicy):
        return _decision_metrics(policy.decision_log)
    if isinstance(policy, SnapshotRecordingPolicy):
        return _snapshot_metrics(policy.records)
    return {key: np.nan for key in DECISION_METRICS}


def _row(result, policy, metadata: dict, cfg: dict) -> dict:
    return {
        **result.summary, **metadata,
        "episodic_return": (-float(cfg["reward"]["alpha"]) * result.holding_cost
                            - float(cfg["reward"]["beta"]) * result.deadline_misses),
        **_policy_metrics(policy),
    }


def _intervention_state_analysis(decision_log: list[dict]) -> pd.DataFrame:
    measured = [d for d in decision_log if d.get("measurement_eligible")]
    intervened = [d for d in measured if d["intervened"]]
    rows = []
    for d in intervened:
        ppo, executed = d["ppo_action"], d["executed_action"]
        rows.append({
            "reason": d["reason"],
            "ppo_node": f"N{ppo + 1}",
            "executed_node": f"N{executed + 1}",
            "ppo_normalized_backlog": _node_nb(d, ppo),
            "executed_normalized_backlog": _node_nb(d, executed),
            "ppo_delta_L": float(d.get(f"node_{ppo}_delta_L", np.nan)),
            "executed_delta_L": float(d.get(f"node_{executed}_delta_L", np.nan)),
            "ppo_greedy_cost": float(d.get(f"node_{ppo}_greedy_cost", np.nan)),
            "executed_greedy_cost": float(d.get(f"node_{executed}_greedy_cost", np.nan)),
            "ppo_network_delay": float(d.get(f"node_{ppo}_network_delay", np.nan)),
            "executed_network_delay": float(d.get(f"node_{executed}_network_delay", np.nan)),
            "ppo_probability": float(d.get(f"node_{ppo}_prob", np.nan)),
        })
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    frame = pd.DataFrame(rows)
    over_route = (frame.groupby("ppo_node", as_index=False)
                  .agg(interventions=("ppo_probability", "size")))
    over_route = over_route.sort_values("interventions", ascending=False)
    return frame, over_route


def _run_block(cfg: dict, checkpoint: Path, seeds, duration: float,
               policy_specs: list[tuple[str, str, dict]]):
    """Run a paired block: every policy on every seed with identical workload/trace."""
    rows = []
    for seed in seeds:
        workload = generate_workload_trace(
            RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        network, compute, _ = build_scenario(
            cfg, SCENARIO, seed + 200000, WINDOWS)
        for policy_name, mode, thresholds in policy_specs:
            if policy_name == "greedy":
                policy = _greedy_policy()
            else:
                policy = _filtered_ppo_policy(
                    cfg, checkpoint, mode, seed, thresholds)
            simulator = SafeReorderGlobalSimulator(
                cfg, workload, policy, network, compute)
            result = simulator.run(RATE, None, LAMBDA_REF_RR, SCENARIO)
            rows.append(_row(result, policy, {
                "policy": policy_name, "mode": mode,
                "threshold": (thresholds.get("max_normalized_backlog")
                              if policy_name == "enforce" else np.nan),
                "environment_seed": seed, "scenario": SCENARIO,
                "arrival_rate": RATE,
            }, cfg))
        print(f"Paired block seed {seed} complete", flush=True)
    return pd.DataFrame(rows)


def _policy_summary(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    metrics = PRIMARY_METRICS + DECISION_METRICS
    for keys, group in raw.groupby(["policy", "mode", "threshold"], sort=False,
                                   dropna=False):
        row = {"policy": keys[0], "mode": keys[1], "threshold": keys[2],
               "seeds": int(group.environment_seed.nunique())}
        for metric in metrics:
            mean, ci = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95"] = ci
        rows.append(row)
    return pd.DataFrame(rows)


def _paired_diff(raw: pd.DataFrame, left: str, right: str) -> pd.DataFrame:
    metrics = PRIMARY_METRICS + DECISION_METRICS
    keys = ["environment_seed"]
    left_rows = raw[raw.policy == left]
    right_rows = raw[raw.policy == right]
    merged = left_rows[keys + list(metrics)].merge(
        right_rows[keys + list(metrics)], on=keys, suffixes=("_left", "_right"))
    rows = []
    for metric in metrics:
        values = merged[f"{metric}_left"] - merged[f"{metric}_right"]
        mean, ci = _mean_ci(values)
        rows.append({"left": left, "right": right, "metric": metric,
                     "paired_seeds": len(merged), "mean_paired_difference": mean,
                     "ci95": ci, "ci95_lower": mean - ci, "ci95_upper": mean + ci})
    return pd.DataFrame(rows)


def _markdown(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "(empty)"
    columns = list(frame.columns)
    lines = ["| " + " | ".join(str(c) for c in columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{v:.6f}" if isinstance(v, float) and np.isfinite(v) else str(v)
            for v in values) + " |")
    return "\n".join(lines)


def _report(output: Path, cfg: dict, config_source: dict, scan: pd.DataFrame,
            scan_summary: pd.DataFrame, ablation: pd.DataFrame,
            ablation_summary: pd.DataFrame, final: pd.DataFrame,
            final_summary: pd.DataFrame, paired: pd.DataFrame,
            intervention_analysis: pd.DataFrame, over_route: pd.DataFrame) -> dict:
    scan_p99 = scan_summary[scan_summary["mode"] == "enforce"][
        ["threshold", "p99_e2e_mean", "slo_goodput_mean", "intervention_rate_mean",
         "max_normalized_backlog_mean"]].sort_values("threshold")
    off_final = final_summary[final_summary.policy == "off"].iloc[0]
    enf_final = final_summary[final_summary.policy == "enforce"].iloc[0]
    greedy_final = final_summary[final_summary.policy == "greedy"].iloc[0]
    p99_reduction = off_final.p99_e2e_mean - enf_final.p99_e2e_mean
    maxq_reduction = off_final.max_queue_depth_mean - enf_final.max_queue_depth_mean
    goodput_delta = enf_final.slo_goodput_mean - off_final.slo_goodput_mean
    intervention_rate = enf_final.intervention_rate_mean
    drift_off = off_final.positive_lyapunov_drift_ratio_mean
    drift_enf = enf_final.positive_lyapunov_drift_ratio_mean
    # does enforce merely replicate greedy?
    greedy_gap_goodput = enf_final.slo_goodput_mean - greedy_final.slo_goodput_mean
    greedy_gap_p99 = enf_final.p99_e2e_mean - greedy_final.p99_e2e_mean
    # what survives: ppo gains over greedy in goodput, still present under enforce
    off_vs_greedy_goodput = off_final.slo_goodput_mean - greedy_final.slo_goodput_mean
    enf_vs_greedy_goodput = enf_final.slo_goodput_mean - greedy_final.slo_goodput_mean
    if not intervention_analysis.empty:
        ppo_nb = float(intervention_analysis.ppo_normalized_backlog.mean())
        exec_nb = float(intervention_analysis.executed_normalized_backlog.mean())
        ppo_prob = float(intervention_analysis.ppo_probability.mean())
    else:
        ppo_nb = exec_nb = ppo_prob = np.nan
    top_nodes = over_route.head(3).to_dict("records") if over_route is not None and not over_route.empty else []
    flags = {
        "FILTER_REDUCES_P99": bool(p99_reduction > 0),
        "FILTER_REDUCES_MAX_QUEUE": bool(maxq_reduction > 0),
        "ENFORCE_JUST_MIMICS_GREEDY": bool(
            abs(greedy_gap_goodput) < 0.5 and abs(greedy_gap_p99) < 0.01),
        "PPO_GOODPUT_GAIN_SURVIVES_FILTER": bool(
            off_vs_greedy_goodput > 0 and enf_vs_greedy_goodput > 0),
        "CONSECUTIVE_MISROUTING_POSITIVE_FEEDBACK_SUPPORTED": bool(
            intervention_rate > 0.01 and ppo_nb > exec_nb),
    }
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    report = f"""# Frozen PPO + Queue/Lyapunov Safety Filter — Combined-260

## Verdict

""" + "\n".join(f"- `{k} = {v}`" for k, v in flags.items()) + f"""

Frozen checkpoint: `{DEFAULT_CHECKPOINT}`. No PPO retraining, no checkpoint
modification, no reward/observation/weight change. The filter only intercepts
routing actions at inference time.

```json
{json.dumps(config_source, indent=2, sort_keys=True)}
```

## Methodology

- Scenario: `{SCENARIO}`, rate `{RATE:.0f}` tasks/s, warmup {WARMUP_S}s / measurement
  {MEASUREMENT_S}s, disturbance window {WINDOWS['network']}.
- Lyapunov: `L(s) = 0.5 * sum_i (committed_backlog_i / slo_s)^2`; one-step drift
  `delta_L(a) = nb_a*(t1_a/slo) + 0.5*(t1_a/slo)^2`. `committed_backlog` is in
  seconds, so `normalized_backlog` is SLO-windows of committed drain time.
- Fallback: PPO safe -> execute PPO; unsafe -> lowest-greedy-cost safe candidate;
  no safe candidate -> full greedy.
- Threshold scan seeds {list(SCAN_SEEDS)}; paired ablation seeds {list(ABLATION_SEEDS)};
  held-out final seeds {list(FINAL_SEEDS)}. Operating threshold = `{OPERATING_THRESHOLD}`
  (declared a priori as the 1-SLO-window boundary).

## Threshold scan (development seeds)

{_markdown(scan_p99)}

## Paired ablation (development seeds)

{_markdown(ablation_summary[["policy", "slo_goodput_mean", "violation_rate_mean",
    "p99_e2e_mean", "mean_queue_depth_mean", "max_queue_depth_mean",
    "intervention_rate_mean", "positive_lyapunov_drift_ratio_mean"]])}

## Held-out final evaluation

{_markdown(final_summary[["policy", "slo_goodput_mean", "violation_rate_mean",
    "p95_e2e_mean", "p99_e2e_mean", "mean_queue_depth_mean", "max_queue_depth_mean",
    "intervention_rate_mean", "max_continuous_intervention_mean",
    "positive_lyapunov_drift_ratio_mean", "max_normalized_backlog_mean"]])}

## Paired enforce-vs-off differences (final seeds)

{_markdown(paired[["metric", "mean_paired_difference", "ci95"]])}

## Questions

1. **Does the filter reduce P99 / max queue?** P99 reduction vs off = {p99_reduction:+.6f}s,
   max-queue reduction = {maxq_reduction:+.3f} tasks. `FILTER_REDUCES_P99={flags['FILTER_REDUCES_P99']}`.
2. **Is enforce just falling back to greedy?** Intervention rate = {intervention_rate:.4f};
   goodput gap vs greedy = {greedy_gap_goodput:+.6f}, P99 gap = {greedy_gap_p99:+.6f}s.
   `ENFORCE_JUST_MIMICS_GREEDY={flags['ENFORCE_JUST_MIMICS_GREEDY']}`.
3. **Which states trigger mis-routing?** {len(intervention_analysis)} intervened decisions:
   PPO routed into a node with mean normalized backlog {ppo_nb:.4f} (SLO-windows) vs the
   safe greedy fallback at {exec_nb:.4f}; mean PPO confidence on the dangerous node = {ppo_prob:.4f}.
   Most-over-routed nodes: {top_nodes}.
4. **What PPO gains survive?** Off goodput vs greedy = {off_vs_greedy_goodput:+.6f},
   enforce goodput vs greedy = {enf_vs_greedy_goodput:+.6f}.
   `PPO_GOODPUT_GAIN_SURVIVES_FILTER={flags['PPO_GOODPUT_GAIN_SURVIVES_FILTER']}`.
5. **Consecutive-mis-routing -> queue positive feedback?** Enforce drift ratio {drift_enf:.4f}
   vs off {drift_off:.4f}; supported: `{flags['CONSECUTIVE_MISROUTING_POSITIVE_FEEDBACK_SUPPORTED']}`.

## Stop

No PPO retraining, no checkpoint rewrite, no reward/observation/weight/local-controller
change. Only inference-time routing interception, plus threshold interpretation.
"""
    (output / "report.md").write_text(report, encoding="utf-8")
    return flags


def run(base_config: dict, output_dir: str, checkpoint: Path, smoke: bool = False):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    cfg, payload = _experiment_config(base_config, checkpoint)
    config_source = copy.deepcopy(payload["ppo"])
    cfg, duration = (_smoke_config(cfg) if smoke else _evaluation_config(cfg))
    pd.DataFrame([{
        "scenario": SCENARIO, "arrival_rate": RATE, "checkpoint": str(checkpoint),
        "operating_threshold": OPERATING_THRESHOLD,
        "scan_seeds": "|".join(map(str, SCAN_SEEDS)),
        "ablation_seeds": "|".join(map(str, ABLATION_SEEDS)),
        "final_seeds": "|".join(map(str, FINAL_SEEDS)),
        "thresholds": json.dumps(THRESHOLDS, sort_keys=True),
        "ppo_config_json": json.dumps(config_source, sort_keys=True),
    }]).to_csv(output / "experiment_config.csv", index=False)

    if smoke:
        policies = [("greedy", "", {}), ("off", "off", {}),
                    ("observe", "observe", {}),
                    ("enforce", "enforce", THRESHOLDS[OPERATING_THRESHOLD])]
        raw = _run_block(cfg, checkpoint, (ABLATION_SEEDS[0],), duration, policies)
        summary = _policy_summary(raw)
        raw.to_csv(output / "smoke_runs.csv", index=False)
        summary.to_csv(output / "smoke_summary.csv", index=False)
        print(summary.to_string())
        return {"smoke": True, "seeds": list(raw.environment_seed.unique())}

    scan_specs = [("greedy", "", {}), ("off", "off", {})] + [
        ("enforce", "enforce", thresholds) for thresholds in THRESHOLDS.values()]
    scan = _run_block(cfg, checkpoint, SCAN_SEEDS, duration, scan_specs)
    scan.to_csv(output / "threshold_scan_runs.csv", index=False)
    scan_summary = _policy_summary(scan)
    scan_summary.to_csv(output / "threshold_scan_summary.csv", index=False)

    ablation_specs = [("greedy", "", {}), ("off", "off", {}),
                      ("observe", "observe", {}),
                      ("enforce", "enforce", THRESHOLDS[OPERATING_THRESHOLD])]
    ablation = _run_block(cfg, checkpoint, ABLATION_SEEDS, duration, ablation_specs)
    ablation.to_csv(output / "ablation_runs.csv", index=False)
    ablation_summary = _policy_summary(ablation)
    ablation_summary.to_csv(output / "ablation_summary.csv", index=False)

    final_specs = ablation_specs
    final = _run_block(cfg, checkpoint, FINAL_SEEDS, duration, final_specs)
    final.to_csv(output / "final_runs.csv", index=False)
    final_summary = _policy_summary(final)
    final_summary.to_csv(output / "final_summary.csv", index=False)

    paired = _paired_diff(final, "enforce", "off")
    paired.to_csv(output / "paired_enforce_vs_off.csv", index=False)

    # Intervention-state analysis from one held-out enforce run (deterministic
    # given the fixed seed; use the first final seed).
    enforce_policy = _filtered_ppo_policy(
        cfg, checkpoint, "enforce", FINAL_SEEDS[0], THRESHOLDS[OPERATING_THRESHOLD])
    workload = generate_workload_trace(
        RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"],
        FINAL_SEEDS[0])
    network, compute, _ = build_scenario(
        cfg, SCENARIO, FINAL_SEEDS[0] + 200000, WINDOWS)
    SafeReorderGlobalSimulator(cfg, workload, enforce_policy, network, compute).run(
        RATE, None, LAMBDA_REF_RR, SCENARIO)
    intervention_analysis, over_route = _intervention_state_analysis(
        enforce_policy.decision_log)
    if intervention_analysis is not None and not intervention_analysis.empty:
        intervention_analysis.to_csv(output / "intervention_states.csv", index=False)
    if over_route is not None and not over_route.empty:
        over_route.to_csv(output / "over_routed_nodes.csv", index=False)

    flags = _report(output, cfg, config_source, scan, scan_summary, ablation,
                    ablation_summary, final, final_summary, paired,
                    intervention_analysis if not intervention_analysis.empty else pd.DataFrame(),
                    over_route)
    return flags


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir",
                        default="outputs/global_ppo_safety_filter_combined")
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir,
              Path(args.checkpoint), smoke=args.smoke))


if __name__ == "__main__":
    main()
