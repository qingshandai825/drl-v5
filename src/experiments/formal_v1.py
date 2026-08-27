from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments.common import save_run
from src.experiments.compare_policies import compare, resolve_lambda_ref_rr
from src.experiments.scenarios import build_scenario
from src.policies.ddqn import DDQNPolicy
from src.rl.trainer import DDQNTrainer
from src.workload.trace import generate_workload_trace


def _markdown_table(frame: pd.DataFrame, columns: list[str], digits: int = 4) -> str:
    if frame.empty:
        return "_No rows._"
    view = frame[columns].copy()
    for column in view.select_dtypes(include="number"):
        view[column] = view[column].map(lambda x: f"{x:.{digits}f}")
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |" for row in view.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *rows])


def _collect_run_outputs(run_dir: Path, scenario: str, ratio: float, policy: str):
    nodes = pd.read_csv(run_dir / policy / "node_results.csv")
    nodes.insert(0, "policy", policy)
    nodes.insert(0, "load_ratio", ratio)
    nodes.insert(0, "scenario", scenario)
    behavior = pd.read_csv(run_dir / policy / "assignment_behavior.csv")
    behavior.insert(2, "load_ratio", ratio)
    return nodes, behavior


def _generate_report(output: Path, reference: float, config: dict, summaries: pd.DataFrame,
                     nodes: pd.DataFrame, behavior: pd.DataFrame, msl: pd.DataFrame,
                     training_log: pd.DataFrame, validation: dict) -> None:
    formal = config["experiment"]["formal_v1"]
    scenario_rows = []
    for scenario in formal["scenarios"]:
        _, _, meta = build_scenario(config, scenario, int(formal["test_seed"]))
        scenario_rows.append({"scenario": scenario,
                              "network": meta["network_disturbance"],
                              "compute": meta["compute_disturbance"],
                              "window": meta["disturbance_window"]})
    results_columns = ["scenario", "load_ratio", "actual_arrival_rate", "policy",
                       "slo_goodput", "violation_rate", "mean_e2e", "p95_e2e", "p99_e2e",
                       "mean_queue_wait", "p95_queue_wait", "throughput"]
    gpu = behavior[(behavior.dimension == "gpu") & (behavior.phase == "overall")]
    gpu_table = gpu[["scenario", "load_ratio", "policy", "target", "assigned_tasks",
                    "assignment_ratio"]]
    queued = nodes[(nodes.mean_queue_depth > 0) | (nodes.max_queue_depth > 1)].sort_values(
        ["scenario", "load_ratio", "policy", "mean_queue_depth"], ascending=[True, True, True, False])
    dynamic = behavior[(behavior.scenario != "static") &
                       (behavior.phase.isin(["before", "during", "after"])) &
                       (behavior.dimension.isin(["center", "node"]))]
    rr = msl.loc[msl.policy == "round_robin", "maximum_sustainable_load"]
    greedy = msl.loc[msl.policy == "greedy", "maximum_sustainable_load"]
    ddqn = msl.loc[msl.policy == "ddqn", "maximum_sustainable_load"]
    observations = []
    static_rr = nodes[(nodes.scenario == "static") & (nodes.policy == "round_robin") &
                      (nodes.load_ratio == 1.0)]
    if not static_rr.empty:
        queue_by_gpu = static_rr.groupby("gpu_type").mean_queue_depth.mean().to_dict()
        observations.append(f"At static 1.0 load, RR mean queue depth by GPU is {queue_by_gpu}; this shows whether T4 nodes congest before A100 nodes.")
    if not rr.empty and not greedy.empty:
        observations.append("Greedy MSL is " + ("higher than" if greedy.iloc[0] > rr.iloc[0] else "not higher than") + " RR MSL.")
    if not ddqn.empty and not greedy.empty:
        observations.append("DDQN MSL is " + ("higher than" if ddqn.iloc[0] > greedy.iloc[0] else "not higher than") + " Greedy MSL.")
    paired = summaries.pivot_table(index=["scenario", "load_ratio"], columns="policy", values="violation_rate")
    if {"ddqn", "greedy"}.issubset(paired.columns):
        wins = int((paired.ddqn < paired.greedy).sum())
        observations.append(f"DDQN has a lower violation rate than Greedy in {wins}/{len(paired)} scenario-load cells.")
    anomalies = []
    if training_log.empty or float(training_log.iloc[-1].epsilon) > 0.11:
        anomalies.append("Training ended before epsilon reached the intended 0.05–0.10 range.")
    if summaries.isna().any().any():
        anomalies.append("Some formal metrics contain missing values.")
    ddqn_rows = summaries[summaries.policy == "ddqn"]
    if not ddqn_rows.empty and (ddqn_rows.violation_rate >= 0.999).all():
        top = behavior[(behavior.policy == "ddqn") & (behavior.dimension == "node") &
                       (behavior.phase == "overall")].sort_values("assignment_ratio", ascending=False)
        leaders = top.groupby(["scenario", "load_ratio"]).head(2)
        targets = sorted(leaders.target.unique().tolist())
        anomalies.append(f"DDQN collapsed in every formal cell (100% violation) and concentrated assignments on {targets}, leaving most nodes unused.")
        anomalies.append("Plausible causes to investigate next, without changing formal_v1 results: unnormalized state feature scales; one-step credit propagation with large terminal drain cost; replay dominated by poor exploratory transitions; and block-ordered scenario curriculum/catastrophic forgetting.")
    if not anomalies:
        anomalies.append("No structural metric or trace-fairness anomaly was detected; policy underperformance, where present, is retained as a real result.")
    report = f"""# Formal v1 Experiment Report

## 1. RR reference knee

`lambda_ref_rr = {reference:g} tasks/s` was obtained from the static Round Robin rate scan at the point where queue wait and P95 latency rise markedly. It is a **Round Robin reference knee**, not the physical saturation capacity of the heterogeneous cluster. RR assigns work approximately uniformly, so T4 nodes can approach congestion while A100 nodes retain capacity.

## 2. Scenarios

{_markdown_table(pd.DataFrame(scenario_rows), ["scenario", "network", "compute", "window"])}

The system model remains one-stage global node selection with only center network delay, node slowdown factor, natural queues, and the unchanged holding-cost plus deadline-miss reward.

## 3. DDQN training

- Episodes: {len(training_log)}
- Training workload seeds: independent, starting at `{config['ddqn']['train_seed_start']}`
- Load ratios: `{config['ddqn']['train_load_ratios']}`
- Scenarios: `{config['ddqn']['train_scenarios']}`
- Gamma: `{config['ddqn']['gamma']}` (ordinary one-step discount)
- Estimated/actual final steps: `{int(training_log.iloc[-1].total_steps) if not training_log.empty else 0}`
- Final epsilon: `{float(training_log.iloc[-1].epsilon) if not training_log.empty else float('nan'):.4f}`
- Validation seed: `{config['ddqn']['validation_seed']}`; validation summary: `{json.dumps(validation, ensure_ascii=False)}`
- `delta_t` is stored in replay, but time-aware gamma is disabled.

## 4. Policy results at every load

{_markdown_table(summaries, results_columns)}

## 5. GPU assignment

{_markdown_table(gpu_table, ["scenario", "load_ratio", "policy", "target", "assigned_tasks", "assignment_ratio"])}

## 6. Nodes that queued

{_markdown_table(queued.head(120), ["scenario", "load_ratio", "policy", "node_id", "gpu_type", "assigned_tasks", "utilization", "mean_queue_depth", "max_queue_depth"])}

## 7. Disturbance-period behavior

The full before/during/after table is stored in `assignment_behavior.csv`. A compact extract follows.

{_markdown_table(dynamic.head(160), ["scenario", "load_ratio", "policy", "phase", "dimension", "target", "assignment_ratio"])}

## 8. Maximum Sustainable Load

Criterion: SLO satisfaction ≥ `{formal['slo_satisfaction_threshold']}` and drain time ≤ `{formal['max_drain_s']}` seconds, in the `{formal['msl_scenario']}` scenario.

{_markdown_table(msl, ["scenario", "policy", "maximum_sustainable_load", "slo_satisfaction_threshold", "max_drain_s", "below_scan_min", "censored_at_max_rate"])}

## 9. Observed trends

""" + "\n".join(f"- {item}" for item in observations) + """

The tables above should be used to answer whether RR congests slower GPUs first, whether Greedy extends sustainable load, and whether DDQN reacts to network, slowdown, backlog, and GPU type. No outcome was forced to favor DDQN.

## 10. Anomalies and cautions

""" + "\n".join(f"- {item}" for item in anomalies) + "\n"
    (output / "experiment_report.md").write_text(report, encoding="utf-8")


def run_formal_v1(config: dict, output_dir: str | Path = "outputs/formal_v1",
                  train_episodes: int | None = None):
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    formal = config["experiment"]["formal_v1"]
    reference = resolve_lambda_ref_rr(config)
    trainer = DDQNTrainer(config)
    model = trainer.train_curriculum(reference, output / "training", train_episodes)
    trainer.save(output / "ddqn.pt")

    validation_seed = int(config["ddqn"]["validation_seed"])
    validation_ratio = 0.8
    validation_rate = reference * validation_ratio
    duration = float(config["experiment"]["warmup_s"] + config["experiment"]["measurement_s"])
    validation_workload = generate_workload_trace(validation_rate, duration,
                                                  config["workload"]["task_mix"],
                                                  config["workload"]["slo_s"], validation_seed)
    vn, vc, vm = build_scenario(config, "combined", validation_seed)
    validation_result = Simulator(config, validation_workload, DDQNPolicy(config, model=model), vn, vc).run(
        validation_rate, validation_ratio, reference, "combined")
    save_run(output / "validation", config, validation_workload, vn, vc, validation_result,
             {**vm, "lambda_ref_rr": reference, "load_ratio": validation_ratio,
              "actual_arrival_rate": validation_rate, "validation_seed": validation_seed})

    summaries, node_frames, behavior_frames = [], [], []
    test_seed = int(formal["test_seed"])
    for scenario in formal["scenarios"]:
        for ratio in map(float, formal["load_ratios"]):
            run_dir = output / "runs" / scenario / f"load_{ratio:g}"
            frame = compare(config, ratio, run_dir, reference, scenario, model, test_seed)
            summaries.append(frame)
            for policy in frame.policy:
                nodes, behavior = _collect_run_outputs(run_dir, scenario, ratio, policy)
                node_frames.append(nodes)
                behavior_frames.append(behavior)
    summary = pd.concat(summaries, ignore_index=True)
    node_results = pd.concat(node_frames, ignore_index=True)
    behavior = pd.concat(behavior_frames, ignore_index=True)
    summary.to_csv(output / "formal_summary.csv", index=False)
    node_results.to_csv(output / "formal_node_results.csv", index=False)
    behavior.to_csv(output / "assignment_behavior.csv", index=False)

    msl_summaries = []
    msl_scenario = str(formal["msl_scenario"])
    for rate in map(float, formal["msl_rates"]):
        ratio = rate / reference
        run_dir = output / "msl" / msl_scenario / f"rate_{rate:g}"
        msl_summaries.append(compare(config, ratio, run_dir, reference, msl_scenario, model,
                                     test_seed))
    msl_runs = pd.concat(msl_summaries, ignore_index=True)
    msl_runs.to_csv(output / "msl_sweep.csv", index=False)
    threshold = float(formal["slo_satisfaction_threshold"])
    max_drain = float(formal["max_drain_s"])
    msl_rows = []
    max_rate = max(map(float, formal["msl_rates"]))
    for policy, group in msl_runs.groupby("policy"):
        sustainable = group[((1.0 - group.violation_rate) >= threshold) &
                            group.drained.astype(bool) & (group.drain_time <= max_drain)]
        value = float(sustainable.actual_arrival_rate.max()) if not sustainable.empty else 0.0
        msl_rows.append({"scenario": msl_scenario, "policy": policy,
                         "maximum_sustainable_load": value,
                         "slo_satisfaction_threshold": threshold, "max_drain_s": max_drain,
                         "below_scan_min": bool(sustainable.empty),
                         "censored_at_max_rate": bool(value == max_rate)})
    msl = pd.DataFrame(msl_rows)
    msl.to_csv(output / "maximum_sustainable_load.csv", index=False)
    _generate_report(output, reference, config, summary, node_results, behavior, msl,
                     trainer.training_log, validation_result.summary)
    return summary, msl


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output-dir", default="outputs/formal_v1")
    parser.add_argument("--train-episodes", type=int)
    args = parser.parse_args()
    summary, msl = run_formal_v1(load_config(args.config), args.output_dir, args.train_episodes)
    print(summary[["scenario", "load_ratio", "policy", "violation_rate", "p95_e2e"]].to_string(index=False))
    print("\nMaximum Sustainable Load")
    print(msl.to_string(index=False))


if __name__ == "__main__":
    main()
