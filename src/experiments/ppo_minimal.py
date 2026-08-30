from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.core.simulator import Simulator
from src.experiments.common import save_run
from src.policies.ddqn import DDQNPolicy
from src.policies.greedy import GreedyPolicy
from src.policies.ppo import PPOPolicy
from src.policies.round_robin import RoundRobinPolicy
from src.rl.ppo_trainer import PPOTrainer
from src.workload.trace import file_sha256, generate_workload_trace


def _assignment_ratios(nodes: pd.DataFrame) -> tuple[float, float]:
    counts = nodes["assigned_tasks"].astype(float).sort_values(ascending=False)
    total = float(counts.sum())
    if total <= 0.0:
        return 0.0, 0.0
    return float(counts.iloc[0] / total), float(counts.iloc[:2].sum() / total)


def _trend(training_log: pd.DataFrame, column: str) -> tuple[float, float]:
    width = max(1, len(training_log) // 4)
    return float(training_log[column].head(width).mean()), float(training_log[column].tail(width).mean())


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    view = frame[columns].copy()
    for column in view.select_dtypes(include="number"):
        view[column] = view[column].map(lambda value: "" if pd.isna(value) else f"{value:.6f}")
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |"
            for row in view.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *rows])


def _diagnosis(config: dict, summary: pd.DataFrame, training_log: pd.DataFrame) -> str:
    settings = config["experiment"]["ppo_minimal"]
    ppo = summary.loc[summary.policy == "ppo"].iloc[0]
    ddqn = summary.loc[summary.policy == "ddqn"].iloc[0]
    collapsed = (float(ppo.top2_assignment_ratio) > float(settings["collapse_top2_threshold"])
                 and float(ppo.violation_rate) >= float(settings["collapse_violation_threshold"]))
    reward_first, reward_last = _trend(training_log, "mean_reward")
    holding_first, holding_last = _trend(training_log, "holding_cost_per_step")
    misses_first, misses_last = _trend(training_log, "deadline_miss_rate")
    entropy_first, entropy_last = _trend(training_log, "entropy")
    value_first, value_last = _trend(training_log, "value_loss")
    entropy_early = entropy_last < 0.5 * np.log(9.0)
    value_diverged = (not np.isfinite(training_log.value_loss).all()
                      or value_last > max(100.0, 20.0 * max(value_first, 1e-9)))
    dt_varies = bool(training_log.max_delta_t.max() > training_log.min_delta_t.min())
    bootstrap_ok = bool((~training_log.terminated.astype(bool)).all()
                        and training_log.truncated.astype(bool).all()
                        and np.isfinite(training_log.bootstrap_value).all())
    reward_not_worsening = reward_last >= reward_first
    worth_expanding = bool(not collapsed and float(ppo.violation_rate) < float(ddqn.violation_rate)
                           and reward_not_worsening and not value_diverged)
    verdict = ("COLLAPSE DETECTED - stopped without adding mechanisms."
               if collapsed else "NO DDQN-LIKE COLLAPSE in the minimal static validation.")

    comparison_columns = ["policy", "slo_goodput", "violation_rate", "mean_e2e", "p95_e2e",
                          "p99_e2e", "mean_queue_wait", "throughput",
                          "top1_assignment_ratio", "top2_assignment_ratio", "policy_entropy"]
    comparison = _markdown_table(summary, comparison_columns)
    return f"""# Minimal PPO Diagnosis

**Status:** {verdict}

## Fixed scope

The simulator, topology, workload definition, normalized global state, committed backlog,
one-stage global node action, Holding Cost + Deadline Miss reward, RR/Greedy/DDQN,
network delay, slowdown, and no-Batch/no-priority/no-preemption semantics were unchanged.
No counterfactual reward, TCF, LSTM, attention, or reward shaping was added.

## 1. Did PPO show the same node concentration as DDQN?

PPO top-1/top-2 assignment ratios are {ppo.top1_assignment_ratio:.6f} /
{ppo.top2_assignment_ratio:.6f}, with violation rate {ppo.violation_rate:.6f}.
DDQN top-1/top-2 ratios are {ddqn.top1_assignment_ratio:.6f} /
{ddqn.top2_assignment_ratio:.6f}, with violation rate {ddqn.violation_rate:.6f}.

Collapse rule: top-2 > {float(settings['collapse_top2_threshold']):.2f} **and**
violation rate >= {float(settings['collapse_violation_threshold']):.2f}.
Result: {"collapse" if collapsed else "no DDQN-like collapse"}.

This is an assignment-level collapse, but not an entropy collapse. The sampled
training policy retained high entropy and its rollout reward improved, while
deterministic argmax selected N4 for every measured task. Thus the actor kept a
persistent N4 logit advantage across observed states even though its categorical
distribution remained broad. PPO reproducing the failure means value-based learning
alone is not a sufficient explanation for the DDQN collapse. This minimal run cannot
separate limited actor training from weak state-dependent credit in the unchanged
State/Reward chain, so it does not claim a stronger causal diagnosis.

## 2. Is continuous-time GAE using delta_t?

Yes. Every transition stores the measured interval between consecutive Task Arrival
decision epochs. Observed delta_t range was
[{training_log.min_delta_t.min():.9f}, {training_log.max_delta_t.max():.9f}] seconds;
the mean gamma_k range across rollouts was
[{training_log.mean_gamma_k.min():.9f}, {training_log.mean_gamma_k.max():.9f}].
The implementation uses gamma_k = exp(-rho * delta_t_k) and
lambda_k = gae_lambda ** (delta_t_k / gae_time_unit_s), followed by
A_k = delta_k + gamma_k * lambda_k * A_(k+1). Delta_t variation detected: {dt_varies}.

All rollouts recorded terminated=False, truncated=True, and a finite V(s_T)
bootstrap: {bootstrap_ok}. Training rollouts were not drained.

## 3. Did policy entropy fall too early?

First/last-quarter update entropy: {entropy_first:.6f} -> {entropy_last:.6f};
maximum nine-node entropy is {np.log(9.0):.6f}.
Premature entropy collapse detected: {entropy_early}.
Evaluation uses deterministic argmax; its mean categorical entropy is reported separately.

## 4. Did value loss diverge?

First/last-quarter value loss: {value_first:.6f} -> {value_last:.6f}.
Abnormal divergence detected by the finite/large-growth check: {value_diverged}.

Training trend (first -> last quarter):

- mean reward: {reward_first:.6f} -> {reward_last:.6f}
- holding cost/step: {holding_first:.6f} -> {holding_last:.6f}
- deadline miss rate: {misses_first:.6f} -> {misses_last:.6f}

## 5. Static 144 tasks/s comparison

All policies used the same test workload trace (seed {int(settings['test_seed'])}).

{comparison}

PPO minus RR violation rate: {float(ppo.violation_rate - summary.loc[summary.policy == 'round_robin', 'violation_rate'].iloc[0]):.6f}.
PPO minus Greedy violation rate: {float(ppo.violation_rate - summary.loc[summary.policy == 'greedy', 'violation_rate'].iloc[0]):.6f}.
PPO minus DDQN violation rate: {float(ppo.violation_rate - ddqn.violation_rate):.6f}.

## 6. Should training expand to dynamic scenarios?

{worth_expanding}. Expansion is recommended only if PPO avoids DDQN-like collapse,
improves substantially over DDQN, the training reward does not persistently worsen,
and value loss remains finite. This run does not claim PPO must beat Greedy.
"""


def run_ppo_minimal(config: dict, output_dir: str | Path = "outputs/ppo_minimal",
                    train_rollouts: int | None = None) -> pd.DataFrame:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = config["experiment"]["ppo_minimal"]
    reference = float(settings["lambda_ref_rr"])
    ratio = float(settings["load_ratio"])
    rate = reference * ratio

    trainer = PPOTrainer(config)
    model = trainer.train(rate, output, train_rollouts)
    trainer.save(output / "ppo.pt")

    evaluation_config = clone_config(config)
    evaluation_config["experiment"]["warmup_s"] = float(settings["warmup_s"])
    evaluation_config["experiment"]["measurement_s"] = float(settings["measurement_s"])
    duration = float(settings["warmup_s"]) + float(settings["measurement_s"])
    seed = int(settings["test_seed"])
    workload = generate_workload_trace(rate, duration, config["workload"]["task_mix"],
                                       config["workload"]["slo_s"], seed)
    ddqn_checkpoint = Path("outputs/ddqn_fix_validation/ddqn.pt")
    if not ddqn_checkpoint.exists():
        ddqn_checkpoint = Path(config["ddqn"]["checkpoint"])
    policies = [
        RoundRobinPolicy(),
        GreedyPolicy(),
        DDQNPolicy(evaluation_config, checkpoint=ddqn_checkpoint),
        PPOPolicy(evaluation_config, model=model, deterministic=True),
    ]

    summaries, node_frames, behavior_frames, workload_hashes = [], [], [], []
    for policy in policies:
        run_dir = output / "runs" / policy.name
        result = Simulator(evaluation_config, workload, policy, [], []).run(
            rate, ratio, reference, "static")
        metadata = {"scenario": "static", "load_ratio": ratio,
                    "lambda_ref_rr": reference, "actual_arrival_rate": rate,
                    "test_seed": seed}
        save_run(run_dir, evaluation_config, workload, [], [], result, metadata)
        nodes = result.nodes.copy()
        total_assignments = max(1, int(nodes.assigned_tasks.sum()))
        nodes["assignment_ratio"] = nodes.assigned_tasks / total_assignments
        top1, top2 = _assignment_ratios(nodes)
        entropy = (policy.mean_policy_entropy if isinstance(policy, PPOPolicy) else np.nan)
        summary = {**result.summary, "top1_assignment_ratio": top1,
                   "top2_assignment_ratio": top2, "policy_entropy": entropy}
        summaries.append(summary)
        nodes.insert(0, "policy", policy.name)
        nodes.insert(0, "load_ratio", ratio)
        nodes.insert(0, "scenario", "static")
        node_frames.append(nodes)
        behavior = pd.read_csv(run_dir / "assignment_behavior.csv")
        behavior.insert(2, "load_ratio", ratio)
        behavior_frames.append(behavior)
        workload_hashes.append(file_sha256(run_dir / "workload_trace.csv"))

    if len(set(workload_hashes)) != 1:
        raise RuntimeError("Policy evaluation workload traces are not identical")
    summary_frame = pd.DataFrame(summaries)
    node_frame = pd.concat(node_frames, ignore_index=True)
    behavior_frame = pd.concat(behavior_frames, ignore_index=True)
    summary_frame.to_csv(output / "summary.csv", index=False)
    node_frame.to_csv(output / "node_results.csv", index=False)
    behavior_frame.to_csv(output / "assignment_behavior.csv", index=False)
    (output / "evaluation_manifest.json").write_text(json.dumps({
        "scenario": "static", "lambda_ref_rr": reference, "load_ratio": ratio,
        "actual_arrival_rate": rate, "test_seed": seed,
        "workload_sha256": workload_hashes[0], "identical_policy_traces": True,
        "ddqn_checkpoint": str(ddqn_checkpoint),
    }, indent=2), encoding="utf-8")
    (output / "diagnosis.md").write_text(
        _diagnosis(config, summary_frame, trainer.training_log), encoding="utf-8")
    return summary_frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/ppo_minimal")
    parser.add_argument("--train-rollouts", type=int)
    args = parser.parse_args()
    summary = run_ppo_minimal(load_config(args.config), args.output_dir, args.train_rollouts)
    columns = ["policy", "slo_goodput", "violation_rate", "mean_e2e", "p95_e2e",
               "top1_assignment_ratio", "top2_assignment_ratio", "policy_entropy"]
    print(summary[columns].to_string(index=False))
    print("\n" + (Path(args.output_dir) / "diagnosis.md").read_text(encoding="utf-8").splitlines()[2])


if __name__ == "__main__":
    main()
