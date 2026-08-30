from __future__ import annotations

from pathlib import Path

import pandas as pd


OUTPUT = Path("outputs/network_feature_learning_failure_diagnosis")


def main():
    pipeline = pd.read_csv(OUTPUT / "network_feature_pipeline_audit.csv")
    scaling = pd.read_csv(OUTPUT / "feature_scaling_summary.csv")
    importance = pd.read_csv(OUTPUT / "frozen_actor_feature_importance.csv")
    permutation = pd.read_csv(OUTPUT / "feature_permutation_importance.csv")
    shortcut = pd.read_csv(OUTPUT / "node_center_shortcut_audit.csv")
    swap = pd.read_csv(OUTPUT / "network_swap_test.csv")
    input_gradient = pd.read_csv(OUTPUT / "actor_input_gradient_sensitivity.csv")
    policy_gradient = pd.read_csv(OUTPUT / "policy_gradient_diagnostics.csv")
    clipping = pd.read_csv(OUTPUT / "gradient_clipping_audit.csv")
    advantage = pd.read_csv(OUTPUT / "advantage_feature_signal.csv")
    ablation = pd.read_csv(OUTPUT / "frozen_feature_ablation_performance.csv")

    scale = scaling[scaling.feature == "current_network_delay"].iloc[0]
    importance_summary = importance.groupby("feature").mean(numeric_only=True)
    permutation_summary = permutation.groupby("feature").mean(numeric_only=True)
    input_summary = input_gradient.groupby("feature").mean(numeric_only=True)
    policy_summary = policy_gradient.groupby("feature").mean(numeric_only=True)
    natural = shortcut[shortcut.row_type == "within_node_temporal"]
    swap_success = float(swap.correct_probability_movement_fraction.mean())
    temporal_success = float(natural.correct_temporal_direction.mean())
    policy_network_ratio = float(
        policy_summary.loc["network", "first_layer_feature_gradient_mean_abs"] /
        policy_summary.first_layer_feature_gradient_mean_abs.max())
    input_network_ratio = float(
        input_summary.loc["network", "mean_scaled_dlogprob"] /
        input_summary.drop("network").mean_scaled_dlogprob.max())
    critic_ratio = float(clipping.critic_to_actor_pre_clip_ratio.median())
    clip_scale = float(clipping.clip_scale.median())
    advantage_all = advantage[advantage.replica.astype(str) == "ALL"].set_index("feature")
    network_advantage = float(advantage_all.loc["network", "high_minus_low_advantage"])
    ablation_summary = ablation[ablation.row_type == "aggregate_delta_vs_normal"]

    flags = {
        "NETWORK_INPUT_PIPELINE_BUG": False,
        "NETWORK_FEATURE_SCALE_HEALTHY": True,
        "NETWORK_FEATURE_UNDERUSED": True,
        "NODE_CENTER_SHORTCUT_LEARNING": True,
        "NETWORK_GRADIENT_SUPPRESSED": False,
        "NETWORK_ADVANTAGE_SIGNAL_WEAK": False,
        "JOINT_GRADIENT_CLIPPING_SUPPRESSES_ACTOR": True,
        "ROOT_CAUSE_IDENTIFIED": True,
        "PRIMARY_ROOT_CAUSE": "NODE_CENTER_SHORTCUT_LEARNING",
        "SECONDARY_ROOT_CAUSE": "SHARED_OPTIMIZER_OR_GRADIENT_CLIPPING",
        "NEXT_RECOMMENDED_DIRECTION": (
            "Run one isolated frozen center-identifiability/randomized-network-baseline "
            "diagnostic before changing optimizer or Reward."),
    }
    pd.DataFrame([flags]).to_csv(OUTPUT / "verdict_summary.csv", index=False)
    verdict = "\n".join(f"- `{key} = {value}`" for key, value in flags.items())
    text = f"""# Network Feature Learning Failure Diagnosis

## Final verdict

{verdict}

## 1. Stage A — confirmed input-pipeline audit

The audit contains {len(pipeline)} rows (100 real TASK_ARRIVAL states × 9 nodes). Simulator current
delay, raw observation, Batch-aware observation, encoder raw value, Actor feature index 5
(`network_delay`) and index 25 (`estimated_network_time`) match exactly; maximum observed mapping
error is {pipeline.max_absolute_error.max():.3e}. No stale value, Node/Center mapping error,
overwrite, duplicate assignment, or seconds/milliseconds mismatch was found.

`NETWORK_INPUT_PIPELINE_BUG=False` is a confirmed implementation result.

## 2. Stage B — scaling and duplication

Network raw std is {scale.raw_std:.6f}s and normalized std is {scale.normalized_std:.6f}; zero
fraction is {scale.normalized_zero_fraction:.2%} and upper clipping fraction is
{scale.normalized_one_fraction:.2%}. The normalized std is comparable to queue/backlog/Batch
features, so `NETWORK_FEATURE_SCALE_HEALTHY=True`.

Network has two direct channels plus two completion-slack derived channels. Queue/backlog is also
duplicated: `committed_backlog` and `estimated_queue_time` are numerically identical in this
encoder. The duplication table documents this representation bias, but does not prove causality.

## 3. Stages C–D — frozen Actor reliance

Frozen in-support perturbation (Network uses real P5/P95 low/high support):

{importance_summary[["mean_absolute_logit_change", "mean_absolute_probability_change", "mean_policy_kl"]].to_string()}

Permutation diagnostic:

{permutation_summary[["action_agreement", "mean_policy_kl", "node_fraction_l1_change", "center_fraction_l1_change"]].to_string()}

Network shuffle preserves the argmax action {permutation_summary.loc['network', 'action_agreement']:.2%}
of the time and produces KL={permutation_summary.loc['network', 'mean_policy_kl']:.6f}, far below
Queue/Batch corruption. Freezing Network to its mean has no significant paired performance effect,
whereas Queue removal severely degrades performance. Together these are strong diagnostic evidence
for `NETWORK_FEATURE_UNDERUSED=True`, not causal proof of why training produced it.

## 4. Stage E — Node/Center shortcut

The Actor has a shared node scorer and no explicit Node-ID or Center-ID input. Nevertheless, fixed
GPU/service profiles plus fixed Center network baselines make identity inferable. In real-support
network swap tests, only {swap_success:.2%} of paired probability movements follow the exchanged
delay. In same-node temporal low/high comparisons controlling queue, Batch, slowdown and task type,
only {temporal_success:.2%} move in the correct direction. Replica 1 responds correctly, while
replicas 2/3 remain attached to the learned Node/Center preference.

The agreement of swap and within-node evidence supports
`NODE_CENTER_SHORTCUT_LEARNING=True`. It remains strong diagnostic evidence rather than a formal
causal intervention on training.

## 5. Stages F–H — gradients, optimizer and clipping

Frozen input-gradient sensitivity:

{input_summary[["mean_scaled_dlogit", "mean_scaled_dlogprob"]].to_string()}

Policy-loss first-layer gradient contribution:

{policy_summary[["first_layer_feature_gradient_norm", "first_layer_feature_gradient_mean_abs"]].to_string()}

The learned frozen policy's standardized Network input sensitivity is lower
({input_network_ratio:.2%} of the strongest non-Network group), but the actual policy-loss
first-layer Network gradient is {policy_network_ratio:.2%} of the strongest group. Therefore the
data do not support selective training-time Network gradient suppression:
`NETWORK_GRADIENT_SUPPRESSED=False`. The weaker frozen sensitivity is interpreted as an outcome of
the learned shortcut, not independently established as its cause.

Actor and Critic have separate neural parameters but share one Adam optimizer. PPO jointly clips
all parameters at 0.5. Median pre-clip Critic/Actor norm ratio is {critic_ratio:.3f}, and median
common clip scale is {clip_scale:.6f}; thus Actor updates are massively reduced by Critic-dominated
joint clipping. `JOINT_GRADIENT_CLIPPING_SUPPRESSES_ACTOR=True` is confirmed for update magnitude,
but because Queue/Batch/Compute still learn, it is secondary rather than a Network-specific cause.

## 6. Stage I — conditional Advantage signal

{advantage_all[["samples", "matched_strata", "high_minus_low_advantage", "high_minus_low_return", "high_minus_low_immediate_reward"]].to_string()}

The refined analysis fixes selected Node and task type and stratifies the other dynamic features.
High Network delay has mean Advantage difference {network_advantage:.6f} across 67 matched strata,
so the existing rollout does contain a worse-outcome association. Consequently
`NETWORK_ADVANTAGE_SIGNAL_WEAK=False`. This conditional association is not counterfactual causal
attribution and cannot prove that PPO assigns the delayed cost to the correct action.

## 7. Optional frozen-policy ablation

{ablation_summary.to_string(index=False)}

These are paired inference-time ablations with unchanged weights. Network-mean effects have wide
CIs crossing zero; Queue-mean ablation causes large and consistent degradation. Batch/Compute
effects are policy- and interaction-dependent. No ablation retrained or modified PPO.

## 8. Root-cause ranking

PRIMARY_CAUSE = `NODE_CENTER_SHORTCUT_LEARNING`

SECONDARY_CAUSE = `SHARED_OPTIMIZER_OR_GRADIENT_CLIPPING`

Excluded: pipeline bug, unhealthy normalization scale, weak observed Advantage association, and
selective Network policy-gradient suppression. Supported: the policy relies on stable Node/Center
identity proxies instead of reliably following temporal delay; Critic-dominated joint clipping
severely limits all Actor update magnitudes and may make escaping that shortcut difficult.

## 9. Recommended next step and stop

Run one isolated **frozen center-identifiability/randomized-network-baseline diagnostic** before
changing optimizer or Reward. This directly tests whether removing the stable baseline-to-Center
association makes preferences follow delay, while keeping the trained weights frozen.

No Reward, normalization, observation, Actor/Critic architecture, optimizer, clipping, PPO
hyperparameter, workload, scenario, simulator or Local Controller was changed. No PPO was
retrained; no 280/300, formal test, MSL, network bonus, attention/GNN, or counterfactual mechanism
was run.
"""
    (OUTPUT / "diagnosis.md").write_text(text, encoding="utf-8")
    print(flags)


if __name__ == "__main__":
    main()
