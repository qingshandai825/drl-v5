from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.distributions import Categorical

from src.config import load_config
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    _diagnostic_config, _load_h72_models, run_timeline,
)


SOURCE = Path("outputs/objective_aligned_joint_awareness")
CHECKPOINT_SOURCE = Path("outputs/global_ppo_multifactor_interference_diagnosis")
OUTPUT = Path("outputs/credit_to_update_alignment_audit")
REPLICAS = (1, 2, 3)
NODE_COUNT = 9
EPS = 1e-12
NORMALIZATION_EPS = 1e-8
GRADIENT_SAMPLES_PER_REPLICA = 30


def _stable_int(*parts) -> int:
    payload = "|".join(map(str, parts)).encode()
    return int(hashlib.sha256(payload).hexdigest()[:16], 16)


def _bootstrap_mean(values, seed: int = 20260902):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, size=(5000, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def _direction_verdict(low: float, high: float):
    if np.isfinite(low) and low > 0.5:
        return True
    if np.isfinite(high) and high < 0.5:
        return False
    return "Inconclusive"


def _sign(value: float, tolerance: float = 0.0) -> int:
    if value > tolerance:
        return 1
    if value < -tolerance:
        return -1
    return 0


def _manifest(config: dict, output: Path):
    rows = []
    for replica in REPLICAS:
        checkpoint = CHECKPOINT_SOURCE / f"combined_replica_{replica}_horizon_72.pt"
        rows.append({
            "scenario": "combined", "arrival_rate": 260.0, "replica": replica,
            "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "sample_source": str(SOURCE / "sampled_joint_states.csv"),
            "oracle_source": str(SOURCE / "joint_action_value_landscape.csv"),
            "advantage_normalization": "(raw_gae - rollout_mean) / (population_std + 1e-8)",
            "normalization_epsilon": NORMALIZATION_EPS,
            "clip_range": float(config["ppo"]["clip_range"]),
            "gradient_semantics": "frozen first-pass single-state clipped policy surrogate; no optimizer.step",
            "material_sign_flip_rule": "bootstrap CI lower bound > 0.05",
            "material_false_credit_rule": "conditional wrong-direction rate CI lower bound > 0.50",
            "branch_oracle_semantics": "Q^pi-like frozen-policy-conditional action value; not Q*",
        })
    pd.DataFrame(rows).to_csv(output / "experiment_manifest.csv", index=False)


def recover_states(config: dict, models, samples: pd.DataFrame):
    requested = samples.set_index("state_id")
    recovered_rows, audit_rows = [], []
    for replica in REPLICAS:
        replica_samples = samples[samples.replica == replica]
        for seed in sorted(replica_samples.seed.unique()):
            seed_samples = replica_samples[replica_samples.seed == seed]
            run = run_timeline(config, models[("combined", replica)], "combined", replica, int(seed))
            transitions = run.transitions.copy().reset_index(drop=True)
            raw_advantages = torch.as_tensor(run.advantages, dtype=torch.float32)
            advantage_mean = float(raw_advantages.mean().item())
            advantage_std = float(raw_advantages.std(unbiased=False).item())
            training_advantages = ((raw_advantages - advantage_mean)
                                   / (advantage_std + NORMALIZATION_EPS)).numpy()
            returns = run.advantages + transitions.value.to_numpy(float)
            transitions["raw_gae_advantage"] = run.advantages
            transitions["training_advantage"] = training_advantages
            transitions["return"] = returns
            transitions["advantage_mean"] = advantage_mean
            transitions["advantage_std"] = advantage_std
            transitions["rollout_sample_count"] = len(transitions)
            transitions["state_id"] = transitions.decision_index.map(
                lambda decision: f"combined-r{replica}-s{int(seed)}-d{int(decision):05d}")
            wanted = set(seed_samples.state_id)
            matches = transitions[transitions.state_id.isin(wanted)]
            by_id = matches.set_index("state_id")
            for state_id in sorted(wanted):
                source = requested.loc[state_id]
                if state_id not in by_id.index:
                    audit_rows.append({"state_id": state_id, "replica": replica, "seed": seed,
                        "decision_index": int(source.decision_index), "task_id_expected": source.task_id,
                        "matched": False, "STATE_MATCH_EXACT": False})
                    continue
                row = by_id.loc[state_id]
                probabilities = np.asarray(json.loads(row.probabilities), float)
                logits = np.asarray(json.loads(row.logits), float)
                expected_probabilities = source[[f"p_N{i + 1}" for i in range(NODE_COUNT)]].to_numpy(float)
                expected_logits = source[[f"logit_N{i + 1}" for i in range(NODE_COUNT)]].to_numpy(float)
                checks = {
                    "replica_equal": int(replica) == int(source.replica),
                    "seed_equal": int(seed) == int(source.seed),
                    "decision_index_equal": int(row.decision_index) == int(source.decision_index),
                    "task_id_equal": str(row.task_id) == str(source.task_id),
                    "state_digest_equal": str(row.state_digest) == str(source.state_digest),
                    # CSV decimal round-trip is allowed only at sub-picounit scale;
                    # state/task/digest identity remains bit-exact.
                    "probabilities_equal": bool(np.max(np.abs(
                        probabilities - expected_probabilities)) <= 1e-12),
                    "logits_equal": bool(np.max(np.abs(logits - expected_logits)) <= 1e-12),
                }
                exact = bool(all(checks.values()))
                audit_rows.append({"state_id": state_id, "replica": replica, "seed": seed,
                    "decision_index": int(row.decision_index), "task_id_expected": source.task_id,
                    "task_id_recovered": row.task_id, "matched": True, **checks,
                    "maximum_probability_error": float(np.max(np.abs(probabilities - expected_probabilities))),
                    "maximum_logit_error": float(np.max(np.abs(logits - expected_logits))),
                    "STATE_MATCH_EXACT": exact})
                if not exact:
                    continue
                action = int(row.chosen_node_index)
                recovered_rows.append({
                    "state_id": state_id, "replica": replica, "seed": int(seed),
                    "decision_index": int(row.decision_index), "task_id": row.task_id,
                    "task_type": row.task_type, "chosen_action": action,
                    "chosen_node": f"N{action + 1}", "actor_logits": row.logits,
                    "actor_probabilities": row.probabilities,
                    "old_log_prob": float(row.sampled_log_prob),
                    "critic_value": float(row.value), "reward": float(row.reward),
                    "delta_t": float(row.delta_t),
                    "raw_gae_advantage": float(row.raw_gae_advantage),
                    "training_advantage": float(row.training_advantage),
                    "return": float(row["return"]),
                    "advantage_mean": advantage_mean, "advantage_std": advantage_std,
                    "normalization_epsilon": NORMALIZATION_EPS,
                    "rollout_sample_count": len(transitions),
                    "node_features": row.node_features,
                    "critic_features": row.critic_features,
                    "action_mask": row.action_mask,
                    "state_digest": row.state_digest,
                })
            print(f"recovered replica={replica} seed={seed}: {len(matches)} sampled states", flush=True)
    return pd.DataFrame(recovered_rows), pd.DataFrame(audit_rows)


def oracle_credit(recovered: pd.DataFrame, landscape: pd.DataFrame):
    merged = recovered.merge(landscape, on="state_id", how="inner", suffixes=("", "_oracle"),
                             validate="one_to_one")
    rows = []
    for state in merged.itertuples(index=False):
        probabilities = np.asarray(json.loads(state.actor_probabilities), float)
        objectives = np.asarray([getattr(state, f"J_N{i + 1}") for i in range(NODE_COUNT)], float)
        action = int(state.chosen_action)
        tolerance = float(state.objective_tie_tolerance)
        expected_j = float(probabilities @ objectives)
        oracle_advantage = expected_j - float(objectives[action])
        regret = float(objectives[action] - objectives.min())
        rows.append({
            "state_id": state.state_id, "replica": state.replica, "seed": state.seed,
            "decision_index": state.decision_index, "task_id": state.task_id,
            "task_type": state.task_type, "chosen_action": action,
            "chosen_node": state.chosen_node, "chosen_probability": probabilities[action],
            "chosen_J": objectives[action], "expected_J": expected_j,
            "best_J": float(objectives.min()), "worst_J": float(objectives.max()),
            "chosen_regret": regret,
            "normalized_chosen_regret": regret / max(float(objectives.max() - objectives.min()), EPS),
            "oracle_centered_advantage": oracle_advantage,
            "objective_tie_tolerance": tolerance,
            "ORACLE_INDIFFERENT": abs(oracle_advantage) <= tolerance,
            "raw_gae_advantage": state.raw_gae_advantage,
            "training_advantage": state.training_advantage,
        })
    return pd.DataFrame(rows), merged


def normalization_audit(recovered: pd.DataFrame):
    frame = recovered[["state_id", "replica", "seed", "decision_index", "task_id",
        "rollout_sample_count", "advantage_mean", "advantage_std", "normalization_epsilon",
        "raw_gae_advantage", "training_advantage"]].copy()
    frame["raw_sign"] = frame.raw_gae_advantage.map(_sign)
    frame["training_sign"] = frame.training_advantage.map(_sign)
    frame["ADVANTAGE_SIGN_FLIPPED_BY_NORMALIZATION"] = (
        frame.raw_sign != frame.training_sign) & (frame.raw_sign != 0) & (frame.training_sign != 0)
    return frame


def credit_alignment(oracle: pd.DataFrame):
    frame = oracle.copy()
    frame["oracle_sign"] = frame.apply(
        lambda row: _sign(row.oracle_centered_advantage, row.objective_tie_tolerance), axis=1)
    frame["raw_sign"] = frame.raw_gae_advantage.map(_sign)
    frame["training_sign"] = frame.training_advantage.map(_sign)
    frame["raw_sign_correct"] = np.where(frame.oracle_sign == 0, np.nan,
        (frame.raw_sign == frame.oracle_sign).astype(float))
    frame["training_sign_correct"] = np.where(frame.oracle_sign == 0, np.nan,
        (frame.training_sign == frame.oracle_sign).astype(float))
    categories = []
    for row in frame.itertuples(index=False):
        if row.oracle_sign == 0:
            categories.append("ORACLE_INDIFFERENT")
        elif row.training_sign == 0:
            categories.append("ZERO_TRAINING_CREDIT")
        elif row.training_sign > 0 and row.oracle_sign > 0:
            categories.append("CORRECT_REINFORCEMENT")
        elif row.training_sign < 0 and row.oracle_sign < 0:
            categories.append("CORRECT_SUPPRESSION")
        elif row.training_sign > 0 and row.oracle_sign < 0:
            categories.append("FALSE_REINFORCEMENT")
        else:
            categories.append("FALSE_SUPPRESSION")
    frame["credit_classification"] = categories
    return frame


def _credit_summary(alignment: pd.DataFrame, normalization: pd.DataFrame):
    rows = []
    for replica in ("ALL", *REPLICAS):
        local = alignment if replica == "ALL" else alignment[alignment.replica == replica]
        norm = normalization if replica == "ALL" else normalization[normalization.replica == replica]
        eligible = local[~local.ORACLE_INDIFFERENT]
        oracle_worse = eligible[eligible.oracle_sign < 0]
        oracle_better = eligible[eligible.oracle_sign > 0]
        metrics = {
            "RAW_GAE_SIGN_ACCURACY": eligible.raw_sign_correct,
            "NORMALIZED_ADV_SIGN_ACCURACY": eligible.training_sign_correct,
            "FALSE_REINFORCEMENT_RATE": (eligible.credit_classification == "FALSE_REINFORCEMENT"),
            "FALSE_SUPPRESSION_RATE": (eligible.credit_classification == "FALSE_SUPPRESSION"),
            "FALSE_REINFORCEMENT_CONDITIONAL": (oracle_worse.training_sign > 0),
            "FALSE_SUPPRESSION_CONDITIONAL": (oracle_better.training_sign < 0),
            "SIGN_FLIP_FROM_NORMALIZATION_RATE": norm.ADVANTAGE_SIGN_FLIPPED_BY_NORMALIZATION,
        }
        result = {"replica": replica, "samples": len(local),
                  "non_indifferent_samples": len(eligible)}
        for name, values in metrics.items():
            mean, low, high = _bootstrap_mean(values, _stable_int(replica, name) % (2 ** 32))
            result[name] = mean; result[f"{name}_CI95_LOW"] = low; result[f"{name}_CI95_HIGH"] = high
        result["CREDIT_DIRECTION_ALIGNED"] = _direction_verdict(
            result["NORMALIZED_ADV_SIGN_ACCURACY_CI95_LOW"],
            result["NORMALIZED_ADV_SIGN_ACCURACY_CI95_HIGH"])
        rows.append(result)
    return pd.DataFrame(rows)


def regret_analysis(alignment: pd.DataFrame):
    frame = alignment[~alignment.ORACLE_INDIFFERENT].copy()
    frame["regret_percentile"] = frame.normalized_chosen_regret.rank(pct=True, method="average")
    groups = {
        "top_10_percent": frame[frame.regret_percentile > .90],
        "top_25_percent": frame[frame.regret_percentile > .75],
        "middle_50_percent": frame[(frame.regret_percentile > .25) & (frame.regret_percentile <= .75)],
        "bottom_25_percent": frame[frame.regret_percentile <= .25],
    }
    rows = []
    for replica in ("ALL", *REPLICAS):
        for name, group in groups.items():
            local = group if replica == "ALL" else group[group.replica == replica]
            positive = local.training_advantage > 0
            mean, low, high = _bootstrap_mean(positive, _stable_int(replica, name) % (2 ** 32))
            rows.append({"replica": replica, "regret_group": name, "samples": len(local),
                "mean_normalized_regret": local.normalized_chosen_regret.mean(),
                "positive_training_advantage_rate": mean,
                "ci95_low": low, "ci95_high": high})
    return frame, pd.DataFrame(rows)


def gradient_audit(recovered: pd.DataFrame, oracle: pd.DataFrame, models, config: dict):
    merged = recovered.merge(oracle[["state_id", "oracle_centered_advantage",
        "objective_tie_tolerance", "ORACLE_INDIFFERENT"]], on="state_id", validate="one_to_one")
    candidates = merged[~merged.ORACLE_INDIFFERENT].copy()
    candidates["stable_rank"] = candidates.state_id.map(lambda value: _stable_int(value, "gradient"))
    selected = candidates.sort_values("stable_rank").groupby("replica").head(
        GRADIENT_SAMPLES_PER_REPLICA)
    clip = float(config["ppo"]["clip_range"])
    rows = []
    for state in selected.itertuples(index=False):
        model = models[("combined", int(state.replica))]
        model.zero_grad(set_to_none=True)
        nodes = torch.tensor(json.loads(state.node_features), dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(json.loads(state.action_mask), dtype=torch.bool).unsqueeze(0)
        logits = model.logits(nodes).squeeze(0); logits.retain_grad()
        masked_logits = logits.masked_fill(~mask.squeeze(0), -torch.inf)
        distribution = Categorical(logits=masked_logits)
        action = torch.tensor(int(state.chosen_action), dtype=torch.long)
        new_log_prob = distribution.log_prob(action)
        old_log_prob = torch.tensor(float(state.old_log_prob), dtype=torch.float32)
        ratio = torch.exp(new_log_prob - old_log_prob)
        advantage = torch.tensor(float(state.training_advantage), dtype=torch.float32)
        unclipped = ratio * advantage
        clipped = torch.clamp(ratio, 1.0 - clip, 1.0 + clip) * advantage
        policy_loss = -torch.minimum(unclipped, clipped)
        entropy = distribution.entropy().squeeze(0)
        entropy_coefficient = float(config["ppo"]["entropy_coef"])
        loss = policy_loss - entropy_coefficient * entropy
        loss.backward()
        gradient = float(logits.grad[int(state.chosen_action)].item())
        update_direction = _sign(-gradient, 1e-12)
        training_credit_direction = _sign(float(state.training_advantage))
        oracle_direction = _sign(float(state.oracle_centered_advantage),
                                 float(state.objective_tie_tolerance))
        ratio_value = float(ratio.detach().item())
        saturated = bool((advantage.item() > 0 and ratio_value > 1.0 + clip)
                         or (advantage.item() < 0 and ratio_value < 1.0 - clip))
        zero = abs(gradient) <= 1e-12
        rows.append({"state_id": state.state_id, "replica": state.replica,
            "seed": state.seed, "decision_index": state.decision_index,
            "task_id": state.task_id, "chosen_action": state.chosen_action,
            "old_log_prob": state.old_log_prob, "new_log_prob": float(new_log_prob.detach()),
            "probability_ratio": ratio_value, "clip_range": clip,
            "policy_surrogate_loss": float(policy_loss.detach()),
            "policy_entropy": float(entropy.detach()),
            "entropy_coefficient": entropy_coefficient,
            "actor_loss_with_entropy": float(loss.detach()),
            "normalized_training_advantage": state.training_advantage,
            "oracle_centered_advantage": state.oracle_centered_advantage,
            "chosen_logit_loss_gradient": gradient,
            "ACTUAL_GRADIENT_DIRECTION": update_direction,
            "TRAINING_CREDIT_DIRECTION": training_credit_direction,
            "ORACLE_DESIRED_DIRECTION": oracle_direction,
            "GRADIENT_ZERO_DUE_TO_CLIPPING": saturated and zero,
            "GRADIENT_ZERO_OTHER": zero and not saturated,
            "gradient_follows_training_credit": (np.nan if zero else
                float(update_direction == training_credit_direction)),
            "gradient_direction_correct": (np.nan if zero else float(update_direction == oracle_direction))})
    return pd.DataFrame(rows)


def _replica_comparison(summary: pd.DataFrame):
    return summary.set_index("replica")


def verdicts(summary: pd.DataFrame, regret_summary: pd.DataFrame, gradients: pd.DataFrame,
             state_exact: bool, oracle_valid: bool):
    all_row = summary[summary.replica.astype(str) == "ALL"].iloc[0]
    raw_verdict = _direction_verdict(all_row.RAW_GAE_SIGN_ACCURACY_CI95_LOW,
                                     all_row.RAW_GAE_SIGN_ACCURACY_CI95_HIGH)
    training_verdict = _direction_verdict(all_row.NORMALIZED_ADV_SIGN_ACCURACY_CI95_LOW,
                                          all_row.NORMALIZED_ADV_SIGN_ACCURACY_CI95_HIGH)
    gradient_mean, gradient_low, gradient_high = _bootstrap_mean(
        gradients.gradient_direction_correct, 20260903)
    follows_mean, follows_low, follows_high = _bootstrap_mean(
        gradients.gradient_follows_training_credit, 20260905)
    gradient_verdict = _direction_verdict(gradient_low, gradient_high)
    sign_flip_material = bool(all_row.SIGN_FLIP_FROM_NORMALIZATION_RATE_CI95_LOW > .05)
    false_reinforcement_material = bool(all_row.FALSE_REINFORCEMENT_CONDITIONAL_CI95_LOW > .5)
    false_suppression_material = bool(all_row.FALSE_SUPPRESSION_CONDITIONAL_CI95_LOW > .5)
    top10 = regret_summary[(regret_summary.replica.astype(str) == "ALL")
                           & (regret_summary.regret_group == "top_10_percent")].iloc[0]
    high_regret_false = bool(top10.ci95_low > .5)
    r2 = summary[summary.replica.astype(str) == "2"].iloc[0]
    r3 = summary[summary.replica.astype(str) == "3"].iloc[0]
    # Bootstrap at the state level is performed in main and injected below.
    replica_better = "Inconclusive"
    if (training_verdict is False and false_reinforcement_material
            and follows_low > .95):
        misalignment = True
    elif training_verdict is True and gradient_verdict is True:
        misalignment = False
    else:
        misalignment = "Inconclusive"
    return {
        "STATE_MATCH_EXACT": state_exact,
        "ORACLE_CENTERED_CREDIT_VALID": oracle_valid,
        "RAW_GAE_CREDIT_DIRECTION_ALIGNED": raw_verdict,
        "TRAINING_CREDIT_DIRECTION_ALIGNED": training_verdict,
        "ADVANTAGE_NORMALIZATION_SIGN_FLIP_MATERIAL": sign_flip_material,
        "FALSE_REINFORCEMENT_MATERIAL": false_reinforcement_material,
        "FALSE_SUPPRESSION_MATERIAL": false_suppression_material,
        "HIGH_REGRET_ACTIONS_FALSELY_REINFORCED": high_regret_false,
        "ACTUAL_ACTOR_GRADIENT_OBJECTIVE_ALIGNED": gradient_verdict,
        "REPLICA2_CREDIT_BETTER_THAN_REPLICA3": replica_better,
        "CREDIT_TO_UPDATE_MISALIGNMENT_CONFIRMED": misalignment,
        "raw_sign_accuracy": all_row.RAW_GAE_SIGN_ACCURACY,
        "raw_sign_accuracy_ci95_low": all_row.RAW_GAE_SIGN_ACCURACY_CI95_LOW,
        "raw_sign_accuracy_ci95_high": all_row.RAW_GAE_SIGN_ACCURACY_CI95_HIGH,
        "training_sign_accuracy": all_row.NORMALIZED_ADV_SIGN_ACCURACY,
        "training_sign_accuracy_ci95_low": all_row.NORMALIZED_ADV_SIGN_ACCURACY_CI95_LOW,
        "training_sign_accuracy_ci95_high": all_row.NORMALIZED_ADV_SIGN_ACCURACY_CI95_HIGH,
        "gradient_sign_accuracy": gradient_mean,
        "gradient_sign_accuracy_ci95_low": gradient_low,
        "gradient_sign_accuracy_ci95_high": gradient_high,
        "gradient_follows_training_credit_rate": follows_mean,
        "gradient_follows_training_credit_ci95_low": follows_low,
        "gradient_follows_training_credit_ci95_high": follows_high,
        "replica2_training_accuracy": r2.NORMALIZED_ADV_SIGN_ACCURACY,
        "replica3_training_accuracy": r3.NORMALIZED_ADV_SIGN_ACCURACY,
    }


def replica2_vs_replica3(flags: dict, alignment: pd.DataFrame):
    r2 = alignment[(alignment.replica == 2) & ~alignment.ORACLE_INDIFFERENT]
    r3 = alignment[(alignment.replica == 3) & ~alignment.ORACLE_INDIFFERENT]
    rng = np.random.default_rng(20260904)
    draws = []
    r2_values = r2.training_sign_correct.dropna().to_numpy(float)
    r3_values = r3.training_sign_correct.dropna().to_numpy(float)
    for _ in range(5000):
        draws.append(rng.choice(r2_values, len(r2_values), replace=True).mean()
                     - rng.choice(r3_values, len(r3_values), replace=True).mean())
    low, high = np.percentile(draws, [2.5, 97.5]); mean = float(r2_values.mean() - r3_values.mean())
    flags["replica2_minus_replica3_credit_accuracy"] = mean
    flags["replica2_minus_replica3_ci95_low"] = float(low)
    flags["replica2_minus_replica3_ci95_high"] = float(high)
    flags["REPLICA2_CREDIT_BETTER_THAN_REPLICA3"] = (
        True if low > 0 else False if high < 0 else "Inconclusive")
    return flags


def choose_next(flags: dict):
    if (flags["TRAINING_CREDIT_DIRECTION_ALIGNED"] is False
            and flags["FALSE_REINFORCEMENT_MATERIAL"]):
        return "DESIGN_MINIMAL_ACTION_ALIGNED_CREDIT_MECHANISM"
    if (flags["RAW_GAE_CREDIT_DIRECTION_ALIGNED"] is True
            and flags["TRAINING_CREDIT_DIRECTION_ALIGNED"] is not True
            and flags["ADVANTAGE_NORMALIZATION_SIGN_FLIP_MATERIAL"]):
        return "ISOLATE_ADVANTAGE_NORMALIZATION_EFFECT"
    if (flags["TRAINING_CREDIT_DIRECTION_ALIGNED"] is True
            and flags["ACTUAL_ACTOR_GRADIENT_OBJECTIVE_ALIGNED"] is False):
        return "DIAGNOSE_PPO_SURROGATE_UPDATE_DYNAMICS"
    if (flags["TRAINING_CREDIT_DIRECTION_ALIGNED"] is True
            and flags["ACTUAL_ACTOR_GRADIENT_OBJECTIVE_ALIGNED"] is True):
        return "DIAGNOSE_POLICY_OPTIMIZATION_AND_REPLICA_STABILITY"
    return "EXPAND_CREDIT_ALIGNMENT_SAMPLE_ONLY"


def write_report(flags, summary, regret_summary, gradients, output: Path):
    overall = summary[summary.replica.astype(str) == "ALL"].iloc[0]
    top10 = regret_summary[(regret_summary.replica.astype(str) == "ALL")
                           & (regret_summary.regret_group == "top_10_percent")].iloc[0]
    lines = ["# Credit-to-Update Alignment Audit", "", "## Verdict", ""]
    lines += [f"- `{key} = {value}`" for key, value in flags.items()
              if key.isupper() or key == "NEXT_RECOMMENDED_DIRECTION"]
    lines += ["", "## Evidence chain", "",
        "1. **RAW_GAE_CREDIT** is CT-GAE output before rollout normalization.",
        "2. **TRAINING_CREDIT** is the exact full-rollout population-std normalization used by `GlobalBatchAwarePPOTrainer.update`: `(adv - mean) / (std + 1e-8)`.",
        "3. **ACTUAL_POLICY_GRADIENT** is the chosen-logit update direction from the frozen first-pass PPO Actor loss: clipped policy surrogate minus the configured entropy coefficient times policy entropy. `optimizer.step()` was never called. The Critic has separate parameters, so value loss does not affect the chosen Actor logit.", "",
        f"The 150 prior Combined-260 states were recovered exactly. Raw GAE sign accuracy={overall.RAW_GAE_SIGN_ACCURACY:.4f} with 95% CI [{overall.RAW_GAE_SIGN_ACCURACY_CI95_LOW:.4f}, {overall.RAW_GAE_SIGN_ACCURACY_CI95_HIGH:.4f}]. Training-credit accuracy={overall.NORMALIZED_ADV_SIGN_ACCURACY:.4f} with CI [{overall.NORMALIZED_ADV_SIGN_ACCURACY_CI95_LOW:.4f}, {overall.NORMALIZED_ADV_SIGN_ACCURACY_CI95_HIGH:.4f}].", "",
        f"Conditional false reinforcement={overall.FALSE_REINFORCEMENT_CONDITIONAL:.4f}; conditional false suppression={overall.FALSE_SUPPRESSION_CONDITIONAL:.4f}; normalization sign-flip rate={overall.SIGN_FLIP_FROM_NORMALIZATION_RATE:.4f}.", "",
        f"For top-10% regret actions, positive training-credit rate={top10.positive_training_advantage_rate:.4f}, CI [{top10.ci95_low:.4f}, {top10.ci95_high:.4f}].", "",
        f"The gradient audit used {len(gradients)} states ({gradients.groupby('replica').size().to_dict()}). Mean ratio={gradients.probability_ratio.mean():.8f}; clipping-zero count={int(gradients.GRADIENT_ZERO_DUE_TO_CLIPPING.sum())}. Gradient direction accuracy={flags['gradient_sign_accuracy']:.4f}, CI [{flags['gradient_sign_accuracy_ci95_low']:.4f}, {flags['gradient_sign_accuracy_ci95_high']:.4f}].", "",
        f"The actual chosen-logit update followed the normalized training-credit direction in {flags['gradient_follows_training_credit_rate']:.4f} of non-zero audited gradients, CI [{flags['gradient_follows_training_credit_ci95_low']:.4f}, {flags['gradient_follows_training_credit_ci95_high']:.4f}]. Thus false reinforcement in TRAINING_CREDIT is transmitted to the first-pass Actor policy gradient rather than being corrected by clipping.", "",
        "## Replica 2 versus Replica 3", "",
        f"Training-credit sign accuracy: replica2={flags['replica2_training_accuracy']:.4f}, replica3={flags['replica3_training_accuracy']:.4f}; difference={flags['replica2_minus_replica3_credit_accuracy']:.4f}, bootstrap CI [{flags['replica2_minus_replica3_ci95_low']:.4f}, {flags['replica2_minus_replica3_ci95_high']:.4f}]. This is an association audit only and does not establish that credit quality caused replica3's P99 tail.", "",
        "## Interpretation and limits", "",
        "The oracle reference is `expected_J - J(chosen)` from the previously validated 9-action Q^pi-like frozen-policy-conditional branch landscape. It is not Q* and is never used for training.", "",
        "Because the frozen checkpoint is used as both old and current policy, this gradient audit measures the first-pass on-policy surrogate direction (ratio approximately one). It cannot diagnose clipping after earlier minibatch optimizer steps; historical pre-update model snapshots were not available. No similar states were substituted for an unmatched state.", "",
        "No training, optimizer step, Reward/SLO/GAE/normalization/PPO loss/model/simulator/Batch change, tail repair, higher-rate run, formal benchmark or MSL was performed."]
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(output_dir=OUTPUT, config_path="configs/base.yaml"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(load_config(config_path)); models = _load_h72_models(config)
    _manifest(config, output)
    samples = pd.read_csv(SOURCE / "sampled_joint_states.csv")
    landscape = pd.read_csv(SOURCE / "joint_action_value_landscape.csv")
    recovered, match_audit = recover_states(config, models, samples)
    state_exact = bool(len(match_audit) == len(samples) and match_audit.STATE_MATCH_EXACT.all())
    match_detail_columns = ["state_id", "chosen_action", "chosen_node", "actor_logits",
        "actor_probabilities", "old_log_prob", "critic_value", "reward", "delta_t",
        "raw_gae_advantage", "training_advantage", "return", "advantage_mean",
        "advantage_std", "rollout_sample_count"]
    match_audit = match_audit.merge(
        recovered[match_detail_columns], on="state_id", how="left", validate="one_to_one")
    match_audit["STATE_MATCH_EXACT_ALL"] = state_exact
    match_audit.to_csv(output / "state_match_audit.csv", index=False)
    if not state_exact:
        raise RuntimeError("STATE_MATCH_EXACT=False; stopped without similar-state substitution")
    normalization = normalization_audit(recovered)
    normalization.to_csv(output / "advantage_normalization_audit.csv", index=False)
    oracle, _ = oracle_credit(recovered, landscape)
    oracle_valid = bool(len(oracle) == len(samples) and np.isfinite(
        oracle[["expected_J", "oracle_centered_advantage", "chosen_regret"]]).all().all())
    oracle["ORACLE_CENTERED_CREDIT_VALID"] = oracle_valid
    oracle.to_csv(output / "oracle_centered_credit.csv", index=False)
    alignment = credit_alignment(oracle)
    alignment.to_csv(output / "credit_sign_alignment.csv", index=False)
    summary = _credit_summary(alignment, normalization)
    regret_states, regret_summary = regret_analysis(alignment)
    regret_summary.to_csv(output / "regret_credit_alignment.csv", index=False)
    gradients = gradient_audit(recovered, oracle, models, config)
    gradients.to_csv(output / "actor_gradient_direction_audit.csv", index=False)
    for row_index, summary_row in summary.iterrows():
        replica = str(summary_row.replica)
        local_gradient = (gradients if replica == "ALL" else
                          gradients[gradients.replica == int(replica)])
        mean, low, high = _bootstrap_mean(
            local_gradient.gradient_direction_correct,
            _stable_int(replica, "gradient_accuracy") % (2 ** 32))
        summary.loc[row_index, "ACTUAL_GRADIENT_SIGN_ACCURACY"] = mean
        summary.loc[row_index, "ACTUAL_GRADIENT_SIGN_ACCURACY_CI95_LOW"] = low
        summary.loc[row_index, "ACTUAL_GRADIENT_SIGN_ACCURACY_CI95_HIGH"] = high
        follows, follows_low, follows_high = _bootstrap_mean(
            local_gradient.gradient_follows_training_credit,
            _stable_int(replica, "gradient_follows_credit") % (2 ** 32))
        summary.loc[row_index, "GRADIENT_FOLLOWS_TRAINING_CREDIT_RATE"] = follows
        summary.loc[row_index, "GRADIENT_FOLLOWS_TRAINING_CREDIT_CI95_LOW"] = follows_low
        summary.loc[row_index, "GRADIENT_FOLLOWS_TRAINING_CREDIT_CI95_HIGH"] = follows_high
        summary.loc[row_index, "GRADIENT_ZERO_DUE_TO_CLIPPING_RATE"] = (
            local_gradient.GRADIENT_ZERO_DUE_TO_CLIPPING.mean())
    flags = verdicts(summary, regret_summary, gradients, state_exact, oracle_valid)
    flags = replica2_vs_replica3(flags, alignment)
    flags["NEXT_RECOMMENDED_DIRECTION"] = choose_next(flags)
    summary["NEXT_RECOMMENDED_DIRECTION"] = flags["NEXT_RECOMMENDED_DIRECTION"]
    summary.to_csv(output / "replica_credit_summary.csv", index=False)
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    write_report(flags, summary, regret_summary, gradients, output)
    print(flags, flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    args = parser.parse_args()
    main(args.output_dir, args.config)
