from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments.credit_to_update_alignment_audit import (
    NORMALIZATION_EPS,
    _stable_int,
)
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    EPS,
    RATE,
    ROLLOUT_HORIZON,
    ROLLOUT_MARGIN,
    WINDOWS,
    DiagnosticRun,
    TimelineDiagnosticSimulator,
    _diagnostic_config,
    _load_h72_models,
)
from src.experiments.scenarios import build_scenario
from src.workload.trace import generate_workload_trace


OUTPUT = Path("outputs/minimal_physical_horizon_credit_control")
SOURCE = Path("outputs/objective_aligned_joint_awareness")
GAE_SOURCE = Path("outputs/credit_to_update_alignment_audit")
HORIZON_SOURCE = Path("outputs/action_consequence_credit_emergence")
CHECKPOINT_SOURCE = Path("outputs/global_ppo_multifactor_interference_diagnosis")
REPLICAS = (1, 2, 3)
HORIZONS_MS = (50, 100, 180)
MODES = ("CURRENT_CT_GAE", *(f"PHYSICAL_HORIZON_{ms}MS" for ms in HORIZONS_MS))
BOOTSTRAPS = 2000


class PhysicalCreditTimelineSimulator(TimelineDiagnosticSimulator):
    """Frozen timeline simulator plus read-only physical-time Critic snapshots."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.physical_credit_snapshots: dict[tuple[int, int], dict] = {}

    def _credit_snapshot(self, delay_s: float, horizon_ms: int,
                         decision_index: int, task):
        yield self.env.timeout(delay_s)
        encoded = self.encoder.encode(self, task, self.rollout_horizon)
        with torch.no_grad():
            value = float(self.frozen_model.value(torch.as_tensor(
                encoded.critic_features).unsqueeze(0)).item())
        self.physical_credit_snapshots[(decision_index, horizon_ms)] = {
            "snapshot_time": float(self.env.now),
            "critic_value": value,
        }

    def dispatch(self, task, node_index: int) -> None:
        decision_index = int(getattr(self, "_dispatch_ordinal", len(self.decisions) - 1))
        should_snapshot = self._collecting and float(self.env.now) < self.rollout_horizon
        super().dispatch(task, node_index)
        if should_snapshot:
            for horizon_ms in HORIZONS_MS:
                self.env.process(self._credit_snapshot(
                    horizon_ms / 1000.0, horizon_ms, decision_index, task))


def run_credit_timeline(config: dict, model, replica: int, seed: int) -> DiagnosticRun:
    duration = ROLLOUT_HORIZON + ROLLOUT_MARGIN
    workload = generate_workload_trace(
        RATE, duration, config["workload"]["task_mix"],
        config["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(config, "combined", seed + 200000, WINDOWS)
    simulator = PhysicalCreditTimelineSimulator(
        config, workload, network, compute, model,
        sampling_seed=seed + 300000 + replica,
        rollout_horizon=ROLLOUT_HORIZON)
    Simulator.run(simulator, RATE, None, 180.0, "combined")
    decisions = pd.DataFrame(simulator.decisions)
    transitions = pd.DataFrame(simulator.transitions)
    rewards = transitions.reward.to_numpy(float)
    values = transitions.value.to_numpy(float)
    delta_ts = transitions.delta_t.to_numpy(float)
    from src.rl.ppo_trainer import continuous_time_gae
    advantages, _, gammas, lambdas = continuous_time_gae(
        rewards, values, float(simulator.boundary_value), delta_ts,
        float(config["ppo"]["rho"]), float(config["ppo"]["gae_lambda"]),
        float(config["ppo"]["gae_time_unit_s"]))
    following = np.r_[values[1:], float(simulator.boundary_value)]
    td_errors = rewards + gammas * following - values
    return DiagnosticRun("combined", replica, seed, simulator, decisions, transitions,
                         float(simulator.boundary_time), advantages.astype(float),
                         td_errors, gammas, lambdas)


def physical_horizon_credit(run: DiagnosticRun, horizon_ms: int,
                            rho: float) -> pd.DataFrame:
    """Return trainer-ready G^H and A^H for every collected decision."""
    transitions = run.transitions.reset_index(drop=True)
    starts = transitions.dispatch_time.to_numpy(float)
    ends = transitions.next_decision_time.to_numpy(float)
    rewards = transitions.reward.to_numpy(float)
    values = transitions.value.to_numpy(float)
    rows = []
    for index in range(len(transitions)):
        snapshot = run.simulator.physical_credit_snapshots[(index, horizon_ms)]
        requested_time = starts[index] + horizon_ms / 1000.0
        censored = requested_time > run.boundary_time + EPS
        stop_time = run.boundary_time if censored else float(snapshot["snapshot_time"])
        bootstrap_value = (float(run.simulator.boundary_value) if censored
                           else float(snapshot["critic_value"]))
        stop = int(np.searchsorted(ends, stop_time + EPS, side="right"))
        stop = max(index, min(stop, len(transitions)))
        offsets = starts[index:stop] - starts[index]
        discounted_reward = float(np.exp(-rho * offsets) @ rewards[index:stop])
        elapsed = max(0.0, stop_time - starts[index])
        target_return = discounted_reward + math.exp(-rho * elapsed) * bootstrap_value
        rows.append({
            "decision_index": index,
            "physical_horizon_ms": horizon_ms,
            "raw_return": target_return,
            "raw_advantage": target_return - values[index],
            "effective_horizon_ms": elapsed * 1000.0,
            "credit_boundary_censored": bool(censored),
            "cumulative_discounted_reward": discounted_reward,
            "bootstrap_value": bootstrap_value,
            "bootstrap_time": stop_time,
            "realized_decision_rewards": stop - index,
        })
    return pd.DataFrame(rows)


def _normalize(values: np.ndarray) -> tuple[np.ndarray, float, float]:
    tensor = torch.from_numpy(np.array(values, dtype=np.float32, copy=True))
    mean = float(tensor.mean().item())
    std = float(tensor.std(unbiased=False).item())
    normalized = ((tensor - mean) / (std + NORMALIZATION_EPS)).numpy()
    return normalized, mean, std


def _sign(values, tolerance=0.0):
    values = np.asarray(values, float)
    return np.where(values > tolerance, 1, np.where(values < -tolerance, -1, 0))


def _correlation(left, right, method="pearson") -> float:
    frame = pd.DataFrame({"left": left, "right": right}).dropna()
    if method == "spearman":
        frame = frame.rank(method="average")
    if len(frame) < 2 or frame.left.std() <= EPS or frame.right.std() <= EPS:
        return 0.0
    return float(frame.left.corr(frame.right))


def _pairwise_concordance(credit, oracle, tolerance=1e-12) -> float:
    credit = np.asarray(credit, float)
    oracle = np.asarray(oracle, float)
    left, right = np.triu_indices(len(credit), 1)
    oracle_difference = oracle[left] - oracle[right]
    eligible = np.abs(oracle_difference) > tolerance
    if not eligible.any():
        return 0.5
    actual = np.sign(credit[left][eligible] - credit[right][eligible])
    desired = np.sign(oracle_difference[eligible])
    return float(np.mean(np.where(actual == desired, 1.0,
                                  np.where(actual == 0, 0.5, 0.0))))


def _metric_values(frame: pd.DataFrame) -> dict[str, float]:
    eligible = frame[frame.oracle_sign != 0]
    raw_sign = _sign(eligible.raw_credit)
    normalized_sign = _sign(eligible.normalized_training_credit)
    oracle_sign = eligible.oracle_sign.to_numpy(int)
    positive = frame.normalized_training_credit.clip(lower=0).to_numpy(float)
    regret = frame.normalized_chosen_regret.to_numpy(float)
    weighted_regret = (float(positive @ regret / positive.sum())
                       if positive.sum() > EPS else 0.0)
    return {
        "RAW_CREDIT_SIGN_ACCURACY": float(np.mean(raw_sign == oracle_sign)),
        "NORMALIZED_CREDIT_SIGN_ACCURACY": float(np.mean(normalized_sign == oracle_sign)),
        "FALSE_REINFORCEMENT_RATE": float(np.mean(
            (normalized_sign > 0) & (oracle_sign < 0))),
        "FALSE_SUPPRESSION_RATE": float(np.mean(
            (normalized_sign < 0) & (oracle_sign > 0))),
        "PAIRWISE_CONCORDANCE": _pairwise_concordance(
            frame.normalized_training_credit, frame.oracle_advantage),
        "SPEARMAN_RHO": _correlation(
            frame.normalized_training_credit, frame.oracle_advantage, "spearman"),
        "PEARSON_R": _correlation(
            frame.normalized_training_credit, frame.oracle_advantage),
        "NORMALIZED_REGRET": weighted_regret,
        "BOUNDARY_CENSORING_RATE": float(frame.credit_boundary_censored.mean()),
        "COMPLETE_HORIZON_RATE": float((~frame.credit_boundary_censored).mean()),
    }


def _bootstrap_metrics(frame: pd.DataFrame, seed: int) -> dict[str, float]:
    point = _metric_values(frame)
    draws = {key: [] for key in point}
    rng = np.random.default_rng(seed)
    for _ in range(BOOTSTRAPS):
        sampled = frame.iloc[rng.integers(0, len(frame), len(frame))]
        metrics = _metric_values(sampled)
        for key, value in metrics.items():
            draws[key].append(value)
    result = {}
    for key, value in point.items():
        result[key] = value
        result[f"{key}_CI95_LOW"] = float(np.percentile(draws[key], 2.5))
        result[f"{key}_CI95_HIGH"] = float(np.percentile(draws[key], 97.5))
    return result


def _paired_pairwise_difference(frame: pd.DataFrame, current: pd.DataFrame,
                                seed: int) -> tuple[float, float, float]:
    merged = frame[["state_id", "normalized_training_credit", "oracle_advantage"]].merge(
        current[["state_id", "normalized_training_credit"]], on="state_id",
        suffixes=("", "_current"), validate="one_to_one")
    point = (_pairwise_concordance(merged.normalized_training_credit,
                                   merged.oracle_advantage)
             - _pairwise_concordance(merged.normalized_training_credit_current,
                                     merged.oracle_advantage))
    rng = np.random.default_rng(seed)
    draws = []
    for _ in range(BOOTSTRAPS):
        sampled = merged.iloc[rng.integers(0, len(merged), len(merged))]
        draws.append(_pairwise_concordance(
            sampled.normalized_training_credit, sampled.oracle_advantage)
            - _pairwise_concordance(
                sampled.normalized_training_credit_current,
                sampled.oracle_advantage))
    return point, *map(float, np.percentile(draws, [2.5, 97.5]))


def recover_stage_a(config: dict, models, samples: pd.DataFrame):
    requested = samples.set_index("state_id")
    oracle = pd.read_csv(GAE_SOURCE / "oracle_centered_credit.csv").set_index("state_id")
    trace_rows, audit_rows, rollout_rows = [], [], []
    rho = float(config["ppo"]["rho"])
    for replica in REPLICAS:
        replica_samples = samples[samples.replica == replica]
        for seed in sorted(replica_samples.seed.unique()):
            seed_samples = replica_samples[replica_samples.seed == seed]
            run = run_credit_timeline(config, models[("combined", replica)], replica, int(seed))
            transitions = run.transitions.copy().reset_index(drop=True)
            transitions["state_id"] = transitions.decision_index.map(
                lambda decision: f"combined-r{replica}-s{int(seed)}-d{int(decision):05d}")
            mode_frames = {}
            current_raw = np.asarray(run.advantages, float)
            normalized, mean, std = _normalize(current_raw)
            mode_frames["CURRENT_CT_GAE"] = pd.DataFrame({
                "decision_index": np.arange(len(transitions)),
                "raw_advantage": current_raw,
                "raw_return": current_raw + transitions.value.to_numpy(float),
                "effective_horizon_ms": np.nan,
                "credit_boundary_censored": False,
                "cumulative_discounted_reward": np.nan,
                "bootstrap_value": np.nan,
                "bootstrap_time": np.nan,
                "realized_decision_rewards": np.nan,
                "normalized_training_credit": normalized,
                "normalization_mean": mean,
                "normalization_std": std,
            })
            for horizon_ms in HORIZONS_MS:
                frame = physical_horizon_credit(run, horizon_ms, rho)
                normalized, mean, std = _normalize(frame.raw_advantage.to_numpy(float))
                frame["normalized_training_credit"] = normalized
                frame["normalization_mean"] = mean
                frame["normalization_std"] = std
                mode_frames[f"PHYSICAL_HORIZON_{horizon_ms}MS"] = frame
            wanted = set(seed_samples.state_id)
            by_id = transitions.set_index("state_id")
            for state_id in sorted(wanted):
                source = requested.loc[state_id]
                if state_id not in by_id.index:
                    audit_rows.append({"state_id": state_id, "replica": replica,
                        "seed": seed, "matched": False, "STATE_MATCH_EXACT": False})
                    continue
                transition = by_id.loc[state_id]
                probabilities = np.asarray(json.loads(transition.probabilities), float)
                logits = np.asarray(json.loads(transition.logits), float)
                expected_probabilities = source[[f"p_N{i + 1}" for i in range(9)]].to_numpy(float)
                expected_logits = source[[f"logit_N{i + 1}" for i in range(9)]].to_numpy(float)
                checks = {
                    "replica_equal": int(replica) == int(source.replica),
                    "seed_equal": int(seed) == int(source.seed),
                    "decision_index_equal": int(transition.decision_index) == int(source.decision_index),
                    "task_id_equal": str(transition.task_id) == str(source.task_id),
                    "state_digest_equal": str(transition.state_digest) == str(source.state_digest),
                    "probabilities_equal": bool(np.max(np.abs(
                        probabilities - expected_probabilities)) <= 1e-12),
                    "logits_equal": bool(np.max(np.abs(logits - expected_logits)) <= 1e-12),
                }
                exact = bool(all(checks.values()))
                audit_rows.append({"state_id": state_id, "replica": replica,
                    "seed": seed, "decision_index": int(transition.decision_index),
                    "task_id_expected": source.task_id,
                    "task_id_recovered": transition.task_id, "matched": True, **checks,
                    "maximum_probability_error": float(np.max(np.abs(
                        probabilities - expected_probabilities))),
                    "maximum_logit_error": float(np.max(np.abs(logits - expected_logits))),
                    "STATE_MATCH_EXACT": exact})
                if not exact:
                    continue
                decision_index = int(transition.decision_index)
                reference = oracle.loc[state_id]
                oracle_advantage = float(reference.oracle_centered_advantage)
                tolerance = float(reference.objective_tie_tolerance)
                oracle_sign = int(_sign([oracle_advantage], tolerance)[0])
                for mode, full in mode_frames.items():
                    credit = full.iloc[decision_index]
                    raw = float(credit.raw_advantage)
                    normalized_credit = float(credit.normalized_training_credit)
                    raw_sign = int(_sign([raw])[0])
                    normalized_sign = int(_sign([normalized_credit])[0])
                    trace_rows.append({
                        "state_id": state_id, "replica": replica, "seed": int(seed),
                        "decision_index": decision_index, "task_id": transition.task_id,
                        "chosen_action": int(transition.chosen_node_index),
                        "credit_mode": mode, "oracle_advantage": oracle_advantage,
                        "oracle_sign": oracle_sign, "raw_credit": raw,
                        "raw_return": float(credit.raw_return),
                        "normalized_training_credit": normalized_credit,
                        "credit_sign": normalized_sign, "raw_credit_sign": raw_sign,
                        "false_reinforcement": bool(normalized_sign > 0 and oracle_sign < 0),
                        "false_suppression": bool(normalized_sign < 0 and oracle_sign > 0),
                        "effective_horizon_ms": float(credit.effective_horizon_ms),
                        "credit_boundary_censored": bool(credit.credit_boundary_censored),
                        "normalization_mean": float(credit.normalization_mean),
                        "normalization_std": float(credit.normalization_std),
                        "rollout_sample_count": len(transitions),
                        "normalized_chosen_regret": float(reference.normalized_chosen_regret),
                    })
            for mode, full in mode_frames.items():
                rollout_rows.append({
                    "replica": replica, "seed": int(seed), "credit_mode": mode,
                    "rollout_sample_count": len(full),
                    "normalization_mean": float(full.normalization_mean.iloc[0]),
                    "normalization_std": float(full.normalization_std.iloc[0]),
                    "boundary_censoring_rate": float(full.credit_boundary_censored.mean()),
                    "complete_horizon_rate": float((~full.credit_boundary_censored).mean()),
                    "mean_effective_horizon_ms": float(full.effective_horizon_ms.mean()),
                })
            print(f"Stage A recovered replica={replica} seed={seed}", flush=True)
    return pd.DataFrame(trace_rows), pd.DataFrame(audit_rows), pd.DataFrame(rollout_rows)


def implementation_audit(trace: pd.DataFrame, rho: float) -> pd.DataFrame:
    prior = pd.read_csv(HORIZON_SOURCE / "physical_horizon_return_trace.csv")
    chosen = trace[trace.credit_mode != "CURRENT_CT_GAE"].copy()
    chosen["label"] = chosen.credit_mode.str.extract(r"(\d+MS)", expand=False).map(
        lambda value: f"PHYSICAL_{value}")
    prior = prior.merge(chosen[["state_id", "chosen_action", "label"]],
        left_on=["state_id", "forced_action", "label"],
        right_on=["state_id", "chosen_action", "label"], validate="one_to_one")
    prior["formula_reconstructed_return"] = (
        prior.cumulative_discounted_reward
        + np.exp(-rho * prior.elapsed_s) * prior.critic_value)
    prior["formula_absolute_error"] = np.abs(
        prior.formula_reconstructed_return - prior.bootstrapped_return)
    merged = chosen.merge(prior[["state_id", "label", "bootstrapped_return",
        "formula_reconstructed_return", "formula_absolute_error"]],
        on=["state_id", "label"], validate="one_to_one")
    merged["trainer_vs_diagnostic_absolute_error"] = np.abs(
        merged.raw_return - merged.bootstrapped_return)
    return merged[["state_id", "replica", "seed", "decision_index", "task_id",
        "chosen_action", "credit_mode", "label", "raw_return", "bootstrapped_return",
        "formula_reconstructed_return", "formula_absolute_error",
        "trainer_vs_diagnostic_absolute_error", "credit_boundary_censored"]]


def alignment_summary(trace: pd.DataFrame) -> pd.DataFrame:
    rows = []
    current = trace[trace.credit_mode == "CURRENT_CT_GAE"]
    for mode in MODES:
        frame = trace[trace.credit_mode == mode]
        for replica in ("ALL", *REPLICAS):
            local = frame if replica == "ALL" else frame[frame.replica == replica]
            metrics = _bootstrap_metrics(
                local, _stable_int("stage-a", mode, replica) % 2**32)
            control = current if replica == "ALL" else current[current.replica == replica]
            difference = _paired_pairwise_difference(
                local, control, _stable_int("stage-a-diff", mode, replica) % 2**32)
            rows.append({"credit_mode": mode, "replica": replica,
                "samples": len(local), **metrics,
                "PAIRWISE_MINUS_CURRENT": difference[0],
                "PAIRWISE_MINUS_CURRENT_CI95_LOW": difference[1],
                "PAIRWISE_MINUS_CURRENT_CI95_HIGH": difference[2]})
    return pd.DataFrame(rows)


def gate_summary(alignment: pd.DataFrame, audit: pd.DataFrame,
                 implementation_correct: bool) -> pd.DataFrame:
    overall = alignment[alignment.replica.astype(str) == "ALL"].set_index("credit_mode")
    rows = []
    for horizon_ms in HORIZONS_MS:
        mode = f"PHYSICAL_HORIZON_{horizon_ms}MS"
        treatment = overall.loc[mode]
        control = overall.loc["CURRENT_CT_GAE"]
        replicas = alignment[(alignment.credit_mode == mode)
            & (alignment.replica.astype(str) != "ALL")]
        control_replicas = alignment[(alignment.credit_mode == "CURRENT_CT_GAE")
            & (alignment.replica.astype(str) != "ALL")].set_index("replica")
        consistent = 0
        for row in replicas.itertuples(index=False):
            baseline = control_replicas.loc[row.replica]
            if (row.PAIRWISE_CONCORDANCE > baseline.PAIRWISE_CONCORDANCE
                    or row.NORMALIZED_CREDIT_SIGN_ACCURACY
                    > baseline.NORMALIZED_CREDIT_SIGN_ACCURACY):
                consistent += 1
        complete = audit[(audit.credit_mode == mode) & ~audit.credit_boundary_censored]
        complete_pairwise = _pairwise_concordance(
            complete.normalized_training_credit, complete.oracle_advantage)
        boundary_not_explanation = bool(
            treatment.BOUNDARY_CENSORING_RATE < .5
            and complete_pairwise > control.PAIRWISE_CONCORDANCE + .05)
        criteria = {
            "sign_accuracy_gt_055": treatment.NORMALIZED_CREDIT_SIGN_ACCURACY > .55,
            "pairwise_gt_current_plus_005": treatment.PAIRWISE_CONCORDANCE
                > control.PAIRWISE_CONCORDANCE + .05,
            "pairwise_difference_ci_positive": treatment.PAIRWISE_MINUS_CURRENT_CI95_LOW > 0,
            "spearman_gt_current": treatment.SPEARMAN_RHO > control.SPEARMAN_RHO,
            "false_reinforcement_below_current": treatment.FALSE_REINFORCEMENT_RATE
                < control.FALSE_REINFORCEMENT_RATE,
            "replicas_consistent_at_least_2": consistent >= 2,
            "boundary_not_primary_explanation": boundary_not_explanation,
            "implementation_correct": implementation_correct,
        }
        rows.append({"credit_mode": mode, **criteria,
            "replicas_directionally_improved": consistent,
            "complete_subset_pairwise": complete_pairwise,
            "STAGE_A_GATE_PASS": bool(all(criteria.values()))})
    return pd.DataFrame(rows)


def select_mode(gates: pd.DataFrame, alignment: pd.DataFrame) -> str:
    passed = gates[gates.STAGE_A_GATE_PASS]
    if passed.empty:
        return "NONE"
    overall = alignment[(alignment.replica.astype(str) == "ALL")
        & alignment.credit_mode.isin(passed.credit_mode)].copy()
    best_pairwise = overall.PAIRWISE_CONCORDANCE.max()
    statistically_tied = overall[overall.PAIRWISE_CONCORDANCE_CI95_HIGH
        >= overall.loc[overall.PAIRWISE_CONCORDANCE.idxmax(),
                       "PAIRWISE_CONCORDANCE_CI95_LOW"]]
    if len(statistically_tied) > 1:
        chosen = min(int(mode.split("_")[-1].replace("MS", ""))
                     for mode in statistically_tied.credit_mode)
        return f"{chosen}MS"
    overall = overall.sort_values(
        ["PAIRWISE_CONCORDANCE", "NORMALIZED_REGRET", "FALSE_REINFORCEMENT_RATE"],
        ascending=[False, True, True])
    return overall.iloc[0].credit_mode.split("_")[-1]


def _not_run_tables(output: Path):
    pd.DataFrame([{"status": "NotRun", "reason": "Stage A gate pause"}]).to_csv(
        output / "stage_b_training_dynamics.csv", index=False)
    pd.DataFrame([{"status": "NotRun", "reason": "Stage A gate pause"}]).to_csv(
        output / "stage_b_development_performance.csv", index=False)
    pd.DataFrame([{"status": "NotRun", "reason": "Stage A gate pause"}]).to_csv(
        output / "stage_c_policy_objective_alignment.csv", index=False)


def write_stage_a_report(output: Path, flags: dict, alignment: pd.DataFrame,
                         gates: pd.DataFrame):
    overall = alignment[alignment.replica.astype(str) == "ALL"]
    table = overall[["credit_mode", "NORMALIZED_CREDIT_SIGN_ACCURACY",
        "PAIRWISE_CONCORDANCE", "SPEARMAN_RHO", "FALSE_REINFORCEMENT_RATE",
        "BOUNDARY_CENSORING_RATE"]]
    lines = ["# Minimal Physical-Horizon Credit Control", "",
        "## Stage A — Frozen Credit Alignment Gate", ""]
    lines.extend(f"- `{key} = {value}`" for key, value in flags.items())
    lines += ["", "| Credit mode | Normalized sign | Pairwise | Spearman | False reinforcement | Boundary censored |",
        "|---|---:|---:|---:|---:|---:|"]
    for row in table.itertuples(index=False):
        lines.append(f"| {row.credit_mode} | {row.NORMALIZED_CREDIT_SIGN_ACCURACY:.4f} | "
            f"{row.PAIRWISE_CONCORDANCE:.4f} | {row.SPEARMAN_RHO:.4f} | "
            f"{row.FALSE_REINFORCEMENT_RATE:.4f} | {row.BOUNDARY_CENSORING_RATE:.4f} |")
    lines += ["", "## Gate details", "", "```text\n" + gates.to_string(index=False) + "\n```", "",
        "Stage B and Stage C were not run in this invocation. The experiment specification "
        "forbids automatically crossing the Stage A gate; the generated Stage B/C CSV files "
        "therefore contain an explicit `NotRun` manifest.", "",
        "## Relation to Final Joint Scheduling Benchmark", "",
        "This gate tests only whether a finite physical-time credit target better represents "
        "the joint Network + Compute + Queue + Batch + SLO node value. It does not redefine "
        "the project as Physical-Horizon PPO or as an open-ended GAE study. No Reward, SLO, "
        "observation, Actor/Critic architecture, simulator, Batch, workload, topology, "
        "optimizer or policy-loss semantics were changed."]
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(output_dir=OUTPUT, config_path="configs/base.yaml"):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(load_config(config_path))
    models = _load_h72_models(config)
    samples = pd.read_csv(SOURCE / "sampled_joint_states.csv")
    manifest = []
    for replica in REPLICAS:
        checkpoint = CHECKPOINT_SOURCE / f"combined_replica_{replica}_horizon_72.pt"
        manifest.append({"stage": "A", "scenario": "combined", "arrival_rate": RATE,
            "replica": replica, "checkpoint": str(checkpoint),
            "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "state_source": str(SOURCE / "sampled_joint_states.csv"),
            "oracle_source": str(SOURCE / "joint_action_value_landscape.csv"),
            "credit_modes": "|".join(MODES), "rho": config["ppo"]["rho"],
            "gae_lambda": config["ppo"]["gae_lambda"],
            "normalization": "mean centering + population std + 1e-8",
            "stage_b_status": "NotRun pending Stage A gate authorization"})
    pd.DataFrame(manifest).to_csv(output / "experiment_manifest.csv", index=False)
    trace, state_audit, rollout_summary = recover_stage_a(config, models, samples)
    state_exact = bool(len(state_audit) == 150 and state_audit.STATE_MATCH_EXACT.all())
    state_audit["STATE_MATCH_EXACT_ALL"] = state_exact
    state_audit.to_csv(output / "stage_a_state_match_audit.csv", index=False)
    if not state_exact:
        raise RuntimeError("STATE_MATCH_EXACT=False; Stage A stopped")
    trace.to_csv(output / "stage_a_credit_trace.csv", index=False)
    implementation = implementation_audit(trace, float(config["ppo"]["rho"]))
    implementation_tolerance = 2e-5
    eligible_implementation = implementation[~implementation.credit_boundary_censored]
    censored_implementation = implementation[implementation.credit_boundary_censored]
    maximum_error = float(eligible_implementation.trainer_vs_diagnostic_absolute_error.max())
    censored_divergence = (float(censored_implementation.trainer_vs_diagnostic_absolute_error.max())
                           if len(censored_implementation) else 0.0)
    formula_error = float(implementation.formula_absolute_error.max())
    implementation_correct = bool(maximum_error <= implementation_tolerance
                                  and formula_error <= 1e-10)
    implementation["implementation_equivalence_eligible"] = (~implementation.credit_boundary_censored)
    implementation["implementation_tolerance"] = implementation_tolerance
    implementation["PHYSICAL_HORIZON_IMPLEMENTATION_CORRECT"] = implementation_correct
    implementation.to_csv(output / "stage_a_credit_implementation_audit.csv", index=False)
    alignment = alignment_summary(trace)
    alignment.to_csv(output / "stage_a_credit_alignment.csv", index=False)
    gates = gate_summary(alignment, trace, implementation_correct)
    selected = select_mode(gates, alignment) if implementation_correct else "NONE"
    gates["SELECTED_CREDIT_MODE"] = selected
    gates.to_csv(output / "stage_a_gate_summary.csv", index=False)
    rollout_summary.to_csv(output / "stage_a_rollout_summary.csv", index=False)
    selected_mode = (f"PHYSICAL_HORIZON_{selected}" if selected != "NONE" else None)
    selected_row = (alignment[(alignment.replica.astype(str) == "ALL")
        & (alignment.credit_mode == selected_mode)].iloc[0]
        if selected_mode is not None else None)
    flags = {
        "PHYSICAL_HORIZON_IMPLEMENTATION_CORRECT": implementation_correct,
        "STATE_MATCH_EXACT": state_exact,
        "STAGE_A_GATE_PASS": bool(gates.STAGE_A_GATE_PASS.any()),
        "SELECTED_CREDIT_MODE": selected,
        "SELECTED_RAW_CREDIT_SIGN_ACCURACY": ("NotSelected" if selected_row is None
            else float(selected_row.RAW_CREDIT_SIGN_ACCURACY)),
        "SELECTED_NORMALIZED_CREDIT_SIGN_ACCURACY": ("NotSelected" if selected_row is None
            else float(selected_row.NORMALIZED_CREDIT_SIGN_ACCURACY)),
        "SELECTED_PAIRWISE_CONCORDANCE": ("NotSelected" if selected_row is None
            else float(selected_row.PAIRWISE_CONCORDANCE)),
        "SELECTED_SPEARMAN_RHO": ("NotSelected" if selected_row is None
            else float(selected_row.SPEARMAN_RHO)),
        "SELECTED_FALSE_REINFORCEMENT_RATE": ("NotSelected" if selected_row is None
            else float(selected_row.FALSE_REINFORCEMENT_RATE)),
        "STAGE_B_RUN": False, "TRAINING_STABLE": "NotRun",
        "TREATMENT_POLICY_PAIRWISE_BETTER": "NotRun",
        "TREATMENT_POLICY_RANK_BETTER": "NotRun",
        "TREATMENT_POLICY_REGRET_BETTER": "NotRun",
        "REPLICA_STABILITY_IMPROVED": "NotRun",
        "COMBINED_GOODPUT_NON_DEGRADED": "NotRun",
        "COMBINED_VIOLATION_NON_DEGRADED": "NotRun",
        "CATASTROPHIC_TAIL_PRESENT": "NotRun",
        "CREDIT_FIX_SUCCESSFUL": False,
        "FINAL_CLASSIFICATION": ("PHYSICAL_HORIZON_CREDIT_NOT_SUFFICIENT"
            if selected == "NONE" else "INCONCLUSIVE"),
        "ROOT_CAUSE_CONFIDENCE": "HIGH" if selected == "NONE" else "MEDIUM",
        "NEXT_RECOMMENDED_DIRECTION": ("DESIGN_ALTERNATIVE_MINIMAL_ACTION_ALIGNED_CREDIT"
            if selected == "NONE" else "STAGE_A_GATE_PASSED_AWAIT_STAGE_B_AUTHORIZATION"),
        "MAX_IMPLEMENTATION_ABSOLUTE_ERROR": maximum_error,
        "MAX_FORMULA_RECONSTRUCTION_ERROR": formula_error,
        "MAX_CENSORED_DIAGNOSTIC_DIVERGENCE": censored_divergence,
    }
    _not_run_tables(output)
    pd.DataFrame([flags]).to_csv(output / "final_comparison.csv", index=False)
    write_stage_a_report(output, flags, alignment, gates)
    print(flags, flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    arguments = parser.parse_args()
    main(arguments.output_dir, arguments.config)






