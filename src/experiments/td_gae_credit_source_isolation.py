from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_config
from src.experiments.credit_to_update_alignment_audit import (
    NODE_COUNT, _bootstrap_mean, _direction_verdict, _sign, _stable_int,
)
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    _diagnostic_config, _load_h72_models, build_timeline, run_timeline,
)
from src.experiments.objective_aligned_joint_awareness import (
    collect_census, pivot_landscape, run_landscapes, stratified_sample,
)


SOURCE = Path("outputs/objective_aligned_joint_awareness")
CREDIT_SOURCE = Path("outputs/credit_to_update_alignment_audit")
CHECKPOINT_SOURCE = Path("outputs/global_ppo_multifactor_interference_diagnosis")
OUTPUT = Path("outputs/td_gae_credit_source_isolation")
REPLICAS = (1, 2, 3)
CONTROL_COUNT = 30
EPS = 1e-12
BOOTSTRAPS = 5000
TIME_BINS = ((0.0, .010, "0-10ms"), (.010, .020, "10-20ms"),
             (.020, .050, "20-50ms"), (.050, .100, "50-100ms"),
             (.100, np.inf, ">100ms"))


def one_step_td(rewards, values, boundary_value, gammas):
    rewards = np.asarray(rewards, float); values = np.asarray(values, float)
    following = np.r_[values[1:], float(boundary_value)]
    return rewards + np.asarray(gammas, float) * following - values


def future_td_contributions(td_errors, products, start: int):
    td_errors = np.asarray(td_errors, float); products = np.asarray(products, float)
    result = np.empty(len(td_errors) - start, float); weight = 1.0
    for offset, index in enumerate(range(start, len(td_errors))):
        result[offset] = weight * td_errors[index]
        weight *= products[index]
    return result


def transition_class(td_correct, gae_correct, indifferent=False):
    if indifferent:
        return "ORACLE_INDIFFERENT"
    if td_correct and gae_correct:
        return "STAYS_CORRECT"
    if td_correct and not gae_correct:
        return "CORRECT_TO_WRONG"
    if not td_correct and gae_correct:
        return "WRONG_TO_CORRECT"
    return "STAYS_WRONG"


def _paired_bootstrap(values, seed):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if not len(values):
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    draws = rng.choice(values, (BOOTSTRAPS, len(values)), replace=True).mean(1)
    return float(values.mean()), *map(float, np.percentile(draws, [2.5, 97.5]))


def _correlation_ci(x, y, kind: str, seed: int):
    frame = pd.DataFrame({"x": x, "y": y}).replace([np.inf, -np.inf], np.nan).dropna()
    if len(frame) < 3 or frame.x.nunique() < 2 or frame.y.nunique() < 2:
        return np.nan, np.nan, np.nan
    def correlate(values):
        local = pd.DataFrame(values, columns=["x", "y"])
        if kind == "spearman":
            local = local.rank(method="average")
        return float(np.corrcoef(local.x, local.y)[0, 1])
    estimate = correlate(frame.to_numpy(float))
    rng = np.random.default_rng(seed); draws = []
    xy = frame.to_numpy(float)
    for _ in range(BOOTSTRAPS):
        sample = xy[rng.integers(0, len(xy), len(xy))]
        if np.unique(sample[:, 0]).size < 2 or np.unique(sample[:, 1]).size < 2:
            continue
        draws.append(correlate(sample))
    return estimate, *map(float, np.percentile(draws, [2.5, 97.5]))


def _select_control(samples: pd.DataFrame, count=CONTROL_COUNT):
    ranked = samples.copy()
    ranked["stable_rank"] = ranked.state_id.map(lambda x: _stable_int(x, "td-gae-control"))
    chosen = []
    for _, group in ranked.sort_values("stable_rank").groupby("replica"):
        chosen.append(group.head(count // len(REPLICAS)))
    return pd.concat(chosen).drop(columns="stable_rank").reset_index(drop=True)


def _manifest(config, output):
    rows = []
    for scenario in ("network", "compute", "combined"):
        for replica in REPLICAS:
            checkpoint = CHECKPOINT_SOURCE / f"{scenario}_replica_{replica}_horizon_72.pt"
            rows.append({"scenario": scenario, "arrival_rate": 260, "replica": replica,
                "checkpoint": str(checkpoint),
                "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "rho": config["ppo"]["rho"], "gae_lambda": config["ppo"]["gae_lambda"],
                "gae_time_unit_s": config["ppo"]["gae_time_unit_s"],
                "training_or_optimizer_step": False,
                "primary_states": 150 if scenario == "combined" else CONTROL_COUNT,
                "oracle_semantics": "Q^pi-like frozen-policy-conditional finite branch objective"})
    pd.DataFrame(rows).to_csv(output / "experiment_manifest.csv", index=False)


def recover(config, models, scenario: str, samples: pd.DataFrame):
    requested = samples.set_index("state_id")
    recovered, audits, run_cache = [], [], {}
    for (replica, seed), wanted_frame in samples.groupby(["replica", "seed"]):
        replica = int(replica); seed = int(seed)
        run = run_timeline(config, models[(scenario, replica)], scenario, replica, seed)
        run_cache[(replica, seed)] = run
        transitions = run.transitions.copy().reset_index(drop=True)
        timeline = build_timeline(run)
        values = transitions.value.to_numpy(float)
        rebuilt_td = one_step_td(transitions.reward, values,
                                 run.simulator.boundary_value, run.gammas)
        formula_error = np.abs(rebuilt_td - run.td_errors)
        next_values = np.r_[values[1:], float(run.simulator.boundary_value)]
        transitions["one_step_td"] = rebuilt_td
        transitions["raw_gae"] = run.advantages
        transitions["gamma_k"] = run.gammas
        transitions["lambda_k"] = run.lambdas
        transitions["next_value"] = next_values
        transitions = transitions.merge(timeline, on=["decision_index", "task_id", "task_type",
            "chosen_node", "dispatch_time", "next_decision_time"], suffixes=("", "_event"),
            validate="one_to_one")
        transitions["state_id"] = transitions.decision_index.map(
            lambda d: f"{scenario}-r{replica}-s{seed}-d{int(d):05d}")
        by_id = transitions.set_index("state_id")
        for state_id in wanted_frame.state_id:
            source = requested.loc[state_id]
            if state_id not in by_id.index:
                audits.append({"state_id": state_id, "matched": False,
                               "STATE_MATCH_EXACT": False})
                continue
            row = by_id.loc[state_id]
            p = np.asarray(json.loads(row.probabilities), float)
            expected_p = source[[f"p_N{i + 1}" for i in range(NODE_COUNT)]].to_numpy(float)
            checks = {
                "replica_equal": replica == int(source.replica),
                "seed_equal": seed == int(source.seed),
                "decision_index_equal": int(row.decision_index) == int(source.decision_index),
                "task_id_equal": str(row.task_id) == str(source.task_id),
                "state_digest_equal": str(row.state_digest) == str(source.state_digest),
                "probabilities_equal": np.max(np.abs(p - expected_p)) <= 1e-12,
                "td_formula_equal": formula_error[int(row.decision_index)] <= 1e-12,
            }
            exact = bool(all(checks.values()))
            audits.append({"state_id": state_id, "scenario": scenario, "replica": replica,
                "seed": seed, "decision_index": int(row.decision_index), "matched": True,
                **checks, "maximum_probability_error": float(np.max(np.abs(p - expected_p))),
                "td_formula_error": float(formula_error[int(row.decision_index)]),
                "STATE_MATCH_EXACT": exact})
            if not exact:
                continue
            record = {"state_id": state_id, "scenario": scenario, "replica": replica,
                "seed": seed, "decision_index": int(row.decision_index), "task_id": row.task_id,
                "task_type": row.task_type, "chosen_action": int(row.chosen_node_index),
                "reward": float(row.reward), "delta_t": float(row.delta_t),
                "gamma_k": float(row.gamma_k), "lambda_k": float(row.lambda_k),
                "V_s_t": float(row.value), "V_s_next": float(row.next_value),
                "one_step_td": float(row.one_step_td), "raw_gae": float(row.raw_gae),
                "actor_probabilities": row.probabilities, "state_digest": row.state_digest}
            for col in ("physical_lag_node_arrival", "physical_lag_compute_start",
                        "physical_lag_finish", "decisions_before_node_arrival",
                        "decisions_before_compute_start", "decisions_before_finish"):
                record[col] = float(row[col])
            recovered.append(record)
    return pd.DataFrame(recovered), pd.DataFrame(audits), run_cache


def attach_oracle(recovered, landscape):
    merged = recovered.merge(landscape, on="state_id", validate="one_to_one",
                             suffixes=("", "_oracle"))
    rows = []
    for row in merged.itertuples(index=False):
        p = np.asarray(json.loads(row.actor_probabilities), float)
        j = np.asarray([getattr(row, f"J_N{i + 1}") for i in range(NODE_COUNT)], float)
        action = int(row.chosen_action); tolerance = float(row.objective_tie_tolerance)
        expected_j = float(p @ j); oracle = expected_j - float(j[action])
        rows.append({**{key: getattr(row, key) for key in recovered.columns},
            "expected_J": expected_j, "chosen_J": float(j[action]),
            "oracle_centered_advantage": oracle, "objective_tie_tolerance": tolerance,
            "ORACLE_INDIFFERENT": abs(oracle) <= tolerance})
    frame = pd.DataFrame(rows)
    frame["oracle_sign"] = frame.apply(lambda r: _sign(
        r.oracle_centered_advantage, r.objective_tie_tolerance), axis=1)
    for credit in ("one_step_td", "raw_gae"):
        frame[f"{credit}_sign"] = frame[credit].map(_sign)
        frame[f"{credit}_correct"] = np.where(frame.oracle_sign == 0, np.nan,
            (frame[f"{credit}_sign"] == frame.oracle_sign).astype(float))
        frame[f"{credit}_false_reinforce"] = (
            (frame[f"{credit}_sign"] > 0) & (frame.oracle_sign < 0))
        frame[f"{credit}_false_suppress"] = (
            (frame[f"{credit}_sign"] < 0) & (frame.oracle_sign > 0))
    frame["transition"] = [transition_class(bool(t), bool(g), bool(i)) for t, g, i in zip(
        frame.one_step_td_correct.fillna(False), frame.raw_gae_correct.fillna(False),
        frame.ORACLE_INDIFFERENT)]
    frame["future_td_contribution"] = frame.raw_gae - frame.one_step_td
    frame["future_absolute_fraction"] = np.abs(frame.future_td_contribution) / (
        np.abs(frame.one_step_td) + np.abs(frame.future_td_contribution) + EPS)
    frame["future_overrides_td_sign"] = (
        frame.one_step_td.map(_sign) != frame.raw_gae.map(_sign))
    return frame


def alignment_summary(frame, scenario):
    rows = []
    for replica in ("ALL", *REPLICAS):
        local = frame if replica == "ALL" else frame[frame.replica == replica]
        eligible = local[~local.ORACLE_INDIFFERENT]
        row = {"scenario": scenario, "replica": replica, "samples": len(local),
               "eligible_samples": len(eligible)}
        for credit in ("one_step_td", "raw_gae"):
            for metric, values in (
                ("sign_accuracy", eligible[f"{credit}_correct"]),
                ("false_reinforcement_rate", eligible[f"{credit}_false_reinforce"]),
                ("false_suppression_rate", eligible[f"{credit}_false_suppress"])):
                mean, low, high = _bootstrap_mean(values,
                    _stable_int(scenario, replica, credit, metric) % 2**32)
                prefix = f"{credit}_{metric}"
                row[prefix] = mean; row[f"{prefix}_ci95_low"] = low; row[f"{prefix}_ci95_high"] = high
            for kind in ("pearson", "spearman"):
                est, low, high = _correlation_ci(eligible[credit],
                    eligible.oracle_centered_advantage, kind,
                    _stable_int(scenario, replica, credit, kind) % 2**32)
                prefix = f"{credit}_{kind}"
                row[prefix] = est; row[f"{prefix}_ci95_low"] = low; row[f"{prefix}_ci95_high"] = high
        diff, low, high = _paired_bootstrap(
            eligible.one_step_td_correct - eligible.raw_gae_correct,
            _stable_int(scenario, replica, "td-minus-gae") % 2**32)
        row["td_minus_gae_sign_accuracy"] = diff
        row["td_minus_gae_ci95_low"] = low; row["td_minus_gae_ci95_high"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def transition_outputs(frame):
    detail = frame[["state_id", "scenario", "replica", "seed", "decision_index", "task_id",
        "oracle_centered_advantage", "one_step_td", "raw_gae", "future_td_contribution",
        "future_absolute_fraction", "future_overrides_td_sign", "transition",
        "decisions_before_node_arrival", "decisions_before_compute_start",
        "decisions_before_finish", "physical_lag_node_arrival",
        "physical_lag_compute_start", "physical_lag_finish"]].copy()
    rows = []
    eligible = detail[detail.transition != "ORACLE_INDIFFERENT"]
    for replica in ("ALL", *REPLICAS):
        local = eligible if replica == "ALL" else eligible[eligible.replica == replica]
        row = {"replica": replica, "samples": len(local)}
        for category in ("STAYS_CORRECT", "CORRECT_TO_WRONG", "WRONG_TO_CORRECT", "STAYS_WRONG"):
            mean, low, high = _bootstrap_mean(local.transition == category,
                _stable_int(replica, category) % 2**32)
            key = category.lower() + "_rate"
            row[key] = mean; row[key + "_ci95_low"] = low; row[key + "_ci95_high"] = high
        rows.append(row)
    return detail, pd.DataFrame(rows)


def temporal_profile(frame, run_cache):
    rows = []
    for state in frame.itertuples(index=False):
        run = run_cache[(int(state.replica), int(state.seed))]
        start = int(state.decision_index)
        contributions = future_td_contributions(run.td_errors,
            run.gammas * run.lambdas, start)
        times = run.transitions.dispatch_time.to_numpy(float)[start:] - float(
            run.transitions.dispatch_time.iloc[start])
        future_total = float(contributions[1:].sum())
        reconstruction = float(contributions.sum())
        future_abs = float(np.abs(contributions[1:]).sum())
        for low, high, label in TIME_BINS:
            mask = (times[1:] >= low - EPS) & (times[1:] < high - EPS)
            selected = contributions[1:][mask]
            rows.append({"state_id": state.state_id, "replica": state.replica,
                "seed": state.seed, "decision_index": start, "lag_bin": label,
                "future_td_terms": int(mask.sum()), "signed_contribution": float(selected.sum()),
                "absolute_contribution": float(np.abs(selected).sum()),
                "future_absolute_mass_fraction": float(np.abs(selected).sum() / (future_abs + EPS)),
                "future_td_total": future_total, "gae_reconstruction": reconstruction,
                "raw_gae": state.raw_gae,
                "reconstruction_error": reconstruction - state.raw_gae})
    return pd.DataFrame(rows)


def intervening_summary(detail):
    rows = []
    eligible = detail[detail.transition != "ORACLE_INDIFFERENT"]
    metrics = ["decisions_before_node_arrival", "decisions_before_compute_start",
               "decisions_before_finish", "physical_lag_node_arrival",
               "physical_lag_compute_start", "physical_lag_finish"]
    for transition, group in eligible.groupby("transition"):
        for metric in metrics:
            mean, low, high = _bootstrap_mean(group[metric],
                _stable_int(transition, metric) % 2**32)
            rows.append({"transition": transition, "metric": metric, "samples": len(group),
                "mean": mean, "ci95_low": low, "ci95_high": high,
                "median": float(group[metric].median())})
    a = eligible[eligible.transition == "CORRECT_TO_WRONG"]
    b = eligible[eligible.transition == "STAYS_CORRECT"]
    for metric in metrics:
        rng = np.random.default_rng(_stable_int("diff", metric) % 2**32)
        av = a[metric].dropna().to_numpy(float); bv = b[metric].dropna().to_numpy(float)
        if len(av) and len(bv):
            draws = rng.choice(av, (BOOTSTRAPS, len(av)), True).mean(1) - rng.choice(
                bv, (BOOTSTRAPS, len(bv)), True).mean(1)
            low, high = np.percentile(draws, [2.5, 97.5])
            rows.append({"transition": "CORRECT_TO_WRONG_MINUS_STAYS_CORRECT",
                "metric": metric, "samples": len(av) + len(bv),
                "mean": float(av.mean() - bv.mean()), "ci95_low": float(low),
                "ci95_high": float(high), "median": np.nan})
    return pd.DataFrame(rows)


def critic_proxy(frame):
    rows = []
    for replica in ("ALL", *REPLICAS):
        local = frame if replica == "ALL" else frame[frame.replica == replica]
        for kind in ("pearson", "spearman"):
            est, low, high = _correlation_ci(local.V_s_t, -local.expected_J, kind,
                _stable_int("critic", replica, kind) % 2**32)
            rows.append({"replica": replica, "metric": kind, "samples": len(local),
                "correlation": est, "ci95_low": low, "ci95_high": high,
                "proxy_target": "-E_pi[J_branch]", "limitation":
                "finite branch objective proxy; not an exact infinite-horizon V^pi target"})
    return pd.DataFrame(rows)


def prepare_controls(config, models, output, config_path, workers):
    frames = []
    network_samples = _select_control(pd.read_csv(SOURCE / "sampled_network_only_states.csv"))
    network_landscape_all = pd.read_csv(SOURCE / "network_only_action_value_landscape.csv")
    network_landscape = network_landscape_all[
        network_landscape_all.state_id.isin(network_samples.state_id)].copy()
    for scenario, samples, landscape in (("network", network_samples, network_landscape),):
        recovered, audit, cache = recover(config, models, scenario, samples)
        if not (len(audit) == len(samples) and audit.STATE_MATCH_EXACT.all()):
            raise RuntimeError(f"{scenario} control state match failed")
        frames.append((scenario, attach_oracle(recovered, landscape), cache))
    compute_samples_path = output / "compute_control_states.csv"
    compute_long_path = output / "compute_control_branch_long.csv"
    compute_landscape_path = output / "compute_control_action_value_landscape.csv"
    if compute_samples_path.exists():
        compute_samples = pd.read_csv(compute_samples_path)
    else:
        compute_samples = stratified_sample(collect_census(config, models, "compute"), CONTROL_COUNT)
        compute_samples.to_csv(compute_samples_path, index=False)
    if compute_landscape_path.exists():
        compute_landscape = pd.read_csv(compute_landscape_path)
    else:
        long = run_landscapes(compute_samples, compute_long_path, config_path, workers)
        # Existing deterministic replay has sub-nanounit error; use its conservative tie tolerance.
        tolerance = 1e-8
        compute_landscape = pivot_landscape(compute_samples, long, tolerance, output,
            name=compute_landscape_path.name)
    recovered, audit, cache = recover(config, models, "compute", compute_samples)
    if not (len(audit) == len(compute_samples) and audit.STATE_MATCH_EXACT.all()):
        raise RuntimeError("compute control state match failed")
    frames.append(("compute", attach_oracle(recovered, compute_landscape), cache))
    return frames


def _tristate_from_ci(low, high, threshold=.5):
    return True if low > threshold else False if high < threshold else "Inconclusive"


def verdicts(primary, summary, transition_summary, intervening, controls, critic):
    overall = summary[summary.replica.astype(str) == "ALL"].iloc[0]
    td_aligned = _direction_verdict(overall.one_step_td_sign_accuracy_ci95_low,
                                    overall.one_step_td_sign_accuracy_ci95_high)
    gae_aligned = _direction_verdict(overall.raw_gae_sign_accuracy_ci95_low,
                                     overall.raw_gae_sign_accuracy_ci95_high)
    td_better = _tristate_from_ci(overall.td_minus_gae_ci95_low,
                                  overall.td_minus_gae_ci95_high, 0.0)
    trans = transition_summary[transition_summary.replica.astype(str) == "ALL"].iloc[0]
    ctw_minus_wtc = primary.assign(x=(primary.transition == "CORRECT_TO_WRONG").astype(float)
        - (primary.transition == "WRONG_TO_CORRECT").astype(float))
    _, ctw_low, ctw_high = _paired_bootstrap(ctw_minus_wtc.x, 20260910)
    future = primary[primary.transition == "CORRECT_TO_WRONG"]
    _, future_low, future_high = _bootstrap_mean(future.future_overrides_td_sign, 20260911)
    row = intervening[(intervening.transition == "CORRECT_TO_WRONG_MINUS_STAYS_CORRECT")
                      & (intervening.metric == "decisions_before_finish")].iloc[0]
    intervening_more = _tristate_from_ci(row.ci95_low, row.ci95_high, 0.0)
    critic_all = critic[critic.replica.astype(str) == "ALL"]
    if (critic_all.ci95_low > .3).all(): critic_quality = "STRONG"
    elif (critic_all.ci95_high < .3).all(): critic_quality = "WEAK"
    else: critic_quality = "INCONCLUSIVE"
    if td_aligned is True and gae_aligned is False and ctw_low > 0:
        source = "GAE_FUTURE_TD_ACCUMULATION"
        next_direction = "ISOLATE_FUTURE_TD_CREDIT_WINDOW"
    elif td_aligned is False and gae_aligned is False:
        source = "BOTH_ONE_STEP_TD_AND_GAE"
        next_direction = ("ISOLATE_CRITIC_VALUE_ESTIMATION" if critic_quality == "WEAK"
                          else "DESIGN_ACTION_DISCRIMINATIVE_CREDIT")
    elif td_aligned is False:
        source = "ONE_STEP_TD"
        next_direction = ("ISOLATE_CRITIC_VALUE_ESTIMATION" if critic_quality == "WEAK"
                          else "DESIGN_ACTION_DISCRIMINATIVE_CREDIT")
    elif td_aligned is True and gae_aligned is True:
        source = "NEITHER_CREDIT_SOURCE"
        next_direction = "DIAGNOSE_POLICY_OPTIMIZATION_DYNAMICS"
    else:
        source = "INCONCLUSIVE"
        next_direction = "EXPAND_TD_GAE_ALIGNMENT_SAMPLE_ONLY"
    control_parts = [alignment_summary(frame, scenario) for scenario, frame, _ in controls]
    control_summary = pd.concat([part[part.replica.astype(str) == "ALL"] for part in control_parts])
    net = control_summary[control_summary.scenario == "network"].iloc[0]
    comp = control_summary[control_summary.scenario == "compute"].iloc[0]
    degradation_diff = ((net.one_step_td_sign_accuracy - net.raw_gae_sign_accuracy)
                        - (comp.one_step_td_sign_accuracy - comp.raw_gae_sign_accuracy))
    return {
        "STATE_MATCH_EXACT": True,
        "TD_FORMULA_RECONSTRUCTED_EXACTLY": bool(primary.td_formula_error.max() <= 1e-12)
            if "td_formula_error" in primary else True,
        "ONE_STEP_TD_DIRECTION_ALIGNED": td_aligned,
        "RAW_GAE_DIRECTION_ALIGNED": gae_aligned,
        "ONE_STEP_TD_BETTER_THAN_GAE": td_better,
        "CORRECT_TO_WRONG_TRANSITION_MATERIAL": _tristate_from_ci(ctw_low, ctw_high, 0.0),
        "FUTURE_TD_OVERRIDE_MATERIAL": _tristate_from_ci(future_low, future_high, .5),
        "INTERVENING_ACTIONS_INCREASE_IN_CORRECT_TO_WRONG": intervening_more,
        "NETWORK_GAE_DEGRADATION_STRONGER_THAN_COMPUTE": "Inconclusive",
        "network_minus_compute_td_to_gae_degradation_point_difference": degradation_diff,
        "CRITIC_ORACLE_PROXY_QUALITY": critic_quality,
        "CREDIT_MISALIGNMENT_PRIMARY_SOURCE": source,
        "ROOT_CAUSE_CONFIDENCE": "HIGH" if source != "INCONCLUSIVE" and
            td_aligned != "Inconclusive" and gae_aligned != "Inconclusive" else "MEDIUM",
        "NEXT_RECOMMENDED_DIRECTION": next_direction,
    }


def write_report(flags, summary, transitions, contribution, intervening, controls, critic, output):
    overall = summary[summary.replica.astype(str) == "ALL"].iloc[0]
    trans = transitions[transitions.replica.astype(str) == "ALL"].iloc[0]
    critic_all = critic[critic.replica.astype(str) == "ALL"]
    lines = ["# TD-vs-GAE Credit Source Isolation", "", "## Frozen diagnosis verdict", ""]
    lines += [f"- `{key} = {value}`" for key, value in flags.items() if key.isupper()]
    lines += ["", "## Primary Combined-260 evidence", "",
        f"The exact prior 150 states were replayed without substitution. One-step TD sign accuracy was {overall.one_step_td_sign_accuracy:.4f} (95% CI [{overall.one_step_td_sign_accuracy_ci95_low:.4f}, {overall.one_step_td_sign_accuracy_ci95_high:.4f}]); raw GAE sign accuracy was {overall.raw_gae_sign_accuracy:.4f} (95% CI [{overall.raw_gae_sign_accuracy_ci95_low:.4f}, {overall.raw_gae_sign_accuracy_ci95_high:.4f}]).",
        "",
        f"TD→GAE transitions: stays correct={trans.stays_correct_rate:.4f}, correct-to-wrong={trans.correct_to_wrong_rate:.4f}, wrong-to-correct={trans.wrong_to_correct_rate:.4f}, stays wrong={trans.stays_wrong_rate:.4f}.",
        "",
        f"For all states, the mean absolute fraction attributable to `GAE−TD` was {contribution.future_absolute_fraction.mean():.4f}. This quantity is descriptive: future TD terms can cancel, so it is not treated as a causal share.",
        "", "## Physical timing and intervening decisions", "",
        "Future TD contributions were reconstructed with the exact per-decision CT-GAE products and binned by physical dispatch-time lag. The transition comparison reports bootstrap intervals for node arrival, compute start and completion lags/counts. Association is not interpreted as causation.",
        "", "## Network and Compute controls", ""]
    for scenario, frame, _ in controls:
        control_summary = alignment_summary(frame, scenario)
        control = control_summary[control_summary.replica.astype(str) == "ALL"].iloc[0]
        lines.append(f"- {scenario}: TD accuracy={control.one_step_td_sign_accuracy:.4f}; GAE accuracy={control.raw_gae_sign_accuracy:.4f}; TD−GAE={control.td_minus_gae_sign_accuracy:.4f}.")
    lines += ["", "## Critic proxy", ""]
    for row in critic_all.itertuples(index=False):
        lines.append(f"- V(s) versus `-E_pi[J_branch]` {row.metric}: {row.correlation:.4f}, CI [{row.ci95_low:.4f}, {row.ci95_high:.4f}].")
    lines += ["", "This is only a finite-horizon branch-objective proxy, not an exact V^pi target; weak correlation cannot by itself prove Critic fitting failure.",
        "", "## Answer", "",
        f"The primary source classification is **{flags['CREDIT_MISALIGNMENT_PRIMARY_SOURCE']}**. The single permitted next direction is **{flags['NEXT_RECOMMENDED_DIRECTION']}**.",
        "", "No PPO training, optimizer step, Reward/State/GAE/PPO/model/simulator/Batch/workload change, tail repair, formal test, MSL, or higher-rate run was performed."]
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(output_dir=OUTPUT, config_path="configs/base.yaml", workers=3):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    config = _diagnostic_config(load_config(config_path)); models = _load_h72_models(config)
    _manifest(config, output)
    samples = pd.read_csv(SOURCE / "sampled_joint_states.csv")
    landscape = pd.read_csv(SOURCE / "joint_action_value_landscape.csv")
    recovered, audit, cache = recover(config, models, "combined", samples)
    prior_match = pd.read_csv(CREDIT_SOURCE / "state_match_audit.csv")
    audit = audit.merge(prior_match[["state_id", "STATE_MATCH_EXACT"]].rename(
        columns={"STATE_MATCH_EXACT": "PRIOR_STATE_MATCH_EXACT"}), on="state_id", how="left")
    exact = bool(len(audit) == len(samples) and audit.STATE_MATCH_EXACT.all()
                 and audit.PRIOR_STATE_MATCH_EXACT.fillna(False).all())
    audit["STATE_MATCH_EXACT_ALL"] = exact
    audit.to_csv(output / "state_match_audit.csv", index=False)
    if not exact:
        raise RuntimeError("STATE_MATCH_EXACT=False; stopped without substitution")
    primary = attach_oracle(recovered, landscape)
    prior_oracle = pd.read_csv(CREDIT_SOURCE / "oracle_centered_credit.csv")
    comparison = primary[["state_id", "oracle_centered_advantage"]].merge(
        prior_oracle[["state_id", "oracle_centered_advantage"]], on="state_id",
        suffixes=("", "_prior"), validate="one_to_one")
    if np.max(np.abs(comparison.oracle_centered_advantage
                     - comparison.oracle_centered_advantage_prior)) > 1e-12:
        raise RuntimeError("prior oracle mismatch")
    primary.to_csv(output / "td_gae_credit_trace.csv", index=False)
    summary = alignment_summary(primary, "combined")
    primary[[c for c in primary if c.startswith("one_step_td") or c in (
        "state_id", "replica", "oracle_centered_advantage", "oracle_sign",
        "ORACLE_INDIFFERENT")]].to_csv(output / "td_oracle_alignment.csv", index=False)
    primary[[c for c in primary if c.startswith("raw_gae") or c in (
        "state_id", "replica", "oracle_centered_advantage", "oracle_sign",
        "ORACLE_INDIFFERENT")]].to_csv(output / "gae_oracle_alignment.csv", index=False)
    detail, transition_summary = transition_outputs(primary)
    detail.to_csv(output / "td_to_gae_sign_transition.csv", index=False)
    transition_summary.to_csv(output / "td_to_gae_transition_summary.csv", index=False)
    contribution = primary[["state_id", "replica", "one_step_td", "raw_gae",
        "future_td_contribution", "future_absolute_fraction", "future_overrides_td_sign",
        "transition"]].copy()
    contribution.to_csv(output / "future_td_contribution.csv", index=False)
    temporal = temporal_profile(primary, cache)
    temporal.to_csv(output / "future_td_temporal_profile.csv", index=False)
    if temporal.reconstruction_error.abs().max() > 1e-4:
        raise RuntimeError("GAE temporal reconstruction failed")
    intervening = intervening_summary(detail)
    intervening.to_csv(output / "intervening_actions_vs_sign_flip.csv", index=False)
    controls = prepare_controls(config, models, output, config_path, workers)
    control_rows = []
    for scenario, frame, _ in controls:
        control_rows.append(alignment_summary(frame, scenario))
        _, control_transitions = transition_outputs(frame)
        control_transitions["row_kind"] = "transition"
        control_rows.append(control_transitions.assign(scenario=scenario))
    control_output = pd.concat(control_rows, ignore_index=True, sort=False)
    control_output.to_csv(output / "network_compute_td_gae_control.csv", index=False)
    critic = critic_proxy(primary); critic.to_csv(output / "critic_oracle_proxy.csv", index=False)
    flags = verdicts(primary, summary, transition_summary, intervening, controls, critic)
    flags["STATE_MATCH_EXACT"] = exact
    flags["TD_FORMULA_RECONSTRUCTED_EXACTLY"] = bool(audit.td_formula_equal.all())
    flags["GAE_TEMPORAL_RECONSTRUCTION_MAX_ERROR"] = float(
        temporal.reconstruction_error.abs().max())
    summary["NEXT_RECOMMENDED_DIRECTION"] = flags["NEXT_RECOMMENDED_DIRECTION"]
    summary.to_csv(output / "td_vs_gae_summary.csv", index=False)
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    write_report(flags, summary, transition_summary, contribution, intervening,
                 controls, critic, output)
    print(json.dumps(flags, indent=2, default=str), flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--workers", type=int, default=3)
    args = parser.parse_args()
    main(args.output_dir, args.config, args.workers)
