from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import pickle
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.experiments import observable_state_target_stochasticity_audit as previous
from src.experiments.stratified_attribution_sample_expansion import REGIMES


OUTPUT = Path("outputs/counterfactual_expectation_mc_convergence")
LEGACY = Path("outputs/observable_state_target_stochasticity_audit")
K_VALUES = (8, 12, 16, 24, 32)
SUCCESSIVE = ((8, 12), (12, 16), (16, 24), (24, 32))
NEW_OMEGAS = tuple(range(9, 33))
NODE_COUNT = 9
EPS = 1e-12


def _sha(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def frozen_states() -> tuple[pd.DataFrame, pd.DataFrame]:
    legacy = pd.read_csv(LEGACY / "audit_state_manifest.csv")
    current = previous.select_states(pd.read_pickle(previous.SOURCE / "stratified_samples.pkl"))
    keys = ["state_id", "replica", "seed", "decision_index", "task_id"]
    audit = legacy[keys].merge(current[keys], on="state_id", how="outer",
                               suffixes=("_legacy", "_current"), indicator=True)
    for key in keys[1:]:
        audit[f"{key}_exact"] = audit[f"{key}_legacy"].astype(str).eq(
            audit[f"{key}_current"].astype(str))
    audit["STATE_SET_MATCH_EXACT"] = (audit._merge.eq("both") &
        audit[[f"{key}_exact" for key in keys[1:]]].all(axis=1))
    if len(audit) != 90 or not audit.STATE_SET_MATCH_EXACT.all():
        raise RuntimeError("STATE_SET_MATCH_EXACT=False")
    return current.reset_index(drop=True), audit


def _specs(states: pd.DataFrame):
    keys = ["state_id", "replica", "seed", "decision_index", "task_id", "state_digest"]
    return states[keys].to_dict("records")


def run_new_realizations(states: pd.DataFrame, output: Path,
                         config_path: str, workers: int) -> pd.DataFrame:
    partials = output / "partials"; partials.mkdir(parents=True, exist_ok=True)
    specs = _specs(states)
    pending = [(spec, omega) for spec in specs for omega in NEW_OMEGAS
               if not (partials / f"{spec['state_id']}_omega_{omega:02d}.pkl").exists()]
    if pending:
        with ProcessPoolExecutor(max_workers=workers,
                initializer=previous._worker_initialize, initargs=(config_path,)) as executor:
            futures = {executor.submit(previous._run_realization, spec, omega): (spec, omega)
                       for spec, omega in pending}
            for done, future in enumerate(as_completed(futures), 1):
                spec, omega = futures[future]
                rows = future.result()
                with (partials / f"{spec['state_id']}_omega_{omega:02d}.pkl").open("wb") as handle:
                    pickle.dump(rows, handle, protocol=pickle.HIGHEST_PROTOCOL)
                if done % 10 == 0 or done == len(pending):
                    print(f"new future realizations {done}/{len(pending)}", flush=True)
    rows = []
    for spec in specs:
        for omega in NEW_OMEGAS:
            with (partials / f"{spec['state_id']}_omega_{omega:02d}.pkl").open("rb") as handle:
                rows.extend(pickle.load(handle))
    return pd.DataFrame(rows)


def legacy_match(combined: pd.DataFrame, output: Path) -> pd.DataFrame:
    legacy = pd.read_csv(LEGACY / "pathwise_counterfactual_values.csv", dtype=str,
                         keep_default_na=False)
    copied = pd.read_csv(output / "pathwise_counterfactual_values.csv", dtype=str,
                         keep_default_na=False)
    copied = copied[pd.to_numeric(copied.omega) <= 8]
    keys = ["state_id", "forced_action", "omega"]
    columns = ["replica", "seed", "decision_index", "task_id", "rng_state_digest",
               "state_digest", "future_realization_digest", "objective_j"]
    audit = legacy[keys + columns].merge(copied[keys + columns], on=keys,
        how="outer", suffixes=("_legacy", "_combined"), indicator=True)
    exact_cols = []
    for column in columns:
        name = f"{column}_exact"; exact_cols.append(name)
        left, right = audit[f"{column}_legacy"], audit[f"{column}_combined"]
        audit[name] = left.astype(str).eq(right.astype(str))
    audit["LEGACY_K8_MATCH_EXACT"] = audit._merge.eq("both") & audit[exact_cols].all(axis=1)
    audit.to_csv(output / "legacy_realization_match_audit.csv", index=False)
    if len(audit) != 6480 or not audit.LEGACY_K8_MATCH_EXACT.all():
        raise RuntimeError("LEGACY_K8_MATCH_EXACT=False")
    return audit


def replay_audits(pathwise: pd.DataFrame, states: pd.DataFrame, output: Path):
    expected_state = states.set_index("state_id").state_digest
    expected_rng = states.set_index("state_id").rng_state_digest
    initial = pathwise[["state_id", "omega", "forced_action", "state_digest",
                        "rng_state_digest", "privileged_features"]].copy()
    initial["state_digest_expected"] = initial.state_id.map(expected_state)
    initial["rng_state_digest_expected"] = initial.state_id.map(expected_rng)
    initial["state_digest_exact"] = initial.state_digest.eq(initial.state_digest_expected)
    initial["rng_state_digest_exact"] = initial.rng_state_digest.eq(initial.rng_state_digest_expected)
    initial["privileged_current_digest"] = initial.privileged_features.map(
        lambda value: previous._digest(json.loads(value) if isinstance(value, str) else value))
    initial["privileged_current_exact"] = initial.groupby(
        "state_id").privileged_current_digest.transform("nunique").eq(1)
    initial["INITIAL_STATE_MATCH_EXACT"] = (initial.state_digest_exact &
        initial.rng_state_digest_exact & initial.privileged_current_exact)
    initial.to_csv(output / "initial_state_replay_audit.csv", index=False)

    cols = ["state_id", "omega", "forced_action", "future_workload_seed",
        "future_disturbance_seed", "future_policy_seed", "workload_suffix_digest",
        "network_suffix_digest", "compute_suffix_digest", "future_realization_digest"]
    future = pathwise[cols].copy()
    future["crn_digest"] = future.future_realization_digest
    future["WITHIN_REALIZATION_CRN_MATCH"] = future.groupby(
        ["state_id", "omega"]).crn_digest.transform("nunique").eq(1)
    variation = future.drop_duplicates(["state_id", "omega"]).groupby(
        "state_id").crn_digest.nunique()
    future["BETWEEN_REALIZATION_VARIATION"] = future.state_id.map(variation).eq(32)
    future.to_csv(output / "future_realization_audit.csv", index=False)
    if not initial.INITIAL_STATE_MATCH_EXACT.all():
        raise RuntimeError("INITIAL_STATE_MATCH_EXACT=False")
    if not future.WITHIN_REALIZATION_CRN_MATCH.all():
        raise RuntimeError("WITHIN_REALIZATION_CRN_MATCH=False")
    if not future.BETWEEN_REALIZATION_VARIATION.all():
        raise RuntimeError("BETWEEN_REALIZATION_VARIATION=False")
    return initial, future


def _rank_metrics(values: np.ndarray, reference: np.ndarray,
                  se_reference: np.ndarray | None = None,
                  pathwise_reference: np.ndarray | None = None) -> dict:
    agreements = []; clear_agreements = []; clear_pairs = 0
    for left in range(NODE_COUNT):
        for right in range(left + 1, NODE_COUNT):
            expected = np.sign(reference[right] - reference[left])
            current = np.sign(values[right] - values[left])
            agreements.append(1.0 if current == expected else
                              (0.5 if current == 0 or expected == 0 else 0.0))
            if se_reference is not None or pathwise_reference is not None:
                if pathwise_reference is not None:
                    paired = pathwise_reference[:, right] - pathwise_reference[:, left]
                    gap_se = float(np.std(paired, ddof=1) / math.sqrt(len(paired)))
                else:
                    gap_se = math.sqrt(se_reference[left] ** 2 + se_reference[right] ** 2)
                threshold = 1.96 * gap_se
                if abs(reference[right] - reference[left]) > threshold:
                    clear_pairs += 1
                    clear_agreements.append(1.0 if current == expected else
                                            (0.5 if current == 0 else 0.0))
    spread = float(reference.max() - reference.min())
    selected = int(np.argmin(values)); optimal = int(np.argmin(reference))
    return {
        "PAIRWISE_CONCORDANCE": float(np.mean(agreements)),
        "CLEAR_PAIRWISE_CONCORDANCE": (float(np.mean(clear_agreements))
                                       if clear_agreements else np.nan),
        "CLEAR_PAIR_COUNT": clear_pairs,
        "SPEARMAN": float(pd.Series(values).rank().corr(pd.Series(reference).rank())),
        "TOP1_AGREEMENT": float(selected == optimal),
        "NORMALIZED_REGRET": float((reference[selected] - reference[optimal]) /
                                   max(spread, EPS)),
    }


def expected_tables(pathwise: pd.DataFrame, states: pd.DataFrame, output: Path):
    metadata = states.set_index("state_id")
    probabilities = {row.state_id: np.asarray(json.loads(row.probabilities), float)
                     for row in pathwise.drop_duplicates("state_id").itertuples(index=False)}
    value_rows = []; rank_rows = []; path_noise_rows = []; signal_rows = []
    arrays = {}
    for state_id, group in pathwise.groupby("state_id", sort=False):
        matrix = group.pivot(index="omega", columns="forced_action",
                             values="objective_j").sort_index().to_numpy(float)
        if matrix.shape != (32, NODE_COUNT):
            raise RuntimeError(f"incomplete 32x9 matrix for {state_id}: {matrix.shape}")
        policy = probabilities[state_id]; arrays[state_id] = {"pathwise": matrix}
        top = np.argmin(matrix, axis=1)
        pairwise = []
        for left in range(32):
            for right in range(left + 1, 32):
                pairwise.append(previous._rank_agreement(matrix[left], matrix[right]))
        path_noise_rows.append({"state_id": state_id,
            "PAIRWISE_FLIP_RATE": 1.0 - float(np.mean(pairwise)),
            "TOP1_STABILITY": float(np.bincount(top, minlength=NODE_COUNT).max() / 32)})
        future_variance = np.var(matrix, axis=0, ddof=1)
        for k in K_VALUES:
            subset = matrix[:k]; mean = subset.mean(axis=0); std = subset.std(axis=0, ddof=1)
            se = std / math.sqrt(k); advantage = float(policy @ mean) - mean
            arrays[state_id][k] = {"mean": mean, "std": std, "se": se, "advantage": advantage}
            order = np.argsort(mean)
            rank_rows.append({"state_id": state_id, "K": k,
                "best_node": f"N{order[0] + 1}", "second_best_node": f"N{order[1] + 1}",
                "best_minus_second_gap": float(mean[order[1]] - mean[order[0]]),
                "rank_order": " ".join(f"N{action + 1}" for action in order)})
            for action in range(NODE_COUNT):
                value_rows.append({"state_id": state_id, "K": k,
                    "candidate_action": action, "candidate_node": f"N{action + 1}",
                    "J_mean": mean[action], "J_std": std[action], "J_SE": se[action],
                    "J_CI_low": mean[action] - 1.96 * se[action],
                    "J_CI_high": mean[action] + 1.96 * se[action],
                    "A_expected": advantage[action]})
            signal = float(np.var(mean, ddof=1)); noise = float(np.mean(np.var(subset, axis=0, ddof=1)))
            signal_rows.append({"state_id": state_id, "K": k,
                "ACTION_SIGNAL_VARIANCE": signal, "FUTURE_NOISE_VARIANCE": noise,
                "MEAN_ESTIMATION_NOISE_VARIANCE": noise / k,
                "SIGNAL_TO_FUTURE_NOISE_RATIO_K": signal / (noise + EPS),
                "SIGNAL_TO_MEAN_ESTIMATION_NOISE_RATIO": signal / (noise / k + EPS)})
    meta_cols = ["replica", "seed", "decision_index", "task_id", "task_type", *REGIMES.values()]
    meta = metadata[meta_cols].reset_index()
    values = pd.DataFrame(value_rows).merge(meta, on="state_id", validate="many_to_one")
    rankings = pd.DataFrame(rank_rows).merge(meta, on="state_id", validate="many_to_one")
    path_noise = pd.DataFrame(path_noise_rows).merge(meta, on="state_id", validate="one_to_one")
    signal = pd.DataFrame(signal_rows).merge(meta, on="state_id", validate="many_to_one")
    values.to_csv(output / "expected_value_by_K.csv", index=False)
    values.to_csv(output / "monte_carlo_uncertainty.csv", index=False)
    rankings.to_csv(output / "expected_ranking_by_K.csv", index=False)
    signal.to_csv(output / "signal_noise_convergence.csv", index=False)
    return arrays, values, rankings, path_noise, signal


def best_uncertainty(arrays: dict, states: pd.DataFrame, output: Path):
    rows = []
    for state_id, by_k in arrays.items():
        mean = by_k[32]["mean"]; se = by_k[32]["se"]; order = np.argsort(mean)
        best, second = int(order[0]), int(order[1])
        independent_se = math.sqrt(se[best] ** 2 + se[second] ** 2)
        paired_differences = by_k["pathwise"][:, second] - by_k["pathwise"][:, best]
        paired_se = float(np.std(paired_differences, ddof=1) / math.sqrt(len(paired_differences)))
        gap = float(mean[second] - mean[best]); lower = gap - 1.96 * paired_se
        rows.append({"state_id": state_id, "best_action": best, "best_node": f"N{best + 1}",
            "second_action": second, "second_node": f"N{second + 1}",
            "Delta_best_second": gap, "independent_combined_J_SE": independent_se,
            "paired_gap_J_SE": paired_se,
            "gap_CI_low": lower, "gap_CI_high": gap + 1.96 * paired_se,
            "CLEAR_BEST": bool(lower > 0), "NEAR_TIE": bool(lower <= 0)})
    frame = pd.DataFrame(rows).merge(states[["state_id", "replica", *REGIMES.values()]],
                                     on="state_id", validate="one_to_one")
    frame.to_csv(output / "best_action_uncertainty.csv", index=False)
    return frame


def convergence_tables(arrays, states, best, path_noise, output):
    meta = states.set_index("state_id")
    state_rows = []
    for state_id, by_k in arrays.items():
        reference = by_k[32]
        for k in K_VALUES[:-1]:
            metrics = _rank_metrics(by_k[k]["mean"], reference["mean"], reference["se"], by_k["pathwise"])
            state_rows.append({"state_id": state_id, "K": k, **metrics})
    state_metrics = pd.DataFrame(state_rows).merge(
        states[["state_id", "replica", *REGIMES.values()]], on="state_id", validate="many_to_one")

    scope_rows = []
    scopes = [("ALL", "ALL", np.ones(len(state_metrics), bool))]
    for replica in (1, 2, 3): scopes.append(("REPLICA", str(replica), state_metrics.replica.eq(replica)))
    for name, flag in REGIMES.items(): scopes.append(("REGIME", name, state_metrics[flag]))
    for scope, value, mask in scopes:
        for k, group in state_metrics[mask].groupby("K"):
            clear_count = int(group.CLEAR_PAIR_COUNT.sum())
            clear_pairwise = (float(np.average(group.CLEAR_PAIRWISE_CONCORDANCE.dropna(),
                weights=group.loc[group.CLEAR_PAIRWISE_CONCORDANCE.notna(), "CLEAR_PAIR_COUNT"]))
                if clear_count else np.nan)
            scope_rows.append({"scope": scope, "scope_value": value, "K": k,
                "states": group.state_id.nunique(),
                "ALL_PAIR_COUNT": int(len(group) * 36), "CLEAR_PAIR_COUNT": clear_count,
                "CLEARLY_SEPARATED_PAIR_RATE": clear_count / max(len(group) * 36, 1),
                "PAIRWISE_CONCORDANCE_TO_K32": group.PAIRWISE_CONCORDANCE.mean(),
                "CLEAR_PAIRWISE_CONCORDANCE_TO_K32": clear_pairwise,
                "SPEARMAN_TO_K32": group.SPEARMAN.mean(),
                "TOP1_AGREEMENT_TO_K32": group.TOP1_AGREEMENT.mean(),
                "NORMALIZED_REGRET_TO_K32": group.NORMALIZED_REGRET.mean()})
    ranking = pd.DataFrame(scope_rows)
    ranking.to_csv(output / "ranking_convergence_to_K32.csv", index=False)

    successive_rows = []; value_rows = []; sign_state_rows = []
    for state_id, by_k in arrays.items():
        for first, second in SUCCESSIVE:
            left, right = by_k[first], by_k[second]
            metrics = _rank_metrics(left["mean"], right["mean"])
            successive_rows.append({"state_id": state_id, "K1": first, "K2": second, **metrics,
                "MEAN_ABS_J_DELTA": float(np.mean(np.abs(right["mean"] - left["mean"]))),
                "MEAN_ABS_A_DELTA": float(np.mean(np.abs(right["advantage"] - left["advantage"])))})
            for action in range(NODE_COUNT):
                absolute = abs(right["mean"][action] - left["mean"][action])
                value_rows.append({"state_id": state_id, "candidate_action": action,
                    "candidate_node": f"N{action + 1}", "K1": first, "K2": second,
                    "ABS_DELTA": absolute,
                    "RELATIVE_DELTA": absolute / max(abs(left["mean"][action]), EPS)})
        reference_sign = np.sign(by_k[32]["advantage"])
        for k in K_VALUES[:-1]:
            sign = np.sign(by_k[k]["advantage"])
            sign_state_rows.append({"state_id": state_id, "K": k,
                "SIGN_AGREEMENT_TO_K32": float(np.mean(sign == reference_sign)),
                "FALSE_POSITIVE_SIGN": float(np.mean((sign > 0) & (reference_sign <= 0))),
                "FALSE_NEGATIVE_SIGN": float(np.mean((sign < 0) & (reference_sign >= 0)))})
    successive = pd.DataFrame(successive_rows).merge(
        states[["state_id", "replica", *REGIMES.values()]], on="state_id", validate="many_to_one")
    successive.to_csv(output / "successive_K_stability.csv", index=False)
    pd.DataFrame(value_rows).to_csv(output / "value_convergence_by_state_action.csv", index=False)
    sign_state = pd.DataFrame(sign_state_rows).merge(
        states[["state_id", "replica", *REGIMES.values()]], on="state_id", validate="many_to_one")
    sign_rows = []
    sign_scopes = [("ALL", "ALL", np.ones(len(sign_state), bool))]
    for replica in (1, 2, 3): sign_scopes.append(("REPLICA", str(replica), sign_state.replica.eq(replica)))
    for name, flag in REGIMES.items(): sign_scopes.append(("REGIME", name, sign_state[flag]))
    for scope, value, mask in sign_scopes:
        for k, group in sign_state[mask].groupby("K"):
            sign_rows.append({"scope": scope, "scope_value": value, "K": k,
                "states": group.state_id.nunique(),
                "SIGN_AGREEMENT_TO_K32": group.SIGN_AGREEMENT_TO_K32.mean(),
                "FALSE_POSITIVE_SIGN": group.FALSE_POSITIVE_SIGN.mean(),
                "FALSE_NEGATIVE_SIGN": group.FALSE_NEGATIVE_SIGN.mean()})
    signs = pd.DataFrame(sign_rows); signs.to_csv(output / "advantage_sign_convergence.csv", index=False)

    near_rows = []
    for scope, value, mask in [("ALL", "ALL", np.ones(len(best), bool))] + [
            ("REPLICA", str(replica), best.replica.eq(replica)) for replica in (1, 2, 3)] + [
            ("REGIME", name, best[flag]) for name, flag in REGIMES.items()]:
        group = best[mask]
        near_rows.append({"scope": scope, "scope_value": value, "states": len(group),
            "NEAR_TIE_STATE_RATE": group.NEAR_TIE.mean(), "CLEAR_BEST_STATE_RATE": group.CLEAR_BEST.mean()})
    near = pd.DataFrame(near_rows); near.to_csv(output / "near_tie_analysis.csv", index=False)

    noise_rows = []
    for k in K_VALUES:
        local = state_metrics[state_metrics.K == k] if k < 32 else None
        for row in path_noise.itertuples(index=False):
            if k == 32:
                agreement = 1.0; spearman = 1.0; top1 = 1.0
            else:
                metric = local[local.state_id == row.state_id].iloc[0]
                agreement = metric.PAIRWISE_CONCORDANCE; spearman = metric.SPEARMAN
                top1 = metric.TOP1_AGREEMENT
            noise_rows.append({"state_id": row.state_id, "K": k,
                "PATHWISE_PAIRWISE_FLIP_RATE": row.PAIRWISE_FLIP_RATE,
                "PATHWISE_TOP1_STABILITY": row.TOP1_STABILITY,
                "EXPECTED_PAIRWISE_TO_K32": agreement,
                "EXPECTED_SPEARMAN_TO_K32": spearman,
                "EXPECTED_TOP1_TO_K32": top1})
    noise = pd.DataFrame(noise_rows)
    noise.to_csv(output / "future_ranking_noise_vs_expected_convergence.csv", index=False)

    replica_regime = ranking[ranking.scope != "ALL"].merge(
        signs[signs.scope != "ALL"], on=["scope", "scope_value", "K", "states"], how="left")
    replica_regime.to_csv(output / "replica_regime_convergence.csv", index=False)
    return ranking, successive, signs, near, noise, state_metrics


def plots(ranking, values, output):
    overall = ranking[ranking.scope == "ALL"]
    fig, ax = plt.subplots(figsize=(6, 3.6))
    ax.plot(overall.K, overall.PAIRWISE_CONCORDANCE_TO_K32, marker="o", label="Pairwise")
    ax.plot(overall.K, overall.SPEARMAN_TO_K32, marker="o", label="Spearman")
    ax.set_ylim(0, 1.03); ax.set_xlabel("K"); ax.legend(); fig.tight_layout()
    fig.savefig(output / "ranking_convergence.png", dpi=180); plt.close(fig)
    se = values.groupby("K", as_index=False).J_SE.mean()
    fig, ax = plt.subplots(figsize=(6, 3.6)); ax.plot(se.K, se.J_SE, marker="o")
    ax.set_xlabel("K"); ax.set_ylabel("Mean J SE"); fig.tight_layout()
    fig.savefig(output / "monte_carlo_se_convergence.png", dpi=180); plt.close(fig)
    fig, ax = plt.subplots(figsize=(6, 3.6)); ax.plot(
        overall.K, overall.TOP1_AGREEMENT_TO_K32, marker="o")
    ax.set_ylim(0, 1.03); ax.set_xlabel("K"); ax.set_ylabel("Top1 agreement to K32")
    fig.tight_layout(); fig.savefig(output / "top1_convergence.png", dpi=180); plt.close(fig)


def final_dataset(values, rankings, best, states, converged: bool, output: Path):
    path = output / "expected_counterfactual_dataset.csv"
    if not converged:
        pd.DataFrame([{"status": "NotReady", "reason": "EXPECTED_TARGET_CONVERGED=False",
            "highest_budget_reference_K": 32,
            "note": "K32 is a finite-budget Monte Carlo reference, not mathematical ground truth"}]).to_csv(path, index=False)
        return
    final = values[values.K == 32].copy()
    rank = rankings[rankings.K == 32][["state_id", "rank_order"]]
    final = final.merge(rank, on="state_id", validate="many_to_one")
    final["expected_rank"] = final.groupby("state_id").J_mean.rank(method="min").astype(int)
    final["is_best"] = final.expected_rank.eq(1)
    final = final.merge(best[["state_id", "NEAR_TIE"]], on="state_id", validate="many_to_one")
    final["is_near_tie"] = final.NEAR_TIE
    final["target_K"] = 32
    final.to_csv(path, index=False)


def verdict(ranking, successive, signs, near, path_noise, signal, values, output):
    overall = ranking[(ranking.scope == "ALL")].set_index("K")
    sign = signs[signs.scope == "ALL"].set_index("K")
    k24 = overall.loc[24]
    clear_best_ids = set(pd.read_csv(output / "best_action_uncertainty.csv").query("CLEAR_BEST").state_id)
    state_metrics = pd.read_csv(output / "future_ranking_noise_vs_expected_convergence.csv")
    clear_top1 = state_metrics[(state_metrics.K == 24) & state_metrics.state_id.isin(clear_best_ids)].EXPECTED_TOP1_TO_K32.mean()
    successive_mean = successive.groupby(["K1", "K2"]).mean(numeric_only=True)
    late = successive_mean.loc[(24, 32)]; early1 = successive_mean.loc[(8, 12)]; early2 = successive_mean.loc[(12, 16)]
    changes_shrink = bool(late.MEAN_ABS_J_DELTA < early1.MEAN_ABS_J_DELTA and
                          late.MEAN_ABS_J_DELTA < early2.MEAN_ABS_J_DELTA and
                          late.PAIRWISE_CONCORDANCE >= early1.PAIRWISE_CONCORDANCE and
                          late.PAIRWISE_CONCORDANCE >= early2.PAIRWISE_CONCORDANCE)
    replicas = ranking[(ranking.scope == "REPLICA") & (ranking.K == 24)]
    replica_pass = ((replicas.PAIRWISE_CONCORDANCE_TO_K32 >= .93) &
                    (replicas.SPEARMAN_TO_K32 >= .85)).sum()
    replica_convergence = bool(replica_pass >= 2)
    regimes = ranking[(ranking.scope == "REGIME") & (ranking.K == 24)].set_index("scope_value")
    important = [name for name in ("HIGH_COUPLING", "NETWORK_TRADEOFF", "COMPUTE_TRADEOFF")
                 if name in regimes.index]
    regime_convergence = bool(all(regimes.loc[name].PAIRWISE_CONCORDANCE_TO_K32 >= .90
                                  and regimes.loc[name].SPEARMAN_TO_K32 >= .80 for name in important))
    gate = bool(k24.PAIRWISE_CONCORDANCE_TO_K32 >= .95 and k24.SPEARMAN_TO_K32 >= .90 and
        (k24.TOP1_AGREEMENT_TO_K32 >= .85 or clear_top1 >= .90) and
        sign.loc[24].SIGN_AGREEMENT_TO_K32 >= .90 and changes_shrink and
        replica_convergence and regime_convergence)
    if gate:
        classification = "EXPECTED_COUNTERFACTUAL_TARGET_CONVERGED"
        direction = "TRAIN_EXPECTED_COUNTERFACTUAL_VALUE_ESTIMATOR"
    elif not regime_convergence and k24.PAIRWISE_CONCORDANCE_TO_K32 >= .93:
        classification = "REGIME_SPECIFIC_NONCONVERGENCE"
        direction = "INCREASE_FUTURE_REALIZATIONS_FOR_UNCONVERGED_REGIMES_ONLY"
    else:
        classification = "MONTE_CARLO_TARGET_STILL_UNCONVERGED"
        direction = "INCREASE_FUTURE_REALIZATIONS_TO_64_ONLY"
    confidence = "HIGH" if classification != "REGIME_SPECIFIC_NONCONVERGENCE" else "MEDIUM"
    se = values.groupby("K").J_SE.mean()
    signal32 = signal[signal.K == 32]
    flags = {
        "STATE_SET_MATCH_EXACT": True, "LEGACY_K8_MATCH_EXACT": True,
        "INITIAL_STATE_MATCH_EXACT": True, "WITHIN_REALIZATION_CRN_MATCH": True,
        "BETWEEN_REALIZATION_VARIATION": True, "FINAL_K": 32,
        "TOTAL_BRANCH_RUNS": 90 * 9 * 32,
        "MEAN_PATHWISE_PAIRWISE_FLIP_RATE": float(path_noise.PAIRWISE_FLIP_RATE.mean()),
        "MEAN_PATHWISE_TOP1_STABILITY": float(path_noise.TOP1_STABILITY.mean()),
        "NEAR_TIE_STATE_RATE": float(near.query("scope == 'ALL'").NEAR_TIE_STATE_RATE.iloc[0]),
        "CLEAR_BEST_STATE_COUNT": len(clear_best_ids),
        **{f"K{k}_TO_K32_PAIRWISE": float(overall.loc[k].PAIRWISE_CONCORDANCE_TO_K32)
           for k in (8, 12, 16, 24)},
        "K24_TO_K32_SPEARMAN": float(k24.SPEARMAN_TO_K32),
        "K24_TO_K32_TOP1": float(k24.TOP1_AGREEMENT_TO_K32),
        "K24_TO_K32_CLEAR_TOP1": float(clear_top1),
        "K24_TO_K32_ADVANTAGE_SIGN_AGREEMENT": float(sign.loc[24].SIGN_AGREEMENT_TO_K32),
        **{f"MEAN_J_SE_K{k}": float(se.loc[k]) for k in (8, 16, 24, 32)},
        "SIGNAL_TO_FUTURE_NOISE_RATIO": float(signal32.SIGNAL_TO_FUTURE_NOISE_RATIO_K.mean()),
        "SIGNAL_TO_MEAN_ESTIMATION_NOISE_RATIO_K32": float(signal32.SIGNAL_TO_MEAN_ESTIMATION_NOISE_RATIO.mean()),
        "REPLICA_CONVERGENCE": replica_convergence,
        "REGIME_CONVERGENCE": regime_convergence,
        "EXPECTED_TARGET_CONVERGED": gate, "PRIMARY_CLASSIFICATION": classification,
        "ROOT_CAUSE_CONFIDENCE": confidence, "NEXT_RECOMMENDED_DIRECTION": direction,
    }
    lines = ["# Counterfactual Expectation Monte Carlo Convergence Audit", "",
        "## Final verdict", ""] + [f"- `{key} = {value}`" for key, value in flags.items()]
    lines += ["", "## Interpretation", "",
        "The original omega1-omega8 rows were reused byte-source-first from the previous pathwise CSV and were not regenerated. Only omega9-omega32 were added. All K estimates are nested prefixes of the same realization sequence. K=32 is the highest-budget Monte Carlo reference under this audit, not mathematical ground truth.", "",
        f"From K24 to K32, pooled pairwise={k24.PAIRWISE_CONCORDANCE_TO_K32:.4f}, Spearman={k24.SPEARMAN_TO_K32:.4f}, Top1={k24.TOP1_AGREEMENT_TO_K32:.4f}, and advantage-sign agreement={sign.loc[24].SIGN_AGREEMENT_TO_K32:.4f}. The clear-best Top1 rate is {clear_top1:.4f}, but its denominator is only {flags['CLEAR_BEST_STATE_COUNT']} state(s); near-tie states account for {flags['NEAR_TIE_STATE_RATE']:.2%}. The convergence decision combines these with value-change shrinkage, replica consistency, and trade-off/high-coupling regimes rather than treating K32 as an oracle.", "",
        "## Relation to Final Joint Scheduling Goal", "",
        "No Network, Compute, or future-workload predictor was added. The simulator samples multiple possible futures from the same current Network + Compute + Queue + Batch + SLO state to estimate the expected long-term joint system value of each Task-to-Node action. The future Global PPO Actor is not expected to predict a particular future trace; the intended credit target is Expected Counterfactual Node Value under future stochasticity.", "",
        f"The single next direction is `{direction}`. No estimator/PPO training, optimizer step, observation/privileged-feature/Reward/GAE/Actor/Critic/simulator/process/workload/Queue/Batch/topology change, P99 repair, MSL, or benchmark was performed."]
    pd.DataFrame([flags]).to_csv(output / "verdict_summary.csv", index=False)
    ranking.to_csv(output / "ranking_convergence_summary.csv", index=False)
    successive.groupby(["K1", "K2"], as_index=False).mean(numeric_only=True).to_csv(
        output / "successive_K_summary.csv", index=False)
    signs.to_csv(output / "advantage_sign_summary.csv", index=False)
    near.to_csv(output / "near_tie_summary.csv", index=False)
    signal.groupby("K", as_index=False).mean(numeric_only=True).to_csv(
        output / "signal_noise_summary.csv", index=False)
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return flags


def write_manifest(states, output):
    rows = []
    for replica in (1, 2, 3):
        checkpoint = previous.CHECKPOINTS / f"combined_replica_{replica}_horizon_72.pt"
        rows.append({"experiment": "counterfactual_expectation_mc_convergence",
            "scenario": "combined", "arrival_rate": 260, "replica": replica,
            "states": int((states.replica == replica).sum()), "legacy_K": 8,
            "new_omega_start": 9, "final_K": 32, "actions_per_state": 9,
            "legacy_branch_runs": 6480, "new_branch_runs": 19440,
            "total_branch_runs": 25920, "nested_prefix_design": True,
            "run_to_K32": True, "checkpoint": str(checkpoint),
            "checkpoint_sha256": _sha(checkpoint), "ppo_training_performed": False,
            "estimator_training_performed": False, "simulator_modified": False})
    pd.DataFrame(rows).to_csv(output / "experiment_manifest.csv", index=False)


def main(output_dir=OUTPUT, config_path="configs/base.yaml", workers=None,
         prepare_only=False, analyze_only=False):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    states, state_audit = frozen_states()
    state_audit.to_csv(output / "state_match_audit.csv", index=False)
    write_manifest(states, output)
    if prepare_only: return
    path = output / "pathwise_counterfactual_values.csv"
    if not analyze_only:
        new = run_new_realizations(states, output, config_path,
            int(workers or min(20, os.cpu_count() or 1)))
        new["candidate_node"] = new.forced_node
        new["omega_id"] = new.omega
        new["J"] = new.objective_j
        new["branch_valid"] = True
        new["crn_digest"] = new.future_realization_digest
        legacy_text = pd.read_csv(LEGACY / "pathwise_counterfactual_values.csv",
                                  dtype=str, keep_default_na=False)
        legacy_text["candidate_node"] = legacy_text.forced_node
        legacy_text["omega_id"] = legacy_text.omega
        legacy_text["J"] = legacy_text.objective_j
        legacy_text["branch_valid"] = "True"
        legacy_text["crn_digest"] = legacy_text.future_realization_digest
        new_text = new.astype(str)
        columns = list(dict.fromkeys([*legacy_text.columns, *new_text.columns]))
        combined_text = pd.concat([legacy_text.reindex(columns=columns, fill_value=""),
            new_text.reindex(columns=columns, fill_value="")], ignore_index=True)
        combined_text.to_csv(path, index=False)
    combined = pd.read_csv(path)
    legacy_match(combined, output)
    replay_audits(combined, states, output)
    arrays, values, rankings, path_noise, signal = expected_tables(combined, states, output)
    best = best_uncertainty(arrays, states, output)
    ranking, successive, signs, near, noise, state_metrics = convergence_tables(
        arrays, states, best, path_noise, output)
    plots(ranking, values, output)
    flags = verdict(ranking, successive, signs, near, path_noise, signal, values, output)
    final_dataset(values, rankings, best, states, bool(flags["EXPECTED_TARGET_CONVERGED"]), output)
    print(json.dumps(flags, indent=2), flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    main(args.output_dir, args.config, args.workers, args.prepare_only, args.analyze_only)
