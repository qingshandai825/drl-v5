from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import clone_config, load_config
from src.experiments import counterfactual_action_causality_audit as audit
from src.experiments import counterfactual_action_causality_pipeline as pipeline
from src.policies.local_batch_ppo_safety import load_safety_checkpoint


def _cell_stem(scenario: str, rate: int, seed: int) -> str:
    return f"{scenario}_{rate}_{seed}"


def _run_cell(config, model, census, manifest, scenario, rate, seed):
    manifest_lookup = manifest.set_index("decision_id").to_dict("index")
    expected = census[(census.scenario == scenario) &
        (census.arrival_rate_tasks_per_second == rate) &
        (census.environment_seed == seed)]
    branch_rows, bypass_rows, oracle_rows = [], [], []
    spec = audit.episode_spec(config, scenario, rate, seed)

    def callback(snapshot: audit.DecisionSnapshot):
        if not (config["experiment"]["warmup_s"] <= snapshot.now <
                config["experiment"]["warmup_s"] +
                config["experiment"]["measurement_s"]):
            return
        selection = manifest_lookup[snapshot.decision_id]
        selected = bool(selection["selected_for_long_horizon"])
        probability = float(selection["sampling_probability"])
        branches, bypass, _, _, task_maps = audit.audit_snapshot(
            config, model, snapshot, selected, probability)
        branch_rows.extend(branches); bypass_rows.extend(bypass)
        if selected:
            oracle_rows.append(audit.classify_long_decision(
                snapshot, branches, task_maps, probability))

    simulator, _ = audit.run_capture(config, spec, model, callback)
    observed = pd.DataFrame([row for row in simulator.true_decision_rows
                             if row["measurement_phase"]])
    if (observed.decision_id.tolist() != expected.decision_id.tolist()
            or observed.ppo_action.tolist() != expected.ppo_action.tolist()
            or not np.allclose(observed.time, expected.time, atol=1e-12)):
        raise AssertionError("Resumed formal replay pass diverged from census trajectory")
    return (pd.DataFrame(branch_rows), pd.DataFrame(bypass_rows),
            pd.DataFrame(oracle_rows), len(observed))


def _write_partial(partials: Path, stem: str, branches, bypass, oracle,
                   direct_count: int) -> None:
    branches.to_csv(partials / f"{stem}.branches.csv", index=False)
    if not bypass.empty:
        bypass.to_csv(partials / f"{stem}.bypass.csv", index=False)
    if not oracle.empty:
        oracle.to_csv(partials / f"{stem}.oracle.csv", index=False)
    metadata = {"stem": stem, "direct_decisions": direct_count,
        "long_decisions": len(oracle), "branch_rows": len(branches),
        "bypass_rows": len(bypass)}
    (partials / f"{stem}.done.json").write_text(
        json.dumps(metadata, indent=2), encoding="utf-8")


def _read_parts(partials: Path, suffix: str) -> pd.DataFrame:
    files = sorted(partials.glob(f"*.{suffix}.csv"))
    return pd.concat([pd.read_csv(path) for path in files], ignore_index=True)


def _finalize(output: Path, census: pd.DataFrame, branches: pd.DataFrame,
              bypass: pd.DataFrame, oracle: pd.DataFrame):
    derived = ["original_oracle_action", "safety_oracle_action",
        "original_objective_regret", "delta_j_batch_vs_fifo",
        "bypassed_misses_caused", "other_misses_prevented",
        "net_deadline_miss_effect", "causality_type"]
    # A resumed run may read an already-finalized census. Remove only prior
    # derived columns before merging so finalization is idempotent.
    census = census.drop(columns=[column for column in census.columns
        if any(column == name or column.startswith(f"{name}_")
               for name in derived)])
    oracle = oracle.merge(census[["decision_id", "measurement_phase"]], on="decision_id")
    audited = census.merge(oracle[["decision_id", "original_oracle_action",
        "safety_oracle_action", "original_objective_regret", "delta_j_batch_vs_fifo",
        "bypassed_misses_caused", "other_misses_prevented",
        "net_deadline_miss_effect", "causality_type"]], on="decision_id", how="left")
    seed_cell = audit._seed_metrics(oracle)
    seed_population = pipeline._seed_population_summary(oracle)
    population = pipeline._population_metrics(seed_population)
    types = audit._type_summary(oracle)
    margins = audit._margin_summary(oracle)
    reward = oracle[oracle.ppo_action != "FIFO_HEAD"].copy()
    safe = oracle[["decision_id", "scenario", "arrival_rate_tasks_per_second",
        "environment_seed", "ppo_action", "safe_heuristic_action",
        "original_oracle_action", "safety_oracle_action", "safe_matches_ppo",
        "safe_matches_original_oracle", "safe_matches_safety_oracle",
        "original_safety_oracle_disagree", "ppo_j_original", "safe_j_original",
        "oracle_j_original", "sampling_probability", "sampling_weight"]]
    audited.to_csv(output / "audited_decisions.csv", index=False)
    branches.to_csv(output / "action_branch_values.csv", index=False)
    bypass.to_csv(output / "bypass_task_counterfactuals.csv", index=False)
    oracle.to_csv(output / "oracle_action_summary.csv", index=False)
    reward.to_csv(output / "reward_decomposition.csv", index=False)
    types.to_csv(output / "causality_type_summary.csv", index=False)
    margins.to_csv(output / "safety_margin_bins.csv", index=False)
    seed_cell.to_csv(output / "seed_level_summary.csv", index=False)
    seed_population.to_csv(output / "seed_population_summary.csv", index=False)
    population.to_csv(output / "population_summary.csv", index=False)
    safe.to_csv(output / "safe_vs_ppo_vs_oracle.csv", index=False)
    return pipeline._write_diagnosis(
        output, census, oracle, population, margins, reward, types)


def run_resume(config, output_dir="outputs/counterfactual_action_causality_audit"):
    output = Path(output_dir); partials = output / "partials"
    output.mkdir(parents=True, exist_ok=True); partials.mkdir(parents=True, exist_ok=True)
    cfg = clone_config(config); cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 5.0; cfg["experiment"]["measurement_s"] = 20.0
    model = load_safety_checkpoint(cfg,
        "outputs/local_ppo_true_decision_sample_sufficiency/checkpoint_50k.pt")
    passed, _ = audit.validate_replay(cfg, model, output)
    if not passed:
        return {"COUNTERFACTUAL_REPLAY_VALIDATED": False}
    census = pd.read_csv(output / "audited_decisions.csv")
    # A finalized file may contain oracle columns; census keys remain unchanged.
    manifest = pd.read_csv(output / "long_horizon_sampling_manifest.csv")
    total = len(audit.SCENARIOS) * len(audit.PRIMARY_RATES) * len(audit.TEST_SEEDS)
    done = 0
    for scenario in audit.SCENARIOS:
        for rate in audit.PRIMARY_RATES:
            for seed in audit.TEST_SEEDS:
                stem = _cell_stem(scenario, rate, seed)
                marker = partials / f"{stem}.done.json"
                if marker.exists():
                    done += 1
                    print(f"Resume skip {done}/{total}: {stem}", flush=True)
                    continue
                branches, bypass, oracle, direct = _run_cell(
                    cfg, model, census, manifest, scenario, rate, seed)
                _write_partial(partials, stem, branches, bypass, oracle, direct)
                done += 1
                print(f"Resume audit {done}/{total}: {stem} direct={direct} "
                      f"long={len(oracle)}", flush=True)
    branches = _read_parts(partials, "branches")
    oracle = _read_parts(partials, "oracle")
    bypass_files = list(partials.glob("*.bypass.csv"))
    bypass = (pd.concat([pd.read_csv(path) for path in sorted(bypass_files)],
                        ignore_index=True) if bypass_files else pd.DataFrame())
    return _finalize(output, census, branches, bypass, oracle)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir",
        default="outputs/counterfactual_action_causality_audit")
    args = parser.parse_args(); run_resume(load_config(args.config), args.output_dir)


if __name__ == "__main__":
    main()
