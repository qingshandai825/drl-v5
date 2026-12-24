"""Check the exact paired grid before combining episodes, then compute paper statistics."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments.final_paper_baseline_comparison import (
    A2C, B, BATCH, GRID, KEY, METRICS, NAMES, PPO, REFERENCE, TIMES, cmp, count_check, read, require,
)

DRAWS, RNG_SEED = 10000, 212802
UNITS = dict(slo_goodput="tasks/s", violation_rate="fraction", max_queue_depth="tasks",
             tail_event="fraction", tasks_processed_in_batch_ratio="fraction",
             **{m: "s" for m in TIMES})


def validate(frame, audit, names):
    expected = {(r, s, name, i) for r, s in GRID for name in names
                for i in (cmp.REPLICAS if name in NAMES[2:] else (0,))}
    require(len(frame) == len(expected)
            and set(zip(frame.rate, frame.seed, frame.algorithm, frame.replica)) == expected,
            "Duplicate or missing episode")
    require(len(frame.merge(audit, on=list(audit), validate="many_to_one")) == len(frame),
            "Trace, disturbance or measurement count mismatch")
    count_check(frame)
    learned = frame.algorithm.isin(NAMES[2:])
    gate = frame.algorithm.eq("BAC-PPO")
    require(frame.horizon.eq(learned.astype(int)*144).all() and frame.gate.eq(gate).all()
            and frame.source.eq("new").eq(~learned).all()
            and frame.intervention_rate.between(0, 1).all()
            and frame.loc[~gate, "intervention_rate"].eq(0).all(), "Wrong gate, source or horizon")
    require(np.isfinite(frame[list(cmp.METRICS)]).all().all()
            and frame[list(cmp.METRICS)].ge(0).all().all()
            and frame.p99_e2e.ge(frame.p95_e2e).all()
            and frame.max_queue_depth.mod(1).eq(0).all(), "Bad metrics")
    recorded = frame[~frame.algorithm.eq("A2C")]
    full_tasks = recorded[BATCH] * recorded.measured_tasks
    require(frame[BATCH].isna().eq(frame.algorithm.eq("A2C")).all()
            and recorded[BATCH].between(0, 1).all()
            and np.allclose(full_tasks, full_tasks.round(), atol=1e-8, rtol=0), "Invalid batch share")


def combine(learned, new, audit, manifest):
    validate(learned, audit, NAMES[2:])
    validate(new, audit, NAMES[:2])
    require(len(learned.merge(pd.DataFrame(manifest).rename(columns={"sha256": "checkpoint_sha256"}),
                              on=["algorithm", "replica", "horizon", "checkpoint_sha256"],
                              validate="many_to_one")) == 240, "Wrong checkpoint")
    frame = pd.concat([new, learned], ignore_index=True)
    frame["tail_event"] = ((frame.p99_e2e >= 1.) | (frame.max_queue_depth >= 50)).astype(int)
    frame["scenario"] = B.SCENARIO
    frame["local_mode"] = "batch_reorder"
    frame["sampling_seed"] = frame.sampling_seed.astype("Int64")
    frame["slo_met_tasks"] = (frame.slo_goodput * B.MEASUREMENT_S).round().astype(int)
    cols = [*KEY, "algorithm", "replica", "horizon", "source", "scenario", "local_mode", "gate",
            "intervention_rate", *METRICS, "system_cost_rate", "slo_met_tasks", *audit.columns[2:],
            "sampling_seed", "checkpoint_sha256"]
    return frame[cols].sort_values([*KEY, "algorithm", "replica"]).reset_index(drop=True)


def aggregate(raw, by_replica=False):
    keys = ["rate", "algorithm"]
    if by_replica:
        raw = raw.loc[raw.horizon.eq(144)]
        keys.append("replica")
    groups = raw.groupby(keys, sort=False)
    table = groups[[*METRICS[:-1], "intervention_rate"]].mean()
    table["runs"] = groups.size()
    table["tail_events"] = groups.tail_event.sum()
    table["tail_event_rate"] = groups.tail_event.mean()
    table["worst_queue"] = groups.max_queue_depth.max()
    table["worst_p99_e2e"] = groups.p99_e2e.max()
    return table.reset_index().sort_values(keys, key=lambda x: x.map(dict(zip(NAMES, range(4))))
                                           if x.name == "algorithm" else x)


def paired(raw):
    # Same RNG stream, load order and product resampling as ppo_gate_extended_evaluation.paired.
    rng = np.random.default_rng(RNG_SEED)
    rows = []
    for rate, cell in raw.groupby("rate"):
        ri = rng.integers(0, 3, (DRAWS, 3))
        si = rng.integers(0, 10, (DRAWS, 10))
        for metric in METRICS:
            matrices = {k: g.pivot(index="replica", columns="seed", values=metric).to_numpy()
                        for k, g in cell.groupby("algorithm")}
            for baseline in NAMES[:3]:
                # Broadcast the single matched greedy row only inside the difference.
                delta = matrices["BAC-PPO"] - matrices[baseline]
                missing = metric == BATCH and baseline == "A2C"
                if missing:
                    mean = low = high = np.nan
                    status = "unavailable"
                else:
                    require(delta.shape == (3, 10) and np.isfinite(delta).all(), "Incomplete pairing")
                    mean = delta.mean()
                    values = delta[ri[:, :, None], si[:, None, :]].mean(axis=(1, 2))
                    low, high = np.quantile(values, [.025, .975])
                    status = "higher" if low > 0 else "lower" if high < 0 else "includes_zero"
                rows.append(dict(rate=rate, method="BAC-PPO", baseline=baseline, metric=metric,
                                 unit=UNITS[metric], difference=mean, lower95=low, upper95=high,
                                 status=status, method_runs=30, baseline_runs=matrices[baseline].size,
                                 draws=0 if missing else DRAWS))
    return pd.DataFrame(rows)


def verify_stats(perf, replicas, pairs):
    require((len(perf), len(replicas), len(pairs)) == (16, 24, 108), "Incorrect table dimensions")
    require(perf.runs.sum() == 320 and replicas.runs.eq(10).all(), "Run counts")
    means = perf.set_index(["rate", "algorithm"])
    for row in pairs.itertuples():
        metric = "tail_event_rate" if row.metric == "tail_event" else row.metric
        expected = means.loc[(row.rate, "BAC-PPO"), metric] - means.loc[(row.rate, row.baseline), metric]
        require(np.isclose(row.difference, expected, equal_nan=True, rtol=0, atol=1e-12), "Wrong difference")
    # Compare against the separately published estimates, including both CI endpoints.
    prior = read(PPO / "paired_summary.csv").query(
        "method == 'PPO-Gate-144' and baseline == 'A2C-144'")
    metrics = list(cmp.METRICS[:-1])
    cols = ["difference", "lower95", "upper95"]
    def index(df):
        return df[df.metric.isin(metrics)].set_index(["rate", "metric"])[cols].sort_index()
    ref = index(prior)
    require(len(ref) == 28, "Historical interval grid")
    pd.testing.assert_frame_equal(index(pairs[pairs.baseline == "A2C"]), ref, atol=1e-12, rtol=1e-12)
    old = read(PPO / "performance_summary.csv").query("horizon == 144 and algorithm != 'PPO'").copy()
    old["algorithm"] = old.algorithm.replace({"PPO-Gate": "BAC-PPO"})
    old = old.set_index(["rate", "algorithm"]).sort_index()
    cols = [*metrics, "worst_queue", "runs", "tail_events"]
    pd.testing.assert_frame_equal(means.loc[old.index, cols], old[cols], check_dtype=False,
                                  atol=1e-12, rtol=1e-12)


def protocol(cfg, manifest):
    sources = [PPO / "episode_summary.csv", A2C / "episode_summary.csv", REFERENCE,
               PPO / "paired_summary.csv", PPO / "performance_summary.csv",
               A2C / "checkpoint_summary.csv", PPO / "checkpoint_summary.csv",
               Path("data/benchmark_profiles.csv"), cmp.OUTPUT / "final/protocol.json"]
    return dict(
        scenario=B.SCENARIO, rates_tasks_s=B.RATES, test_seeds=cmp.FINAL_TEST_SEEDS,
        runs=dict(zip(NAMES, (40, 40, 120, 120))), training="Static-260, existing 144 rollouts, no retraining",
        workload_seed="seed", disturbance_seed="seed + 200000", policy_sampling_seed="seed + 300000 (learned only)",
        workload=dict(process="Poisson", task_mix=cfg["workload"]["task_mix"], slo_s=cfg["workload"]["slo_s"]),
        topology=cfg["topology"], batch=cfg["batch"], service_times=read(cfg["benchmark_file"]).to_dict("records"),
        warmup_s=B.WARMUP_S, measurement_s=B.MEASUREMENT_S, duration_s=B.DURATION, drain_until_empty=True,
        disturbance_windows_s=B.WINDOWS, center_index="disturbance_seed % 3", added_network_s=.02,
        slow_nodes="default_rng(disturbance_seed).choice(9, size=3, replace=False)",
        compute_dynamics=cfg["compute_dynamics"], lambda_ref_rr=B.LAMBDA_REF_RR,
        simulator="SafeReorderGlobalSimulator", local_controller="SafeBatchReorderHeuristic",
        policies={"Greedy": "GreedyPolicy", "BA-Greedy": "BatchAwareGreedyFIFO (routing only, lambda_batch=1)",
                  "A2C": "A2C-144 separate", "BAC-PPO": "PPO-Gate-144"},
        gate=dict(only="BAC-PPO", mode="enforce", max_normalized_backlog=1., max_delta_L=None,
                  min_slo_slack=None, fallback="TrackedBatchAwareGreedy"),
        checkpoint_manifest=manifest, training_seeds=[78001, 78144], reward=cfg["reward"],
        evidence=dict(ppo="c5da6cb", a2c="5e2fab2", gate_replay="724d1aa",
                      batch_ratio="Greedy and BA-Greedy measured, BAC-PPO matched reference, A2C unavailable",
                      trace="joint SHA-256 via benchmark._trace_hash, component hashes regenerated",
                      historical_counts="verify violation_rate == 1 - round(slo_goodput * 20) / measured_tasks"),
        units=UNITS, aggregation="equal episode weight, percentiles per run, peak over nodes per run",
        eligibility="arrival_time in [5,25), include drain completions",
        tail_event="p99_e2e >= 1.0 or max_queue_depth >= 50",
        bootstrap=dict(rng="numpy.default_rng", seed=RNG_SEED, iterations=DRAWS,
                       quantiles=[.025, .975], difference="BAC-PPO minus baseline",
                       pairing="independently resample 3 replica and 10 seed indices, Cartesian product per rate",
                       deterministic_baselines="one shared measurement per seed, no replication of observations"),
        source_sha256_lf={p.as_posix(): hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
                          for p in sources})


def publish(cfg, manifest, audit, learned, new, output):
    raw = combine(learned, new, audit, manifest)
    perf, replicas, pairs = aggregate(raw), aggregate(raw, True), paired(raw)
    verify_stats(perf, replicas, pairs)
    for name, table in [("episode", raw), ("performance", perf), ("replica", replicas),
                        ("paired", pairs), ("trace_audit", audit)]:
        table.to_csv(output / f"{name}_summary.csv", index=False)
    (output / "protocol.json").write_text(json.dumps(protocol(cfg, manifest), indent=2,
                                                     ensure_ascii=False) + "\n", encoding="utf-8")
    from src.experiments.final_paper_report import render
    render(output, raw, perf, pairs)
    print(f"Verified 320 episodes. Report: {output / 'report.md'}")
