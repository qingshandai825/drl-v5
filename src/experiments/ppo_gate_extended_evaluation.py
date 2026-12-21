"""Compare fixed PPO-144 with and without gating, RR, and matched historical runs."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.experiments import ppo_gate_algorithm_comparison as cmp
from src.experiments.ppo_gate_extended_training import OUTPUT, HORIZONS


METHODS = {"PPO": "off", "PPO-Gate": "enforce"}
KEYS = ["rate", "seed", "replica", "algorithm", "horizon"]
PAIRS = [
    ("PPO", 144, "PPO", 72), ("PPO-Gate", 144, "PPO-Gate", 72),
    ("PPO-Gate", 144, "PPO", 144), ("PPO-Gate", 144, "A2C", 144),
    ("PPO", 144, "A2C", 144), ("PPO-Gate", 144, "RR", 0),
]


def checkpoints(output):
    manifest = pd.read_csv(output / "checkpoint_summary.csv")
    reference = pd.read_csv(cmp.OUTPUT / "baseline_budget_check/checkpoint_summary.csv")
    expected = reference[reference.algorithm == "A2C"].set_index(["replica", "horizon"]).steps
    if (not manifest.set_index(["replica", "horizon"]).steps.sort_index().equals(expected.sort_index())
            or not manifest.query("horizon == 72").historical_match.eq(True).all()):
        raise ValueError("PPO training history or interaction budget mismatch")
    for row in manifest.itertuples():
        if cmp.file_sha256(Path(row.path)) != row.sha256:
            raise ValueError(f"Bad checkpoint hash {row.path}")
    return {r.replica: Path(r.path) for r in manifest.itertuples() if r.horizon == max(HORIZONS)}


def evaluate(rate, seed, paths):
    torch.set_num_threads(1)
    b = cmp.benchmark
    cfg = b._resolved_config(cmp.config_for("configs/base.yaml"))
    workload = cmp.generate_workload_trace(rate, b.DURATION, cfg["workload"]["task_mix"],
                                           cfg["workload"]["slo_s"], seed)
    network, compute, _ = cmp.build_scenario(cfg, "combined", seed + 200000, b.WINDOWS)
    digest = b._trace_hash(workload, network, compute)
    rows = []
    for algorithm, replica in [("RR", 0)] + [(a, r) for r in cmp.REPLICAS for a in METHODS]:
        policy = (cmp.RoundRobinPolicy() if algorithm == "RR" else
                  b._ppo_policy(cfg, paths[replica], METHODS[algorithm], seed))
        result = b._run_sim(cfg, workload, policy, network, compute, rate)
        reward = cfg["reward"]
        cost = (reward["alpha"] * result.holding_cost + reward["beta"] * result.deadline_misses)
        intervention = (np.mean([d["intervened"] for d in policy.decision_log
                                 if d["measurement_eligible"]]) if algorithm == "PPO-Gate" else np.nan)
        rows.append(dict(rate=rate, seed=seed, trace_hash=digest, algorithm=algorithm, replica=replica,
                         horizon=144 if replica else 0, intervention_rate=intervention,
                         system_cost_rate=cost / b.MEASUREMENT_S,
                         **{m: result.summary[m] for m in cmp.METRICS if m != "system_cost_rate"}))
    return rows


def matched_data(new):
    original = pd.read_csv(cmp.OUTPUT / "final/episode_summary.csv")
    extended = pd.read_csv(cmp.OUTPUT / "baseline_budget_check/episode_summary.csv")
    a2c = extended.query("scenario == 'combined' and algorithm == 'A2C' and horizon == 144")
    previous = original[original.algorithm.isin(METHODS)].assign(horizon=72)
    rr = original[original.algorithm == "RR"].assign(horizon=0)
    raw = pd.concat([new, previous, a2c[previous.columns]], ignore_index=True)
    if (raw.duplicated(KEYS).any() or raw.trace_hash.isna().any()
            or not np.isfinite(raw[list(cmp.METRICS)].to_numpy()).all()
            or not raw.groupby(["rate", "seed"]).trace_hash.nunique().eq(1).all()):
        raise ValueError("Unpaired or invalid episodes")
    expected = {(r, s, i, a, h) for r in cmp.benchmark.RATES for s in cmp.FINAL_TEST_SEEDS
                for a, h in [("PPO", 72), ("PPO-Gate", 72), ("PPO", 144), ("PPO-Gate", 144),
                             ("A2C", 144), ("RR", 0)] for i in (cmp.REPLICAS if h else [0])}
    if set(raw[KEYS].itertuples(index=False, name=None)) != expected:
        raise ValueError("Incomplete comparison grid")
    before = rr.set_index(KEYS).sort_index()
    now = new[new.algorithm == "RR"].set_index(KEYS).sort_index()
    pd.testing.assert_frame_equal(before[["trace_hash", *cmp.METRICS]],
                                  now[["trace_hash", *cmp.METRICS]], atol=1e-10, rtol=1e-10)
    raw["tail_event"] = (raw.p99_e2e >= 1) | (raw.max_queue_depth >= 50)
    return raw.sort_values(KEYS)


def paired(raw, pairs=PAIRS):
    rng = np.random.default_rng(212802)
    rows = []
    for rate, group in raw.groupby("rate"):
        ri = rng.integers(0, len(cmp.REPLICAS), (10000, len(cmp.REPLICAS)))
        si = rng.integers(0, len(cmp.FINAL_TEST_SEEDS), (10000, len(cmp.FINAL_TEST_SEEDS)))
        for a, h, b, k in pairs:
            for metric in cmp.METRICS:
                def matrix(name, horizon):
                    frame = group[(group.algorithm == name) & (group.horizon == horizon)]
                    return frame.pivot(index="replica", columns="seed", values=metric).to_numpy()
                # RR has one deterministic row per seed, shared by all training replicas.
                diff = matrix(a, h) - matrix(b, k)
                samples = diff[ri[:, :, None], si[:, None, :]].mean(axis=(1, 2))
                low, high = np.quantile(samples, [.025, .975])
                rows.append(dict(rate=rate, method=f"{a}-{h}", baseline=f"{b}-{k}" if k else b,
                                 metric=metric, difference=diff.mean(), lower95=low, upper95=high))
    return pd.DataFrame(rows)


def summarize(raw, output):
    raw.to_csv(output / "episode_summary.csv", index=False)
    for keys, name in [([], "performance"), (["replica"], "replica")]:
        grouped = raw.groupby(["rate", "algorithm", "horizon", *keys])
        table = grouped[[*cmp.METRICS, "intervention_rate"]].mean()
        table["worst_queue"] = grouped.max_queue_depth.max()
        table["tail_events"] = grouped.tail_event.sum()
        table["runs"] = grouped.size()
        table.to_csv(output / f"{name}_summary.csv")
    paired(raw).to_csv(output / "paired_summary.csv", index=False)


def plot_results(output):
    import matplotlib.pyplot as plt

    data = pd.read_csv(output / "performance_summary.csv")
    styles = [("PPO", 72, "#51789b", "o"), ("PPO", 144, "#174978", "o"),
              ("PPO-Gate", 72, "#c27843", "s"), ("PPO-Gate", 144, "#a34009", "s"),
              ("A2C", 144, "#087c60", "^")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    panels = [("slo_goodput", "SLO goodput (requests/s)", 1),
              ("violation_rate", "SLO violation rate (%)", 100),
              ("p99_e2e", "Mean episode P99 (ms)", 1000),
              ("max_queue_depth", "Mean peak queue depth (tasks)", 1)]
    for axis, (metric, title, scale) in zip(axes.flat, panels):
        for method, horizon, color, marker in styles:
            sub = data[(data.algorithm == method) & (data.horizon == horizon)].sort_values("rate")
            axis.plot(sub.rate, sub[metric] * scale, color=color, marker=marker, markersize=5,
                      linestyle="--" if horizon == 72 else "-", linewidth=1.5 if horizon == 72 else 2,
                      markerfacecolor="white" if horizon == 72 else color, label=f"{method}-{horizon}")
        axis.set_title(title, loc="left", fontsize=11)
        axis.set_xticks(cmp.benchmark.RATES)
        axis.grid(axis="y", alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
    for ax in axes[1]:
        ax.set_xlabel("Arrival rate (requests/s)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=5, frameon=False)
    fig.subplots_adjust(top=.86, left=.08, right=.98, bottom=.09, wspace=.20, hspace=.35)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"training_budget.{ext}", dpi=180)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for axis, (metric, title, scale) in zip(axes, (panels[0], panels[2])):
        for method, horizon, color, marker in [*styles[1::2], styles[-1], ("RR", 0, "#625e71", "X")]:
            sub = data[(data.algorithm == method) & (data.horizon == horizon)].sort_values("rate")
            axis.plot(sub.rate, sub[metric] * scale, color=color, marker=marker,
                      label=f"{method}-{horizon}" if horizon else method)
        axis.set_title(title, loc="left", fontsize=11)
        axis.set(xticks=cmp.benchmark.RATES, xlabel="Arrival rate (requests/s)")
        axis.grid(axis="y", alpha=.22)
        axis.spines[["top", "right"]].set_visible(False)
    axes[1].set_yscale("log")
    axes[1].set_yticks([150, 250, 500, 1000, 2000, 5000, 10000],
                       ["150", "250", "500", "1,000", "2,000", "5,000", "10,000"])
    axes[1].set_title("Mean episode P99 (ms, log scale)", loc="left", fontsize=11)
    fig.legend(*axes[0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.subplots_adjust(top=.80, left=.07, right=.98, bottom=.14, wspace=.25)
    for ext in ("png", "pdf"):
        fig.savefig(output / f"comparison.{ext}", dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    paths = checkpoints(args.output_dir)
    rows = []
    cells = args.output_dir / "test_cells"
    cells.mkdir(exist_ok=True)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs = [pool.submit(evaluate, rate, seed, paths) for rate in cmp.benchmark.RATES
                for seed in cmp.FINAL_TEST_SEEDS]
        for index, job in enumerate(as_completed(jobs), 1):
            cell = job.result()
            rows.extend(cell)
            path = cells / f"combined_{int(cell[0]['rate'])}_{cell[0]['seed']}.csv"
            pd.DataFrame(cell).to_csv(path, index=False)
            print(f"Combined {index}/{len(jobs)}", flush=True)
    summarize(matched_data(pd.DataFrame(rows)), args.output_dir)
    plot_results(args.output_dir)


if __name__ == "__main__":
    main()
