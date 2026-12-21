"""Train matched FIFO baselines and compare complete scheduling systems."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.experiments import ppo_gate_algorithm_comparison as cmp
from src.experiments import ppo_gate_baseline_budget_check as budget
from src.experiments import ppo_gate_extended_evaluation as extended
from src.rl.global_batch_aware_ppo_trainer import FifoGlobalSimulator


OUTPUT = cmp.OUTPUT / "fifo_baselines"
CONFIG = "configs/base.yaml"
HORIZON = 144
OUR_METHOD = "PPO-Gate"
LOCAL_METRICS = ("fifo_batch_count", "reorder_batch_count", "bypassed_task_count",
                 "tasks_processed_in_batch_ratio", "batchB_count", "drain_time")


def train(output):
    with ProcessPoolExecutor(max_workers=6) as pool:
        jobs = [pool.submit(budget.train_baseline, CONFIG, output, name, replica, FifoGlobalSimulator)
                for name in budget.VARIANTS for replica in cmp.REPLICAS]
        rows = [row for done in as_completed(jobs) for row in done.result()]
    manifest = pd.DataFrame(rows).drop(columns="historical_match")
    manifest["local_mode"] = "fifo"
    manifest["initialization_seed"] = manifest.replica.map(cmp.INITIALIZATION_SEEDS)
    manifest.sort_values(["algorithm", "replica", "horizon"]).to_csv(
        output / "checkpoint_summary.csv", index=False)


def run_cell(rate, seed, paths):
    torch.set_num_threads(1)
    b = cmp.benchmark
    cfg = b._resolved_config(cmp.config_for(CONFIG))
    workload = cmp.generate_workload_trace(rate, b.DURATION, cfg["workload"]["task_mix"],
                                           cfg["workload"]["slo_s"], seed)
    network, compute, _ = cmp.build_scenario(cfg, b.SCENARIO, seed + 200000, b.WINDOWS)
    trace_hash = b._trace_hash(workload, network, compute)
    count = sum(b.WARMUP_S <= task.arrival_time < b.DURATION for task in workload)
    rows = []
    for (name, replica), path in paths.items():
        if name == OUR_METHOD:
            policy = b._ppo_policy(cfg, path, "enforce", seed)
        elif name == "RR":
            policy = cmp.RoundRobinPolicy()
        else:
            payload = torch.load(path, map_location="cpu", weights_only=True)
            if (payload["algorithm"], payload["replica"], payload["variant"], payload["rollout"],
                    payload["simulator"]) != (name, replica, budget.VARIANTS[name], HORIZON,
                                              FifoGlobalSimulator.__name__):
                raise ValueError(f"Unexpected baseline checkpoint {path}")
            if name == "DQN":
                model = cmp.q_model(cfg, payload["variant"])
                model.load_state_dict(payload["model"])
                policy = cmp.DQNPolicy(cfg, model.eval(), b.DURATION)
            else:
                policy = cmp.GlobalBatchAwarePPOPolicy(cfg, checkpoint=path, horizon_s=b.DURATION,
                                                      sampling_seed=seed + 300000)
        simulator = cmp.SafeReorderGlobalSimulator if name == OUR_METHOD else FifoGlobalSimulator
        sim = simulator(cfg, workload, policy, network, compute)
        result = sim.run(rate, None, b.LAMBDA_REF_RR, b.SCENARIO)
        if (sim.active_tasks or len(result.tasks) != count or sim.max_batch_size != 4
                or not result.tasks.batch_size.isin([1, 4]).all()):
            raise ValueError(f"Incorrect measurements or batch size for {name}/{rate}/{seed}")
        intervention = 0.0
        if name == OUR_METHOD:
            intervention = np.mean([d["intervened"] for d in policy.decision_log
                                    if d["measurement_eligible"]])
        reward = cfg["reward"]
        cost = reward["alpha"] * result.holding_cost + reward["beta"] * result.deadline_misses
        rows.append(dict(rate=rate, seed=seed, trace_hash=trace_hash, algorithm=name, replica=replica,
                         horizon=HORIZON if replica else 0, local_mode=result.summary["queue_control_mode"],
                         gate=name == OUR_METHOD, intervention_rate=intervention, max_batch_size=sim.max_batch_size,
                         measured_tasks=count, system_cost_rate=cost / b.MEASUREMENT_S,
                         **{m: result.summary[m] for m in (*cmp.METRICS, *LOCAL_METRICS)
                            if m != "system_cost_rate"}))
        del result, sim, policy
    return rows


def run_group(output, workers, paths, tag):
    cells = output / "test_cells"
    cells.mkdir(exist_ok=True)
    jobs = [(rate, seed) for rate in cmp.benchmark.RATES for seed in cmp.FINAL_TEST_SEEDS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(run_cell, rate, seed, paths) for rate, seed in jobs]
        for i, job in enumerate(as_completed(pending), 1):
            cell = job.result()
            rows.extend(cell)
            path = cells / f"{tag}_{int(cell[0]['rate'])}_{cell[0]['seed']}.csv"
            pd.DataFrame(cell).to_csv(path, index=False)
            print(f"{tag} {i}/{len(jobs)}", flush=True)
    frame = pd.DataFrame(rows).sort_values(extended.KEYS)
    frame.to_csv(cells / f"{tag}.csv", index=False)
    return frame


def reference_group(output, workers):
    paths = {("RR", 0): None}
    paths.update({(OUR_METHOD, i): path for i, path in extended.checkpoints(extended.OUTPUT).items()})
    return run_group(output, workers, paths, "reference")


def baseline_paths(output):
    saved = pd.read_csv(output / "checkpoint_summary.csv")
    saved = saved[saved.horizon == HORIZON]
    expected = {(a, i) for a in budget.VARIANTS for i in cmp.REPLICAS}
    paths = {(r.algorithm, r.replica): Path(r.path) for r in saved.itertuples()}
    if len(saved) != len(expected) or set(paths) != expected:
        raise ValueError("Missing or duplicate FIFO checkpoints")
    ppo = pd.read_csv(extended.OUTPUT / "checkpoint_summary.csv")
    steps = ppo[ppo.horizon == HORIZON].set_index("replica").steps
    for row in saved.itertuples():
        if (row.local_mode != "fifo" or row.steps != steps[row.replica]
                or row.initialization_seed != cmp.INITIALIZATION_SEEDS[row.replica]
                or cmp.file_sha256(row.path) != row.sha256):
            raise ValueError(f"Budget, seed, mode or checksum mismatch for {row.path}")
    return paths


def validate(raw):
    expected = {(rate, seed, i, a, HORIZON if i else 0)
                for rate in cmp.benchmark.RATES for seed in cmp.FINAL_TEST_SEEDS
                for a in ("RR", *budget.VARIANTS, OUR_METHOD)
                for i in ([0] if a == "RR" else cmp.REPLICAS)}
    if (len(raw) != len(expected)
            or set(raw[extended.KEYS].itertuples(index=False, name=None)) != expected):
        raise ValueError("Unexpected test grid")
    trace = raw.groupby(["rate", "seed"])[["trace_hash", "measured_tasks"]]
    if (raw.isna().any().any() or not trace.nunique().eq(1).all().all()
            or not np.isfinite(raw.select_dtypes("number").to_numpy()).all()):
        raise ValueError("Incomplete or unpaired episodes")
    ours = raw.algorithm.eq(OUR_METHOD)
    fifo = raw.loc[~ours]
    if (not raw.max_batch_size.eq(4).all() or not raw.gate.eq(ours).all()
            or not raw[ours].local_mode.eq("batch_reorder").all()
            or not fifo.local_mode.eq("fifo").all()
            or not fifo[["reorder_batch_count", "bypassed_task_count", "intervention_rate"]].eq(0).all().all()):
        raise ValueError("Local execution or gate mismatch")
    prior = pd.read_csv(extended.OUTPUT / "episode_summary.csv")
    prior = prior[prior.algorithm.eq(OUR_METHOD) & prior.horizon.eq(HORIZON)]
    cols = ["trace_hash", "intervention_rate", *cmp.METRICS]
    pd.testing.assert_frame_equal(raw[ours].set_index(extended.KEYS)[cols].sort_index(),
                                  prior.set_index(extended.KEYS)[cols].sort_index(),
                                  rtol=1e-10, atol=1e-10)


def summarize(raw, output):
    validate(raw)
    raw = raw.sort_values(extended.KEYS).copy()
    raw["tail_event"] = (raw.p99_e2e >= 1) | (raw.max_queue_depth >= 50)
    raw.to_csv(output / "episode_summary.csv", index=False)
    for extra, filename in [([], "performance"), (["replica"], "replica")]:
        grouped = raw.groupby(["rate", "algorithm", "local_mode", "gate", "horizon", *extra])
        table = grouped[[*cmp.METRICS, *LOCAL_METRICS, "intervention_rate"]].mean()
        table["worst_queue"] = grouped.max_queue_depth.max()
        table["tail_events"] = grouped.tail_event.sum()
        table["runs"] = grouped.size()
        table.to_csv(output / f"{filename}_summary.csv")
    pairs = [(OUR_METHOD, HORIZON, a, HORIZON if a != "RR" else 0) for a in ("RR", *budget.VARIANTS)]
    extended.paired(raw, pairs).to_csv(output / "paired_summary.csv", index=False)
    # Compare matched full training + evaluation protocols with the previous local rule.
    old = pd.read_csv(budget.OUTPUT / "episode_summary.csv")
    old = old[(old.scenario == "combined") & (old.horizon == HORIZON)]
    rr = pd.read_csv(extended.OUTPUT / "episode_summary.csv").query("algorithm == 'RR'")
    before = pd.concat([old, rr]).set_index(extended.KEYS).sort_index()
    after = raw[raw.local_mode.eq("fifo")].set_index(extended.KEYS).sort_index()
    if not before.trace_hash.equals(after.trace_hash):
        raise ValueError("Prior comparison has different workload traces")
    # Use a single row of replica indices for RR, which has no training seed.
    diff = after[list(cmp.METRICS)] - before[list(cmp.METRICS)]
    rng = np.random.default_rng(212803)
    comparisons = []
    for (rate, name), block in diff.groupby(level=["rate", "algorithm"]):
        n = block.index.get_level_values("replica").nunique()
        m = block.index.get_level_values("seed").nunique()
        ri = rng.integers(0, n, (10000, n))
        si = rng.integers(0, m, (10000, m))
        for metric in cmp.METRICS:
            matrix = block[metric].unstack("seed").to_numpy()
            low, high = np.quantile(matrix[ri[:, :, None], si[:, None, :]].mean(axis=(1, 2)), [.025, .975])
            comparisons.append(dict(rate=rate, algorithm=name, metric=metric,
                                    difference=matrix.mean(), lower95=low, upper95=high))
    pd.DataFrame(comparisons).to_csv(output / "fifo_minus_reorder_summary.csv", index=False)
    plot_results(output)


def plot_results(output):
    import matplotlib.pyplot as plt

    data = pd.read_csv(output / "performance_summary.csv")
    styles = [("RR", "RR + FIFO", "#67657a", "^"),
              ("DQN", "DQN (32-step) + FIFO", "#b85410", "D"),
              ("A2C", "A2C + FIFO", "#128063", "s"),
              (OUR_METHOD, "PPO-Gate + Reorder", "#1656ad", "o")]
    panels = [("slo_goodput", 1, "SLO goodput (requests/s)"),
              ("violation_rate", 100, "SLO violation rate (%)"),
              ("p99_e2e", 1000, "Mean episode P99 (ms, log scale)"),
              ("max_queue_depth", 1, "Mean peak queue depth (tasks, log scale)")]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7))
    for ax, (metric, scale, title) in zip(axes.flat, panels):
        for name, label, color, marker in styles:
            sub = data[data.algorithm.eq(name)].sort_values("rate")
            ax.plot(sub.rate, sub[metric] * scale, label=label, color=color, marker=marker,
                    linewidth=2, linestyle="--" if name == "RR" else "-")
        if metric in ("p99_e2e", "max_queue_depth"):
            ax.set_yscale("log")
            ticks = ([150, 300, 600, 1500, 4000, 10000, 25000, 60000]
                     if metric == "p99_e2e" else [6, 10, 20, 50, 100, 250, 500, 1000, 2000])
            ax.set_yticks(ticks)
            ax.yaxis.set_major_formatter("{x:,.0f}")
            ax.minorticks_off()
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_xticks(cmp.benchmark.RATES)
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(axis="y", alpha=.2)
    for ax in axes[1]:
        ax.set_xlabel("Arrival rate (requests/s)")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=4, frameon=False)
    fig.subplots_adjust(top=.86, left=.10, right=.98, bottom=.09, wspace=.24, hspace=.35)
    for fmt in ("png", "pdf"):
        fig.savefig(output / f"comparison.{fmt}", dpi=155)
    plt.close(fig)


def evaluate(output, workers, reuse_reference):
    paths = baseline_paths(output)
    reference = (pd.read_csv(output / "test_cells/reference.csv") if reuse_reference
                 else reference_group(output, workers))
    learned = run_group(output, workers, paths, "learned")
    summarize(pd.concat([reference, learned], ignore_index=True), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train-only", action="store_true")
    modes.add_argument("--test-only", action="store_true")
    modes.add_argument("--reference-only", action="store_true")
    parser.add_argument("--reuse-reference", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if args.reference_only:
        reference_group(args.output_dir, args.workers)
        return
    if not args.test_only:
        train(args.output_dir)
    if not args.train_only:
        evaluate(args.output_dir, args.workers, args.reuse_reference)


if __name__ == "__main__":
    main()
