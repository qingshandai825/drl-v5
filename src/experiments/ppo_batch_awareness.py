"""Matched observation ablation with local reordering and no inference gate."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.experiments import global_ppo_joint_observation_ablation as ab
from src.experiments import ppo_gate_algorithm_comparison as cmp
from src.experiments import ppo_gate_extended_training as history


OUTPUT = Path("outputs/ppo_batch_awareness")
HORIZON = 144
SEEDS = tuple(range(213001, 213011))
VARIANTS = ("no_batch", "full")
MASK, GLOBAL_MASK = ab.variant_mask_indices()["no_batch"]


def check_mask(rollout):
    node = rollout.node_features
    width = node.shape[1] * node.shape[2]
    if (len(MASK) != 13 or GLOBAL_MASK or np.any(node[:, :, MASK])
            or not np.array_equal(node.reshape(len(node), width), rollout.critic_features[:, :width])):
        raise ValueError("Batch features reached the no_batch actor or critic")


def train_replica(replica, output):
    torch.set_num_threads(14)
    cfg = cmp.config_for("configs/base.yaml")
    seed = cmp.INITIALIZATION_SEEDS[replica]
    trainer = ab.MaskedGlobalBatchAwarePPOTrainer(cfg, "no_batch", seed)
    prior = pd.read_csv(history.OUTPUT / f"replica_{replica}_training_summary.csv").set_index("rollout")
    logs, files = [], []
    for index in range(1, HORIZON + 1):
        workload = cmp.TRAIN_SEED_START + index - 1
        rollout = trainer.collect("static", cmp.RATE, workload, workload + 100000)
        check_mask(rollout)
        metrics = trainer.update(rollout)
        trainer.total_steps += len(rollout.actions)
        reward = float(rollout.rewards.sum())
        if ((workload, trainer.total_steps) != (prior.loc[index, "workload_seed"], prior.loc[index, "total_steps"])
                or not np.isfinite([reward, *metrics.values()]).all()):
            raise ValueError(f"Unmatched or invalid update {replica}/{index}")
        logs.append(dict(replica=replica, rollout=index, workload_seed=workload,
                         total_steps=trainer.total_steps, reward=reward, **metrics))
        if index % 12 == 0:
            print(f"no_batch {replica} {index}/{HORIZON}, decisions={trainer.total_steps}", flush=True)
            pd.DataFrame(logs).to_csv(output / f"no_batch_{replica}_training_summary.csv", index=False)
        if index in history.HORIZONS:
            path = output / f"no_batch_replica_{replica}_{index}.pt"
            ab._atomic_torch_save(dict(model=trainer.model.state_dict(), ppo=trainer.params,
                                      replica=replica, initialization_seed=seed, horizon=index,
                                      variant="no_batch", steps=trainer.total_steps, threads=14,
                                      masked_features=sorted(ab.variant_masks()["no_batch"][0])), path)
            files.append(dict(variant="no_batch", replica=replica, horizon=index, steps=trainer.total_steps,
                              initialization_seed=seed, threads=14, path=path.as_posix(), sha256=cmp.file_sha256(path)))
    return files


def train(output):
    with ProcessPoolExecutor(max_workers=3) as pool:
        jobs = [pool.submit(train_replica, i, output) for i in cmp.REPLICAS]
        files = [row for job in jobs for row in job.result()]
    masked = pd.DataFrame(files)
    full = pd.read_csv(history.OUTPUT / "checkpoint_summary.csv").assign(variant="full")
    pd.concat([masked, full[masked.columns]], ignore_index=True).to_csv(
        output / "checkpoint_summary.csv", index=False)


METRICS = (*cmp.METRICS, "tasks_processed_in_batch_ratio", "bypassed_task_count")


def checkpoints(manifest, variant):
    saved = manifest[(manifest.variant == variant) & (manifest.horizon == HORIZON)]
    if sorted(saved.replica) != list(cmp.REPLICAS):
        raise ValueError("Missing or duplicate PPO checkpoint")
    params = cmp.config_for("configs/base.yaml")["ppo"]
    paths = {}
    for row in saved.itertuples():
        payload = torch.load(row.path, weights_only=True, map_location="cpu")
        if (cmp.file_sha256(row.path) != row.sha256 or payload["ppo"] != params
                or payload.get("variant", "full") != variant
                or payload.get("masked_features", []) != sorted(ab.variant_masks()[variant][0])
                or (payload["replica"], payload["horizon"], payload["initialization_seed"],
                    payload["steps"], payload["threads"]) != (
                    row.replica, HORIZON, cmp.INITIALIZATION_SEEDS[row.replica], row.steps, 14)):
            raise ValueError(f"Incompatible checkpoint {row.path}")
        paths[variant, row.replica] = row.path
    return paths


def run_cell(rate, seed, paths):
    torch.set_num_threads(1)
    b = cmp.benchmark
    cfg = b._resolved_config(cmp.config_for("configs/base.yaml"))
    workload = cmp.generate_workload_trace(rate, b.DURATION, cfg["workload"]["task_mix"],
                                           cfg["workload"]["slo_s"], seed)
    network, compute, _ = cmp.build_scenario(cfg, b.SCENARIO, seed + 200000, b.WINDOWS)
    trace_hash = b._trace_hash(workload, network, compute)
    count = sum(b.WARMUP_S <= task.arrival_time < b.DURATION for task in workload)
    rows = []
    for (variant, replica), path in paths.items():
        # Direct PPO actions, without a backlog gate or any fallback policy.
        policy = ab.MaskedGlobalBatchAwarePPOPolicy(
            cfg, variant=variant, checkpoint=path, deterministic=False,
            sampling_seed=seed + 300000, horizon_s=b.DURATION)
        sim = cmp.SafeReorderGlobalSimulator(cfg, workload, policy, network, compute)
        result = sim.run(rate, None, b.LAMBDA_REF_RR, b.SCENARIO)
        if (sim.active_tasks or len(result.tasks) != count or len(policy.records) != len(workload)
                or not result.tasks.batch_size.isin([1, 4]).all()):
            raise ValueError(f"Invalid episode {variant}/{replica}/{rate}/{seed}")
        reward = cfg["reward"]
        cost = reward["alpha"] * result.holding_cost + reward["beta"] * result.deadline_misses
        rows.append(dict(variant=variant, replica=replica, rate=rate, seed=seed, horizon=HORIZON,
                         trace_hash=trace_hash, measured_tasks=count, max_batch_size=sim.max_batch_size,
                         local_mode=result.summary["queue_control_mode"], gate=False,
                         system_cost_rate=cost / b.MEASUREMENT_S,
                         **{k: result.summary[k] for k in METRICS if k != "system_cost_rate"}))
        del sim, result, policy
    return rows


def run_group(paths, workers):
    jobs = [(rate, seed) for seed in SEEDS for rate in cmp.benchmark.RATES]
    rows = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        pending = [pool.submit(run_cell, rate, seed, paths) for rate, seed in jobs]
        for i, job in enumerate(as_completed(pending), 1):
            rows.extend(job.result())
            print(f"Test {i}/{len(jobs)}, episodes={len(rows)}", flush=True)
    return pd.DataFrame(rows)


def validate(raw):
    keys = ["rate", "seed", "replica", "variant"]
    grid = pd.MultiIndex.from_product([cmp.benchmark.RATES, SEEDS, cmp.REPLICAS, VARIANTS])
    if len(raw) != len(grid) or not grid.isin(pd.MultiIndex.from_frame(raw[keys])).all():
        raise ValueError("Unexpected observation ablation grid")
    traces = raw.groupby(["rate", "seed"])[["trace_hash", "measured_tasks"]]
    if (raw.isna().any().any() or not traces.nunique().eq(1).all().all()
            or not np.isfinite(raw[list(METRICS)].to_numpy()).all()):
        raise ValueError("Incomplete or unpaired episodes")
    if (not raw.horizon.eq(HORIZON).all() or raw.gate.any() or not raw.max_batch_size.eq(4).all()
            or not raw.local_mode.eq("batch_reorder").all()):
        raise ValueError("Training budget, local execution or gate mismatch")


def paired(raw):
    """Resample the two independent axes, keeping both methods paired in each cell."""
    validate(raw)
    indexed = raw.set_index(["variant", "rate", "replica", "seed"])[list(METRICS)]
    delta = indexed.loc["full"].sort_index() - indexed.loc["no_batch"].sort_index()
    return bootstrap_differences(delta)


def bootstrap_differences(delta):
    """Paired differences indexed by rate, replica and seed on the shared test grid."""
    rng = np.random.default_rng(213800)
    n, m = len(cmp.REPLICAS), len(SEEDS)
    ri = rng.integers(0, n, (10000, n))
    si = rng.integers(0, m, (10000, m))
    rows = []
    for rate, block in delta.groupby(level="rate"):
        for metric in delta.columns:
            matrix = block[metric].unstack("seed").to_numpy()
            samples = matrix[ri[:, :, None], si[:, None, :]].mean(axis=(1, 2))
            low, high = np.quantile(samples, [.025, .975])
            rows.append(dict(rate=rate, metric=metric, difference=matrix.mean(),
                             lower95=low, upper95=high, positive_pairs=int((matrix > 0).sum()),
                             negative_pairs=int((matrix < 0).sum()), pairs=matrix.size))
    return pd.DataFrame(rows)


def summarize(raw, output):
    raw = raw.sort_values(["rate", "seed", "replica", "variant"]).copy()
    differences = paired(raw)
    raw["tail_event"] = (raw.p99_e2e >= 1) | (raw.max_queue_depth >= 50)
    raw.to_csv(output / "episode_summary.csv", index=False)
    differences.to_csv(output / "paired_summary.csv", index=False)
    # Post-hoc influence check only. Keep all episodes in the primary estimates.
    tail_pair = raw.groupby(["rate", "replica", "seed"]).tail_event.transform("any")
    retained = raw[~tail_pair].groupby(["rate", "variant"])
    sensitivity = retained[list(METRICS)].mean()
    sensitivity["retained_pairs"] = retained.size()
    sensitivity.to_csv(output / "excluding_tail_pairs_summary.csv")
    for extra, filename in [([], "performance"), (["replica"], "replica")]:
        grouped = raw.groupby(["rate", "variant", *extra])
        table = grouped[list(METRICS)].mean()
        table["worst_queue"] = grouped.max_queue_depth.max()
        table["tail_events"] = grouped.tail_event.sum()
        table["runs"] = grouped.size()
        table.to_csv(output / f"{filename}_summary.csv")
    plot_results(output)


def plot_results(output):
    styles = [("no_batch", "PPO, compute + network", "#2166a5", "o"),
              ("full", "PPO, compute + network + batch", "#c64d18", "D")]
    plot_comparison(output, "variant", styles, "PPO with batch features minus PPO without them")


def plot_comparison(output, group_column, styles, description):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    means = pd.read_csv(output / "performance_summary.csv")
    diffs = pd.read_csv(output / "paired_summary.csv")
    panels = [("slo_goodput", "SLO goodput", "requests/s", 1),
              ("p99_e2e", "Mean episode P99", "ms", 1000),
              ("tasks_processed_in_batch_ratio", "Tasks in batches of four", "%", 100)]
    fig, axes = plt.subplots(2, 3, figsize=(11.6, 6.1), sharex=True,
                             gridspec_kw={"height_ratios": [1.4, 1]})
    for (top, bottom), (metric, title, unit, scale) in zip(axes.T, panels):
        for variant, label, color, marker in styles:
            group = means[means[group_column] == variant].sort_values("rate")
            top.plot(group.rate, group[metric] * scale, color=color, marker=marker,
                     markerfacecolor="white" if variant == styles[0][0] else color,
                     markersize=6, markeredgewidth=1.5, linewidth=1.8, label=label)
        top.set_title(f"{title} ({unit})", fontsize=12, pad=10)
        data = diffs[diffs.metric == metric].sort_values("rate")
        bottom.axhline(0, linestyle="--", color="#6f7884", linewidth=1)
        bottom.vlines(data.rate, data.lower95 * scale, data.upper95 * scale, color="#32465c", lw=1.8)
        for col in ["lower95", "upper95"]:
            bottom.plot(data.rate, data[col] * scale, "_", color="#32465c", markersize=10)
        bottom.plot(data.rate, data.difference * scale, "o", color="#32465c")
        bottom.set_title("Difference (" + ("percentage points" if scale == 100 else unit) + ")", fontsize=10)
        bottom.set_xlabel("Arrival rate (requests/s)")
        bottom.margins(y=0.14)
        for ax in [top, bottom]:
            ax.set_xticks(cmp.benchmark.RATES)
            ax.set_xlim(233, 307)
            ax.yaxis.set_major_locator(MaxNLocator(5))
            ax.grid(axis="y", color="#e0e5ec", lw=0.7)
            ax.set_axisbelow(True)
            ax.spines[["top", "right"]].set_visible(False)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), ncol=2, loc="upper center",
               frameon=False, fontsize=11)
    fig.subplots_adjust(left=.065, right=.98, top=.86, bottom=.16, wspace=.28, hspace=.35)
    fig.text(.5, .035, f"Differences show {description}. "
             "Bars show paired 95% bootstrap intervals.", ha="center", fontsize=10)
    for suffix in ("png", "pdf"):
        fig.savefig(output / f"comparison.{suffix}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def evaluate(output, workers):
    manifest = pd.read_csv(output / "checkpoint_summary.csv")
    if manifest[manifest.horizon == HORIZON].steps.nunique() != 1:
        raise ValueError("Unmatched training steps")
    paths = {key: path for v in VARIANTS for key, path in checkpoints(manifest, v).items()}
    summarize(run_group(paths, workers), output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--train-only", action="store_true")
    modes.add_argument("--test-only", action="store_true")
    modes.add_argument("--summarize-only", action="store_true",
                       help="Regenerate tables and figures from the saved episode CSV without weights.")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    args.output_dir.mkdir(exist_ok=True, parents=True)
    if args.summarize_only:
        summarize(pd.read_csv(args.output_dir / "episode_summary.csv", float_precision="round_trip"),
                  args.output_dir)
        return
    if not args.test_only:
        train(args.output_dir)
    if not args.train_only:
        evaluate(args.output_dir, args.workers)


if __name__ == "__main__":
    main()
