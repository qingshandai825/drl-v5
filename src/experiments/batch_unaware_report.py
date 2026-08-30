from __future__ import annotations

from pathlib import Path

import pandas as pd


def enrich_diagnosis(output_dir: str | Path =
                     "outputs/batch_unaware_baseline_diagnosis") -> None:
    output = Path(output_dir)
    runs = pd.read_csv(output / "runs.csv")
    summary = pd.read_csv(output / "summary.csv")
    task_types = pd.read_csv(output / "task_type_runs.csv")
    nodes = pd.read_csv(output / "node_batch_runs.csv")
    original = (output / "diagnosis.md").read_text(encoding="utf-8")

    overall = summary.groupby("policy").tasks_processed_in_batch_ratio_mean.mean()
    trends = []
    for (scenario, policy), group in summary.groupby(["scenario", "policy"]):
        indexed = group.set_index("load_ratio").tasks_processed_in_batch_ratio_mean
        trends.append(float(indexed.loc[1.0] - indexed.loc[0.6]))
    resnet = task_types[task_types.task_type == "resnet"]
    bert = task_types[task_types.task_type == "bert"]
    resnet_ratio = float(resnet.batched_tasks.sum() / resnet.completed_tasks.sum())
    bert_ratio = float(bert.batched_tasks.sum() / bert.completed_tasks.sum())
    rr_combined = summary[(summary.policy == "rr") &
                          (summary.scenario == "combined")].set_index("load_ratio")
    rr_nodes = nodes[(nodes.policy == "rr") & (nodes.scenario == "combined") &
                     (nodes.load_ratio == 1.0)].groupby("node_id").batch4_count.mean()
    active_rr_nodes = ", ".join(
        f"{node}={count:.1f}" for node, count in rr_nodes[rr_nodes > 0].items())
    combined_one = summary[(summary.scenario == "combined") &
                           (summary.load_ratio == 1.0)].set_index("policy")
    all_drained = bool(runs.drained.astype(bool).all())
    all_realized = bool((runs.loc[
        runs.possible_batch4_opportunities > 0,
        "batch_opportunity_realization_rate"] == 1.0).all())

    direct = f"""
## Direct answers A-G

**A. Natural Batch-4 ratios.** Averaged over the six scenario-load cells, completed
task Batch-4 ratios are: Uniform Random **{overall['uniform_random']:.2%}**, RR
**{overall['rr']:.2%}**, Greedy **{overall['greedy']:.3%}**, and Least Queue
**{overall['least_queue']:.3%}**. Every non-empty FIFO-prefix opportunity was realized:
**{all_realized}**.

**B. Load effect.** The 1.0-minus-0.6 Batch-ratio change is positive in
**{sum(value > 0 for value in trends)}/{len(trends)}** scenario-policy pairs. Natural
batching therefore increases with load in every tested pair, although the absolute
increase for Least Queue and Greedy remains tiny.

**C. Policy effect.** The difference is material: Uniform Random creates by far the
most natural clustering, RR creates a smaller amount once queues build, and the two
load-spreading heuristics stay close to zero. Thus unchanged routing behavior alone
strongly changes Batch opportunity frequency.

**D. Dispersive heuristics.** Yes. Least Queue and Greedy spread arrivals sufficiently
well that their overall task Batch ratios are only **{overall['least_queue']:.3%}** and
**{overall['greedy']:.3%}**, versus **{overall['rr']:.2%}** for RR and
**{overall['uniform_random']:.2%}** for Random.

**E. RR pattern.** RR is exactly zero at static 0.6/0.8, then reaches
**{float(summary[(summary.policy == 'rr') & (summary.scenario == 'static') & (summary.load_ratio == 1.0)].tasks_processed_in_batch_ratio_mean.iloc[0]):.2%}**
at static 1.0. In Combined it rises from **{rr_combined.loc[0.6].tasks_processed_in_batch_ratio_mean:.2%}**
to **{rr_combined.loc[0.8].tasks_processed_in_batch_ratio_mean:.2%}** and
**{rr_combined.loc[1.0].tasks_processed_in_batch_ratio_mean:.2%}**. At Combined 1.0,
observed mean Batch-4 counts occur on the slower T4 nodes ({active_rr_nodes}); the fixed
cycle is not itself a four-task same-type pattern, but accumulated FIFO queues create
opportunities under load.

**F. Task mix effect.** Pooling all policies/scenarios/loads, ResNet's empirical task
Batch ratio is **{resnet_ratio:.2%}**, versus **{bert_ratio:.2%}** for BERT. The 60%
ResNet frequency produces clearly more four-item same-type prefixes than the 40% BERT
class; the detailed per-policy ratios remain in `task_type_summary.csv`.

**G. Backend sanity.** All **{len(runs)}** runs drained completely: **{all_drained}**.
At Combined 1.0, violation rates are RR
**{combined_one.loc['rr'].violation_rate_mean:.2%}**, Least Queue
**{combined_one.loc['least_queue'].violation_rate_mean:.2%}**, Greedy
**{combined_one.loc['greedy'].violation_rate_mean:.2%}**, and Uniform Random
**{combined_one.loc['uniform_random'].violation_rate_mean:.2%}**. Throughput remains
**{combined_one.throughput_mean.min():.2f}–{combined_one.throughput_mean.max():.2f}
tasks/s** across these policies, while latency/queueing ranks consistently with their
routing behavior. The Batch backend therefore behaves coherently; these figures are
not a PPO performance claim.
"""
    marker = "# Batch-unaware Opportunistic Batching Diagnosis\n"
    if not original.startswith(marker):
        raise ValueError("Unexpected diagnosis format")
    (output / "diagnosis.md").write_text(
        marker + direct + original[len(marker):], encoding="utf-8")


if __name__ == "__main__":
    enrich_diagnosis()
