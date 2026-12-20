"""Replay historical queue failures and divert one implicated node for one second."""

from __future__ import annotations

import argparse
import hashlib
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from src.experiments import global_ppo_dynamic_response as original
from src.policies.queue_lyapunov_safety_filter import QueueLyapunovSafetyFilter, SafetyFilterConfig
from src.workload.trace import file_sha256


OUTPUT = Path("outputs/global_ppo_queue_failure_replay")
ARMS = {"suspect": ("combined_train", 3), "combined_1": ("combined_train", 1),
        "static_3": ("static_train", 3)}
EARLY_QUEUE = 12
FAILURE_QUEUE = 50
WINDOW_S = 1.0
LOOKBACK_S = 0.5


class RecordedPolicy:
    name = "ppo_queue_failure_replay"

    def __init__(self, model, seed, intervention):
        self.inner = original.GlobalBatchAwarePPOPolicy(
            original._CONFIG, model=model, sampling_seed=seed + 300000, horizon_s=original.DURATION)
        self.greedy = original._baseline_policy("batch_aware_greedy")
        self.gate = QueueLyapunovSafetyFilter(SafetyFilterConfig(mode="enforce", max_normalized_backlog=1.0))
        self.intervention = intervention

    def reset(self):
        self.inner.reset()
        self.greedy.reset()
        self.rows = []

    def select_node(self, task, sim):
        proposed = self.inner.select_node(task, sim)
        obs = self.inner.records.pop()
        time = obs["time"]
        executed = proposed
        if self.intervention is not None:
            start, target = self.intervention
            if start <= time < start + WINDOW_S and proposed == target:
                decision = self.gate.evaluate(task, sim, proposed, obs["probabilities"], self.greedy,
                                              decision_id=len(self.rows))
                executed = decision.executed_action
        nodes = obs["raw_nodes"]
        self.rows.append((time, task.task_type, proposed, executed, obs["probabilities"],
                          [n["waiting_queue_length"] for n in nodes],
                          [node.in_flight_count for node in sim.nodes],
                          [n["committed_backlog"] for n in nodes],
                          [n["slowdown_factor"] for n in nodes]))
        return executed


def simulate(scenario, seed, arrivals, network, compute, arm, intervention=None):
    policy = RecordedPolicy(original._MODELS[ARMS[arm]], seed, intervention)
    sim = original.SafeReorderGlobalSimulator(original._CONFIG, arrivals, policy, network, compute)
    result = sim.run(original.RATE, None, original.LAMBDA_REF_RR, scenario)
    return result, policy.rows, sim.tasks


def decision_digest(rows):
    digest = hashlib.sha256()
    for t, kind, proposed, executed, probs, *state in rows:
        digest.update(f"{t:.17g},{kind},{proposed},{executed}".encode())
        digest.update(np.asarray(probs, dtype=np.float32).tobytes())
        digest.update(np.asarray(state, dtype=np.float64).tobytes())
    return digest.hexdigest()


def count_between(times, start, end):
    return int(np.count_nonzero((times >= start) & (times < end)))


def summarize_interval(scenario, seed, arm, rows, tasks, start, end, label, nodes):
    times = np.array([r[0] for r in rows])
    selected = np.flatnonzero((times >= start) & (times < end))
    boundary = np.searchsorted(times, start)
    intervals = [rows[i] for i in selected]
    result = []
    for index, node in enumerate(nodes):
        routed = [t for t in tasks if t.assigned_node_id == node]
        arrivals = np.asarray([t.node_arrival_time for t in routed], dtype=float)
        finishes = np.asarray([t.finish_time for t in routed], dtype=float)
        by_type = {kind: [row for row in intervals if row[1] == kind] for kind in ("bert", "resnet")}
        result.append({"scenario": scenario, "seed": seed, "arm": arm, "interval": label, "node": node,
                       "start": start, "end": end, "requests": len(selected),
                       "probability": np.mean([r[4][index] for r in intervals]),
                       **{f"{kind}_probability": np.mean([r[4][index] for r in group]) if group else np.nan
                          for kind, group in by_type.items()},
                       "proposals": sum(r[2] == index for r in intervals),
                       "dispatches": sum(r[3] == index for r in intervals),
                       "delivered": count_between(arrivals, start, end),
                       "completed": count_between(finishes, start, end),
                       "queue_start": rows[boundary][5][index],
                       "queue_peak": max(r[5][index] for r in intervals),
                       "inflight_peak": max(r[6][index] for r in intervals),
                       "backlog_peak_s": max(r[7][index] for r in intervals),
                       "slowdown_max": max(r[8][index] for r in intervals)})
    return result


def replay_cell(job):
    scenario, seed = job
    arrivals = original.workload(seed, original.DURATION)
    network, compute, _ = original.build_scenario(original._CONFIG, scenario, seed + 200000, original.WINDOWS)
    trace_hash = original._trace_hash(arrivals, network, compute)
    replays = {arm: simulate(scenario, seed, arrivals, network, compute, arm) for arm in ARMS}
    rows = replays["suspect"][1]
    queue = np.asarray([row[5] for row in rows])
    nodes = [n["node_id"] for c in original._CONFIG["topology"]["centers"] for n in c["nodes"]]
    crossed = np.flatnonzero(queue.max(axis=1) >= FAILURE_QUEUE)
    detail, timeline, summaries = [], [], []
    event = {"scenario": scenario, "seed": seed, "trace_hash": trace_hash,
             "suspect_crossed_50": bool(len(crossed))}
    if len(crossed):
        failure = int(crossed[0])
        culprit = int(np.argmax(queue[failure]))
        # Begin at the start of the uninterrupted queue excursion above 12 before the first 50.
        last_under = np.flatnonzero(queue[:failure, culprit] < EARLY_QUEUE)
        onset = int(last_under[-1] + 1) if len(last_under) else 0
        t0, t50 = rows[onset][0], rows[failure][0]
        event.update(node=nodes[culprit], onset=t0, first_50=t50, queue_at_onset=int(queue[onset, culprit]))
        replays["gate_1s"] = simulate(scenario, seed, arrivals, network, compute, "suspect", (t0, culprit))
        gated = replays["gate_1s"][1]
        if (decision_digest(rows[:onset]) != decision_digest(gated[:onset])
                or rows[onset][:3] != gated[onset][:3]
                or not np.array_equal(rows[onset][4], gated[onset][4])
                or rows[onset][5:] != gated[onset][5:]):
            raise AssertionError("Gated replay diverged before the first intervention")
        event["prefix_sha256"] = decision_digest(gated[:onset])
        for arm, (_, decisions, tasks) in replays.items():
            intervals = [("before_onset", max(0.0, t0 - LOOKBACK_S), t0),
                         ("intervention_window", t0, t0 + WINDOW_S),
                         ("after_release", t0 + WINDOW_S, min(t0 + 3 * WINDOW_S, original.DURATION))]
            for label, start, end in intervals:
                if start < end:
                    detail.extend(summarize_interval(scenario, seed, arm, decisions, tasks, start, end, label, nodes))
            for row in decisions:
                time, _, proposed, executed, probs, waiting, inflight, backlog, slowdown = row
                if max(0, t0 - LOOKBACK_S) <= time < t0 + 3 * WINDOW_S:
                    timeline.append((scenario, seed, arm, nodes[culprit], time, probs[culprit],
                                     proposed == culprit, executed == culprit, waiting[culprit],
                                     inflight[culprit], backlog[culprit], slowdown[culprit], max(waiting)))
    for arm, (result, decisions, _) in replays.items():
        observed = np.asarray([r[5] for r in decisions])
        breach = np.flatnonzero(observed.max(axis=1) >= FAILURE_QUEUE)
        summaries.append({"scenario": scenario, "seed": seed, "arm": arm, "trace_hash": trace_hash,
                          **{metric: result.summary[metric] for metric in (*original.METRICS, "max_queue_depth")},
                          "first_sampled_50": decisions[int(breach[0])][0] if len(breach) else np.nan,
                          "interventions": sum(row[2] != row[3] for row in decisions)})
    return event, detail, timeline, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    manifest = pd.read_csv(original.OUTPUT / "cross_checkpoint_summary.csv").set_index(["train", "replica"])
    for group, replica in ARMS.values():
        if file_sha256(original.PATHS[group][replica]) != manifest.loc[(group, replica), "sha256"]:
            raise AssertionError("Checkpoint differs from original report")
    jobs = [(scenario, seed) for scenario in ("combined", "static") for seed in original.EVAL_SEEDS]
    events, details, timeline, summary = [], [], [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=original.initialize,
                             initargs=(args.config,)) as pool:
        for event, detail, decisions, rows in pool.map(replay_cell, jobs):
            events.append(event)
            details.extend(detail)
            timeline.extend(decisions)
            summary.extend(rows)
            print(f"replayed {event['scenario']}/{event['seed']}", flush=True)
    history = pd.read_csv(original.OUTPUT / "cross_runs.csv").query("phase == 'all'")
    runs = pd.DataFrame(summary)
    for arm, (group, replica) in ARMS.items():
        old = history[(history.train == group) & (history.replica == replica)]
        matched = runs[runs.arm == arm].merge(old, on=["scenario", "seed", "trace_hash"], validate="one_to_one")
        if len(matched) != len(jobs) or any(not np.allclose(matched[f"{m}_x"], matched[f"{m}_y"],
                     rtol=0, atol=1e-10) for m in (*original.METRICS, "max_queue_depth")):
            raise AssertionError("Bare replay differs from the historical reported result")
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    runs.to_csv(output / "run_summary.csv", index=False)
    pd.DataFrame(events).to_csv(output / "onset_summary.csv", index=False)
    pd.DataFrame(details).to_csv(output / "node_window_summary.csv", index=False)
    pd.DataFrame(timeline, columns=["scenario", "seed", "arm", "node", "time", "probability",
                                   "proposed", "executed", "waiting", "inflight", "backlog_s",
                                   "slowdown", "max_waiting"]).to_csv(output / "decision_trace.csv", index=False)


if __name__ == "__main__":
    main()
