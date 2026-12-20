"""Frozen-policy counterfactual credit and a matched first Actor update."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from src.config import load_config
from src.experiments import network_credit_diagnostic as pilot
from src.experiments.network_credit_training_control import evaluate
from src.workload.trace import file_sha256, generate_workload_trace


OUTPUT = Path("outputs/network_credit_matched_update")
SCENARIOS = ("static", "network", "combined")
STATE_SEEDS = (193101, 193102, 193103)
TEST_SEEDS = tuple(range(194101, 194111))
WINDOWS = ((0.8, 1.35), (2.3, 4.8))
LAGS = np.array([0.02, 0.10, 0.30, 0.60])
KL_TARGET = 0.0005
CONFIG = None
MODELS = {}


def model_path(scenario, replica):
    if scenario == "static":
        return Path("outputs/global_ppo_training_horizon_scan") / f"replica_{replica}_horizon_72.pt"
    return pilot.CHECKPOINT_DIR / f"{scenario}_replica_{replica}_horizon_72.pt"


def init_worker(config_path):
    global CONFIG
    torch.set_num_threads(1)
    CONFIG = pilot._diagnostic_config(load_config(config_path))


def get_model(scenario, replica):
    key = (scenario, replica)
    if key not in MODELS:
        MODELS[key] = pilot.GlobalBatchAwarePPOPolicy(CONFIG, checkpoint=model_path(*key)).model
    return MODELS[key]


def choose_states(run):
    for phase, (start, end) in enumerate(WINDOWS):
        rows = run.decisions[run.decisions.dispatch_time.between(start, end)]
        ordered = sorted(rows.itertuples(index=False), key=backlog)
        halves = np.array_split(np.arange(len(ordered)), 2)
        for stratum, half in enumerate(halves):
            rng = np.random.default_rng([run.seed, phase, stratum, 731])
            yield phase, stratum, ordered[int(rng.choice(half))]


def backlog(row):
    return sum(node["committed_backlog"] for node in json.loads(row.raw_nodes))


class BranchPolicy:
    def __init__(self, model, row, prefix, action, uniforms):
        self.model = model
        self.row = row
        self.prefix = prefix
        self.action = action
        self.uniforms = uniforms
        self.encoder = pilot.GlobalBatchAwareEncoder(CONFIG)

    def reset(self):
        self.index = 0
        self.previous = None
        self.cumulative = 0.0
        self.returns = []
        self.misses = []

    def select_node(self, task, sim):
        index = self.index
        self.index += 1
        holding, misses = sim.reward_totals()
        if index < len(self.prefix):
            return self.prefix[index]
        state = self.encoder.encode(sim, task, pilot.ROLLOUT_HORIZON)
        now = sim.env.now
        if index == len(self.prefix):
            digest = hashlib.sha256(task.task_id.encode() + state.node_features.tobytes()
                                    + state.critic_features.tobytes() + state.action_mask.tobytes()).hexdigest()
            if (digest != self.row.state_digest or now != self.row.dispatch_time
                    or holding != self.row.prefix_holding_cost or misses != self.row.prefix_deadline_misses
                    or not state.action_mask[self.action]):
                raise AssertionError("Counterfactual branch prefix diverged")
            self.previous = now, holding, misses
            return int(self.action)

        before, previous_holding, previous_misses = self.previous
        elapsed = now - self.row.dispatch_time
        rho = CONFIG["ppo"]["rho"]
        reward = CONFIG["reward"]
        cost = reward["alpha"] * (holding - previous_holding) + reward["beta"] * (misses - previous_misses)
        self.cumulative -= np.exp(-rho * (before - self.row.dispatch_time)) * cost
        self.previous = now, holding, misses
        while len(self.returns) < len(LAGS) and elapsed >= LAGS[len(self.returns)]:
            self.returns.append(self.cumulative)
        if len(self.returns) == len(LAGS):
            with torch.no_grad():
                value = self.model.value(torch.from_numpy(state.critic_features).unsqueeze(0)).item()
            self.returns.append(self.cumulative + np.exp(-rho * elapsed) * value)
            self.done.succeed()
            return int(self.action)
        with torch.no_grad():
            logits = self.model.logits(torch.from_numpy(state.node_features).unsqueeze(0))[0]
            logits.masked_fill_(~torch.from_numpy(state.action_mask), -torch.inf)
            probabilities = logits.softmax(0).numpy().astype(float)
        cdf = probabilities.cumsum()
        return int(np.searchsorted(cdf, self.uniforms[index - len(self.prefix) - 1] * cdf[-1], side="right"))


def replay(model, row, prefix, arrivals, network, compute, action, uniforms):
    policy = BranchPolicy(model, row, prefix, action, uniforms)
    simulator = pilot.SafeReorderGlobalSimulator(CONFIG, arrivals, policy, network, compute)
    policy.done = simulator.env.event()
    simulator.start()
    simulator.env.run(until=policy.done)
    return policy.returns


def probe(job):
    scenario, replica, seed, repeats = job
    model = get_model(scenario, replica)
    run = pilot.run_timeline(CONFIG, model, scenario, replica, seed)
    network, compute, _ = pilot.build_scenario(CONFIG, scenario, seed + 200000, pilot.WINDOWS)
    workload = run.simulator.workload
    task_map = {task.task_id: task for task in run.simulator.tasks}
    adv = torch.from_numpy(run.advantages.astype(np.float32))
    normalized = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    samples, branches = [], []
    calibration = []
    for calibration_row in run.transitions.iloc[::20].itertuples(index=False):
        calibration.append((json.loads(calibration_row.node_features), json.loads(calibration_row.action_mask)))
    for phase, stratum, row in choose_states(run):
        ordinal = row.decision_index
        prefix = run.decisions.chosen_node_index.iloc[:ordinal].tolist()
        valid = np.flatnonzero(json.loads(row.action_mask))
        probs = np.asarray(json.loads(row.probabilities))[valid]
        chosen = int(np.searchsorted(valid, row.chosen_node_index))
        branch_returns = np.empty((2, repeats, len(valid), len(LAGS) + 1))
        state_id = f"{scenario}-{replica}-{seed}-{ordinal}"
        for batch in range(2):
            for repeat in range(repeats):
                stream = np.random.SeedSequence([193333, SCENARIOS.index(scenario), replica, seed, ordinal, batch, repeat])
                arrival_stream, actor_stream = stream.spawn(2)
                future_seed = int(arrival_stream.generate_state(1, dtype=np.uint64)[0])
                future = generate_workload_trace(pilot.RATE, 0.8, CONFIG["workload"]["task_mix"],
                                                 CONFIG["workload"]["slo_s"], future_seed)
                arrivals = workload[:ordinal + 1] + [replace(task, task_id=f"future_{task.task_id}",
                       arrival_time=row.dispatch_time + task.arrival_time) for task in future]
                uniforms = np.random.default_rng(actor_stream).random(len(future))
                for k, action in enumerate(valid):
                    returns = replay(model, row, prefix, arrivals, network, compute, action, uniforms)
                    if batch == repeat == k == 0:
                        if returns != replay(model, row, prefix, arrivals, network, compute, action, uniforms):
                            raise AssertionError("Deterministic duplicate branch differs")
                    branch_returns[batch, repeat, k] = returns
                    branches.append((state_id, batch + 1, future_seed, int(action), *returns))
        # Use split A for the update and split B as its independent reference.
        centered = branch_returns[:, :, chosen] - np.einsum("brak,a->brk", branch_returns, probs)
        means = centered.mean(axis=1)
        se = centered.std(axis=1, ddof=1) / np.sqrt(repeats)
        task = task_map[row.task_id]
        data = {"state_id": state_id, "scenario": scenario, "replica": replica, "seed": seed,
                "phase": ("pre", "middle")[phase], "backlog_stratum": ("low", "high")[stratum],
                "backlog_s": backlog(row), "task_id": row.task_id, "task_type": row.task_type,
                "decision_index": ordinal, "dispatch_time": row.dispatch_time, "state_digest": row.state_digest,
                "action": row.chosen_node_index, "raw_gae": float(adv[ordinal]),
                "rollout_normalized_gae": float(normalized[ordinal]),
                "transit_ms": 1000 * (task.node_arrival_time - row.dispatch_time),
                "finish_ms": 1000 * (task.finish_time - row.dispatch_time)}
        for k, label in enumerate(RETURN_COLUMNS):
            for batch in range(2):
                data[f"{label}_credit_{batch+1}"] = float(means[batch, k])
                data[f"{label}_se_{batch+1}"] = float(se[batch, k])
        samples.append((data, json.loads(row.node_features), json.loads(row.action_mask)))
    return samples, calibration, branches


RETURN_COLUMNS = ["return_20ms", "return_100ms", "return_300ms", "return_600ms", "boot_600ms"]


def matched_update(model, features, masks, actions, advantages, kl_features, kl_masks):
    model = copy.deepcopy(model)
    actor = [*model.node_encoder.parameters(), *model.node_scorer.parameters()]
    old_parameters = parameters_to_vector(actor).detach().clone()
    with torch.no_grad():
        baseline = model.distribution(kl_features, kl_masks).probs
    advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
    loss = -(model.distribution(features, masks).log_prob(actions) * advantages).mean()
    gradient = -parameters_to_vector(torch.autograd.grad(loss, actor)).detach()
    norm = float(gradient.norm())
    if not np.isfinite(norm) or norm < 1e-12:
        raise ValueError("No finite Actor update direction")
    direction = gradient / norm

    def set_step(step):
        vector_to_parameters(old_parameters + step * direction, actor)
        new = model.distribution(kl_features, kl_masks).probs
        return float((baseline * (baseline.clamp_min(1e-30).log()
                                  - new.clamp_min(1e-30).log())).sum(-1).mean())

    with torch.no_grad():
        low, high = 0.0, 0.01
        while set_step(high) < KL_TARGET and high < 4:
            high *= 2
        if set_step(high) < KL_TARGET:
            raise ValueError("Unable to find targeted policy KL")
        for _ in range(22):
            middle = (low + high) / 2
            if set_step(middle) < KL_TARGET:
                low = middle
            else:
                high = middle
        realized_kl = set_step(high)
    return model, realized_kl, norm


def update_and_test(job):
    scenario, replica, samples, calibration, test_seeds = job
    frozen = get_model(scenario, replica)
    data, features, masks = zip(*samples)
    features, masks = torch.tensor(features, dtype=torch.float32), torch.tensor(masks, dtype=torch.bool)
    kl_features, kl_masks = zip(*calibration)
    kl_features = torch.tensor(kl_features, dtype=torch.float32)
    kl_masks = torch.tensor(kl_masks, dtype=torch.bool)
    actions = torch.tensor([row["action"] for row in data])
    rows, updates = [], []
    for method, key in (("frozen", None), ("gae", "raw_gae"), ("paired_credit", "boot_600ms_credit_1")):
        model, kl, norm = frozen, 0.0, 0.0
        if key is not None:
            advantage = torch.tensor([row[key] for row in data], dtype=torch.float32)
            model, kl, norm = matched_update(frozen, features, masks, actions, advantage, kl_features, kl_masks)
        tags = {"scenario": scenario, "replica": replica, "update": method}
        updates.append({**tags, "kl": kl, "gradient_norm": norm, "update_states": len(samples),
                        "kl_states": len(calibration)})
        rows.extend({**tags, **evaluation} for evaluation in evaluate(CONFIG, model, replica, test_seeds))
    return rows, updates


def interval(values):
    critical = {2: 12.7062, 3: 4.3027}.get(len(values), np.nan)
    half_width = critical * values.sem()
    return values.mean(), values.mean() - half_width, values.mean() + half_width


def summarize(output):
    states = pd.read_csv(output / "state_summary.csv")
    branches = pd.read_csv(output / "branches.csv")
    episodes = pd.read_csv(output / "test_episode_summary.csv")
    updates = pd.read_csv(output / "update_summary.csv")
    key = ["scenario", "replica", "test_scenario", "test_seed"]
    if (not states.state_id.is_unique or not set(branches.state_id) == set(states.state_id)
            or branches.duplicated(["state_id", "batch", "future_seed", "action"]).any()
            or not episodes.groupby(key).update.nunique().eq(3).all()
            or not np.allclose(updates.loc[updates["update"].ne("frozen"), "kl"], KL_TARGET, atol=1e-6)):
        raise AssertionError("Incomplete pairing or unmatched update size")
    by_state_batch = branches.groupby(["state_id", "batch"]).future_seed.nunique()
    repeats = int(by_state_batch.iloc[0])
    if (len(by_state_batch) != len(states) * 2 or not by_state_batch.eq(repeats).all()
            or branches.future_seed.nunique() != len(states) * 2 * repeats):
        raise AssertionError("Missing or reused future trajectories")
    threshold = {8: 2.364624, 16: 2.131450}.get(repeats)
    if threshold is None:
        raise ValueError("Summary supports 8 or 16 futures per batch")
    rows = []
    for label in RETURN_COLUMNS:
        a, b = (states[f"{label}_credit_{batch}"] for batch in (1, 2))
        se_a, se_b = (states[f"{label}_se_{batch}"] for batch in (1, 2))
        sign_a, sign_b = np.sign(a), np.sign(b)
        stable = sign_a.eq(sign_b) & a.abs().gt(0.05) & b.abs().gt(0.05)
        strict = stable & (a.abs() - threshold * se_a).gt(0.05) & (b.abs() - threshold * se_b).gt(0.05)
        reference = (b.abs() - threshold * se_b).gt(0.05)
        gae = np.sign(states.rollout_normalized_gae).eq(sign_b)
        for scenario, group in states.groupby("scenario"):
            i = group.index
            rows.append({"scenario": scenario, "window": label, "states": len(i),
                         "median_abs_paired_mean": float(((a + b) / 2).abs().loc[i].median()),
                         "split_mean_agreement": int(stable.loc[i].sum()),
                         "split_interval_agreement": int(strict.loc[i].sum()),
                         "gae_agrees_split_mean": int((stable & gae).loc[i].sum()),
                         "gae_agrees_split_interval": int((strict & gae).loc[i].sum()),
                         "independent_reference_states": int(reference.loc[i].sum()),
                         "gae_agrees_independent_reference": int((reference & gae).loc[i].sum()),
                         "batch_1_agrees_independent_reference": int((reference & sign_a.eq(sign_b)).loc[i].sum())})
        if label == RETURN_COLUMNS[-1]:
            states = states.assign(boot_split_mean_agreement=stable, boot_split_interval_agreement=strict,
                                   boot_gae_agrees=gae.where(stable))
    pd.DataFrame(rows).to_csv(output / "credit_summary.csv", index=False)
    states.to_csv(output / "credit_state_summary.csv", index=False)

    episode_metrics = ("system_cost_rate", "slo_goodput", "violation_rate", "p99_e2e")
    paired = episodes.pivot(index=key, columns="update", values=list(episode_metrics))
    effects = []
    for metric in episode_metrics:
        direction = 1 if metric == "slo_goodput" else -1
        for new, old in (("paired_credit", "gae"), ("paired_credit", "frozen"), ("gae", "frozen")):
            gain = direction * (paired[metric][new] - paired[metric][old])
            means = gain.groupby(level=key[:3]).mean().rename("gain").reset_index()
            effects.append(means.assign(metric=metric, contrast=f"{new}_vs_{old}"))
    replica = pd.concat(effects, ignore_index=True)
    replica.to_csv(output / "replica_effect_summary.csv", index=False)
    rows = []
    groups = ["scenario", "test_scenario", "metric", "contrast"]
    for labels, data in replica.groupby(groups):
        mean, lower, upper = interval(data.gain)
        rows.append({**dict(zip(groups, labels)), "mean": mean, "lower95": lower, "upper95": upper,
                     "positive_replicas": int(data.gain.gt(0).sum()), "replicas": len(data)})
    pd.DataFrame(rows).to_csv(output / "effect_summary.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--futures-per-batch", type=int, choices=(8, 16), default=8)
    parser.add_argument("--replicas", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--test-seeds", type=int, choices=range(1, 11), default=10)
    parser.add_argument("--summarize-only", action="store_true")
    args = parser.parse_args()
    output = args.output_dir
    if args.summarize_only:
        summarize(output)
        return
    output.mkdir(parents=True, exist_ok=True)
    jobs = [(s, r, seed, args.futures_per_batch) for s in SCENARIOS
            for r in range(1, args.replicas + 1) for seed in STATE_SEEDS]
    collected, eval_rows, metadata = {}, [], []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker, initargs=(args.config,)) as pool:
        runs = {pool.submit(probe, job): job for job in jobs}
        for done in as_completed(runs):
            key = runs[done][:3]
            collected[key] = done.result()
            print(f"replayed {key} ({len(collected)}/{len(jobs)})", flush=True)
        states = [state[0] for key in sorted(collected) for state in collected[key][0]]
        branches = [branch for key in sorted(collected) for branch in collected[key][2]]
        pd.DataFrame(states).to_csv(output / "state_summary.csv", index=False)
        pd.DataFrame(branches, columns=["state_id", "batch", "future_seed", "action", *RETURN_COLUMNS]
                     ).to_csv(output / "branches.csv", index=False)
        updates = []
        for scenario in SCENARIOS:
            for replica in range(1, args.replicas + 1):
                samples, calibration = [], []
                for seed in STATE_SEEDS:
                    s, c, _ = collected[(scenario, replica, seed)]
                    samples.extend(s)
                    calibration.extend(c)
                job = (scenario, replica, samples, calibration, TEST_SEEDS[:args.test_seeds])
                updates.append(pool.submit(update_and_test, job))
        for i, done in enumerate(as_completed(updates), start=1):
            rows, info = done.result()
            eval_rows.extend(rows)
            metadata.extend(info)
            print(f"evaluated {info[0]['scenario']}/{info[0]['replica']} ({i}/{len(updates)})", flush=True)
    design = ["scenario", "replica", "update"]
    pd.DataFrame(eval_rows).sort_values(design + ["test_scenario", "test_seed"]
                                      ).to_csv(output / "test_episode_summary.csv", index=False)
    pd.DataFrame(metadata).sort_values(design).to_csv(output / "update_summary.csv", index=False)
    checkpoint_rows = [{"scenario": s, "replica": r, "path": model_path(s, r).as_posix(),
                        "sha256": file_sha256(model_path(s, r))} for s, r in sorted({key[:2] for key in collected})]
    pd.DataFrame(checkpoint_rows).to_csv(output / "checkpoint_summary.csv", index=False)
    summarize(output)


if __name__ == "__main__":
    main()
