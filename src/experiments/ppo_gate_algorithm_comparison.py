"""Matched Static-260 training and Combined multi-load algorithm comparison."""

from __future__ import annotations

import argparse
import copy
import json
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import clone_config, load_config
from src.experiments import global_ppo_final_combined_load_benchmark as benchmark
from src.experiments.global_ppo_dynamic_network_train import REFERENCE_CHECKPOINT, _config
from src.experiments.global_ppo_training_horizon_scan import INITIALIZATION_SEEDS, TRAIN_SEED_START
from src.experiments.scenarios import build_scenario
from src.policies.ddqn import QNetwork
from src.policies.global_batch_aware_ppo import (
    GLOBAL_FEATURE_NAMES, GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder, GlobalBatchAwarePPOPolicy,
)
from src.policies.round_robin import RoundRobinPolicy
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.rl.ppo_trainer import continuous_time_gae
from src.workload.trace import file_sha256, generate_workload_trace


OUTPUT = Path("outputs/ppo_gate_algorithm_comparison")
RATE = 260.0
ROLLOUTS = 72
REPLICAS = (1, 2, 3)
VALIDATION_SEEDS = (79001, 79002, 79003)
TEST_SEEDS = tuple(range(210001, 210011))
FINAL_TEST_SEEDS = tuple(range(211001, 211011))
A2C_STEPS = 64
METHODS = ("PPO-Gate", "DQN", "RR", "A2C", "PPO")
METRICS = ("slo_goodput", "violation_rate", "mean_e2e", "p95_e2e", "p99_e2e",
           "mean_queue_wait", "max_queue_depth", "system_cost_rate")


class SharedNodeQ(nn.Module):
    def __init__(self, encoder, hidden):
        super().__init__()
        self.nodes = encoder.node_count
        self.features = encoder.node_feature_size
        self.global_features = len(GLOBAL_FEATURE_NAMES)
        self.network = QNetwork(2 * self.features + self.global_features, 1, hidden)

    def forward(self, state):
        nodes = state[..., :self.nodes * self.features].reshape(*state.shape[:-1], self.nodes, self.features)
        global_state = state[..., self.nodes * self.features:]
        mean_nodes = nodes.mean(dim=-2, keepdim=True).expand_as(nodes)
        global_state = global_state.unsqueeze(-2).expand(*nodes.shape[:-1], self.global_features)
        return self.network(torch.cat([nodes, mean_nodes, global_state], dim=-1)).squeeze(-1)


def q_model(config, variant="flat"):
    encoder = GlobalBatchAwareEncoder(config)
    if variant in ("shared", "multistep"):
        return SharedNodeQ(encoder, list(config["ddqn"]["hidden_sizes"]))
    return QNetwork(encoder.critic_feature_size, encoder.node_count, list(config["ddqn"]["hidden_sizes"]))


class DQNPolicy:
    name = "DQN"

    def __init__(self, config, model, horizon):
        self.encoder = GlobalBatchAwareEncoder(config)
        self.model = model
        self.horizon = horizon

    def reset(self):
        pass

    def select_node(self, task, simulator):
        state = self.encoder.encode(simulator, task, self.horizon)
        with torch.no_grad():
            q = self.model(torch.from_numpy(state.critic_features))
            return int(q.masked_fill(~torch.from_numpy(state.action_mask), -torch.inf).argmax())


class DQNTrainer:
    def __init__(self, config, seed, total_steps, variant="flat"):
        self.config = config
        self.params = config["ddqn"]
        self.rng = np.random.default_rng(seed)
        self.online = q_model(config, variant)
        self.reward_scale = 0.1 if variant in ("shared", "multistep") else 1.0
        self.n_step = 32 if variant == "multistep" else 1
        self.pending = deque()
        self.target = copy.deepcopy(self.online).eval()
        self.optimizer = torch.optim.Adam(self.online.parameters(), lr=float(self.params["learning_rate"]))
        self.total_steps = total_steps
        self.steps = 0
        self.capacity = min(int(self.params["replay_capacity"]), total_steps)
        encoder = GlobalBatchAwareEncoder(config)
        self.states = np.empty((self.capacity, encoder.critic_feature_size), dtype=np.float32)
        self.next_states = np.empty_like(self.states)
        self.next_masks = np.empty((self.capacity, encoder.node_count), dtype=bool)
        self.actions = np.empty(self.capacity, dtype=np.int64)
        self.rewards = np.empty(self.capacity, dtype=np.float32)
        self.discounts = np.empty(self.capacity, dtype=np.float32)
        self.updates = 0

    def epsilon(self):
        fraction = min(1.0, self.steps / (self.total_steps * self.params["epsilon_decay_fraction"]))
        return self.params["epsilon_start"] + fraction * (self.params["epsilon_end"] - self.params["epsilon_start"])

    def action(self, state):
        if self.rng.random() < self.epsilon():
            return int(self.rng.choice(np.flatnonzero(state.action_mask)))
        with torch.no_grad():
            q = self.online(torch.from_numpy(state.critic_features))
            return int(q.masked_fill(~torch.from_numpy(state.action_mask), -torch.inf).argmax())

    def observe(self, state, action, reward, following, dt, boundary):
        self.pending.append((state, action, reward, following, np.exp(-self.config["ppo"]["rho"] * dt)))
        if len(self.pending) < self.n_step and not boundary:
            return None
        losses = []
        while self.pending and (len(self.pending) >= self.n_step or boundary):
            first, chosen, _, _, _ = self.pending[0]
            cumulative, discount = 0.0, 1.0
            for _, _, value, end, gamma in self.pending:
                cumulative += discount * value
                discount *= gamma
            loss = self.add_and_learn(first, chosen, cumulative, end, discount)
            self.pending.popleft()
            if loss is not None:
                losses.append(loss)
        return float(np.mean(losses)) if losses else None

    def add_and_learn(self, state, action, reward, following, discount):
        index = self.steps % self.capacity
        self.states[index] = state.critic_features
        self.next_states[index] = following.critic_features
        self.next_masks[index] = following.action_mask
        self.actions[index], self.rewards[index] = action, self.reward_scale * reward
        self.discounts[index] = discount
        self.steps += 1
        size = int(self.params["batch_size"])
        if self.steps < size or self.steps % int(self.params["learning_frequency"]):
            return None
        chosen = self.rng.choice(min(self.steps, self.capacity), size, replace=False)
        current = self.online(torch.from_numpy(self.states[chosen])).gather(
            1, torch.from_numpy(self.actions[chosen])[:, None]).squeeze(1)
        with torch.no_grad():
            following_q = self.target(torch.from_numpy(self.next_states[chosen])).masked_fill(
                ~torch.from_numpy(self.next_masks[chosen]), -torch.inf).max(dim=1).values
            expected = torch.from_numpy(self.rewards[chosen]) + torch.from_numpy(self.discounts[chosen]) * following_q
        loss = nn.functional.smooth_l1_loss(current, expected)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online.parameters(), 10.0)
        self.optimizer.step()
        self.updates += 1
        # Target max is the original DQN target; the target network is refreshed by optimizer step.
        if self.updates % int(self.params["target_update_interval"]) == 0:
            self.target.load_state_dict(self.online.state_dict())
        return float(loss.detach())


class A2CTrainer:
    def __init__(self, config, variant="default"):
        self.params = config["ppo"]
        encoder = GlobalBatchAwareEncoder(config)
        self.model = GlobalBatchAwareActorCritic(encoder.node_feature_size, encoder.critic_feature_size,
                                                list(self.params["hidden_sizes"]))
        self.optimizer = torch.optim.Adam(self.model.parameters(), lr=self.params["learning_rate"])
        self.segment = []
        self.updates = 0
        self.variant = variant
        self.segment_steps = 256 if variant == "separate" else A2C_STEPS

    def action(self, state):
        with torch.no_grad():
            dist = self.model.distribution(torch.from_numpy(state.node_features), torch.from_numpy(state.action_mask))
            return int(dist.sample())

    def observe(self, state, action, reward, following, dt, boundary):
        self.segment.append((state, action, reward, dt))
        if len(self.segment) < self.segment_steps and not boundary:
            return None
        states, actions, rewards, times = zip(*self.segment)
        node = torch.from_numpy(np.stack([s.node_features for s in states]))
        critic = torch.from_numpy(np.stack([s.critic_features for s in states]))
        masks = torch.from_numpy(np.stack([s.action_mask for s in states]))
        values = self.model.value(critic)
        with torch.no_grad():
            bootstrap = self.model.value(torch.from_numpy(following.critic_features)).item()
            advantages, returns, _, _ = continuous_time_gae(
                np.asarray(rewards), values.detach().numpy(), bootstrap, np.asarray(times),
                self.params["rho"], self.params["gae_lambda"], self.params["gae_time_unit_s"])
            advantage = torch.from_numpy(advantages)
            advantage = (advantage - advantage.mean()) / (advantage.std(unbiased=False) + 1e-8)
        distribution = self.model.distribution(node, masks)
        policy_loss = -(distribution.log_prob(torch.tensor(actions)) * advantage).mean()
        value_loss = nn.functional.mse_loss(values, torch.from_numpy(returns))
        loss = policy_loss + self.params["value_coef"] * value_loss - self.params["entropy_coef"] * distribution.entropy().mean()
        self.optimizer.zero_grad()
        loss.backward()
        if self.variant == "separate":
            nn.utils.clip_grad_norm_([*self.model.node_encoder.parameters(), *self.model.node_scorer.parameters()], self.params["max_grad_norm"])
            nn.utils.clip_grad_norm_(self.model.critic.parameters(), self.params["max_grad_norm"])
        else:
            nn.utils.clip_grad_norm_(self.model.parameters(), self.params["max_grad_norm"])
        self.optimizer.step()
        self.segment.clear()
        self.updates += 1
        return float(loss.detach())


def train_rollout(config, trainer, algorithm, workload, simulator=SafeReorderGlobalSimulator, *,
                  scenario="static", disturbance_seed=0, windows=None, encoder=None):
    if encoder is None:
        encoder = GlobalBatchAwareEncoder(config)
    horizon = config["ppo"]["rollout_duration_s"]
    network, compute, _ = build_scenario(config, scenario, disturbance_seed, windows)
    sim = simulator(config, workload, None, network, compute)
    sim.start()
    task = sim.env.run(until=sim.arrival_store.get())
    state = encoder.encode(sim, task, horizon)
    previous_holding, previous_misses = sim.reward_totals()
    steps, losses, rewards = 0, [], []
    while True:
        action = trainer.action(state)
        before = sim.env.now
        sim.dispatch(task, action)
        task = sim.env.run(until=sim.arrival_store.get())
        following = encoder.encode(sim, task, horizon)
        holding, misses = sim.reward_totals()
        reward = -config["reward"]["alpha"] * (holding - previous_holding) - config["reward"]["beta"] * (misses - previous_misses)
        boundary = sim.env.now >= horizon
        args = (state, action, reward, following, sim.env.now - before)
        loss = trainer.observe(*args, boundary)
        if loss is not None:
            losses.append(loss)
        rewards.append(reward)
        steps += 1
        if boundary:
            return {"steps": steps, "reward": sum(rewards), "holding": holding, "misses": misses,
                    "loss": float(np.mean(losses)) if losses else np.nan, "updates": trainer.updates}
        state, previous_holding, previous_misses = following, holding, misses


def config_for(config_path):
    cfg, _ = _config(load_config(config_path), REFERENCE_CHECKPOINT)
    return cfg


def val_score(config, algorithm, model, simulator=SafeReorderGlobalSimulator):
    cfg = clone_config(config)
    cfg["experiment"].update(warmup_s=2.0, measurement_s=8.0)
    scores = []
    for seed in VALIDATION_SEEDS:
        workload = generate_workload_trace(RATE, 10.0, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
        network, compute, _ = build_scenario(cfg, "static", seed + 200000)
        policy = (DQNPolicy(cfg, model, 10.0) if algorithm == "DQN" else GlobalBatchAwarePPOPolicy(
            cfg, model=model, horizon_s=10.0, sampling_seed=seed + 300000))
        result = simulator(cfg, workload, policy, network, compute).run(RATE, None, 180.0, "static")
        scores.append(result.summary["slo_goodput"])
    return float(np.mean(scores))


def train_job(job):
    config_path, output, algorithm, replica, variant = job
    torch.set_num_threads(1)
    cfg = config_for(config_path)
    if variant == "multistep":
        cfg["ddqn"]["learning_rate"] = 0.0003
    seed = INITIALIZATION_SEEDS[replica]
    torch.manual_seed(seed)
    horizon = cfg["ppo"]["rollout_duration_s"]
    duration = horizon + cfg["ppo"]["bootstrap_margin_s"]
    cfg["experiment"].update(warmup_s=0.0, measurement_s=duration)
    workloads = [generate_workload_trace(RATE, duration, cfg["workload"]["task_mix"],
                   cfg["workload"]["slo_s"], TRAIN_SEED_START + i) for i in range(ROLLOUTS)]
    total_steps = sum(sum(task.arrival_time < horizon for task in workload) for workload in workloads)
    trainer = DQNTrainer(cfg, seed, total_steps, variant) if algorithm == "DQN" else A2CTrainer(cfg, variant)
    logs = []
    model = trainer.online if algorithm == "DQN" else trainer.model
    checkpoint = output / f"{algorithm}_replica_{replica}_72.pt"
    for i, workload in enumerate(workloads, 1):
        metrics = train_rollout(cfg, trainer, algorithm, workload)
        metrics.update(algorithm=algorithm, replica=replica, rollout=i, workload_seed=TRAIN_SEED_START+i-1)
        if not np.isfinite(metrics["loss"]):
            raise AssertionError(f"Nonfinite training loss {algorithm}/{replica}/{i}")
        if i % 12 == 0 or i == ROLLOUTS:
            metrics["validation_goodput"] = val_score(cfg, algorithm, model)
            print(f"{algorithm} replica={replica} rollout={i}/{ROLLOUTS} validation_goodput={metrics['validation_goodput']:.2f}", flush=True)
        logs.append(metrics)
    assert sum(row["steps"] for row in logs) == total_steps
    torch.save({"model": model.state_dict(), "algorithm": algorithm, "replica": replica,
                "steps": total_steps, "variant": variant, "ppo": cfg["ppo"], "ddqn": cfg["ddqn"]}, checkpoint)
    pd.DataFrame(logs).to_csv(output / f"{algorithm}_replica_{replica}_training_summary.csv", index=False)
    return {"algorithm": algorithm, "replica": replica, "path": checkpoint.as_posix(),
            "sha256": file_sha256(checkpoint), "steps": total_steps, "variant": variant,
            "validation_goodput": logs[-1]["validation_goodput"]}


def init_test(config_path, output):
    global TEST_CONFIG, MODELS
    torch.set_num_threads(1)
    TEST_CONFIG = benchmark._resolved_config(config_for(config_path))
    MODELS = {}
    manifest = pd.read_csv(output / "training_manifest.csv")
    for row in manifest.itertuples():
        payload = torch.load(row.path, weights_only=True, map_location="cpu")
        model = (q_model(TEST_CONFIG, payload.get("variant", "flat")) if row.algorithm == "DQN"
                 else GlobalBatchAwarePPOPolicy(TEST_CONFIG).model)
        model.load_state_dict(payload["model"])
        MODELS[row.algorithm, row.replica] = model.eval()


def test_job(job):
    rate, seed = job
    cfg = TEST_CONFIG
    workload = generate_workload_trace(rate, benchmark.DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(cfg, "combined", seed + 200000, benchmark.WINDOWS)
    policies = [("RR", 0, RoundRobinPolicy())]
    for replica in REPLICAS:
        policies.extend((method, replica, benchmark._ppo_policy(cfg, benchmark.CHECKPOINTS[replica], mode, seed))
                        for method, mode in (("PPO-Gate", "enforce"), ("PPO", "off")))
        policies.append(("DQN", replica, DQNPolicy(cfg, MODELS["DQN", replica], benchmark.DURATION)))
        policies.append(("A2C", replica, GlobalBatchAwarePPOPolicy(cfg, model=MODELS["A2C", replica],
                                                                 horizon_s=benchmark.DURATION, sampling_seed=seed+300000)))
    trace_hash = benchmark._trace_hash(workload, network, compute)
    rows = []
    for method, replica, policy in policies:
        result = SafeReorderGlobalSimulator(cfg, workload, policy, network, compute).run(rate, None, 180.0, "combined")
        reward = cfg["reward"]
        cost = (reward["alpha"] * result.holding_cost + reward["beta"] * result.deadline_misses) / benchmark.MEASUREMENT_S
        rows.append({"algorithm": method, "replica": replica, "rate": rate, "seed": seed, "trace_hash": trace_hash,
                     **{m: result.summary[m] for m in METRICS if m != "system_cost_rate"}, "system_cost_rate": cost})
    return rows


def summarize(raw, output):
    assert raw.groupby(["rate", "seed"]).trace_hash.nunique().eq(1).all()
    assert not raw.duplicated(["rate", "seed", "algorithm", "replica"]).any()
    assert raw.groupby(["rate", "seed"]).size().eq(13).all()
    raw["tail_event"] = (raw.p99_e2e >= 1.0) | (raw.max_queue_depth >= 50)
    aggregate = raw.groupby(["rate", "algorithm"])[list(METRICS)].mean()
    aggregate["tail_events"] = raw.groupby(["rate", "algorithm"]).tail_event.sum()
    aggregate["runs"] = raw.groupby(["rate", "algorithm"]).size()
    aggregate.to_csv(output / "performance_summary.csv")
    raw.groupby(["rate", "algorithm", "replica"])[list(METRICS)].mean().to_csv(output / "replica_summary.csv")
    rows = []
    rng = np.random.default_rng(20261211)
    for rate, frame in raw.groupby("rate"):
        seeds = sorted(frame.seed.unique())
        rep_indices = rng.integers(0, len(REPLICAS), (10000, len(REPLICAS)))
        seed_indices = rng.integers(0, len(seeds), (10000, len(seeds)))
        for metric in METRICS:
            def cells(name):
                matrix = frame[frame.algorithm.eq(name)].pivot(index="replica", columns="seed", values=metric)
                return np.repeat(matrix.to_numpy(), len(REPLICAS), axis=0) if name == "RR" else matrix.to_numpy()
            for baseline in METHODS[1:]:
                diff = cells("PPO-Gate") - cells(baseline)
                samples = diff[rep_indices[:, :, None], seed_indices[:, None, :]].mean(axis=(1, 2))
                rows.append({"rate": rate, "baseline": baseline, "metric": metric, "gate_minus_baseline": diff.mean(),
                             "lower95": np.quantile(samples, .025), "upper95": np.quantile(samples, .975)})
    pd.DataFrame(rows).to_csv(output / "paired_summary.csv", index=False)


def plot_results(output):
    import matplotlib.pyplot as plt

    frame = pd.read_csv(output / "performance_summary.csv")
    styles = {"PPO-Gate": ("#1b5e82", "o"), "DQN": ("#cd7336", "s"), "RR": ("#737373", "^"),
              "A2C": ("#34845c", "D"), "PPO": ("#8464a0", "x")}
    panels = [("slo_goodput", "SLO goodput (requests/s)", 1.0),
              ("violation_rate", "SLO violation rate (%)", 100.0),
              ("mean_e2e", "Mean E2E latency (ms)", 1000.0),
              ("p99_e2e", "P99 E2E latency (ms)", 1000.0)]
    fig, axes = plt.subplots(2, 2, figsize=(10, 7.5))
    fig.subplots_adjust(left=0.09, right=0.98, bottom=0.09, top=0.91, wspace=0.25, hspace=0.30)
    for axis, (metric, ylabel, scale) in zip(axes.flat, panels):
        for method in METHODS:
            group = frame[frame.algorithm.eq(method)].sort_values("rate")
            color, marker = styles[method]
            label = "DQN (32-step)" if method == "DQN" else method
            axis.plot(group.rate, group[metric] * scale, label=label, color=color, marker=marker,
                      linewidth=2.3 if method == "PPO-Gate" else 1.6,
                      linestyle="--" if method == "PPO" else "-")
        axis.set(xlabel="Arrival rate (requests/s)", ylabel=ylabel, xticks=benchmark.RATES)
        if metric in ("mean_e2e", "p99_e2e"):
            axis.set_yscale("log")
        axis.grid(alpha=0.2)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=5, frameon=False, fontsize=9)
    fig.savefig(output / "comparison.png", dpi=240)
    fig.savefig(output / "comparison.pdf")
    plt.close(fig)


def select_candidates(root, output):
    choices = []
    for folder, variants in ((root, {"DQN": "flat", "A2C": "default"}),
                             (root / "alternate_validation", {"DQN": "shared", "A2C": "separate"}),
                             (root / "multistep_validation", {"DQN": "multistep"})):
        table = pd.read_csv(folder / "training_manifest.csv")
        for row in table.to_dict("records"):
            algorithm, replica = row["algorithm"], row["replica"]
            log = pd.read_csv(folder / f"{algorithm}_replica_{replica}_training_summary.csv")
            choices.append({**row, "variant": variants[algorithm],
                            "validation_goodput": float(log.loc[log.rollout.eq(ROLLOUTS), "validation_goodput"].item())})
    frame = pd.DataFrame(choices)
    scores = frame.groupby(["algorithm", "variant"]).validation_goodput.mean().rename("mean_validation_goodput").reset_index()
    best = scores.sort_values(["algorithm", "mean_validation_goodput", "variant"], ascending=[True, False, True]).groupby("algorithm").head(1)
    selected = frame.merge(best[["algorithm", "variant"]], on=["algorithm", "variant"], validate="many_to_one")
    if len(selected) != 6:
        raise AssertionError("Incomplete validation-selected candidates")
    frame.to_csv(output / "candidate_summary.csv", index=False)
    scores.merge(best.assign(selected=True), on=["algorithm", "variant", "mean_validation_goodput"], how="left").fillna({"selected": False}).to_csv(output / "validation_selection_summary.csv", index=False)
    selected.to_csv(output / "training_manifest.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--test-only", action="store_true")
    parser.add_argument("--train-only", action="store_true")
    parser.add_argument("--alternate", action="store_true")
    parser.add_argument("--dqn-multistep", action="store_true")
    parser.add_argument("--select-from", type=Path)
    args = parser.parse_args()
    output = args.output_dir
    output.mkdir(parents=True, exist_ok=True)
    if args.select_from is not None:
        select_candidates(args.select_from, output)
    elif not args.test_only:
        variants = {"DQN": "shared", "A2C": "separate"} if args.alternate else {"DQN": "flat", "A2C": "default"}
        algorithms = ("DQN",) if args.dqn_multistep else ("DQN", "A2C")
        if args.dqn_multistep:
            variants["DQN"] = "multistep"
        jobs = [(args.config, output, a, r, variants[a]) for a in algorithms for r in REPLICAS]
        with ProcessPoolExecutor(max_workers=min(args.workers, 6)) as pool:
            manifest = [job.result() for job in as_completed([pool.submit(train_job, job) for job in jobs])]
        pd.DataFrame(manifest).sort_values(["algorithm", "replica"]).to_csv(output / "training_manifest.csv", index=False)
    manifest = pd.read_csv(output / "training_manifest.csv")
    if len(manifest) != (3 if args.dqn_multistep else 6) or any(file_sha256(r.path) != r.sha256 for r in manifest.itertuples()):
        raise AssertionError("Training checkpoint manifest mismatch")
    old = pd.read_csv("outputs/global_ppo_training_horizon_scan/training_curve.csv")
    expected = old.groupby("replica").rollout_steps.sum()
    if not all(r.steps == expected.loc[r.replica] for r in manifest.itertuples()):
        raise AssertionError("Training budget differs from PPO")
    if args.train_only:
        return
    reference = pd.read_csv("outputs/global_ppo_final_combined_load_benchmark/checkpoint_manifest.csv").set_index("replica")
    for r, path in benchmark.CHECKPOINTS.items():
        if file_sha256(path) != reference.loc[r, "sha256"]:
            raise AssertionError("Original PPO checkpoint differs")
    test_seeds = FINAL_TEST_SEEDS if args.select_from is not None else TEST_SEEDS
    (output / "protocol.json").write_text(json.dumps({"train_scenario": "static", "train_rate": RATE,
        "train_seed_start": TRAIN_SEED_START, "rollouts": ROLLOUTS, "replicas": REPLICAS,
        "test_scenario": "combined", "test_rates": benchmark.RATES, "test_seeds": test_seeds,
        "a2c_steps": A2C_STEPS, "config": config_for(args.config)}, default=str, indent=2), encoding="utf-8")
    with ProcessPoolExecutor(max_workers=args.workers, initializer=init_test, initargs=(args.config, output)) as pool:
        jobs = {pool.submit(test_job, (rate, seed)): (rate, seed) for rate in benchmark.RATES for seed in test_seeds}
        rows = []
        for done in as_completed(jobs):
            rows.extend(done.result())
            print(f"tested {jobs[done]}", flush=True)
    raw = pd.DataFrame(rows).sort_values(["rate", "seed", "algorithm", "replica"])
    raw.to_csv(output / "episode_summary.csv", index=False)
    summarize(raw, output)
    if args.select_from is not None:
        plot_results(output)


if __name__ == "__main__":
    main()
