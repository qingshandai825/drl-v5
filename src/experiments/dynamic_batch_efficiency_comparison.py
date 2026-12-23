"""From-scratch Combined-260 comparison. Run from the project root, repeat to resume."""
from __future__ import annotations

import argparse
import copy
import json
import random
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments import batch_efficiency as be
from src.experiments import ppo_gate_algorithm_comparison as cmp
from src.experiments.ppo_gate_baseline_budget_check import VARIANTS
from src.policies.global_batch_aware_ppo import FIDX
from src.policies.queue_lyapunov_safety_filter import SafetyFilteredPPOPolicy, SafetyFilterConfig
from src.rl.global_batch_aware_ppo_trainer import GlobalBatchAwarePPOTrainer, SafeReorderGlobalSimulator
from src.workload.trace import file_sha256


OUTPUT = Path("outputs/dynamic_batch_efficiency_comparison")
BAC, GREEDY, GATE = "BAC-PPO", "BatchAwareGreedy", "PPO-Gate"
LEARNERS = ("DQN", BAC, "A2C")
TRAIN = tuple(f"H{i}" for i in range(1, 7))
TEST = ("U3", "H5", "H6")
SEEDS = tuple(range(215001, 215011))
MILESTONES = (48, 96, 144)
RATES = cmp.benchmark.RATES
REPS = cmp.REPLICAS
TRAIN_WINDOWS = {"network": [2., 6.], "compute": [2., 6.]}
FEATURES = ("t4", "t4_per_task", "batch_compute_saving", "adjusted_t4",
            "estimated_batch_completion_slack", "batch_completion_fraction")
ARRAYS = ("states", "next_states", "actions", "rewards", "discounts", "next_masks")
T1 = (.018, .032, .035, .060)
METRICS = (*cmp.METRICS, "system_cost", "tasks_processed_in_batch_ratio", "saved_gpu_s",
           "saving_ratio", "resnet_miss", "bert_miss", "tail_event", "gate_rate", "action_change_rate")
KEYS = ["profile", "rate", "seed", "algorithm", "replica"]
b = cmp.benchmark


def require(check, message):
    if not check:
        raise ValueError(message)


def base_config():
    # Read configuration only. No historical model or optimizer is loaded.
    cfg = load_config("configs/base.yaml")
    old = json.loads((cmp.OUTPUT / "protocol.json").read_text(encoding="utf-8"))["config"]
    for field in ("ddqn", "compute_dynamics", "reward", "workload", "topology"):
        require(cfg[field] == old[field], f"Historical configuration changed: {field}")
    selected = pd.read_csv(cmp.OUTPUT / "final/validation_selection_summary.csv")
    require(selected[selected.selected].set_index("algorithm").variant.to_dict() == VARIANTS,
            "Baseline selection changed")
    cfg["ppo"] = old["ppo"].copy()
    cfg["ppo"].update(train_rollouts=144)
    cfg["ddqn"]["learning_rate"] = .0003
    cfg["batch"] = dict(enabled=True, max_batch_size=4)
    cfg["experiment"].update(warmup_s=0., measurement_s=9.)
    require((cfg["ppo"]["rollout_duration_s"], cfg["ppo"]["bootstrap_margin_s"]) == (8., 1.)
            and GlobalBatchAwarePPOTrainer._windows(8.) == TRAIN_WINDOWS, "Horizon changed")
    return cfg


def schedule(replica):
    rng = np.random.default_rng(219000 + replica)
    order = [str(name) for _ in range(24) for name in rng.permutation(TRAIN)]
    return [(profile, 216001 + 144 * (replica - 1) + i) for i, profile in enumerate(order)]


def config_for(cfg, output, profile):
    local = clone_config(cfg)
    local["benchmark_file"] = str(output / "profiles" / f"{profile}.csv")
    return local


def workload(cfg, rate, duration, seed):
    return cmp.generate_workload_trace(rate, duration, cfg["workload"]["task_mix"],
                                       cfg["workload"]["slo_s"], seed)


def audit_sim(sim, profile, tasks, network, compute, windows):
    """Verify the live simulator, not just the requested scenario name."""
    require(sim.max_batch_size == 4 and sim.queue_control_mode == "batch_reorder"
            and sim.workload == tasks and len(tasks), "Wrong workload or local execution")
    for pair, t1, gain in zip(be.PAIRS, T1, be.PROFILES[profile], strict=True):
        require(sim.base_service_time(*pair, 1) == t1 and
                abs(sim.base_service_time(*pair, 4) - 4*t1/gain) < 1e-12, "Stale batch profile")
    for rows, entities, identity, value, attr, kind, changed in (
            (network, sim.centers.values(), "center_id", "network_delay_s", "network_trace", "network", 1),
            (compute, sim.nodes, "node_id", "slowdown_factor", "slowdown_trace", "compute", 3)):
        dynamic = 0
        for entity in entities:
            points = [(p.time, p.value) for p in getattr(entity, attr).points]
            expected = [(r["time"], r[value]) for r in rows if r[identity] == getattr(entity, identity)]
            require(points == expected, f"Live {kind} trace differs from scenario")
            if len(points) > 1:
                dynamic += 1
                require([t for t, _ in points] == [0., *windows[kind]] and
                        points[0][1] == points[-1][1] and
                        abs(points[1][1] - points[0][1] - (.02 if kind == "network" else .5)) < 1e-12,
                        "Wrong perturbation timing or strength")
        require(dynamic == changed, f"Static or invalid {kind} scenario")
    by_node = {n.node_id: n for n in sim.nodes}
    batches = 0
    for t in sim.tasks:
        if t.compute_start_time is None:
            continue
        node = by_node[t.assigned_node_id]
        duration = sim.base_service_time(t.task_type, node.gpu_type, t.batch_size)
        duration *= node.slowdown_factor(t.compute_start_time)
        require(t.batch_size in (1, 4) and abs(duration - t.service_time_snapshot) < 1e-12,
                "Batch duration mismatch")
        batches += int(t.batch_size == 4)
    for event in sim.safe_heuristic.decision_trace:
        node = sim.nodes[event["node_index"]]
        for item in event["candidates"]:
            key = (item["task_type"], node.gpu_type)
            t4 = sim.base_service_time(*key, 4)
            require(abs(item["batch_service_time"] - t4*node.slowdown_factor(event["time"])) < 1e-12
                    and abs(item["batch_compute_saving"] - (4*sim.base_service_time(*key) - t4)) < 1e-12,
                    "Local controller used stale batch profile")
    return dict(trace_hash=b._trace_hash(sim.workload, network, compute), started_batch_tasks=batches)


class AuditedEncoder(be.EvaluationEncoder):
    """Count pre-normalization overflow once per dispatched task and candidate node."""

    def __init__(self, cfg):
        super().__init__(cfg, "full")
        self.sim = self.last_task = self.last_state = None
        self.count = 0
        self.clips = dict.fromkeys(FEATURES, 0)
        self.checked = set()

    def encode(self, simulator, task, horizon_s=None):
        # collect() encodes the next arrival for bootstrap and again before dispatch.
        if task is self.last_task and simulator is self.sim:
            return self.last_state
        state = super().encode(simulator, task, horizon_s)
        self.sim, self.last_task, self.last_state = simulator, task, state
        if task.measurement_eligible and simulator.env.now < horizon_s:
            self.count += len(state.raw_nodes)
            for i, row in enumerate(state.raw_nodes):
                self.clips["adjusted_t4"] += int(row["adjusted_t4"] > self.max_slo)
                self.clips["estimated_batch_completion_slack"] += int(
                    abs(row["estimated_batch_completion_slack"]) > task.slo_s)
                self.clips["batch_completion_fraction"] += int(row["post_dispatch_same_type_count"] > 4)
                key = (task.task_type, row["gpu_type"])
                for name in ("t4", "t4_per_task", "batch_compute_saving"):
                    self.clips[name] += int(row[name] > self.max_slo)
                check = (*key, row["slowdown_factor"])
                if check not in self.checked:
                    self.checked.add(check)
                    t4 = simulator.base_service_time(*key, 4)
                    require(t4 == row["t4"] and abs(state.node_features[i, FIDX["t4"]] -
                            min(1., t4 / self.max_slo)) < 1e-6, "Encoder profile mismatch")
        return state

    def stats(self, steps):
        require(self.count == steps*self.node_count and len(self.checked) >= 4, "Observation count")
        return dict(feature_count=self.count, **{f"clip_{k}": v for k, v in self.clips.items()})


def create_trainer(cfg, algorithm, replica, counts):
    seed = cmp.INITIALIZATION_SEEDS[replica]
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if algorithm == BAC:
        return GlobalBatchAwarePPOTrainer(cfg, seed)
    if algorithm == "A2C":
        return cmp.A2CTrainer(cfg, VARIANTS[algorithm])
    trainer = cmp.DQNTrainer(cfg, seed, sum(counts), VARIANTS[algorithm])
    trainer.total_steps = sum(counts[:72])  # historical epsilon schedule, full 144-rollout replay
    return trainer


def model_of(trainer):
    return trainer.online if isinstance(trainer, cmp.DQNTrainer) else trainer.model


def train_one(trainer, algorithm, cfg, profile, seed, tasks):
    encoder = AuditedEncoder(cfg)
    disturbance = seed + 100000
    if algorithm == BAC:
        trainer.config = cfg
        trainer.encoder = encoder
        batch = trainer.collect("combined", cmp.RATE, seed, disturbance)
        update = trainer.update(batch)
        trainer.total_steps += len(batch.actions)
        loss = update["policy_loss"] + trainer.params["value_coef"]*update["value_loss"]
        loss -= trainer.params["entropy_coef"]*update["entropy"]
        row = dict(steps=len(batch.actions), reward=float(batch.rewards.sum()), holding=batch.holding_cost,
                   misses=batch.deadline_misses, loss=loss,
                   updates=int(next(iter(trainer.optimizer.state.values()))["step"].item()), **update)
    else:
        row = cmp.train_rollout(cfg, trainer, algorithm, tasks, scenario="combined",
                                disturbance_seed=disturbance, windows=TRAIN_WINDOWS, encoder=encoder)
        if algorithm == "DQN":
            row["epsilon"] = trainer.epsilon()
    require(np.isfinite(list(row.values())).all() and all(torch.isfinite(p).all() for p in
            model_of(trainer).parameters()), f"Nonfinite {algorithm} training at {seed}")
    network, compute, _ = cmp.build_scenario(cfg, "combined", disturbance, TRAIN_WINDOWS)
    audit = audit_sim(encoder.sim, profile, tasks, network, compute, TRAIN_WINDOWS)
    require(row["steps"] == sum(t.arrival_time < 8 for t in tasks)
            and 8 <= encoder.sim.env.now < 9, "Invalid bootstrap boundary")
    return dict(profile=profile, workload_seed=seed, disturbance_seed=disturbance,
                bootstrap_time=encoder.sim.env.now, **audit, **encoder.stats(row["steps"]), **row)


def atomic_torch(path, data):
    tmp = path.with_suffix(".tmp")
    torch.save(data, tmp)
    tmp.replace(path)


def checkpoint(path, trainer, algorithm, replica, logs, identity):
    # At rollout boundaries, n-step and A2C tails have been completely flushed.
    require(not getattr(trainer, "pending", []) and not getattr(trainer, "segment", []), "Unflushed tail")
    data = dict(model=model_of(trainer).state_dict(), optimizer=trainer.optimizer.state_dict(),
                algorithm=algorithm, replica=replica, rollout=len(logs), logs=logs, identity=identity,
                torch_rng=torch.get_rng_state(), python_rng=random.getstate(),
                numpy_rng=np.random.get_state(), updates=logs[-1]["updates"])
    if hasattr(trainer, "rng"):
        data["rng"] = trainer.rng.bit_generator.state
    if algorithm == "DQN":
        data.update(target=trainer.target.state_dict(), steps=trainer.steps,
                    epsilon_steps=trainer.total_steps, capacity=trainer.capacity,
                    replay={k: torch.from_numpy(getattr(trainer, k)[:trainer.steps]) for k in ARRAYS})
    atomic_torch(path, data)


def restore(path, trainer, algorithm, replica, identity):
    state = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    require((state["identity"], state["algorithm"], state["replica"]) ==
            (identity, algorithm, replica), "Checkpoint does not match protocol")
    model_of(trainer).load_state_dict(state["model"])
    # Release the mapped file after loading, including on Windows.
    trainer.optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
    if algorithm == BAC:
        trainer.total_steps = state["logs"][-1]["total_steps"]
    else:
        trainer.updates = state["updates"]
    if algorithm == "DQN":
        require((state["capacity"], state["epsilon_steps"]) == (trainer.capacity, trainer.total_steps),
                "Replay or exploration schedule changed")
        trainer.target.load_state_dict(state["target"])
        trainer.steps = state["steps"]
        for key, arr in state["replay"].items():
            getattr(trainer, key)[:trainer.steps] = arr.numpy()
    if hasattr(trainer, "rng"):
        trainer.rng.bit_generator.state = state["rng"]
    torch.set_rng_state(state["torch_rng"])
    random.setstate(state["python_rng"])
    np.random.set_state(state["numpy_rng"])
    return state["logs"]


def policy_for(cfg, algorithm, model, duration, seed):
    if algorithm == GREEDY:
        return b._baseline_policy("batch_aware_greedy"), None
    encoder = AuditedEncoder(cfg)
    if algorithm == "DQN":
        policy = cmp.DQNPolicy(cfg, model, duration)
    else:
        policy = cmp.GlobalBatchAwarePPOPolicy(cfg, model=model, deterministic=False,
                                               sampling_seed=seed+600000, horizon_s=duration)
    policy.encoder = encoder
    if algorithm == GATE:
        policy = SafetyFilteredPPOPolicy(policy, b._baseline_policy("batch_aware_greedy"),
                    SafetyFilterConfig(mode="enforce", max_normalized_backlog=b.THRESHOLD))
    return policy, encoder


@torch.inference_mode()
def evaluate(cfg, key, model, *, diagnostic=False):
    profile, rate, seed, algorithm, replica = key
    if diagnostic:
        cfg = clone_config(cfg)
        cfg["experiment"].update(warmup_s=2., measurement_s=8.)
        windows, duration = TRAIN_WINDOWS, 10.
    else:
        cfg = b._resolved_config(cfg)
        windows, duration = b.WINDOWS, b.DURATION
    tasks = workload(cfg, rate, duration, seed)
    network, compute, _ = cmp.build_scenario(cfg, "combined", seed+200000, windows)
    policy, encoder = policy_for(cfg, algorithm, model, duration, seed)
    sim = SafeReorderGlobalSimulator(cfg, tasks, policy, network, compute)
    result = sim.run(rate, None, b.LAMBDA_REF_RR, "combined")
    audit = audit_sim(sim, profile, tasks, network, compute, windows)
    measured = result.tasks
    count = sum(sim.warmup_s <= t.arrival_time < duration for t in tasks)
    require(len(measured) == count and measured.task_id.is_unique and not sim.active_tasks and
            all(t.finish_time is not None for t in sim.tasks), f"Undrained or lost tasks: {key}")
    reward = cfg["reward"]
    cost = reward["alpha"]*result.holding_cost + reward["beta"]*result.deadline_misses
    metrics = {k: result.summary[k] for k in be.prior.METRICS if k != "system_cost_rate"}
    metrics.update(be.measured_metrics(sim, measured))
    logs = [d for d in getattr(policy, "decision_log", []) if d["measurement_eligible"]]
    require(len(logs) == (count if algorithm == GATE else 0), "Gate log length")
    triggers = sum(d["intervened"] for d in logs)
    changes = sum(d["executed_action"] != d["ppo_action"] for d in logs)
    require(changes <= triggers, "Gate changed an accepted action")
    clip_stats = encoder.stats(count) if encoder else dict(feature_count=0, **{f"clip_{n}": 0 for n in FEATURES})
    row = dict(zip(KEYS, key), disturbance_seed=seed+200000, sampling_seed=seed+600000 if
               algorithm in (BAC, GATE, "A2C") else 0, measured_tasks=count,
               system_cost=cost, system_cost_rate=cost/sim.measurement_s,
               tail_event=int(metrics["p99_e2e"] >= 1 or metrics["max_queue_depth"] >= 50),
               gate_triggers=triggers, action_changes=changes, gate_rate=triggers/count,
               action_change_rate=changes/count, **audit, **clip_stats, **metrics)
    require(np.isfinite([row[k] for k in METRICS]).all(), f"Nonfinite metrics: {key}")
    return row


def smoke_train(algorithm, cfg, folder):
    # The second rollout is identical after a restart, including the optimizer and replay.
    pairs = [("H5", 218001), ("H6", 218002)]
    tasks = [workload(cfg, cmp.RATE, 9., seed) for _, seed in pairs]
    counts = [sum(t.arrival_time < 8 for t in items) for items in tasks]
    trainer = create_trainer(cfg, algorithm, 1, counts)
    def one(obj, i):
        profile, seed = pairs[i]
        record = train_one(obj, algorithm, config_for(cfg, folder, profile), profile, seed, tasks[i])
        return dict(algorithm=algorithm, rollout=i+1, total_steps=sum(counts[:i+1]), **record)
    first = one(trainer, 0)
    path = folder / f"{algorithm}.pt"
    checkpoint(path, trainer, algorithm, 1, [first], "smoke")
    second = one(trainer, 1)
    resumed = create_trainer(cfg, algorithm, 1, counts)
    restore(path, resumed, algorithm, 1, "smoke")
    repeated = one(resumed, 1)
    require(second == repeated and all(torch.equal(p, q) for p, q in
            zip(model_of(trainer).parameters(), model_of(resumed).parameters())), "Resume mismatch")
    require(first["started_batch_tasks"] + second["started_batch_tasks"] > 0, "No actual full batch")
    model = model_of(trainer).eval()
    methods = [algorithm, GATE, GREEDY] if algorithm == BAC else [algorithm]
    episodes = [evaluate(config_for(cfg, folder, "H6"),
                         ("H6", 260., 218003, name, int(name != GREEDY)),
                         model if name != GREEDY else None, diagnostic=True) for name in methods]
    print(f"Smoke {algorithm}: {counts}, resume matched", flush=True)
    return [first, second], episodes


def smoke(cfg, output):
    folder = output / "smoke"
    be.write_profiles(cfg, folder)
    with ProcessPoolExecutor(max_workers=3, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = [pool.submit(smoke_train, a, cfg, folder) for a in LEARNERS]
        data = [f.result() for f in futures]
    rows = pd.DataFrame([row for t, _ in data for row in t])
    episodes = pd.DataFrame([row for _, e in data for row in e])
    require(rows.groupby("rollout")[["steps", "profile", "trace_hash", "bootstrap_time"]].nunique()
            .eq(1).all().all() and rows.profile.nunique() == 2, "Training trace mismatch")
    require(episodes.trace_hash.nunique() == 1 and episodes.algorithm.nunique() == 5 and
            episodes.measured_tasks.nunique() == 1, "Test mismatch")
    rows.to_csv(folder / "training_summary.csv", index=False)
    episodes.to_csv(folder / "episode_summary.csv", index=False)
    be.save_atomic(folder / "smoke.json", dict(passed=True, resume_exact=True, methods=5,
                   train_decisions=int(rows.steps.sum()/3), benchmark_switched=True))
    print("SMOKE PASSED", flush=True)


def write_protocol(cfg, output):
    output.mkdir(parents=True, exist_ok=True)
    source = Path(__file__)
    deps = [source, Path(cmp.__file__), Path(be.__file__), Path("src/experiments/scenarios.py"),
            Path("src/rl/global_batch_aware_ppo_trainer.py"), Path("src/policies/global_batch_aware_ppo.py"),
            Path("src/policies/safe_batch_reorder.py"), Path("src/policies/queue_lyapunov_safety_filter.py"),
            Path("src/core/queue_control.py"), Path("src/core/simulator.py"), Path("src/workload/dynamics.py")]
    protocol = dict(scenario="combined", train_rate=260, rollouts=144, checkpoints=MILESTONES,
        official_horizon=144, algorithms=[BAC, GREEDY, "DQN", "A2C"], supplementary=GATE,
        fresh_initialization=True, initialization_seeds=cmp.INITIALIZATION_SEEDS,
        schedules={r: schedule(r) for r in REPS}, schedule_seeds=[219000+r for r in REPS],
        train_windows=TRAIN_WINDOWS, train_disturbance_offset=100000,
        train_duration=8, bootstrap_margin=1, local_rule="SafeBatchReorderHeuristic",
        profile_pairs=be.PAIRS, profiles={k:be.PROFILES[k] for k in (*TRAIN, "U3")}, batch1=T1,
        reward=cfg["reward"], compute=cfg["compute_dynamics"], network_increment_s=.020,
        workload=cfg["workload"], topology=cfg["topology"], gate_threshold=b.THRESHOLD,
        ppo={k:v for k,v in cfg["ppo"].items() if k != "train_seed_start"},
        dqn={k:cfg["ddqn"][k] for k in ("hidden_sizes","learning_rate","learning_frequency",
             "target_update_interval","batch_size","replay_capacity","epsilon_start","epsilon_end",
             "epsilon_decay_fraction","state_normalization")},
        variants=VARIANTS, dqn_n_step=32, dqn_reward_scale=.1, dqn_grad_clip=10,
        epsilon_schedule="first 72 rollouts' decisions, decay fraction 0.9, then 0.05",
        optimizers="Adam", discount="exp(-rho * dt)", a2c_segment=256, a2c_clip="actor/critic separate",
        validation=dict(seeds=list(range(217001,217007)), profiles=TRAIN, paired_one_seed_per_profile=True,
                        rate=260, warmup_s=2, measurement_s=8, windows=TRAIN_WINDOWS,
                        purpose="diagnostic only, no test-based selection or extension"),
        test_profiles=TEST, test_rates=RATES, test_seeds=SEEDS, test_windows=b.WINDOWS,
        test_warmup=b.WARMUP_S, test_measurement=b.MEASUREMENT_S, drain=True,
        eval_disturbance_offset=200000, eval_sampling_offset=600000,
        historical_seed_check="No overlap in prior source, configs, reports and CSV seed fields. "
            "Avoided 515001 used by supervised_probe. Workload 215001-215010, disturbance 415001-415010, "
            "sampling 815001-815010.",
        model_inputs="GlobalBatchAwareEncoder, no masks except invalid actions",
        validation_runs=162, main_runs=1200, supplementary_runs=360,
        bootstrap=dict(repetitions=10000, seed=213800, axes=["replica","seed"], multiplicity_adjusted=False),
        threads_per_worker=1, device="cpu", torch=str(torch.__version__), numpy=np.__version__,
        original_profile_sha=file_sha256(cfg["benchmark_file"]),
        sources={p.name:file_sha256(p) for p in deps})
    target = output / "protocol.json"
    content = json.dumps(protocol, indent=2, sort_keys=True, allow_nan=False)
    if target.exists():
        require(target.read_text(encoding="utf-8") == content, "Changed training protocol or implementation")
    else:
        target.write_text(content, encoding="utf-8")
    be.write_profiles(cfg, output)
    return file_sha256(target)


def save_csv(rows, target):
    temp = target.with_suffix(".tmp")
    pd.DataFrame(rows).to_csv(temp, index=False)
    temp.replace(target)


def train_job(output, identity, algorithm, replica):
    cfg = base_config()
    plan = schedule(replica)
    directory = output / "models" / f"{algorithm}_{replica}"
    directory.mkdir(parents=True, exist_ok=True)
    counts = [sum(t.arrival_time < 8 for t in workload(cfg, cmp.RATE, 9., seed)) for _,seed in plan]
    trainer = create_trainer(cfg, algorithm, replica, counts)
    states = list(directory.glob("state_*.pt"))
    logs = []
    if states:
        path = max(states, key=lambda p: int(p.stem.split("_")[-1]))
        logs = restore(path, trainer, algorithm, replica, identity)
    start = time.monotonic()
    for i, (profile, seed) in enumerate(plan, 1):
        if i <= len(logs):
            continue
        local = config_for(cfg, output, profile)
        tasks = workload(local, cmp.RATE, 9., seed)
        row = train_one(trainer, algorithm, local, profile, seed, tasks)
        steps = sum(counts[:i])
        require(row["steps"] == counts[i-1] and (algorithm != "DQN" or trainer.steps == steps),
                f"Invalid budget {algorithm} {replica} {i}")
        logs.append(dict(algorithm=algorithm, replica=replica, rollout=i, total_steps=steps, **row))
        if i % 12 == 0:
            if i in MILESTONES:
                atomic_torch(directory / f"weights_{i}.pt", dict(model=model_of(trainer).state_dict(),
                             algorithm=algorithm, replica=replica, rollout=i, identity=identity))
            checkpoint(directory / f"state_{i}.pt", trainer, algorithm, replica, logs, identity)
            # Keep all milestones and at most one additional rolling snapshot.
            previous = directory / f"state_{i-12}.pt"
            if i-12 not in MILESTONES and previous.is_file():
                previous.unlink()
        if i == 1 or i % 6 == 0:
            save_csv(logs, directory / "training_summary.csv")
            print(f"{algorithm}/{replica} {i}/144 steps={steps} elapsed={time.monotonic()-start:.0f}s", flush=True)
    save_csv(logs, directory / "training_summary.csv")
    return logs


def run_training(output, identity, workers):
    jobs = [(a,r) for a in LEARNERS for r in REPS]
    rows = []
    with ProcessPoolExecutor(max_workers=workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
        futures = [pool.submit(train_job, output, identity, *key) for key in jobs]
        for future in as_completed(futures):
            rows.extend(future.result())
    data = pd.DataFrame(rows).sort_values(["replica","rollout","algorithm"])
    columns = ["steps","total_steps","trace_hash","profile","workload_seed","disturbance_seed","bootstrap_time"]
    require(len(data) == 1296 and data.groupby(["replica","rollout"])[columns].nunique().eq(1).all().all()
            and data.groupby(["algorithm","replica","profile"]).size().eq(24).all()
            and data.trace_hash.nunique() == 432, "Mismatched training environments")
    data.to_csv(output / "training_summary.csv", index=False)
    records = []
    for a, r in jobs:
        folder = output / "models" / f"{a}_{r}"
        for i in MILESTONES:
            weights, state = folder / f"weights_{i}.pt", folder / f"state_{i}.pt"
            steps = data[(data.algorithm==a) & (data.replica==r) & (data.rollout==i)].total_steps.item()
            records.append(dict(algorithm=a, replica=r, rollout=i, steps=steps, selected=i==144,
                         initialization_seed=cmp.INITIALIZATION_SEEDS[r], path=weights.relative_to(output).as_posix(),
                         state=state.relative_to(output).as_posix(), sha256=file_sha256(weights),
                         state_sha256=file_sha256(state)))
    save_csv(records, output / "checkpoint_summary.csv")
    print("Training verified: 9 models, 1296 rollouts, 27 complete checkpoints", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    parser.add_argument("--train-workers", type=int, default=6)
    parser.add_argument("--test-workers", type=int, default=8)
    parser.add_argument("--smoke-only", action="store_true")
    parser.add_argument("--summarize", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    if not args.summarize:
        cfg = base_config()
        identity = write_protocol(cfg, args.output)
        check = args.output / "smoke" / "verified.json"
        if args.smoke_only or not check.exists() or json.loads(check.read_text())["identity"] != identity:
            smoke(cfg, args.output)
            be.save_atomic(check, dict(identity=identity))
        if args.smoke_only:
            return
        run_training(args.output, identity, args.train_workers)
        from src.experiments.dynamic_batch_evaluation import run_evaluation
        run_evaluation(args.output, identity, args.test_workers)
    from src.experiments.dynamic_batch_report import summarize
    summarize(args.output)


if __name__ == "__main__":
    main()
