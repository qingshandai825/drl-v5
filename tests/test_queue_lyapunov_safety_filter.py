from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import clone_config, load_config
from src.experiments.global_batch_aware_ppo_diagnosis import TrackedBatchAwareGreedy
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import GlobalBatchAwarePPOPolicy
from src.policies.queue_lyapunov_safety_filter import (
    QueueLyapunovSafetyFilter, SafetyFilterConfig, SafetyFilteredPPOPolicy,
)
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import generate_workload_trace


CHECKPOINT = Path("outputs/global_ppo_training_horizon_scan/replica_3_horizon_72.pt")
RATE = 260.0
DURATION = 3.0


def _test_config() -> dict:
    base = load_config("configs/base.yaml")
    payload = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    cfg = clone_config(base)
    cfg["ppo"].update(copy.deepcopy(payload["ppo"]))
    cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 1.0
    cfg["experiment"]["measurement_s"] = 2.0
    return cfg


def _fresh_simulator(cfg: dict, seed: int):
    workload = generate_workload_trace(
        RATE, DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    simulator = SafeReorderGlobalSimulator(cfg, workload)
    simulator.start()
    task = simulator.env.run(until=simulator.arrival_store.get())
    return simulator, task


def _ppo_policy(cfg: dict, seed: int = 0) -> GlobalBatchAwarePPOPolicy:
    return GlobalBatchAwarePPOPolicy(
        cfg, checkpoint=CHECKPOINT, deterministic=False,
        sampling_seed=seed, horizon_s=DURATION)


def _greedy() -> TrackedBatchAwareGreedy:
    return TrackedBatchAwareGreedy()


def _env_snapshot(simulator, task):
    return {
        "backlogs": [float(simulator.committed_backlog(i))
                     for i in range(len(simulator.nodes))],
        "in_flight_workload": [float(n.in_flight_workload) for n in simulator.nodes],
        "in_flight_count": [int(n.in_flight_count) for n in simulator.nodes],
        "queue_depths": [int(n.queue_depth) for n in simulator.nodes],
        "task": {k: v for k, v in task.__dict__.items()
                 if k not in ("_continuous_bypass_start",)},
        "holding_cost": float(simulator.holding_cost),
        "deadline_misses": int(simulator.deadline_misses),
        "active_tasks": int(simulator.active_tasks),
    }


def _weights(model):
    return {name: tensor.detach().clone()
            for name, tensor in model.state_dict().items()}


def _run_full(cfg: dict, policy, seed: int, scenario: str = "combined"):
    workload = generate_workload_trace(
        RATE, DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(
        cfg, scenario, seed + 200000,
        {"network": [1.0, 2.0], "compute": [1.0, 2.0]})
    simulator = SafeReorderGlobalSimulator(cfg, workload, policy, network, compute)
    result = simulator.run(RATE, None, 180.0, scenario)
    return result, policy


def test_off_mode_matches_original_ppo():
    cfg = _test_config()
    seed = 73001
    bare = _ppo_policy(cfg, seed=seed + 300000)
    result_bare, bare = _run_full(cfg, bare, seed)
    wrapped = SafetyFilteredPPOPolicy(
        _ppo_policy(cfg, seed=seed + 300000), _greedy(),
        SafetyFilterConfig(mode="off"))
    result_wrapped, wrapped = _run_full(cfg, wrapped, seed)
    assert [r["chosen_node_index"] for r in bare.records] == \
           [r["chosen_node_index"] for r in wrapped.records]
    for key in ("slo_goodput", "violation_rate", "p99_e2e", "max_queue_depth"):
        assert result_bare.summary[key] == pytest.approx(
            result_wrapped.summary[key], abs=1e-9), key


def test_filter_does_not_mutate_environment_or_weights():
    cfg = _test_config()
    simulator, task = _fresh_simulator(cfg, 73002)
    inner = _ppo_policy(cfg, seed=42)
    weights_before = _weights(inner.model)
    before = _env_snapshot(simulator, task)
    greedy = _greedy()
    filter_ = QueueLyapunovSafetyFilter(SafetyFilterConfig(mode="enforce"))
    filter_.evaluate(task, simulator, 0, np.ones(9) / 9, greedy, decision_id=0)
    after = _env_snapshot(simulator, task)
    weights_after = _weights(inner.model)
    assert before == after
    for name in weights_before:
        assert torch.equal(weights_before[name], weights_after[name]), name


def test_safe_action_unchanged_and_dangerous_action_falls_back():
    cfg = _test_config()
    simulator, task = _fresh_simulator(cfg, 73003)
    greedy = _greedy()
    probabilities = np.ones(9) / 9
    # Inject backlog so node 0 holds 2 SLO-windows of committed work while the
    # rest stay empty; threshold 1.0 marks only node 0 unsafe.
    slo = float(task.slo_s)
    simulator.nodes[0].in_flight_workload = 2.0 * slo
    filter_ = QueueLyapunovSafetyFilter(SafetyFilterConfig(
        mode="enforce", max_normalized_backlog=1.0))
    # Safe action passes through unchanged.
    decision = filter_.evaluate(task, simulator, 1, probabilities, greedy, 0)
    assert decision.executed_action == 1
    assert not decision.intervened
    assert decision.reason == "ppo_action_safe"
    # Dangerous action falls back to a safe (non-zero) candidate.
    decision = filter_.evaluate(task, simulator, 0, probabilities, greedy, 1)
    assert decision.executed_action != 0
    assert decision.executed_action in range(1, len(simulator.nodes))
    assert decision.intervened
    assert decision.reason == "fallback_safe_greedy"


def test_no_safe_node_falls_back_to_greedy():
    cfg = _test_config()
    simulator, task = _fresh_simulator(cfg, 73004)
    greedy = _greedy()
    greedy_action = int(greedy.select_node(task, simulator))
    # threshold 0.0 marks every node (nb >= 0) unsafe -> full greedy fallback.
    filter_ = QueueLyapunovSafetyFilter(SafetyFilterConfig(
        mode="enforce", max_normalized_backlog=0.0))
    decision = filter_.evaluate(
        task, simulator, 0, np.ones(9) / 9, greedy, 0)
    assert decision.executed_action == greedy_action
    assert decision.intervened
    assert decision.reason == "no_safe_node_full_greedy"


def test_same_seed_reproducibility():
    cfg = _test_config()
    seed = 73005
    summaries = []
    for _ in range(2):
        policy = SafetyFilteredPPOPolicy(
            _ppo_policy(cfg, seed=seed + 300000), _greedy(),
            SafetyFilterConfig(mode="enforce", max_normalized_backlog=1.0))
        result, _ = _run_full(cfg, policy, seed)
        summaries.append({
            "slo_goodput": result.summary["slo_goodput"],
            "violation_rate": result.summary["violation_rate"],
            "p99_e2e": result.summary["p99_e2e"],
            "max_queue_depth": result.summary["max_queue_depth"],
        })
    assert summaries[0] == pytest.approx(summaries[1], abs=1e-9)


def test_enforce_mode_can_change_action_via_wrapper():
    cfg = _test_config()
    simulator, task = _fresh_simulator(cfg, 73006)
    wrapped = SafetyFilteredPPOPolicy(
        _ppo_policy(cfg, seed=99), _greedy(),
        SafetyFilterConfig(mode="enforce", max_normalized_backlog=0.0))
    # threshold 0.0 forces fallback for any decision; wrapper must record it.
    action = wrapped.select_node(task, simulator)
    assert 0 <= action < 9
    assert len(wrapped.decision_log) == 1
    assert wrapped.decision_log[-1]["intervened"]
    assert wrapped.decision_log[-1]["reason"] == "no_safe_node_full_greedy"
