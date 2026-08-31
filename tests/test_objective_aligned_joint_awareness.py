import json

import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.core.simulator import Simulator
from src.experiments.global_ppo_network_delayed_credit_diagnosis import TimelineDiagnosticSimulator
from src.experiments.objective_aligned_joint_awareness import state_metrics
from src.policies.global_batch_aware_ppo import GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder
from src.workload.trace import WorkloadRecord


def _run(forced_action=None, shift=None):
    config = clone_config(load_config("configs/base.yaml"))
    config["batch"]["enabled"] = True
    config["experiment"]["warmup_s"] = 0.0
    config["experiment"]["measurement_s"] = 0.08
    workload = [
        WorkloadRecord(f"T{i}", 0.001 + i * 0.004, "resnet" if i % 2 == 0 else "bert", 0.1)
        for i in range(16)
    ]
    network = []
    for center in config["topology"]["centers"]:
        base = center["base_network_delay_s"]
        network.extend([
            {"time": 0.0, "center_id": center["center_id"], "network_delay_s": base},
            {"time": 0.05, "center_id": center["center_id"], "network_delay_s": base + 0.02},
        ])
    compute = [{"time": 0.0, "node_id": node["node_id"], "slowdown_factor": 1.0}
               for center in config["topology"]["centers"] for node in center["nodes"]]
    encoder = GlobalBatchAwareEncoder(config)
    torch.manual_seed(123)
    model = GlobalBatchAwareActorCritic(
        encoder.node_feature_size, encoder.critic_feature_size,
        list(config["ppo"]["hidden_sizes"]))
    simulator = TimelineDiagnosticSimulator(
        config, workload, network, compute, model, sampling_seed=456,
        rollout_horizon=0.05,
        forced_decision=(3 if forced_action is not None else None),
        forced_action=forced_action,
        state_shift_decision=(3 if shift else None), state_shift=shift)
    Simulator.run(simulator, 100.0, None, 180.0, "combined")
    return simulator


def test_forced_action_preserves_target_prefix_and_rng_state():
    first = _run(forced_action=0)
    second = _run(forced_action=8)
    assert first.decisions[3]["state_digest"] == second.decisions[3]["state_digest"]
    assert first.decisions[3]["rng_state_digest"] == second.decisions[3]["rng_state_digest"]
    assert first.decisions[3]["chosen_node_index"] == 0
    assert second.decisions[3]["chosen_node_index"] == 8


def test_trace_supported_shift_changes_only_target_state():
    baseline = _run(forced_action=0)
    center = baseline.nodes[0].center_id
    current = json.loads(baseline.decisions[3]["raw_nodes"])[0]["network_delay"]
    shifted = _run(forced_action=0, shift={
        "kind": "network", "center_id": center, "value": float(current) + 0.02})
    assert shifted.shift_count == 1
    assert [row["state_digest"] for row in baseline.decisions[:3]] == [
        row["state_digest"] for row in shifted.decisions[:3]]
    assert baseline.decisions[3]["state_digest"] != shifted.decisions[3]["state_digest"]
    assert baseline.decisions[3]["rng_state_digest"] == shifted.decisions[3]["rng_state_digest"]


def test_objective_alignment_metrics_reward_correct_probability_ranking():
    row = {"state_id": "s", "scenario": "combined", "replica": 1,
           "task_type": "resnet", "network_regime": "normal",
           "compute_regime": "normal", "queue_tercile": "low",
           "batch_available": False, "greedy_action": 0}
    for index in range(9):
        row[f"J_N{index + 1}"] = float(index)
        row[f"p_N{index + 1}"] = float(9 - index) / 45.0
    metrics = state_metrics(pd.DataFrame([row]), 1e-9).set_index("policy")
    assert metrics.loc["ppo", "top1_agreement"] == 1.0
    assert metrics.loc["ppo", "pairwise_concordance"] == 1.0
    assert metrics.loc["ppo", "rank_alignment_rho"] == 1.0
    assert (metrics.loc["ppo", "normalized_probability_weighted_regret"]
            < metrics.loc["uniform_random", "normalized_probability_weighted_regret"])
