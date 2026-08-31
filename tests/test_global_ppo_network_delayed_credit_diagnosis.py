import numpy as np
import torch

from src.config import clone_config, load_config
from src.core.simulator import Simulator
from src.experiments.global_ppo_network_delayed_credit_diagnosis import (
    TimelineDiagnosticSimulator,
    advantage_decomposition,
    build_timeline,
)
from src.policies.global_batch_aware_ppo import (
    GlobalBatchAwareActorCritic,
    GlobalBatchAwareEncoder,
)
from src.rl.ppo_trainer import continuous_time_gae
from src.workload.trace import WorkloadRecord


def _fixture(override_decision=None, override_delay=None, expected_node=None):
    config = clone_config(load_config("configs/base.yaml"))
    config["batch"]["enabled"] = True
    config["batch"]["max_batch_size"] = 4
    config["experiment"]["warmup_s"] = 0.0
    config["experiment"]["measurement_s"] = 0.10
    workload = [
        WorkloadRecord(f"T{i}", 0.001 + i * 0.004, "resnet" if i % 2 == 0 else "bert", 0.1)
        for i in range(12)
    ]
    network = [{"time": 0.0, "center_id": center["center_id"],
                "network_delay_s": center["base_network_delay_s"]}
               for center in config["topology"]["centers"]]
    compute = [{"time": 0.0, "node_id": node["node_id"], "slowdown_factor": 1.0}
               for center in config["topology"]["centers"] for node in center["nodes"]]
    encoder = GlobalBatchAwareEncoder(config)
    torch.manual_seed(123)
    model = GlobalBatchAwareActorCritic(
        encoder.node_feature_size, encoder.critic_feature_size,
        list(config["ppo"]["hidden_sizes"]))
    simulator = TimelineDiagnosticSimulator(
        config, workload, network, compute, model, sampling_seed=456,
        rollout_horizon=0.03, override_decision=override_decision,
        override_delay=override_delay, expected_node=expected_node)
    Simulator.run(simulator, 100.0, None, 180.0, "network")
    return config, model, simulator


def _run_view(simulator):
    import pandas as pd
    transitions = pd.DataFrame(simulator.transitions)
    values = transitions.value.to_numpy(float)
    rewards = transitions.reward.to_numpy(float)
    delta_ts = transitions.delta_t.to_numpy(float)
    advantages, _, gammas, lambdas = continuous_time_gae(
        rewards, values, simulator.boundary_value, delta_ts,
        simulator.config["ppo"]["rho"], simulator.config["ppo"]["gae_lambda"],
        simulator.config["ppo"]["gae_time_unit_s"])
    following = np.r_[values[1:], simulator.boundary_value]
    td = rewards + gammas * following - values
    from src.experiments.global_ppo_network_delayed_credit_diagnosis import DiagnosticRun
    return DiagnosticRun("network", 1, 1, simulator,
        pd.DataFrame(simulator.decisions), transitions, simulator.boundary_time,
        advantages, td, gammas, lambdas)


def test_event_index_mapping_matches_task_timestamps():
    _, _, simulator = _fixture()
    run = _run_view(simulator)
    timeline = build_timeline(run)
    first = timeline.iloc[0]
    task = next(task for task in simulator.tasks if task.task_id == first.task_id)
    assert first.node_arrival_time == task.node_arrival_time
    assert first.compute_start_time == task.compute_start_time
    assert first.finish_time == task.finish_time
    expected = ((run.decisions.dispatch_time > first.dispatch_time) &
                (run.decisions.dispatch_time <= first.node_arrival_time)).sum()
    assert first.decisions_before_node_arrival == expected


def test_gae_decomposition_reconstructs_original_advantage():
    _, _, simulator = _fixture()
    run = _run_view(simulator)
    detail, _ = advantage_decomposition(run, build_timeline(run))
    assert detail.reconstruction_error.abs().max() < 2e-5


def test_paired_replay_is_deterministic_and_rng_stream_is_equal():
    _, _, baseline = _fixture()
    target_node = int(baseline.decisions[0]["chosen_node_index"])
    low_delay = float(baseline.decisions[0]["snapped_network_delay"])
    _, _, first = _fixture(0, low_delay, target_node)
    _, _, second = _fixture(0, low_delay, target_node)
    assert first.override_count == second.override_count == 1
    assert [row["chosen_node_index"] for row in first.decisions] == [
        row["chosen_node_index"] for row in second.decisions]
    assert [row["rng_state_digest"] for row in first.decisions] == [
        row["rng_state_digest"] for row in second.decisions]


def test_counterfactual_changes_only_target_transit_before_consequences():
    _, _, baseline = _fixture()
    target_node = int(baseline.decisions[0]["chosen_node_index"])
    low_delay = float(baseline.decisions[0]["snapped_network_delay"])
    _, _, low = _fixture(0, low_delay, target_node)
    _, _, high = _fixture(0, low_delay + 0.020, target_node)
    low_task = next(task for task in low.tasks if task.task_id == "T0")
    high_task = next(task for task in high.tasks if task.task_id == "T0")
    assert low.override_count == high.override_count == 1
    assert high_task.node_arrival_time - low_task.node_arrival_time == pytest.approx(0.020)
    assert low.decisions[0]["chosen_node_index"] == high.decisions[0]["chosen_node_index"]
    assert low.decisions[0]["rng_state_digest"] == high.decisions[0]["rng_state_digest"]


import pytest
