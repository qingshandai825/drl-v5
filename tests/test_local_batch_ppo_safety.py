from collections import deque
from copy import deepcopy
from pathlib import Path

import numpy as np
import pytest
import torch

from src.config import load_config
from src.core.queue_control import LocalBatchAction, QueueControlSimulator
from src.core.task import Task
from src.policies.local_batch_ppo_safety import (
    SafetyAwareLocalBatchPPOController, SafetyAwareLocalObservationEncoder,
    candidate_risk, canonical_action_mask, create_safety_model)
from src.rl.local_batch_ppo_safety_trainer import SafetyLocalTrainingSimulator


@pytest.fixture
def config():
    root = Path(__file__).parents[1]
    cfg = deepcopy(load_config(root / "configs/base.yaml"))
    cfg["batch"]["enabled"] = True
    cfg["experiment"]["warmup_s"] = 0.0
    cfg["experiment"]["measurement_s"] = 1.0
    return cfg


def queued(task_id, kind, sequence, now=1.0, slack=.18, wait=.02):
    slo = .15 if kind == "resnet" else .25
    task = Task(task_id, kind, now + slack - slo, slo)
    task.node_arrival_time = now - wait
    task.queue_enter_time = now - wait
    task.original_fifo_sequence_number = sequence
    return task


def simulator_with(config, pattern, slacks=None, gpu="A100"):
    sim = QueueControlSimulator(config, [], queue_control_mode="batch_reorder")
    index = next(i for i, node in enumerate(sim.nodes) if node.gpu_type == gpu)
    sim.env.run(until=1.0)
    slacks = slacks or [.18] * len(pattern)
    sim.nodes[index].queue = deque(queued(f"{kind[0].upper()}{i}", kind, i,
                                           slack=slacks[i])
                                    for i, kind in enumerate(pattern))
    return sim, index


def test_semantically_identical_fifo_batch_is_removed(config):
    sim, index = simulator_with(config, ["resnet"] * 4 + ["bert"])
    canonical, info = canonical_action_mask(sim, index)
    assert info["physical_action_mask"] == [True, True, False]
    assert canonical.tolist() == [True, False, False]
    assert info["semantically_duplicate_actions"] == ["RESNET_BATCH"]


def test_true_cross_barrier_choice_and_observable_risk(config):
    sim, index = simulator_with(
        config, ["resnet", "bert", "resnet", "resnet", "resnet"],
        slacks=[.18, .06, .18, .18, .18])
    canonical, info = canonical_action_mask(sim, index)
    risk = candidate_risk(sim, index, LocalBatchAction.RESNET_BATCH)
    assert canonical.tolist() == [True, True, False]
    assert not info["semantically_duplicate_action_event"]
    assert risk["bypassed_task_ids"] == ["B1"]
    assert risk["bypass_count"] == 1
    assert risk["min_post_action_slack"] == pytest.approx(
        .06 - risk["batch_service_time"])


def test_actor_is_not_called_for_forced_canonical_action(config):
    sim, index = simulator_with(config, ["resnet"] * 4 + ["bert"])
    model = create_safety_model(config)
    def fail(*args, **kwargs):
        raise AssertionError("Actor must not run for a forced action")
    model.actor.forward = fail
    controller = SafetyAwareLocalBatchPPOController(config, model)
    assert controller.select_action(sim, index) == LocalBatchAction.FIFO_HEAD
    assert controller.true_local_ppo_decision_events == 0
    assert controller.forced_single_action_events == 1


def test_risk_encoder_has_documented_safe_sentinel(config):
    sim, index = simulator_with(config, ["resnet"] * 4)
    encoder = SafetyAwareLocalObservationEncoder(config)
    state, raw = encoder.encode_actor(sim.local_observation(index), sim, index, 8.0)
    assert state.shape == (40,)
    assert encoder.critic_size == 47
    assert raw["resnet"]["has_bypass"] is False
    # resnet min-slack and post-action-slack sentinel both normalize to +3.
    assert state[26] == pytest.approx(3.0)
    assert state[30] == pytest.approx(3.0)


def test_forced_action_reward_is_kept_in_previous_true_transition(config):
    model = create_safety_model(config)
    encoder = SafetyAwareLocalObservationEncoder(config)
    sim = SafetyLocalTrainingSimulator(
        config, [], None, [], [], queue_control_mode="batch_reorder",
        model=model, encoder=encoder, scenario="static", arrival_rate=280,
        horizon_s=8.0, sampling_seed=7)
    index = next(i for i, node in enumerate(sim.nodes) if node.gpu_type == "A100")
    sim.env.run(until=1.0)
    sim.nodes[index].queue = deque(queued(f"X{i}", kind, i)
        for i, kind in enumerate(["resnet", "bert", "resnet", "resnet", "resnet"]))
    sim._controller_action(index)
    assert sim.pending is not None
    sim.holding_cost += 2.0; sim.deadline_misses += 1
    sim.nodes[index].queue = deque(queued(f"F{i}", kind, i)
        for i, kind in enumerate(["resnet"] * 4))
    sim._controller_action(index)
    assert len(sim.transition_rows) == 0
    sim.nodes[index].queue = deque(queued(f"Y{i}", kind, i)
        for i, kind in enumerate(["resnet", "bert", "resnet", "resnet", "resnet"]))
    sim._controller_action(index)
    assert len(sim.transition_rows) == 1
    expected = -2.0 * config["reward"]["alpha"] - config["reward"]["beta"]
    assert sim.transition_rows[0]["reward"] == pytest.approx(expected)
    assert [row["event_sequence"] for row in sim.transition_rows] == [0]


def test_empty_true_decision_rollout_is_optional_and_has_no_bootstrap(config):
    model = create_safety_model(config)
    encoder = SafetyAwareLocalObservationEncoder(config)
    sim = SafetyLocalTrainingSimulator(
        config, [], None, [], [], queue_control_mode="batch_reorder",
        model=model, encoder=encoder, scenario="static", arrival_rate=260,
        horizon_s=8.0, sampling_seed=9)

    # Existing callers retain the fail-fast default.
    with pytest.raises(RuntimeError, match="no true decisions"):
        sim.finish_rollout()

    # Sample-sufficiency collection may count the simulator events, but it
    # must not synthesize a policy transition or a bootstrap value.
    rows, final_state = sim.finish_rollout(allow_empty=True)
    assert rows == []
    assert final_state is None
