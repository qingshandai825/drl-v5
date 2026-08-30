import numpy as np
import torch

from src.config import clone_config, load_config
from src.policies.global_batch_aware_ppo import (
    GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder,
)
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import generate_workload_trace
from src.workload.trace import WorkloadRecord


def _state():
    config = clone_config(load_config("configs/base.yaml"))
    config["batch"]["enabled"] = True
    config["batch"]["max_batch_size"] = 4
    config["experiment"]["warmup_s"] = 0.0
    config["experiment"]["measurement_s"] = 1.0
    workload = generate_workload_trace(
        40.0, 1.0, config["workload"]["task_mix"],
        config["workload"]["slo_s"], 9876)
    simulator = SafeReorderGlobalSimulator(config, workload)
    simulator.start()
    task = simulator.env.run(until=simulator.arrival_store.get())
    return config, simulator, task


def test_global_batch_encoder_is_finite_and_current_state_only():
    config, simulator, task = _state()
    encoder = GlobalBatchAwareEncoder(config)
    encoded = encoder.encode(simulator, task, 1.0)
    assert encoded.node_features.shape == (9, 30)
    assert encoded.critic_features.shape == (277,)
    assert encoded.action_mask.tolist() == [True] * 9
    assert np.isfinite(encoded.node_features).all()
    assert np.isfinite(encoded.critic_features).all()
    assert all(row["same_type_inflight_count"] == 0 for row in encoded.raw_nodes)


def test_shared_node_actor_is_permutation_equivariant():
    torch.manual_seed(12)
    model = GlobalBatchAwareActorCritic(30, 277, [128, 128])
    nodes = torch.randn(1, 9, 30)
    permutation = torch.tensor([3, 2, 8, 0, 1, 4, 5, 7, 6])
    original = model.logits(nodes)
    permuted = model.logits(nodes[:, permutation])
    assert torch.allclose(permuted, original[:, permutation], atol=1e-7)


def test_encoder_tracks_committed_inflight_without_queue_insertion():
    config = clone_config(load_config("configs/base.yaml"))
    config["batch"]["enabled"] = True
    config["experiment"]["warmup_s"] = 0.0
    config["experiment"]["measurement_s"] = 1.0
    workload = [
        WorkloadRecord("T0", 0.001, "resnet", 0.1),
        WorkloadRecord("T1", 0.002, "resnet", 0.1),
    ]
    simulator = SafeReorderGlobalSimulator(config, workload)
    simulator.start()
    task = simulator.env.run(until=simulator.arrival_store.get())
    encoder = GlobalBatchAwareEncoder(config)
    simulator.dispatch(task, 0)
    next_task = simulator.env.run(until=simulator.arrival_store.get())
    encoded = encoder.encode(simulator, next_task, 1.0)
    raw = encoded.raw_nodes[0]
    assert raw["waiting_queue_length"] == 0
    assert raw["committed_backlog"] > 0
    assert raw["same_type_inflight_count"] == 1


def test_global_model_masks_invalid_nodes():
    model = GlobalBatchAwareActorCritic(30, 277, [128, 128])
    nodes = torch.zeros(1, 9, 30)
    mask = torch.tensor([[True, False, True, True, True, True, True, True, True]])
    distribution = model.distribution(nodes, mask)
    assert distribution.probs[0, 1].item() == 0.0
    assert torch.isclose(distribution.probs.sum(), torch.tensor(1.0))
