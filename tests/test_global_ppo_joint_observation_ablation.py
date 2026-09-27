"""Tests for the Global PPO joint-observation ablation runner.

Covers the eight pre-registered automated checks plus the pure mask/dependency
machinery, without launching any full training.  The integration test
``test_run_check_mode_all_pass`` exercises the complete ``--mode check`` path
(the 8 checks) against the frozen checkpoints.

The expected-mask assertions below are **independent** of the runner's
``DEPENDENCIES`` table: they hardcode the mask each variant *should* produce,
derived by hand from ``GlobalBatchAwareEncoder.encode`` (see the per-feature
provenance comments).  This cross-check detects self-consistent-but-wrong
dependency tables, which a test that re-derives expectations from ``DEPENDENCIES``
cannot.
"""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.config import clone_config, load_config
from src.experiments.global_ppo_joint_observation_ablation import (
    EXPECTED_CELL_ROWS, FRESH_SEEDS, GLOBAL_FEATURE_NAMES,
    INITIALIZATION_SEEDS, NODE_FEATURE_NAMES, REFERENCE_CHECKPOINT, REPLICAS,
    TRAIN_RATE, TRAIN_ROLLOUTS, TRAIN_SCENARIO, TRAIN_SEED_START, VARIANTS,
    VARIANT_TO_SOURCE, MaskedGlobalBatchAwareEncoder,
    MaskedGlobalBatchAwarePPOPolicy, MaskedGlobalBatchAwarePPOTrainer, run,
    variant_mask_indices, variant_masks, _atomic_torch_save, _atomic_write_text,
    _config_fingerprint,
)
from src.policies.global_batch_aware_ppo import (
    FIDX, GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder,
)
from src.rl.global_batch_aware_ppo_trainer import SafeReorderGlobalSimulator
from src.workload.trace import generate_workload_trace


# --------------------------------------------------------------------------- #
# Independent, explicit expected masks.
# Audited by hand from GlobalBatchAwareEncoder.encode (NOT from DEPENDENCIES):
#   * gpu_A100/gpu_T4 = node.gpu_type -> compute.
#   * remaining_service = current_finish_estimate -> compute + queue_load.
#   * waiting_resnet/bert, *_batch_available, same_type_*, post_dispatch_*,
#     batch_completion_fraction = queue composition -> queue_load + batch.
#   * t1 = service(...,1) -> compute; t4/t4_per_task/batch_compute_saving/
#     adjusted_t4 = batched service -> compute + batch.
#   * estimated_queue_time = committed_backlog -> queue_load.
#   * estimated_{fifo,batch}_completion_slack = slo - (network+backlog+service)
#     -> slo + network + queue_load + compute (+ batch for batched).
# --------------------------------------------------------------------------- #
EXPECTED_NODE_MASKS = {
    "no_network": frozenset({"network_delay", "estimated_network_time",
                             "estimated_fifo_completion_slack",
                             "estimated_batch_completion_slack"}),
    "no_compute": frozenset({"gpu_A100", "gpu_T4", "slowdown",
                             "remaining_service", "t1", "t4", "t4_per_task",
                             "batch_compute_saving", "adjusted_t1", "adjusted_t4",
                             "estimated_service_time",
                             "estimated_fifo_completion_slack",
                             "estimated_batch_completion_slack"}),
    "no_queue_load": frozenset({"waiting_queue", "committed_backlog", "busy",
                                "remaining_service", "waiting_resnet",
                                "waiting_bert", "resnet_batch_available",
                                "bert_batch_available", "same_type_waiting",
                                "same_type_inflight", "post_dispatch_same_type",
                                "batch_completion_fraction", "estimated_queue_time",
                                "estimated_fifo_completion_slack",
                                "estimated_batch_completion_slack"}),
    "no_batch": frozenset({"waiting_resnet", "waiting_bert",
                           "resnet_batch_available", "bert_batch_available",
                           "same_type_waiting", "same_type_inflight",
                           "post_dispatch_same_type", "batch_completion_fraction",
                           "t4", "t4_per_task", "batch_compute_saving",
                           "adjusted_t4", "estimated_batch_completion_slack"}),
    "no_slo": frozenset({"task_slo", "estimated_fifo_completion_slack",
                         "estimated_batch_completion_slack"}),
}
EXPECTED_GLOBAL_MASKS = {
    "no_network": frozenset({"max_network_delay"}),
    "no_compute": frozenset({"max_slowdown"}),
    "no_queue_load": frozenset({"total_unfinished", "total_waiting",
                                "total_committed_backlog", "busy_fraction"}),
    "no_batch": frozenset(),
    "no_slo": frozenset(),
}


# --------------------------------------------------------------------------- #
# Semantic categories (independent of DEPENDENCIES), used to assert *absence of
# leakage*: every feature that can directly recover the ablated source must be
# masked.
# --------------------------------------------------------------------------- #
QUEUE_LOAD_SEMANTIC = {
    # queue depth / backlog / busy / remaining-service
    "waiting_queue", "committed_backlog", "busy", "remaining_service",
    # per-task-type queue composition (leaks queue counts)
    "waiting_resnet", "waiting_bert",
    # batch availability / same-type counts are derived from queue + inflight
    "resnet_batch_available", "bert_batch_available", "same_type_waiting",
    "same_type_inflight", "post_dispatch_same_type", "batch_completion_fraction",
    # queue-time estimate and the composite slacks contain backlog
    "estimated_queue_time", "estimated_fifo_completion_slack",
    "estimated_batch_completion_slack",
}
QUEUE_LOAD_SEMANTIC_GLOBAL = {"total_unfinished", "total_waiting",
                              "total_committed_backlog", "busy_fraction"}

BATCH_SEMANTIC = {
    # batch opportunity (queue composition / same-type counts)
    "waiting_resnet", "waiting_bert", "resnet_batch_available",
    "bert_batch_available", "same_type_waiting", "same_type_inflight",
    "post_dispatch_same_type", "batch_completion_fraction",
    # batched service & saving
    "t4", "t4_per_task", "batch_compute_saving", "adjusted_t4",
    "estimated_batch_completion_slack",
}

COMPUTE_SEMANTIC = {
    # GPU hardware identity (sets service time)
    "gpu_A100", "gpu_T4",
    # dynamic slowdown
    "slowdown",
    # service time & remaining service
    "t1", "t4", "t4_per_task", "adjusted_t1", "adjusted_t4",
    "estimated_service_time", "remaining_service",
    # saving depends on service times
    "batch_compute_saving",
    # composite slacks contain service time
    "estimated_fifo_completion_slack", "estimated_batch_completion_slack",
}
COMPUTE_SEMANTIC_GLOBAL = {"max_slowdown"}

SLO_SEMANTIC = {"task_slo", "estimated_fifo_completion_slack",
                "estimated_batch_completion_slack"}


@pytest.fixture(scope="module")
def base_cfg() -> dict:
    cfg = load_config("configs/base.yaml")
    cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = 0.0
    cfg["experiment"]["measurement_s"] = 2.0
    return cfg


@pytest.fixture(scope="module")
def live_state(base_cfg: dict):
    workload = generate_workload_trace(
        260.0, 2.0, base_cfg["workload"]["task_mix"],
        base_cfg["workload"]["slo_s"], 77999)
    simulator = SafeReorderGlobalSimulator(base_cfg, workload)
    simulator.start()
    task = simulator.env.run(until=simulator.arrival_store.get())
    return simulator, task


# --------------------------------------------------------------------------- #
# Independent expected-mask cross-check (anti-self-proving)
# --------------------------------------------------------------------------- #
def test_runner_masks_match_independent_expected():
    masks = variant_masks()
    for variant in EXPECTED_NODE_MASKS:
        node, glob = masks[variant]
        assert node == EXPECTED_NODE_MASKS[variant], f"{variant} node mask mismatch"
        assert glob == EXPECTED_GLOBAL_MASKS[variant], f"{variant} global mask mismatch"


def test_all_six_variants_present():
    assert set(VARIANTS) == {"full", "no_network", "no_compute",
                             "no_queue_load", "no_batch", "no_slo"}
    assert VARIANT_TO_SOURCE == {"no_network": "network", "no_compute": "compute",
                                 "no_queue_load": "queue_load", "no_batch": "batch",
                                 "no_slo": "slo"}


def test_full_mask_is_empty():
    node, glob = variant_masks()["full"]
    assert node == frozenset()
    assert glob == frozenset()


def test_variant_mask_indices_align_with_independent_masks():
    indices = variant_mask_indices()
    for variant in EXPECTED_NODE_MASKS:
        node_idx, glob_idx = indices[variant]
        assert tuple(node_idx) == tuple(
            sorted(FIDX[n] for n in EXPECTED_NODE_MASKS[variant]))
        assert tuple(glob_idx) == tuple(
            sorted(GLOBAL_FEATURE_NAMES.index(n)
                   for n in EXPECTED_GLOBAL_MASKS[variant]))


# --------------------------------------------------------------------------- #
# Semantic "absence of leakage" tests (against the audited formula categories)
# --------------------------------------------------------------------------- #
def test_no_queue_load_masks_all_queue_inflight_busy_remaining():
    node, glob = variant_masks()["no_queue_load"]
    assert QUEUE_LOAD_SEMANTIC <= node
    assert QUEUE_LOAD_SEMANTIC_GLOBAL <= glob
    # No unmasked node feature directly recovers queue count / inflight / busy /
    # remaining-service.
    for name in set(NODE_FEATURE_NAMES) - node:
        assert name not in QUEUE_LOAD_SEMANTIC, f"{name} leaks queue/load"


def test_no_batch_masks_all_batch_opportunity_and_service():
    node, glob = variant_masks()["no_batch"]
    assert BATCH_SEMANTIC <= node
    # aggregate queue/load (no task-type composition) may stay
    for name in ("waiting_queue", "committed_backlog", "busy", "estimated_queue_time"):
        assert name not in node
    # single-task service (no batch info) may stay
    for name in ("t1", "adjusted_t1", "estimated_service_time"):
        assert name not in node


def test_no_compute_masks_gpu_service_slowdown():
    node, glob = variant_masks()["no_compute"]
    assert COMPUTE_SEMANTIC <= node
    assert COMPUTE_SEMANTIC_GLOBAL <= glob
    # task identity / network / queue-load stay
    for name in ("task_resnet", "task_bert", "task_slo", "network_delay",
                 "waiting_queue", "committed_backlog", "busy",
                 "estimated_network_time", "estimated_queue_time"):
        assert name not in node


def test_no_slo_masks_slo_and_slo_normalized_slack():
    node, glob = variant_masks()["no_slo"]
    assert SLO_SEMANTIC <= node
    assert glob == frozenset()
    # non-SLO sources stay
    for name in ("task_resnet", "task_bert", "gpu_A100", "gpu_T4",
                 "network_delay", "slowdown", "waiting_queue"):
        assert name not in node


def test_encoder_raw_nodes_carry_semantic_sources(base_cfg, live_state):
    """Ground the semantic categories in the actual encoder output: the raw
    per-node dict computed by GlobalBatchAwareEncoder carries the real values the
    masks reference (we mask computed features, not vacuous names)."""
    simulator, task = live_state
    state = GlobalBatchAwareEncoder(base_cfg).encode(simulator, task, 2.0)
    raw = state.raw_nodes[0]
    for key in ("network_delay", "slowdown_factor", "waiting_queue_length",
                "committed_backlog", "busy", "remaining_service", "t1", "t4",
                "t4_per_task", "batch_compute_saving", "adjusted_t1", "adjusted_t4"):
        assert key in raw


# --------------------------------------------------------------------------- #
# Masked encoder behavior
# --------------------------------------------------------------------------- #
def test_full_mask_bit_identical_to_original(base_cfg, live_state):
    simulator, task = live_state
    full = MaskedGlobalBatchAwareEncoder(base_cfg, "full")
    orig = GlobalBatchAwareEncoder(base_cfg)
    full_state = full.encode(simulator, task, 2.0)
    orig_state = orig.encode(simulator, task, 2.0)
    assert np.array_equal(full_state.node_features, orig_state.node_features)
    assert np.array_equal(full_state.critic_features, orig_state.critic_features)


def test_masked_features_exactly_zero_after_normalization(base_cfg, live_state):
    simulator, task = live_state
    indices = variant_mask_indices()
    orig = GlobalBatchAwareEncoder(base_cfg)
    orig_state = orig.encode(simulator, task, 2.0)
    for variant in ("no_network", "no_compute", "no_queue_load", "no_batch", "no_slo"):
        enc = MaskedGlobalBatchAwareEncoder(base_cfg, variant)
        state = enc.encode(simulator, task, 2.0)
        node_idx, glob_idx = indices[variant]
        assert state.node_features.shape == (9, 30)
        assert state.critic_features.shape == (277,)
        assert np.all(state.node_features[:, list(node_idx)] == 0.0)
        assert np.all(state.critic_features[-len(GLOBAL_FEATURE_NAMES):][list(glob_idx)] == 0.0)
        kept = [i for i in range(30) if i not in node_idx]
        assert np.array_equal(state.node_features[:, kept], orig_state.node_features[:, kept])


# --------------------------------------------------------------------------- #
# Policy / trainer architecture (rigor requirement 2: structure unchanged)
# --------------------------------------------------------------------------- #
def test_masked_policy_keeps_architecture(base_cfg):
    policy = MaskedGlobalBatchAwarePPOPolicy(base_cfg, variant="no_network")
    assert policy.encoder.node_feature_size == 30
    assert policy.encoder.critic_feature_size == 277
    assert policy.model.node_encoder[0].in_features == 30
    assert policy.model.critic[0].in_features == 277


def test_masked_trainer_uses_masked_encoder(base_cfg):
    trainer = MaskedGlobalBatchAwarePPOTrainer(base_cfg, variant="no_batch", seed=123)
    assert isinstance(trainer.encoder, MaskedGlobalBatchAwareEncoder)
    assert trainer.encoder.variant == "no_batch"
    assert trainer.encoder.node_feature_size == 30
    assert trainer.encoder.critic_feature_size == 277


# --------------------------------------------------------------------------- #
# Reference checkpoint exists (needed by the integration check)
# --------------------------------------------------------------------------- #
def test_reference_checkpoint_and_full_checkpoints_exist():
    from src.experiments.global_ppo_joint_observation_ablation import FULL_CHECKPOINTS
    assert REFERENCE_CHECKPOINT.exists()
    for path in FULL_CHECKPOINTS.values():
        assert path.exists()


# --------------------------------------------------------------------------- #
# Training protocol / checkpoint-resume (rigor requirement: fingerprint-gated,
# atomic, bit-exact RNG restore — verified WITHOUT running a full training)
# --------------------------------------------------------------------------- #
def test_training_protocol_matches_full_checkpoint_spec():
    """The from-scratch training protocol must exactly replicate the frozen
    horizon-scan protocol: Static-260, 72 rollouts, workload seeds 78001..78072,
    init seeds 20260831/2/3, disturbance = workload_seed + 100000."""
    assert TRAIN_SCENARIO == "static"
    assert TRAIN_RATE == 260.0
    assert TRAIN_ROLLOUTS == 72
    assert TRAIN_SEED_START == 78001
    assert REPLICAS == (1, 2, 3)
    assert INITIALIZATION_SEEDS == {1: 20260831, 2: 20260832, 3: 20260833}
    assert set(range(TRAIN_SEED_START, TRAIN_SEED_START + TRAIN_ROLLOUTS)) == \
        set(range(78001, 78073))
    assert EXPECTED_CELL_ROWS == 37
    assert FRESH_SEEDS == tuple(range(170001, 170011))


def test_config_fingerprint_deterministic_and_mask_sensitive(base_cfg, monkeypatch):
    import src.experiments.global_ppo_joint_observation_ablation as mod
    fp1 = _config_fingerprint(base_cfg)
    assert fp1 == _config_fingerprint(base_cfg)
    assert isinstance(fp1, str) and len(fp1) == 16
    # A PPO hyper-parameter change invalidates the fingerprint.
    cfg2 = clone_config(base_cfg)
    cfg2["ppo"]["learning_rate"] = float(cfg2["ppo"]["learning_rate"]) + 1e-4
    assert _config_fingerprint(cfg2) != fp1
    # A mask-table change invalidates the fingerprint (guards stale checkpoints/
    # shards being silently reused against a new ablation definition).
    monkeypatch.setattr(mod, "DEPENDENCIES",
                        {**mod.DEPENDENCIES, "gpu_A100": frozenset()})
    assert _config_fingerprint(base_cfg) != fp1


def test_atomic_torch_save_roundtrip_and_no_tmp_leftover(tmp_path):
    path = tmp_path / "checkpoints" / "model.pt"
    payload = {"model": {"a": torch.ones(2, 2)}, "fingerprint": "deadbeef"}
    _atomic_torch_save(payload, path)
    assert path.exists()
    assert not (tmp_path / "checkpoints" / "model.pt.tmp").exists()
    loaded = torch.load(path, map_location="cpu", weights_only=False)
    assert loaded["fingerprint"] == "deadbeef"
    assert torch.equal(loaded["model"]["a"], torch.ones(2, 2))


def test_atomic_write_text_roundtrip_and_no_tmp_leftover(tmp_path):
    path = tmp_path / "shards" / "cell.csv"
    _atomic_write_text("a,b\n1,2\n", path)
    assert path.read_text(encoding="utf-8") == "a,b\n1,2\n"
    assert not (tmp_path / "shards" / "cell.csv.tmp").exists()


def test_rng_state_roundtrip_matches_resume_sequence(base_cfg):
    """Resume must continue the exact RNG stream.  A fresh trainer whose three
    RNG sources (minibatch-shuffle rng, global numpy, global torch) are restored
    from a saved state reproduces the original's next draws bit-for-bit — the
    same restore sequence ``train_variant`` executes."""
    seed = INITIALIZATION_SEEDS[1]
    trainer = MaskedGlobalBatchAwarePPOTrainer(base_cfg, variant="no_batch", seed=seed)
    # Advance all three sources deterministically, then snapshot.
    trainer.rng.random(3)
    np.random.random(3)
    torch.randn(3)
    trainer.total_steps = 42
    state = {
        "generator_state": trainer.rng.bit_generator.state,
        "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "total_steps": trainer.total_steps,
    }
    # Reference continuation from the ORIGINAL (an uninterrupted run).
    ref_rng = trainer.rng.random(5)
    ref_np = np.random.random(5)
    ref_torch = torch.randn(5)

    # Fresh trainer, restored exactly as train_variant does.
    fresh = MaskedGlobalBatchAwarePPOTrainer(base_cfg, variant="no_batch", seed=seed)
    fresh.rng.bit_generator.state = state["generator_state"]
    np.random.set_state(state["numpy_rng_state"])
    torch.set_rng_state(state["torch_rng_state"])
    fresh.total_steps = int(state["total_steps"])
    assert fresh.total_steps == 42
    assert np.array_equal(fresh.rng.random(5), ref_rng)
    assert np.array_equal(np.random.random(5), ref_np)
    assert torch.equal(torch.randn(5), ref_torch)


# --------------------------------------------------------------------------- #
# Integration: the full 8 automated checks (--mode check; no training)
# --------------------------------------------------------------------------- #
def test_run_check_mode_all_pass(tmp_path):
    result = run(load_config("configs/base.yaml"), str(tmp_path), mode="check")
    assert result["mode"] == "check"
    assert result["all_checks_pass"] is True
    checks = result["checks"]
    assert checks["full_mask_bit_identical_to_original"] is True
    assert checks["masked_features_zero_all_pass"] is True
    assert checks["dependency_closure_all_exact"] is True
    assert checks["same_sampling_seed_and_off_wrapper_transparent"] is True
    assert checks["shared_trace_deterministic_per_cell"] is True
    assert checks["no_optimizer_step_in_eval_path"] is True
    assert checks["different_seed_different_trace"] is True
    assert checks["fresh_seeds_disjoint_from_historical"] is True
    assert (tmp_path / "automated_checks.json").exists()
