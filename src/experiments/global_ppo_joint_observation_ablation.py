"""Global PPO joint-observation ablation experiment.

Verifies the contribution of the five jointly-observed information classes —
Network, Compute, Queue/Load, Batch, SLO — to Global PPO performance in the
Combined dynamic environment.

Six observation variants are compared: ``full`` (unchanged) and five ablations
``no_network``, ``no_compute``, ``no_queue_load``, ``no_batch``, ``no_slo``.
Each ablation is trained *from scratch* (never test-time masking) with the exact
training protocol of the three frozen ``full`` replicas (Static-260, 72
rollouts, workload seeds 78001-78072, initialization seeds 20260831/2/3, PPO
hyper-parameters loaded from ``ppo_lower_entropy_plus_lr_best.pt``).

The observation mask is a fixed *keep* mask applied **after** feature
normalization (so masked features are exactly zero, never a non-zero normalized
value leaking state), applied identically in training and inference, while the
policy architecture (node 30 -> 277 critic) and parameter scale stay identical.
Deleting a source also deletes every feature *directly derived* from it (the
full dependency closure), e.g. ``no_slo`` removes the SLO-normalized completion
slacks as well as the raw SLO feature.

The safety gate stays external: it still reads full Queue and SLO state and is
identical across variants. Both ``off`` (bare PPO, the primary causal
comparison) and ``enforce`` (PPO+gate) are evaluated.

Nothing algorithmic is modified. Only a new runner, statistics, checks, smoke
test, tests and a report are added. This module does NOT start the full
experiment by itself; it only designs/codes/tests/smoke-runs unless explicitly
told to train or evaluate.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import inspect
import json
import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from src.config import clone_config, load_config
from src.experiments.global_batch_aware_ppo_diagnosis import TrackedBatchAwareGreedy
from src.experiments.global_ppo_training_budget_sufficiency import _experiment_config
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import (
    EncodedGlobalState, FIDX, GLOBAL_FEATURE_NAMES, NODE_FEATURE_NAMES,
    GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder, GlobalBatchAwarePPOPolicy,
)
from src.policies.queue_lyapunov_safety_filter import (
    QueueLyapunovSafetyFilter, SafetyFilterConfig, SafetyFilteredPPOPolicy,
)
from src.rl.global_batch_aware_ppo_trainer import (
    GlobalBatchAwarePPOTrainer, SafeReorderGlobalSimulator,
)
from src.workload.trace import file_sha256, generate_workload_trace


# --------------------------------------------------------------------------- #
# Frozen protocol (mirrors the final Combined benchmark and horizon-scan train)
# --------------------------------------------------------------------------- #
SCENARIO = "combined"
RATES = (240.0, 260.0, 280.0, 300.0)
WARMUP_S = 5.0
MEASUREMENT_S = 20.0
DURATION = 25.0
WINDOWS = {"network": [8.0, 16.0], "compute": [8.0, 16.0]}
LAMBDA_REF_RR = 180.0
N_NODES = 9
THRESHOLD = 1.0  # safety gate: committed_backlog / slo_s >= 1.0

TRAIN_RATE = 260.0
TRAIN_SCENARIO = "static"
TRAIN_ROLLOUTS = 72
TRAIN_SEED_START = 78001
REPLICAS = (1, 2, 3)
INITIALIZATION_SEEDS = {1: 20260831, 2: 20260832, 3: 20260833}
REFERENCE_CHECKPOINT = Path(
    "outputs/global_ppo_actor_sanity/ppo_lower_entropy_plus_lr_best.pt")

# Frozen ``full`` checkpoints (already trained; reused, never retrained).
FULL_CHECKPOINTS = {
    1: Path("outputs/global_ppo_training_horizon_scan/replica_1_horizon_72.pt"),
    2: Path("outputs/global_ppo_training_horizon_scan/replica_2_horizon_72.pt"),
    3: Path("outputs/global_ppo_training_horizon_scan/replica_3_horizon_72.pt"),
}

# 10 fresh environment seeds, verified absent from every code constant, config
# and output in the repo. Derived: disturbance = seed + 200000, PPO sampling =
# seed + 300000 (the project-wide convention).
FRESH_SEEDS = tuple(range(170001, 170011))

BOOTSTRAP_ITERS = 10000
BOOTSTRAP_SEED = 20260901

VARIANTS = ("full", "no_network", "no_compute", "no_queue_load", "no_batch", "no_slo")
MODES = ("off", "enforce")

COMPARISON_METRICS = ("slo_goodput", "violation_rate", "p95_e2e", "p99_e2e",
                      "mean_queue_wait", "mean_queue_depth", "max_queue_depth")
DECISION_METRICS = ("intervention_rate", "mean_continuous_intervention",
                    "max_continuous_intervention", "max_normalized_backlog")
PRIMARY_METRICS = ("slo_goodput", "violation_rate")
SECONDARY_METRICS = ("p99_e2e", "mean_queue_depth", "max_queue_depth")
ALL_METRICS = COMPARISON_METRICS + DECISION_METRICS

# Metrics reported in the per-replica summary (the two primary + the p99/queue
# secondaries + the gate intervention rate).
REPLICA_METRICS = ("slo_goodput", "violation_rate", "p99_e2e",
                   "mean_queue_depth", "max_queue_depth", "intervention_rate")

# One evaluation cell = 1 BatchAwareGreedy baseline + 6 variants x 3 replicas
# x 2 modes (off/enforce) = 37 runs sharing one trace.
EXPECTED_CELL_ROWS = 1 + len(VARIANTS) * len(REPLICAS) * len(MODES)

SECOND_LEVEL_P99_S = 1.0
QUEUE_EXPLOSION_DEPTH = 50.0


# --------------------------------------------------------------------------- #
# Dependency closure -> mask table
# --------------------------------------------------------------------------- #
# Each feature is tagged with the set of information sources its *actual*
# formula depends on, audited line-by-line against GlobalBatchAwareEncoder.encode
# (see the module docstring and tests for the per-feature provenance).  A feature
# is masked iff its dependency set contains the ablated source (strict
# leave-one-information-source-out: direct OR indirect dependency).
#
# Sources: network (network delay), compute (GPU type / service time / dynamic
# slowdown / remaining service), queue_load (queue depth / committed backlog /
# busy / in-flight counts / active load), batch (batch size / batch opportunity
# / batched service & saving), slo (task SLO deadline).
#
# Compound features audited from encode (why they appear in >1 closure):
#   * gpu_A100/gpu_T4          = node.gpu_type            -> compute (the hardware
#     capacity that sets base_service_time).
#   * remaining_service        = current_finish_estimate  -> compute (service
#     time) AND queue_load (non-zero iff a task is in flight).
#   * waiting_resnet/bert, *_batch_available, same_type_waiting/inflight,
#     post_dispatch_same_type, batch_completion_fraction = queue composition
#     counts -> queue_load AND batch (they leak both task-type mix and batching).
#   * t1 = service_time(...,1) -> compute only; t4 / t4_per_task /
#     batch_compute_saving / adjusted_t4 = batched service -> compute AND batch.
#   * estimated_queue_time     = committed_backlog        -> queue_load.
#   * estimated_{fifo,batch}_completion_slack = slo - (network + backlog +
#     service) -> slo + network + queue_load + compute (+ batch for batched).
DEPENDENCIES = {
    "task_resnet": frozenset(),
    "task_bert": frozenset(),
    "task_slo": frozenset({"slo"}),
    "gpu_A100": frozenset({"compute"}),
    "gpu_T4": frozenset({"compute"}),
    "network_delay": frozenset({"network"}),
    "slowdown": frozenset({"compute"}),
    "waiting_queue": frozenset({"queue_load"}),
    "committed_backlog": frozenset({"queue_load"}),
    "busy": frozenset({"queue_load"}),
    "remaining_service": frozenset({"compute", "queue_load"}),
    "waiting_resnet": frozenset({"queue_load", "batch"}),
    "waiting_bert": frozenset({"queue_load", "batch"}),
    "resnet_batch_available": frozenset({"queue_load", "batch"}),
    "bert_batch_available": frozenset({"queue_load", "batch"}),
    "same_type_waiting": frozenset({"queue_load", "batch"}),
    "same_type_inflight": frozenset({"queue_load", "batch"}),
    "post_dispatch_same_type": frozenset({"queue_load", "batch"}),
    "batch_completion_fraction": frozenset({"queue_load", "batch"}),
    "t1": frozenset({"compute"}),
    "t4": frozenset({"compute", "batch"}),
    "t4_per_task": frozenset({"compute", "batch"}),
    "batch_compute_saving": frozenset({"compute", "batch"}),
    "adjusted_t1": frozenset({"compute"}),
    "adjusted_t4": frozenset({"compute", "batch"}),
    "estimated_network_time": frozenset({"network"}),
    "estimated_queue_time": frozenset({"queue_load"}),
    "estimated_service_time": frozenset({"compute"}),
    "estimated_fifo_completion_slack": frozenset({"slo", "network", "queue_load", "compute"}),
    "estimated_batch_completion_slack": frozenset({"slo", "network", "queue_load", "compute", "batch"}),
}
GLOBAL_DEPENDENCIES = {
    "total_unfinished": frozenset({"queue_load"}),
    "total_waiting": frozenset({"queue_load"}),
    "total_committed_backlog": frozenset({"queue_load"}),
    "busy_fraction": frozenset({"queue_load"}),
    "max_network_delay": frozenset({"network"}),
    "max_slowdown": frozenset({"compute"}),
    "progress": frozenset(),
}

VARIANT_TO_SOURCE = {
    "no_network": "network", "no_compute": "compute",
    "no_queue_load": "queue_load", "no_batch": "batch", "no_slo": "slo",
}


def _assert_dependency_closure_complete() -> None:
    """Sanity-check the dependency table covers every frozen feature name."""
    missing = set(NODE_FEATURE_NAMES) - set(DEPENDENCIES)
    assert not missing, f"missing node deps: {missing}"
    missing = set(GLOBAL_FEATURE_NAMES) - set(GLOBAL_DEPENDENCIES)
    assert not missing, f"missing global deps: {missing}"


def variant_masks() -> dict[str, tuple[frozenset[str], frozenset[str]]]:
    """Return ``{variant: (node_feature_names_to_zero, global_names_to_zero)}``."""
    _assert_dependency_closure_complete()
    masks: dict[str, tuple[frozenset[str], frozenset[str]]] = {
        "full": (frozenset(), frozenset()),
    }
    for variant, source in VARIANT_TO_SOURCE.items():
        node = frozenset(n for n in NODE_FEATURE_NAMES if source in DEPENDENCIES[n])
        glob = frozenset(n for n in GLOBAL_FEATURE_NAMES if source in GLOBAL_DEPENDENCIES[n])
        masks[variant] = (node, glob)
    return masks


def variant_mask_indices() -> dict[str, tuple[tuple[int, ...], tuple[int, ...]]]:
    masks = variant_masks()
    out = {}
    for variant, (node, glob) in masks.items():
        out[variant] = (
            tuple(sorted(FIDX[n] for n in node)),
            tuple(sorted(GLOBAL_FEATURE_NAMES.index(n) for n in glob)),
        )
    return out


# --------------------------------------------------------------------------- #
# Masked encoder / policy / trainer (post-normalization zeroing; fixed mask)
# --------------------------------------------------------------------------- #
class MaskedGlobalBatchAwareEncoder(GlobalBatchAwareEncoder):
    """Encodes like the frozen encoder, then zeroes masked columns *after*
    normalization.  Architecture (node 30 / critic 277) is unchanged."""

    def __init__(self, config: dict, variant: str = "full"):
        super().__init__(config)
        if variant not in VARIANTS:
            raise ValueError(f"unknown variant {variant!r}; expected one of {VARIANTS}")
        self.variant = variant
        node_names, global_names = variant_masks()[variant]
        self.zero_node_idx = np.asarray(sorted(FIDX[n] for n in node_names), dtype=int)
        self.zero_global_idx = np.asarray(
            sorted(GLOBAL_FEATURE_NAMES.index(n) for n in global_names), dtype=int)

    def encode(self, simulator, task, horizon_s: float | None = None) -> EncodedGlobalState:
        encoded = super().encode(simulator, task, horizon_s)
        node = encoded.node_features
        if self.zero_node_idx.size:
            node = node.copy()
            node[:, self.zero_node_idx] = 0.0
        critic = encoded.critic_features
        global_part = critic[-len(GLOBAL_FEATURE_NAMES):].copy()
        if self.zero_global_idx.size:
            global_part[self.zero_global_idx] = 0.0
        new_critic = np.concatenate([node.reshape(-1), global_part]).astype(np.float32)
        return EncodedGlobalState(node, new_critic, encoded.action_mask, encoded.raw_nodes)


class MaskedGlobalBatchAwarePPOPolicy(GlobalBatchAwarePPOPolicy):
    """PPO policy whose observation is masked by ``variant``.  Identical to the
    frozen policy for ``variant == "full"``."""

    def __init__(self, config: dict, variant: str = "full",
                 model: GlobalBatchAwareActorCritic | None = None,
                 checkpoint: str | Path | None = None, deterministic: bool = False,
                 sampling_seed: int = 0, horizon_s: float | None = None):
        self.variant = variant
        self.encoder = MaskedGlobalBatchAwareEncoder(config, variant)
        self.model = model or GlobalBatchAwareActorCritic(
            self.encoder.node_feature_size, self.encoder.critic_feature_size,
            list(config["ppo"]["hidden_sizes"]))
        if checkpoint is not None:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            self.model.load_state_dict(payload["model"] if "model" in payload else payload)
        self.deterministic = deterministic
        self.sampling_seed = int(sampling_seed)
        self.horizon_s = horizon_s
        self.generator = torch.Generator(device="cpu").manual_seed(self.sampling_seed)
        self.records: list[dict] = []
        self.model.eval()


class MaskedGlobalBatchAwarePPOTrainer(GlobalBatchAwarePPOTrainer):
    """PPO trainer whose observation is masked by ``variant``.  Initialization
    (RNG seeding, optimizer, architecture) is byte-identical to the frozen
    trainer; only the encoder is swapped."""

    def __init__(self, config: dict, variant: str = "full", seed: int = 20260829):
        self.config = clone_config(config)
        self.config["batch"]["enabled"] = True
        self.config["batch"]["max_batch_size"] = 4
        self.params = self.config["ppo"]
        self.seed = int(seed)
        self.variant = variant
        self.rng = np.random.default_rng(self.seed)
        np.random.seed(self.seed)
        torch.manual_seed(self.seed)
        self.encoder = MaskedGlobalBatchAwareEncoder(self.config, variant)
        self.model = GlobalBatchAwareActorCritic(
            self.encoder.node_feature_size, self.encoder.critic_feature_size,
            list(self.params["hidden_sizes"]))
        self.optimizer = torch.optim.Adam(
            self.model.parameters(), lr=float(self.params["learning_rate"]))
        self.total_steps = 0


# --------------------------------------------------------------------------- #
# Small statistics / hashing helpers
# --------------------------------------------------------------------------- #
_T_CRIT = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447,
           7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228, 11: 2.201, 12: 2.179,
           13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101,
           19: 2.093, 20: 2.086, 21: 2.080, 22: 2.074, 23: 2.069, 24: 2.064,
           25: 2.060, 26: 2.056, 27: 2.052, 28: 2.048, 29: 2.045, 30: 2.042}


def _t_crit(df: int) -> float:
    return _T_CRIT.get(int(df), 1.96)


def _mean_ci(values) -> tuple[float, float]:
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if len(values) == 0:
        return np.nan, np.nan
    mean = float(values.mean())
    if len(values) == 1:
        return mean, 0.0
    se = float(values.std(ddof=1)) / np.sqrt(len(values))
    return mean, float(_t_crit(len(values) - 1) * se)


def _markdown(frame: pd.DataFrame) -> str:
    if frame is None or frame.empty:
        return "(empty)"
    columns = list(frame.columns)
    lines = ["| " + " | ".join(str(c) for c in columns) + " |",
             "| " + " | ".join(["---"] * len(columns)) + " |"]
    for values in frame.itertuples(index=False, name=None):
        lines.append("| " + " | ".join(
            f"{v:.6f}" if isinstance(v, float) and np.isfinite(v) else str(v)
            for v in values) + " |")
    return "\n".join(lines)


def _trace_hash(workload, network, compute) -> str:
    digest = hashlib.sha256()
    for record in workload:
        digest.update(
            f"W|{record.task_id}|{record.arrival_time!r}|{record.task_type}|{record.slo_s!r}\n".encode())
    for row in network:
        digest.update(
            f"N|{row['time']!r}|{row['center_id']}|{row['network_delay_s']!r}\n".encode())
    for row in compute:
        digest.update(
            f"C|{row['time']!r}|{row['node_id']}|{row['slowdown_factor']!r}\n".encode())
    return digest.hexdigest()


def _contiguous_lengths(mask: np.ndarray) -> list[int]:
    lengths, run = [], 0
    for value in mask:
        if value:
            run += 1
        elif run:
            lengths.append(run)
            run = 0
    if run:
        lengths.append(run)
    return lengths


def _decision_metrics(decision_log: list[dict]) -> dict:
    measured = [d for d in decision_log if d.get("measurement_eligible")]
    if not measured:
        return {key: np.nan for key in DECISION_METRICS}
    intervened = [bool(d["intervened"]) for d in measured]
    lengths = _contiguous_lengths(np.asarray(intervened, bool))
    max_nb = [np.nanmax([float(d.get(f"node_{i}_normalized_backlog", np.nan))
                         for i in range(N_NODES)]) for d in measured]
    return {
        "intervention_rate": float(np.mean(intervened)),
        "mean_continuous_intervention": float(np.mean(lengths)) if lengths else 0.0,
        "max_continuous_intervention": float(max(lengths)) if lengths else 0.0,
        "max_normalized_backlog": float(np.nanmax(np.asarray(max_nb, float))),
    }


def _resolved_config(cfg: dict) -> dict:
    resolved = clone_config(cfg)
    resolved["batch"]["enabled"] = True
    resolved["batch"]["max_batch_size"] = 4
    resolved["experiment"]["warmup_s"] = WARMUP_S
    resolved["experiment"]["measurement_s"] = MEASUREMENT_S
    return resolved


def _trace(cfg: dict, rate: float, seed: int):
    workload = generate_workload_trace(
        rate, DURATION, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(cfg, SCENARIO, seed + 200000, WINDOWS)
    return workload, network, compute


# --------------------------------------------------------------------------- #
# Automated checks (8, all unit-level and fast; no training)
# --------------------------------------------------------------------------- #
def _known_seed_sets() -> dict[str, set[int]]:
    from src.rl.global_batch_aware_ppo_trainer import (
        FORMAL_FROZEN_TEST_SEEDS, GLOBAL_DEVELOPMENT_TEST_SEEDS,
        GLOBAL_TRAIN_SEEDS, GLOBAL_VALIDATION_SEEDS,
    )
    from src.experiments.global_ppo_training_horizon_scan import (
        DEVELOPMENT_TEST_SEEDS as HS_DEV,
        VALIDATION_SEEDS as HS_VAL,
    )
    return {
        "global_train": set(GLOBAL_TRAIN_SEEDS),
        "global_validation": set(GLOBAL_VALIDATION_SEEDS),
        "global_development": set(GLOBAL_DEVELOPMENT_TEST_SEEDS),
        "formal_frozen_test": set(FORMAL_FROZEN_TEST_SEEDS),
        "horizon_train": set(range(TRAIN_SEED_START, TRAIN_SEED_START + TRAIN_ROLLOUTS)),
        "horizon_validation": set(HS_VAL),
        "horizon_development": set(HS_DEV),
        "benchmark_fresh_160001_160010": set(range(160001, 160011)),
    }


def _seed_manifest_seeds() -> set[int]:
    # Seeds recorded in *other* experiments' manifests.  This experiment's own
    # manifest documents the fresh eval seeds being verified (not prior usage by
    # another run), so it is excluded — otherwise train-mode writing the manifest
    # would make check #8 flag its own fresh seeds as "historical".
    own = Path("outputs/global_ppo_joint_observation_ablation").resolve()
    seeds = set()
    for path in Path("outputs").glob("*/seed_manifest.csv"):
        try:
            if path.resolve().is_relative_to(own):
                continue
        except Exception:
            pass
        try:
            frame = pd.read_csv(path)
        except Exception:
            continue
        for col in ("environment_seed", "seed", "seed_index"):
            if col in frame.columns:
                seeds |= set(pd.to_numeric(frame[col], errors="coerce").dropna().astype(int))
    return seeds


def _run_checks(cfg: dict) -> dict:
    """The eight pre-registered automated checks.  Returns a dict of results."""
    masks = variant_masks()
    indices = variant_mask_indices()
    result: dict = {}

    # 1. ``full`` mask is bit-identical to the original (unmasked) encoder.
    base_cfg = clone_config(cfg)
    base_cfg["batch"]["enabled"] = True
    base_cfg["batch"]["max_batch_size"] = 4
    base_cfg["experiment"]["warmup_s"] = 0.0
    base_cfg["experiment"]["measurement_s"] = 2.0
    workload = generate_workload_trace(
        260.0, 2.0, base_cfg["workload"]["task_mix"],
        base_cfg["workload"]["slo_s"], 77999)
    sim = SafeReorderGlobalSimulator(base_cfg, workload)
    sim.start()
    task = sim.env.run(until=sim.arrival_store.get())
    full_enc = MaskedGlobalBatchAwareEncoder(base_cfg, "full")
    orig_enc = GlobalBatchAwareEncoder(base_cfg)
    full_state = full_enc.encode(sim, task, 2.0)
    orig_state = orig_enc.encode(sim, task, 2.0)
    full_bit_identical = bool(
        np.array_equal(full_state.node_features, orig_state.node_features)
        and np.array_equal(full_state.critic_features, orig_state.critic_features))
    result["full_mask_bit_identical_to_original"] = full_bit_identical

    # 2. Masked features are always exactly zero (train + test share the same
    #    encoder, so a single post-normalization encode proves both).
    masked_zero = {}
    for variant in ("no_network", "no_compute", "no_queue_load", "no_batch", "no_slo"):
        enc = MaskedGlobalBatchAwareEncoder(base_cfg, variant)
        state = enc.encode(sim, task, 2.0)
        node_idx, glob_idx = indices[variant]
        node_ok = bool(np.all(state.node_features[:, list(node_idx)] == 0.0))
        glob_ok = bool(np.all(state.critic_features[-len(GLOBAL_FEATURE_NAMES):][list(glob_idx)] == 0.0))
        # every kept feature is untouched (non-degenerate zero only where masked)
        kept_node = [i for i in range(len(NODE_FEATURE_NAMES)) if i not in node_idx]
        kept_unchanged = bool(np.array_equal(
            state.node_features[:, kept_node], orig_state.node_features[:, kept_node]))
        masked_zero[variant] = bool(node_ok and glob_ok and kept_unchanged)
    result["masked_features_exactly_zero_train_and_test"] = masked_zero
    result["masked_features_zero_all_pass"] = bool(all(masked_zero.values()))

    # 3. No direct/derived feature leakage: the applied mask is exactly the
    #    dependency closure, no more and no less.
    leakage = {}
    for variant, source in VARIANT_TO_SOURCE.items():
        expected_node = frozenset(n for n in NODE_FEATURE_NAMES if source in DEPENDENCIES[n])
        expected_glob = frozenset(n for n in GLOBAL_FEATURE_NAMES if source in GLOBAL_DEPENDENCIES[n])
        actual_node, actual_glob = masks[variant]
        leakage[variant] = {
            "node_mask_exact": bool(actual_node == expected_node),
            "global_mask_exact": bool(actual_glob == expected_glob),
        }
    result["dependency_closure_exact_per_variant"] = leakage
    result["dependency_closure_all_exact"] = bool(
        all(v["node_mask_exact"] and v["global_mask_exact"] for v in leakage.values()))

    # 4. ``same_sampling_seed_and_off_wrapper_transparent``: the off/enforce
    #    wrappers build their inner PPO with the same sampling seed, and the
    #    "off" wrapper is fully transparent — bit-identical to a bare PPO on a
    #    shared trace (same action sequence, same summary, same generator
    #    state after the same number of draws).  This proves the wrapper never
    #    perturbs the inner PPO's RNG.  (A raw off-vs-enforce action comparison
    #    is NOT valid: in enforce mode the gate may redirect tasks, which
    #    legitimately changes simulator state and hence later observations; the
    #    RNG *stream* is unchanged.)
    seed = 170009
    off_inner = MaskedGlobalBatchAwarePPOPolicy(
        base_cfg, variant="full", checkpoint=FULL_CHECKPOINTS[1],
        sampling_seed=seed + 300000, horizon_s=2.0)
    enf_inner = MaskedGlobalBatchAwarePPOPolicy(
        base_cfg, variant="full", checkpoint=FULL_CHECKPOINTS[1],
        sampling_seed=seed + 300000, horizon_s=2.0)
    off_wrapped = SafetyFilteredPPOPolicy(
        off_inner, TrackedBatchAwareGreedy(), SafetyFilterConfig(mode="off"))
    enf_wrapped = SafetyFilteredPPOPolicy(
        enf_inner, TrackedBatchAwareGreedy(),
        SafetyFilterConfig(mode="enforce", max_normalized_backlog=THRESHOLD))
    same_sampling_seed = bool(
        off_inner.sampling_seed == enf_inner.sampling_seed == seed + 300000)

    # The wrapper invokes the inner PPO exactly once per decision (source-level
    # invariant; keeps the RNG draw count identical across modes).
    wrapper_calls_inner_once = (
        inspect.getsource(SafetyFilteredPPOPolicy.select_node).count(
            "self.ppo.select_node") == 1)

    def _fresh_workload():
        return generate_workload_trace(
            260.0, 2.0, base_cfg["workload"]["task_mix"],
            base_cfg["workload"]["slo_s"], seed)

    bare = GlobalBatchAwarePPOPolicy(
        base_cfg, checkpoint=FULL_CHECKPOINTS[1],
        sampling_seed=seed + 300000, horizon_s=2.0)
    result_bare = SafeReorderGlobalSimulator(
        base_cfg, _fresh_workload(), bare).run(
        260.0, None, LAMBDA_REF_RR, SCENARIO)
    result_off = SafeReorderGlobalSimulator(
        base_cfg, _fresh_workload(), off_wrapped).run(
        260.0, None, LAMBDA_REF_RR, SCENARIO)
    bare_actions = [r["chosen_node_index"] for r in bare.records]
    off_actions = [r["chosen_node_index"] for r in off_inner.records]
    off_bit_identical_to_bare = bool(off_actions == bare_actions)
    summary_identical = bool(all(
        result_off.summary[k] == result_bare.summary[k]
        for k in ("slo_goodput", "violation_rate", "p99_e2e", "max_queue_depth")))
    # Same number of draws + same seed => identical generator state.
    generator_state_consistent = bool(
        len(bare_actions) == len(off_actions)
        and torch.equal(off_inner.generator.get_state(),
                        bare.generator.get_state()))
    result["same_sampling_seed_and_off_wrapper_transparent"] = bool(
        same_sampling_seed and wrapper_calls_inner_once
        and off_bit_identical_to_bare and summary_identical
        and generator_state_consistent)

    # 5. All policies share the same trace (asserted structurally: the run cell
    #    generates the trace once per (rate, seed); verified end-to-end here by
    #    recomputing the same hash twice).
    workload2, network2, compute2 = _trace(base_cfg, 260.0, 170001)
    h1 = _trace_hash(workload2, network2, compute2)
    workload3, network3, compute3 = _trace(base_cfg, 260.0, 170001)
    h2 = _trace_hash(workload3, network3, compute3)
    result["shared_trace_deterministic_per_cell"] = bool(h1 == h2)

    # 6. No optimizer.step / backward / zero_grad anywhere on the evaluation
    #    call path: the masked encoder's encode (the only code this runner adds
    #    to the eval path), the frozen policy select_node, the safety-filter
    #    select_node, and the filter evaluate are all pure-forward/read-only.
    eval_src = "\n".join([
        inspect.getsource(MaskedGlobalBatchAwareEncoder.encode),
        inspect.getsource(GlobalBatchAwarePPOPolicy.select_node),
        inspect.getsource(SafetyFilteredPPOPolicy.select_node),
        inspect.getsource(QueueLyapunovSafetyFilter.evaluate),
    ])
    no_optimizer_step = (
        "optimizer.step" not in eval_src
        and ".backward(" not in eval_src
        and "zero_grad" not in eval_src)
    result["no_optimizer_step_in_eval_path"] = no_optimizer_step

    # 7. Different environment seed -> different trace.
    workload4, network4, compute4 = _trace(base_cfg, 260.0, 170002)
    h3 = _trace_hash(workload4, network4, compute4)
    result["different_seed_different_trace"] = bool(h1 != h3)

    # 8. Fresh test seeds are disjoint from all training/historical seeds.
    known = _known_seed_sets()
    known |= {"seed_manifests_on_disk": _seed_manifest_seeds()}
    fresh = set(FRESH_SEEDS)
    overlaps = {name: sorted(fresh & seeds) for name, seeds in known.items()
                if fresh & seeds}
    result["fresh_seeds_disjoint_from_historical"] = not overlaps
    result["fresh_seed_overlaps"] = overlaps

    result["all_checks_pass"] = bool(
        full_bit_identical
        and result["masked_features_zero_all_pass"]
        and result["dependency_closure_all_exact"]
        and result["same_sampling_seed_and_off_wrapper_transparent"]
        and result["shared_trace_deterministic_per_cell"]
        and no_optimizer_step
        and result["different_seed_different_trace"]
        and result["fresh_seeds_disjoint_from_historical"])
    return result


# --------------------------------------------------------------------------- #
# Checkpoint / resume (atomic writes, fingerprint skip, deterministic restore)
# --------------------------------------------------------------------------- #
def _checkpoint_path(output: Path, variant: str, replica: int) -> Path:
    return output / "checkpoints" / \
        f"ablation_{variant}_replica_{replica}_horizon_{TRAIN_ROLLOUTS}.pt"


def _resume_path(output: Path, variant: str, replica: int) -> Path:
    return output / "checkpoints" / \
        f"ablation_{variant}_replica_{replica}_resume.pt"


def _train_shard_path(output: Path, variant: str, replica: int) -> Path:
    return output / "training_shards" / f"{variant}_replica_{replica}.csv"


def _eval_shard_path(output: Path, rate: float, seed: int) -> Path:
    return output / "eval_shards" / f"cell_{rate:.0f}_{seed}.csv"


def _config_fingerprint(cfg: dict) -> str:
    """Hash of everything that must match for a checkpoint/shard to be reusable.

    Captures the frozen PPO/reward/batch config, the full mask table, and the
    training/evaluation protocol constants.  A change to any of these invalidates
    existing checkpoints and shards (forcing a re-run rather than a silent reuse).
    """
    digest = hashlib.sha256()
    digest.update(json.dumps(cfg.get("ppo", {}), sort_keys=True, default=str).encode())
    digest.update(json.dumps(cfg.get("reward", {}), sort_keys=True, default=str).encode())
    digest.update(json.dumps(cfg.get("batch", {}), sort_keys=True, default=str).encode())
    for variant in VARIANTS:
        node, glob = variant_masks()[variant]
        digest.update(f"{variant}|{sorted(node)}|{sorted(glob)}\n".encode())
    digest.update(
        f"{TRAIN_SCENARIO}|{TRAIN_RATE}|{TRAIN_ROLLOUTS}|{TRAIN_SEED_START}\n".encode())
    digest.update(json.dumps(INITIALIZATION_SEEDS, sort_keys=True).encode())
    digest.update(f"{list(RATES)}|{list(FRESH_SEEDS)}|{WARMUP_S}|{MEASUREMENT_S}|{DURATION}\n".encode())
    return digest.hexdigest()[:16]


def _atomic_torch_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _atomic_write_text(text: str, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(text, encoding="utf-8")
    tmp.replace(path)


# --------------------------------------------------------------------------- #
# Training (from-scratch, frozen protocol replicated per ablated variant)
# --------------------------------------------------------------------------- #
def train_variant(config: dict, variant: str, replica: int, output: Path,
                  fingerprint: str) -> pd.DataFrame:
    """Train one (variant, replica) from scratch, resuming from a partial state
    when an interrupted run left a fingerprint-matching resume checkpoint.

    Returns the full (variant, replica) training curve (rollouts 1..TRAIN_ROLLOUTS)
    from the shard.  Checkpoints are written atomically (temp file + replace), so
    an interruption never leaves a half-written file.
    """
    final_path = _checkpoint_path(output, variant, replica)
    resume_path = _resume_path(output, variant, replica)
    shard_path = _train_shard_path(output, variant, replica)

    # Already complete + fingerprint matches -> reuse the shard.
    if final_path.exists():
        try:
            payload = torch.load(final_path, map_location="cpu", weights_only=False)
            if payload.get("fingerprint") == fingerprint and shard_path.exists():
                return pd.read_csv(shard_path)
        except Exception:
            pass

    trainer = MaskedGlobalBatchAwarePPOTrainer(
        config, variant=variant, seed=INITIALIZATION_SEEDS[replica])

    rows = []
    start_rollout = 1
    if resume_path.exists():
        try:
            state = torch.load(resume_path, map_location="cpu", weights_only=False)
            if state.get("fingerprint") == fingerprint:
                resume_n = int(state["rollout_index"])
                shard_rows = pd.read_csv(shard_path).to_dict("records") \
                    if shard_path.exists() else []
                # The shard is written before the resume checkpoint, so it can be
                # at most one rollout ahead; reconcile to the checkpointed state.
                rows = [r for r in shard_rows if int(r["rollout"]) <= resume_n]
                if len(rows) == resume_n:
                    trainer.model.load_state_dict(state["model"])
                    trainer.optimizer.load_state_dict(state["optimizer"])
                    trainer.total_steps = int(state["total_steps"])
                    trainer.rng.bit_generator.state = state["generator_state"]
                    np.random.set_state(state["numpy_rng_state"])
                    torch.set_rng_state(state["torch_rng_state"])
                    start_rollout = resume_n + 1
                    print(f"  {variant}/replica {replica}: resuming from rollout "
                          f"{start_rollout}/{TRAIN_ROLLOUTS}", flush=True)
                else:
                    # Training curve lost/incomplete (shard has fewer rows than the
                    # checkpoint claims) -> restart this unit from scratch.
                    print(f"  {variant}/replica {replica}: shard incomplete "
                          f"({len(rows)}/{resume_n} rows) -> restarting from scratch",
                          flush=True)
                    start_rollout, rows = 1, []
        except Exception:
            start_rollout, rows = 1, []

    for rollout_index in range(start_rollout, TRAIN_ROLLOUTS + 1):
        workload_seed = TRAIN_SEED_START + rollout_index - 1
        rollout = trainer.collect(
            TRAIN_SCENARIO, TRAIN_RATE, workload_seed, workload_seed + 100000)
        update = trainer.update(rollout)
        trainer.total_steps += len(rollout.actions)
        rows.append({
            "variant": variant, "replica": replica,
            "initialization_seed": INITIALIZATION_SEEDS[replica],
            "rollout": rollout_index, "workload_seed": workload_seed,
            "total_steps": trainer.total_steps, "rollout_steps": len(rollout.actions),
            "training_episodic_return": float(rollout.rewards.sum()),
            "mean_reward": float(rollout.rewards.mean()),
            "holding_cost_per_step": rollout.holding_cost / len(rollout.actions),
            "deadline_miss_rate": rollout.deadline_misses / len(rollout.actions),
            "mean_delta_t": float(rollout.delta_ts.mean()), **update,
        })
        if rollout_index % 12 == 0 or rollout_index == TRAIN_ROLLOUTS:
            print(f"  {variant}/replica {replica}: rollout {rollout_index}/{TRAIN_ROLLOUTS} "
                  f"reward={rows[-1]['mean_reward']:.5f} entropy={update['entropy']:.4f}",
                  flush=True)
        # Persist the training curve incrementally (atomic), then the resume
        # state.  Shard first so it is always >= the resume checkpoint's
        # ``rollout_index``; resume reconciles any one-ahead shard.
        _atomic_write_text(pd.DataFrame(rows).to_csv(index=False), shard_path)
        # Periodic atomic resume state (an interruption loses at most one rollout).
        _atomic_torch_save({
            "model": copy.deepcopy(trainer.model.state_dict()),
            "optimizer": copy.deepcopy(trainer.optimizer.state_dict()),
            "rollout_index": rollout_index,
            "total_steps": trainer.total_steps,
            "numpy_rng_state": np.random.get_state(),
            "generator_state": trainer.rng.bit_generator.state,
            "torch_rng_state": torch.get_rng_state(),
            "fingerprint": fingerprint,
        }, resume_path)

    frame = pd.DataFrame(rows)
    _atomic_write_text(frame.to_csv(index=False), shard_path)

    # Final (eval-facing) checkpoint, atomic.
    _atomic_torch_save({
        "model": copy.deepcopy(trainer.model.state_dict()),
        "variant": variant, "replica": replica, "horizon": TRAIN_ROLLOUTS,
        "checkpoint_type": "fixed_horizon_ablation",
        "initialization_seed": INITIALIZATION_SEEDS[replica],
        "node_zero_feature_names": sorted(variant_masks()[variant][0]),
        "global_zero_feature_names": sorted(variant_masks()[variant][1]),
        "ppo": copy.deepcopy(config["ppo"]),
        "fingerprint": fingerprint,
    }, final_path)
    return frame


# --------------------------------------------------------------------------- #
# Evaluation
# --------------------------------------------------------------------------- #
def _ppo_policy(cfg: dict, variant: str, replica: int, checkpoint: Path,
                mode: str, seed: int) -> SafetyFilteredPPOPolicy:
    inner = MaskedGlobalBatchAwarePPOPolicy(
        cfg, variant=variant, checkpoint=checkpoint, deterministic=False,
        sampling_seed=seed + 300000, horizon_s=DURATION)
    thresholds = {"max_normalized_backlog": THRESHOLD} if mode == "enforce" else {}
    return SafetyFilteredPPOPolicy(
        inner, TrackedBatchAwareGreedy(), SafetyFilterConfig(mode=mode, **thresholds))


def _run_sim(cfg, workload, policy, network, compute, rate):
    simulator = SafeReorderGlobalSimulator(cfg, workload, policy, network, compute)
    return simulator.run(rate, None, LAMBDA_REF_RR, SCENARIO)


def _row(result, policy, meta: dict, cfg: dict) -> dict:
    summary = dict(result.summary)
    summary.pop("policy", None)
    decision = (_decision_metrics(policy.decision_log)
                if isinstance(policy, SafetyFilteredPPOPolicy)
                else {key: np.nan for key in DECISION_METRICS})
    return {
        **summary, **meta,
        "episodic_return": (-float(cfg["reward"]["alpha"]) * result.holding_cost
                            - float(cfg["reward"]["beta"]) * result.deadline_misses),
        **decision,
    }


def _run_cell(cfg: dict, checkpoints: dict[str, dict[int, Path]],
              rate: float, seed: int) -> list[dict]:
    """One (rate, seed) cell: 1 baseline + 6 variants x 3 replicas x 2 modes.

    The workload/network/compute trace is generated once and shared by every
    variant/replica/mode (strictly identical within the cell).
    """
    workload, network, compute = _trace(cfg, rate, seed)
    trace_hash = _trace_hash(workload, network, compute)
    rows = []
    baseline = TrackedBatchAwareGreedy()
    result = _run_sim(cfg, workload, baseline, network, compute, rate)
    rows.append(_row(result, baseline, {
        "variant": "batch_aware_greedy", "mode": "baseline", "replica": np.nan,
        "arrival_rate": rate, "environment_seed": seed, "trace_hash": trace_hash,
    }, cfg))
    for variant in VARIANTS:
        for replica in REPLICAS:
            for mode in MODES:
                policy = _ppo_policy(
                    cfg, variant, replica, checkpoints[variant][replica], mode, seed)
                result = _run_sim(cfg, workload, policy, network, compute, rate)
                rows.append(_row(result, policy, {
                    "variant": variant, "mode": mode, "replica": replica,
                    "arrival_rate": rate, "environment_seed": seed,
                    "trace_hash": trace_hash,
                }, cfg))
    return rows


# --------------------------------------------------------------------------- #
# Evaluation cell shards (resumable; one atomic shard per (rate, seed))
# --------------------------------------------------------------------------- #
def _save_eval_shard(shard: Path, rows: list[dict], rate: float, seed: int,
                     trace_hash: str, fingerprint: str) -> None:
    _atomic_write_text(pd.DataFrame(rows).to_csv(index=False), shard)
    meta = shard.with_name(shard.name + ".meta.json")
    _atomic_write_text(json.dumps({
        "arrival_rate": rate, "environment_seed": seed,
        "trace_hash": trace_hash, "fingerprint": fingerprint,
        "n_rows": len(rows),
    }, sort_keys=True), meta)


def _eval_shard_complete(cfg: dict, shard: Path, rate: float, seed: int,
                         fingerprint: str) -> bool:
    """A shard is reusable only if it has exactly EXPECTED_CELL_ROWS, its stored
    trace hash matches the deterministic (rate, seed) trace, and the config/
    mask fingerprint matches."""
    meta = shard.with_name(shard.name + ".meta.json")
    if not (shard.exists() and meta.exists()):
        return False
    try:
        info = json.loads(meta.read_text(encoding="utf-8"))
    except Exception:
        return False
    if info.get("fingerprint") != fingerprint:
        return False
    if int(info.get("n_rows", -1)) != EXPECTED_CELL_ROWS:
        return False
    workload, network, compute = _trace(cfg, rate, seed)
    if info.get("trace_hash") != _trace_hash(workload, network, compute):
        return False
    try:
        return len(pd.read_csv(shard)) == EXPECTED_CELL_ROWS
    except Exception:
        return False


# --------------------------------------------------------------------------- #
# Statistics (crossed hierarchical bootstrap, variant vs full)
# --------------------------------------------------------------------------- #
def _cells(raw: pd.DataFrame, mode: str, variant: str, rate: float, metric: str) -> dict:
    group = raw[(raw.mode == mode) & (raw.variant == variant)
                & (raw.arrival_rate == rate)]
    return {(int(r.replica), int(r.environment_seed)): float(getattr(r, metric))
            for r in group.itertuples()}


def _hierarchical_paired_ci(left_cells: dict, right_cells: dict,
                            replicas: list[int], seeds: list[int]) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    diffs = np.empty(BOOTSTRAP_ITERS, dtype=float)
    for it in range(BOOTSTRAP_ITERS):
        rs = rng.choice(replicas, size=len(replicas), replace=True)
        ss = rng.choice(seeds, size=len(seeds), replace=True)
        acc = 0.0
        for r in rs:
            for s in ss:
                acc += left_cells[(r, s)] - right_cells[(r, s)]
        diffs[it] = acc / (len(rs) * len(ss))
    return {
        "mean_diff": float(diffs.mean()),
        "ci95_low": float(np.percentile(diffs, 2.5)),
        "ci95_high": float(np.percentile(diffs, 97.5)),
    }


def _hierarchical_mean_ci(cells: dict, replicas: list[int], seeds: list[int]) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_ITERS, dtype=float)
    for it in range(BOOTSTRAP_ITERS):
        rs = rng.choice(replicas, size=len(replicas), replace=True)
        ss = rng.choice(seeds, size=len(seeds), replace=True)
        acc = 0.0
        for r in rs:
            for s in ss:
                acc += cells[(r, s)]
        means[it] = acc / (len(rs) * len(ss))
    return {
        "mean": float(means.mean()),
        "ci95_low": float(np.percentile(means, 2.5)),
        "ci95_high": float(np.percentile(means, 97.5)),
    }


def _variant_vs_full_bootstrap(raw: pd.DataFrame, mode: str) -> pd.DataFrame:
    replicas = sorted(int(r) for r in raw.replica.dropna().unique())
    seeds = sorted(int(s) for s in raw.environment_seed.unique())
    rows = []
    for rate in RATES:
        for variant in VARIANTS:
            if variant == "full":
                continue
            for metric in ALL_METRICS:
                left = _cells(raw, mode, variant, rate, metric)
                right = _cells(raw, mode, "full", rate, metric)
                ci = _hierarchical_paired_ci(left, right, replicas, seeds)
                rows.append({"arrival_rate": rate, "mode": mode, "variant": variant,
                             "metric": metric, **ci, "iters": BOOTSTRAP_ITERS,
                             "rng_seed": BOOTSTRAP_SEED})
    frame = pd.DataFrame(rows)
    if not frame.empty:
        frame["significant"] = np.sign(frame.ci95_low) == np.sign(frame.ci95_high)
    return frame


def _seed_bootstrap_mean_ci(values) -> dict:
    """Bootstrap the mean of per-seed values (resample seeds with replacement).

    Used for the BatchAwareGreedy baseline, which has exactly one run per
    environment seed (10 independent cells), not a replica x seed hierarchy.
    """
    per_seed = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if per_seed.size == 0:
        return {"mean": np.nan, "ci95_low": np.nan, "ci95_high": np.nan}
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    means = np.empty(BOOTSTRAP_ITERS, dtype=float)
    for it in range(BOOTSTRAP_ITERS):
        idx = rng.integers(0, per_seed.size, size=per_seed.size)
        means[it] = per_seed[idx].mean()
    return {"mean": float(means.mean()),
            "ci95_low": float(np.percentile(means, 2.5)),
            "ci95_high": float(np.percentile(means, 97.5))}


def _per_variant_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Variant x mode x rate summary.

    PPO variants: the overall interval is a replica x environment-seed crossed
    hierarchical bootstrap (30 runs are NOT treated as 30 independent samples).
    BatchAwareGreedy: bootstrap over its 10 environment seeds.
    """
    replicas = sorted(int(r) for r in raw.replica.dropna().unique())
    seeds = sorted(int(s) for s in raw.environment_seed.unique())
    rows = []
    for (variant, mode, rate), group in raw.groupby(
            ["variant", "mode", "arrival_rate"], sort=False):
        row = {"variant": variant, "mode": mode, "arrival_rate": rate,
               "n_runs": int(len(group)),
               "n_seeds": int(group.environment_seed.nunique()),
               "n_replicas": int(group.replica.nunique()) if group.replica.notna().any() else 0}
        for metric in COMPARISON_METRICS:
            if variant == "batch_aware_greedy":
                ci = _seed_bootstrap_mean_ci(group[metric])
            else:
                cells = _cells(raw, mode, variant, rate, metric)
                ci = _hierarchical_mean_ci(cells, replicas, seeds)
            row[f"{metric}_mean"] = ci["mean"]
            row[f"{metric}_ci95_low"] = ci["ci95_low"]
            row[f"{metric}_ci95_high"] = ci["ci95_high"]
        rows.append(row)
    return pd.DataFrame(rows)


def _per_replica_summary(raw: pd.DataFrame) -> pd.DataFrame:
    """Variant x mode x rate x replica summary over the 10 environment seeds."""
    rows = []
    for (variant, mode, rate, replica), group in raw.groupby(
            ["variant", "mode", "arrival_rate", "replica"], sort=False, dropna=False):
        row = {"variant": variant, "mode": mode, "arrival_rate": rate,
               "replica": replica,
               "n_seeds": int(group.environment_seed.nunique())}
        for metric in REPLICA_METRICS:
            mean, half = _mean_ci(group[metric])
            row[f"{metric}_mean"] = mean
            row[f"{metric}_ci95_low"] = (mean - half) if np.isfinite(mean) else np.nan
            row[f"{metric}_ci95_high"] = (mean + half) if np.isfinite(mean) else np.nan
        rows.append(row)
    return pd.DataFrame(rows)


def _disaster_counts(raw: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (variant, mode, replica, rate), group in raw.groupby(
            ["variant", "mode", "replica", "arrival_rate"], sort=False, dropna=False):
        second = int((group.p99_e2e >= SECOND_LEVEL_P99_S).sum())
        explosion = int((group.max_queue_depth >= QUEUE_EXPLOSION_DEPTH).sum())
        rows.append({
            "variant": variant, "mode": mode, "replica": replica,
            "arrival_rate": rate, "n_runs": int(len(group)),
            "second_level_p99_count": second, "queue_explosion_count": explosion,
            "disaster_count": int(((group.p99_e2e >= SECOND_LEVEL_P99_S)
                                   | (group.max_queue_depth >= QUEUE_EXPLOSION_DEPTH)).sum()),
        })
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Plots
# --------------------------------------------------------------------------- #
VARIANT_LABELS = {
    "full": "full", "no_network": "no network", "no_compute": "no compute",
    "no_queue_load": "no queue/load", "no_batch": "no batch", "no_slo": "no SLO",
    "batch_aware_greedy": "BatchAwareGreedy",
}
VARIANT_COLORS = {
    "full": "#2e7d32", "no_network": "#ef5350", "no_compute": "#ffa726",
    "no_queue_load": "#ab47bc", "no_batch": "#26c6da", "no_slo": "#8d6e63",
    "batch_aware_greedy": "#9e9e9e",
}


def _variant_curve(raw: pd.DataFrame, variant: str, mode: str, metric: str) -> dict:
    replicas = sorted(int(r) for r in raw.replica.dropna().unique())
    seeds = sorted(int(s) for s in raw.environment_seed.unique())
    loads, means, lows, highs = [], [], [], []
    for rate in RATES:
        if variant == "batch_aware_greedy":
            group = raw[(raw.variant == variant) & (raw.arrival_rate == rate)]
            ci = _seed_bootstrap_mean_ci(group[metric])
            loads.append(rate); means.append(ci["mean"])
            lows.append(ci["ci95_low"]); highs.append(ci["ci95_high"])
        else:
            cells = _cells(raw, mode, variant, rate, metric)
            ci = _hierarchical_mean_ci(cells, replicas, seeds)
            loads.append(rate); means.append(ci["mean"])
            lows.append(ci["ci95_low"]); highs.append(ci["ci95_high"])
    return {"loads": loads, "means": means, "lows": lows, "highs": highs}


def _plot_variants(raw: pd.DataFrame, mode: str, metric: str, title: str,
                   ylabel: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for variant in VARIANTS:
        curve = _variant_curve(raw, variant, mode, metric)
        ax.plot(curve["loads"], curve["means"], color=VARIANT_COLORS[variant],
                marker="o", label=VARIANT_LABELS[variant],
                linewidth=2.4 if variant == "full" else 1.4)
        ax.fill_between(curve["loads"], curve["lows"], curve["highs"],
                        color=VARIANT_COLORS[variant], alpha=0.14)
    base = _variant_curve(raw, "batch_aware_greedy", "", metric)
    ax.plot(base["loads"], base["means"], color=VARIANT_COLORS["batch_aware_greedy"],
            marker="s", linestyle="--", label="BatchAwareGreedy", linewidth=1.4)
    ax.set_xlabel("arrival rate (tasks/s)")
    ax.set_ylabel(ylabel)
    ax.set_title(f"{title} ({mode})")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=7.5, ncol=2, frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Manifests
# --------------------------------------------------------------------------- #
def _write_manifests(output: Path, cfg: dict, resolved: dict) -> dict:
    masks = variant_masks()
    indices = variant_mask_indices()
    mask_manifest = {
        variant: {
            "node_feature_names_to_zero": sorted(node),
            "global_feature_names_to_zero": sorted(glob),
            "node_feature_indices_to_zero": list(indices[variant][0]),
            "global_feature_indices_to_zero": list(indices[variant][1]),
        }
        for variant, (node, glob) in masks.items()
    }
    closure = {
        "node": {n: sorted(DEPENDENCIES[n]) for n in NODE_FEATURE_NAMES},
        "global": {n: sorted(GLOBAL_DEPENDENCIES[n]) for n in GLOBAL_FEATURE_NAMES},
    }
    manifest = {
        "experiment": "global_ppo_joint_observation_ablation",
        "variants": list(VARIANTS),
        "node_feature_names": list(NODE_FEATURE_NAMES),
        "global_feature_names": list(GLOBAL_FEATURE_NAMES),
        "sources": ["network", "compute", "queue_load", "batch", "slo"],
        "dependency_closure": closure,
        "masks": mask_manifest,
        "masking_mechanism": (
            "fixed keep-mask applied AFTER normalization (zeroing masked columns), "
            "identical in train and test; architecture (node 30 / critic 277) and "
            "parameter scale unchanged; a feature is zeroed iff its dependency set "
            "contains the ablated source (full derivation closure)"),
        "full_checkpoints": {str(r): str(p) for r, p in FULL_CHECKPOINTS.items()},
        "training_protocol": {
            "scenario": TRAIN_SCENARIO, "arrival_rate": TRAIN_RATE,
            "rollouts": TRAIN_ROLLOUTS, "train_seed_start": TRAIN_SEED_START,
            "initialization_seeds": INITIALIZATION_SEEDS,
            "reference_checkpoint": str(REFERENCE_CHECKPOINT),
            "full_reuses_frozen_checkpoints": True,
            "ablated_variants_trained_from_scratch": True,
        },
        "evaluation_protocol": {
            "scenario": SCENARIO, "rates": list(RATES),
            "warmup_s": WARMUP_S, "measurement_s": MEASUREMENT_S,
            "duration_s": DURATION, "windows": WINDOWS,
            "fresh_environment_seeds": list(FRESH_SEEDS),
            "seed_derivation": "disturbance = env_seed + 200000, PPO sampling = env_seed + 300000",
            "modes": list(MODES), "primary_causal_mode": "off",
        },
        "bootstrap": {"iters": BOOTSTRAP_ITERS, "seed": BOOTSTRAP_SEED},
    }
    (output / "observation_ablation_manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True), encoding="utf-8")

    checkpoint_rows = []
    for variant in VARIANTS:
        for replica in REPLICAS:
            if variant == "full":
                path = FULL_CHECKPOINTS[replica]
            else:
                path = output / "checkpoints" / \
                    f"ablation_{variant}_replica_{replica}_horizon_{TRAIN_ROLLOUTS}.pt"
            checkpoint_rows.append({
                "variant": variant, "replica": replica, "checkpoint": str(path),
                "sha256": file_sha256(path) if path.exists() else "",
                "trained_from_scratch": variant != "full",
                "exists": bool(path.exists()),
            })
    pd.DataFrame(checkpoint_rows).to_csv(output / "checkpoint_manifest.csv", index=False)

    seed_manifest = pd.DataFrame([{
        "seed_index": index + 1, "environment_seed": seed,
        "disturbance_seed": seed + 200000, "ppo_sampling_seed": seed + 300000,
    } for index, seed in enumerate(FRESH_SEEDS)])
    seed_manifest.to_csv(output / "seed_manifest.csv", index=False)

    config_source = {
        "scenario": SCENARIO, "arrival_rates_tasks_per_second": list(RATES),
        "warmup_s": WARMUP_S, "measurement_s": MEASUREMENT_S, "duration_s": DURATION,
        "network_window": WINDOWS["network"], "compute_window": WINDOWS["compute"],
        "lambda_ref_rr": LAMBDA_REF_RR,
        "safety_gate": {"mode": "enforce", "max_normalized_backlog": THRESHOLD,
                        "max_delta_L": None, "min_slo_slack": None,
                        "fallback": "lowest_batch_aware_greedy_cost_safe_node",
                        "threshold_adjustable": False,
                        "gate_reads_full_queue_and_slo_independent_of_mask": True},
        "variants": list(VARIANTS),
        "fresh_environment_seeds": list(FRESH_SEEDS),
        "bootstrap": {"iters": BOOTSTRAP_ITERS, "seed": BOOTSTRAP_SEED},
        "forbidden_modifications": [
            "reward", "action space", "training budget", "PPO hyper-parameters",
            "SafeBatchReorderHeuristic", "safety gate threshold", "BatchAwareGreedy fallback",
        ],
    }
    (output / "experiment_config.json").write_text(
        json.dumps(config_source, indent=2, sort_keys=True), encoding="utf-8")
    (output / "resolved_config.json").write_text(
        json.dumps(resolved, indent=2, sort_keys=True, default=str), encoding="utf-8")
    return manifest


# --------------------------------------------------------------------------- #
# Smoke run (fast; no full training)
# --------------------------------------------------------------------------- #
def _smoke_check(base_cfg: dict, output: Path) -> dict:
    cfg = _resolved_config(base_cfg)
    cfg["experiment"]["warmup_s"] = 1.0
    cfg["experiment"]["measurement_s"] = 3.0
    checks = _run_checks(base_cfg)

    # Tiny end-to-end: a masked policy (random-init model) must run off+enforce
    # and finish a full Combined episode.  Masked-feature-zeroing is already
    # asserted by check #2 on the *same* encoder used by select_node, so no
    # separate rollout probe is needed here.
    smoke_cfg = clone_config(cfg)
    smoke_cfg["experiment"]["warmup_s"] = 1.0
    smoke_cfg["experiment"]["measurement_s"] = 3.0
    duration = 4.0
    seed = FRESH_SEEDS[0]
    workload = generate_workload_trace(
        260.0, duration, smoke_cfg["workload"]["task_mix"],
        smoke_cfg["workload"]["slo_s"], seed)
    network, compute, _ = build_scenario(smoke_cfg, SCENARIO, seed + 200000, WINDOWS)
    e2e = {}
    for variant in ("full", "no_network", "no_batch"):
        inner = MaskedGlobalBatchAwarePPOPolicy(
            smoke_cfg, variant=variant, checkpoint=None, deterministic=False,
            sampling_seed=seed + 300000, horizon_s=duration)
        wrapped = SafetyFilteredPPOPolicy(
            inner, TrackedBatchAwareGreedy(),
            SafetyFilterConfig(mode="enforce", max_normalized_backlog=THRESHOLD))
        result = _run_sim(smoke_cfg, workload, wrapped, network, compute, 260.0)
        e2e[variant] = {
            "ran": True,
            "n_decisions": len(inner.records),
            "slo_goodput": float(result.summary["slo_goodput"]),
            "violation_rate": float(result.summary["violation_rate"]),
        }

    smoke_ok = bool(checks["all_checks_pass"] and all(e2e[v]["ran"] for v in e2e))
    report = {
        "automated_checks": checks,
        "tiny_end_to_end_per_variant": e2e,
        "smoke_pass": smoke_ok,
    }
    (output / "smoke_check.json").write_text(
        json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
    return report


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #
def _report(output: Path, raw: pd.DataFrame, bootstrap: pd.DataFrame,
            per_variant: pd.DataFrame, per_replica: pd.DataFrame,
            disaster: pd.DataFrame, config_source: dict,
            smoke: dict | None) -> None:
    primary = bootstrap[(bootstrap.mode == "off")
                        & (bootstrap.metric.isin(PRIMARY_METRICS))]
    enforce = bootstrap[bootstrap.mode == "enforce"]

    off_summary = per_variant[per_variant.mode == "off"]
    report_cols = ["variant", "arrival_rate", "slo_goodput_mean",
                   "violation_rate_mean", "p99_e2e_mean", "mean_queue_depth_mean",
                   "max_queue_depth_mean"]

    report = f"""# Global PPO joint-observation ablation (Combined)

## Verdict

This experiment isolates the contribution of each jointly-observed information
class (Network, Compute, Queue/Load, Batch, SLO) to Global PPO in the Combined
dynamic environment. Six observation variants — ``full`` and five single-source
ablations — are trained from scratch (except ``full``, which reuses the three
frozen checkpoints) and evaluated at 240/260/280/300 tasks/s with 10 fresh
environment seeds.

## Causal framing (read carefully)

- **PPO ``off`` is the primary causal comparison** for the observation-ablation
  question: how much each observation class contributes to *Global PPO's*
  routing, with no external safety gate.
- **``enforce`` (PPO + gate) is the final hybrid-system comparison**, not the
  ablation comparison.
- **The safety gate reads full Queue/SLO state independently of the observation
  mask.** Its performance therefore cannot be used as evidence for (or against)
  the PPO joint-observation contribution — the gate can mask an observation
  deficit by overriding unsafe PPO actions. Only ``off`` isolates the
  observation contribution.

## Frozen protocol

- Variants: {list(VARIANTS)}.
- Masking: fixed keep-mask applied **after** normalization (masked features are
  exactly zero), identical in training and inference, architecture unchanged.
- Training (ablated variants, from scratch): Static-260, {TRAIN_ROLLOUTS} rollouts,
  workload seeds {TRAIN_SEED_START}-{TRAIN_SEED_START + TRAIN_ROLLOUTS - 1},
  initialization seeds {INITIALIZATION_SEEDS}, PPO hyper-parameters from
  ``{REFERENCE_CHECKPOINT}``.
- ``full`` reuses `outputs/global_ppo_training_horizon_scan/replica_{{1,2,3}}_horizon_72.pt`.
- Evaluation: Combined, rates {list(RATES)}, warmup {WARMUP_S}s / measurement
  {MEASUREMENT_S}s, windows {WINDOWS['network']}; 10 fresh seeds {list(FRESH_SEEDS)}.
- Statistics: paired replica x seed crossed hierarchical bootstrap,
  {BOOTSTRAP_ITERS} iters, seed {BOOTSTRAP_SEED}.

```json
{json.dumps(config_source, indent=2, sort_keys=True)}
```

## Per-variant summary, PPO off (hierarchical crossed bootstrap over replicas x seeds)

{_markdown(off_summary[off_summary.arrival_rate.isin(RATES)][report_cols])}

## Primary ablation: PPO off, variant minus full (hierarchical crossed bootstrap)

{_markdown(primary[["arrival_rate", "variant", "metric", "mean_diff",
    "ci95_low", "ci95_high", "significant"]])}

## Secondary: PPO+gate enforce, variant minus full (hybrid-system comparison)

{_markdown(enforce[["arrival_rate", "variant", "metric", "mean_diff",
    "ci95_low", "ci95_high", "significant"]])}

## Per-replica summary, PPO off (mean over 10 seeds per replica)

{_markdown(per_replica[(per_replica.mode == "off") &
    per_replica.arrival_rate.isin(RATES)])}

## Disaster / second-level tail counts (per seed, absolute markers)

- second-level P99 = `p99_e2e >= {SECOND_LEVEL_P99_S}s`; queue explosion =
  `max_queue_depth >= {QUEUE_EXPLOSION_DEPTH}`.

{_markdown(disaster)}

## Interpretation

A positive `mean_diff` on `slo_goodput` (or negative on `violation_rate`) means
removing that observation class *hurts* performance, i.e. the class contributes.
`significant` = the bootstrap 95% CI excludes zero. Use the **PPO ``off``** rows
for the observation-ablation claim; the ``enforce`` rows describe the final
hybrid system, where the gate's full Queue/SLO state can override the ablated
policy.

## Smoke test

```json
{json.dumps(smoke, indent=2, sort_keys=True) if smoke else "{}"}
```
"""
    (output / "report.md").write_text(report, encoding="utf-8")


# --------------------------------------------------------------------------- #
# Main runner
# --------------------------------------------------------------------------- #
def _checkpoints_for_eval(output: Path) -> dict[str, dict[int, Path]]:
    checkpoints = {"full": dict(FULL_CHECKPOINTS)}
    for variant in ("no_network", "no_compute", "no_queue_load", "no_batch", "no_slo"):
        checkpoints[variant] = {}
        for replica in REPLICAS:
            path = output / "checkpoints" / \
                f"ablation_{variant}_replica_{replica}_horizon_{TRAIN_ROLLOUTS}.pt"
            if not path.exists():
                raise FileNotFoundError(
                    f"missing ablated checkpoint {path}; run --mode train first")
            checkpoints[variant][replica] = path
    return checkpoints


def run(base_config: dict, output_dir: str, mode: str = "check") -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    config, _ = _experiment_config(base_config, REFERENCE_CHECKPOINT)

    if mode == "check":
        checks = _run_checks(config)
        (output / "automated_checks.json").write_text(
            json.dumps(checks, indent=2, sort_keys=True), encoding="utf-8")
        return {"mode": mode, "all_checks_pass": checks["all_checks_pass"],
                "checks": checks}

    if mode == "smoke":
        report = _smoke_check(config, output)
        return {"mode": mode, "smoke_pass": report["smoke_pass"]}

    resolved = _resolved_config(config)
    _write_manifests(output, config, resolved)

    if mode == "train":
        fingerprint = _config_fingerprint(config)
        training_frames = []
        for variant in ("no_network", "no_compute", "no_queue_load", "no_batch", "no_slo"):
            for replica in REPLICAS:
                print(f"Training {variant}/replica {replica}", flush=True)
                training_frames.append(
                    train_variant(config, variant, replica, output, fingerprint))
        training = pd.concat(training_frames, ignore_index=True)
        # Dedup by (variant, replica, rollout) so an interrupted re-run never
        # duplicates rows when merging shards.
        training = training.drop_duplicates(
            subset=["variant", "replica", "rollout"]).sort_values(
                ["variant", "replica", "rollout"]).reset_index(drop=True)
        training.to_csv(output / "training_curve.csv", index=False)
        n_checkpoints = int(training.drop_duplicates(["variant", "replica"]).shape[0])
        return {"mode": mode, "variants_trained": 5, "replicas": 3,
                "checkpoints": n_checkpoints}

    if mode == "evaluate":
        checkpoints = _checkpoints_for_eval(output)
        cfg = _resolved_config(config)
        cfg["experiment"]["warmup_s"] = WARMUP_S
        cfg["experiment"]["measurement_s"] = MEASUREMENT_S
        fingerprint = _config_fingerprint(config)
        rows = []
        reused = 0
        total = len(RATES) * len(FRESH_SEEDS)
        done = 0
        for rate in RATES:
            for seed in FRESH_SEEDS:
                shard = _eval_shard_path(output, rate, seed)
                if _eval_shard_complete(cfg, shard, rate, seed, fingerprint):
                    rows.extend(pd.read_csv(shard).to_dict("records"))
                    reused += 1
                else:
                    cell_rows = _run_cell(cfg, checkpoints, rate, seed)
                    trace_hash = cell_rows[0]["trace_hash"]
                    _save_eval_shard(shard, cell_rows, rate, seed, trace_hash, fingerprint)
                    rows.extend(cell_rows)
                done += 1
                if done % 5 == 0 or done == total:
                    print(f"cells {done}/{total} complete ({len(rows)} runs, "
                          f"{reused} reused)", flush=True)
        raw = pd.DataFrame(rows)
        raw.to_csv(output / "per_run_results.csv", index=False)

        per_variant = _per_variant_summary(raw)
        per_variant.to_csv(output / "per_variant_summary.csv", index=False)

        per_replica = _per_replica_summary(raw)
        per_replica.to_csv(output / "per_replica_summary.csv", index=False)

        bootstrap = pd.concat([
            _variant_vs_full_bootstrap(raw, "off"),
            _variant_vs_full_bootstrap(raw, "enforce"),
        ], ignore_index=True)
        bootstrap.to_csv(output / "paired_hierarchical_bootstrap.csv", index=False)

        disaster = _disaster_counts(raw)
        disaster.to_csv(output / "disaster_counts.csv", index=False)

        # Plots (primary metrics, both modes).
        for mode in MODES:
            _plot_variants(raw, mode, "slo_goodput", "SLO goodput vs load",
                           "SLO goodput (tasks/s)", output / f"goodput_vs_load_{mode}.png")
            _plot_variants(raw, mode, "violation_rate", "SLO violation rate vs load",
                           "violation rate", output / f"violation_vs_load_{mode}.png")
        _plot_variants(raw, "enforce", "p99_e2e", "P99 end-to-end latency vs load",
                       "P99 e2e (s)", output / "p99_vs_load_enforce.png")
        _plot_variants(raw, "enforce", "max_queue_depth", "Max queue depth vs load",
                       "max queue depth (tasks)", output / "max_queue_vs_load_enforce.png")

        smoke_file = output / "smoke_check.json"
        smoke_report = (json.loads(smoke_file.read_text(encoding="utf-8"))
                        if smoke_file.exists() else None)
        config_source = json.loads(
            (output / "experiment_config.json").read_text(encoding="utf-8"))
        _report(output, raw, bootstrap, per_variant, per_replica, disaster,
                config_source, smoke_report)
        return {"mode": mode, "n_runs": int(len(raw))}

    if mode == "all":
        result_train = run(base_config, output_dir, "train")
        result_eval = run(base_config, output_dir, "evaluate")
        return {"mode": mode, "train": result_train, "evaluate": result_eval}

    raise ValueError(f"unknown mode {mode!r}")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Global PPO joint-observation ablation (design/code/test/smoke).")
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir",
                        default="outputs/global_ppo_joint_observation_ablation")
    parser.add_argument("--mode", choices=["check", "smoke", "train", "evaluate", "all"],
                        default="check",
                        help="check=8 automated checks only (default, no training); "
                             "smoke=checks+tiny end-to-end; train=train 15 ablated "
                             "checkpoints; evaluate=run full eval; all=train+evaluate")
    args = parser.parse_args()
    print(run(load_config(args.config), args.output_dir, args.mode))


if __name__ == "__main__":
    main()
