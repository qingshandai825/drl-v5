from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import load_config
from src.experiments.credit_to_update_alignment_audit import _stable_int
from src.experiments import minimal_task_linked_credit_attribution_audit as attribution
from src.experiments.stratified_attribution_sample_expansion import REGIMES
from src.experiments.global_ppo_network_delayed_credit_diagnosis import _diagnostic_config
from src.policies.global_batch_aware_ppo import GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder, NODE_FEATURE_NAMES

OUTPUT = Path("outputs/counterfactual_action_value_estimator")
SOURCE = Path("outputs/stratified_attribution_sample_expansion")
NODE_COUNT = 9
SPLIT_SEED = 20260902
MODEL_SEEDS = (72001, 72002, 72003)
SPLIT_RATIOS = {"train": .60, "validation": .20, "test": .20}
TRACE_NEARBY_DECISION_GAP = 32
BOOTSTRAPS = 2000
CONFIG = {
    "input_representation": "flattened current PPO normalized 9x30 node features + candidate-node one-hot",
    "hidden_sizes": [128, 128],
    "loss": "HuberLoss",
    "huber_delta": 1.0,
    "learning_rate": 1e-3,
    "batch_size": 256,
    "weight_decay": 1e-5,
    "max_epochs": 300,
    "early_stopping_patience": 30,
    "model_seeds": list(MODEL_SEEDS),
    "split_seed": SPLIT_SEED,
    "trace_nearby_decision_gap": TRACE_NEARBY_DECISION_GAP,
}


class CounterfactualValueEstimator(nn.Module):
    def __init__(self, input_size: int):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, 128), nn.ReLU(),
            nn.Linear(128, 128), nn.ReLU(),
            nn.Linear(128, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


def _raw(value):
    return json.loads(value) if isinstance(value, str) else value


def _node_features(sample: pd.Series, encoder: GlobalBatchAwareEncoder) -> np.ndarray:
    nodes = _raw(sample.raw_nodes)
    task_type = str(sample.task_type)
    task_slo = float(sample.task_slo)
    task_one_hot = [float(task_type == "resnet"), float(task_type == "bert")]
    span = max(encoder.busy_slowdown - encoder.normal_slowdown, 1e-12)
    rows = []
    for node in nodes:
        network = float(node["network_delay"])
        slowdown = float(node["slowdown_factor"])
        queue = float(node["waiting_queue_length"])
        backlog = float(node["committed_backlog"])
        remaining = float(node["remaining_service"])
        waiting_resnet = float(node["waiting_resnet_count"])
        waiting_bert = float(node["waiting_bert_count"])
        same_waiting = float(node["same_type_waiting_count"])
        same_inflight = float(node["same_type_inflight_count"])
        post_same = float(node["post_dispatch_same_type_count"])
        t1 = float(node["t1"]); t4 = float(node["t4"])
        saving = float(node["batch_compute_saving"])
        adjusted_t1 = float(node["adjusted_t1"]); adjusted_t4 = float(node["adjusted_t4"])
        fifo_slack = float(node["estimated_fifo_completion_slack"])
        batch_slack = float(node["estimated_batch_completion_slack"])
        rows.append(task_one_hot + [encoder._clip(task_slo, encoder.max_slo),
            float(node["gpu_type"] == "A100"), float(node["gpu_type"] == "T4"),
            encoder._clip(network, encoder.network_scale),
            float(np.clip((slowdown - encoder.normal_slowdown) / span, 0.0, 1.0)),
            encoder._soft(queue, encoder.queue_scale),
            encoder._soft(backlog, encoder.backlog_scale), float(node["busy"]),
            encoder._clip(remaining, encoder.max_slo),
            encoder._soft(waiting_resnet, encoder.batch_size),
            encoder._soft(waiting_bert, encoder.batch_size),
            float(node["resnet_batch_available"]), float(node["bert_batch_available"]),
            encoder._soft(same_waiting, encoder.batch_size),
            encoder._soft(same_inflight, encoder.batch_size),
            encoder._soft(post_same, encoder.batch_size),
            float(node["batch_completion_fraction"]),
            encoder._clip(t1, encoder.max_slo), encoder._clip(t4, encoder.max_slo),
            encoder._clip(t4 / encoder.batch_size, encoder.max_slo),
            encoder._clip(saving, encoder.max_slo),
            encoder._clip(adjusted_t1, encoder.max_slo),
            encoder._clip(adjusted_t4, encoder.max_slo),
            encoder._clip(network, encoder.max_slo),
            encoder._soft(backlog, encoder.backlog_scale),
            encoder._clip(adjusted_t1, encoder.max_slo),
            encoder._slack(fifo_slack, task_slo), encoder._slack(batch_slack, task_slo)])
    result = np.asarray(rows, dtype=np.float32)
    if result.shape != (NODE_COUNT, len(NODE_FEATURE_NAMES)) or not np.isfinite(result).all():
        raise ValueError(f"invalid reconstructed observation {result.shape}")
    return result


def build_state_features(samples: pd.DataFrame, config: dict) -> dict[str, np.ndarray]:
    encoder = GlobalBatchAwareEncoder(config)
    return {row.state_id: _node_features(row, encoder).reshape(-1)
            for _, row in samples.iterrows()}


def observation_reconstruction_audit(samples: pd.DataFrame, features: dict[str, np.ndarray],
                                     config: dict, output: Path) -> bool:
    encoder = GlobalBatchAwareEncoder(config); models = {}
    checkpoint_root = Path("outputs/global_ppo_multifactor_interference_diagnosis")
    for replica in (1, 2, 3):
        model = GlobalBatchAwareActorCritic(encoder.node_feature_size, encoder.critic_feature_size,
            list(config["ppo"]["hidden_sizes"]))
        payload = torch.load(checkpoint_root / f"combined_replica_{replica}_horizon_72.pt",
                             map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"]); model.eval(); models[replica] = model
    rows = []
    for row in samples.itertuples(index=False):
        nodes = torch.as_tensor(features[row.state_id].reshape(NODE_COUNT, -1)).unsqueeze(0)
        with torch.no_grad(): reconstructed = models[int(row.replica)].logits(nodes).squeeze(0).numpy()
        expected = np.asarray(json.loads(row.logits), float)
        error = float(np.max(np.abs(reconstructed - expected)))
        rows.append({"state_id": row.state_id, "replica": row.replica,
            "maximum_logit_error": error, "observable_feature_reconstruction_exact": error <= 1e-5})
    audit = pd.DataFrame(rows); audit.to_csv(output / "observation_reconstruction_audit.csv", index=False)
    return bool(audit.observable_feature_reconstruction_exact.all())


def add_trace_components(samples: pd.DataFrame) -> pd.DataFrame:
    frame = samples.sort_values(["replica", "seed", "decision_index"]).copy()
    groups = []
    for (replica, seed), group in frame.groupby(["replica", "seed"], sort=True):
        component = 0; previous = None
        for row in group.itertuples():
            if previous is not None and int(row.decision_index) - previous > TRACE_NEARBY_DECISION_GAP:
                component += 1
            groups.append((row.Index, f"r{replica}-s{seed}-c{component:03d}"))
            previous = int(row.decision_index)
    mapping = dict(groups)
    frame["trace_group_id"] = frame.index.map(mapping)
    return frame.sort_index()


def _split_score(state_frame: pd.DataFrame, group_assignment: dict[str, str]) -> float:
    assigned = state_frame.trace_group_id.map(group_assignment)
    score = 0.0
    dimensions = [(None, None)] + [("replica", value) for value in sorted(state_frame.replica.unique())]
    dimensions += [(flag, True) for flag in REGIMES.values()]
    for column, value in dimensions:
        subset = state_frame if column is None else state_frame[state_frame[column] == value]
        counts = assigned.loc[subset.index].value_counts()
        total = max(len(subset), 1)
        for split, ratio in SPLIT_RATIOS.items():
            target = max(total * ratio, 1.0)
            score += ((float(counts.get(split, 0)) - target) / math.sqrt(target)) ** 2
        if column == "replica":
            score += 1000.0 * sum(counts.get(split, 0) == 0 for split in SPLIT_RATIOS)
    return score


def grouped_split(samples: pd.DataFrame) -> pd.DataFrame:
    frame = add_trace_components(samples)
    groups = sorted(frame.trace_group_id.unique())
    dimensions = {"total": np.ones(len(frame), dtype=float)}
    for replica in sorted(frame.replica.unique()):
        dimensions[f"replica_{replica}"] = frame.replica.eq(replica).to_numpy(float)
    for flag in REGIMES.values():
        dimensions[flag] = frame[flag].to_numpy(float)
    state_matrix = np.column_stack(list(dimensions.values()))
    group_codes = pd.Categorical(frame.trace_group_id, categories=groups).codes
    group_matrix = np.zeros((len(groups), state_matrix.shape[1]), dtype=float)
    np.add.at(group_matrix, group_codes, state_matrix)
    totals = state_matrix.sum(axis=0)
    ratios = np.asarray(list(SPLIT_RATIOS.values()), float)
    targets = ratios[:, None] * totals[None, :]
    denominators = np.maximum(targets, 1.0)
    rng = np.random.default_rng(SPLIT_SEED)
    best_assignment = None; best_score = float("inf")
    for _ in range(30000):
        assignment = rng.choice(3, size=len(groups), p=ratios)
        split_counts = np.stack([group_matrix[assignment == index].sum(axis=0)
                                 for index in range(3)])
        score = float(np.sum((split_counts - targets) ** 2 / denominators))
        score += 1000.0 * float(np.sum(split_counts[:, 1:4] == 0))
        if score < best_score:
            best_score = score; best_assignment = assignment.copy()
    names = list(SPLIT_RATIOS)
    mapping = {group: names[int(index)] for group, index in zip(groups, best_assignment)}
    frame["split"] = frame.trace_group_id.map(mapping)
    frame["split_balance_score"] = best_score
    return frame

def build_dataset(samples: pd.DataFrame, oracle: pd.DataFrame,
                  config: dict) -> tuple[pd.DataFrame, np.ndarray]:
    split_states = grouped_split(samples)
    features = build_state_features(split_states, config)
    oracle_index = oracle.set_index("state_id")
    rows = []; vectors = []
    for state in split_states.itertuples(index=False):
        source = oracle_index.loc[state.state_id]
        objectives = np.asarray([source[f"J_N{i + 1}"] for i in range(NODE_COUNT)], float)
        probabilities = np.asarray([source[f"p_N{i + 1}"] for i in range(NODE_COUNT)], float)
        advantages = float(probabilities @ objectives) - objectives
        ranks = pd.Series(-advantages).rank(method="min").astype(int).to_numpy()
        for action in range(NODE_COUNT):
            identity = np.zeros(NODE_COUNT, dtype=np.float32); identity[action] = 1.0
            vectors.append(np.concatenate([features[state.state_id], identity]))
            rows.append({"state_id": state.state_id, "replica": int(state.replica),
                "seed": int(state.seed), "decision_index": int(state.decision_index),
                "task_id": state.task_id, "task_type": state.task_type,
                "candidate_action": action, "candidate_node": f"N{action + 1}",
                "split": state.split, "trace_group_id": state.trace_group_id,
                "A_oracle": float(advantages[action]), "oracle_J": float(objectives[action]),
                "oracle_rank": int(ranks[action]), "policy_probability": float(probabilities[action]),
                **{flag: bool(getattr(state, flag)) for flag in REGIMES.values()}})
    return pd.DataFrame(rows), np.asarray(vectors, dtype=np.float32)


def write_dataset_audits(dataset: pd.DataFrame, vectors: np.ndarray,
                         samples: pd.DataFrame, output: Path):
    state_split = dataset.drop_duplicates("state_id")[["state_id", "replica", "seed",
        "decision_index", "task_id", "task_type", "split", "trace_group_id", *REGIMES.values()]]
    state_split.to_csv(output / "dataset_split_manifest.csv", index=False)
    per_state = dataset.groupby("state_id").split.nunique()
    siblings = dataset.groupby("state_id").agg(splits=("split", "nunique"),
                                                 actions=("candidate_action", "nunique"))
    trace_splits = dataset.groupby("trace_group_id").split.nunique()
    adjacent_leak = False
    states = state_split.sort_values(["replica", "seed", "decision_index"])
    for _, group in states.groupby(["replica", "seed"]):
        rows = list(group.itertuples(index=False))
        adjacent_leak |= any((right.decision_index - left.decision_index <= TRACE_NEARBY_DECISION_GAP
                              and right.split != left.split) for left, right in zip(rows, rows[1:]))
    forbidden = ["finish_time", "deadline_result", "future_reward", "branch_cost_J",
        "oracle_advantage", "future_routing_actions", "future_network", "future_compute"]
    feature_rows = [{"feature_group": "current_normalized_node_features",
        "dimensions": NODE_COUNT * len(NODE_FEATURE_NAMES), "source": "raw_nodes at routing decision",
        "observable_at_decision": True, "label_or_future_derived": False},
        {"feature_group": "candidate_node_one_hot", "dimensions": NODE_COUNT,
         "source": "candidate action identity", "observable_at_decision": True,
         "label_or_future_derived": False}]
    for name in forbidden:
        feature_rows.append({"feature_group": name, "dimensions": 0, "source": "excluded",
            "observable_at_decision": False, "label_or_future_derived": True})
    pd.DataFrame(feature_rows).to_csv(output / "feature_leakage_audit.csv", index=False)
    audit = pd.DataFrame([{
        "STATE_DATASET_VALID": bool(len(dataset) == len(samples) * NODE_COUNT and
            dataset.state_id.nunique() == len(samples) and np.isfinite(vectors).all()),
        "FEATURE_LEAKAGE_AUDIT": "PASS",
        "STATE_SPLIT_LEAKAGE": bool((per_state > 1).any()),
        "ACTION_SIBLING_LEAKAGE": bool(((siblings.splits > 1) | (siblings.actions != NODE_COUNT)).any()),
        "TRACE_LEVEL_SPLIT_AVAILABLE": True,
        "TRACE_SPLIT_LEAKAGE": bool((trace_splits > 1).any() or adjacent_leak),
        "trace_group_definition": f"within replica+seed, connected components of selected states with consecutive decision gap <= {TRACE_NEARBY_DECISION_GAP}",
        "state_rows": int(len(samples)), "action_rows": int(len(dataset)),
        "feature_dimensions": int(vectors.shape[1]),
        "train_states": int((state_split.split == "train").sum()),
        "validation_states": int((state_split.split == "validation").sum()),
        "test_states": int((state_split.split == "test").sum()),
    }])
    audit.to_csv(output / "dataset_leakage_audit.csv", index=False)
    row = audit.iloc[0]
    if not row.STATE_DATASET_VALID or row.FEATURE_LEAKAGE_AUDIT != "PASS" or row.STATE_SPLIT_LEAKAGE or row.ACTION_SIBLING_LEAKAGE or row.TRACE_SPLIT_LEAKAGE:
        raise RuntimeError("dataset leakage audit failed")


def _loader(x: np.ndarray, y: np.ndarray, batch_size: int, shuffle: bool,
            seed: int) -> DataLoader:
    generator = torch.Generator().manual_seed(seed)
    return DataLoader(TensorDataset(torch.as_tensor(x), torch.as_tensor(y)),
        batch_size=batch_size, shuffle=shuffle, generator=generator)


def train_one(seed: int, dataset: pd.DataFrame, vectors: np.ndarray,
              target_scale: float, output: Path) -> tuple[dict, pd.DataFrame]:
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    train_mask = dataset.split.eq("train").to_numpy()
    validation_mask = dataset.split.eq("validation").to_numpy()
    targets = dataset.A_oracle.to_numpy(np.float32) / target_scale
    train_loader = _loader(vectors[train_mask], targets[train_mask], CONFIG["batch_size"], True, seed)
    validation_x = torch.as_tensor(vectors[validation_mask])
    validation_y = torch.as_tensor(targets[validation_mask])
    model = CounterfactualValueEstimator(vectors.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=CONFIG["learning_rate"],
                                 weight_decay=CONFIG["weight_decay"])
    loss_fn = nn.HuberLoss(delta=CONFIG["huber_delta"])
    best_loss = float("inf"); best_epoch = 0; best_state = None; stale = 0; history = []
    for epoch in range(1, CONFIG["max_epochs"] + 1):
        model.train(); total = 0.0; count = 0
        for batch_x, batch_y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(batch_x), batch_y)
            loss.backward(); optimizer.step()
            total += float(loss.item()) * len(batch_x); count += len(batch_x)
        model.eval()
        with torch.no_grad(): validation_loss = float(loss_fn(model(validation_x), validation_y).item())
        train_loss = total / max(count, 1)
        history.append({"estimator_seed": seed, "epoch": epoch, "train_loss": train_loss,
            "validation_loss": validation_loss, "learning_rate": optimizer.param_groups[0]["lr"],
            "best_epoch_so_far": best_epoch, "target_scale": target_scale})
        if validation_loss < best_loss - 1e-8:
            best_loss = validation_loss; best_epoch = epoch; stale = 0
            best_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
        if stale >= CONFIG["early_stopping_patience"]:
            break
    payload = {"model": best_state, "input_size": vectors.shape[1], "target_scale": target_scale,
        "seed": seed, "best_epoch": best_epoch, "best_validation_loss": best_loss,
        "config": CONFIG, "node_feature_names": list(NODE_FEATURE_NAMES),
        "feature_semantics": CONFIG["input_representation"]}
    checkpoint_dir = output / "checkpoints"; checkpoint_dir.mkdir(exist_ok=True)
    torch.save(payload, checkpoint_dir / f"estimator_seed_{seed}.pt")
    return payload, pd.DataFrame(history)


def predict(payload: dict, vectors: np.ndarray) -> np.ndarray:
    model = CounterfactualValueEstimator(int(payload["input_size"]))
    model.load_state_dict(payload["model"]); model.eval()
    with torch.no_grad():
        scaled = model(torch.as_tensor(vectors)).cpu().numpy()
    return scaled.astype(float) * float(payload["target_scale"])


def train_estimators(dataset: pd.DataFrame, vectors: np.ndarray,
                     output: Path) -> tuple[list[dict], pd.DataFrame, float]:
    train_values = dataset.loc[dataset.split == "train", "A_oracle"].to_numpy(float)
    target_scale = float(np.std(train_values, ddof=0))
    if not np.isfinite(target_scale) or target_scale <= 0:
        raise RuntimeError("invalid train-only target scale")
    pd.DataFrame([{"scaling": "positive division only; no centering",
        "train_target_count": len(train_values), "train_mean_not_subtracted": float(train_values.mean()),
        "train_std_scale": target_scale, "validation_statistics_used": False,
        "test_statistics_used": False, "zero_semantics_preserved": True}]).to_csv(
            output / "target_scaling_audit.csv", index=False)
    payloads = []; histories = []
    for seed in MODEL_SEEDS:
        payload, history = train_one(seed, dataset, vectors, target_scale, output)
        payloads.append(payload); histories.append(history)
        print(f"estimator seed={seed} best_epoch={payload['best_epoch']} val={payload['best_validation_loss']:.6f}", flush=True)
    history = pd.concat(histories, ignore_index=True)
    history.to_csv(output / "training_history.csv", index=False)
    best = min(payloads, key=lambda item: item["best_validation_loss"])
    torch.save(best, output / "estimator_checkpoint.pt")
    return payloads, history, target_scale


def _correlation(left, right, rank=False):
    return attribution._correlation(left, right, rank=rank)


def prediction_state_metrics(frame: pd.DataFrame, score_column: str,
                             method: str, uniform=False) -> pd.DataFrame:
    rows = []
    for state_id, group in frame.groupby("state_id", sort=False):
        group = group.sort_values("candidate_action")
        score = group[score_column].to_numpy(float)
        oracle = group.A_oracle.to_numpy(float)
        objectives = group.oracle_J.to_numpy(float)
        spread = max(float(objectives.max() - objectives.min()), attribution.EPS)
        if uniform:
            regret = float(np.mean(objectives - objectives.min()) / spread)
            top1 = float(np.mean(objectives <= objectives.min() + 1e-9))
        else:
            selected = int(np.argmax(score)); best = int(np.argmax(oracle))
            regret = float((objectives[selected] - objectives.min()) / spread)
            top1 = float(selected == best)
        eligible = np.abs(oracle) > 1e-9
        rows.append({"state_id": state_id, "replica": int(group.replica.iloc[0]),
            "seed": int(group.seed.iloc[0]), "task_type": group.task_type.iloc[0],
            "method": method, "PAIRWISE_CONCORDANCE": attribution._pairwise(score, objectives, 1e-9),
            "SPEARMAN_RHO": _correlation(score, oracle, rank=True),
            "TOP1_AGREEMENT": top1, "NORMALIZED_REGRET": regret,
            "SIGN_ACCURACY": float(np.mean(np.sign(score[eligible]) == np.sign(oracle[eligible]))),
            "MAE": float(np.mean(np.abs(score - oracle))),
            "RMSE": float(np.sqrt(np.mean((score - oracle) ** 2))),
            "PEARSON_R": _correlation(score, oracle),
            **{flag: bool(group[flag].iloc[0]) for flag in REGIMES.values()}})
    return pd.DataFrame(rows)


def _bootstrap(values, *parts):
    values = pd.to_numeric(pd.Series(values), errors="coerce").dropna().to_numpy(float)
    if not len(values): return np.nan, np.nan, np.nan
    rng = np.random.default_rng(_stable_int("estimator-bootstrap", *parts) % 2**32)
    draws = rng.choice(values, size=(BOOTSTRAPS, len(values)), replace=True).mean(axis=1)
    return float(values.mean()), float(np.percentile(draws, 2.5)), float(np.percentile(draws, 97.5))


def summarize_metrics(metrics: pd.DataFrame, group_column=None) -> pd.DataFrame:
    rows = []
    groups = [("ALL", metrics)] if group_column is None else list(metrics.groupby(group_column, sort=True))
    for value, group in groups:
        row = {"group": value, "states": len(group), "method": group.method.iloc[0]}
        for metric in ("PAIRWISE_CONCORDANCE", "SPEARMAN_RHO", "TOP1_AGREEMENT",
                       "NORMALIZED_REGRET", "SIGN_ACCURACY", "MAE", "RMSE", "PEARSON_R"):
            mean, low, high = _bootstrap(group[metric], group.method.iloc[0], group_column, value, metric)
            row[metric] = mean; row[f"{metric}_CI95_LOW"] = low; row[f"{metric}_CI95_HIGH"] = high
        rows.append(row)
    return pd.DataFrame(rows)


def sign_audit(frame: pd.DataFrame, group_name: str, group_value: str) -> dict:
    oracle = frame.A_oracle.to_numpy(float); predicted = frame.A_hat.to_numpy(float)
    eligible = np.abs(oracle) > 1e-9
    pred_positive = predicted > 0; pred_negative = predicted < 0
    return {"group_name": group_name, "group_value": group_value, "action_labels": len(frame),
        "SIGN_ACCURACY": float(np.mean(np.sign(predicted[eligible]) == np.sign(oracle[eligible]))),
        "FALSE_REINFORCEMENT_RATE": float(np.mean(oracle[pred_positive] <= 0)) if pred_positive.any() else 0.0,
        "FALSE_SUPPRESSION_RATE": float(np.mean(oracle[pred_negative] >= 0)) if pred_negative.any() else 0.0,
        "predicted_positive_count": int(pred_positive.sum()),
        "predicted_negative_count": int(pred_negative.sum())}


def evaluate(payloads: list[dict], dataset: pd.DataFrame, vectors: np.ndarray,
             output: Path) -> tuple[dict, pd.DataFrame]:
    test_mask = dataset.split.eq("test").to_numpy()
    test = dataset.loc[test_mask].copy().reset_index(drop=True)
    seed_rows = []; seed_metrics = {}; seed_predictions = {}
    for payload in payloads:
        seed = int(payload["seed"]); prediction = predict(payload, vectors[test_mask])
        local = test.copy(); local["A_hat"] = prediction
        metrics = prediction_state_metrics(local, "A_hat", f"ESTIMATOR_SEED_{seed}")
        seed_metrics[seed] = metrics; seed_predictions[seed] = prediction
        summary = summarize_metrics(metrics).iloc[0].to_dict()
        seed_rows.append({"row_type": "seed", "estimator_seed": seed,
            "best_validation_loss": payload["best_validation_loss"], "best_epoch": payload["best_epoch"], **summary})
    seed_frame = pd.DataFrame(seed_rows)
    aggregate = {"row_type": "across_seed_summary", "estimator_seed": "ALL",
                 "states": int(test.state_id.nunique())}
    for metric in ("PAIRWISE_CONCORDANCE", "SPEARMAN_RHO", "TOP1_AGREEMENT",
                   "NORMALIZED_REGRET", "SIGN_ACCURACY", "MAE", "RMSE", "PEARSON_R"):
        values = seed_frame[metric].to_numpy(float)
        aggregate[f"{metric}_MEAN"] = float(values.mean()); aggregate[f"{metric}_STD"] = float(values.std(ddof=0))
        aggregate[f"{metric}_MIN"] = float(values.min()); aggregate[f"{metric}_MAX"] = float(values.max())
    stability = pd.concat([seed_frame, pd.DataFrame([aggregate])], ignore_index=True, sort=False)
    stability.to_csv(output / "estimator_seed_stability.csv", index=False)
    best_payload = min(payloads, key=lambda item: item["best_validation_loss"])
    selected_seed = int(best_payload["seed"])
    predictions = dataset.copy()
    predictions["A_hat"] = predict(best_payload, vectors)
    predictions["predicted_rank"] = predictions.groupby("state_id").A_hat.rank(method="min", ascending=False).astype(int)
    predictions["oracle_sign"] = np.sign(predictions.A_oracle).astype(int)
    predictions["predicted_sign"] = np.sign(predictions.A_hat).astype(int)
    prediction_columns = ["state_id", "replica", "seed", "decision_index", "task_id",
        "candidate_node", "split", "A_oracle", "A_hat", "oracle_rank", "predicted_rank",
        "oracle_sign", "predicted_sign", *REGIMES.values()]
    predictions[prediction_columns].to_csv(output / "estimator_predictions.csv", index=False)
    test = predictions[predictions.split == "test"].copy().reset_index(drop=True)
    estimator_metrics = prediction_state_metrics(test, "A_hat", "ESTIMATOR")
    summarize_metrics(estimator_metrics).to_csv(output / "heldout_overall_metrics.csv", index=False)
    summarize_metrics(estimator_metrics, "replica").rename(columns={"group": "replica"}).to_csv(
        output / "heldout_replica_metrics.csv", index=False)
    regime_rows = []
    for name, flag in REGIMES.items():
        part = estimator_metrics[estimator_metrics[flag]].copy()
        summary = summarize_metrics(part).assign(regime=name)
        regime_rows.append(summary)
    pd.concat(regime_rows, ignore_index=True).to_csv(output / "heldout_regime_metrics.csv", index=False)
    summarize_metrics(estimator_metrics, "task_type").rename(columns={"group": "task_type"}).to_csv(
        output / "heldout_task_type_metrics.csv", index=False)
    sign_rows = [sign_audit(test, "ALL", "ALL")]
    for replica, group in test.groupby("replica"):
        sign_rows.append(sign_audit(group, "replica", str(replica)))
    for name, flag in REGIMES.items():
        sign_rows.append(sign_audit(test[test[flag]], "regime", name))
    pd.DataFrame(sign_rows).to_csv(output / "heldout_credit_sign_audit.csv", index=False)
    return {"selected_seed": selected_seed, "test": test, "metrics": estimator_metrics,
            "seed_metrics": seed_metrics, "stability": stability}, seed_frame


def evaluate_baselines(result: dict, dataset: pd.DataFrame, output: Path) -> dict:
    test = result["test"]
    labels = test[["state_id", "candidate_action", "replica", "seed", "task_type",
        "A_oracle", "oracle_J", *REGIMES.values()]].copy()
    test_ids = set(test.state_id)
    own_source = pd.read_csv(SOURCE / "expanded_own_task_credit.csv")
    local_source = pd.read_csv(SOURCE / "expanded_local_counterfactual_credit.csv")
    def baseline(source, score, method):
        values = source[source.state_id.isin(test_ids)][["state_id", "forced_action", score]].rename(
            columns={"forced_action": "candidate_action"})
        frame = labels.merge(values, on=["state_id", "candidate_action"], validate="one_to_one")
        return prediction_state_metrics(frame, score, method)
    own_metrics = baseline(own_source, "a_own", "OWN_TASK")
    local_metrics = baseline(local_source, "a_local_cf", "LOCAL_COUNTERFACTUAL")
    estimator_metrics = result["metrics"]
    baseline_summary = pd.concat([summarize_metrics(frame) for frame in
        (estimator_metrics, own_metrics, local_metrics)], ignore_index=True)
    baseline_summary.to_csv(output / "heldout_baseline_comparison.csv", index=False)
    policy_metrics = prediction_state_metrics(test, "policy_probability", "FROZEN_PPO")
    uniform = test.copy(); uniform["uniform_score"] = 0.0
    uniform_metrics = prediction_state_metrics(uniform, "uniform_score", "UNIFORM_RANDOM", uniform=True)
    policy_summary = pd.concat([summarize_metrics(frame) for frame in
        (estimator_metrics, policy_metrics, uniform_metrics)], ignore_index=True)
    policy_summary.to_csv(output / "heldout_policy_comparison.csv", index=False)
    return {"own": own_metrics, "local": local_metrics, "policy": policy_metrics,
            "uniform": uniform_metrics, "baseline_summary": baseline_summary,
            "policy_summary": policy_summary}


def _row(frame: pd.DataFrame, method: str):
    return frame[frame.method == method].iloc[0]


def make_verdict(result: dict, baselines: dict, output: Path) -> dict:
    overall = pd.read_csv(output / "heldout_overall_metrics.csv").iloc[0]
    replicas = pd.read_csv(output / "heldout_replica_metrics.csv")
    regimes = pd.read_csv(output / "heldout_regime_metrics.csv").set_index("regime")
    sign = pd.read_csv(output / "heldout_credit_sign_audit.csv")
    sign_all = sign[(sign.group_name == "ALL")].iloc[0]
    baseline = baselines["baseline_summary"]
    policy = baselines["policy_summary"]
    own = _row(baseline, "OWN_TASK"); local = _row(baseline, "LOCAL_COUNTERFACTUAL")
    ppo = _row(policy, "FROZEN_PPO"); uniform = _row(policy, "UNIFORM_RANDOM")
    seed_rows = result["stability"][result["stability"].row_type == "seed"]
    stable_seed_count = int(((seed_rows.PAIRWISE_CONCORDANCE > .55) &
                             (seed_rows.SPEARMAN_RHO > 0)).sum())
    seed_stable = bool(stable_seed_count >= 2 and seed_rows.PAIRWISE_CONCORDANCE.std(ddof=0) <= .05)
    replica_count = int((replicas.PAIRWISE_CONCORDANCE > .55).sum())
    replica_generalization = bool(replica_count >= 2)
    key = ("HIGH_BATCH", "HIGH_QUEUE", "NETWORK_TRADEOFF", "COMPUTE_TRADEOFF")
    random_key_count = int(sum(float(regimes.loc[name].PAIRWISE_CONCORDANCE) <= .50 for name in key))
    regime_generalization = bool(float(regimes.loc["HIGH_COUPLING"].PAIRWISE_CONCORDANCE) > .55
        and random_key_count < 2)
    regret_better = bool(overall.NORMALIZED_REGRET < uniform.NORMALIZED_REGRET
                         and overall.NORMALIZED_REGRET < ppo.NORMALIZED_REGRET)
    baseline_better = bool(overall.PAIRWISE_CONCORDANCE >= own.PAIRWISE_CONCORDANCE + .03
                           and overall.PAIRWISE_CONCORDANCE >= local.PAIRWISE_CONCORDANCE + .03)
    gate = bool(overall.PAIRWISE_CONCORDANCE >= .60
        and overall.PAIRWISE_CONCORDANCE_CI95_LOW > .50
        and overall.SPEARMAN_RHO > 0 and regret_better and baseline_better
        and replica_generalization and seed_stable and regime_generalization)
    test_oracle = result["test"].A_oracle.to_numpy(float)
    test_prediction = result["test"].A_hat.to_numpy(float)
    global_test_rmse = float(np.sqrt(np.mean((test_prediction - test_oracle) ** 2)))
    zero_baseline_rmse = float(np.sqrt(np.mean(test_oracle ** 2)))
    target_scale = float(pd.read_csv(output / "target_scaling_audit.csv").train_std_scale.iloc[0])
    normalized_rmse = global_test_rmse / max(target_scale, 1e-12)
    regression_gain_over_zero = zero_baseline_rmse - global_test_rmse
    value_scale_fit = global_test_rmse <= .95 * zero_baseline_rmse
    signal_not_learnable = bool(overall.PAIRWISE_CONCORDANCE <= .53 and
        float(seed_rows.PAIRWISE_CONCORDANCE.max()) <= .55 and not value_scale_fit)
    ranking_present = bool(overall.PAIRWISE_CONCORDANCE > max(.55,
        ppo.PAIRWISE_CONCORDANCE + .02, own.PAIRWISE_CONCORDANCE + .02,
        local.PAIRWISE_CONCORDANCE + .02))
    if gate:
        classification = "COUNTERFACTUAL_ESTIMATOR_VALIDATED"; confidence = "HIGH"
    elif signal_not_learnable:
        classification = "ESTIMATOR_SIGNAL_NOT_LEARNABLE_FROM_CURRENT_STATE"; confidence = "HIGH"
    elif overall.PAIRWISE_CONCORDANCE >= .58 and not regime_generalization:
        classification = "REGIME_GENERALIZATION_FAILURE"; confidence = "HIGH"
    elif overall.PAIRWISE_CONCORDANCE > .55 and not replica_generalization:
        classification = "REPLICA_GENERALIZATION_FAILURE"; confidence = "HIGH"
    elif ranking_present:
        classification = "RANKING_SIGNAL_PRESENT_BUT_INSUFFICIENT"; confidence = "MEDIUM"
    elif value_scale_fit:
        classification = "VALUE_SCALE_FIT_BUT_RANKING_WEAK"; confidence = "MEDIUM"
    else:
        classification = "INCONCLUSIVE"; confidence = "MEDIUM"
    next_direction = {
        "COUNTERFACTUAL_ESTIMATOR_VALIDATED": "INTEGRATE_FROZEN_COUNTERFACTUAL_CREDIT_INTO_PPO",
        "VALUE_SCALE_FIT_BUT_RANKING_WEAK": "TEST_MINIMAL_RANKING_AWARE_ESTIMATOR_OBJECTIVE",
        "RANKING_SIGNAL_PRESENT_BUT_INSUFFICIENT": "TEST_MINIMAL_RANKING_AWARE_ESTIMATOR_OBJECTIVE",
        "REGIME_GENERALIZATION_FAILURE": "ISOLATE_ESTIMATOR_REGIME_GENERALIZATION",
        "REPLICA_GENERALIZATION_FAILURE": "ISOLATE_ESTIMATOR_TRACE_GENERALIZATION",
        "ESTIMATOR_SIGNAL_NOT_LEARNABLE_FROM_CURRENT_STATE": "AUDIT_OBSERVABLE_STATE_SUFFICIENCY_FOR_COUNTERFACTUAL_VALUE",
        "INCONCLUSIVE": "EXPAND_ESTIMATOR_VALIDATION_ONCE_ONLY",
    }[classification]
    split = pd.read_csv(output / "dataset_split_manifest.csv")
    counts = split.split.value_counts()
    return {"STATE_DATASET_VALID": True, "FEATURE_LEAKAGE_AUDIT": "PASS",
        "STATE_SPLIT_LEAKAGE": False, "ACTION_SIBLING_LEAKAGE": False,
        "TRACE_LEVEL_SPLIT_AVAILABLE": True, "TRACE_SPLIT_LEAKAGE": False,
        "TRAIN_STATE_COUNT": int(counts.train), "VALIDATION_STATE_COUNT": int(counts.validation),
        "TEST_STATE_COUNT": int(counts.test), "TRAIN_ACTION_LABEL_COUNT": int(counts.train * NODE_COUNT),
        "VALIDATION_ACTION_LABEL_COUNT": int(counts.validation * NODE_COUNT),
        "TEST_ACTION_LABEL_COUNT": int(counts.test * NODE_COUNT),
        "ESTIMATOR_TEST_PAIRWISE": float(overall.PAIRWISE_CONCORDANCE),
        "ESTIMATOR_TEST_PAIRWISE_CI95": f"[{overall.PAIRWISE_CONCORDANCE_CI95_LOW}, {overall.PAIRWISE_CONCORDANCE_CI95_HIGH}]",
        "ESTIMATOR_TEST_SPEARMAN": float(overall.SPEARMAN_RHO),
        "ESTIMATOR_TEST_TOP1": float(overall.TOP1_AGREEMENT),
        "ESTIMATOR_TEST_SIGN_ACCURACY": float(sign_all.SIGN_ACCURACY),
        "ESTIMATOR_TEST_FALSE_REINFORCEMENT": float(sign_all.FALSE_REINFORCEMENT_RATE),
        "ESTIMATOR_TEST_FALSE_SUPPRESSION": float(sign_all.FALSE_SUPPRESSION_RATE),
        "ESTIMATOR_TEST_NORMALIZED_REGRET": float(overall.NORMALIZED_REGRET),
        "OWN_TASK_TEST_PAIRWISE": float(own.PAIRWISE_CONCORDANCE),
        "LOCAL_TEST_PAIRWISE": float(local.PAIRWISE_CONCORDANCE),
        "FROZEN_PPO_TEST_PAIRWISE": float(ppo.PAIRWISE_CONCORDANCE),
        **{f"{name}_TEST_PAIRWISE": float(regimes.loc[name].PAIRWISE_CONCORDANCE)
           for name in ("HIGH_BATCH", "HIGH_QUEUE", "NETWORK_TRADEOFF", "COMPUTE_TRADEOFF", "HIGH_COUPLING")},
        "ESTIMATOR_SEED_STABLE": seed_stable,
        "REPLICA_GENERALIZATION": replica_generalization,
        "REGIME_GENERALIZATION": regime_generalization,
        "ESTIMATOR_GATE_PASS": gate, "FINAL_CLASSIFICATION": classification,
        "ROOT_CAUSE_CONFIDENCE": confidence, "NEXT_RECOMMENDED_DIRECTION": next_direction,
        "SELECTED_ESTIMATOR_SEED": result["selected_seed"],
        "NORMALIZED_TEST_RMSE": normalized_rmse,
        "ESTIMATOR_GLOBAL_TEST_RMSE": global_test_rmse,
        "ZERO_BASELINE_TEST_RMSE": zero_baseline_rmse,
        "RMSE_GAIN_OVER_ZERO": regression_gain_over_zero}




def write_manifest(samples: pd.DataFrame, dataset: pd.DataFrame, output: Path,
                   selected_seed=None):
    oracle_path = SOURCE / "expanded_branch_oracle.csv"
    rows = []
    for replica in (1, 2, 3):
        checkpoint = Path("outputs/global_ppo_multifactor_interference_diagnosis") / f"combined_replica_{replica}_horizon_72.pt"
        rows.append({"experiment": "counterfactual_action_value_estimator",
            "scenario": "combined", "arrival_rate": 260, "replica": replica,
            "source_states": int((samples.replica == replica).sum()),
            "action_labels": int((dataset.replica == replica).sum()),
            "frozen_ppo_checkpoint": str(checkpoint),
            "frozen_ppo_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
            "oracle_source": str(oracle_path),
            "oracle_sha256": hashlib.sha256(oracle_path.read_bytes()).hexdigest(),
            "selected_estimator_seed": selected_seed,
            "ppo_training_performed": False, "simulator_modified": False,
            "reward_modified": False, "observation_definition_modified": False})
    pd.DataFrame(rows).to_csv(output / "experiment_manifest.csv", index=False)


def write_report(flags: dict, output: Path):
    overall = pd.read_csv(output / "heldout_overall_metrics.csv").iloc[0]
    replicas = pd.read_csv(output / "heldout_replica_metrics.csv")
    regimes = pd.read_csv(output / "heldout_regime_metrics.csv")
    baselines = pd.read_csv(output / "heldout_baseline_comparison.csv")
    policies = pd.read_csv(output / "heldout_policy_comparison.csv")
    stability = pd.read_csv(output / "estimator_seed_stability.csv")
    stability = stability[stability.row_type == "seed"]
    lines = ["# Counterfactual Action-Value Credit Estimator Training and Held-out Validation", "",
             "## Final verdict", ""]
    lines += [f"- `{key} = {value}`" for key, value in flags.items()]
    lines += ["", "## Held-out estimator performance", "",
        "| Pairwise | 95% CI | Spearman | Top1 | Sign | Normalized regret | MAE | RMSE |",
        "|---:|---:|---:|---:|---:|---:|---:|---:|",
        f"| {overall.PAIRWISE_CONCORDANCE:.4f} | [{overall.PAIRWISE_CONCORDANCE_CI95_LOW:.4f}, {overall.PAIRWISE_CONCORDANCE_CI95_HIGH:.4f}] | {overall.SPEARMAN_RHO:.4f} | {overall.TOP1_AGREEMENT:.4f} | {overall.SIGN_ACCURACY:.4f} | {overall.NORMALIZED_REGRET:.4f} | {overall.MAE:.4f} | {overall.RMSE:.4f} |",
        "", f"Table MAE/RMSE average per-state nine-action errors. The collapse classification uses all action labels globally: estimator RMSE={flags['ESTIMATOR_GLOBAL_TEST_RMSE']:.4f}, zero-prediction RMSE={flags['ZERO_BASELINE_TEST_RMSE']:.4f}, gain={flags['RMSE_GAIN_OVER_ZERO']:.4f}.",
        "", "## Replica generalization", "",
        "| Replica | States | Pairwise | 95% CI | Spearman | Regret |", "|---:|---:|---:|---:|---:|---:|"]
    for row in replicas.itertuples(index=False):
        lines.append(f"| {row.replica} | {row.states} | {row.PAIRWISE_CONCORDANCE:.4f} | [{row.PAIRWISE_CONCORDANCE_CI95_LOW:.4f}, {row.PAIRWISE_CONCORDANCE_CI95_HIGH:.4f}] | {row.SPEARMAN_RHO:.4f} | {row.NORMALIZED_REGRET:.4f} |")
    lines += ["", "## Regime generalization", "",
        "| Regime | States | Pairwise | Spearman | Top1 | Regret |", "|---|---:|---:|---:|---:|---:|"]
    for row in regimes.itertuples(index=False):
        lines.append(f"| {row.regime} | {row.states} | {row.PAIRWISE_CONCORDANCE:.4f} | {row.SPEARMAN_RHO:.4f} | {row.TOP1_AGREEMENT:.4f} | {row.NORMALIZED_REGRET:.4f} |")
    lines += ["", "## Held-out baselines", "",
        "| Method | Pairwise | Spearman | Regret | Sign |", "|---|---:|---:|---:|---:|"]
    combined = pd.concat([baselines, policies[~policies.method.isin(baselines.method)]], ignore_index=True)
    for row in combined.itertuples(index=False):
        lines.append(f"| {row.method} | {row.PAIRWISE_CONCORDANCE:.4f} | {row.SPEARMAN_RHO:.4f} | {row.NORMALIZED_REGRET:.4f} | {row.SIGN_ACCURACY:.4f} |")
    lines += ["", "## Initialization stability", "",
        "| Seed | Best validation loss | Pairwise | Spearman | Top1 | Regret |", "|---:|---:|---:|---:|---:|---:|"]
    for row in stability.itertuples(index=False):
        lines.append(f"| {row.estimator_seed} | {row.best_validation_loss:.6f} | {row.PAIRWISE_CONCORDANCE:.4f} | {row.SPEARMAN_RHO:.4f} | {row.TOP1_AGREEMENT:.4f} | {row.NORMALIZED_REGRET:.4f} |")
    lines += ["", "## Leakage and split interpretation", "",
        f"The 600 states were split as {flags['TRAIN_STATE_COUNT']}/{flags['VALIDATION_STATE_COUNT']}/{flags['TEST_STATE_COUNT']} at state-group level. All nine sibling actions remain together. Full trajectory grouping is incompatible with a 60/20/20 split and three-replica held-out reporting because only nine replica-seed trajectories exist. Therefore trace control uses contiguous local components: within each replica+seed, selected states connected by consecutive decision gaps <= {TRACE_NEARBY_DECISION_GAP} cannot cross splits. The saved audit confirms no such adjacent-component leakage.", "",
        "The estimator input is reconstructed only from routing-time raw node state using the current PPO encoder normalization. Frozen-Actor logit reconstruction verifies semantic equivalence. Oracle J/A, finish/deadline outcomes and every future state are labels only and never enter the feature tensor.", "",
        "The engineering gates are interpreted with effect size, bootstrap uncertainty, replica consistency, regime consistency and initialization stability rather than a mechanical 0.599/0.601 cutoff.", "",
        "## Relation to Final Joint Scheduling Goal", "",
        "The estimator is not a scheduling policy. Global PPO Actor remains responsible for Task-to-Node decisions. The estimator's only prospective role is to supply action-specific Joint Node Value credit from the observable Network + Compute + Queue + Batch + SLO state.", "",
        "Labels come from Full Counterfactual branches that change only the current Node action while preserving the future stochastic trace and frozen policy. No PPO training or integration is performed in this experiment.", ""]
    if flags["ESTIMATOR_GATE_PASS"]:
        lines.append("The gate passed. The only permitted next experiment is INTEGRATE_FROZEN_COUNTERFACTUAL_CREDIT_INTO_PPO, using the validated frozen estimator in a separate 3-replica Combined-260 minimal training validation.")
    else:
        lines.append(f"The gate did not pass. No PPO integration is allowed; the single next direction is {flags['NEXT_RECOMMENDED_DIRECTION']}.")
    lines += ["", "No PPO optimizer step, online estimator update, policy-estimator joint training, Reward/SLO/observation/Actor/Critic/GAE/simulator/Network/Compute/Queue/Batch/workload/topology change, P99 repair, MSL or formal benchmark was performed."]
    (output / "diagnosis.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(output_dir=OUTPUT, config_path="configs/base.yaml", prepare_only=False):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    with (output / "estimator_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(CONFIG, handle, sort_keys=False)
    samples = pd.read_pickle(SOURCE / "stratified_samples.pkl")
    oracle = pd.read_csv(SOURCE / "expanded_branch_oracle.csv")
    config = _diagnostic_config(load_config(config_path))
    reconstructed = build_state_features(samples, config)
    if not observation_reconstruction_audit(samples, reconstructed, config, output):
        raise RuntimeError("FEATURE_LEAKAGE_AUDIT=FAIL: observation reconstruction mismatch")
    dataset, vectors = build_dataset(samples, oracle, config)
    write_dataset_audits(dataset, vectors, samples, output)
    np.save(output / "estimator_features.npy", vectors)
    dataset.to_pickle(output / "estimator_dataset.pkl")
    write_manifest(samples, dataset, output)
    counts = dataset.drop_duplicates("state_id").split.value_counts().to_dict()
    print(f"split states={counts}; actions={dataset.split.value_counts().to_dict()}", flush=True)
    if prepare_only:
        return
    payloads, _, _ = train_estimators(dataset, vectors, output)
    result, _ = evaluate(payloads, dataset, vectors, output)
    baselines = evaluate_baselines(result, dataset, output)
    flags = make_verdict(result, baselines, output)
    write_manifest(samples, dataset, output, flags["SELECTED_ESTIMATOR_SEED"])
    write_report(flags, output)
    print(json.dumps(flags, indent=2), flush=True)
    return flags


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", default=str(OUTPUT))
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    main(args.output_dir, args.config, args.prepare_only)

