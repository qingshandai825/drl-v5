from __future__ import annotations

import argparse
import copy
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import clone_config, load_config
from src.core.batch_observation import batch_aware_observation
from src.core.simulator import Simulator
from src.experiments.scenarios import build_scenario
from src.workload.trace import generate_workload_trace


SCENARIOS = ("static", "network", "compute", "combined")
LOAD_RATIOS = (0.60, 0.80, 0.95, 1.00)
SPLIT_SEEDS = {
    "train": (21001, 21002, 21003),
    "validation": (22001, 22002),
    "test": (23001, 23002),
}
FORMAL_TEST_SEEDS = set(range(100001, 100011))
FEATURE_NAMES = (
    "task_resnet", "task_bert", "normalized_slo", "gpu_A100", "gpu_T4",
    "committed_backlog", "slowdown", "queue_depth", "busy", "network_delay",
    "tail_same_type_run_length", "tail_fill_ratio", "post_dispatch_tail_fill_ratio",
    "same_type_inflight_committed_count", "batch_aware_committed_tail_potential",
)
FIDX = {name: index for index, name in enumerate(FEATURE_NAMES)}


@dataclass
class ProbeData:
    features: np.ndarray
    masks: np.ndarray
    labels: np.ndarray
    metadata: pd.DataFrame
    raw: dict[str, np.ndarray]


class BatchAwareEncoder:
    def __init__(self, config: dict):
        self.task_types = list(config["workload"]["task_mix"])
        self.gpu_types = sorted({
            str(node["gpu_type"]) for center in config["topology"]["centers"]
            for node in center["nodes"]
        })
        scales = config["ddqn"]["state_normalization"]
        self.network_scale = float(scales["network_delay_scale_s"])
        self.queue_scale = float(scales["queue_depth_scale"])
        self.backlog_scale = float(scales["committed_backlog_scale_s"])
        self.max_slo = max(map(float, config["workload"]["slo_s"].values()))
        self.normal_slowdown = float(config["compute_dynamics"]["normal_factor"])
        self.busy_slowdown = float(config["compute_dynamics"]["busy_factor"])
        self.batch_size = int(config["batch"]["max_batch_size"])

    @staticmethod
    def _soft(value: float, scale: float) -> float:
        value = max(0.0, float(value))
        return value / (value + max(scale, 1e-12))

    @staticmethod
    def _clip(value: float, scale: float) -> float:
        return float(np.clip(float(value) / max(scale, 1e-12), 0.0, 1.0))

    def encode(self, observation: dict) -> np.ndarray:
        task = [float(observation["task_type"] == kind) for kind in self.task_types]
        task.append(self._clip(observation["normalized_slo"], self.max_slo))
        rows = []
        span = max(self.busy_slowdown - self.normal_slowdown, 1e-12)
        for node in observation["nodes"]:
            gpu = [float(node["gpu_type"] == kind) for kind in self.gpu_types]
            slowdown = np.clip(
                (float(node["slowdown_factor"]) - self.normal_slowdown) / span, 0.0, 1.0)
            rows.append(task + gpu + [
                self._soft(node["committed_backlog"], self.backlog_scale),
                float(slowdown), self._soft(node["queue_depth"], self.queue_scale),
                float(node["busy"]), self._clip(node["network_delay"], self.network_scale),
                self._clip(node["tail_same_type_run_length"], self.batch_size),
                float(node["tail_fill_ratio"]),
                float(node["post_dispatch_tail_fill_ratio"]),
                self._clip(node["same_type_inflight_committed_count"], self.batch_size),
                float(node["batch_aware_committed_tail_potential"]),
            ])
        encoded = np.asarray(rows, dtype=np.float32)
        if encoded.shape[1] != len(FEATURE_NAMES) or not np.isfinite(encoded).all():
            raise ValueError("Invalid Batch-aware node feature tensor")
        return encoded


class SharedBatchAwareRanker(nn.Module):
    def __init__(self, hidden_sizes: tuple[int, ...] = (128, 128)):
        super().__init__()
        layers: list[nn.Module] = []
        previous = len(FEATURE_NAMES)
        for width in hidden_sizes:
            layers.extend((nn.Linear(previous, width), nn.ReLU()))
            previous = width
        self.shared_encoder = nn.Sequential(*layers)
        self.shared_scorer = nn.Linear(previous, 1)

    def forward(self, node_features: torch.Tensor,
                action_mask: torch.Tensor | None = None) -> torch.Tensor:
        logits = self.shared_scorer(self.shared_encoder(node_features)).squeeze(-1)
        if action_mask is not None:
            logits = logits.masked_fill(~action_mask.bool(), torch.finfo(logits.dtype).min)
        return logits


def _oracle(simulator: Simulator, task, observation: dict, lambda_batch: float = 1.0):
    rows = []
    mask = np.asarray(observation["action_mask"], dtype=bool)
    for index, node in enumerate(simulator.nodes):
        state = observation["nodes"][index]
        delay = float(state["network_delay"])
        backlog = float(state["committed_backlog"])
        service = float(simulator.estimated_service_time(task, node))
        t1 = float(simulator.base_service_time(task.task_type, node.gpu_type, 1))
        t4 = float(simulator.base_service_time(task.task_type, node.gpu_type, 4))
        opportunity = max(float(state["post_dispatch_tail_fill_ratio"]),
                          float(state["batch_aware_committed_tail_potential"]))
        raw_saving = max(0.0, t1 - t4 / 4.0)
        benefit = opportunity * raw_saving
        base_cost = delay + backlog + service
        score = base_cost - float(lambda_batch) * benefit
        rows.append((delay, backlog, service, t1, t4, opportunity, raw_saving,
                     benefit, base_cost, score, float(state["tail_same_type_run_length"]),
                     float(state["same_type_inflight_committed_count"])))
    matrix = np.asarray(rows, dtype=np.float64)
    masked = np.where(mask, matrix[:, 9], np.inf)
    return int(np.argmin(masked)), matrix


def _collect_trace(config: dict, split: str, scenario: str, load_ratio: float,
                   workload_seed: int, duration: float, encoder: BatchAwareEncoder):
    run_config = clone_config(config)
    run_config["batch"]["enabled"] = True
    run_config["experiment"]["warmup_s"] = 0.0
    run_config["experiment"]["measurement_s"] = duration
    rate = 180.0 * float(load_ratio)
    workload = generate_workload_trace(
        rate, duration, config["workload"]["task_mix"], config["workload"]["slo_s"],
        workload_seed)
    disturbance_seed = workload_seed + 400000 + 1000 * SCENARIOS.index(scenario)
    windows = {"network": [duration * 0.30, duration * 0.70],
               "compute": [duration * 0.30, duration * 0.70]}
    network, compute, _ = build_scenario(run_config, scenario, disturbance_seed, windows)
    simulator = Simulator(run_config, workload, None, network, compute)
    simulator.start()
    rng = np.random.default_rng(workload_seed + 900000)
    node_ids = [node.node_id for node in simulator.nodes]
    features, masks, labels, metadata = [], [], [], []
    raw_rows = []
    for decision_index in range(len(workload)):
        task = simulator.env.run(until=simulator.arrival_store.get())
        observation = batch_aware_observation(simulator, task)
        label, candidate = _oracle(simulator, task, observation)
        features.append(encoder.encode(observation))
        masks.append(np.asarray(observation["action_mask"], dtype=bool))
        labels.append(label)
        metadata.append({
            "split": split, "scenario": scenario, "load_ratio": load_ratio,
            "arrival_rate": rate, "workload_seed": workload_seed,
            "disturbance_seed": disturbance_seed, "decision_index": decision_index,
            "simulation_time": float(simulator.env.now), "task_id": task.task_id,
            "task_type": task.task_type, "label": label, "label_node": node_ids[label],
        })
        raw_rows.append(candidate)
        valid = np.flatnonzero(observation["action_mask"])
        # Fixed behavior mixture is used only for state coverage, never as a label.
        action = label if decision_index % 2 == 0 else int(rng.choice(valid))
        simulator.dispatch(task, action)
    raw_matrix = np.stack(raw_rows)
    names = ("network_delay", "committed_backlog", "estimated_service_time", "t1", "t4",
             "batch_opportunity", "raw_batch_saving", "estimated_batch_benefit",
             "base_cost", "oracle_score", "tail", "same_type_inflight")
    return ProbeData(np.stack(features), np.stack(masks), np.asarray(labels, dtype=np.int64),
                     pd.DataFrame(metadata),
                     {name: raw_matrix[:, :, i] for i, name in enumerate(names)})


def collect_dataset(config: dict, duration: float = 6.0) -> ProbeData:
    if any(seed in FORMAL_TEST_SEEDS for seeds in SPLIT_SEEDS.values() for seed in seeds):
        raise ValueError("Formal frozen-test seeds must not be used by this probe")
    encoder = BatchAwareEncoder(config)
    chunks = []
    for split, seeds in SPLIT_SEEDS.items():
        for scenario in SCENARIOS:
            for load_ratio in LOAD_RATIOS:
                for seed in seeds:
                    chunk = _collect_trace(config, split, scenario, load_ratio, seed,
                                           duration, encoder)
                    chunks.append(chunk)
                    print(f"Batch probe data {split} {scenario} load={load_ratio:.2f} "
                          f"seed={seed}: {len(chunk.labels)} states", flush=True)
    return ProbeData(
        np.concatenate([x.features for x in chunks]),
        np.concatenate([x.masks for x in chunks]),
        np.concatenate([x.labels for x in chunks]),
        pd.concat([x.metadata for x in chunks], ignore_index=True),
        {key: np.concatenate([x.raw[key] for x in chunks]) for key in chunks[0].raw},
    )


def _split_tensors(data: ProbeData, split: str):
    selected = (data.metadata.split.to_numpy() == split)
    return (torch.as_tensor(data.features[selected], dtype=torch.float32),
            torch.as_tensor(data.masks[selected], dtype=torch.bool),
            torch.as_tensor(data.labels[selected], dtype=torch.long))


def _evaluate(model, tensors, batch_size=1024):
    x, masks, labels = tensors
    loader = DataLoader(TensorDataset(x, masks, labels), batch_size=batch_size)
    predictions, probabilities = [], []
    loss_sum = 0.0
    criterion = nn.CrossEntropyLoss(reduction="sum")
    model.eval()
    with torch.no_grad():
        for bx, bm, by in loader:
            logits = model(bx, bm)
            loss_sum += float(criterion(logits, by))
            probabilities.append(torch.softmax(logits, -1).cpu().numpy())
            predictions.append(logits.argmax(-1).cpu().numpy())
    pred = np.concatenate(predictions)
    probs = np.concatenate(probabilities)
    truth = labels.numpy()
    top2 = np.argpartition(probs, -2, axis=1)[:, -2:]
    return ({"samples": len(truth), "cross_entropy_loss": loss_sum / len(truth),
             "top1_accuracy": float(np.mean(pred == truth)),
             "top2_accuracy": float(np.mean(np.any(top2 == truth[:, None], axis=1)))},
            pred, probs)


def train_probe(data: ProbeData, output: Path):
    torch.manual_seed(24001)
    np.random.seed(24001)
    tensors = {split: _split_tensors(data, split) for split in SPLIT_SEEDS}
    model = SharedBatchAwareRanker()
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(24001)
    loader = DataLoader(TensorDataset(*tensors["train"]), batch_size=512,
                        shuffle=True, generator=generator)
    best_loss, best_state, stale = np.inf, None, 0
    for epoch in range(1, 31):
        model.train()
        for bx, bm, by in loader:
            loss = criterion(model(bx, bm), by)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
        validation, _, _ = _evaluate(model, tensors["validation"])
        print(f"Batch probe epoch {epoch}: val_acc={validation['top1_accuracy']:.4f} "
              f"val_loss={validation['cross_entropy_loss']:.4f}", flush=True)
        if validation["cross_entropy_loss"] < best_loss - 1e-5:
            best_loss, best_state, stale = validation["cross_entropy_loss"], copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 5:
                break
    model.load_state_dict(best_state)
    torch.save({"model": model.state_dict(), "feature_names": FEATURE_NAMES,
                "hidden_sizes": [128, 128], "training_seed": 24001},
               output / "batch_aware_ranker.pt")
    metric_rows, evaluations = [], {}
    for split in SPLIT_SEEDS:
        metrics, pred, probs = _evaluate(model, tensors[split])
        metric_rows.append({"split": split, **metrics})
        evaluations[split] = (pred, probs)
    return model, pd.DataFrame(metric_rows), evaluations


def _model_probabilities(model, features, masks):
    with torch.no_grad():
        logits = model(torch.as_tensor(features[None], dtype=torch.float32),
                       torch.as_tensor(masks[None], dtype=torch.bool))
        return torch.softmax(logits, -1).numpy()[0]


def sensitivity_diagnosis(model, data: ProbeData):
    test_indices = np.flatnonzero(data.metadata.split.to_numpy() == "test")
    chosen = test_indices[::max(1, len(test_indices) // 1000)][:1000]
    backlog_values = data.raw["committed_backlog"][test_indices]
    delay_values = data.raw["network_delay"][test_indices]
    backlog_levels = np.quantile(backlog_values, [0.10, 0.90])
    delay_levels = np.quantile(delay_values, [0.10, 0.90])
    encoder_scale_backlog = 0.20
    encoder_scale_delay = 0.05
    rows = []
    for category in ("tail", "network", "slowdown", "backlog", "inflight"):
        consistent = []
        changes = []
        for idx in chosen:
            target = int(data.labels[idx])
            base = data.features[idx].copy()
            mask = data.masks[idx]
            if category == "tail":
                levels = [0, 1, 2, 3]
                probabilities = []
                inflight = base[target, FIDX["same_type_inflight_committed_count"]] * 4
                for value in levels:
                    changed = base.copy()
                    changed[target, FIDX["tail_same_type_run_length"]] = value / 4
                    changed[target, FIDX["tail_fill_ratio"]] = value / 4
                    changed[target, FIDX["post_dispatch_tail_fill_ratio"]] = min((value + 1) / 4, 1)
                    changed[target, FIDX["batch_aware_committed_tail_potential"]] = min((value + inflight + 1) / 4, 1)
                    probabilities.append(_model_probabilities(model, changed, mask)[target])
                delta = probabilities[-1] - probabilities[0]
                consistent.append(delta > 0); changes.append(delta)
                rows.append({"category": category, "case_index": int(idx),
                             "target_node": target, "levels": "0|1|2|3",
                             "probabilities": "|".join(f"{x:.8f}" for x in probabilities),
                             "probability_change": delta, "expected_direction": "increase",
                             "direction_correct": delta > 0})
            else:
                low, high = base.copy(), base.copy()
                if category == "network":
                    low[target, FIDX["network_delay"]] = np.clip(delay_levels[0] / encoder_scale_delay, 0, 1)
                    high[target, FIDX["network_delay"]] = np.clip(delay_levels[1] / encoder_scale_delay, 0, 1)
                    expected = "decrease"
                elif category == "slowdown":
                    low[target, FIDX["slowdown"]], high[target, FIDX["slowdown"]] = 0.0, 1.0
                    expected = "decrease"
                elif category == "backlog":
                    low[target, FIDX["committed_backlog"]] = backlog_levels[0] / (backlog_levels[0] + encoder_scale_backlog)
                    high[target, FIDX["committed_backlog"]] = backlog_levels[1] / (backlog_levels[1] + encoder_scale_backlog)
                    expected = "decrease"
                else:
                    low[target, FIDX["tail_same_type_run_length"]] = 0.5
                    high[target, FIDX["tail_same_type_run_length"]] = 0.5
                    low[target, FIDX["tail_fill_ratio"]] = high[target, FIDX["tail_fill_ratio"]] = 0.5
                    low[target, FIDX["post_dispatch_tail_fill_ratio"]] = high[target, FIDX["post_dispatch_tail_fill_ratio"]] = 0.75
                    low[target, FIDX["same_type_inflight_committed_count"]] = 0.0
                    high[target, FIDX["same_type_inflight_committed_count"]] = 0.25
                    low[target, FIDX["batch_aware_committed_tail_potential"]] = 0.75
                    high[target, FIDX["batch_aware_committed_tail_potential"]] = 1.0
                    expected = "increase"
                p_low = _model_probabilities(model, low, mask)[target]
                p_high = _model_probabilities(model, high, mask)[target]
                delta = p_high - p_low
                ok = delta > 0 if expected == "increase" else delta < 0
                consistent.append(ok); changes.append(delta)
                rows.append({"category": category, "case_index": int(idx),
                             "target_node": target, "levels": "low|high",
                             "probabilities": f"{p_low:.8f}|{p_high:.8f}",
                             "probability_change": delta, "expected_direction": expected,
                             "direction_correct": ok})
    cases = pd.DataFrame(rows)
    summary = cases.groupby("category").agg(
        cases=("case_index", "size"),
        mean_probability_change=("probability_change", "mean"),
        direction_consistency=("direction_correct", "mean")).reset_index()
    return cases, summary


def action_switch_diagnosis(model, data: ProbeData):
    test_indices = np.flatnonzero(data.metadata.split.to_numpy() == "test")
    rows = []
    for category in ("tail", "network", "slowdown", "backlog", "inflight"):
        count = 0
        for idx in test_indices:
            if count >= 400:
                break
            old = int(data.labels[idx]); scores = data.raw["oracle_score"][idx].copy()
            valid = np.flatnonzero(data.masks[idx]); alternatives = valid[valid != old]
            competitor = int(alternatives[np.argmin(scores[alternatives])])
            changed = data.features[idx].copy(); changed_scores = scores.copy()
            if category in ("tail", "inflight"):
                target = competitor
                old_opp = data.raw["batch_opportunity"][idx, target]
                if category == "tail":
                    tail, inflight = 3, data.raw["same_type_inflight"][idx, target]
                else:
                    tail, inflight = 2, 1
                new_opp = min((tail + inflight + 1) / 4, 1.0)
                benefit_delta = (new_opp - old_opp) * data.raw["raw_batch_saving"][idx, target]
                changed_scores[target] -= benefit_delta
                changed[target, FIDX["tail_same_type_run_length"]] = tail / 4
                changed[target, FIDX["tail_fill_ratio"]] = tail / 4
                changed[target, FIDX["post_dispatch_tail_fill_ratio"]] = min((tail + 1) / 4, 1)
                changed[target, FIDX["same_type_inflight_committed_count"]] = min(inflight / 4, 1)
                changed[target, FIDX["batch_aware_committed_tail_potential"]] = new_opp
            else:
                target = old
                gap = max(0.0, scores[competitor] - scores[old]) + 0.01
                if category == "network":
                    changed_scores[target] += gap
                    changed[target, FIDX["network_delay"]] = min(1.0, changed[target, FIDX["network_delay"]] + gap / 0.05)
                elif category == "backlog":
                    changed_scores[target] += gap
                    raw_high = data.raw["committed_backlog"][idx, target] + gap
                    changed[target, FIDX["committed_backlog"]] = raw_high / (raw_high + 0.20)
                else:
                    service = data.raw["estimated_service_time"][idx, target]
                    delta = 0.5 * data.raw["t1"][idx, target]
                    changed_scores[target] += delta
                    changed[target, FIDX["slowdown"]] = 1.0
            new = int(np.argmin(np.where(data.masks[idx], changed_scores, np.inf)))
            if new == old:
                continue
            before = _model_probabilities(model, data.features[idx], data.masks[idx])
            after = _model_probabilities(model, changed, data.masks[idx])
            old_down = after[old] < before[old]
            new_up = after[new] > before[new]
            top1 = int(np.argmax(after)) == new
            rows.append({"category": category, "case_index": int(idx),
                         "old_oracle_node": old, "new_oracle_node": new,
                         "old_probability_decreased": old_down,
                         "new_probability_increased": new_up,
                         "model_top1_switched": top1,
                         "successful_switch": old_down and new_up and top1})
            count += 1
    cases = pd.DataFrame(rows)
    summary = cases.groupby("category").agg(
        oracle_switch_cases=("case_index", "size"),
        old_probability_decrease_ratio=("old_probability_decreased", "mean"),
        new_probability_increase_ratio=("new_probability_increased", "mean"),
        model_top1_switch_ratio=("model_top1_switched", "mean"),
        successful_switch_ratio=("successful_switch", "mean")).reset_index()
    overall = {"category": "overall", "oracle_switch_cases": len(cases),
               "old_probability_decrease_ratio": cases.old_probability_decreased.mean(),
               "new_probability_increase_ratio": cases.new_probability_increased.mean(),
               "model_top1_switch_ratio": cases.model_top1_switched.mean(),
               "successful_switch_ratio": cases.successful_switch.mean()}
    return cases, pd.concat([summary, pd.DataFrame([overall])], ignore_index=True)


def _classification_files(data, evaluations, output):
    test_mask = data.metadata.split.to_numpy() == "test"
    truth = data.labels[test_mask]
    pred = evaluations["test"][0]
    node_ids = [f"N{i + 1}" for i in range(data.features.shape[1])]
    confusion = np.zeros((len(node_ids), len(node_ids)), dtype=int)
    np.add.at(confusion, (truth, pred), 1)
    pd.DataFrame(confusion, index=[f"true_{x}" for x in node_ids],
                 columns=[f"pred_{x}" for x in node_ids]).to_csv(output / "confusion_matrix.csv")
    rows = []
    for i, node in enumerate(node_ids):
        tp, actual, predicted = confusion[i, i], confusion[i].sum(), confusion[:, i].sum()
        rows.append({"node_id": node, "precision": tp / predicted if predicted else 0,
                     "recall": tp / actual if actual else 0,
                     "true_count": actual, "predicted_count": predicted,
                     "true_ratio": actual / len(truth), "predicted_ratio": predicted / len(truth)})
    pd.DataFrame(rows).to_csv(output / "per_node_metrics.csv", index=False)


def _representative_examples(model, data, switch_cases, output):
    test = np.flatnonzero(data.metadata.split.to_numpy() == "test")
    rows = []
    for idx in test[:50]:
        probs = _model_probabilities(model, data.features[idx], data.masks[idx])
        for node in range(data.features.shape[1]):
            rows.append({**data.metadata.iloc[idx].to_dict(), "node_index": node,
                         "action_probability": probs[node],
                         **{key: value[idx, node] for key, value in data.raw.items()}})
    if len(switch_cases):
        rows.extend(switch_cases.head(50).to_dict("records"))
    pd.DataFrame(rows).to_csv(output / "representative_state_examples.csv", index=False)


def _diagnosis(metrics, labels, sensitivity, switches):
    test = metrics[metrics.split == "test"].iloc[0]
    sensitivity_index = sensitivity.set_index("category")
    switch_index = switches.set_index("category")
    required_sensitivity = all(float(sensitivity_index.loc[x, "direction_consistency"]) >= .95
                               for x in ("tail", "network", "slowdown", "backlog"))
    ready = bool(test.top1_accuracy >= .90 and test.top2_accuracy >= .98
                 and required_sensitivity
                 and switch_index.loc["overall", "successful_switch_ratio"] >= .85)
    distribution = labels.groupby("label_node").size() / len(labels)
    collapsed = bool(distribution.max() > .80)
    return f"""# Batch-aware Node-wise Representation Probe Diagnosis

## 结论

`READY_FOR_BATCH_PPO={ready}`

本轮只训练监督 action-ranking probe；没有训练或修改 PPO，没有修改 Reward、baseline、
Batch FIFO 执行器、网络交付或 workload/topology。Oracle 的 `lambda_batch=1.0`。

## A. 是否理解 FIFO 尾部连续同类型任务？

tail direction consistency = {sensitivity_index.loc['tail', 'direction_consistency']:.4f}；
tail=3 相对 tail=0 的平均目标节点概率变化为
{sensitivity_index.loc['tail', 'mean_probability_change']:.6f}。

## B. 是否理解 Batch-4 机会？

监督标签显式使用 `max(post_dispatch_tail_fill_ratio, batch-aware potential)` 与
`T1 - T4/4`。模型是否稳定学会该关系由 tail/inflight sensitivity 与 switch 指标共同判断；
inflight direction consistency = {sensitivity_index.loc['inflight', 'direction_consistency']:.4f}。

## C. 是否盲目追求 Batch？

Oracle 始终以 `base_cost - estimated_batch_benefit` 排序，Batch 收益不能覆盖更大的
network/backlog/service 成本。代表样例保存了每个候选节点的完整成本分解，未改变
FIFO 或主动等待规则。

## D. 是否同时理解 backlog / network / slowdown？

- backlog consistency: {sensitivity_index.loc['backlog', 'direction_consistency']:.4f}
- network consistency: {sensitivity_index.loc['network', 'direction_consistency']:.4f}
- slowdown consistency: {sensitivity_index.loc['slowdown', 'direction_consistency']:.4f}

## E. action-switch 是否可靠？

overall successful switch ratio = {switch_index.loc['overall', 'successful_switch_ratio']:.4f}
（oracle switch cases = {int(switch_index.loc['overall', 'oracle_switch_cases'])}）。

## F. action label 是否塌缩？

最大单节点 label ratio = {distribution.max():.4f}；按预设 0.80 诊断线，
label collapse = {collapsed}。完整分布见 `oracle_label_distribution.csv`。

## G. 数据集是否覆盖场景和负载？

数据覆盖 static/network/compute/combined × 0.60/0.80/0.95/1.00，train/validation/test
使用严格不同的 trace seeds；未使用 formal frozen-test seeds 100001..100010。

## H. 是否进入 Batch PPO？

门槛为 test top1≥0.90、top2≥0.98、tail/network/slowdown/backlog 方向一致率均≥0.95、
overall switch≥0.85。实测 test top1={test.top1_accuracy:.4f}，
top2={test.top2_accuracy:.4f}，因此 `READY_FOR_BATCH_PPO={ready}`。

本轮在此停止，不自动接入 PPO 或进入正式实验。
"""


def run_probe(config: dict, output_dir: str | Path, duration: float = 6.0):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    data = collect_dataset(config, duration)
    dataset_summary = data.metadata.groupby(
        ["split", "scenario", "load_ratio", "arrival_rate"], as_index=False).agg(
            states=("task_id", "size"), traces=("workload_seed", "nunique"))
    dataset_summary.to_csv(output / "dataset_summary.csv", index=False)
    labels = data.metadata.groupby(["split", "label_node"], as_index=False).size()
    labels["ratio_within_split"] = labels["size"] / labels.groupby("split")["size"].transform("sum")
    labels.to_csv(output / "oracle_label_distribution.csv", index=False)
    model, metrics, evaluations = train_probe(data, output)
    metrics.to_csv(output / "probe_metrics.csv", index=False)
    _classification_files(data, evaluations, output)
    sensitivity_cases, sensitivity = sensitivity_diagnosis(model, data)
    sensitivity.to_csv(output / "sensitivity_results.csv", index=False)
    sensitivity_cases.to_csv(output / "sensitivity_cases.csv", index=False)
    switch_cases, switches = action_switch_diagnosis(model, data)
    switches.to_csv(output / "action_switch_results.csv", index=False)
    switch_cases.to_csv(output / "action_switch_cases.csv", index=False)
    _representative_examples(model, data, switch_cases, output)
    (output / "diagnosis.md").write_text(
        _diagnosis(metrics, data.metadata[data.metadata.split == "test"],
                   sensitivity, switches), encoding="utf-8")
    (output / "manifest.json").write_text(json.dumps({
        "scenarios": SCENARIOS, "load_ratios": LOAD_RATIOS,
        "split_seeds": SPLIT_SEEDS, "formal_test_seeds_used": False,
        "trace_duration_s": duration, "lambda_batch": 1.0,
        "feature_names": FEATURE_NAMES, "shared_parameters_across_nodes": True,
        "ppo_training": False, "reward_modified": False,
        "batch_executor_modified": False,
    }, indent=2), encoding="utf-8")
    return {"metrics": metrics, "sensitivity": sensitivity, "switches": switches}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/batch_aware_representation_probe")
    parser.add_argument("--duration", type=float, default=6.0)
    args = parser.parse_args()
    result = run_probe(load_config(args.config), args.output_dir, args.duration)
    print(result["metrics"].to_string(index=False))


if __name__ == "__main__":
    main()
