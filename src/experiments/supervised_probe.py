from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import benchmark_table, clone_config, load_config
from src.core.simulator import Simulator
from src.experiments.scenarios import build_scenario
from src.policies.greedy import GreedyPolicy
from src.policies.ppo import ActorCritic
from src.rl.state_encoder import StateEncoder
from src.workload.trace import generate_workload_trace


SPLITS = ("train", "validation", "test")
FEATURES = ("committed_backlog", "network_delay", "slowdown_factor")


def _node_metadata(config: dict) -> tuple[list[str], list[str], list[str]]:
    node_ids, center_ids, gpu_types = [], [], []
    for center in config["topology"]["centers"]:
        for node in center["nodes"]:
            node_ids.append(str(node["node_id"]))
            center_ids.append(str(center["center_id"]))
            gpu_types.append(str(node["gpu_type"]))
    return node_ids, center_ids, gpu_types


def _collect_trace(config: dict, scenario: str, workload_seed: int,
                   disturbance_seed: int, duration: float, rate: float,
                   windows: dict, split: str) -> pd.DataFrame:
    run_config = clone_config(config)
    run_config["experiment"]["warmup_s"] = 0.0
    run_config["experiment"]["measurement_s"] = duration
    workload = generate_workload_trace(
        rate, duration, config["workload"]["task_mix"],
        config["workload"]["slo_s"], workload_seed)
    network, compute, _ = build_scenario(
        run_config, scenario, disturbance_seed, windows)
    simulator = Simulator(run_config, workload, None, network, compute)
    simulator.start()
    encoder = StateEncoder(config)
    greedy = GreedyPolicy()
    node_ids, center_ids, gpu_types = _node_metadata(config)
    center_order = [str(center["center_id"]) for center in config["topology"]["centers"]]
    center_index = {center: index for index, center in enumerate(center_order)}
    rows = []
    for decision_index in range(len(workload)):
        task = simulator.env.run(until=simulator.arrival_store.get())
        observation = simulator.observe(task)
        state = encoder.encode(observation)
        label = greedy.select_node(task, simulator)
        costs = [float(simulator.estimated_cost(task, index))
                 for index in range(len(node_ids))]
        row = {
            "split": split, "scenario": scenario,
            "workload_seed": workload_seed, "disturbance_seed": disturbance_seed,
            "decision_index": decision_index, "simulation_time": float(simulator.env.now),
            "task_id": task.task_id, "task_type": task.task_type,
            "task_slo_s": float(task.slo_s), "label": int(label),
            "label_node": node_ids[label],
        }
        row.update({f"state_{index}": float(value) for index, value in enumerate(state)})
        for index, (node_id, center_id, gpu_type) in enumerate(
                zip(node_ids, center_ids, gpu_types)):
            node = observation["nodes"][index]
            row.update({
                f"{node_id}_center": center_id,
                f"{node_id}_gpu_type": gpu_type,
                f"{node_id}_network_delay": float(
                    observation["center_network_delays"][center_index[center_id]]),
                f"{node_id}_committed_backlog": float(node["committed_backlog"]),
                f"{node_id}_slowdown_factor": float(node["slowdown_factor"]),
                f"{node_id}_queue_depth": float(node["queue_depth"]),
                f"{node_id}_busy": float(node["busy"]),
                f"{node_id}_estimated_service_time": float(
                    simulator.estimated_service_time(task, simulator.nodes[index])),
                f"{node_id}_greedy_cost": costs[index],
            })
        rows.append(row)
        simulator.dispatch(task, label)
    return pd.DataFrame(rows)


def collect_dataset(config: dict) -> pd.DataFrame:
    settings = config["experiment"]["supervised_probe"]
    reference = float(settings["lambda_ref_rr"])
    rate = reference * float(settings["load_ratio"])
    duration = float(settings["trace_duration_s"])
    windows = {
        "network": list(map(float, settings["network_window"])),
        "compute": list(map(float, settings["compute_window"])),
    }
    frames = []
    for split in SPLITS:
        seeds = list(map(int, settings[f"{split}_seeds"]))
        for scenario_index, scenario in enumerate(settings["scenarios"]):
            for trace_index, workload_seed in enumerate(seeds):
                disturbance_seed = workload_seed + 500000 + 1000 * scenario_index
                frame = _collect_trace(
                    config, str(scenario), workload_seed, disturbance_seed,
                    duration, rate, windows, split)
                frames.append(frame)
                print(f"Probe data {split} {scenario} trace {trace_index + 1}/{len(seeds)}: "
                      f"{len(frame)} states", flush=True)
    return pd.concat(frames, ignore_index=True)


def _state_columns(frame: pd.DataFrame) -> list[str]:
    return sorted((column for column in frame if column.startswith("state_")),
                  key=lambda column: int(column.split("_")[1]))


def _evaluate(model: nn.Module, states: torch.Tensor, labels: torch.Tensor,
              batch_size: int) -> tuple[dict, np.ndarray, np.ndarray]:
    model.eval()
    losses, predictions, probabilities = [], [], []
    criterion = nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for start in range(0, len(states), batch_size):
            x = states[start:start + batch_size]
            y = labels[start:start + batch_size]
            logits = model(x)
            losses.append(float(criterion(logits, y).item()))
            probabilities.append(torch.softmax(logits, dim=-1).cpu().numpy())
            predictions.append(logits.argmax(dim=-1).cpu().numpy())
    probs = np.concatenate(probabilities)
    predicted = np.concatenate(predictions)
    true = labels.cpu().numpy()
    top2 = np.argpartition(-probs, kth=1, axis=1)[:, :2]
    metrics = {
        "samples": len(true),
        "cross_entropy_loss": sum(losses) / max(1, len(true)),
        "top1_accuracy": float((predicted == true).mean()),
        "top2_accuracy": float(np.any(top2 == true[:, None], axis=1).mean()),
    }
    return metrics, predicted, probs


def train_probe(config: dict, dataset: pd.DataFrame, output: Path):
    settings = config["experiment"]["supervised_probe"]
    seed = int(settings["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    columns = _state_columns(dataset)
    node_ids, _, _ = _node_metadata(config)
    tensors = {}
    for split in SPLITS:
        frame = dataset[dataset.split == split]
        tensors[split] = (
            torch.as_tensor(frame[columns].to_numpy(np.float32, copy=True)),
            torch.as_tensor(frame.label.to_numpy(np.int64, copy=True)),
        )
    model = ActorCritic(
        len(columns), len(node_ids), list(config["ppo"]["hidden_sizes"])).actor
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(settings["learning_rate"]))
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(*tensors["train"]), batch_size=int(settings["batch_size"]),
        shuffle=True, generator=generator)
    best_state, best_loss, stale = None, float("inf"), 0
    log_rows = []
    for epoch in range(1, int(settings["max_epochs"]) + 1):
        model.train()
        total_loss, total_correct, count = 0.0, 0, 0
        for states, labels in loader:
            logits = model(states)
            loss = criterion(logits, labels)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * len(labels)
            total_correct += int((logits.argmax(dim=-1) == labels).sum().item())
            count += len(labels)
        validation, _, _ = _evaluate(
            model, *tensors["validation"], int(settings["batch_size"]))
        row = {
            "epoch": epoch,
            "train_cross_entropy_loss": total_loss / max(1, count),
            "train_accuracy": total_correct / max(1, count),
            "validation_cross_entropy_loss": validation["cross_entropy_loss"],
            "validation_accuracy": validation["top1_accuracy"],
            "validation_top2_accuracy": validation["top2_accuracy"],
        }
        log_rows.append(row)
        print(f"Probe epoch {epoch}: train_acc={row['train_accuracy']:.4f} "
              f"val_acc={row['validation_accuracy']:.4f} "
              f"val_loss={row['validation_cross_entropy_loss']:.4f}", flush=True)
        if validation["cross_entropy_loss"] < best_loss - 1e-8:
            best_loss = validation["cross_entropy_loss"]
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
            if stale >= int(settings["validation_patience"]):
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    torch.save({
        "actor": model.state_dict(), "input_size": len(columns),
        "action_size": len(node_ids), "hidden_sizes": list(config["ppo"]["hidden_sizes"]),
        "state_columns": columns, "training_seed": seed,
    }, output / "supervised_actor.pt")
    training_log = pd.DataFrame(log_rows)
    training_log.to_csv(output / "training_log.csv", index=False)

    metric_rows, prediction_frames = [], []
    test_predictions = test_probabilities = None
    for split in SPLITS:
        split_frame = dataset[dataset.split == split].reset_index(drop=True)
        metrics, predicted, probabilities = _evaluate(
            model, *tensors[split], int(settings["batch_size"]))
        metric_rows.append({"split": split, **metrics})
        predictions_frame = split_frame[[
            "scenario", "workload_seed", "decision_index", "task_id",
            "task_type", "label", "label_node"
        ]].copy()
        predictions_frame["predicted"] = predicted
        predictions_frame["predicted_node"] = [node_ids[index] for index in predicted]
        for index, node_id in enumerate(node_ids):
            predictions_frame[f"p_{node_id}"] = probabilities[:, index]
        predictions_frame.insert(0, "split", split)
        prediction_frames.append(predictions_frame)
        if split == "test":
            test_predictions, test_probabilities = predicted, probabilities
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)

    test = dataset[dataset.split == "test"].reset_index(drop=True)
    true = test.label.to_numpy(int)
    confusion = np.zeros((len(node_ids), len(node_ids)), dtype=int)
    np.add.at(confusion, (true, test_predictions), 1)
    confusion_frame = pd.DataFrame(
        confusion, index=[f"true_{node}" for node in node_ids],
        columns=[f"pred_{node}" for node in node_ids])
    confusion_frame.to_csv(output / "confusion_matrix.csv")
    rows = []
    for index, node_id in enumerate(node_ids):
        tp = confusion[index, index]
        predicted_count = confusion[:, index].sum()
        true_count = confusion[index, :].sum()
        rows.append({
            "node_id": node_id,
            "precision": float(tp / predicted_count) if predicted_count else 0.0,
            "recall": float(tp / true_count) if true_count else 0.0,
            "true_count": int(true_count),
            "predicted_count": int(predicted_count),
            "true_action_ratio": float(true_count / len(true)),
            "predicted_action_ratio": float(predicted_count / len(true)),
        })
    node_metrics = pd.DataFrame(rows)
    node_metrics.to_csv(output / "per_node_metrics.csv", index=False)
    return model, metrics, training_log, node_metrics


def _observation_from_row(row: pd.Series, config: dict) -> dict:
    node_ids, _, _ = _node_metadata(config)
    centers = [str(c["center_id"]) for c in config["topology"]["centers"]]
    center_delay = {}
    nodes = []
    for node_id in node_ids:
        center_delay[str(row[f"{node_id}_center"])] = float(
            row[f"{node_id}_network_delay"])
        nodes.append({
            "gpu_type": str(row[f"{node_id}_gpu_type"]),
            "slowdown_factor": float(row[f"{node_id}_slowdown_factor"]),
            "queue_depth": float(row[f"{node_id}_queue_depth"]),
            "committed_backlog": float(row[f"{node_id}_committed_backlog"]),
            "busy": float(row[f"{node_id}_busy"]),
        })
    return {
        "task_type": str(row.task_type), "normalized_slo": float(row.task_slo_s),
        "center_network_delays": [center_delay[center] for center in centers],
        "nodes": nodes, "action_mask": np.ones(len(node_ids), dtype=bool),
    }


def _probabilities(model: nn.Module, encoder: StateEncoder,
                   observation: dict) -> np.ndarray:
    state = torch.as_tensor(
        encoder.encode(observation), dtype=torch.float32).unsqueeze(0)
    with torch.no_grad():
        return torch.softmax(model(state), dim=-1).squeeze(0).cpu().numpy()


def _training_values(dataset: pd.DataFrame, node_ids: list[str],
                     feature: str) -> np.ndarray:
    train = dataset[dataset.split == "train"]
    suffix = feature
    values = np.concatenate([
        train[f"{node}_{suffix}"].to_numpy(float) for node in node_ids
    ])
    return values


def state_sensitivity(config: dict, dataset: pd.DataFrame,
                      model: nn.Module) -> tuple[pd.DataFrame, pd.DataFrame]:
    encoder = StateEncoder(config)
    node_ids, center_ids, _ = _node_metadata(config)
    test = dataset[dataset.split == "test"].reset_index(drop=True)
    chosen = np.linspace(0, len(test) - 1, min(1000, len(test)), dtype=int)
    backlog = _training_values(dataset, node_ids, "committed_backlog")
    backlog_values = [(f"p{q}", float(np.quantile(backlog, q / 100)))
                      for q in (10, 50, 90, 95)]
    center_base = {
        str(center["center_id"]): float(center["base_network_delay_s"])
        for center in config["topology"]["centers"]
    }
    rows = []
    for case_id, row_index in enumerate(chosen):
        row = test.iloc[row_index]
        target_index = int(row.label)
        target_node = node_ids[target_index]
        target_center = center_ids[target_index]
        original = _observation_from_row(row, config)
        original_probability = float(
            _probabilities(model, encoder, original)[target_index])
        interventions = {
            "committed_backlog": backlog_values,
            "network_delay": [
                ("normal", center_base[target_center]),
                ("disturbance", center_base[target_center] + 0.020),
            ],
            "slowdown_factor": [("normal", 1.0), ("disturbance", 1.5)],
        }
        center_position = list(center_base).index(target_center)
        for feature, values in interventions.items():
            for level, value in values:
                changed = copy.deepcopy(original)
                if feature == "network_delay":
                    changed["center_network_delays"][center_position] = value
                else:
                    changed["nodes"][target_index][feature] = value
                probability = float(
                    _probabilities(model, encoder, changed)[target_index])
                delta = probability - original_probability
                rows.append({
                    "case_id": case_id, "test_row": int(row_index),
                    "scenario": row.scenario, "task_type": row.task_type,
                    "target_node": target_node, "feature": feature,
                    "intervention_level": level, "intervention_value": value,
                    "original_probability": original_probability,
                    "intervened_probability": probability,
                    "absolute_change": abs(delta),
                    "signed_change_from_original": delta,
                    "relative_change": delta / max(original_probability, 1e-12),
                })
    frame = pd.DataFrame(rows)
    summaries = []
    threshold = float(config["experiment"]["supervised_probe"]
                      ["sensitivity_probability_threshold"])
    for feature, group in frame.groupby("feature", sort=False):
        ordered_levels = (["p10", "p50", "p90", "p95"]
                          if feature == "committed_backlog"
                          else ["normal", "disturbance"])
        pivot = group.pivot(index="case_id", columns="intervention_level",
                            values="intervened_probability")
        low, high = ordered_levels[0], ordered_levels[-1]
        changes = pivot[high] - pivot[low]
        summaries.append({
            "feature": feature, "cases": len(pivot),
            "low_level": low, "high_level": high,
            "mean_low_probability": float(pivot[low].mean()),
            "mean_high_probability": float(pivot[high].mean()),
            "mean_signed_change": float(changes.mean()),
            "mean_absolute_change": float(changes.abs().mean()),
            "mean_relative_change": float(
                (changes / pivot[low].clip(lower=1e-12)).mean()),
            "expected_direction_ratio": float((changes < 0.0).mean()),
            "expected_direction": bool(changes.mean() < 0.0),
            "practically_significant": bool(abs(changes.mean()) >= threshold),
        })
    return frame, pd.DataFrame(summaries)


def _greedy_costs(observation: dict, task_type: str, config: dict) -> np.ndarray:
    benchmarks = benchmark_table(config)
    _, center_ids, gpu_types = _node_metadata(config)
    centers = [str(center["center_id"]) for center in config["topology"]["centers"]]
    center_index = {center: index for index, center in enumerate(centers)}
    costs = []
    for index, (center, gpu) in enumerate(zip(center_ids, gpu_types)):
        node = observation["nodes"][index]
        costs.append(
            float(observation["center_network_delays"][center_index[center]])
            + float(node["committed_backlog"])
            + float(benchmarks[(task_type, gpu)]) * float(node["slowdown_factor"]))
    return np.asarray(costs)


def action_switch_test(config: dict, dataset: pd.DataFrame,
                       model: nn.Module) -> tuple[pd.DataFrame, pd.DataFrame]:
    encoder = StateEncoder(config)
    node_ids, center_ids, _ = _node_metadata(config)
    test = dataset[dataset.split == "test"].reset_index(drop=True)
    chosen = np.linspace(0, len(test) - 1, min(1500, len(test)), dtype=int)
    backlog = _training_values(dataset, node_ids, "committed_backlog")
    backlog_grid = sorted(set(float(np.quantile(backlog, q))
                              for q in np.linspace(0.10, 1.0, 19)))
    center_base = {
        str(center["center_id"]): float(center["base_network_delay_s"])
        for center in config["topology"]["centers"]
    }
    centers = list(center_base)
    rows = []
    for case_id, row_index in enumerate(chosen):
        row = test.iloc[row_index]
        observation = _observation_from_row(row, config)
        original_costs = _greedy_costs(observation, str(row.task_type), config)
        target = int(np.lexsort((np.asarray(node_ids), original_costs))[0])
        original_probabilities = _probabilities(model, encoder, observation)
        grids = {
            "committed_backlog": [float(observation["nodes"][target]["committed_backlog"]),
                                  *backlog_grid],
            "network_delay": [
                float(observation["center_network_delays"][
                    centers.index(center_ids[target])]),
                center_base[center_ids[target]] + 0.020,
            ],
            "slowdown_factor": [
                float(observation["nodes"][target]["slowdown_factor"]), 1.5],
        }
        for feature, raw_grid in grids.items():
            start_value = raw_grid[0]
            grid = sorted(set(value for value in raw_grid if value >= start_value - 1e-12))
            switched = None
            for value in grid[1:]:
                changed = copy.deepcopy(observation)
                if feature == "network_delay":
                    changed["center_network_delays"][
                        centers.index(center_ids[target])] = value
                else:
                    changed["nodes"][target][feature] = value
                costs = _greedy_costs(changed, str(row.task_type), config)
                new_action = int(np.lexsort((np.asarray(node_ids), costs))[0])
                if new_action != target:
                    switched = (value, changed, new_action)
                    break
            if switched is None:
                continue
            value, changed, new_action = switched
            changed_probabilities = _probabilities(model, encoder, changed)
            target_down = bool(changed_probabilities[target]
                               < original_probabilities[target])
            new_up = bool(changed_probabilities[new_action]
                          > original_probabilities[new_action])
            top1_switch = bool(int(np.argmax(changed_probabilities)) == new_action)
            rows.append({
                "case_id": case_id, "test_row": int(row_index),
                "scenario": row.scenario, "task_type": row.task_type,
                "feature": feature, "original_node": node_ids[target],
                "new_greedy_node": node_ids[new_action],
                "original_value": start_value, "switch_value": value,
                "original_node_probability_before": float(original_probabilities[target]),
                "original_node_probability_after": float(changed_probabilities[target]),
                "new_node_probability_before": float(original_probabilities[new_action]),
                "new_node_probability_after": float(changed_probabilities[new_action]),
                "original_node_probability_decreased": target_down,
                "new_node_probability_increased": new_up,
                "mlp_top1_before": node_ids[int(np.argmax(original_probabilities))],
                "mlp_top1_after": node_ids[int(np.argmax(changed_probabilities))],
                "mlp_top1_switched_to_new_greedy": top1_switch,
                "successful_switch": bool(target_down and new_up and top1_switch),
            })
    frame = pd.DataFrame(rows)
    summaries = []
    for feature, group in frame.groupby("feature", sort=False):
        summaries.append({
            "feature": feature, "greedy_switch_cases": len(group),
            "original_probability_decrease_ratio": float(
                group.original_node_probability_decreased.mean()),
            "new_probability_increase_ratio": float(
                group.new_node_probability_increased.mean()),
            "mlp_top1_switch_ratio": float(
                group.mlp_top1_switched_to_new_greedy.mean()),
            "successful_switch_ratio": float(group.successful_switch.mean()),
        })
    if len(frame):
        summaries.append({
            "feature": "all", "greedy_switch_cases": len(frame),
            "original_probability_decrease_ratio": float(
                frame.original_node_probability_decreased.mean()),
            "new_probability_increase_ratio": float(
                frame.new_node_probability_increased.mean()),
            "mlp_top1_switch_ratio": float(
                frame.mlp_top1_switched_to_new_greedy.mean()),
            "successful_switch_ratio": float(frame.successful_switch.mean()),
        })
    return frame, pd.DataFrame(summaries)


def _markdown_table(frame: pd.DataFrame, columns: list[str]) -> str:
    shown = frame[columns].copy()
    for column in shown.select_dtypes(include="number").columns:
        shown[column] = shown[column].map(
            lambda value: "" if pd.isna(value) else f"{value:.6f}")
    header = "| " + " | ".join(columns) + " |"
    rule = "| " + " | ".join("---" for _ in columns) + " |"
    rows = ["| " + " | ".join(map(str, row)) + " |"
            for row in shown.itertuples(index=False, name=None)]
    return "\n".join([header, rule, *rows])


def _diagnosis(config: dict, metrics: pd.DataFrame, node_metrics: pd.DataFrame,
               sensitivity: pd.DataFrame, switches: pd.DataFrame,
               distribution: pd.DataFrame) -> str:
    settings = config["experiment"]["supervised_probe"]
    test = metrics[metrics.split == "test"].iloc[0]
    high_accuracy = bool(
        test.top1_accuracy >= float(settings["high_accuracy_threshold"]))
    response_ok = bool(
        sensitivity.expected_direction.all()
        and sensitivity.practically_significant.all())
    all_switch = switches[switches.feature == "all"].iloc[0]
    switch_ok = bool(
        all_switch.successful_switch_ratio
        >= float(settings["switch_success_threshold"]))
    representation_ok = high_accuracy and response_ok and switch_ok
    if representation_ok:
        verdict = (
            "\u5f53\u524d State + flat MLP \u5177\u5907\u8868\u8fbe\u52a8\u6001\u8c03\u5ea6\u5173\u7cfb\u7684\u80fd\u529b\uff0c"
            "PPO \u52a8\u6001\u54cd\u5e94\u4e0d\u8db3\u66f4\u53ef\u80fd\u6765\u81ea RL reward / temporal credit assignment\u3002"
            "\u4e0b\u4e00\u6b65\u518d\u5355\u72ec\u7814\u7a76 counterfactual attribution\u3002")
    else:
        verdict = (
            "\u5f53\u524d flat MLP representation \u53ef\u80fd\u662f\u4e3b\u8981\u74f6\u9888\uff0c"
            "\u4e0b\u4e00\u6b65\u518d\u5355\u72ec\u7814\u7a76 node-wise encoder / "
            "task-node matching / attention\u3002")
    return f"""# Supervised Representation Probe Diagnosis

## Verdict

**{verdict}**

This run is diagnostic only. It does not modify PPO, reward, state, simulator,
normalization, committed backlog, GAE, workload, topology, or disturbance parameters.

## Required answers

- A. Can the current flat MLP accurately imitate Greedy node selection? **{high_accuracy}**
  (test top-1 accuracy {float(test.top1_accuracy):.6f}, threshold
  {float(settings['high_accuracy_threshold']):.2f}).
- B. With direct labels, does it learn decreasing probability for increased backlog,
  network delay, and slowdown? **{response_ok}**
- C. When Greedy changes its best node, does the MLP follow the switch? **{switch_ok}**
  ({int(all_switch.greedy_switch_cases)} cases, successful switch ratio
  {float(all_switch.successful_switch_ratio):.6f}, threshold
  {float(settings['switch_success_threshold']):.2f}).

## Accuracy and cross entropy

{_markdown_table(metrics, ["split", "samples", "cross_entropy_loss",
                           "top1_accuracy", "top2_accuracy"])}

## Per-node precision, recall, and action distributions

{_markdown_table(node_metrics, ["node_id", "precision", "recall", "true_count",
                                "predicted_count", "true_action_ratio",
                                "predicted_action_ratio"])}

## In-distribution state sensitivity

The practical mean probability-change threshold was fixed before training at
{float(settings['sensitivity_probability_threshold']):.3f}.

{_markdown_table(sensitivity, ["feature", "cases", "low_level", "high_level",
                               "mean_low_probability", "mean_high_probability",
                               "mean_signed_change", "mean_relative_change",
                               "expected_direction_ratio", "expected_direction",
                               "practically_significant"])}

## Greedy action-switch test

Success requires all three conditions in the same case: the old-best probability
decreases, the new-best probability increases, and MLP top-1 becomes the new Greedy
action.

{_markdown_table(switches, ["feature", "greedy_switch_cases",
                            "original_probability_decrease_ratio",
                            "new_probability_increase_ratio",
                            "mlp_top1_switch_ratio", "successful_switch_ratio"])}

## Training-state raw distributions

{_markdown_table(distribution, ["feature", "samples", "p10", "p50", "p90",
                                "p95", "p99", "max"])}

The experiment stops at this representation diagnosis and does not automatically
implement either proposed next-stage mechanism.
"""


def run_supervised_probe(
    config: dict, output_dir: str | Path = "outputs/supervised_probe"
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    dataset = collect_dataset(config)
    dataset.to_csv(output / "state_dataset.csv", index=False)
    node_ids, _, _ = _node_metadata(config)
    distribution_rows = []
    for feature in FEATURES:
        values = _training_values(dataset, node_ids, feature)
        distribution_rows.append({
            "feature": feature, "samples": len(values),
            "p10": float(np.quantile(values, 0.10)),
            "p50": float(np.quantile(values, 0.50)),
            "p90": float(np.quantile(values, 0.90)),
            "p95": float(np.quantile(values, 0.95)),
            "p99": float(np.quantile(values, 0.99)),
            "max": float(values.max()),
        })
    distribution = pd.DataFrame(distribution_rows)
    distribution.to_csv(output / "training_state_distribution.csv", index=False)
    model, metrics, training_log, node_metrics = train_probe(
        config, dataset, output)
    sensitivity_cases, sensitivity_summary = state_sensitivity(
        config, dataset, model)
    switch_cases, switch_summary = action_switch_test(config, dataset, model)
    sensitivity_cases.to_csv(output / "state_sensitivity_cases.csv", index=False)
    sensitivity_summary.to_csv(output / "state_sensitivity_summary.csv", index=False)
    switch_cases.to_csv(output / "action_switch_cases.csv", index=False)
    switch_summary.to_csv(output / "action_switch_summary.csv", index=False)
    (output / "diagnosis.md").write_text(
        _diagnosis(config, metrics, node_metrics, sensitivity_summary,
                   switch_summary, distribution), encoding="utf-8")
    settings = config["experiment"]["supervised_probe"]
    split_counts = dataset.groupby(["split", "scenario"]).size().rename(
        "states").reset_index().to_dict("records")
    manifest = {
        "scenarios": list(settings["scenarios"]),
        "lambda_ref_rr": float(settings["lambda_ref_rr"]),
        "load_ratio": float(settings["load_ratio"]),
        "actual_arrival_rate": (
            float(settings["lambda_ref_rr"]) * float(settings["load_ratio"])),
        "trace_duration_s": float(settings["trace_duration_s"]),
        "train_seeds": list(settings["train_seeds"]),
        "validation_seeds": list(settings["validation_seeds"]),
        "test_seeds": list(settings["test_seeds"]),
        "trace_splits_are_independent": True,
        "split_state_counts": split_counts,
        "label_policy": "unchanged GreedyPolicy",
        "label_cost": "network_delay + committed_backlog + estimated_service_time",
        "actor_hidden_sizes": list(config["ppo"]["hidden_sizes"]),
        "training_method": "cross_entropy_only",
        "ppo_used": False, "reward_used": False, "gae_used": False,
        "rl_rollout_used": False, "existing_system_modified": False,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "metrics": metrics, "sensitivity": sensitivity_summary,
        "switches": switch_summary, "training_log": training_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/supervised_probe")
    args = parser.parse_args()
    result = run_supervised_probe(load_config(args.config), args.output_dir)
    print(result["metrics"].to_string(index=False))
    print(result["sensitivity"].to_string(index=False))
    print(result["switches"].to_string(index=False))


if __name__ == "__main__":
    main()
