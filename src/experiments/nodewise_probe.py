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

from src.config import load_config
from src.experiments.supervised_probe import (
    SPLITS,
    _evaluate,
    _markdown_table,
    _node_metadata,
    _state_columns,
    action_switch_test,
    state_sensitivity,
)
from src.workload.trace import file_sha256


class SharedNodeWiseActor(nn.Module):
    """Shared node encoder/scorer over node-local slices of the existing state."""

    def __init__(self, config: dict, hidden_sizes: list[int]):
        super().__init__()
        self.task_width = len(config["workload"]["task_mix"]) + 1
        self.center_count = len(config["topology"]["centers"])
        self.gpu_count = len({
            str(node["gpu_type"]) for center in config["topology"]["centers"]
            for node in center["nodes"]
        })
        node_ids, center_ids, _ = _node_metadata(config)
        self.node_count = len(node_ids)
        centers = [str(center["center_id"]) for center in config["topology"]["centers"]]
        self.register_buffer(
            "node_center_indices",
            torch.as_tensor([centers.index(center) for center in center_ids],
                            dtype=torch.long))
        node_input_size = self.task_width + self.gpu_count + 5
        layers: list[nn.Module] = []
        previous = node_input_size
        for width in hidden_sizes:
            layers.extend([nn.Linear(previous, width), nn.ReLU()])
            previous = width
        self.shared_encoder = nn.Sequential(*layers)
        self.shared_scorer = nn.Linear(previous, 1)

    def node_inputs(self, states: torch.Tensor) -> torch.Tensor:
        task = states[:, :self.task_width]
        delays = states[:, self.task_width:self.task_width + self.center_count]
        node_start = self.task_width + self.center_count
        stride = self.gpu_count + 4
        nodes = states[:, node_start:].reshape(-1, self.node_count, stride)
        task_for_nodes = task.unsqueeze(1).expand(-1, self.node_count, -1)
        gpu = nodes[:, :, :self.gpu_count]
        slowdown = nodes[:, :, self.gpu_count:self.gpu_count + 1]
        queue = nodes[:, :, self.gpu_count + 1:self.gpu_count + 2]
        backlog = nodes[:, :, self.gpu_count + 2:self.gpu_count + 3]
        busy = nodes[:, :, self.gpu_count + 3:self.gpu_count + 4]
        node_delay = delays[:, self.node_center_indices].unsqueeze(-1)
        return torch.cat([
            task_for_nodes, gpu, backlog, slowdown, queue, busy, node_delay
        ], dim=-1)

    def forward(self, states: torch.Tensor) -> torch.Tensor:
        embeddings = self.shared_encoder(self.node_inputs(states))
        return self.shared_scorer(embeddings).squeeze(-1)


def _train(config: dict, dataset: pd.DataFrame, output: Path):
    settings = config["experiment"]["nodewise_probe"]
    seed = int(settings["seed"])
    np.random.seed(seed)
    torch.manual_seed(seed)
    columns = _state_columns(dataset)
    tensors = {}
    for split in SPLITS:
        frame = dataset[dataset.split == split]
        tensors[split] = (
            torch.as_tensor(frame[columns].to_numpy(np.float32, copy=True)),
            torch.as_tensor(frame.label.to_numpy(np.int64, copy=True)),
        )
    model = SharedNodeWiseActor(
        config, list(map(int, settings["shared_hidden_sizes"])))
    optimizer = torch.optim.Adam(
        model.parameters(), lr=float(settings["learning_rate"]))
    criterion = nn.CrossEntropyLoss()
    generator = torch.Generator().manual_seed(seed)
    loader = DataLoader(
        TensorDataset(*tensors["train"]),
        batch_size=int(settings["batch_size"]), shuffle=True, generator=generator)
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
        print(f"Node-wise epoch {epoch}: train_acc={row['train_accuracy']:.4f} "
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
        "model": model.state_dict(), "state_columns": columns,
        "shared_hidden_sizes": list(settings["shared_hidden_sizes"]),
        "training_seed": seed,
    }, output / "nodewise_actor.pt")
    training_log = pd.DataFrame(log_rows)
    training_log.to_csv(output / "training_log.csv", index=False)
    return model, tensors, training_log


def _classification_outputs(config: dict, dataset: pd.DataFrame,
                            model: nn.Module, tensors: dict, output: Path):
    settings = config["experiment"]["nodewise_probe"]
    node_ids, _, _ = _node_metadata(config)
    metric_rows, prediction_frames = [], []
    test_predictions = None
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
            test_predictions = predicted
    metrics = pd.DataFrame(metric_rows)
    predictions = pd.concat(prediction_frames, ignore_index=True)
    metrics.to_csv(output / "metrics.csv", index=False)
    predictions.to_csv(output / "predictions.csv", index=False)

    test = dataset[dataset.split == "test"].reset_index(drop=True)
    true = test.label.to_numpy(int)
    confusion = np.zeros((len(node_ids), len(node_ids)), dtype=int)
    np.add.at(confusion, (true, test_predictions), 1)
    pd.DataFrame(
        confusion, index=[f"true_{node}" for node in node_ids],
        columns=[f"pred_{node}" for node in node_ids]
    ).to_csv(output / "confusion_matrix.csv")
    rows = []
    for index, node_id in enumerate(node_ids):
        tp = confusion[index, index]
        predicted_count = confusion[:, index].sum()
        true_count = confusion[index].sum()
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
    return metrics, node_metrics


def _comparison(flat_metrics: pd.DataFrame, flat_switches: pd.DataFrame,
                node_metrics: pd.DataFrame,
                node_switches: pd.DataFrame) -> pd.DataFrame:
    rows = []
    flat_test = flat_metrics[flat_metrics.split == "test"].iloc[0]
    node_test = node_metrics[node_metrics.split == "test"].iloc[0]
    rows.extend([
        {"metric": "test_top1_accuracy",
         "flat_mlp": float(flat_test.top1_accuracy),
         "node_wise": float(node_test.top1_accuracy)},
        {"metric": "test_top2_accuracy",
         "flat_mlp": float(flat_test.top2_accuracy),
         "node_wise": float(node_test.top2_accuracy)},
        {"metric": "test_cross_entropy_loss",
         "flat_mlp": float(flat_test.cross_entropy_loss),
         "node_wise": float(node_test.cross_entropy_loss)},
    ])
    flat_index = flat_switches.set_index("feature")
    node_index = node_switches.set_index("feature")
    for feature in ("committed_backlog", "network_delay", "slowdown_factor", "all"):
        rows.append({
            "metric": f"{feature}_switch_success",
            "flat_mlp": float(flat_index.loc[feature, "successful_switch_ratio"]),
            "node_wise": float(node_index.loc[feature, "successful_switch_ratio"]),
        })
    frame = pd.DataFrame(rows)
    frame["absolute_change"] = frame.node_wise - frame.flat_mlp
    return frame


def _diagnosis(config: dict, metrics: pd.DataFrame, node_metrics: pd.DataFrame,
               sensitivity: pd.DataFrame, switches: pd.DataFrame,
               comparison: pd.DataFrame) -> str:
    settings = config["experiment"]["nodewise_probe"]
    changes = comparison.set_index("metric").absolute_change
    significant = bool(
        changes["test_top1_accuracy"] >= float(settings["significant_accuracy_gain"])
        and changes["all_switch_success"] >= float(settings["significant_switch_gain"])
        and changes["committed_backlog_switch_success"]
        >= float(settings["significant_switch_gain"])
        and changes["slowdown_factor_switch_success"]
        >= float(settings["significant_switch_gain"]))
    if significant:
        verdict = (
            "\u0066\u006c\u0061\u0074 \u0067\u006c\u006f\u0062\u0061\u006c "
            "\u0072\u0065\u0070\u0072\u0065\u0073\u0065\u006e\u0074\u0061\u0074\u0069\u006f\u006e "
            "\u662f\u91cd\u8981\u74f6\u9888\uff0c"
            "\u006e\u006f\u0064\u0065\u002d\u0077\u0069\u0073\u0065 "
            "\u0069\u006e\u0064\u0075\u0063\u0074\u0069\u0076\u0065 "
            "\u0062\u0069\u0061\u0073 \u80fd\u660e\u663e\u6539\u5584 "
            "\u0074\u0061\u0073\u006b\u002d\u006e\u006f\u0064\u0065 "
            "\u0072\u0061\u006e\u006b\u0069\u006e\u0067\u3002")
    else:
        verdict = (
            "\u006e\u006f\u0064\u0065\u002d\u0077\u0069\u0073\u0065 "
            "\u0072\u0065\u0070\u0072\u0065\u0073\u0065\u006e\u0074\u0061\u0074\u0069\u006f\u006e "
            "\u6539\u5584\u5f88\u5c0f\uff0c\u505c\u6b62\u4e0d\u7ee7\u7eed\u8c03\u53c2\uff0c"
            "\u4e0b\u4e00\u6b65\u518d\u5355\u72ec\u7814\u7a76 "
            "\u0074\u0061\u0073\u006b\u002d\u006e\u006f\u0064\u0065 "
            "\u0061\u0074\u0074\u0065\u006e\u0074\u0069\u006f\u006e "
            "\u002f \u0054\u0043\u0046\u3002")
    return f"""# Node-wise Supervised Representation Diagnosis

## Verdict

**{verdict}**

The exact saved flat-probe dataset, Greedy labels, and split assignments were reused.
No PPO or RL training was performed, and the new model was not connected to PPO.

## Direct comparison

{_markdown_table(comparison, ["metric", "flat_mlp", "node_wise", "absolute_change"])}

The predeclared material-gain thresholds were
{float(settings['significant_accuracy_gain']):.2f} for test accuracy and
{float(settings['significant_switch_gain']):.2f} for overall, backlog, and slowdown
switch success. Material improvement under all required checks: **{significant}**.

## Node-wise accuracy and cross entropy

{_markdown_table(metrics, ["split", "samples", "cross_entropy_loss",
                           "top1_accuracy", "top2_accuracy"])}

## Node-wise per-node metrics

{_markdown_table(node_metrics, ["node_id", "precision", "recall", "true_count",
                                "predicted_count", "true_action_ratio",
                                "predicted_action_ratio"])}

## Identical in-distribution sensitivity test

{_markdown_table(sensitivity, ["feature", "cases", "low_level", "high_level",
                               "mean_low_probability", "mean_high_probability",
                               "mean_signed_change", "mean_relative_change",
                               "expected_direction_ratio", "expected_direction",
                               "practically_significant"])}

## Identical Greedy action-switch test

{_markdown_table(switches, ["feature", "greedy_switch_cases",
                            "original_probability_decrease_ratio",
                            "new_probability_increase_ratio",
                            "mlp_top1_switch_ratio", "successful_switch_ratio"])}

This run stops after diagnosis and does not add attention, TCF, or another mechanism.
"""


def run_nodewise_probe(
    config: dict, output_dir: str | Path = "outputs/nodewise_probe"
) -> dict:
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    settings = config["experiment"]["nodewise_probe"]
    flat_dir = Path(settings["flat_probe_dir"])
    dataset_path = flat_dir / "state_dataset.csv"
    required = [
        dataset_path, flat_dir / "metrics.csv",
        flat_dir / "action_switch_summary.csv",
    ]
    if not all(path.exists() for path in required):
        raise FileNotFoundError("Completed flat supervised probe artifacts are required")
    dataset = pd.read_csv(dataset_path)
    model, tensors, training_log = _train(config, dataset, output)
    metrics, per_node = _classification_outputs(
        config, dataset, model, tensors, output)
    sensitivity_cases, sensitivity = state_sensitivity(config, dataset, model)
    switch_cases, switches = action_switch_test(config, dataset, model)
    sensitivity_cases.to_csv(output / "state_sensitivity_cases.csv", index=False)
    sensitivity.to_csv(output / "state_sensitivity_summary.csv", index=False)
    switch_cases.to_csv(output / "action_switch_cases.csv", index=False)
    switches.to_csv(output / "action_switch_summary.csv", index=False)
    flat_metrics = pd.read_csv(flat_dir / "metrics.csv")
    flat_switches = pd.read_csv(flat_dir / "action_switch_summary.csv")
    comparison = _comparison(flat_metrics, flat_switches, metrics, switches)
    comparison.to_csv(output / "flat_vs_nodewise.csv", index=False)
    (output / "diagnosis.md").write_text(
        _diagnosis(config, metrics, per_node, sensitivity, switches, comparison),
        encoding="utf-8")
    manifest = {
        "source_dataset": str(dataset_path),
        "source_dataset_sha256": file_sha256(dataset_path),
        "same_rows_labels_and_splits_as_flat_probe": True,
        "samples": len(dataset),
        "train_samples": int((dataset.split == "train").sum()),
        "validation_samples": int((dataset.split == "validation").sum()),
        "test_samples": int((dataset.split == "test").sum()),
        "architecture": "shared node-wise encoder and shared scorer",
        "shared_parameters_across_all_nodes": True,
        "node_inputs": [
            "task_type_one_hot", "normalized_slo", "gpu_type_one_hot",
            "normalized_committed_backlog", "normalized_slowdown",
            "normalized_queue_depth", "busy", "normalized_network_delay",
        ],
        "parameter_count": sum(parameter.numel() for parameter in model.parameters()),
        "ppo_modified": False, "ppo_training_used": False,
        "simulator_modified": False, "state_information_changed": False,
        "normalization_changed": False, "greedy_changed": False,
    }
    (output / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8")
    return {
        "metrics": metrics, "sensitivity": sensitivity,
        "switches": switches, "comparison": comparison,
        "training_log": training_log,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/nodewise_probe")
    args = parser.parse_args()
    result = run_nodewise_probe(load_config(args.config), args.output_dir)
    print(result["comparison"].to_string(index=False))


if __name__ == "__main__":
    main()
