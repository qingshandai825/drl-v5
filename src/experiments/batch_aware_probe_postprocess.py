from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments.batch_aware_representation_probe import (
    SharedBatchAwareRanker,
    _diagnosis,
    _model_probabilities,
    collect_dataset,
)


def run(config: dict, output_dir: str | Path, duration: float = 6.0):
    output = Path(output_dir)
    data = collect_dataset(config, duration)
    checkpoint = torch.load(output / "batch_aware_ranker.pt", map_location="cpu")
    model = SharedBatchAwareRanker(tuple(checkpoint["hidden_sizes"]))
    model.load_state_dict(checkpoint["model"])
    model.eval()

    node_count = data.features.shape[1]
    candidates = data.metadata.loc[
        data.metadata.index.repeat(node_count)].reset_index(drop=True)
    candidates["node_index"] = np.tile(np.arange(node_count), len(data.labels))
    for key, values in data.raw.items():
        candidates[key] = values.reshape(-1)
    candidates.to_csv(output / "oracle_candidate_diagnostics.csv.gz", index=False,
                      compression="gzip")

    test = np.flatnonzero(data.metadata.split.to_numpy() == "test")
    blind_rows = []
    for idx in test:
        tails = data.raw["tail"][idx]
        tail3 = np.flatnonzero((tails >= 3) & data.masks[idx])
        tail0 = np.flatnonzero((tails == 0) & data.masks[idx])
        if not len(tail3) or not len(tail0):
            continue
        node_a = int(tail3[np.argmin(data.raw["oracle_score"][idx, tail3])])
        node_b = int(tail0[np.argmin(data.raw["oracle_score"][idx, tail0])])
        if data.raw["base_cost"][idx, node_a] <= data.raw["base_cost"][idx, node_b]:
            continue
        if int(data.labels[idx]) != node_b:
            continue
        probabilities = _model_probabilities(model, data.features[idx], data.masks[idx])
        blind_rows.append({
            "case_index": int(idx), "tail3_node": node_a,
            "tail0_lower_cost_node": node_b,
            "tail3_base_cost": data.raw["base_cost"][idx, node_a],
            "tail0_base_cost": data.raw["base_cost"][idx, node_b],
            "tail3_probability": probabilities[node_a],
            "tail0_probability": probabilities[node_b],
            "model_selected_lower_cost_node": int(np.argmax(probabilities)) == node_b,
        })
        if len(blind_rows) >= 500:
            break
    blind = pd.DataFrame(blind_rows)
    blind.to_csv(output / "no_blind_batching_results.csv", index=False)

    interesting = test[(data.raw["tail"][test].max(axis=1) >= 2)
                       | (data.raw["same_type_inflight"][test].max(axis=1) >= 1)]
    ordinary = test[::max(1, len(test) // 25)][:25]
    selected = np.unique(np.concatenate((ordinary, interesting[:75])))
    examples = []
    for idx in selected:
        probabilities = _model_probabilities(model, data.features[idx], data.masks[idx])
        for node in range(node_count):
            examples.append({**data.metadata.iloc[idx].to_dict(), "node_index": node,
                             "action_probability": probabilities[node],
                             **{key: values[idx, node] for key, values in data.raw.items()}})
    pd.DataFrame(examples).to_csv(output / "representative_state_examples.csv", index=False)

    metrics = pd.read_csv(output / "probe_metrics.csv")
    sensitivity = pd.read_csv(output / "sensitivity_results.csv")
    switches = pd.read_csv(output / "action_switch_results.csv")
    diagnosis = _diagnosis(metrics, data.metadata[data.metadata.split == "test"],
                           sensitivity, switches)
    blind_rate = (float(blind.model_selected_lower_cost_node.mean())
                  if len(blind) else float("nan"))
    diagnosis = diagnosis.replace(
        "代表样例保存了每个候选节点的完整成本分解，未改变\nFIFO 或主动等待规则。",
        f"真实 tail-3 高成本 vs tail-0 低成本 cases={len(blind)}，模型选择低成本节点的比例="
        f"{blind_rate:.4f}。每个 state 的所有候选节点成本分解已保存到压缩 CSV；未改变\n"
        "FIFO 或主动等待规则。")
    (output / "diagnosis.md").write_text(diagnosis, encoding="utf-8")
    print(f"candidate_rows={len(candidates)} blind_cases={len(blind)} "
          f"blind_lower_cost_selection={blind_rate:.4f}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/batch_aware_representation_probe")
    parser.add_argument("--duration", type=float, default=6.0)
    args = parser.parse_args()
    run(load_config(args.config), args.output_dir, args.duration)


if __name__ == "__main__":
    main()
