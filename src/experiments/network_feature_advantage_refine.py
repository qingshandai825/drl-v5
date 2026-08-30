from __future__ import annotations

from collections import defaultdict

import numpy as np
import pandas as pd

from src.config import load_config
from src.experiments import network_feature_learning_failure_diagnosis as diagnosis
from src.experiments.global_ppo_dynamic_network_analyze import _cfg, load_models
from src.experiments.global_ppo_dynamic_network_train import REFERENCE_CHECKPOINT, _config
from src.policies.global_batch_aware_ppo import FIDX
from src.rl.global_batch_aware_ppo_trainer import GlobalBatchAwarePPOTrainer


def collect_signals(config, models):
    parts = []
    for replica in diagnosis.REPLICAS:
        trainer = GlobalBatchAwarePPOTrainer(config, seed=99000 + replica)
        trainer.model.load_state_dict(models[(replica, 72)].state_dict())
        for rollout_index, seed in enumerate(diagnosis.ROLLOUT_SEEDS, start=1):
            rollout = trainer.collect("combined", diagnosis.RATE, seed, seed + 100000)
            n = min(len(rollout.actions), 1024)
            actions = rollout.actions[:n]
            selected = rollout.node_features[np.arange(n), actions, :]
            parts.append(pd.DataFrame({
                "replica": replica, "rollout": rollout_index,
                "node_id": [f"N{action + 1}" for action in actions],
                "center_id": [f"C{action // 3 + 1}" for action in actions],
                "task_type": np.where(selected[:, FIDX["task_resnet"]] > .5, "resnet", "bert"),
                "network": selected[:, FIDX["network_delay"]],
                "queue": selected[:, FIDX["committed_backlog"]],
                "batch": selected[:, FIDX["batch_completion_fraction"]],
                "compute": selected[:, FIDX["slowdown"]],
                "advantage": rollout.advantages[:n], "return": rollout.returns[:n],
                "immediate_reward": rollout.rewards[:n],
            }))
    return pd.concat(parts, ignore_index=True)


def matched_signal(signals):
    rows = []
    for replica in (*diagnosis.REPLICAS, "ALL"):
        data = signals if replica == "ALL" else signals[signals.replica == replica]
        for feature in ("network", "queue", "batch", "compute"):
            local = data.copy()
            if feature == "network":
                minimum = local.groupby(["replica", "node_id"])[feature].transform("min")
                local["level"] = np.where(local[feature] > minimum + 1e-7, "high", "low")
            else:
                local["level"] = local.groupby(["replica", "node_id"])[feature].transform(
                    lambda values: np.where(values.rank(method="first", pct=True) > .5,
                                            "high", "low"))
            other = [name for name in ("queue", "batch", "compute") if name != feature]
            for name in other:
                local[f"{name}_stratum"] = local.groupby(
                    ["replica", "node_id"])[name].transform(
                        lambda values: pd.qcut(values.rank(method="first"), 3,
                                               labels=False, duplicates="drop"))
            differences = defaultdict(list); strata = 0
            keys = ["node_id", "task_type"] + [f"{name}_stratum" for name in other]
            for _, group in local.groupby(keys, observed=True):
                low = group[group.level == "low"]; high = group[group.level == "high"]
                if len(low) < 3 or len(high) < 3:
                    continue
                strata += 1
                for metric in ("advantage", "return", "immediate_reward"):
                    differences[metric].append(float(high[metric].mean() - low[metric].mean()))
            rows.append({"replica": replica, "feature": feature, "samples": len(local),
                "matched_strata": strata, "conditioning": "same_node|task_type|other_feature_terciles",
                **{f"high_minus_low_{metric}": float(np.mean(differences[metric]))
                   if differences[metric] else np.nan
                   for metric in ("advantage", "return", "immediate_reward")}})
    return pd.DataFrame(rows)


def main():
    output = diagnosis.OUTPUT
    config, _ = _config(load_config("configs/base.yaml"), REFERENCE_CHECKPOINT)
    config = _cfg(config)
    models, _ = load_models(config, diagnosis.SOURCE_OUTPUT)
    signal = matched_signal(collect_signals(config, models))
    signal.to_csv(output / "advantage_feature_signal.csv", index=False)
    print(signal[signal.replica.astype(str) == "ALL"].to_string(index=False))


if __name__ == "__main__":
    main()
