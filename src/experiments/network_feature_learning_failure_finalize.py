from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments import network_feature_learning_failure_diagnosis as diagnosis
from src.experiments.global_ppo_dynamic_network_analyze import _cfg, load_models
from src.experiments.global_ppo_dynamic_network_train import REFERENCE_CHECKPOINT, _config
from src.policies.global_batch_aware_ppo import FIDX


def recalculate_importance(states, models, output: Path):
    rows = []
    for replica in diagnosis.REPLICAS:
        subset = [state for state in states if state["replica"] == replica][:600]
        base = np.asarray([state["features"] for state in subset], np.float32)
        masks = np.asarray([state["mask"] for state in subset], bool)
        model = models[(replica, 72)]
        for feature, names in diagnosis.FEATURE_GROUPS.items():
            indices = [FIDX[name] for name in names]
            quantile_low, quantile_high = ((.05, .95) if feature == "network" else (.25, .75))
            for target in range(9):
                low, high = base.copy(), base.copy()
                support = base[:, target, indices]
                low[:, target, indices] = np.quantile(support, quantile_low, axis=0)
                high[:, target, indices] = np.quantile(support, quantile_high, axis=0)
                with torch.no_grad():
                    low_tensor, high_tensor = torch.as_tensor(low), torch.as_tensor(high)
                    low_logits = model.logits(low_tensor).numpy()
                    high_logits = model.logits(high_tensor).numpy()
                    p_low = model.distribution(low_tensor, torch.as_tensor(masks)).probs.numpy()
                    p_high = model.distribution(high_tensor, torch.as_tensor(masks)).probs.numpy()
                kl = np.sum(p_low * (np.log(p_low + 1e-12) - np.log(p_high + 1e-12)), axis=1)
                rows.append({"replica": replica, "feature": feature,
                    "node_id": f"N{target + 1}", "center_id": f"C{target // 3 + 1}",
                    "states": len(subset), "support_quantile_low": quantile_low,
                    "support_quantile_high": quantile_high,
                    "mean_absolute_logit_change": float(np.mean(abs(
                        high_logits[:, target] - low_logits[:, target]))),
                    "mean_absolute_probability_change": float(np.mean(abs(
                        p_high[:, target] - p_low[:, target]))),
                    "mean_policy_kl": float(np.mean(kl))})
    frame = pd.DataFrame(rows)
    frame.to_csv(output / "frozen_actor_feature_importance.csv", index=False)
    return frame


def main():
    output = diagnosis.OUTPUT
    base = load_config("configs/base.yaml")
    config, _ = _config(base, REFERENCE_CHECKPOINT)
    config = _cfg(config)
    models, _ = load_models(config, diagnosis.SOURCE_OUTPUT)
    states = torch.load(output / "diagnostic_states.pt", map_location="cpu", weights_only=False)
    importance = recalculate_importance(states, models, output)
    scaling = pd.read_csv(output / "feature_scaling_summary.csv")
    permutation = pd.read_csv(output / "feature_permutation_importance.csv")
    shortcut = pd.read_csv(output / "node_center_shortcut_audit.csv")
    swap = pd.read_csv(output / "network_swap_test.csv")
    gradients = pd.read_csv(output / "actor_input_gradient_sensitivity.csv")
    policy_gradients = pd.read_csv(output / "policy_gradient_diagnostics.csv")
    clipping = pd.read_csv(output / "gradient_clipping_audit.csv")
    signal = pd.read_csv(output / "advantage_feature_signal.csv")
    ablation = pd.read_csv(output / "frozen_feature_ablation_performance.csv")
    print(diagnosis.report(output, False, scaling, importance, permutation, shortcut, swap,
                           gradients, policy_gradients, clipping, signal, ablation))


if __name__ == "__main__":
    main()
