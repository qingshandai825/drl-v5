from __future__ import annotations

import argparse
import inspect
from pathlib import Path

import pandas as pd
import torch

from src.experiments import network_feature_learning_failure_diagnosis as diagnosis


_original_collect_states = diagnosis.collect_states
_original_read_csv = pd.read_csv


def _cached_collect_states(config, models):
    cache = diagnosis.OUTPUT / "diagnostic_states.pt"
    if cache.exists():
        states = torch.load(cache, map_location="cpu", weights_only=False)
        print(f"loaded cached states: {len(states)}", flush=True)
        return states
    states = _original_collect_states(config, models)
    torch.save(states, cache)
    return states


def _compatible_read_csv(path, *args, **kwargs):
    frame = _original_read_csv(path, *args, **kwargs)
    if Path(path).name == "natural_network_response.csv":
        frame = frame.copy()
        frame["low_probability"] = frame["mean_probability_low"]
        frame["high_probability"] = frame["mean_probability_high"]
        frame["strata"] = 1
    return frame


def _install_runtime_compatibility():
    source = inspect.getsource(diagnosis.rollout_and_gradient_diagnostics)
    source = source.replace(
        'selected = rollout.node_features[:n, rollout.actions[:n], :]',
        'selected = rollout.node_features[np.arange(n), rollout.actions[:n], :]',
    )
    exec(source, diagnosis.__dict__)
    diagnosis.AblatedPolicy.name = "global_ppo_frozen_feature_ablation"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default=str(diagnosis.OUTPUT))
    args = parser.parse_args()
    diagnosis.OUTPUT = Path(args.output_dir)
    diagnosis.collect_states = _cached_collect_states
    pd.read_csv = _compatible_read_csv
    _install_runtime_compatibility()
    print(diagnosis.run(args.config, args.output_dir))


if __name__ == "__main__":
    main()
