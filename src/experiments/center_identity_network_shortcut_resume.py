from __future__ import annotations

import inspect

import pandas as pd

from src.config import load_config
from src.experiments import center_identity_network_shortcut_diagnosis as diagnosis
from src.experiments.global_ppo_dynamic_network_analyze import _cfg, load_models
from src.experiments.global_ppo_dynamic_network_train import REFERENCE_CHECKPOINT, _config


def install_mode_column_fix():
    source = inspect.getsource(diagnosis.counterfactual_rollout)
    source = source.replace('frame.mode == "normal"', 'frame["mode"] == "normal"')
    source = source.replace('frame.mode == mode', 'frame["mode"] == mode')
    exec(source, diagnosis.__dict__)


def main():
    output = diagnosis.OUTPUT
    config, _ = _config(load_config("configs/base.yaml"), REFERENCE_CHECKPOINT)
    config = _cfg(config)
    models, _ = load_models(config, diagnosis.SOURCE_OUTPUT)
    install_mode_column_fix()
    rollouts = diagnosis.counterfactual_rollout(config, models, output)
    identifiability = pd.read_csv(output / "center_identifiability_summary.csv")
    permutations = pd.read_csv(output / "center_baseline_permutation.csv")
    equalized = pd.read_csv(output / "equalized_baseline_response.csv")
    residual = pd.read_csv(output / "dynamic_residual_swap.csv")
    audit = pd.read_csv(output / "counterfactual_consistency_audit.csv")
    score = pd.read_csv(output / "actor_score_rank_response.csv")
    print(diagnosis.summarize_and_report(
        identifiability, permutations, equalized, residual, audit, score, rollouts, output))


if __name__ == "__main__":
    main()
