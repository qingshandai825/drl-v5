"""Recover the optimizer and rollout inputs of two historical PPO updates."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from src.config import load_config
from src.experiments import global_ppo_multifactor_interference_train as history
from src.experiments.global_ppo_queue_checkpoint_replay import OUTPUT as REPLAY


OUTPUT = REPLAY / "late_update_attribution"
ORIGINAL = REPLAY / "training_repeat_14_threads"


def run(config_path, output):
    torch.set_num_threads(14)
    config, _ = history._config(load_config(config_path), history.REFERENCE_CHECKPOINT)
    trainer = history.GlobalBatchAwarePPOTrainer(config, seed=history.INITIALIZATION_SEEDS[3])
    output.mkdir(parents=True, exist_ok=True)
    for index in range(1, 73):
        seed = history.TRAIN_SEED_START + index - 1
        rollout = trainer.collect("combined", history.RATE, seed, seed + 100000)
        if index in (71, 72):
            path = output / f"update_{index}_inputs.pt"
            temporary = path.with_suffix(".tmp")
            torch.save({"pre_model": trainer.model.state_dict(), "optimizer": trainer.optimizer.state_dict(),
                        "minibatch_rng": trainer.rng.bit_generator.state, "ppo": trainer.params,
                        "rollout": {k: torch.as_tensor(v, dtype=torch.float64) if isinstance(v, float)
                                    else torch.as_tensor(v) for k, v in vars(rollout).items()}}, temporary)
            temporary.replace(path)
        trainer.update(rollout)
        if index in (24, 48, 70, 71, 72):
            expected = torch.load(ORIGINAL / f"replica3_rollout_{index}.pt",
                                  map_location="cpu", weights_only=True)["model"]
            if any(not torch.equal(tensor, expected[name]) for name, tensor in trainer.model.state_dict().items()):
                raise AssertionError(f"Historical weights diverged at {index}")
        if index % 6 == 0 or index >= 70:
            print(f"completed rollout {index}/72", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    run(args.config, args.output_dir)


if __name__ == "__main__":
    main()
