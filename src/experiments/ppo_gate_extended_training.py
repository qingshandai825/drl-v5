"""Reproduce Static-260 PPO training, then continue the same Adam state to 144."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.experiments import ppo_gate_algorithm_comparison as cmp
from src.experiments.global_ppo_training_budget_sufficiency import _validation
from src.rl.global_batch_aware_ppo_trainer import GlobalBatchAwarePPOTrainer


OUTPUT = cmp.OUTPUT / "ppo_budget_check"
HORIZONS = (72, 96, 120, 144)


def train(job):
    replica, threads, output = job
    torch.set_num_threads(threads)
    cfg = cmp.config_for("configs/base.yaml")
    original = cmp.benchmark.CHECKPOINTS[replica]
    old = pd.read_csv(original.parent / "training_curve.csv", float_precision="round_trip")
    old = old[old.replica == replica].set_index("rollout")
    seed = cmp.INITIALIZATION_SEEDS[replica]
    trainer = GlobalBatchAwarePPOTrainer(cfg, seed=seed)
    logs, files = [], []
    for index in range(1, max(HORIZONS) + 1):
        workload = cmp.TRAIN_SEED_START + index - 1
        rollout = trainer.collect("static", cmp.RATE, workload, workload + 100000)
        update = trainer.update(rollout)
        trainer.total_steps += len(rollout.actions)
        reward = float(rollout.rewards.sum())
        if not np.isfinite([reward, *update.values()]).all():
            raise ValueError(f"Nonfinite update {replica}/{index}")
        if index <= 72:
            prev = old.loc[index]
            if (workload, trainer.total_steps, reward) != (
                    prev.workload_seed, prev.total_steps, prev.training_episodic_return):
                raise ValueError(f"Diverged at {replica}/{index}, {threads} threads, "
                                 f"return {reward} vs {prev.training_episodic_return}")
        logs.append(dict(replica=replica, rollout=index, workload_seed=workload,
                         total_steps=trainer.total_steps, reward=reward, **update))
        if index % 6 == 0 or index == 1:
            print(f"PPO {replica} rollout {index}/144 return {reward:.5f}", flush=True)
        if index in (24, 48, 72):
            ref = original.with_name(f"replica_{replica}_horizon_{index}.pt")
            weights = torch.load(ref, weights_only=True, map_location="cpu")["model"]
            if any(not torch.equal(weights[k], v) for k, v in trainer.model.state_dict().items()):
                raise ValueError(f"Historical weights differ at {replica}/{index}")
            print(f"PPO {replica} rollout {index} historical match", flush=True)
        if index not in HORIZONS:
            continue
        path = output / f"PPO_replica_{replica}_{index}.pt"
        torch.save(dict(model=trainer.model.state_dict(), optimizer=trainer.optimizer.state_dict(),
                        torch_rng=torch.get_rng_state(), shuffle_rng=trainer.rng.bit_generator.state,
                        ppo=trainer.params, replica=replica, initialization_seed=seed,
                        horizon=index, steps=trainer.total_steps, threads=threads), path)
        validation = _validation(cfg, trainer.model)
        files.append(dict(replica=replica, horizon=index, path=path.as_posix(),
                          sha256=cmp.file_sha256(path), steps=trainer.total_steps,
                          initialization_seed=seed, threads=threads,
                          validation_goodput=validation.slo_goodput.mean(),
                          validation_p99=validation.p99_e2e.mean(),
                          historical_match=True if index == 72 else None))
        pd.DataFrame(logs).to_csv(output / f"replica_{replica}_training_summary.csv", index=False)
        pd.DataFrame(files).to_csv(output / f"replica_{replica}_checkpoint_summary.csv", index=False)
    return files


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--threads", type=int, default=14)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    jobs = [(rep, args.threads, args.output_dir) for rep in cmp.REPLICAS]
    with ProcessPoolExecutor(max_workers=len(jobs)) as pool:
        records = [row for group in pool.map(train, jobs) for row in group]
    pd.DataFrame(records).to_csv(args.output_dir / "checkpoint_summary.csv", index=False)


if __name__ == "__main__":
    main()
