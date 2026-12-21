from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from src.experiments import ppo_batch_awareness as experiment


def test_mask_checks_both_training_inputs():
    node = np.zeros((4, 9, 30), dtype=np.float32)
    critic = np.zeros((4, 277), dtype=np.float32)
    rollout = SimpleNamespace(node_features=node, critic_features=critic)
    experiment.check_mask(rollout)
    for matrix in (node.reshape(4, -1), critic):
        matrix[3, experiment.MASK[-1]] = 0.4
        with pytest.raises(ValueError, match="actor or critic"):
            experiment.check_mask(rollout)
        matrix.fill(0)


@pytest.fixture
def grid():
    rows = []
    for rate in experiment.cmp.benchmark.RATES:
        for seed in experiment.SEEDS:
            for replica in experiment.cmp.REPLICAS:
                for variant in experiment.VARIANTS:
                    row = dict.fromkeys(experiment.METRICS, 0.)
                    row.update(rate=rate, seed=seed, replica=replica, variant=variant,
                               local_mode="batch_reorder", gate=False, max_batch_size=4,
                               horizon=144, trace_hash=f"{rate}_{seed}", measured_tasks=5000,
                               slo_goodput=rate + seed % 7 + replica + 2 * (variant == "full"))
                    rows.append(row)
    return pd.DataFrame(rows)


def test_pairing_keeps_workloads_and_replicas_together(grid):
    paired = experiment.paired(grid.sample(frac=1, random_state=1))
    goodput = paired[paired.metric == "slo_goodput"]
    assert len(goodput) == 4
    assert goodput[["difference", "lower95", "upper95"]].eq(2).all().all()
    assert goodput.positive_pairs.eq(30).all()
    assert goodput.negative_pairs.eq(0).all()
    assert paired[paired.metric == "p99_e2e"].difference.eq(0).all()


@pytest.mark.parametrize("column,value", [
    ("local_mode", "fifo"), ("gate", True), ("max_batch_size", 1),
    ("trace_hash", "different"), ("measured_tasks", 4999), ("horizon", 72),
    ("variant", "full"), ("p99_e2e", np.nan),
])
def test_reject_unmatched_episodes(grid, column, value):
    grid.loc[0, column] = value
    with pytest.raises(ValueError):
        experiment.validate(grid)
