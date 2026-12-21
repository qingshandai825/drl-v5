from types import SimpleNamespace

import pandas as pd
import pytest

from src.experiments import ppo_local_reorder as exp


def test_full_batch_alone_is_not_a_change_in_order():
    sim = SimpleNamespace(queue_control_mode="batch_reorder", local_decision_trace=[
        dict(queue_before=list("abcd"), execution_unit=list("abcd")),
        dict(queue_before=list("efghi"), execution_unit=list("eghi")),
        dict(queue_before=list("jklmn"), execution_unit=list("klmn")),
    ])
    tasks = pd.DataFrame(dict(task_id=list("abcdefghi"), bypassed_count=[0] * 5 + [1, 0, 0, 0],
                              slo_met=[True] * 5 + [False, True, True, True]))
    result = exp.execution_metrics(sim, tasks)
    assert result == dict(changed_batches=1, bypassed_share=1/9, bypassed_misses=1)
    sim.queue_control_mode = "fifo"
    with pytest.raises(ValueError, match="out-of-order"):
        exp.execution_metrics(sim, tasks)


@pytest.fixture
def grid():
    keys = pd.MultiIndex.from_product([exp.cmp.benchmark.RATES, exp.prior.SEEDS, exp.cmp.REPLICAS],
                                      names=exp.KEYS).to_frame(index=False)
    keys["measured_tasks"] = 6000
    pairs = keys.assign(changed_routes=1, gained=21, lost=1, bypassed_gained=0, bypassed_lost=0)
    fifo = keys.assign(**dict.fromkeys(exp.METRICS, 0), gate=False, local_mode="fifo",
                       sampling_seed=keys.seed + 300000, max_batch_size=4, horizon=144,
                       trace_hash=keys.seed.astype(str), checkpoint_sha=keys.replica.astype(str))
    fifo["slo_goodput"] = keys.rate - 5
    reorder = fifo.assign(local_mode="batch_reorder", slo_goodput=fifo.slo_goodput + 1)
    return pd.concat([fifo, reorder], ignore_index=True), pairs


def test_same_requests_and_direction_of_effect(grid):
    raw, pairs = grid
    delta = exp.validate(raw.sample(frac=1, random_state=3), pairs)
    assert len(delta) == 120 and delta.slo_goodput.eq(1).all()
    pairs.loc[0, "lost"] = 2
    with pytest.raises(ValueError, match="Task counts"):
        exp.validate(raw, pairs)


@pytest.mark.parametrize("column,value", [
    ("local_mode", "batch_reorder"), ("horizon", 72), ("gate", True),
    ("checkpoint_sha", "other"), ("trace_hash", "other"), ("sampling_seed", 1),
    ("max_batch_size", 1), ("bypassed_task_count", 1), ("changed_batches", 1),
])
def test_invalid_control_arm(grid, column, value):
    raw, pairs = grid
    raw.loc[0, column] = value
    with pytest.raises(ValueError):
        exp.validate(raw, pairs)
