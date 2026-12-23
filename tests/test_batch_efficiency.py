import numpy as np
import pandas as pd
import pytest

from src.config import load_config
from src.core.task import Task
from src.experiments import batch_efficiency as exp
from src.experiments import batch_efficiency_report as report
from src.policies.global_batch_aware_ppo import GlobalBatchAwareEncoder


def test_grid_and_calibration(tmp_path):
    jobs = list(exp.grid())
    assert len(set(jobs)) == len(jobs) == 7040
    assert len(set(exp.PROFILES.values())) == 11
    assert sum(key[3] == "greedy" for key in jobs) == 440
    config = load_config("configs/base.yaml")
    exp.write_profiles(config, tmp_path)
    for name, expected in [("H5", [.0288, .128/1.5, .14/1.5, .096]),
                           ("H6", [.072/1.5, .0512, .056, .16])]:
        cfg = dict(config, benchmark_file=tmp_path / "profiles" / f"{name}.csv")
        table = exp.batch_benchmark_table(cfg)
        assert [table[t, g, 4] for t, g in exp.PAIRS] == pytest.approx(expected)


def test_fixed_observation_leaves_real_service_and_local_policy_intact(tmp_path):
    cfg = load_config("configs/base.yaml")
    cfg["batch"]["enabled"] = True
    exp.write_profiles(cfg, tmp_path)
    control = exp.SafeReorderGlobalSimulator(cfg, [])
    cfg["benchmark_file"] = tmp_path / "profiles/H5.csv"
    actual = exp.SafeReorderGlobalSimulator(cfg, [])
    task = Task("a", "resnet", 0., .1)
    for sim in (control, actual):
        sim.nodes[0].queue.extend(Task(str(i), "resnet", 0., .1) for i in range(4))
    fixed = exp.EvaluationEncoder(cfg, "fixed").encode(actual, task)
    full = exp.EvaluationEncoder(cfg, "full").encode(actual, task)
    for state, sim in [(fixed, control), (full, actual)]:
        reference = GlobalBatchAwareEncoder(cfg).encode(sim, task)
        np.testing.assert_array_equal(state.node_features, reference.node_features)
        np.testing.assert_array_equal(state.critic_features, reference.critic_features)
        assert state.raw_nodes == reference.raw_nodes
    assert fixed.raw_nodes[0]["t4"] == pytest.approx(.036)
    assert full.raw_nodes[0]["t4"] == pytest.approx(.0288)
    actual._controller_action(0)
    candidate = actual.safe_heuristic.decision_trace[-1]["candidates"][0]
    assert candidate["batch_service_time"] == pytest.approx(.0288)


def test_compute_savings_use_start_slowdown_and_fraction_of_warmup_batch():
    cfg = load_config("configs/base.yaml")
    cfg["batch"]["enabled"] = True
    sim = exp.SafeReorderGlobalSimulator(cfg, [])
    sim.nodes[0].slowdown_factor = lambda now: 1.5 if now == 2 else 1.
    tasks = pd.DataFrame([
        dict(node_id="N1", task_type="resnet", compute_start_time=2.,
             compute_time=.054, batch_size=4, slo_met=True),
        dict(node_id="N1", task_type="bert", compute_start_time=3.,
             compute_time=.032, batch_size=1, slo_met=False)])
    metrics = exp.measured_metrics(sim, tasks)
    assert metrics["saved_gpu_s"] == pytest.approx(.0135)
    assert metrics["saving_ratio"] == pytest.approx(.0135 / .059)
    assert metrics["bert_miss"] == 1
    assert metrics["A100_resnet_batched"] == 1


def test_pairing_and_partial_blocks():
    rows = []
    for key in exp.grid():
        if key[:2] != ("U3", 280.):
            break
        _, _, seed, method, replica = key
        row = dict.fromkeys(exp.METRICS, 0.)
        row.update(zip(exp.KEYS, key))
        row.update(trace_hash=str(seed), route_hash=str(replica), measured_tasks=100,
                   local_mode="fifo" if method == "fifo" else "batch_reorder",
                   slo_goodput=seed % 10 + 3 * (method != "greedy"))
        rows.append(row)
    raw = pd.DataFrame(rows)
    assert report.complete_blocks(raw.iloc[:-1], True).empty
    with pytest.raises(ValueError):
        report.complete_blocks(raw, False)
    effects = report.paired(report.complete_blocks(raw, True))
    delta = effects.query("left == 'full' and right == 'greedy' and metric == 'slo_goodput'")
    assert len(delta) == 1
    assert delta[["difference", "lower95", "upper95"]].eq(3).all().all()
    raw.loc[raw.method == "fixed", "route_hash"] = "different"
    with pytest.raises(ValueError, match="diverged"):
        report.complete_blocks(raw, True)
