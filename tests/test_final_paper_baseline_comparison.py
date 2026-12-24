"""Regression checks on the published grid. No checkpoint or retraining required."""
import json

import numpy as np
import pandas as pd
import pytest

from src.experiments import final_paper_baseline_comparison as run
from src.experiments import final_paper_analysis as analysis
from src.experiments.final_paper_report import display


@pytest.fixture(scope="module")
def raw():
    return run.read(run.OUT / "episode_summary.csv")


@pytest.fixture(scope="module")
def audit():
    return run.read(run.OUT / "trace_audit_summary.csv")


def test_historical_episodes_and_traces(raw, audit, monkeypatch):
    monkeypatch.setattr(run.cmp, "REFERENCE_CHECKPOINT", run.OUT / "no_weights")
    cfg = run.config()
    manifest = run.checkpoints(cfg, False)
    regenerated = pd.DataFrame([run.trace_info(cfg, r, s, *run.traces(cfg, r, s))
                                for r, s in run.GRID])
    pd.testing.assert_frame_equal(regenerated, audit, check_exact=True)
    assert audit.trace_hash.nunique() == 40
    assert audit.groupby("seed")[["network_hash", "compute_hash"]].nunique().eq(1).all().all()
    learned = run.history(audit, manifest)
    rebuilt = analysis.combine(learned, raw.query("source == 'new'").copy(), audit, manifest)
    pd.testing.assert_frame_equal(raw.astype({"sampling_seed": "Int64"}), rebuilt, check_exact=True)
    protocol = json.loads((run.OUT / "protocol.json").read_text(encoding="utf-8"))
    assert protocol["checkpoint_manifest"] == manifest
    assert raw.algorithm.value_counts().to_dict() == protocol["runs"] == dict(zip(run.NAMES, (40, 40, 120, 120)))
    assert raw.groupby(run.KEY).size().eq(8).all()
    assert raw.loc[raw.algorithm == "BAC-PPO", "intervention_rate"].gt(0).all()
    assert raw.loc[raw.algorithm == "A2C", run.BATCH].isna().all()


@pytest.mark.parametrize("field,value", [
    ("seed", 214001), ("measured_tasks", 1000), ("network_hash", "bad"), ("trace_hash", "bad"),
    ("compute_hash", "bad"), ("workload_hash", "bad"), ("violation_rate", .5),
    ("gate", True), ("horizon", 72), ("replica", 1),
])
def test_reject_unmatched_greedy(raw, audit, field, value):
    new = raw.query("source == 'new'").copy()
    new.loc[new.index[0], field] = value
    with pytest.raises(ValueError):
        analysis.validate(new, audit, run.NAMES[:2])


def test_aggregate_and_event_definition(raw):
    flags = (raw.p99_e2e >= 1) | (raw.max_queue_depth >= 50)
    assert raw.tail_event.eq(flags).all()
    assert raw.loc[flags, ["rate", "algorithm", "replica", "seed", "max_queue_depth"]].values.tolist() == [
        [300, "A2C", 1, 211002, 56]]
    perf = run.read(run.OUT / "performance_summary.csv")
    replicas = run.read(run.OUT / "replica_summary.csv")
    for table, per_replica in [(perf, False), (replicas, True)]:
        pd.testing.assert_frame_equal(table, analysis.aggregate(raw, per_replica).reset_index(drop=True))
    for row in perf.itertuples():
        cell = raw[(raw.rate == row.rate) & (raw.algorithm == row.algorithm)]
        assert row.p99_e2e == pytest.approx(cell.p99_e2e.mean())
        assert row.worst_queue == cell.max_queue_depth.max()
        assert row.runs == len(cell)
    assert str(display(197.70499999999998)) == "197.71"


def test_original_bootstrap_and_deterministic_pairing(raw):
    pairs = run.read(run.OUT / "paired_summary.csv")
    pd.testing.assert_frame_equal(analysis.paired(raw), pairs)
    analysis.verify_stats(run.read(run.OUT / "performance_summary.csv"),
                          run.read(run.OUT / "replica_summary.csv"), pairs)
    assert pairs.status.eq("unavailable").sum() == 4
    assert pairs.loc[pairs.baseline.isin(run.NAMES[:2]), "baseline_runs"].eq(10).all()
    # Use the original 144-rollout implementation with a single row per greedy seed.
    comparison = run.ext.paired(raw, pairs=[("BAC-PPO", 144, name, 0) for name in run.NAMES[:2]])
    keys = ["rate", "baseline", "metric"]
    cols = ["difference", "lower95", "upper95"]
    left = pairs[pairs.baseline.isin(run.NAMES[:2]) & pairs.metric.isin(run.cmp.METRICS)]
    expected = comparison[comparison.metric != "system_cost_rate"].set_index(keys).sort_index()
    np.testing.assert_allclose(left.set_index(keys).sort_index()[cols], expected[cols], atol=1e-12, rtol=0)
