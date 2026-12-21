import pandas as pd
import pytest

from src.config import load_config
from src.core.task import Task
from src.experiments import ppo_gate_fifo_baselines as exp
from src.workload.trace import WorkloadRecord


def config():
    cfg = load_config(exp.CONFIG)
    cfg["batch"].update(enabled=True, max_batch_size=4)
    return cfg


def test_fifo_keeps_the_head_and_can_batch():
    cfg = config()
    sim = exp.FifoGlobalSimulator(cfg, [])
    for i, kind in enumerate(["bert"] + ["resnet"] * 4):
        sim.nodes[0].queue.append(Task(str(i), kind, 0, 1))
    assert sim.local_action_mask(0).tolist() == [True, False, False]
    assert [task.task_id for task in sim.select_execution_unit(0)] == ["0"]
    assert [task.task_id for task in sim.select_execution_unit(0)] == ["1", "2", "3", "4"]
    assert sim.fifo_batch_count == 1 and sim.reorder_batch_count == 0
    cfg["batch"]["enabled"] = False
    with pytest.raises(ValueError, match="batching enabled"):
        exp.FifoGlobalSimulator(cfg, [])


def test_fifo_and_reorder_have_matching_observations_before_local_decisions():
    cfg = config()
    cfg["experiment"].update(warmup_s=0, measurement_s=1)
    cfg["topology"]["centers"][0]["base_network_delay_s"] = 0.015
    workload = [WorkloadRecord(str(i), t, "resnet", 0.2) for i, t in enumerate([0, .001, .1])]
    features = []
    for cls in (exp.FifoGlobalSimulator, exp.cmp.SafeReorderGlobalSimulator):
        sim = cls(cfg, workload)
        sim.start()
        first = sim.env.run(until=sim.arrival_store.get())
        sim.dispatch(first, 0)
        second = sim.env.run(until=sim.arrival_store.get())
        assert sim.nodes[0].same_type_in_flight_count("resnet") == 1
        encoded = exp.cmp.GlobalBatchAwareEncoder(cfg).encode(sim, second, 1)
        features.append(encoded.critic_features)
        sim.dispatch(second, 0)
        sim.env.run(until=sim.arrival_store.get())
        assert sim.nodes[0].same_type_in_flight_count("resnet") == 0
    assert (features[0] == features[1]).all()


def test_protocol_checks_and_rr_pairing():
    # Construct a fixture from existing logs. No local model files needed.
    history = pd.read_csv(exp.extended.OUTPUT / "episode_summary.csv")
    dqn = pd.read_csv(exp.budget.OUTPUT / "episode_summary.csv")
    raw = pd.concat([history.query("algorithm == 'RR' or (horizon == 144 and algorithm != 'PPO')"),
                     dqn.query("scenario == 'combined' and horizon == 144 and algorithm == 'DQN'")[history.columns.intersection(dqn.columns)]],
                    ignore_index=True)
    raw = raw[exp.extended.KEYS + ["trace_hash", "intervention_rate", *exp.cmp.METRICS]].copy()
    raw["intervention_rate"] = raw.intervention_rate.fillna(0)
    raw["measured_tasks"] = 1
    raw["max_batch_size"] = 4
    raw["gate"] = raw.algorithm == exp.OUR_METHOD
    raw["local_mode"] = raw.gate.map({True: "batch_reorder", False: "fifo"})
    raw["reorder_batch_count"] = raw["bypassed_task_count"] = 0
    exp.validate(raw)
    pairs = exp.extended.paired(raw, [(exp.OUR_METHOD, 144, "RR", 0)])
    assert len(pairs) == 4 * len(exp.cmp.METRICS)
    with pytest.raises(ValueError, match="grid"):
        exp.validate(raw.iloc[1:])
    broken = raw.copy()
    broken.loc[0, "trace_hash"] = "unmatched"
    with pytest.raises(ValueError, match="unpaired"):
        exp.validate(broken)
    raw.loc[raw.algorithm == "DQN", "bypassed_task_count"] = 1
    with pytest.raises(ValueError, match="Local execution"):
        exp.validate(raw)
