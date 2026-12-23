from collections import Counter

import numpy as np
import pandas as pd
import pytest
import torch

from src.experiments import dynamic_batch_efficiency_comparison as exp
from src.experiments import dynamic_batch_evaluation as ev
from src.experiments import dynamic_batch_report as report
from src.policies.global_batch_aware_ppo import GlobalBatchAwareEncoder


def test_schedule_and_frozen_budget():
    seeds = set()
    for r in exp.REPS:
        plan = exp.schedule(r)
        assert len(plan) == 144 and plan == exp.schedule(r)
        for start in range(0,144,6):
            assert sorted(p for p,_ in plan[start:start+6]) == list(exp.TRAIN)
        seeds.update(s for _,s in plan)
    assert len(seeds)==432 and not seeds.intersection(exp.SEEDS)
    main, gate, validation = [list(ev.jobs(phase)) for phase in ("main","gate","validation")]
    assert (len(set(main)), len(set(gate)), len(set(validation))) == (1200,360,162)
    assert Counter(key[3] for key in main)=={exp.GREEDY:120,exp.BAC:360,"DQN":360,"A2C":360}
    assert all(key[-1]==144 for key in main+gate if key[3]!=exp.GREEDY)
    assert {ev.model_key(k) for k in gate}=={(exp.BAC,r,144) for r in exp.REPS}
    assert set(k[2] for k in validation).isdisjoint(exp.SEEDS)


def test_final_algorithm_variants():
    cfg = exp.base_config()
    dqn = exp.create_trainer(cfg,"DQN",1,[32]*144)
    assert (dqn.n_step,dqn.reward_scale,dqn.capacity,dqn.total_steps)==(32,.1,4608,2304)
    assert isinstance(dqn.online,exp.cmp.SharedNodeQ)
    assert dqn.online.network.layers[0].in_features==67
    assert dqn.optimizer.param_groups[0]["lr"]==.0003
    dqn.steps=2304
    assert dqn.epsilon()==pytest.approx(.05)
    a2c = exp.create_trainer(cfg,"A2C",1,[32]*144)
    assert a2c.variant=="separate" and a2c.segment_steps==256
    ppo = exp.create_trainer(cfg,exp.BAC,1,[32]*144)
    assert ppo.optimizer.param_groups[0]["lr"]==a2c.optimizer.param_groups[0]["lr"]==.0006
    assert all(torch.equal(a,b) for a,b in zip(ppo.model.parameters(),a2c.model.parameters()))


@pytest.mark.parametrize("profile", ["H5","H6","U3"])
def test_encoder_and_live_trace(tmp_path,profile):
    cfg = exp.base_config()
    exp.be.write_profiles(cfg,tmp_path)
    local = exp.config_for(cfg,tmp_path,profile)
    tasks = exp.workload(local,260.,9.,218001)
    net,compute,_ = exp.cmp.build_scenario(local,"combined",318001,exp.TRAIN_WINDOWS)
    sim = exp.SafeReorderGlobalSimulator(local,tasks,None,net,compute)
    sim.start()
    encoder = exp.AuditedEncoder(local)
    original = GlobalBatchAwareEncoder(local)
    for _ in range(2):
        task = sim.env.run(until=sim.arrival_store.get())
        encoded = encoder.encode(sim,task,8.)
        assert encoder.encode(sim,task,8.) is encoded
        np.testing.assert_array_equal(encoded.critic_features,original.encode(sim,task,8.).critic_features)
        sim.dispatch(task,0)
    assert encoder.count==18
    exp.audit_sim(sim,profile,tasks,net,compute,exp.TRAIN_WINDOWS)
    with pytest.raises(ValueError,match="profile"):
        exp.audit_sim(sim,"H1",tasks,net,compute,exp.TRAIN_WINDOWS)
    with pytest.raises(ValueError,match="trace"):
        exp.audit_sim(sim,profile,tasks,[],[],exp.TRAIN_WINDOWS)


def mock_grid():
    rows = []
    for stage in ("main","gate"):
        for key in ev.jobs(stage):
            profile, rate, seed, name, rep, horizon = key
            n = (seed % 10)+3*(name!=exp.GREEDY)
            row = dict.fromkeys(exp.METRICS,0.)
            row.update(zip(exp.KEYS,key))
            row.update(stage=stage,horizon=horizon,trace_hash=f"{rate}-{seed}",
                       checkpoint_sha="deterministic" if name==exp.GREEDY else "hash",
                       protocol_sha="exp",measured_tasks=400,gate_triggers=0,action_changes=0,
                       slo_goodput=n,violation_rate=1-n/20)
            for t,g in exp.be.PAIRS:
                row[f"{g}_{t}_tasks"]=100
                row[f"{g}_{t}_missed"]=100-5*n
                row[f"{g}_{t}_batched"]=0
            rows.append(row)
    return pd.DataFrame(rows)


def test_reject_trace_budget_and_checkpoint_contamination():
    raw = mock_grid()
    refs = {(a,r,144):"hash" for a in exp.LEARNERS for r in exp.REPS}
    def verify(data):
        ev.validate(data,["main","gate"],"exp",refs)
    verify(raw)
    with pytest.raises(ValueError):
        verify(raw.iloc[1:])
    for k,v in [("trace_hash","wrong"),("horizon",96),("checkpoint_sha","wrong"),
                ("gate_triggers",1),("measured_tasks",300),("slo_goodput",np.nan)]:
        changed=raw.copy()
        changed.loc[1,k]=v
        with pytest.raises(ValueError):
            verify(changed)


def test_paired_differences_keep_greedy_seeds_matched():
    raw = mock_grid().query("rate==260 and profile=='H6'")
    diff = report.paired(raw.sample(frac=1,random_state=1))
    scores = diff[diff.metric=="slo_goodput"]
    assert len(scores)==4
    assert scores[scores.right==exp.GREEDY][["difference","lower95","upper95"]].eq(3).all().all()
    assert scores[scores.right!=exp.GREEDY].difference.eq(0).all()
