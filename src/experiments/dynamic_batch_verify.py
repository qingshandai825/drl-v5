"""Offline checks of local training states and independent replay with the original encoder."""
import argparse
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.experiments import dynamic_batch_efficiency_comparison as x
from src.experiments.dynamic_batch_evaluation import load_weights, model_digest


def check_states(output, identity, manifest):
    rows = []
    for record in manifest.itertuples():
        path = output / record.state
        x.require(x.file_sha256(path)==record.state_sha256, f"Bad training state {path}")
        # The optimizer and RNG snapshots belong to our local training run.
        state = torch.load(path, weights_only=False, mmap=True, map_location="cpu")
        weights = torch.load(output / record.path, weights_only=True, map_location="cpu")
        x.require(x.file_sha256(output / record.path)==record.sha256 and
                  state["identity"]==weights["identity"]==identity and
                  state["rollout"]==len(state["logs"])==record.rollout and
                  state["logs"][-1]["total_steps"]==record.steps and
                  all(torch.equal(t,state["model"][k]) for k,t in weights["model"].items()),
                  "Checkpoint and inference weights differ")
        x.require(state["optimizer"]["state"] and all(k in state for k in
                  ("torch_rng","numpy_rng","python_rng")), "Missing optimizer/RNG")
        if record.algorithm=="DQN":
            x.require(state["steps"]==record.steps and state["target"] and "rng" in state and
                      all(len(state["replay"][k])==record.steps for k in x.ARRAYS), "Bad replay buffer")
        rows.append(dict(algorithm=record.algorithm,replica=record.replica,rollout=record.rollout,
                         optimizer_steps=state["updates"], replay_entries=state.get("steps",0),
                         state_matches_weights=True))
        del state,weights
    x.save_csv(rows, output/"state_audit_summary.csv")


def replay(output, identity, manifest):
    validation = pd.read_csv(output/"validation_episode_summary.csv",float_precision="round_trip")
    reference = validation[validation.horizon==144]
    rows = []
    cfg = x.base_config()
    for rec in manifest[manifest.rollout==144].itertuples():
        name, rep = rec.algorithm, rec.replica
        model = load_weights(output,identity,cfg,name,rep,144,rec.sha256)
        before = model_digest(model)
        for v in reference[(reference.algorithm==name)&(reference.replica==rep)].itertuples():
            local = x.config_for(cfg,output,v.profile)
            local["experiment"].update(warmup_s=2.,measurement_s=8.)
            tasks = x.workload(local,260.,10.,v.seed)
            net, comp, _ = x.cmp.build_scenario(local,"combined",v.disturbance_seed,x.TRAIN_WINDOWS)
            if name=="DQN":
                policy = x.cmp.DQNPolicy(local,model,10.)
            else:
                policy = x.cmp.GlobalBatchAwarePPOPolicy(local,model=model,horizon_s=10.,
                                                        sampling_seed=v.sampling_seed)
            x.require(type(policy.encoder) is x.cmp.GlobalBatchAwareEncoder, "Unexpected encoder")
            sim = x.SafeReorderGlobalSimulator(local,tasks,policy,net,comp)
            result = sim.run(260.,None,180.,"combined")
            check = {k: result.summary[k] for k in x.be.prior.METRICS if k!="system_cost_rate"}
            check.update(x.be.measured_metrics(sim,result.tasks))
            check["system_cost"] = result.holding_cost + result.deadline_misses
            error = max(abs(getattr(v,k)-value) for k,value in check.items())
            x.require(error < 1e-10 and x.b._trace_hash(tasks,net,comp)==v.trace_hash, "Replay differs")
            fractions = result.tasks.node_id.value_counts(normalize=True)
            rows.append(dict(algorithm=name, replica=rep, profile=v.profile, seed=v.seed,
                             max_metric_error=error, busiest_node=fractions.idxmax(),
                             busiest_node_share=fractions.max(), measured_tasks=len(result.tasks)))
            del sim,result,policy
            gc.collect()
        x.require(before==model_digest(model), "Weight mutation")
        print("Matched original encoder", name, rep, flush=True)
    x.require(len(rows)==54, "Incomplete audit")
    x.save_csv(rows, output/"validation_replay_summary.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output",type=Path,default=x.OUTPUT)
    out = parser.parse_args().output
    torch.set_num_threads(1)
    digest = x.file_sha256(out/"protocol.json")
    saved = pd.read_csv(out/"checkpoint_summary.csv")
    check_states(out,digest,saved)
    replay(out,digest,saved)
