from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.config import clone_config, load_config
from src.experiments.global_batch_aware_ppo_diagnosis import (
    RecordingRoutingPolicy, TrackedBatchAwareGreedy, _mean_ci,
)
from src.policies.base import Policy
from src.policies.global_batch_aware_ppo import (
    FIDX, GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder,
    GlobalBatchAwarePPOPolicy,
)
from src.policies.greedy import GreedyPolicy
from src.rl.global_batch_aware_ppo_trainer import (
    GlobalBatchAwarePPOTrainer, SafeReorderGlobalSimulator,
)
from src.workload.trace import generate_workload_trace


RATE = 260.0
IMITATION_SEEDS = {
    "train": tuple(range(75001, 75007)),
    "validation": (76001, 76002),
    "test": (77001, 77002, 77003),
}
PPO_TRAIN_SEEDS = tuple(range(78001, 78025))
PPO_VALIDATION_SEEDS = (79001, 79002, 79003)
PERFORMANCE_SEEDS = tuple(range(80001, 80006))
VARIANTS = {
    "current": {"entropy_coef": 0.01, "learning_rate": 0.0003},
    "lower_entropy": {"entropy_coef": 0.0025, "learning_rate": 0.0003},
    "lower_entropy_plus_lr": {"entropy_coef": 0.0025, "learning_rate": 0.0006},
}


def _config(config: dict, warmup=0.0, measurement=12.0) -> dict:
    cfg = clone_config(config); cfg["batch"]["enabled"] = True
    cfg["batch"]["max_batch_size"] = 4
    cfg["experiment"]["warmup_s"] = float(warmup)
    cfg["experiment"]["measurement_s"] = float(measurement)
    return cfg


def _collect_episode(config, seed, duration=12.0):
    cfg = _config(config, 0.0, duration)
    workload = generate_workload_trace(
        RATE, duration, cfg["workload"]["task_mix"], cfg["workload"]["slo_s"], seed)
    simulator = SafeReorderGlobalSimulator(cfg, workload)
    encoder = GlobalBatchAwareEncoder(cfg); greedy = TrackedBatchAwareGreedy()
    simulator.start(); features, masks, labels, metadata = [], [], [], []
    for ordinal in range(len(workload)):
        task = simulator.env.run(until=simulator.arrival_store.get())
        encoded = encoder.encode(simulator, task, duration)
        label = greedy.select_node(task, simulator)
        features.append(encoded.node_features); masks.append(encoded.action_mask)
        labels.append(label); metadata.append({"seed": seed, "ordinal": ordinal,
            "time": float(simulator.env.now), "task_type": task.task_type,
            "label": label, "label_node": f"N{label + 1}",
            "mean_queue": float(np.mean([r["waiting_queue_length"] for r in encoded.raw_nodes])),
            "max_queue": max(r["waiting_queue_length"] for r in encoded.raw_nodes),
            "mean_backlog": float(np.mean([r["committed_backlog"] for r in encoded.raw_nodes])),
            "max_backlog": max(r["committed_backlog"] for r in encoded.raw_nodes),
            "mean_batch_opportunity": float(np.mean([
                r["batch_completion_fraction"] for r in encoded.raw_nodes]))})
        simulator.dispatch(task, label)
    return (np.asarray(features, np.float32), np.asarray(masks, bool),
            np.asarray(labels, np.int64), pd.DataFrame(metadata))


def collect_imitation(config, output: Path):
    data, summary = {}, []
    for split, seeds in IMITATION_SEEDS.items():
        chunks = []
        for seed in seeds:
            chunk = _collect_episode(config, seed); chunks.append(chunk)
            print(f"Imitation data {split} seed={seed}: {len(chunk[2])}", flush=True)
        x = np.concatenate([c[0] for c in chunks]); m = np.concatenate([c[1] for c in chunks])
        y = np.concatenate([c[2] for c in chunks]); meta = pd.concat([c[3] for c in chunks])
        data[split] = (x, m, y, meta)
        summary.append({"split": split, "episodes": len(seeds), "samples": len(y),
            "seed_start": min(seeds), "seed_end": max(seeds),
            "resnet_fraction": float((meta.task_type == "resnet").mean()),
            "max_label_fraction": float(pd.Series(y).value_counts(normalize=True).max()),
            "mean_queue": float(meta.mean_queue.mean()), "max_queue": int(meta.max_queue.max()),
            "mean_backlog": float(meta.mean_backlog.mean()),
            "max_backlog": float(meta.max_backlog.max()),
            "mean_batch_opportunity": float(meta.mean_batch_opportunity.mean())})
    pd.DataFrame(summary).to_csv(output / "imitation_dataset_summary.csv", index=False)
    return data


def _accuracy(model, dataset):
    x, masks, labels, _ = dataset
    loader = DataLoader(TensorDataset(torch.as_tensor(x), torch.as_tensor(masks),
        torch.as_tensor(labels)), batch_size=1024)
    truth, pred, losses = [], [], []
    model.eval()
    with torch.no_grad():
        for bx, bm, by in loader:
            logits = model.logits(bx).masked_fill(~bm, -torch.inf)
            losses.append(float(nn.functional.cross_entropy(logits, by, reduction="sum")))
            truth.append(by.numpy()); pred.append(logits.argmax(-1).numpy())
    truth, pred = np.concatenate(truth), np.concatenate(pred)
    return float(np.mean(truth == pred)), sum(losses) / len(truth), truth, pred


def train_imitation(config, data, output):
    torch.manual_seed(20260830); np.random.seed(20260830)
    encoder = GlobalBatchAwareEncoder(_config(config))
    model = GlobalBatchAwareActorCritic(
        encoder.node_feature_size, encoder.critic_feature_size,
        list(config["ppo"]["hidden_sizes"]))
    optimizer = torch.optim.Adam(model.node_encoder.parameters(), lr=1e-3)
    optimizer.add_param_group({"params": model.node_scorer.parameters()})
    x, masks, labels, _ = data["train"]
    generator = torch.Generator().manual_seed(20260830)
    loader = DataLoader(TensorDataset(torch.as_tensor(x), torch.as_tensor(masks),
        torch.as_tensor(labels)), batch_size=512, shuffle=True, generator=generator)
    best_loss, best_state, stale, rows = np.inf, None, 0, []
    for epoch in range(1, 31):
        model.train(); total = 0.0
        for bx, bm, by in loader:
            logits = model.logits(bx).masked_fill(~bm, -torch.inf)
            loss = nn.functional.cross_entropy(logits, by)
            optimizer.zero_grad(); loss.backward(); optimizer.step()
            total += float(loss.detach()) * len(by)
        train_acc, _, _, _ = _accuracy(model, data["train"])
        val_acc, val_loss, _, _ = _accuracy(model, data["validation"])
        rows.append({"epoch": epoch, "train_loss": total / len(labels),
            "train_accuracy": train_acc, "validation_loss": val_loss,
            "validation_accuracy": val_acc})
        print(f"Imitation epoch {epoch}: train={train_acc:.4f} val={val_acc:.4f}", flush=True)
        if val_loss < best_loss - 1e-5:
            best_loss, best_state, stale = val_loss, copy.deepcopy(model.state_dict()), 0
        else:
            stale += 1
            if stale >= 5: break
    model.load_state_dict(best_state); torch.save({"model": model.state_dict()},
        output / "imitation_actor.pt")
    curve = pd.DataFrame(rows); curve.to_csv(output / "imitation_training_curve.csv", index=False)
    summaries, test_truth, test_pred = [], None, None
    for split in IMITATION_SEEDS:
        accuracy, loss, truth, pred = _accuracy(model, data[split])
        summaries.append({"split": split, "accuracy": accuracy, "cross_entropy_loss": loss,
            "random_accuracy": 1 / 9, "samples": len(truth)})
        if split == "test": test_truth, test_pred = truth, pred
    pd.DataFrame(summaries).to_csv(output / "imitation_test_summary.csv", index=False)
    matrix = pd.crosstab(pd.Series(test_truth, name="true_node"),
                         pd.Series(test_pred, name="predicted_node"), dropna=False)
    matrix = matrix.reindex(index=range(9), columns=range(9), fill_value=0)
    matrix.index = [f"N{i+1}" for i in matrix.index]
    matrix.columns = [f"pred_N{i+1}" for i in range(9)]
    matrix.to_csv(output / "imitation_confusion_matrix.csv")
    per_node = [{"node_id": f"N{i+1}", "test_samples": int((test_truth == i).sum()),
        "accuracy": float(np.mean(test_pred[test_truth == i] == i))
        if np.any(test_truth == i) else np.nan} for i in range(9)]
    pd.DataFrame(per_node).to_csv(output / "imitation_per_node_accuracy.csv", index=False)
    return model, pd.DataFrame(summaries)


def _probs(model, nodes, mask):
    with torch.no_grad():
        return model.distribution(torch.as_tensor(nodes).unsqueeze(0),
            torch.as_tensor(mask).unsqueeze(0)).probs.squeeze(0).numpy()


def sensitivity(config, model, source):
    cfg = _config(config, 0.0, 2.0)
    workload = generate_workload_trace(RATE, 2.0, cfg["workload"]["task_mix"],
        cfg["workload"]["slo_s"], 77501)
    simulator = SafeReorderGlobalSimulator(cfg, workload); simulator.start()
    task = simulator.env.run(until=simulator.arrival_store.get())
    encoded = GlobalBatchAwareEncoder(cfg).encode(simulator, task, 2.0)
    base, mask = encoded.node_features, encoded.action_mask; rows = []
    def compare(test, target, low, high, expected, detail):
        pl, ph = _probs(model, low, mask), _probs(model, high, mask)
        change = float(ph[target] - pl[target])
        rows.append({"source": source, "test": test, "target_node": f"N{target+1}",
            "low_probability": float(pl[target]), "high_probability": float(ph[target]),
            "probability_change": change, "expected_direction": expected,
            "direction_correct": change < 0 if expected == "decrease" else change > 0,
            "detail": detail})
    target = 3; low, high = base.copy(), base.copy()
    low[target, FIDX["network_delay"]], high[target, FIDX["network_delay"]] = .1, 1.0
    compare("A_network", target, low, high, "decrease", "target network only")
    low, high = base.copy(), base.copy()
    for name in ("waiting_queue", "committed_backlog", "estimated_queue_time"):
        low[target, FIDX[name]], high[target, FIDX[name]] = .05, .9
    compare("B_queue", target, low, high, "decrease", "queue/backlog jointly consistent")
    target = 0; a100, t4 = base.copy(), base.copy()
    a100[target, FIDX["gpu_A100"]:FIDX["gpu_T4"]+1] = [1, 0]
    t4[target, FIDX["gpu_A100"]:FIDX["gpu_T4"]+1] = [0, 1]
    for name, av, tv in (("t1", .10, .194), ("t4", .20, .389),
        ("t4_per_task", .05, .097), ("adjusted_t1", .10, .194),
        ("adjusted_t4", .20, .389), ("estimated_service_time", .10, .194)):
        a100[target, FIDX[name]], t4[target, FIDX[name]] = av, tv
    compare("C_gpu", target, t4, a100, "increase", "high state is A100")
    target = 4; no_batch, batch = base.copy(), base.copy()
    for name, lo, hi in (("same_type_waiting", 0, .43),
        ("post_dispatch_same_type", .2, .5), ("batch_completion_fraction", .25, 1.0)):
        no_batch[target, FIDX[name]], batch[target, FIDX[name]] = lo, hi
    batch[target, FIDX["resnet_batch_available"]] = 1
    compare("D_batch", target, no_batch, batch, "increase", "incoming type completes B=4")
    target = 5; normal, severe = base.copy(), base.copy()
    for name in ("waiting_queue", "committed_backlog", "estimated_queue_time"):
        normal[target, FIDX[name]], severe[target, FIDX[name]] = .05, 1.0
    compare("E_severe_queue", target, normal, severe, "decrease", "severe queue")
    conflict = base.copy()
    conflict[0, FIDX["network_delay"]] = .05; conflict[0, FIDX["committed_backlog"]] = .9
    conflict[1, FIDX["network_delay"]] = .3; conflict[1, FIDX["committed_backlog"]] = .05
    conflict[2, FIDX["network_delay"]] = .7; conflict[2, FIDX["batch_completion_fraction"]] = 1
    p = _probs(model, conflict, mask)
    rows.append({"source": source, "test": "F_tradeoff", "target_node": f"N{p.argmax()+1}",
        "low_probability": float(p.min()), "high_probability": float(p.max()),
        "probability_change": float(p.max()-p.min()), "expected_direction": "diagnostic",
        "direction_correct": p.max()-p.min() > .01,
        "detail": "|".join(f"p_N{i+1}={x:.6f}" for i,x in enumerate(p))})
    return pd.DataFrame(rows)


def _validation(config, model):
    cfg = _config(config, 2.0, 8.0); duration = 10.0; rows = []
    for seed in PPO_VALIDATION_SEEDS:
        workload = generate_workload_trace(RATE, duration, cfg["workload"]["task_mix"],
            cfg["workload"]["slo_s"], seed)
        policy = GlobalBatchAwarePPOPolicy(cfg, model=model, deterministic=False,
            sampling_seed=seed + 100000, horizon_s=duration)
        result = SafeReorderGlobalSimulator(cfg, workload, policy).run(RATE, None, 180.0, "static")
        rows.append({"environment_seed": seed,
            "episodic_return": -result.holding_cost-result.deadline_misses,
            "slo_goodput": result.summary["slo_goodput"],
            "violation_rate": result.summary["violation_rate"],
            "p99_e2e": result.summary["p99_e2e"]})
    return pd.DataFrame(rows)


def _specialization(config, model, variant, checkpoint_rollout):
    cfg = _config(config, 2.0, 8.0); duration = 10.0; seed = 79501
    workload = generate_workload_trace(RATE, duration, cfg["workload"]["task_mix"],
        cfg["workload"]["slo_s"], seed)
    policy = GlobalBatchAwarePPOPolicy(cfg, model=model, deterministic=False,
        sampling_seed=89501, horizon_s=duration)
    SafeReorderGlobalSimulator(cfg, workload, policy).run(RATE, None, 180.0, "static")
    records = [r for r in policy.records if r["measurement_eligible"]]
    probs = np.asarray([r["probabilities"] for r in records])
    entropy = -np.sum(probs*np.log(probs+1e-12), axis=1)
    ordered = np.sort(probs, axis=1)
    assignments = np.bincount([r["chosen_node_index"] for r in records], minlength=9)/len(records)
    return {"variant": variant, "checkpoint_rollout": checkpoint_rollout,
        "policy_entropy": float(entropy.mean()),
        "normalized_entropy": float(entropy.mean()/np.log(9)),
        "max_action_probability_mean": float(probs.max(1).mean()),
        "top1_minus_top2_probability_gap": float((ordered[:,-1]-ordered[:,-2]).mean()),
        "max_node_assignment_fraction": float(assignments.max()),
        "min_node_assignment_fraction": float(assignments.min()),
        "kl_policy_uniform": float((np.log(9)-entropy).mean())}


def train_variants(config, output):
    all_training, all_validation, all_specialization, configs, checkpoints = [], [], [], [], {}
    for variant, values in VARIANTS.items():
        cfg = clone_config(config); cfg["ppo"]["entropy_coef"] = values["entropy_coef"]
        cfg["ppo"]["learning_rate"] = values["learning_rate"]
        trainer = GlobalBatchAwarePPOTrainer(cfg, seed=20260831)
        best_return, best_state, best_rollout = -np.inf, None, 0
        for index, seed in enumerate(PPO_TRAIN_SEEDS, start=1):
            rollout = trainer.collect("static", RATE, seed, seed + 100000)
            update = trainer.update(rollout); trainer.total_steps += len(rollout.actions)
            all_training.append({"variant": variant, "rollout": index,
                "workload_seed": seed, "total_steps": trainer.total_steps,
                "rollout_steps": len(rollout.actions),
                "mean_reward": float(rollout.rewards.mean()),
                "episodic_return_partial": float(rollout.rewards.sum()),
                "holding_cost_per_step": rollout.holding_cost/len(rollout.actions),
                "deadline_miss_rate": rollout.deadline_misses/len(rollout.actions),
                "mean_delta_t": float(rollout.delta_ts.mean()), **update})
            if index % 6 == 0:
                val = _validation(cfg, trainer.model); val["variant"] = variant
                val["checkpoint_rollout"] = index; all_validation.extend(val.to_dict("records"))
                mean_return = float(val.episodic_return.mean())
                selected_now = mean_return > best_return
                all_specialization.append({**_specialization(cfg, trainer.model, variant, index),
                    "mean_validation_episodic_return": mean_return,
                    "selected_at_evaluation": selected_now})
                if selected_now:
                    best_return, best_rollout = mean_return, index
                    best_state = copy.deepcopy(trainer.model.state_dict())
            print(f"PPO sanity {variant} {index}/24 entropy={update['entropy']:.4f}", flush=True)
        trainer.model.load_state_dict(best_state)
        path = output / f"ppo_{variant}_best.pt"
        torch.save({"model": best_state, "selected_rollout": best_rollout,
            "validation_return": best_return, "variant": variant,
            "ppo": dict(cfg["ppo"])}, path); checkpoints[variant] = path
        configs.append({"variant": variant, **values,
            "shared_actor_critic_optimizer": True,
            "actor_lr_independently_changed": False,
            "train_rollouts": 24, "selected_rollout": best_rollout})
    training = pd.DataFrame(all_training); validation = pd.DataFrame(all_validation)
    specialization = pd.DataFrame(all_specialization)
    specialization["selected"] = specialization.apply(lambda r:
        int(r.checkpoint_rollout) == next(x["selected_rollout"] for x in configs
                                         if x["variant"] == r.variant), axis=1)
    pd.DataFrame(configs).to_csv(output / "ppo_variant_config.csv", index=False)
    training.to_csv(output / "ppo_training_curve.csv", index=False)
    validation.to_csv(output / "ppo_validation_summary.csv", index=False)
    specialization.to_csv(output / "entropy_specialization.csv", index=False)
    training[["variant","rollout","policy_loss","value_loss","explained_variance",
        "entropy","approx_kl","clip_fraction","gradient_norm"]].to_csv(
            output / "update_magnitude.csv", index=False)
    return checkpoints, training, validation, specialization


class UniformRandomPolicy(Policy):
    name = "uniform_random"
    def __init__(self, seed): self.seed=seed; self.rng=np.random.default_rng(seed)
    def reset(self): self.rng=np.random.default_rng(self.seed)
    def select_node(self, task, simulator):
        return int(self.rng.choice(np.flatnonzero(simulator.valid_node_mask(task))))


def performance(config, checkpoints, output):
    cfg = _config(config, 2.0, 8.0); duration=10.0
    policies = ["uniform_random", "original_greedy", "batch_aware_greedy",
                "current", "lower_entropy", "lower_entropy_plus_lr"]
    runs, routing, distances = [], [], []
    for seed in PERFORMANCE_SEEDS:
        workload = generate_workload_trace(RATE,duration,cfg["workload"]["task_mix"],
            cfg["workload"]["slo_s"],seed)
        for name in policies:
            inner = (UniformRandomPolicy(seed+200000) if name=="uniform_random" else
                GreedyPolicy() if name=="original_greedy" else
                TrackedBatchAwareGreedy() if name=="batch_aware_greedy" else
                GlobalBatchAwarePPOPolicy(cfg,checkpoint=checkpoints[name],deterministic=False,
                    sampling_seed=seed+300000,horizon_s=duration))
            recorder=RecordingRoutingPolicy(cfg,name,inner,duration)
            result=SafeReorderGlobalSimulator(cfg,workload,recorder).run(RATE,None,180.0,"static")
            records=[r for r in recorder.records if r["measurement_eligible"]]
            lengths=[n["waiting_queue_length"] for r in records for n in r["raw_nodes"]]
            runs.append({"policy":name,"environment_seed":seed,**result.summary,
                "p95_queue_length":float(np.percentile(lengths,95))})
            counts=np.bincount([r["chosen_node_index"] for r in records],minlength=9)
            fractions=counts/counts.sum()
            for i,f in enumerate(fractions): routing.append({"policy":name,
                "environment_seed":seed,"node_id":f"N{i+1}","assignment_fraction":f})
            if name in checkpoints:
                probs=np.asarray([r["probabilities"] for r in records]); ent=-np.sum(
                    probs*np.log(probs+1e-12),axis=1)
                distances.append({"variant":name,"environment_seed":seed,
                    "kl_policy_uniform":float((np.log(9)-ent).mean()),
                    "entropy_ratio":float(ent.mean()/np.log(9)),
                    "assignment_l1_uniform":float(np.abs(fractions-1/9).sum())})
        print(f"Static260 performance seed={seed} complete",flush=True)
    raw=pd.DataFrame(runs); metrics=["slo_goodput","violation_rate","p99_e2e",
        "mean_queue_wait","mean_queue_depth","max_queue_depth","p95_queue_length"]
    rows=[]
    for policy,g in raw.groupby("policy",sort=False):
        row={"policy":policy,"seeds":len(g)}
        for metric in metrics:
            mean,ci=_mean_ci(g[metric]);row[f"{metric}_mean"]=mean;row[f"{metric}_ci95"]=ci
        rows.append(row)
    pd.DataFrame(rows).to_csv(output/"static260_performance.csv",index=False)
    pd.DataFrame(routing).groupby(["policy","node_id"],as_index=False).assignment_fraction.agg(
        ["mean","std"]).reset_index().to_csv(output/"routing_distribution.csv",index=False)
    pd.DataFrame(distances).groupby("variant",as_index=False).agg(
        kl_policy_uniform_mean=("kl_policy_uniform","mean"),
        entropy_ratio_mean=("entropy_ratio","mean"),
        assignment_l1_uniform_mean=("assignment_l1_uniform","mean")).to_csv(
            output/"random_distance_summary.csv",index=False)
    return pd.DataFrame(rows), pd.DataFrame(distances)


def _markdown(frame):
    names=list(frame.columns);lines=["| "+" | ".join(names)+" |",
        "| "+" | ".join(["---"]*len(names))+" |"]
    for row in frame.itertuples(index=False,name=None):lines.append("| "+" | ".join(
        f"{x:.6f}" if isinstance(x,float) and np.isfinite(x) else str(x) for x in row)+" |")
    return "\n".join(lines)


def finalize(output, imitation_summary, imitation_sensitivity, training=None,
             specialization=None, sensitivities=None, perf=None, distances=None):
    test_acc=float(imitation_summary[imitation_summary.split=="test"].accuracy.iloc[0])
    iq=imitation_sensitivity.set_index("test")
    representation=bool(test_acc>=.80 and iq.loc["B_queue","direction_correct"]
                        and iq.loc["D_batch","direction_correct"])
    supervised=bool(test_acc>1/9+.20)
    if not representation:
        flags={"SUPERVISED_GREEDY_IMITATION_PASS":supervised,
            "ACTOR_REPRESENTATION_SUFFICIENT":False,
            "CURRENT_EXPLORATION_TOO_STRONG":False,"ACTOR_UPDATE_TOO_WEAK":False,
            "QUEUE_SENSITIVITY_FIXED":False,"BATCH_SENSITIVITY_FIXED":False,
            "GLOBAL_PPO_ESCAPES_NEAR_UNIFORM":False,
            "GLOBAL_PPO_STATIC260_SANITY_PASS":False,
            "NEXT_RECOMMENDED_DIRECTION":"FIX_REPRESENTATION_OR_INPUT_PIPELINE"}
        extra="PPO sanity ablation 未执行，因为 representation gate 未通过。"
    else:
        selected=specialization[specialization.selected.astype(bool)].set_index("variant")
        sens=sensitivities.set_index(["source","test"])
        perfidx=perf.set_index("policy"); random=perfidx.loc["uniform_random"]
        candidates=["lower_entropy","lower_entropy_plus_lr"]
        queue_fixed=any(bool(sens.loc[(v,"B_queue"),"direction_correct"]) for v in candidates)
        batch_fixed=any(bool(sens.loc[(v,"D_batch"),"direction_correct"]) for v in candidates)
        current_strong=bool(selected.loc["current","normalized_entropy"]>.95)
        best=min(candidates,key=lambda v:perfidx.loc[v,"violation_rate_mean"])
        escapes=bool(selected.loc[best,"normalized_entropy"]<.95
            and selected.loc[best,"max_node_assignment_fraction"]<.80
            and perfidx.loc[best,"slo_goodput_mean"]>random.slo_goodput_mean+10)
        sanity=bool(escapes and perfidx.loc[best,"violation_rate_mean"]
                    <random.violation_rate_mean-.05 and queue_fixed and batch_fixed)
        lower_improves = bool(
            selected.loc["lower_entropy", "normalized_entropy"]
            < selected.loc["current", "normalized_entropy"] - .01
        )
        lr_improves = bool(
            perfidx.loc["lower_entropy_plus_lr", "violation_rate_mean"]
            < perfidx.loc["lower_entropy", "violation_rate_mean"] - .02
        )
        direction=("USE_REDUCED_ENTROPY_CONFIG" if sanity and not lr_improves else
            "USE_REDUCED_ENTROPY_PLUS_LR_CONFIG" if sanity else
            "FURTHER_PPO_OPTIMIZATION_DIAGNOSIS")
        flags={"SUPERVISED_GREEDY_IMITATION_PASS":supervised,
            "ACTOR_REPRESENTATION_SUFFICIENT":True,
            "CURRENT_EXPLORATION_TOO_STRONG":current_strong,
            "ACTOR_UPDATE_TOO_WEAK":bool(lr_improves),
            "QUEUE_SENSITIVITY_FIXED":queue_fixed,"BATCH_SENSITIVITY_FIXED":batch_fixed,
            "GLOBAL_PPO_ESCAPES_NEAR_UNIFORM":escapes,
            "GLOBAL_PPO_STATIC260_SANITY_PASS":sanity,
            "NEXT_RECOMMENDED_DIRECTION":direction}
        extra=f"""Selected-checkpoint specialization:\n\n{_markdown(selected.reset_index())}\n\n
Static-260 performance:\n\n{_markdown(perf)}\n\nBest PPO sanity candidate: `{best}`."""
    report="# Global PPO Actor Learning Sanity Diagnosis\n\n## Verdict\n\n"+"\n".join(
        f"- `{k} = {v}`" for k,v in flags.items())
    report+=f"""

## A. Supervised Actor representation

{_markdown(imitation_summary)}

{_markdown(imitation_sensitivity)}

Train/validation/test 按 episode seed 隔离；监督训练只更新当前 shared node Actor，未使用
Reward、PPO、Critic 或 GAE。Representation gate 为 test accuracy≥0.80 且 queue/Batch
sensitivity 方向正确。

## B-H. PPO sanity

{extra}

三个 variant 使用相同 24 rollouts、相同 workload seeds 与 simulation time；checkpoint 只按
mean validation episodic return 选择。Variant C 因现有 Actor/Critic 共用 optimizer，使用
整体 LR×2，没有重构 optimizer。

## Stop

本轮仅运行 Static-260；未运行 combined/280/300/320、formal baseline、MSL，也未修改
Reward、observation、Actor/Critic architecture、Local controller、workload/topology/SLO。
"""
    (output/"diagnosis.md").write_text(report,encoding="utf-8");return flags


def run(config, output_dir="outputs/global_ppo_actor_sanity"):
    output=Path(output_dir);output.mkdir(parents=True,exist_ok=True)
    data=collect_imitation(config,output)
    actor, imitation_summary=train_imitation(config,data,output)
    imitation_sensitivity=sensitivity(config,actor,"supervised_actor")
    test_acc=float(imitation_summary[imitation_summary.split=="test"].accuracy.iloc[0])
    gate=bool(test_acc>=.80
        and imitation_sensitivity.set_index("test").loc["B_queue","direction_correct"]
        and imitation_sensitivity.set_index("test").loc["D_batch","direction_correct"])
    if not gate:
        imitation_sensitivity.to_csv(output/"sensitivity_tests.csv",index=False)
        for name in ("ppo_variant_config.csv","ppo_training_curve.csv","ppo_validation_summary.csv",
            "entropy_specialization.csv","update_magnitude.csv","routing_distribution.csv",
            "static260_performance.csv","random_distance_summary.csv"):
            pd.DataFrame().to_csv(output/name,index=False)
        return finalize(output,imitation_summary,imitation_sensitivity)
    checkpoints,training,validation,specialization=train_variants(config,output)
    sensitivity_frames=[imitation_sensitivity]
    for variant,path in checkpoints.items():
        cfg=clone_config(config);cfg["ppo"].update(VARIANTS[variant])
        policy=GlobalBatchAwarePPOPolicy(_config(cfg),checkpoint=path)
        sensitivity_frames.append(sensitivity(cfg,policy.model,variant))
    sensitivities=pd.concat(sensitivity_frames,ignore_index=True)
    sensitivities.to_csv(output/"sensitivity_tests.csv",index=False)
    perf,distances=performance(config,checkpoints,output)
    return finalize(output,imitation_summary,imitation_sensitivity,training,
                    specialization,sensitivities,perf,distances)


def main():
    parser=argparse.ArgumentParser();parser.add_argument("--config",default="configs/base.yaml")
    parser.add_argument("--output-dir",default="outputs/global_ppo_actor_sanity")
    args=parser.parse_args();print(run(load_config(args.config),args.output_dir))


if __name__=="__main__":main()
