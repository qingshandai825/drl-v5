"""Attribute two historical Actor updates with matched sample-credit ablations."""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from src.config import load_config
from src.experiments import global_ppo_dynamic_response as original
from src.experiments import global_ppo_queue_checkpoint_replay as replay
from src.experiments import global_ppo_queue_failure_replay as failure
from src.experiments.global_ppo_late_update_inputs import ORIGINAL, OUTPUT
from src.policies.global_batch_aware_ppo import FIDX
from src.rl.global_batch_aware_ppo_trainer import GlobalBatchAwarePPOTrainer, GlobalRollout
from src.workload.trace import file_sha256


def capture(job):
    seed, event = job
    arrivals = original.workload(seed, original.DURATION)
    network, compute, _ = original.build_scenario(original._CONFIG, "combined", seed + 200000, original.WINDOWS)
    if original._trace_hash(arrivals, network, compute) != event["trace_hash"]:
        raise AssertionError("Accident trace hash differs")
    model = original._MODELS["combined_train", 3]
    policy = failure.RecordedPolicy(model, seed, None)
    policy.inner.encoder = replay.CaptureEncoder(original._CONFIG, event["onset"] - 0.5,
                                                  event["first_50"] + 0.001)
    sim = original.SafeReorderGlobalSimulator(original._CONFIG, arrivals, policy, network, compute)
    sim.run(original.RATE, None, original.LAMBDA_REF_RR, "combined")
    if failure.decision_digest([row for row in policy.rows if row[0] < event["onset"]]) != event["prefix_sha256"]:
        raise AssertionError("Historical accident prefix differs")
    target = next(i for i, node in enumerate(sim.nodes) if node.node_id == event["node"])
    selected = [s for _, _, _, s in policy.inner.encoder.states
                if s.raw_nodes[target]["waiting_queue_length"] >= 12]
    return (seed, target, np.stack([s.node_features for s in selected]),
            np.stack([s.action_mask for s in selected]))


def training_samples(rollout, config):
    indices = np.arange(len(rollout.actions))
    features = rollout.node_features[indices, rollout.actions]
    kind = np.where(features[:, FIDX["task_bert"]] == 1, "bert", "resnet")
    gpu = np.where(features[:, FIDX["gpu_A100"]] == 1, "A100", "T4")
    scaled = features[:, FIDX["committed_backlog"]].astype(float)
    backlog = config["ddqn"]["state_normalization"]["committed_backlog_scale_s"] * scaled / (1 - scaled)
    slo = np.array([config["workload"]["slo_s"][k] for k in kind])
    queue_feature = features[:, FIDX["waiting_queue"]].astype(float)
    queue_scale = config["ddqn"]["state_normalization"]["queue_depth_scale"]
    queue = np.rint(queue_scale * queue_feature / (1 - queue_feature)).astype(int)
    raw = torch.as_tensor(rollout.advantages)
    advantage = ((raw - raw.mean()) / (raw.std(unbiased=False) + 1e-8)).numpy()
    return pd.DataFrame({"sample": indices, "task_type": kind, "gpu": gpu,
                         "action": rollout.actions + 1, "queue": queue, "backlog_s": backlog,
                         "backlog_slo": backlog / slo, "over_slo": backlog >= slo,
                         "batch_ready": features[:, FIDX["batch_completion_fraction"]] == 1,
                         "positive": advantage > 0, "raw_gae": rollout.advantages,
                         "advantage": advantage})


def masks_for(samples):
    a100, over, positive = (samples[k] for k in ("gpu", "over_slo", "positive"))
    a100 = a100.eq("A100")
    masks = {"all_A100": a100, "all_T4": ~a100, "all_over_SLO": over,
             "A100_positive": a100 & positive, "A100_negative": a100 & ~positive,
             "T4_positive": ~a100 & positive, "T4_negative": ~a100 & ~positive,
             "over_SLO_A100_positive": a100 & positive & over,
             "under_SLO_A100_positive": a100 & positive & ~over,
             "A100_queue_12_plus": a100 & samples.queue.ge(12)}
    for kind in ("bert", "resnet"):
        task = samples.task_type.eq(kind)
        masks[f"{kind}_positive_A100"] = task & a100 & positive
        masks[f"{kind}_batch_ready_positive_A100"] = task & a100 & positive & samples.batch_ready
        masks[f"{kind}_negative_T4"] = task & ~a100 & ~positive
    for node in sorted(samples.action.unique()):
        masks[f"N{node}_positive"] = samples.action.eq(node) & positive
    return masks


def load_trainer(config, payload):
    trainer = GlobalBatchAwarePPOTrainer(config, seed=20260833)
    trainer.model.load_state_dict(payload["pre_model"])
    trainer.optimizer.load_state_dict(payload["optimizer"])
    trainer.rng.bit_generator.state = payload["minibatch_rng"]
    return trainer


def score(model, probes):
    with torch.no_grad():
        return np.asarray([float(model.distribution(features, masks).probs[:, target].mean())
                           for _, target, features, masks in probes])


def first_order_credit(model, probes, rollout, advantage):
    actor = dict(model.named_parameters())
    actor = {name: value for name, value in actor.items() if not name.startswith("critic.")}
    mean_probability = torch.stack([model.distribution(features, masks).probs[:, target].mean()
                                    for _, target, features, masks in probes]).mean()
    direction = torch.autograd.grad(mean_probability, tuple(actor.values()))
    nodes, masks, actions = (torch.as_tensor(value) for value in (
        rollout.node_features, rollout.masks, rollout.actions))

    def log_prob(*parameters):
        partial = dict(zip(actor, parameters))
        embedded = torch.func.functional_call(model.node_encoder, {
            k.removeprefix("node_encoder."): v for k, v in partial.items() if k.startswith("node_encoder.")
        }, (nodes,))
        logits = torch.func.functional_call(model.node_scorer, {
            k.removeprefix("node_scorer."): v for k, v in partial.items() if k.startswith("node_scorer.")
        }, (embedded,)).squeeze(-1)
        return logits.masked_fill(~masks, -torch.inf).log_softmax(-1).gather(1, actions[:, None])[:, 0]

    _, projected = torch.func.jvp(log_prob, tuple(actor.values()), direction)
    return projected.detach().numpy() * advantage / len(actions)


def run_update(index, output, config, probes):
    input_path = output / f"update_{index}_inputs.pt"
    payload = torch.load(input_path, map_location="cpu", weights_only=True)
    saved = payload["rollout"]
    rollout = GlobalRollout(**{k: v.numpy() if v.ndim else v.item() for k, v in saved.items()})
    if payload["ppo"] != config["ppo"]:
        raise AssertionError("PPO hyperparameters differ from captured inputs")
    samples = training_samples(rollout, config)
    samples.insert(0, "rollout", index)
    groups = masks_for(samples)
    trainer = load_trainer(config, payload)
    before = score(trainer.model, probes)
    samples["initial_gradient_projection"] = first_order_credit(
        trainer.model, probes, rollout, samples.advantage.to_numpy())
    trainer.update(rollout)
    full = score(trainer.model, probes)
    expected = torch.load(ORIGINAL / f"replica3_rollout_{index}.pt", weights_only=True, map_location="cpu")["model"]
    if any(not torch.equal(w, expected[name]) for name, w in trainer.model.state_dict().items()):
        raise AssertionError(f"Exact full-update replay failed at {index}")
    rows = []
    counts = []
    interventions = {"actor_credit_off": np.ones(len(samples), dtype=bool), **groups}
    overslo = samples[groups["over_SLO_A100_positive"]]
    for trial in range(8):
        rng = np.random.default_rng([47081, index, trial])
        control = np.zeros(len(samples), dtype=bool)
        for (kind, ready), subset in overslo.groupby(["task_type", "batch_ready"]):
            eligible = samples.index[groups["under_SLO_A100_positive"]
                                     & samples.task_type.eq(kind) & samples.batch_ready.eq(ready)]
            control[rng.choice(eligible, len(subset), replace=False)] = True
        interventions[f"matched_under_SLO_{trial + 1}"] = control
    for label, removed in interventions.items():
        # Reload optimizer tensors as Adam mutates its slot buffers in-place.
        payload = torch.load(input_path, map_location="cpu", weights_only=True)
        trainer = load_trainer(config, payload)
        removed = np.asarray(removed, dtype=bool)
        trainer.update(rollout, actor_credit_mask=~removed)
        after = score(trainer.model, probes)
        counts.append({"rollout": index, "removed": label, "samples": int(removed.sum()),
                       "total_samples": len(samples), "mean_removed_advantage": samples.advantage[removed].mean(),
                       "selected_12_plus": int((removed & samples.queue.ge(12)).sum()),
                       "initial_gradient_projection": samples.initial_gradient_projection[removed].sum()})
        for (seed, _, _, _), pre, base, alternative in zip(probes, before, full, after, strict=True):
            rows.append({"rollout": index, "removed": label, "seed": seed, "before": pre,
                         "full": base, "masked": alternative, "full_delta": base - pre,
                         "masked_delta": alternative - pre, "drop_from_full": base - alternative})
        print(f"{index}: {label} complete", flush=True)
    audit = {"rollout": index, "matched_all_weights": True, "inputs_sha256": file_sha256(input_path),
             "states": sum(len(features) for _, _, features, _ in probes), "traces": len(probes),
             "total_samples": len(samples), "pre_probability": before.mean(), "post_probability": full.mean()}
    return samples, rows, counts, audit


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    events = pd.read_csv(failure.OUTPUT / "onset_summary.csv", float_precision="round_trip")
    jobs = [(row["seed"], row) for row in events.query("scenario == 'combined' and suspect_crossed_50").to_dict("records")]
    with ProcessPoolExecutor(max_workers=8, initializer=original.initialize, initargs=(args.config,)) as pool:
        probes = [(seed, target, torch.from_numpy(features), torch.from_numpy(masks))
                  for seed, target, features, masks in pool.map(capture, jobs)]
    original.initialize(args.config)
    torch.set_num_threads(14)
    config = load_config(args.config)
    config["ppo"] = original._CONFIG["ppo"]
    print(f"Captured {sum(len(x[2]) for x in probes)} fixed accident states", flush=True)
    samples, rows, counts, audits = [], [], [], []
    for index in (71, 72):
        s, r, c, audit = run_update(index, args.output_dir, config, probes)
        samples.append(s)
        rows.extend(r)
        counts.extend(c)
        audits.append(audit)
    samples = pd.concat(samples, ignore_index=True)
    samples.to_csv(args.output_dir / "training_samples.csv", index=False)
    split = ["rollout", "task_type", "gpu", "over_slo", "positive"]
    samples.groupby(split).agg(samples=("advantage", "size"), mean_advantage=("advantage", "mean"),
                               sum_advantage=("advantage", "sum"),
                               initial_gradient_projection=("initial_gradient_projection", "sum")).to_csv(
                                   args.output_dir / "training_group_summary.csv")
    effects = pd.DataFrame(rows)
    effects.to_csv(args.output_dir / "seed_effect_summary.csv", index=False)
    keys = ["rollout", "removed"]
    stats = effects.groupby(keys)[["full_delta", "masked_delta", "drop_from_full"]].mean().reset_index()
    direction = effects.assign(seeds_reduced=effects.drop_from_full.gt(0)).groupby(keys).seeds_reduced.sum()
    summary = stats.merge(pd.DataFrame(counts), on=keys, validate="one_to_one").join(direction, on=keys)
    summary.to_csv(args.output_dir / "mask_effect_summary.csv", index=False)
    pd.DataFrame(audits).to_csv(args.output_dir / "replay_summary.csv", index=False)


if __name__ == "__main__":
    main()
