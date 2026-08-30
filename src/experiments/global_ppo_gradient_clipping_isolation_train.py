from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from src.config import load_config
from src.experiments.global_ppo_dynamic_network_train import (
    HORIZONS, INITIALIZATION_SEEDS, RATE, REFERENCE_CHECKPOINT,
    TRAIN_SEED_START, VALIDATION_CADENCE, _config, validate,
)
from src.rl.global_batch_aware_ppo_trainer import GlobalBatchAwarePPOTrainer


VARIANTS = ("joint_clip_current", "separate_clip")
REPLICAS = (1, 2, 3)


def _norm(parameters):
    return float(np.sqrt(sum(float(parameter.grad.detach().pow(2).sum())
        for parameter in parameters if parameter.grad is not None)))


def _parameter_norm(parameters):
    return float(np.sqrt(sum(float(parameter.detach().pow(2).sum()) for parameter in parameters)))


def _delta_norm(before, parameters):
    return float(np.sqrt(sum(float((parameter.detach() - old).pow(2).sum())
        for old, parameter in zip(before, parameters))))


def _hash_state(model):
    digest = hashlib.sha256()
    for name, tensor in model.state_dict().items():
        digest.update(name.encode()); digest.update(tensor.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


class InstrumentedTrainer(GlobalBatchAwarePPOTrainer):
    def __init__(self, config, seed, clipping_mode):
        super().__init__(config, seed)
        self.clipping_mode = clipping_mode

    @property
    def actor_parameters(self):
        return list(self.model.node_encoder.parameters()) + list(self.model.node_scorer.parameters())

    @property
    def critic_parameters(self):
        return list(self.model.critic.parameters())

    def update_instrumented(self, rollout, replica, rollout_index):
        node_states = torch.as_tensor(rollout.node_features)
        critic_states = torch.as_tensor(rollout.critic_features)
        masks = torch.as_tensor(rollout.masks)
        actions = torch.as_tensor(rollout.actions)
        old_log_probs = torch.as_tensor(rollout.log_probs)
        returns = torch.as_tensor(rollout.returns)
        advantages = torch.as_tensor(rollout.advantages)
        advantages = (advantages - advantages.mean()) / (advantages.std(unbiased=False) + 1e-8)
        clip = float(self.params["clip_range"]); max_norm = float(self.params["max_grad_norm"])
        actor_params = self.actor_parameters; critic_params = self.critic_parameters
        actor_before = [parameter.detach().clone() for parameter in actor_params]
        critic_before = [parameter.detach().clone() for parameter in critic_params]
        actor_base_norm = _parameter_norm(actor_params); critic_base_norm = _parameter_norm(critic_params)
        indices = np.arange(len(actions)); batch_rows = []
        self.model.train()
        for epoch in range(int(self.params["update_epochs"])):
            self.rng.shuffle(indices)
            for minibatch_index, start in enumerate(range(
                    0, len(indices), int(self.params["minibatch_size"])), start=1):
                batch = torch.as_tensor(indices[start:start + int(self.params["minibatch_size"])] )
                distribution = self.model.distribution(node_states[batch], masks[batch])
                new_log_probs = distribution.log_prob(actions[batch])
                new_values = self.model.value(critic_states[batch])
                log_ratio = new_log_probs - old_log_probs[batch]; ratio = log_ratio.exp()
                policy_loss = -torch.minimum(
                    ratio * advantages[batch],
                    ratio.clamp(1.0 - clip, 1.0 + clip) * advantages[batch]).mean()
                value_loss = nn.functional.mse_loss(new_values, returns[batch])
                entropy = distribution.entropy().mean()
                loss = policy_loss + float(self.params["value_coef"]) * value_loss - (
                    float(self.params["entropy_coef"]) * entropy)
                self.optimizer.zero_grad(); loss.backward()
                actor_pre = _norm(actor_params); critic_pre = _norm(critic_params)
                joint_pre = float(np.sqrt(actor_pre ** 2 + critic_pre ** 2))
                if self.clipping_mode == "joint_clip_current":
                    nn.utils.clip_grad_norm_(list(self.model.parameters()), max_norm)
                    common_scale = min(1.0, max_norm / max(joint_pre, 1e-12))
                    actor_scale = critic_scale = common_scale
                else:
                    nn.utils.clip_grad_norm_(actor_params, max_norm)
                    nn.utils.clip_grad_norm_(critic_params, max_norm)
                    actor_scale = min(1.0, max_norm / max(actor_pre, 1e-12))
                    critic_scale = min(1.0, max_norm / max(critic_pre, 1e-12))
                    common_scale = np.nan
                actor_post = _norm(actor_params); critic_post = _norm(critic_params)
                self.optimizer.step()
                with torch.no_grad():
                    approx_kl = ((ratio - 1.0) - log_ratio).mean()
                    clip_fraction = ((ratio - 1.0).abs() > clip).float().mean()
                batch_rows.append({"variant": self.clipping_mode, "replica": replica,
                    "rollout": rollout_index, "epoch": epoch + 1,
                    "minibatch": minibatch_index, "samples": len(batch),
                    "policy_loss": float(policy_loss.detach()),
                    "value_loss": float(value_loss.detach()), "entropy": float(entropy.detach()),
                    "approx_kl": float(approx_kl.detach()),
                    "clip_fraction": float(clip_fraction.detach()),
                    "actor_preclip_norm": actor_pre, "critic_preclip_norm": critic_pre,
                    "joint_preclip_norm": joint_pre, "common_clip_scale": common_scale,
                    "actor_clip_scale": actor_scale, "critic_clip_scale": critic_scale,
                    "actor_postclip_norm": actor_post, "critic_postclip_norm": critic_post})
        variance = float(np.var(rollout.returns))
        explained = 0.0 if variance <= 1e-12 else float(
            1.0 - np.var(rollout.returns - rollout.values) / variance)
        self.model.eval(); batches = pd.DataFrame(batch_rows)
        actor_delta = _delta_norm(actor_before, actor_params); critic_delta = _delta_norm(critic_before, critic_params)
        update = {name: float(batches[name].mean()) for name in (
            "policy_loss", "value_loss", "entropy", "approx_kl", "clip_fraction",
            "actor_preclip_norm", "critic_preclip_norm", "joint_preclip_norm",
            "actor_postclip_norm", "critic_postclip_norm")}
        update.update({"explained_variance": explained,
            "actor_parameter_update_norm": actor_delta,
            "actor_relative_update_norm": actor_delta / max(actor_base_norm, 1e-12),
            "critic_parameter_update_norm": critic_delta,
            "critic_relative_update_norm": critic_delta / max(critic_base_norm, 1e-12)})
        return update, batches


def train_one(config, variant, replica, output):
    trainer = InstrumentedTrainer(config, INITIALIZATION_SEEDS[replica], variant)
    initial_hash = _hash_state(trainer.model)
    training_rows, validation_rows, gradient_frames, paths = [], [], [], {}
    for rollout_index in range(1, 73):
        seed = TRAIN_SEED_START + rollout_index - 1
        rollout = trainer.collect("combined", RATE, seed, seed + 100000)
        update, gradients = trainer.update_instrumented(rollout, replica, rollout_index)
        gradient_frames.append(gradients); trainer.total_steps += len(rollout.actions)
        training_rows.append({"variant": variant, "replica": replica,
            "initialization_seed": INITIALIZATION_SEEDS[replica], "initial_state_hash": initial_hash,
            "rollout": rollout_index, "scenario": "combined", "arrival_rate": RATE,
            "workload_seed": seed, "disturbance_seed": seed + 100000,
            "total_steps": trainer.total_steps, "rollout_steps": len(rollout.actions),
            "episodic_return": float(rollout.rewards.sum()),
            "mean_reward": float(rollout.rewards.mean()),
            "holding_cost_per_step": rollout.holding_cost / len(rollout.actions),
            "deadline_miss_rate": rollout.deadline_misses / len(rollout.actions),
            "mean_delta_t": float(rollout.delta_ts.mean()), **update})
        if rollout_index % VALIDATION_CADENCE == 0:
            metrics = validate(config, trainer.model)
            validation_rows.append({"variant": variant, "replica": replica,
                "checkpoint_rollout": rollout_index, **metrics})
        if rollout_index in HORIZONS:
            path = output / f"{variant}_replica_{replica}_horizon_{rollout_index}.pt"
            torch.save({"model": copy.deepcopy(trainer.model.state_dict()),
                "variant": variant, "replica": replica, "horizon": rollout_index,
                "initialization_seed": INITIALIZATION_SEEDS[replica],
                "initial_state_hash": initial_hash, "scenario": "combined",
                "arrival_rate": RATE, "ppo": copy.deepcopy(config["ppo"])}, path)
            paths[rollout_index] = path
        print(f"{variant} replica={replica} rollout={rollout_index}/72", flush=True)
    return (pd.DataFrame(training_rows), pd.DataFrame(validation_rows),
            pd.concat(gradient_frames, ignore_index=True), paths, initial_hash)


def implementation_audit(gradients):
    rows = []
    for variant in VARIANTS:
        sample = gradients[(gradients.variant == variant) & (gradients.rollout == 1)].copy()
        for replica, group in sample.groupby("replica"):
            first = group.iloc[0]
            expected_actor_scale = min(1.0, .5 / max(first.actor_preclip_norm, 1e-12))
            expected_critic_scale = min(1.0, .5 / max(first.critic_preclip_norm, 1e-12))
            if variant == "joint_clip_current":
                correct = bool(abs(first.actor_clip_scale - first.common_clip_scale) < 1e-6
                    and abs(first.critic_clip_scale - first.common_clip_scale) < 1e-6)
            else:
                correct = bool(abs(first.actor_clip_scale - expected_actor_scale) < 1e-6
                    and abs(first.critic_clip_scale - expected_critic_scale) < 1e-6
                    and first.actor_postclip_norm <= .50001 and first.critic_postclip_norm <= .50001)
            rows.append({"variant": variant, "replica": replica,
                "actor_preclip_norm": first.actor_preclip_norm,
                "critic_preclip_norm": first.critic_preclip_norm,
                "joint_preclip_norm": first.joint_preclip_norm,
                "common_clip_scale": first.common_clip_scale,
                "actor_clip_scale": first.actor_clip_scale,
                "critic_clip_scale": first.critic_clip_scale,
                "actor_postclip_norm": first.actor_postclip_norm,
                "critic_postclip_norm": first.critic_postclip_norm,
                "expected_actor_clip_scale": expected_actor_scale,
                "expected_critic_clip_scale": expected_critic_scale,
                "implementation_correct": correct})
    return pd.DataFrame(rows)


def run(config_path, output_dir):
    output = Path(output_dir); output.mkdir(parents=True, exist_ok=True)
    config, ppo_source = _config(load_config(config_path), REFERENCE_CHECKPOINT)
    pd.DataFrame([{ "scenario": "combined", "arrival_rate": RATE,
        "variants": "|".join(VARIANTS), "replicas": 3, "train_rollouts": 72,
        "horizons": "24|48|72", "train_seed_start": TRAIN_SEED_START,
        "validation_cadence": VALIDATION_CADENCE,
        "only_variable": "gradient clipping parameter collection",
        "optimizer": "one shared Adam for Actor+Critic in both variants",
        "ppo_config_json": json.dumps(ppo_source, sort_keys=True)}]).to_csv(
            output / "experiment_config.csv", index=False)
    training, validation, gradients, manifest = [], [], [], []
    hashes = {}
    for variant in VARIANTS:
        for replica in REPLICAS:
            local_train, local_validation, local_gradients, paths, initial_hash = train_one(
                config, variant, replica, output)
            training.append(local_train); validation.append(local_validation)
            gradients.append(local_gradients); hashes[(variant, replica)] = initial_hash
            for horizon, path in paths.items():
                manifest.append({"variant": variant, "replica": replica, "horizon": horizon,
                    "initialization_seed": INITIALIZATION_SEEDS[replica],
                    "initial_state_hash": initial_hash, "checkpoint": str(path),
                    "paired_variant": VARIANTS[1 - VARIANTS.index(variant)]})
    training_frame = pd.concat(training, ignore_index=True)
    validation_frame = pd.concat(validation, ignore_index=True)
    gradient_frame = pd.concat(gradients, ignore_index=True)
    training_frame.to_csv(output / "training_curve.csv", index=False)
    validation_frame.to_csv(output / "validation_curve.csv", index=False)
    gradient_frame.to_csv(output / "gradient_norms.csv", index=False)
    training_frame[["variant", "replica", "rollout", "actor_parameter_update_norm",
        "actor_relative_update_norm", "critic_parameter_update_norm",
        "critic_relative_update_norm"]].to_csv(output / "parameter_update_magnitude.csv", index=False)
    manifest_frame = pd.DataFrame(manifest)
    manifest_frame["paired_initial_hash_matches"] = manifest_frame.apply(
        lambda row: hashes[(row.variant, row.replica)] == hashes[(row.paired_variant, row.replica)], axis=1)
    manifest_frame.to_csv(output / "replica_manifest.csv", index=False)
    audit = implementation_audit(gradient_frame)
    audit.to_csv(output / "gradient_clipping_implementation_audit.csv", index=False)
    correct = bool(audit[audit.variant == "separate_clip"].implementation_correct.all()
                   and manifest_frame.paired_initial_hash_matches.all())
    pd.DataFrame([{"SEPARATE_CLIPPING_IMPLEMENTED_CORRECTLY": correct}]).to_csv(
        output / "implementation_verdict.csv", index=False)
    return {"SEPARATE_CLIPPING_IMPLEMENTED_CORRECTLY": correct,
            "training_rows": len(training_frame), "gradient_rows": len(gradient_frame)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/base.yaml")
    parser.add_argument("--output-dir", default="outputs/global_ppo_gradient_clipping_isolation")
    args = parser.parse_args(); print(run(args.config, args.output_dir))


if __name__ == "__main__":
    main()
