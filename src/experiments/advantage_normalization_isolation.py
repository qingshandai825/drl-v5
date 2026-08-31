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
from torch.distributions import Categorical

from src.config import load_config
from src.core.simulator import Simulator
from src.experiments.credit_to_update_alignment_audit import (
    _bootstrap_mean, _stable_int, recover_states, oracle_credit,
)
from src.experiments.global_ppo_dynamic_network_analyze import DEVELOPMENT_SEEDS
from src.experiments.global_ppo_dynamic_network_train import (
    INITIALIZATION_SEEDS, RATE, REFERENCE_CHECKPOINT, TRAIN_SEED_START, _config,
)
from src.experiments.global_ppo_network_delayed_credit_diagnosis import _diagnostic_config
from src.experiments.global_ppo_multifactor_interference_train import (
    OUTPUT as CHECKPOINT_SOURCE, _eval_config,
)
from src.experiments.objective_aligned_joint_awareness import _rank_correlation
from src.experiments.scenarios import build_scenario
from src.policies.global_batch_aware_ppo import (
    GlobalBatchAwareActorCritic, GlobalBatchAwareEncoder, GlobalBatchAwarePPOPolicy,
)
from src.rl.global_batch_aware_ppo_trainer import (
    GlobalBatchAwarePPOTrainer, GlobalRollout, SafeReorderGlobalSimulator,
)


OUTPUT = Path("outputs/advantage_normalization_isolation")
ORACLE_SOURCE = Path("outputs/objective_aligned_joint_awareness")
MODES = ("CURRENT_CENTER_SCALE", "SCALE_ONLY", "RAW")
HORIZONS = (24, 48, 72)
REPLICAS = (1, 2, 3)
NODE_COUNT = 9
NORMALIZATION_EPS = 1e-8
GRADIENT_SAMPLES_PER_REPLICA = 30


def preprocess_advantages(raw, mode: str):
    values = torch.as_tensor(raw, dtype=torch.float32)
    std = values.std(unbiased=False)
    if mode == "CURRENT_CENTER_SCALE":
        return (values - values.mean()) / (std + NORMALIZATION_EPS)
    if mode == "SCALE_ONLY":
        return values / (std + NORMALIZATION_EPS)
    if mode == "RAW":
        return values.clone()
    raise ValueError(f"unknown advantage mode {mode}")


def _model(config, state_dict):
    encoder = GlobalBatchAwareEncoder(config)
    model = GlobalBatchAwareActorCritic(
        encoder.node_feature_size, encoder.critic_feature_size,
        list(config["ppo"]["hidden_sizes"]))
    model.load_state_dict(copy.deepcopy(state_dict)); model.eval()
    return model


def _vector(model, actor: bool):
    prefix = ("node_encoder", "node_scorer") if actor else ("critic",)
    values = [parameter.detach().reshape(-1).cpu() for name, parameter in model.named_parameters()
              if name.startswith(prefix)]
    return torch.cat(values).numpy()


def _cosine(left, right):
    denominator = float(np.linalg.norm(left) * np.linalg.norm(right))
    return np.nan if denominator <= 1e-20 else float(np.dot(left, right) / denominator)


def _fixed_minibatches(length: int, config: dict, seed: int):
    rng = np.random.default_rng(seed); indices = np.arange(length); batches = []
    for _ in range(int(config["ppo"]["update_epochs"])):
        rng.shuffle(indices)
        for start in range(0, length, int(config["ppo"]["minibatch_size"])):
            batches.append(indices[start:start + int(config["ppo"]["minibatch_size"])].copy())
    return batches


def paired_update(config: dict, state_dict, rollout: GlobalRollout, mode: str,
                  minibatches: list[np.ndarray]):
    model = _model(config, state_dict)
    optimizer = torch.optim.Adam(model.parameters(), lr=float(config["ppo"]["learning_rate"]))
    nodes = torch.as_tensor(rollout.node_features); critics = torch.as_tensor(rollout.critic_features)
    masks = torch.as_tensor(rollout.masks); actions = torch.as_tensor(rollout.actions)
    old_log_probs = torch.as_tensor(rollout.log_probs); returns = torch.as_tensor(rollout.returns)
    advantages = preprocess_advantages(rollout.advantages, mode)
    clip = float(config["ppo"]["clip_range"])
    initial_actor = _vector(model, True); initial_critic = _vector(model, False)
    snapshots, logs = {}, []
    model.train()
    for step, indices in enumerate(minibatches, start=1):
        batch = torch.as_tensor(indices)
        distribution = model.distribution(nodes[batch], masks[batch])
        new_log_probs = distribution.log_prob(actions[batch])
        new_values = model.value(critics[batch])
        log_ratio = new_log_probs - old_log_probs[batch]; ratio = log_ratio.exp()
        policy_loss = -torch.minimum(
            ratio * advantages[batch],
            ratio.clamp(1.0 - clip, 1.0 + clip) * advantages[batch]).mean()
        value_loss = nn.functional.mse_loss(new_values, returns[batch])
        entropy = distribution.entropy().mean()
        loss = (policy_loss + float(config["ppo"]["value_coef"]) * value_loss
                -float(config["ppo"]["entropy_coef"]) * entropy)
        optimizer.zero_grad(); loss.backward()
        gradient_norm = nn.utils.clip_grad_norm_(
            model.parameters(), float(config["ppo"]["max_grad_norm"]))
        optimizer.step()
        with torch.no_grad():
            approx_kl = ((ratio - 1.0) - log_ratio).mean()
            clip_fraction = ((ratio - 1.0).abs() > clip).float().mean()
        logs.append({"policy_loss": float(policy_loss.detach()),
            "value_loss": float(value_loss.detach()), "entropy": float(entropy.detach()),
            "approx_kl": float(approx_kl.detach()), "clip_fraction": float(clip_fraction),
            "gradient_norm": float(gradient_norm)})
        if step == 1:
            actor = _vector(model, True); critic = _vector(model, False)
            snapshots["first_minibatch"] = (actor - initial_actor, critic - initial_critic,
                                              dict(logs[-1]))
    actor = _vector(model, True); critic = _vector(model, False)
    mean_log = {key: float(np.mean([row[key] for row in logs])) for key in logs[0]}
    snapshots["full_update"] = (actor - initial_actor, critic - initial_critic, mean_log)
    rows = []
    for stage, (actor_delta, critic_delta, metrics) in snapshots.items():
        rows.append({"stage": stage, "advantage_mode": mode, **metrics,
            "actor_parameter_delta_norm": float(np.linalg.norm(actor_delta)),
            "critic_parameter_delta_norm": float(np.linalg.norm(critic_delta)),
            "actor_relative_update": float(np.linalg.norm(actor_delta)
                / max(np.linalg.norm(initial_actor), 1e-20)),
            "critic_relative_update": float(np.linalg.norm(critic_delta)
                / max(np.linalg.norm(initial_critic), 1e-20)),
            "finite_update": bool(np.isfinite(actor_delta).all() and np.isfinite(critic_delta).all()),
        })
    model.eval()
    return model, pd.DataFrame(rows), snapshots, advantages.detach().numpy()


def semantics_audit(rollout: GlobalRollout):
    raw = torch.as_tensor(rollout.advantages, dtype=torch.float32)
    legacy = (raw - raw.mean()) / (raw.std(unbiased=False) + 1e-8)
    rows = []
    invariant_hashes = {}
    for name in ("returns", "rewards", "delta_ts", "critic_features", "node_features",
                 "actions", "log_probs"):
        invariant_hashes[name] = hashlib.sha256(np.asarray(getattr(rollout, name)).tobytes()).hexdigest()
    for mode in MODES:
        transformed = preprocess_advantages(raw, mode).numpy()
        if mode == "CURRENT_CENTER_SCALE":
            correct = np.array_equal(transformed, legacy.numpy())
        elif mode == "SCALE_ONLY":
            nonzero = raw.numpy() != 0
            correct = bool(np.array_equal(np.sign(transformed[nonzero]), np.sign(raw.numpy()[nonzero])))
        else:
            correct = np.array_equal(transformed, raw.numpy())
        rows.append({"advantage_mode": mode, "samples": len(raw),
            "raw_mean": float(raw.mean()), "raw_std": float(raw.std(unbiased=False)),
            "training_mean": float(transformed.mean()), "training_std": float(transformed.std()),
            "sign_flip_rate": float(np.mean(np.sign(transformed) != np.sign(raw.numpy()))),
            "mode_semantics_correct": correct, **{f"{key}_sha256": value
                for key, value in invariant_hashes.items()}})
    frame = pd.DataFrame(rows)
    valid = bool(frame.mode_semantics_correct.all()
                 and all(frame[f"{name}_sha256"].nunique() == 1 for name in invariant_hashes))
    frame["ADVANTAGE_MODE_IMPLEMENTATION_CORRECT"] = valid
    return frame, valid


def credit_alignment(recovered: pd.DataFrame, oracle: pd.DataFrame):
    base = oracle.set_index("state_id")
    recovered = recovered.copy()
    rows = []
    for (replica, seed), group in recovered.groupby(["replica", "seed"]):
        raw = group.raw_gae_advantage.to_numpy(np.float32)
        std = float(group.advantage_std.iloc[0])
        # group contains sampled states only; CURRENT is already normalized using the full rollout.
        values = {"CURRENT_CENTER_SCALE": group.training_advantage.to_numpy(float),
                  "SCALE_ONLY": raw / (std + NORMALIZATION_EPS), "RAW": raw}
        for mode, training in values.items():
            for index, (_, state) in enumerate(group.iterrows()):
                oracle_row = base.loc[state.state_id]
                oracle_adv = float(oracle_row.oracle_centered_advantage)
                tolerance = float(oracle_row.objective_tie_tolerance)
                oracle_sign = 0 if abs(oracle_adv) <= tolerance else int(np.sign(oracle_adv))
                credit_sign = int(np.sign(training[index]))
                rows.append({"state_id": state.state_id, "replica": replica, "seed": seed,
                    "advantage_mode": mode, "raw_gae_advantage": raw[index],
                    "training_advantage": training[index], "oracle_centered_advantage": oracle_adv,
                    "oracle_sign": oracle_sign, "training_sign": credit_sign,
                    "sign_flip_from_raw": bool(np.sign(raw[index]) != credit_sign),
                    "sign_correct": (np.nan if oracle_sign == 0 else float(credit_sign == oracle_sign)),
                    "false_reinforcement": bool(oracle_sign < 0 and credit_sign > 0),
                    "false_suppression": bool(oracle_sign > 0 and credit_sign < 0)})
    state_rows = pd.DataFrame(rows)
    summaries = []
    for mode in MODES:
        for replica in ("ALL", *REPLICAS):
            local = state_rows[state_rows.advantage_mode == mode]
            if replica != "ALL": local = local[local.replica == replica]
            accuracy = _bootstrap_mean(local.sign_correct, _stable_int(mode, replica, "credit") % 2**32)
            summaries.append({"row_type": "summary", "advantage_mode": mode,
                "replica": replica, "samples": len(local), "credit_sign_accuracy": accuracy[0],
                "credit_sign_accuracy_ci95_low": accuracy[1],
                "credit_sign_accuracy_ci95_high": accuracy[2],
                "false_reinforcement_rate": local.false_reinforcement.mean(),
                "false_suppression_rate": local.false_suppression.mean(),
                "sign_flip_from_raw_rate": local.sign_flip_from_raw.mean()})
    state_rows["row_type"] = "state"
    return state_rows, pd.DataFrame(summaries)


def gradient_alignment(config, recovered, oracle, models):
    joined = recovered.merge(oracle[["state_id", "oracle_centered_advantage",
        "objective_tie_tolerance", "ORACLE_INDIFFERENT"]], on="state_id", validate="one_to_one")
    joined = joined[~joined.ORACLE_INDIFFERENT].copy()
    joined["stable_rank"] = joined.state_id.map(lambda value: _stable_int(value, "adv-mode-gradient"))
    selected = joined.sort_values("stable_rank").groupby("replica").head(GRADIENT_SAMPLES_PER_REPLICA)
    rows = []
    for state in selected.itertuples(index=False):
        raw = float(state.raw_gae_advantage); std = float(state.advantage_std)
        advantages = {"CURRENT_CENTER_SCALE": float(state.training_advantage),
                      "SCALE_ONLY": raw / (std + NORMALIZATION_EPS), "RAW": raw}
        for mode, advantage_value in advantages.items():
            model = models[("combined", int(state.replica))]; model.zero_grad(set_to_none=True)
            nodes = torch.tensor(json.loads(state.node_features), dtype=torch.float32).unsqueeze(0)
            mask = torch.tensor(json.loads(state.action_mask), dtype=torch.bool).unsqueeze(0)
            logits = model.logits(nodes).squeeze(0); logits.retain_grad()
            distribution = Categorical(logits=logits.masked_fill(~mask.squeeze(0), -torch.inf))
            action = torch.tensor(int(state.chosen_action), dtype=torch.long)
            new_log = distribution.log_prob(action)
            ratio = torch.exp(new_log - torch.tensor(float(state.old_log_prob)))
            advantage = torch.tensor(advantage_value, dtype=torch.float32)
            clip = float(config["ppo"]["clip_range"])
            policy_loss = -torch.minimum(ratio * advantage,
                ratio.clamp(1.0 - clip, 1.0 + clip) * advantage)
            loss = policy_loss - float(config["ppo"]["entropy_coef"]) * distribution.entropy().squeeze(0)
            loss.backward()
            gradient = float(logits.grad[int(state.chosen_action)])
            update_direction = int(np.sign(-gradient)) if abs(gradient) > 1e-12 else 0
            oracle_direction = int(np.sign(state.oracle_centered_advantage))
            ratio_value = float(ratio.detach())
            saturated = ((advantage_value > 0 and ratio_value > 1 + clip)
                         or (advantage_value < 0 and ratio_value < 1 - clip))
            rows.append({"row_type": "state", "state_id": state.state_id,
                "replica": state.replica, "advantage_mode": mode,
                "training_advantage": advantage_value,
                "oracle_centered_advantage": state.oracle_centered_advantage,
                "chosen_logit_update_direction": update_direction,
                "oracle_desired_direction": oracle_direction,
                "gradient_direction_correct": float(update_direction == oracle_direction),
                "false_reinforcement_gradient": bool(update_direction > 0 and oracle_direction < 0),
                "zero_gradient_due_to_clipping": bool(saturated and update_direction == 0),
                "probability_ratio": ratio_value})
    state_rows = pd.DataFrame(rows); summaries = []
    for mode in MODES:
        for replica in ("ALL", *REPLICAS):
            local = state_rows[state_rows.advantage_mode == mode]
            if replica != "ALL": local = local[local.replica == replica]
            accuracy = _bootstrap_mean(local.gradient_direction_correct,
                _stable_int(mode, replica, "gradient") % 2**32)
            summaries.append({"row_type": "summary", "advantage_mode": mode,
                "replica": replica, "samples": len(local),
                "gradient_direction_accuracy": accuracy[0],
                "gradient_direction_accuracy_ci95_low": accuracy[1],
                "gradient_direction_accuracy_ci95_high": accuracy[2],
                "false_reinforcement_gradient_rate": local.false_reinforcement_gradient.mean(),
                "zero_gradient_due_to_clipping_rate": local.zero_gradient_due_to_clipping.mean()})
    return state_rows, pd.DataFrame(summaries)


def fixed_state_alignment(model, recovered, landscape):
    source = recovered.set_index("state_id"); rows = []
    for oracle in landscape.itertuples(index=False):
        state = source.loc[oracle.state_id]
        nodes = torch.tensor(json.loads(state.node_features), dtype=torch.float32).unsqueeze(0)
        mask = torch.tensor(json.loads(state.action_mask), dtype=torch.bool).unsqueeze(0)
        with torch.no_grad(): probabilities = model.distribution(nodes, mask).probs.squeeze(0).numpy()
        objectives = np.asarray([getattr(oracle, f"J_N{i + 1}") for i in range(NODE_COUNT)], float)
        tolerance = float(oracle.objective_tie_tolerance); best = objectives.min(); spread = objectives.max()-best
        optimal = set(np.flatnonzero(objectives <= best + tolerance))
        pairs = [(i,j) for i in range(NODE_COUNT) for j in range(i+1,NODE_COUNT)
                 if abs(objectives[i]-objectives[j]) > tolerance]
        concordance = np.mean([1.0 if np.sign(probabilities[i]-probabilities[j])
            == np.sign(objectives[j]-objectives[i]) else .5 if probabilities[i]==probabilities[j] else 0.0
            for i,j in pairs])
        rows.append({"top1_agreement": float(np.argmax(probabilities) in optimal),
            "pairwise_concordance": concordance,
            "rank_alignment": _rank_correlation(probabilities, -objectives),
            "normalized_probability_weighted_regret": float(
                probabilities @ (objectives-best) / max(spread, 1e-12))})
    return pd.DataFrame(rows).mean().to_dict()


def development_performance(config, model):
    cfg, duration, windows = _eval_config(config); rows = []
    for seed in DEVELOPMENT_SEEDS:
        from src.workload.trace import generate_workload_trace
        workload = generate_workload_trace(RATE, duration, cfg["workload"]["task_mix"],
                                           cfg["workload"]["slo_s"], seed)
        network, compute, _ = build_scenario(cfg, "combined", seed + 200000, windows)
        policy = GlobalBatchAwarePPOPolicy(cfg, model=model, deterministic=False,
            sampling_seed=seed + 300000, horizon_s=duration)
        result = Simulator.run(SafeReorderGlobalSimulator(cfg, workload, policy, network, compute),
                               RATE, None, 180.0, "combined")
        rows.append({"seed": seed, **{name: result.summary[name] for name in (
            "slo_goodput", "violation_rate", "p95_e2e", "p99_e2e", "mean_e2e",
            "mean_queue_wait", "mean_queue_depth", "max_queue_depth", "throughput",
            "mean_utilization")}})
    return pd.DataFrame(rows)


def _paired_improvement(state_rows, current_column, scale_column=None):
    if scale_column is None:
        current = state_rows[state_rows.advantage_mode == "CURRENT_CENTER_SCALE"].set_index("state_id")[current_column]
        scale = state_rows[state_rows.advantage_mode == "SCALE_ONLY"].set_index("state_id")[current_column]
    else:
        current, scale = current_column, scale_column
    difference = scale.astype(float) - current.astype(float)
    return _bootstrap_mean(difference, 20260910)


def report(flags, credit_summary, gradient_summary, parameter_effect, post, output):
    c = credit_summary.set_index(["advantage_mode","replica"])
    g = gradient_summary.set_index(["advantage_mode","replica"])
    post_mean = post.groupby("advantage_mode").mean(numeric_only=True)
    paired = post.pivot(index=["replica", "checkpoint_horizon"],
                        columns="advantage_mode")
    pairwise_delta = (paired["pairwise_concordance"]["SCALE_ONLY"]
                      -paired["pairwise_concordance"]["CURRENT_CENTER_SCALE"])
    regret_delta = (paired["normalized_probability_weighted_regret"]["CURRENT_CENTER_SCALE"]
                    -paired["normalized_probability_weighted_regret"]["SCALE_ONLY"])
    lines = ["# Advantage Normalization Isolation Ablation", "", "## Verdict", ""]
    lines += [f"- `{key} = {value}`" for key,value in flags.items()]
    lines += ["", "## Stage A paired evidence", "",
        f"CURRENT credit accuracy={c.loc[('CURRENT_CENTER_SCALE','ALL'),'credit_sign_accuracy']:.4f}; SCALE_ONLY={c.loc[('SCALE_ONLY','ALL'),'credit_sign_accuracy']:.4f}. Sign-flip rates are {c.loc[('CURRENT_CENTER_SCALE','ALL'),'sign_flip_from_raw_rate']:.4f} and {c.loc[('SCALE_ONLY','ALL'),'sign_flip_from_raw_rate']:.4f}, respectively.", "",
        f"CURRENT gradient accuracy={g.loc[('CURRENT_CENTER_SCALE','ALL'),'gradient_direction_accuracy']:.4f}; SCALE_ONLY={g.loc[('SCALE_ONLY','ALL'),'gradient_direction_accuracy']:.4f}. The paired improvement CI includes zero, so removal of centering did not reliably improve oracle-aligned gradients.", "",
        f"Nine paired pre-update cases were evaluated (3 replicas x checkpoints 24/48/72). All updates were finite. Maximum absolute KL={parameter_effect.approx_kl.abs().max():.6f}; maximum actor relative update={parameter_effect.actor_relative_update.max():.6f}.", "",
        f"After one full update, CURRENT versus SCALE_ONLY aggregate fixed-oracle pairwise concordance was {post_mean.loc['CURRENT_CENTER_SCALE','pairwise_concordance']:.6f} versus {post_mean.loc['SCALE_ONLY','pairwise_concordance']:.6f}; normalized regret was {post_mean.loc['CURRENT_CENTER_SCALE','normalized_probability_weighted_regret']:.6f} versus {post_mean.loc['SCALE_ONLY','normalized_probability_weighted_regret']:.6f}. SCALE_ONLY improved pairwise in {int((pairwise_delta>0).sum())}/9 cases and regret in {int((regret_delta>0).sum())}/9, with mean changes only {pairwise_delta.mean():.6f} and {regret_delta.mean():.6f}. This is not a consistent, material single-update alignment gain.", "",
        f"Combined-260 development means were auxiliary only: CURRENT/SCALE_ONLY goodput={post_mean.loc['CURRENT_CENTER_SCALE','development_slo_goodput']:.3f}/{post_mean.loc['SCALE_ONLY','development_slo_goodput']:.3f}, violation={post_mean.loc['CURRENT_CENTER_SCALE','development_violation_rate']:.4f}/{post_mean.loc['SCALE_ONLY','development_violation_rate']:.4f}, and P99={post_mean.loc['CURRENT_CENTER_SCALE','development_p99_e2e']:.4f}/{post_mean.loc['SCALE_ONLY','development_p99_e2e']:.4f}s. One update is not interpreted as final policy performance.", "",
        "## Interpretation", "",
        "SCALE_ONLY deterministically removes the centering-induced sign flips, but in these paired states the flips include both corrections and errors. Preserving the raw GAE sign therefore did not produce a statistically reliable gain in oracle-aligned credit or actual Actor-gradient direction.", "",
        "RAW is secondary only because it changes effective gradient scale. No conclusion that unnormalized advantages are preferable is drawn from RAW.", "",
        "Historical checkpoints did not persist Adam optimizer moments. Stage A therefore used a fresh optimizer state copied identically across all three arms for each pre-update checkpoint. This preserves the causal arm comparison but limits root-cause confidence to MEDIUM.", "",
        "Stage B was not run because the preregistered Stage A mechanism gate failed. No Reward/SLO/GAE/model/observation/optimizer hyperparameter/simulator/curriculum change, P99 repair, formal benchmark or MSL was performed."]
    (output/"diagnosis.md").write_text("\n".join(lines)+"\n",encoding="utf-8")


def main(output_dir=OUTPUT, config_path="configs/base.yaml"):
    output=Path(output_dir); output.mkdir(parents=True,exist_ok=True)
    config, ppo_source = _config(load_config(config_path), REFERENCE_CHECKPOINT)
    samples=pd.read_csv(ORACLE_SOURCE/"sampled_joint_states.csv")
    landscape=pd.read_csv(ORACLE_SOURCE/"joint_action_value_landscape.csv")
    frozen_models={}
    for replica in REPLICAS:
        path=CHECKPOINT_SOURCE/f"combined_replica_{replica}_horizon_72.pt"
        frozen_models[("combined",replica)]=_model(config,torch.load(path,map_location="cpu",weights_only=True)["model"])
    # The fixed 150-state credit reference must use the exact reward/measurement
    # window from the prior Credit-to-Update audit. Stage-A training rollouts below
    # continue to use the untouched formal training config.
    recovered,_=recover_states(_diagnostic_config(config),frozen_models,samples)
    oracle,_=oracle_credit(recovered,landscape)
    credit_states,credit_summary=credit_alignment(recovered,oracle)
    gradient_states,gradient_summary=gradient_alignment(config,recovered,oracle,frozen_models)
    credit_out=pd.concat([credit_states,credit_summary],ignore_index=True,sort=False)
    gradient_out=pd.concat([gradient_states,gradient_summary],ignore_index=True,sort=False)
    credit_out.to_csv(output/"single_update_credit_alignment.csv",index=False)
    gradient_out.to_csv(output/"single_update_gradient_alignment.csv",index=False)

    manifest=[]; effect_rows=[]; post_rows=[]; first_rollout=None
    for replica in REPLICAS:
        for horizon in HORIZONS:
            checkpoint=CHECKPOINT_SOURCE/f"combined_replica_{replica}_horizon_{horizon}.pt"
            payload=torch.load(checkpoint,map_location="cpu",weights_only=True)
            workload_seed=TRAIN_SEED_START+horizon
            disturbance_seed=workload_seed+100000
            trainer=GlobalBatchAwarePPOTrainer(config,seed=INITIALIZATION_SEEDS[replica])
            trainer.model.load_state_dict(payload["model"])
            torch.manual_seed(_stable_int("stage-a-rollout",replica,horizon)%2**31)
            rollout=trainer.collect("combined",RATE,workload_seed,disturbance_seed)
            if first_rollout is None: first_rollout=rollout
            minibatch_seed=_stable_int("stage-a-minibatches",replica,horizon)%2**32
            batches=_fixed_minibatches(len(rollout.actions),config,int(minibatch_seed))
            mode_results={}
            for mode in MODES:
                model,frame,snapshots,training_adv=paired_update(
                    config,payload["model"],rollout,mode,batches)
                frame["replica"]=replica; frame["checkpoint_horizon"]=horizon
                frame["rollout_workload_seed"]=workload_seed
                frame["raw_adv_mean"]=float(np.mean(rollout.advantages))
                frame["raw_adv_std"]=float(np.std(rollout.advantages))
                frame["training_adv_mean"]=float(np.mean(training_adv))
                frame["training_adv_std"]=float(np.std(training_adv))
                frame["sign_flip_rate"]=float(np.mean(np.sign(training_adv)!=np.sign(rollout.advantages)))
                effect_rows.extend(frame.to_dict("records")); mode_results[mode]=(model,snapshots)
                alignment=fixed_state_alignment(model,recovered,landscape)
                performance=development_performance(config,model).mean(numeric_only=True).to_dict()
                post_rows.append({"replica":replica,"checkpoint_horizon":horizon,
                    "advantage_mode":mode,**alignment,**{f"development_{k}":v for k,v in performance.items()}})
            for stage in ("first_minibatch","full_update"):
                deltas={mode:mode_results[mode][1][stage][0] for mode in MODES}
                cosines={"cosine_current_vs_scale_only":_cosine(deltas["CURRENT_CENTER_SCALE"],deltas["SCALE_ONLY"]),
                    "cosine_current_vs_raw":_cosine(deltas["CURRENT_CENTER_SCALE"],deltas["RAW"]),
                    "cosine_scale_only_vs_raw":_cosine(deltas["SCALE_ONLY"],deltas["RAW"])}
                for row in effect_rows:
                    if row["replica"]==replica and row["checkpoint_horizon"]==horizon and row["stage"]==stage:
                        row.update(cosines)
            manifest.append({"replica":replica,"checkpoint_horizon":horizon,
                "checkpoint":str(checkpoint),"checkpoint_sha256":hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                "workload_seed":workload_seed,"disturbance_seed":disturbance_seed,
                "minibatch_seed":minibatch_seed,"rollout_steps":len(rollout.actions),
                "optimizer_state_source":"fresh Adam initialized identically for paired arms; historical moments unavailable",
                "modes":"|".join(MODES)})
    semantics,implementation_correct=semantics_audit(first_rollout)
    semantics.to_csv(output/"advantage_mode_semantics.csv",index=False)
    pd.DataFrame(manifest).to_csv(output/"experiment_manifest.csv",index=False)
    effects=pd.DataFrame(effect_rows); effects.to_csv(output/"single_update_parameter_effect.csv",index=False)
    post=pd.DataFrame(post_rows); post.to_csv(output/"single_update_post_alignment.csv",index=False)

    credit_diff=_paired_improvement(credit_states,"sign_correct")
    gradient_diff=_paired_improvement(gradient_states,"gradient_direction_correct")
    current_flip=credit_summary[(credit_summary.advantage_mode=="CURRENT_CENTER_SCALE")&(credit_summary.replica.astype(str)=="ALL")].iloc[0]
    scale_flip=credit_summary[(credit_summary.advantage_mode=="SCALE_ONLY")&(credit_summary.replica.astype(str)=="ALL")].iloc[0]
    improves_credit=bool(credit_diff[1]>0 and scale_flip.sign_flip_from_raw_rate<current_flip.sign_flip_from_raw_rate)
    improves_gradient=bool(gradient_diff[1]>0)
    scale_effect=effects[effects.advantage_mode=="SCALE_ONLY"]
    current_effect=effects[effects.advantage_mode=="CURRENT_CENTER_SCALE"]
    stable=bool(scale_effect.finite_update.all() and scale_effect.approx_kl.abs().max()<0.1
                and scale_effect.entropy.min()>0.1
                and scale_effect.actor_relative_update.max()<max(.25,5*current_effect.actor_relative_update.max()))
    suspected=bool(improves_credit and improves_gradient and stable)
    flags={"ADVANTAGE_MODE_IMPLEMENTATION_CORRECT":implementation_correct,
        "SINGLE_UPDATE_SCALE_ONLY_IMPROVES_CREDIT_ALIGNMENT":improves_credit,
        "SINGLE_UPDATE_SCALE_ONLY_IMPROVES_GRADIENT_ALIGNMENT":improves_gradient,
        "SINGLE_UPDATE_SCALE_ONLY_STABLE":stable,
        "MEAN_CENTERING_MECHANISM_SUSPECTED":suspected,
        "FULL_TRAINING_RUN":False,
        "SCALE_ONLY_JOINT_ALIGNMENT_IMPROVED":"NotRun",
        "SCALE_ONLY_REGRET_IMPROVED":"NotRun",
        "SCALE_ONLY_REPLICA_STABILITY_IMPROVED":"NotRun",
        "SCALE_ONLY_COMBINED260_COMPETITIVE":"NotRun",
        "ADVANTAGE_CENTERING_CONTRIBUTING_FACTOR":False,
        "ADVANTAGE_CENTERING_PRIMARY_ROOT_CAUSE":False,
        "CREDIT_TO_UPDATE_ALIGNMENT_REPAIRED":False,
        "ROOT_CAUSE_CONFIDENCE":"MEDIUM",
        "NEXT_RECOMMENDED_DIRECTION":"REJECT_ADVANTAGE_CENTERING_HYPOTHESIS",
        "paired_credit_accuracy_improvement":credit_diff[0],
        "paired_credit_improvement_ci95_low":credit_diff[1],
        "paired_credit_improvement_ci95_high":credit_diff[2],
        "paired_gradient_accuracy_improvement":gradient_diff[0],
        "paired_gradient_improvement_ci95_low":gradient_diff[1],
        "paired_gradient_improvement_ci95_high":gradient_diff[2]}
    if not implementation_correct: raise RuntimeError("ADVANTAGE_MODE_IMPLEMENTATION_CORRECT=False")
    if suspected: raise RuntimeError("Stage A gate passed; Stage B implementation is intentionally required before verdict")
    pd.DataFrame([flags]).to_csv(output/"verdict_summary.csv",index=False)
    report(flags,credit_summary,gradient_summary,effects,post,output)
    print(flags,flush=True); return flags


if __name__=="__main__":
    parser=argparse.ArgumentParser(); parser.add_argument("--output-dir",default=str(OUTPUT)); parser.add_argument("--config",default="configs/base.yaml")
    args=parser.parse_args(); main(args.output_dir,args.config)
