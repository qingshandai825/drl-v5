from copy import deepcopy
from pathlib import Path

import numpy as np
import torch

from src.config import load_config
from src.policies.local_batch_ppo import (
    LocalBatchActorCritic, LocalBatchPPOController, LocalObservationEncoder)
from src.rl.local_batch_ppo_trainer import LocalBatchPPOTrainer


def config():
    root = Path(__file__).parents[1]
    cfg = deepcopy(load_config(root / "configs/base.yaml"))
    cfg["batch"]["enabled"] = True
    return cfg


def test_local_actor_masks_invalid_actions_before_sampling():
    model = LocalBatchActorCritic(24, 31, [16])
    for parameter in model.parameters():
        torch.nn.init.constant_(parameter, 0.0)
    distribution = model.distribution(
        torch.zeros((1, 24)), torch.tensor([[True, False, False]]))
    assert distribution.probs.tolist() == [[1.0, 0.0, 0.0]]


def test_encoder_uses_local_physical_state_and_small_critic_context():
    cfg = config(); encoder = LocalObservationEncoder(cfg)
    observation = {
        "waiting_resnet_count": 4, "waiting_bert_count": 1,
        "oldest_resnet_wait": .02, "oldest_bert_wait": .01,
        "minimum_resnet_slack": .08, "minimum_bert_slack": .12,
        "fifo_head_type": "resnet", "fifo_head_wait": .02,
        "fifo_head_slack": .08, "resnet_batch_available": True,
        "bert_batch_available": False, "gpu_type": "A100",
        "slowdown_factor": 1.0, "current_time": 1.0}
    class Stub:
        nodes = []
        unfinished_measurement = deadline_misses = 0
        tasks = []
        def base_service_time(self, task_type, gpu, batch_size=1):
            return .04 if batch_size == 1 else .10
        def committed_backlog(self, index):
            return 0.0
    actor = encoder.encode_actor(observation, Stub(), 0, 8.0)
    critic = encoder.encode_critic(actor, Stub(), "combined", 280)
    assert actor.shape == (24,)
    assert critic.shape == (31,)
    assert np.isfinite(actor).all() and np.isfinite(critic).all()


def test_short_rollout_is_truncated_and_uses_real_event_time():
    trainer = LocalBatchPPOTrainer(config())
    rollout = trainer.collect("static", 260, 11, 12, 13)
    assert len(rollout.actions) > 0
    assert np.all(rollout.delta_ts >= 0.0)
    assert np.any(rollout.delta_ts > 0.0)
    assert np.isfinite(rollout.next_value)
    assert [row["event_sequence"] for row in rollout.action_rows] == list(
        range(len(rollout.action_rows)))
