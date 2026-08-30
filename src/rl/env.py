from __future__ import annotations

import gymnasium as gym
import numpy as np

from src.core.simulator import Simulator
from .state_encoder import StateEncoder


class SchedulingEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, config: dict, workload, network_trace=None, compute_trace=None):
        super().__init__()
        self.config = config
        self.workload = [r for r in workload if r.arrival_time <=
                         config["experiment"]["warmup_s"] + config["experiment"]["measurement_s"]]
        self.network_trace = network_trace
        self.compute_trace = compute_trace
        self.encoder = StateEncoder(config)
        node_count = sum(len(c["nodes"]) for c in config["topology"]["centers"])
        self.action_space = gym.spaces.Discrete(node_count)
        probe = Simulator(config, self.workload)
        dummy = {"task_type": next(iter(config["workload"]["task_mix"])), "normalized_slo": 1.0,
                 "center_network_delays": [0.0] * len(probe.centers),
                 "nodes": [{"gpu_type": n.gpu_type, "slowdown_factor": 1.0, "queue_depth": 0,
                            "committed_backlog": 0.0, "in_flight_count": 0,
                            "busy": False} for n in probe.nodes]}
        size = len(self.encoder.encode(dummy))
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(size,), dtype=np.float32)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.sim = Simulator(self.config, self.workload, None, self.network_trace, self.compute_trace)
        self.sim.start()
        self.index = 0
        self.current_task = self.sim.env.run(until=self.sim.arrival_store.get())
        self.prev_cost, self.prev_misses = self.sim.reward_totals()
        obs = self.sim.observe(self.current_task)
        return self.encoder.encode(obs), {"action_mask": obs["action_mask"]}

    def step(self, action):
        decision_time = float(self.sim.env.now)
        mask = self.sim.valid_node_mask(self.current_task)
        if not 0 <= int(action) < len(mask) or not mask[int(action)]:
            raise ValueError("Action is masked/invalid")
        self.sim.dispatch(self.current_task, int(action))
        self.index += 1
        terminated = self.index >= len(self.workload)
        if terminated:
            self.sim.env.run(until=self.sim.done_event)
            obs = np.zeros(self.observation_space.shape, dtype=np.float32)
            info = {"action_mask": np.ones(self.action_space.n, dtype=bool)}
        else:
            self.current_task = self.sim.env.run(until=self.sim.arrival_store.get())
            raw = self.sim.observe(self.current_task)
            obs, info = self.encoder.encode(raw), {"action_mask": raw["action_mask"]}
        cost, misses = self.sim.reward_totals()
        alpha = float(self.config["reward"]["alpha"])
        beta = float(self.config["reward"]["beta"])
        reward = -alpha * (cost - self.prev_cost) - beta * (misses - self.prev_misses)
        self.prev_cost, self.prev_misses = cost, misses
        info["delta_t"] = float(self.sim.env.now - decision_time)
        return obs, float(reward), terminated, False, info
