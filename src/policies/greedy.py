from .base import Policy


class GreedyPolicy(Policy):
    name = "greedy"

    def select_node(self, task, simulator) -> int:
        valid = [i for i, allowed in enumerate(simulator.valid_node_mask(task)) if allowed]
        return min(valid, key=lambda i: (simulator.estimated_cost(task, i), simulator.nodes[i].node_id))

