from .base import Policy


class LeastQueuePolicy(Policy):
    name = "least_queue"

    def select_node(self, task, simulator) -> int:
        valid = [i for i, allowed in enumerate(simulator.valid_node_mask(task)) if allowed]
        return min(valid, key=lambda i: (simulator.nodes[i].queue_depth,
                                         simulator.estimated_backlog(i), simulator.nodes[i].node_id))

