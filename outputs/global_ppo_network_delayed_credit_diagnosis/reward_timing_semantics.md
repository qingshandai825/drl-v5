# Reward and decision timing semantics

The code path is:

`TASK_ARRIVAL_k -> encode current state -> sample global Node -> dispatch -> snapshot Center delay -> network transit -> run until TASK_ARRIVAL_{k+1} -> reward_totals() -> r_k`.

The frozen reward is `r_k = -alpha * delta_holding_cost - beta * delta_deadline_misses`.

- `Simulator.dispatch` snapshots `current_network_delay(env.now)` and starts `_network_delivery`.
- `_network_delivery` waits that snapshot before setting `node_arrival_time` and appending the task to the Node queue.
- `_deadline` wakes at `arrival_time + SLO` and increments the miss counter once only if unfinished.
- `_advance_holding_cost` integrates `unfinished_measurement * elapsed_time`; completion reduces the unfinished count.
- A positive global holding increment does not establish a marginal consequence of the current routing action. Until alternative routes could cause different completion times, the current task contributes the same unfinished-task area in both branches.
- Training truncation bootstraps `V(s_T)`; it is not treated as a terminal state and Drain cost is not attached to the final action.

This document describes the existing implementation; the diagnosis does not alter it.
