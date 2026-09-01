# Action Consequence Visibility and Credit Emergence Audit

## Final verdict

- `STATE_MATCH_EXACT = True`
- `ACTION_SCORE_SIGN_SEMANTICS_CORRECT = True`
- `NEXT_DECISION_ACTION_CONSEQUENCE_VISIBLE = True`
- `ACTION_CONSEQUENCE_VISIBILITY_INCREASES_WITH_TIME = False`
- `CREDIT_EMERGENCE_OBSERVED = True`
- `CREDIT_EMERGENCE_TIME_MS = 180`
- `CREDIT_EMERGENCE_DECISION_COUNT = 64`
- `NODE_ARRIVAL_CREDIT_ALIGNED = Inconclusive`
- `COMPUTE_START_CREDIT_ALIGNED = Inconclusive`
- `FINISH_CREDIT_ALIGNED = Inconclusive`
- `DEADLINE_CREDIT_ALIGNED = Inconclusive`
- `VISIBLE_STATE_CRITIC_ALIGNMENT = True`
- `LONGER_HORIZON_RETURN_BETTER_THAN_ONE_STEP = True`
- `LONGER_HORIZON_RETURN_OBJECTIVE_ALIGNED = True`
- `RAW_GAE_WORSE_THAN_BEST_DIAGNOSTIC_HORIZON = True`
- `NETWORK_CREDIT_EMERGES_LATER_THAN_COMPUTE = False`
- `ROLLOUT_BOUNDARY_CENSORING_MATERIAL = False`
- `PRIMARY_ROOT_CAUSE = GAE_FAILS_DESPITE_ALIGNED_LONGER_HORIZON`
- `SECONDARY_ROOT_CAUSE = DELAYED_RETURN_RECOVERS_ACTION_VALUE`
- `ROOT_CAUSE_CONFIDENCE = HIGH`
- `NEXT_RECOMMENDED_DIRECTION = DESIGN_MINIMAL_FUTURE_TD_CONTAMINATION_CONTROL`
- `REWARD_ONLY_CREDIT_EMERGENCE_OBSERVED = True`
- `REWARD_ONLY_CREDIT_EMERGENCE_TIME_MS = 180`
- `REWARD_ONLY_CREDIT_EMERGENCE_DECISION_COUNT = 64`
- `DEADLINE_REWARD_ONLY_ALIGNED = True`

## Credit emergence curves

Each entry is pairwise concordance / sign accuracy / Spearman rho. The bootstrapped target is the pre-registered primary diagnostic; reward-only is the required decomposition used to separate reward emergence from Critic recognition.

### Physical horizons

- 5MS: bootstrapped_return=0.4830/0.4800/-0.0402; reward_only=0.5000/0.3993/0.0000.
- 10MS: bootstrapped_return=0.4846/0.4933/-0.0363; reward_only=0.5000/0.4874/0.0000.
- 20MS: bootstrapped_return=0.4961/0.4956/-0.0168; reward_only=0.5000/0.4970/0.0000.
- 50MS: bootstrapped_return=0.5207/0.5370/0.0372; reward_only=0.5046/0.5022/0.0158.
- 100MS: bootstrapped_return=0.5359/0.5267/0.0727; reward_only=0.5386/0.5378/0.0871.
- 180MS: bootstrapped_return=0.5813/0.5630/0.1698; reward_only=0.5763/0.5504/0.1657.

### Decision horizons

- 1: bootstrapped_return=0.4732/0.4696/-0.0756; reward_only=0.5000/0.4970/0.0000.
- 2: bootstrapped_return=0.4816/0.5000/-0.0436; reward_only=0.5000/0.4970/0.0000.
- 4: bootstrapped_return=0.4840/0.4881/-0.0411; reward_only=0.5011/0.4985/0.0055.
- 8: bootstrapped_return=0.5039/0.5067/0.0158; reward_only=0.5022/0.4993/0.0061.
- 16: bootstrapped_return=0.5100/0.5207/0.0107; reward_only=0.5283/0.5200/0.0830.
- 32: bootstrapped_return=0.5561/0.5430/0.1095; reward_only=0.5630/0.5267/0.1382.
- 64: bootstrapped_return=0.6108/0.5889/0.2327; reward_only=0.5923/0.5793/0.1952.

## Visibility, Critic, and lifecycle interpretation

The action consequence was observable at the next decision in 100.00% of states. This is dominated by immediate committed-backlog/queue/Batch-state differences and is visibility, not proof of feature usefulness.

Visible-only frozen-Critic pairwise concordance was 0.4732 at the next decision (CI lower 0.4504) and 0.5437 at 180ms (CI lower 0.5149). The Critic therefore does not recognize the immediate visible branch ranking, but recognition emerges later.

Reward-only alignment is already reliable by 180ms and 64 decisions. At Deadline, reward-only is aligned while the Critic-bootstrapped lifecycle target remains inconclusive, showing that a bootstrap can dilute an event-level reward signal. This does not change the pre-registered fixed-horizon emergence point.

Only 2.0% of 180ms states and 2.67% of 64-step states cross the formal rollout boundary, so the emergence result is not boundary-dominated.

## Root-cause answer

The primary classification is **GAE_FAILS_DESPITE_ALIGNED_LONGER_HORIZON**, secondary **DELAYED_RETURN_RECOVERS_ACTION_VALUE**, with **HIGH** confidence. The only next direction is **DESIGN_MINIMAL_FUTURE_TD_CONTAMINATION_CONTROL**.

The result rejects `ACTION_CONSEQUENCE_NOT_VISIBLE_AT_NEXT_DECISION`: consequence is visible immediately. It also does not support a permanently incapable Critic, because frozen-Critic ranking becomes aligned by 180ms. Instead, reliable action-discriminative reward/return ranking emerges only over a substantially longer window while the existing raw GAE chosen-action credit remains unreliable.

## Relation to Joint Scheduling Goal

This diagnosis is not a redefinition of the project as PPO credit-assignment theory. It identifies the smallest training-signal obstacle preventing stable joint Task→Node selection from exploiting Network, Compute, Queue/Load, Batch and SLO consequences together. With a high-confidence cause established, the next phase should be the specified Minimal Credit Fix, not another open-ended PPO internals audit.

No training, optimizer step, Reward/SLO/Actor/Critic/observation/normalization/CT-GAE/simulator/network/compute/Batch/workload/topology/local-scheduler change, P99 repair, higher-rate run, formal benchmark or MSL was performed.
