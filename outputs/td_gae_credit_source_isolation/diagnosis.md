# TD-vs-GAE Credit Source Isolation

## Frozen diagnosis verdict

- `STATE_MATCH_EXACT = True`
- `TD_FORMULA_RECONSTRUCTED_EXACTLY = True`
- `ONE_STEP_TD_DIRECTION_ALIGNED = Inconclusive`
- `RAW_GAE_DIRECTION_ALIGNED = Inconclusive`
- `ONE_STEP_TD_BETTER_THAN_GAE = Inconclusive`
- `CORRECT_TO_WRONG_TRANSITION_MATERIAL = Inconclusive`
- `FUTURE_TD_OVERRIDE_MATERIAL = True`
- `INTERVENING_ACTIONS_INCREASE_IN_CORRECT_TO_WRONG = Inconclusive`
- `NETWORK_GAE_DEGRADATION_STRONGER_THAN_COMPUTE = Inconclusive`
- `CRITIC_ORACLE_PROXY_QUALITY = STRONG`
- `CREDIT_MISALIGNMENT_PRIMARY_SOURCE = INCONCLUSIVE`
- `ROOT_CAUSE_CONFIDENCE = MEDIUM`
- `NEXT_RECOMMENDED_DIRECTION = EXPAND_TD_GAE_ALIGNMENT_SAMPLE_ONLY`
- `GAE_TEMPORAL_RECONSTRUCTION_MAX_ERROR = 7.585725825265399e-06`

## Primary Combined-260 evidence

The exact prior 150 states were replayed without substitution. One-step TD sign accuracy was 0.4600 (95% CI [0.3800, 0.5400]); raw GAE sign accuracy was 0.4667 (95% CI [0.3867, 0.5467]).

TD→GAE transitions: stays correct=0.2600, correct-to-wrong=0.2000, wrong-to-correct=0.2067, stays wrong=0.3333.

For all states, the mean absolute fraction attributable to `GAE−TD` was 0.8977. This quantity is descriptive: future TD terms can cancel, so it is not treated as a causal share.

## Physical timing and intervening decisions

Future TD contributions were reconstructed with the exact per-decision CT-GAE products and binned by physical dispatch-time lag. The transition comparison reports bootstrap intervals for node arrival, compute start and completion lags/counts. Association is not interpreted as causation.

## Network and Compute controls

- network: TD accuracy=0.4000; GAE accuracy=0.5333; TD−GAE=-0.1333.
- compute: TD accuracy=0.4667; GAE accuracy=0.5667; TD−GAE=-0.1000.

## Critic proxy

- V(s) versus `-E_pi[J_branch]` pearson: 0.5729, CI [0.4772, 0.6596].
- V(s) versus `-E_pi[J_branch]` spearman: 0.5851, CI [0.4594, 0.6904].

This is only a finite-horizon branch-objective proxy, not an exact V^pi target; weak correlation cannot by itself prove Critic fitting failure.

## Answer

The primary source classification is **INCONCLUSIVE**. The single permitted next direction is **EXPAND_TD_GAE_ALIGNMENT_SAMPLE_ONLY**.

No PPO training, optimizer step, Reward/State/GAE/PPO/model/simulator/Batch/workload change, tail repair, formal test, MSL, or higher-rate run was performed.
