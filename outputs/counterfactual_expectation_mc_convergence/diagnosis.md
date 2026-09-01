# Counterfactual Expectation Monte Carlo Convergence Audit

## Final verdict

- `STATE_SET_MATCH_EXACT = True`
- `LEGACY_K8_MATCH_EXACT = True`
- `INITIAL_STATE_MATCH_EXACT = True`
- `WITHIN_REALIZATION_CRN_MATCH = True`
- `BETWEEN_REALIZATION_VARIATION = True`
- `FINAL_K = 32`
- `TOTAL_BRANCH_RUNS = 25920`
- `MEAN_PATHWISE_PAIRWISE_FLIP_RATE = 0.4853171047391477`
- `MEAN_PATHWISE_TOP1_STABILITY = 0.22881944444444444`
- `NEAR_TIE_STATE_RATE = 0.9888888888888889`
- `CLEAR_BEST_STATE_COUNT = 1`
- `K8_TO_K32_PAIRWISE = 0.7046296296296296`
- `K12_TO_K32_PAIRWISE = 0.7456790123456789`
- `K16_TO_K32_PAIRWISE = 0.7814814814814816`
- `K24_TO_K32_PAIRWISE = 0.8503086419753085`
- `K24_TO_K32_SPEARMAN = 0.8248148148148147`
- `K24_TO_K32_TOP1 = 0.6222222222222222`
- `K24_TO_K32_CLEAR_TOP1 = 1.0`
- `K24_TO_K32_ADVANTAGE_SIGN_AGREEMENT = 0.8444444444444443`
- `MEAN_J_SE_K8 = 29.451036376961014`
- `MEAN_J_SE_K16 = 21.46384206984398`
- `MEAN_J_SE_K24 = 17.841245946320562`
- `MEAN_J_SE_K32 = 15.586349350597997`
- `SIGNAL_TO_FUTURE_NOISE_RATIO = 0.00826920683934998`
- `SIGNAL_TO_MEAN_ESTIMATION_NOISE_RATIO_K32 = 0.26461461885913695`
- `REPLICA_CONVERGENCE = False`
- `REGIME_CONVERGENCE = False`
- `EXPECTED_TARGET_CONVERGED = False`
- `PRIMARY_CLASSIFICATION = MONTE_CARLO_TARGET_STILL_UNCONVERGED`
- `ROOT_CAUSE_CONFIDENCE = HIGH`
- `NEXT_RECOMMENDED_DIRECTION = INCREASE_FUTURE_REALIZATIONS_TO_64_ONLY`

## Interpretation

The original omega1-omega8 rows were reused byte-source-first from the previous pathwise CSV and were not regenerated. Only omega9-omega32 were added. All K estimates are nested prefixes of the same realization sequence. K=32 is the highest-budget Monte Carlo reference under this audit, not mathematical ground truth.

From K24 to K32, pooled pairwise=0.8503, Spearman=0.8248, Top1=0.6222, and advantage-sign agreement=0.8444. The clear-best Top1 rate is 1.0000, but its denominator is only 1 state(s); near-tie states account for 98.89%. The convergence decision combines these with value-change shrinkage, replica consistency, and trade-off/high-coupling regimes rather than treating K32 as an oracle.

## Relation to Final Joint Scheduling Goal

No Network, Compute, or future-workload predictor was added. The simulator samples multiple possible futures from the same current Network + Compute + Queue + Batch + SLO state to estimate the expected long-term joint system value of each Task-to-Node action. The future Global PPO Actor is not expected to predict a particular future trace; the intended credit target is Expected Counterfactual Node Value under future stochasticity.

The single next direction is `INCREASE_FUTURE_REALIZATIONS_TO_64_ONLY`. No estimator/PPO training, optimizer step, observation/privileged-feature/Reward/GAE/Actor/Critic/simulator/process/workload/Queue/Batch/topology change, P99 repair, MSL, or benchmark was performed.
