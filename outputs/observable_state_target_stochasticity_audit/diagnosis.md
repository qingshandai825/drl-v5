# Observable State Sufficiency and Counterfactual Target Stochasticity Audit

## Final verdict

- `INITIAL_STATE_MATCH_EXACT = True`
- `WITHIN_REALIZATION_CRN_MATCH = True`
- `BETWEEN_REALIZATION_VARIATION = True`
- `SELECTED_STATE_COUNT = 90`
- `FUTURE_REALIZATIONS_PER_STATE = 8`
- `TOTAL_BRANCH_RUNS = 6480`
- `PRIVILEGED_FEATURE_LEAKAGE = False`
- `EXPECTED_TARGET_CONVERGED = False`
- `MEAN_PAIRWISE_FLIP_RATE = 0.4822200176366843`
- `MEAN_TOP1_STABILITY = 0.32083333333333336`
- `MEAN_SIGNAL_TO_FUTURE_NOISE_RATIO = 0.033114303025338424`
- `SINGLE_TRACE_TARGET_NOISE_MATERIAL = Inconclusive`
- `OBS_EXPECTED_TEST_PAIRWISE = 0.455731922398589`
- `OBS_EXPECTED_PAIRWISE_CI95 = [0.38831569664903, 0.5251763668430336]`
- `OBS_EXPECTED_SPEARMAN = -0.0950335823532159`
- `OBS_EXPECTED_TOP1 = 0.2222222222222222`
- `OBS_EXPECTED_SIGN_ACCURACY = 0.462962962962963`
- `OBS_EXPECTED_NORMALIZED_REGRET = 0.4874380063665195`
- `PRIV_EXPECTED_TEST_PAIRWISE = 0.4247354497354497`
- `PRIV_EXPECTED_PAIRWISE_CI95 = [0.3540917107583775, 0.5000385802469134]`
- `PRIV_EXPECTED_SPEARMAN = -0.1677440025275628`
- `PRIV_EXPECTED_TOP1 = 0.2222222222222222`
- `PRIV_EXPECTED_SIGN_ACCURACY = 0.462962962962963`
- `PRIV_EXPECTED_NORMALIZED_REGRET = 0.5009284571692276`
- `PRIV_MINUS_OBS_PAIRWISE = -0.0309964726631393`
- `PRIV_MINUS_OBS_PAIRWISE_CI95 = [-0.0622574955908289, 0.001410934744268]`
- `OBSERVABLE_STATE_INSUFFICIENT = Inconclusive`
- `PRIMARY_CLASSIFICATION = COUNTERFACTUAL_EXPECTATION_NOT_CONVERGED`
- `ROOT_CAUSE_CONFIDENCE = MEDIUM`
- `NEXT_RECOMMENDED_DIRECTION = INCREASE_FUTURE_REALIZATIONS_ONLY`

## Evidence interpretation

The repeated-future design used K=8, the minimum permitted resource-aware setting. Within every omega all nine forced actions share the same workload, Network, Compute and future-policy streams. Prefix replay and target RNG digests are exact. When a disturbance is already active, the frozen step process has a deterministic recovery conditional on its current affected identities; therefore Network/Compute suffixes can legitimately coincide across conditional realizations, while workload and policy suffixes remain independent and the complete omega digest is unique.

Mean action-signal/future-noise variance ratio was 0.033114; mean pairwise ranking flip rate was 0.4822, and mean modal top1 stability was 0.3208. Convergence and estimator gates were interpreted jointly with held-out CIs, replica/regime direction, and the pre-registered engineering thresholds—not by a 0.599/0.601 discontinuity. The OBS expected-target pairwise result is also below the previous single-path 0.5044 result, so criterion 4 for declaring material single-trace target noise is not met at K=8; because the expected target itself is not converged, this sub-verdict remains Inconclusive rather than being treated as evidence against future noise.

Privileged inputs contain only live Task/ComputeNode fields already present at the routing decision. They exclude the SimPy future event queue, future arrivals/disturbances/RNG draws, future outcomes, J, and A_expected.

## Relation to Final Joint Scheduling Goal

This audit does not add a Network predictor or future-workload predictor. It tests whether the currently observable Network + Compute + Queue + Batch + SLO state is sufficient to estimate the expected long-term joint value of the current Task-to-Node action. If future stochasticity dominates, the prospective target is Expected Counterfactual Action Value—not a prediction of the future trajectory. If state aliasing dominates, only decision-time observable/computable Markov-relevant features are eligible for a later minimal extension.

The single next direction is `INCREASE_FUTURE_REALIZATIONS_ONLY`. No PPO training/update, estimator-to-PPO integration, Reward/SLO/observation/simulator/Network/Compute/Queue/Batch/workload/topology change, architecture search, P99 repair, MSL, or formal benchmark was performed.
