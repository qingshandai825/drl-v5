# Local Batch-Reorder PPO Training Diagnosis

## Verdict

- `LOCAL_PPO_LEARNS_REORDER = True`
- `LOCAL_PPO_SAFE = False`
- `LOCAL_PPO_BEATS_FIFO = True`
- `LOCAL_PPO_COMPETITIVE_WITH_SAFE_HEURISTIC = True`
- `READY_FOR_JOINT_ROUTING_QUEUE_RL = False`

Global routing is frozen to `BatchAwareGreedyFIFO`; only the three-action local controller
is learned. Reward remains Holding Cost + Deadline Miss with continuous-time GAE.

Seed split is strict and disjoint: train `61001-61024`, validation `[62001, 62002, 62003]`,
development-test `63001-63010`. Checkpoint selection uses mean validation episodic return only.

## PPO minus FIFO (paired mean ± 95% CI)

| scenario | arrival_rate_tasks_per_second | metric | mean_paired_difference | ci95_paired_difference |
| --- | --- | --- | --- | --- |
| static | 260 | slo_goodput | 1.280000 | 1.194108 |
| static | 260 | violation_rate | -0.004853 | 0.004488 |
| static | 260 | p99_e2e | -0.002185 | 0.002392 |
| static | 260 | mean_queue_length | -0.017898 | 0.014914 |
| static | 260 | starvation_count | -8.100000 | 6.330458 |
| static | 280 | slo_goodput | 5.730000 | 3.125018 |
| static | 280 | violation_rate | -0.020399 | 0.011179 |
| static | 280 | p99_e2e | -0.004958 | 0.002145 |
| static | 280 | mean_queue_length | -0.052764 | 0.022254 |
| static | 280 | starvation_count | -36.000000 | 20.917216 |
| static | 300 | slo_goodput | 15.745000 | 4.271011 |
| static | 300 | violation_rate | -0.052159 | 0.013751 |
| static | 300 | p99_e2e | -0.008885 | 0.003122 |
| static | 300 | mean_queue_length | -0.164455 | 0.042475 |
| static | 300 | starvation_count | -158.400000 | 53.258453 |
| static | 320 | slo_goodput | 34.735000 | 5.078962 |
| static | 320 | violation_rate | -0.108229 | 0.015341 |
| static | 320 | p99_e2e | -0.017047 | 0.003364 |
| static | 320 | mean_queue_length | -0.401421 | 0.045408 |
| static | 320 | starvation_count | -450.500000 | 61.090986 |
| combined | 260 | slo_goodput | 5.015000 | 2.935668 |
| combined | 260 | violation_rate | -0.019240 | 0.011272 |
| combined | 260 | p99_e2e | -0.007288 | 0.003178 |
| combined | 260 | mean_queue_length | -0.058067 | 0.029686 |
| combined | 260 | starvation_count | -54.000000 | 27.934657 |
| combined | 280 | slo_goodput | 17.425000 | 4.525044 |
| combined | 280 | violation_rate | -0.062020 | 0.016233 |
| combined | 280 | p99_e2e | -0.023906 | 0.008968 |
| combined | 280 | mean_queue_length | -0.197094 | 0.053239 |
| combined | 280 | starvation_count | -227.200000 | 69.375212 |
| combined | 300 | slo_goodput | 34.180000 | 8.965361 |
| combined | 300 | violation_rate | -0.113377 | 0.029020 |
| combined | 300 | p99_e2e | -0.052194 | 0.015350 |
| combined | 300 | mean_queue_length | -0.466919 | 0.121850 |
| combined | 300 | starvation_count | -634.500000 | 185.252522 |
| combined | 320 | slo_goodput | 78.480000 | 16.675680 |
| combined | 320 | violation_rate | -0.244602 | 0.051871 |
| combined | 320 | p99_e2e | -0.209656 | 0.120634 |
| combined | 320 | mean_queue_length | -2.321324 | 1.648370 |
| combined | 320 | starvation_count | -1864.700000 | 495.672288 |

## PPO minus Safe Heuristic

| scenario | arrival_rate_tasks_per_second | metric | mean_paired_difference | ci95_paired_difference |
| --- | --- | --- | --- | --- |
| static | 260 | slo_goodput | 0.055000 | 0.788182 |
| static | 260 | violation_rate | -0.000202 | 0.003054 |
| static | 260 | p99_e2e | -0.000278 | 0.001131 |
| static | 260 | mean_queue_length | -0.003210 | 0.010120 |
| static | 260 | starvation_count | -1.300000 | 3.016942 |
| static | 280 | slo_goodput | 1.890000 | 2.847825 |
| static | 280 | violation_rate | -0.006728 | 0.010097 |
| static | 280 | p99_e2e | -0.001678 | 0.002385 |
| static | 280 | mean_queue_length | -0.013311 | 0.021735 |
| static | 280 | starvation_count | -10.100000 | 11.900069 |
| static | 300 | slo_goodput | 1.585000 | 2.203374 |
| static | 300 | violation_rate | -0.005251 | 0.007309 |
| static | 300 | p99_e2e | -0.001426 | 0.002968 |
| static | 300 | mean_queue_length | -0.025639 | 0.021443 |
| static | 300 | starvation_count | -15.600000 | 28.433299 |
| static | 320 | slo_goodput | 7.005000 | 3.491657 |
| static | 320 | violation_rate | -0.021803 | 0.010710 |
| static | 320 | p99_e2e | -0.006084 | 0.003524 |
| static | 320 | mean_queue_length | -0.098045 | 0.033154 |
| static | 320 | starvation_count | -112.500000 | 47.896808 |
| combined | 260 | slo_goodput | 3.665000 | 2.734747 |
| combined | 260 | violation_rate | -0.014083 | 0.010539 |
| combined | 260 | p99_e2e | -0.006872 | 0.003766 |
| combined | 260 | mean_queue_length | -0.039244 | 0.025037 |
| combined | 260 | starvation_count | -39.100000 | 26.987407 |
| combined | 280 | slo_goodput | 7.440000 | 4.350711 |
| combined | 280 | violation_rate | -0.026508 | 0.015604 |
| combined | 280 | p99_e2e | -0.011437 | 0.006594 |
| combined | 280 | mean_queue_length | -0.073698 | 0.041976 |
| combined | 280 | starvation_count | -100.300000 | 50.907063 |
| combined | 300 | slo_goodput | 11.685000 | 5.735707 |
| combined | 300 | violation_rate | -0.038838 | 0.019014 |
| combined | 300 | p99_e2e | -0.024620 | 0.007300 |
| combined | 300 | mean_queue_length | -0.156312 | 0.061913 |
| combined | 300 | starvation_count | -252.400000 | 90.779972 |
| combined | 320 | slo_goodput | 41.800000 | 21.182583 |
| combined | 320 | violation_rate | -0.130510 | 0.066667 |
| combined | 320 | p99_e2e | -0.122007 | 0.136052 |
| combined | 320 | mean_queue_length | -1.340744 | 1.701735 |
| combined | 320 | starvation_count | -959.200000 | 657.992589 |

## Learned action and sensitivity diagnosis

| test | gpu_type | minimum_bypassed_slack | fifo_probability | resnet_probability | bert_probability | raw_fifo_probability | raw_resnet_probability | raw_bert_probability | executed_action | invalid_action_probability_before_mask |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_no_opportunity | A100 | 0.120000 | 1.000000 | 0.000000 | 0.000000 | 0.021343 | 0.704178 | 0.274479 | 0 | 0.978657 |
| B_safe_resnet | A100 | 0.180000 | 0.014178 | 0.985822 | 0.000000 | 0.010946 | 0.761079 | 0.227975 | 1 | 0.227975 |
| C_resnet_bypass_risk_0.18 | A100 | 0.180000 | 0.014178 | 0.985822 | 0.000000 | 0.010946 | 0.761079 | 0.227975 | 1 | 0.227975 |
| C_resnet_bypass_risk_0.10 | A100 | 0.100000 | 0.018474 | 0.981526 | 0.000000 | 0.014044 | 0.746125 | 0.239831 | 1 | 0.239831 |
| C_resnet_bypass_risk_0.06 | A100 | 0.060000 | 0.020866 | 0.979134 | 0.000000 | 0.015739 | 0.738549 | 0.245713 | 1 | 0.245713 |
| C_resnet_bypass_risk_0.03 | A100 | 0.030000 | 0.022856 | 0.977144 | 0.000000 | 0.017138 | 0.732713 | 0.250148 | 1 | 0.250148 |
| C_resnet_bypass_risk_0.01 | A100 | 0.010000 | 0.024217 | 0.975783 | 0.000000 | 0.018090 | 0.728909 | 0.253000 | 1 | 0.253000 |
| D_safe_bert | A100 | 0.120000 | 0.052682 | 0.000000 | 0.947318 | 0.019995 | 0.620467 | 0.359539 | 2 | 0.620467 |
| E_gpu_A100 | A100 | 0.180000 | 0.014178 | 0.985822 | 0.000000 | 0.010946 | 0.761079 | 0.227975 | 1 | 0.227975 |
| E_gpu_T4 | T4 | 0.180000 | 0.017675 | 0.982325 | 0.000000 | 0.013712 | 0.762056 | 0.224232 | 1 | 0.224232 |

The no-opportunity case is forced to FIFO by the unchanged mask. Safe ResNet/BERT and
decreasing-slack cases diagnose opportunity use, symmetry, and bypass-risk response without
hard-coded monotonic actions. Invalid probability is recorded before masking but never executes.

## Direct answers and stop decision

1. **Does Local PPO learn reorder? Yes.** Across primary loads it selected a non-FIFO
   action in 97.15% of genuine cross-barrier opportunities. With no Batch-4
   opportunity, the unchanged mask forced `FIFO_HEAD` with probability
   100.00%. Safe ResNet and BERT probes assigned
   98.58% and 94.73% to their respective
   Batch-4 actions. As bypass slack fell from 0.18s
   to 0.01s, ResNet Batch probability decreased from
   98.58% to 97.58%; the
   direction is correct, though the magnitude is small.

2. **Is it safe? Not yet.** It did not sacrifice either task class at the aggregate level:
   every primary scenario/rate/task-type cell had lower violation rate than FIFO, and the
   paired count of waits above the configured starvation threshold fell in all six primary
   cells. However, maximum task wait was significantly worse than Safe Heuristic in
   5/6 primary cells, and the mean violation rate among bypassed tasks was
   51.58%. This is a real long-tail bypass-safety failure, so
   `LOCAL_PPO_SAFE=False` despite better aggregate SLO metrics.

3. **Does it beat FIFO? Yes.** Averaged over the six primary cells, PPO minus FIFO was
   +13.229 tasks/s SLO goodput, -4.534%
   violation rate, -0.016569s P99 E2E, and
   -0.160 mean queue length. Every primary cell improved SLO
   goodput and violation rate with paired 95% CIs excluding zero.

4. **Is it competitive with Safe Heuristic? Yes on aggregate performance, no on tail
   safety.** The corresponding six-cell means versus Safe Heuristic were
   +4.387 tasks/s goodput, -1.527%
   violation rate, and -0.007718s P99. Combined 260/280/300 improvements
   were significant, while most static differences were statistically tied. The worse
   maximum-wait result prevents treating the policy as a safe replacement.

5. **Is training numerically stable? Mostly, but Critic fit remains weak.** Validation
   return improved from -1662.780 at checkpoint 4 to
   -1577.120 at checkpoint 24, which was selected.
   Mean value loss fell from
   2885.6 over the first eight rollouts to
   591.1 over the last eight. Approx-KL stayed below
   0.001045 and clip fraction below
   1.034%; explained variance remained noisy and sometimes
   negative, so the Critic is not well calibrated even though it did not diverge.

6. **Do logits remain biased toward invalid actions before masking? Yes, strongly.**
   Mean pre-mask invalid probability was 94.67%; in the no-opportunity probe it was
   97.87%. The mask guarantees zero invalid
   executions, but the unmasked logits reveal inefficient representation/optimization.

7. **Did it learn GPU/profile efficiency? Only weak evidence.** Changing A100 to T4 in
   the controlled probe changed the valid ResNet Batch probability by only
   0.35%. This is not enough to claim a robust GPU-efficiency relationship.

**Failure diagnosis.** The dominant issue is action imbalance plus insufficient tail-risk credit: most decisions expose only FIFO, while at cross-barrier opportunities the policy chooses Batch-4 about 97% of the time. The frozen aggregate Holding-Cost/Deadline-Miss reward rewards the overall queue relief but does not reliably distinguish the rare task that absorbs a long bypass delay. Strong pre-mask invalid-action mass and noisy Critic explained variance are secondary optimization/credit-assignment warnings; the controlled risk direction shows the observation/Actor can represent risk, so this run does not primarily indicate a representation failure.

Because the explicit safety condition failed, `READY_FOR_JOINT_ROUTING_QUEUE_RL=False`.
Per the stop rule, this experiment stops here: no Global PPO, joint training, reward/profile/
simulator changes, MSL, attention, sequence model, or counterfactual reward were added.

## Stop

This round stops here. No Global PPO, joint training, Reward/profile/simulator change, MSL,
attention, sequence model, or counterfactual reward is introduced.
