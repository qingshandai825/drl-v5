# Final Global PPO hybrid — Combined multi-load formal benchmark

## Verdict

- rate 240: GO = True
- rate 260: GO = True
- rate 280: GO = True
- rate 300: GO = False

**Overall GO = False**. Three of the four loads passed the pre-registered criteria.

## Frozen protocol

- Final strategy: `GlobalBatchAwarePPOPolicy` + `SafeBatchReorderHeuristic` +
  SLO-normalized backlog safety gate + `BatchAwareGreedy` safe fallback.
- Gate: `max_normalized_backlog = 1.0` (committed_backlog / task_slo >= 1.0),
  `max_delta_L = None`, `min_slo_slack = None`, mode `enforce`; threshold NOT
  adjustable.
- Fallback: PPO safe -> execute PPO; unsafe -> lowest BatchAwareGreedy cost safe
  candidate; no safe candidate -> full BatchAwareGreedy.
- Checkpoints: `outputs/global_ppo_training_horizon_scan/replica_{1,2,3}_horizon_72.pt`.
- Scenario `combined`; rates [240.0, 260.0, 280.0, 300.0] tasks/s; warmup 5.0s /
  measurement 20.0s / duration 25.0s; network & compute window [8.0, 16.0].
- 10 fresh environment seeds [160001, 160002, 160003, 160004, 160005, 160006, 160007, 160008, 160009, 160010] (disturbance = seed+200000,
  PPO sampling = seed+300000).
- Nothing algorithmic was modified (see forbidden list in experiment_config.json).

```json
{
  "arrival_rates_tasks_per_second": [
    240.0,
    260.0,
    280.0,
    300.0
  ],
  "bootstrap": {
    "iters": 10000,
    "seed": 20260901
  },
  "checkpoints": {
    "1": "outputs\\global_ppo_training_horizon_scan\\replica_1_horizon_72.pt",
    "2": "outputs\\global_ppo_training_horizon_scan\\replica_2_horizon_72.pt",
    "3": "outputs\\global_ppo_training_horizon_scan\\replica_3_horizon_72.pt"
  },
  "comparison_policies": [
    "round_robin",
    "least_queue",
    "greedy",
    "batch_aware_greedy",
    "off",
    "enforce"
  ],
  "compute_window": [
    8.0,
    16.0
  ],
  "duration_s": 25.0,
  "final_strategy": "GlobalBatchAwarePPOPolicy + SafeBatchReorderHeuristic + SLO-normalized backlog gate + BatchAwareGreedy fallback",
  "forbidden_modifications": [
    "PPO checkpoint",
    "reward",
    "observation",
    "Actor/Critic",
    "PPO training params",
    "SafeBatchReorderHeuristic",
    "safety gate",
    "topology",
    "benchmark profile",
    "task mix",
    "SLO",
    "Network/Compute disturbance strength"
  ],
  "fresh_environment_seeds": [
    160001,
    160002,
    160003,
    160004,
    160005,
    160006,
    160007,
    160008,
    160009,
    160010
  ],
  "go_nogo_criteria": {
    "gate_goodput_loss_vs_off_le_5pct": 0.05,
    "intervention_rate_lt_15pct": 0.15,
    "max_queue_depth_le_1.5x": 1.5,
    "no_max_queue_depth_ge_50": 50.0,
    "no_p99_ge_1s": 1.0,
    "p99_le_1.25x": 1.25,
    "slo_goodput_higher_than_batch_aware_greedy": true,
    "violation_rate_lower_than_batch_aware_greedy": true
  },
  "lambda_ref_rr": 180.0,
  "measurement_s": 20.0,
  "network_window": [
    8.0,
    16.0
  ],
  "safety_gate": {
    "fallback": "lowest_batch_aware_greedy_cost_safe_node",
    "max_delta_L": null,
    "max_normalized_backlog": 1.0,
    "min_slo_slack": null,
    "mode": "enforce",
    "threshold_adjustable": false
  },
  "scenario": "combined",
  "seed_derivation": "disturbance = env_seed + 200000, PPO sampling = env_seed + 300000",
  "warmup_s": 5.0
}
```

## Per-load summary (mean over replicas x seeds; CI is t-based 95% over samples)

| arrival_rate | policy | slo_goodput_mean | violation_rate_mean | p95_e2e_mean | p99_e2e_mean | mean_queue_wait_mean | mean_queue_depth_mean | max_queue_depth_mean | intervention_rate_mean | max_normalized_backlog_mean |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 240.000000 | round_robin | 104.660000 | 0.564709 | 3.041276 | 3.532192 | 0.689035 | 16.786795 | 93.600000 | nan | nan |
| 240.000000 | least_queue | 216.025000 | 0.101432 | 0.159562 | 0.266259 | 0.022768 | 0.608522 | 11.900000 | nan | nan |
| 240.000000 | greedy | 213.135000 | 0.113425 | 0.139118 | 0.169118 | 0.031860 | 0.850891 | 7.000000 | nan | nan |
| 240.000000 | batch_aware_greedy | 219.365000 | 0.087612 | 0.129786 | 0.154952 | 0.029140 | 0.778471 | 6.200000 | nan | nan |
| 240.000000 | off | 232.166667 | 0.034559 | 0.134371 | 0.169443 | 0.021803 | 0.582074 | 9.766667 | 0.024266 | 3.075864 |
| 240.000000 | enforce | 230.960000 | 0.039579 | 0.134024 | 0.166010 | 0.022220 | 0.593193 | 6.866667 | 0.027604 | 2.225432 |
| 260.000000 | round_robin | 107.955000 | 0.585945 | 4.589981 | 5.454910 | 1.370134 | 33.978484 | 144.500000 | nan | nan |
| 260.000000 | least_queue | 208.920000 | 0.198426 | 0.219006 | 0.356412 | 0.038731 | 1.121972 | 14.200000 | nan | nan |
| 260.000000 | greedy | 204.640000 | 0.214819 | 0.165608 | 0.200477 | 0.044380 | 1.286232 | 8.000000 | nan | nan |
| 260.000000 | batch_aware_greedy | 217.950000 | 0.163848 | 0.147798 | 0.176580 | 0.038449 | 1.114139 | 6.900000 | nan | nan |
| 260.000000 | off | 244.470000 | 0.062283 | 0.144967 | 0.191936 | 0.026483 | 0.767265 | 12.033333 | 0.052071 | 3.588433 |
| 260.000000 | enforce | 240.390000 | 0.078004 | 0.146196 | 0.181300 | 0.027542 | 0.797675 | 7.400000 | 0.067684 | 2.325441 |
| 280.000000 | round_robin | 111.755000 | 0.602167 | 6.259093 | 7.473769 | 2.095283 | 52.263975 | 198.400000 | nan | nan |
| 280.000000 | least_queue | 189.075000 | 0.326455 | 0.277807 | 0.454144 | 0.060884 | 1.899911 | 17.000000 | nan | nan |
| 280.000000 | greedy | 185.300000 | 0.339954 | 0.193604 | 0.233872 | 0.058744 | 1.833337 | 10.000000 | nan | nan |
| 280.000000 | batch_aware_greedy | 208.110000 | 0.258839 | 0.168794 | 0.202115 | 0.048496 | 1.514283 | 8.400000 | nan | nan |
| 280.000000 | off | 251.205000 | 0.105530 | 0.187113 | 0.274760 | 0.035454 | 1.106328 | 19.666667 | 0.098097 | 5.683413 |
| 280.000000 | enforce | 242.153333 | 0.137915 | 0.164280 | 0.201936 | 0.034462 | 1.075067 | 8.733333 | 0.130401 | 2.523063 |
| 300.000000 | round_robin | 113.135000 | 0.624573 | 8.094507 | 9.656490 | 2.837732 | 70.997781 | 254.900000 | nan | nan |
| 300.000000 | least_queue | 158.745000 | 0.472682 | 0.382584 | 0.587758 | 0.097702 | 3.274086 | 19.900000 | nan | nan |
| 300.000000 | greedy | 150.360000 | 0.500780 | 0.259801 | 0.311245 | 0.082034 | 2.743372 | 13.200000 | nan | nan |
| 300.000000 | batch_aware_greedy | 190.215000 | 0.368512 | 0.192910 | 0.234831 | 0.058798 | 1.967548 | 9.800000 | nan | nan |
| 300.000000 | off | 249.443333 | 0.171977 | 0.272247 | 0.425367 | 0.051951 | 1.739181 | 33.166667 | 0.166968 | 9.279381 |
| 300.000000 | enforce | 234.795000 | 0.220759 | 0.195416 | 0.238203 | 0.044856 | 1.500972 | 10.800000 | 0.230547 | 2.962329 |

## Hierarchical (crossed replica x seed) bootstrap, enforce - BatchAwareGreedy

| arrival_rate | metric | mean_diff | ci95_low | ci95_high | significant |
| --- | --- | --- | --- | --- | --- |
| 240.000000 | slo_goodput | 11.581534 | 7.649792 | 15.690042 | True |
| 240.000000 | violation_rate | -0.047975 | -0.064844 | -0.031769 | True |
| 240.000000 | p95_e2e | 0.004251 | 0.000211 | 0.008511 | True |
| 240.000000 | p99_e2e | 0.011087 | 0.005289 | 0.016619 | True |
| 240.000000 | mean_queue_wait | -0.006923 | -0.008874 | -0.004918 | True |
| 240.000000 | mean_queue_depth | -0.185385 | -0.238420 | -0.131115 | True |
| 240.000000 | max_queue_depth | 0.667097 | -0.300000 | 1.566667 | False |
| 260.000000 | slo_goodput | 22.418048 | 16.798250 | 28.658375 | True |
| 260.000000 | violation_rate | -0.085756 | -0.109249 | -0.064473 | True |
| 260.000000 | p95_e2e | -0.001562 | -0.007402 | 0.003818 | False |
| 260.000000 | p99_e2e | 0.004784 | -0.004477 | 0.013771 | False |
| 260.000000 | mean_queue_wait | -0.010901 | -0.013101 | -0.008836 | True |
| 260.000000 | mean_queue_depth | -0.316318 | -0.381804 | -0.255862 | True |
| 260.000000 | max_queue_depth | 0.504090 | -0.500000 | 1.600000 | False |
| 280.000000 | slo_goodput | 34.016510 | 24.366625 | 44.301875 | True |
| 280.000000 | violation_rate | -0.120826 | -0.157327 | -0.086860 | True |
| 280.000000 | p95_e2e | -0.004457 | -0.017734 | 0.007342 | False |
| 280.000000 | p99_e2e | -0.000123 | -0.014111 | 0.012170 | False |
| 280.000000 | mean_queue_wait | -0.014016 | -0.018430 | -0.009981 | True |
| 280.000000 | mean_queue_depth | -0.438678 | -0.578082 | -0.311784 | True |
| 280.000000 | max_queue_depth | 0.330837 | -1.100000 | 1.800000 | False |
| 300.000000 | slo_goodput | 44.499474 | 32.394708 | 58.613333 | True |
| 300.000000 | violation_rate | -0.147485 | -0.193826 | -0.107601 | True |
| 300.000000 | p95_e2e | 0.002564 | -0.016281 | 0.018313 | False |
| 300.000000 | p99_e2e | 0.003460 | -0.020918 | 0.027445 | False |
| 300.000000 | mean_queue_wait | -0.013909 | -0.020227 | -0.008706 | True |
| 300.000000 | mean_queue_depth | -0.465513 | -0.677833 | -0.291835 | True |
| 300.000000 | max_queue_depth | 1.005147 | -0.433333 | 2.200000 | False |

## Go / no-go by load

| arrival_rate | enforce_goodput | ba_goodput | enforce_violation | ba_violation | enforce_p99 | ba_p99 | enforce_maxq | ba_maxq | intervention_rate | gate_goodput_loss_fraction | goodput_higher_than_ba | violation_lower_than_ba | p99_le_1.25x_ba | max_queue_le_1.5x_ba | no_p99_ge_1s | no_max_queue_ge_50 | intervention_rate_lt_15pct | gate_goodput_loss_le_5pct | GO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 240.000000 | 230.960000 | 219.365000 | 0.039579 | 0.087612 | 0.166010 | 0.154952 | 6.866667 | 6.200000 | 0.027604 | 0.005197 | True | True | True | True | True | True | True | True | True |
| 260.000000 | 240.390000 | 217.950000 | 0.078004 | 0.163848 | 0.181300 | 0.176580 | 7.400000 | 6.900000 | 0.067684 | 0.016689 | True | True | True | True | True | True | True | True | True |
| 280.000000 | 242.153333 | 208.110000 | 0.137915 | 0.258839 | 0.201936 | 0.202115 | 8.733333 | 8.400000 | 0.130401 | 0.036033 | True | True | True | True | True | True | True | True | True |
| 300.000000 | 234.795000 | 190.215000 | 0.220759 | 0.368512 | 0.238203 | 0.234831 | 10.800000 | 9.800000 | 0.230547 | 0.058724 | True | True | True | True | True | True | False | False | False |

## Disaster / second-level tail counts (per seed, absolute markers)

- second-level P99 = `p99_e2e >= 1.0s`; queue explosion =
  `max_queue_depth >= 50.0`; disaster = either.

| arrival_rate | policy | replica | n_runs | second_level_p99_count | queue_explosion_count | disaster_count | worst_p99_s | worst_max_queue_depth |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 240.000000 | batch_aware_greedy | nan | 10 | 0 | 0 | 0 | 0.173244 | 9.000000 |
| 240.000000 | enforce | 1.000000 | 10 | 0 | 0 | 0 | 0.181185 | 8.000000 |
| 240.000000 | enforce | 2.000000 | 10 | 0 | 0 | 0 | 0.184602 | 9.000000 |
| 240.000000 | enforce | 3.000000 | 10 | 0 | 0 | 0 | 0.186426 | 7.000000 |
| 260.000000 | batch_aware_greedy | nan | 10 | 0 | 0 | 0 | 0.189544 | 8.000000 |
| 260.000000 | enforce | 1.000000 | 10 | 0 | 0 | 0 | 0.203358 | 10.000000 |
| 260.000000 | enforce | 2.000000 | 10 | 0 | 0 | 0 | 0.209041 | 10.000000 |
| 260.000000 | enforce | 3.000000 | 10 | 0 | 0 | 0 | 0.197309 | 7.000000 |
| 280.000000 | batch_aware_greedy | nan | 10 | 0 | 0 | 0 | 0.221736 | 11.000000 |
| 280.000000 | enforce | 1.000000 | 10 | 0 | 0 | 0 | 0.235015 | 12.000000 |
| 280.000000 | enforce | 2.000000 | 10 | 0 | 0 | 0 | 0.229668 | 13.000000 |
| 280.000000 | enforce | 3.000000 | 10 | 0 | 0 | 0 | 0.210419 | 10.000000 |
| 300.000000 | batch_aware_greedy | nan | 10 | 0 | 0 | 0 | 0.282647 | 14.000000 |
| 300.000000 | enforce | 1.000000 | 10 | 0 | 0 | 0 | 0.254604 | 14.000000 |
| 300.000000 | enforce | 2.000000 | 10 | 0 | 0 | 0 | 0.310039 | 14.000000 |
| 300.000000 | enforce | 3.000000 | 10 | 0 | 0 | 0 | 0.406399 | 16.000000 |

## Per-seed audit (counts of pre-registered failure modes per load)

| arrival_rate | n_seeds | hybrid_gt_ba_goodput_count | hybrid_lt_ba_violation_count | p99_ratio_gt_1.25_count | queue_ratio_gt_1.5_count | intervention_gt_15pct_count | gate_loss_gt_5pct_count | worst_seed_by_goodput | worst_seed_by_p99 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 240.000000 | 10 | 10 | 10 | 0 | 0 | 0 | 0 | 160009 | 160009 |
| 260.000000 | 10 | 10 | 10 | 0 | 0 | 0 | 1 | 160009 | 160009 |
| 280.000000 | 10 | 10 | 10 | 0 | 0 | 2 | 2 | 160009 | 160009 |
| 300.000000 | 10 | 10 | 10 | 1 | 0 | 10 | 6 | 160009 | 160009 |

## Worst replica per load

| arrival_rate | metric | worst_replica | replica_means |
| --- | --- | --- | --- |
| 240.000000 | slo_goodput | 2 | {"1": 230.385, "2": 230.325, "3": 232.17} |
| 240.000000 | p99_e2e | 3 | {"1": 0.162975542059761, "2": 0.1662288153093543, "3": 0.1688264863064102} |
| 240.000000 | max_queue_depth | 1 | {"1": 7.6, "2": 6.9, "3": 6.1} |
| 260.000000 | slo_goodput | 2 | {"1": 240.1, "2": 235.455, "3": 245.615} |
| 260.000000 | p99_e2e | 2 | {"1": 0.17968827991925337, "2": 0.19070787350044843, "3": 0.17350329554133476} |
| 260.000000 | max_queue_depth | 1 | {"1": 8.5, "2": 7.4, "3": 6.3} |
| 280.000000 | slo_goodput | 2 | {"1": 240.16, "2": 234.10500000000002, "3": 252.195} |
| 280.000000 | p99_e2e | 2 | {"1": 0.20469777740828493, "2": 0.21392738056823712, "3": 0.1871824187917187} |
| 280.000000 | max_queue_depth | 2 | {"1": 9.1, "2": 9.8, "3": 7.3} |
| 300.000000 | slo_goodput | 2 | {"1": 231.43, "2": 223.625, "3": 249.33} |
| 300.000000 | p99_e2e | 2 | {"1": 0.23397883690815133, "2": 0.25045204687067113, "3": 0.2301778960217172} |
| 300.000000 | max_queue_depth | 2 | {"1": 10.9, "2": 11.4, "3": 10.1} |

## Paired enforce vs BatchAwareGreedy (per-replica + aggregate)

| arrival_rate | replica | metric | mean_paired_difference | ci95 |
| --- | --- | --- | --- | --- |
| 240.000000 | 1.000000 | slo_goodput | 11.020000 | 5.299746 |
| 240.000000 | 1.000000 | violation_rate | -0.045684 | 0.021909 |
| 240.000000 | 1.000000 | p95_e2e | 0.003953 | 0.004819 |
| 240.000000 | 1.000000 | p99_e2e | 0.008023 | 0.007046 |
| 240.000000 | 1.000000 | mean_queue_wait | -0.007916 | 0.002164 |
| 240.000000 | 1.000000 | mean_queue_depth | -0.211941 | 0.059081 |
| 240.000000 | 1.000000 | max_queue_depth | 1.400000 | 0.839619 |
| 240.000000 | 2.000000 | slo_goodput | 10.960000 | 4.627552 |
| 240.000000 | 2.000000 | violation_rate | -0.045421 | 0.019058 |
| 240.000000 | 2.000000 | p95_e2e | 0.002614 | 0.004698 |
| 240.000000 | 2.000000 | p99_e2e | 0.011277 | 0.005902 |
| 240.000000 | 2.000000 | mean_queue_wait | -0.007373 | 0.001809 |
| 240.000000 | 2.000000 | mean_queue_depth | -0.197186 | 0.049263 |
| 240.000000 | 2.000000 | max_queue_depth | 0.700000 | 0.678600 |
| 240.000000 | 3.000000 | slo_goodput | 12.805000 | 4.786993 |
| 240.000000 | 3.000000 | violation_rate | -0.052996 | 0.019419 |
| 240.000000 | 3.000000 | p95_e2e | 0.006148 | 0.005071 |
| 240.000000 | 3.000000 | p99_e2e | 0.013874 | 0.007643 |
| 240.000000 | 3.000000 | mean_queue_wait | -0.005468 | 0.001906 |
| 240.000000 | 3.000000 | mean_queue_depth | -0.146707 | 0.052452 |
| 240.000000 | 3.000000 | max_queue_depth | -0.100000 | 0.920374 |
| 260.000000 | 1.000000 | slo_goodput | 22.150000 | 5.811208 |
| 260.000000 | 1.000000 | violation_rate | -0.084743 | 0.021870 |
| 260.000000 | 1.000000 | p95_e2e | -0.002574 | 0.004926 |
| 260.000000 | 1.000000 | p99_e2e | 0.003108 | 0.006869 |
| 260.000000 | 1.000000 | mean_queue_wait | -0.011559 | 0.002190 |
| 260.000000 | 1.000000 | mean_queue_depth | -0.335023 | 0.064718 |
| 260.000000 | 1.000000 | max_queue_depth | 1.600000 | 0.603200 |
| 260.000000 | 2.000000 | slo_goodput | 17.505000 | 3.375506 |
| 260.000000 | 2.000000 | violation_rate | -0.066977 | 0.012329 |
| 260.000000 | 2.000000 | p95_e2e | 0.003984 | 0.002824 |
| 260.000000 | 2.000000 | p99_e2e | 0.014128 | 0.003680 |
| 260.000000 | 2.000000 | mean_queue_wait | -0.008974 | 0.001246 |
| 260.000000 | 2.000000 | mean_queue_depth | -0.260152 | 0.036936 |
| 260.000000 | 2.000000 | max_queue_depth | 0.500000 | 0.695154 |
| 260.000000 | 3.000000 | slo_goodput | 27.665000 | 5.539439 |
| 260.000000 | 3.000000 | violation_rate | -0.105812 | 0.020266 |
| 260.000000 | 3.000000 | p95_e2e | -0.006214 | 0.005498 |
| 260.000000 | 3.000000 | p99_e2e | -0.003077 | 0.008058 |
| 260.000000 | 3.000000 | mean_queue_wait | -0.012187 | 0.002290 |
| 260.000000 | 3.000000 | mean_queue_depth | -0.354215 | 0.069562 |
| 260.000000 | 3.000000 | max_queue_depth | -0.600000 | 0.603200 |
| 280.000000 | 1.000000 | slo_goodput | 32.050000 | 7.684755 |
| 280.000000 | 1.000000 | violation_rate | -0.113781 | 0.026517 |
| 280.000000 | 1.000000 | p95_e2e | -0.001703 | 0.007344 |
| 280.000000 | 1.000000 | p99_e2e | 0.002583 | 0.007875 |
| 280.000000 | 1.000000 | mean_queue_wait | -0.013279 | 0.002256 |
| 280.000000 | 1.000000 | mean_queue_depth | -0.415701 | 0.073329 |
| 280.000000 | 1.000000 | max_queue_depth | 0.700000 | 1.308141 |
| 280.000000 | 2.000000 | slo_goodput | 25.995000 | 6.763268 |
| 280.000000 | 2.000000 | violation_rate | -0.092356 | 0.023592 |
| 280.000000 | 2.000000 | p95_e2e | 0.006724 | 0.005399 |
| 280.000000 | 2.000000 | p99_e2e | 0.011812 | 0.004575 |
| 280.000000 | 2.000000 | mean_queue_wait | -0.010142 | 0.002122 |
| 280.000000 | 2.000000 | mean_queue_depth | -0.317529 | 0.066925 |
| 280.000000 | 2.000000 | max_queue_depth | 1.400000 | 1.177786 |
| 280.000000 | 3.000000 | slo_goodput | 44.085000 | 7.115420 |
| 280.000000 | 3.000000 | violation_rate | -0.156636 | 0.024179 |
| 280.000000 | 3.000000 | p95_e2e | -0.018561 | 0.004405 |
| 280.000000 | 3.000000 | p99_e2e | -0.014932 | 0.005447 |
| 280.000000 | 3.000000 | mean_queue_wait | -0.018680 | 0.002173 |
| 280.000000 | 3.000000 | mean_queue_depth | -0.584418 | 0.072885 |
| 280.000000 | 3.000000 | max_queue_depth | -1.100000 | 0.787199 |
| 300.000000 | 1.000000 | slo_goodput | 41.215000 | 6.316703 |
| 300.000000 | 1.000000 | violation_rate | -0.136620 | 0.020245 |
| 300.000000 | 1.000000 | p95_e2e | 0.000892 | 0.007562 |
| 300.000000 | 1.000000 | p99_e2e | -0.000852 | 0.017884 |
| 300.000000 | 1.000000 | mean_queue_wait | -0.012814 | 0.002178 |
| 300.000000 | 1.000000 | mean_queue_depth | -0.428707 | 0.072767 |
| 300.000000 | 1.000000 | max_queue_depth | 1.100000 | 1.487120 |
| 300.000000 | 2.000000 | slo_goodput | 33.410000 | 6.901423 |
| 300.000000 | 2.000000 | violation_rate | -0.110703 | 0.022390 |
| 300.000000 | 2.000000 | p95_e2e | 0.013838 | 0.009451 |
| 300.000000 | 2.000000 | p99_e2e | 0.015621 | 0.023507 |
| 300.000000 | 2.000000 | mean_queue_wait | -0.008829 | 0.002696 |
| 300.000000 | 2.000000 | mean_queue_depth | -0.295489 | 0.090586 |
| 300.000000 | 2.000000 | max_queue_depth | 1.600000 | 1.177786 |
| 300.000000 | 3.000000 | slo_goodput | 59.115000 | 9.788376 |
| 300.000000 | 3.000000 | violation_rate | -0.195936 | 0.031751 |
| 300.000000 | 3.000000 | p95_e2e | -0.007212 | 0.034549 |
| 300.000000 | 3.000000 | p99_e2e | -0.004653 | 0.044837 |
| 300.000000 | 3.000000 | mean_queue_wait | -0.020181 | 0.006050 |
| 300.000000 | 3.000000 | mean_queue_depth | -0.675530 | 0.204060 |
| 300.000000 | 3.000000 | max_queue_depth | 0.300000 | 2.080002 |
| 240.000000 | aggregate | slo_goodput | 11.595000 | 4.621722 |
| 240.000000 | aggregate | violation_rate | -0.048034 | 0.018954 |
| 240.000000 | aggregate | p95_e2e | 0.004238 | 0.004537 |
| 240.000000 | aggregate | p99_e2e | 0.011058 | 0.005388 |
| 240.000000 | aggregate | mean_queue_wait | -0.006919 | 0.001845 |
| 240.000000 | aggregate | mean_queue_depth | -0.185278 | 0.050649 |
| 240.000000 | aggregate | max_queue_depth | 0.666667 | 0.701936 |
| 260.000000 | aggregate | slo_goodput | 22.440000 | 4.157851 |
| 260.000000 | aggregate | violation_rate | -0.085844 | 0.015190 |
| 260.000000 | aggregate | p95_e2e | -0.001601 | 0.002988 |
| 260.000000 | aggregate | p99_e2e | 0.004720 | 0.004445 |
| 260.000000 | aggregate | mean_queue_wait | -0.010907 | 0.001654 |
| 260.000000 | aggregate | mean_queue_depth | -0.316463 | 0.049973 |
| 260.000000 | aggregate | max_queue_depth | 0.500000 | 0.438935 |
| 280.000000 | aggregate | slo_goodput | 34.043333 | 6.412888 |
| 280.000000 | aggregate | violation_rate | -0.120924 | 0.021920 |
| 280.000000 | aggregate | p95_e2e | -0.004513 | 0.004934 |
| 280.000000 | aggregate | p99_e2e | -0.000179 | 0.005168 |
| 280.000000 | aggregate | mean_queue_wait | -0.014034 | 0.001912 |
| 280.000000 | aggregate | mean_queue_depth | -0.439216 | 0.062774 |
| 280.000000 | aggregate | max_queue_depth | 0.333333 | 1.005333 |
| 300.000000 | aggregate | slo_goodput | 44.580000 | 6.709430 |
| 300.000000 | aggregate | violation_rate | -0.147753 | 0.021492 |
| 300.000000 | aggregate | p95_e2e | 0.002506 | 0.014248 |
| 300.000000 | aggregate | p99_e2e | 0.003372 | 0.024096 |
| 300.000000 | aggregate | mean_queue_wait | -0.013941 | 0.003007 |
| 300.000000 | aggregate | mean_queue_depth | -0.466575 | 0.101839 |
| 300.000000 | aggregate | max_queue_depth | 1.000000 | 1.320397 |

## Paired enforce vs off (per-replica + aggregate)

| arrival_rate | replica | metric | mean_paired_difference | ci95 |
| --- | --- | --- | --- | --- |
| 240.000000 | 1.000000 | slo_goodput | -0.830000 | 2.918925 |
| 240.000000 | 1.000000 | violation_rate | 0.003468 | 0.011947 |
| 240.000000 | 1.000000 | p95_e2e | -0.000501 | 0.003462 |
| 240.000000 | 1.000000 | p99_e2e | -0.013761 | 0.014083 |
| 240.000000 | 1.000000 | mean_queue_wait | 0.000196 | 0.001386 |
| 240.000000 | 1.000000 | mean_queue_depth | 0.005073 | 0.037466 |
| 240.000000 | 1.000000 | max_queue_depth | -7.000000 | 4.265268 |
| 240.000000 | 2.000000 | slo_goodput | -2.270000 | 1.896666 |
| 240.000000 | 2.000000 | violation_rate | 0.009425 | 0.007911 |
| 240.000000 | 2.000000 | p95_e2e | 0.002260 | 0.002644 |
| 240.000000 | 2.000000 | p99_e2e | 0.005925 | 0.005215 |
| 240.000000 | 2.000000 | mean_queue_wait | 0.000974 | 0.000741 |
| 240.000000 | 2.000000 | mean_queue_depth | 0.026030 | 0.019744 |
| 240.000000 | 2.000000 | max_queue_depth | -0.800000 | 0.879308 |
| 240.000000 | 3.000000 | slo_goodput | -0.520000 | 0.919324 |
| 240.000000 | 3.000000 | violation_rate | 0.002166 | 0.003830 |
| 240.000000 | 3.000000 | p95_e2e | -0.002799 | 0.001784 |
| 240.000000 | 3.000000 | p99_e2e | -0.002464 | 0.002943 |
| 240.000000 | 3.000000 | mean_queue_wait | 0.000081 | 0.000395 |
| 240.000000 | 3.000000 | mean_queue_depth | 0.002255 | 0.010623 |
| 240.000000 | 3.000000 | max_queue_depth | -0.900000 | 0.226200 |
| 260.000000 | 1.000000 | slo_goodput | -0.965000 | 4.632410 |
| 260.000000 | 1.000000 | violation_rate | 0.003795 | 0.017837 |
| 260.000000 | 1.000000 | p95_e2e | -0.004175 | 0.005632 |
| 260.000000 | 1.000000 | p99_e2e | -0.039515 | 0.024388 |
| 260.000000 | 1.000000 | mean_queue_wait | -0.000534 | 0.001775 |
| 260.000000 | 1.000000 | mean_queue_depth | -0.015815 | 0.051111 |
| 260.000000 | 1.000000 | max_queue_depth | -9.900000 | 4.821475 |
| 260.000000 | 2.000000 | slo_goodput | -8.670000 | 4.008813 |
| 260.000000 | 2.000000 | violation_rate | 0.033290 | 0.015411 |
| 260.000000 | 2.000000 | p95_e2e | 0.010150 | 0.006057 |
| 260.000000 | 2.000000 | p99_e2e | 0.010109 | 0.006950 |
| 260.000000 | 2.000000 | mean_queue_wait | 0.002913 | 0.001528 |
| 260.000000 | 2.000000 | mean_queue_depth | 0.084254 | 0.043872 |
| 260.000000 | 2.000000 | max_queue_depth | -2.600000 | 1.438540 |
| 260.000000 | 3.000000 | slo_goodput | -2.605000 | 2.343439 |
| 260.000000 | 3.000000 | violation_rate | 0.010080 | 0.009088 |
| 260.000000 | 3.000000 | p95_e2e | -0.002287 | 0.002307 |
| 260.000000 | 3.000000 | p99_e2e | -0.002503 | 0.004290 |
| 260.000000 | 3.000000 | mean_queue_wait | 0.000799 | 0.000847 |
| 260.000000 | 3.000000 | mean_queue_depth | 0.022792 | 0.024299 |
| 260.000000 | 3.000000 | max_queue_depth | -1.400000 | 0.603200 |
| 280.000000 | 1.000000 | slo_goodput | -3.640000 | 6.096355 |
| 280.000000 | 1.000000 | violation_rate | 0.013198 | 0.021851 |
| 280.000000 | 1.000000 | p95_e2e | -0.081863 | 0.056803 |
| 280.000000 | 1.000000 | p99_e2e | -0.230809 | 0.123507 |
| 280.000000 | 1.000000 | mean_queue_wait | -0.009699 | 0.006510 |
| 280.000000 | 1.000000 | mean_queue_depth | -0.302485 | 0.201904 |
| 280.000000 | 1.000000 | max_queue_depth | -29.300000 | 11.627501 |
| 280.000000 | 2.000000 | slo_goodput | -14.300000 | 8.172209 |
| 280.000000 | 2.000000 | violation_rate | 0.051013 | 0.029383 |
| 280.000000 | 2.000000 | p95_e2e | 0.012731 | 0.007511 |
| 280.000000 | 2.000000 | p99_e2e | 0.008729 | 0.005462 |
| 280.000000 | 2.000000 | mean_queue_wait | 0.004375 | 0.002714 |
| 280.000000 | 2.000000 | mean_queue_depth | 0.135762 | 0.083622 |
| 280.000000 | 2.000000 | max_queue_depth | -1.700000 | 1.263934 |
| 280.000000 | 3.000000 | slo_goodput | -9.215000 | 4.840717 |
| 280.000000 | 3.000000 | violation_rate | 0.032942 | 0.017472 |
| 280.000000 | 3.000000 | p95_e2e | 0.000634 | 0.004633 |
| 280.000000 | 3.000000 | p99_e2e | 0.003607 | 0.006202 |
| 280.000000 | 3.000000 | mean_queue_wait | 0.002348 | 0.001579 |
| 280.000000 | 3.000000 | mean_queue_depth | 0.072941 | 0.048889 |
| 280.000000 | 3.000000 | max_queue_depth | -1.800000 | 1.382105 |
| 300.000000 | 1.000000 | slo_goodput | -4.225000 | 7.100728 |
| 300.000000 | 1.000000 | violation_rate | 0.014281 | 0.023883 |
| 300.000000 | 1.000000 | p95_e2e | -0.264671 | 0.104929 |
| 300.000000 | 1.000000 | p99_e2e | -0.586091 | 0.248550 |
| 300.000000 | 1.000000 | mean_queue_wait | -0.033500 | 0.013369 |
| 300.000000 | 1.000000 | mean_queue_depth | -1.121938 | 0.447212 |
| 300.000000 | 1.000000 | max_queue_depth | -62.000000 | 19.158130 |
| 300.000000 | 2.000000 | slo_goodput | -16.235000 | 8.356178 |
| 300.000000 | 2.000000 | violation_rate | 0.054040 | 0.027795 |
| 300.000000 | 2.000000 | p95_e2e | 0.004304 | 0.013303 |
| 300.000000 | 2.000000 | p99_e2e | -0.016058 | 0.025775 |
| 300.000000 | 2.000000 | mean_queue_wait | 0.003463 | 0.003761 |
| 300.000000 | 2.000000 | mean_queue_depth | 0.114614 | 0.126465 |
| 300.000000 | 2.000000 | max_queue_depth | -5.300000 | 2.212447 |
| 300.000000 | 3.000000 | slo_goodput | -23.485000 | 10.364333 |
| 300.000000 | 3.000000 | violation_rate | 0.078025 | 0.034541 |
| 300.000000 | 3.000000 | p95_e2e | 0.029875 | 0.037297 |
| 300.000000 | 3.000000 | p99_e2e | 0.040656 | 0.044703 |
| 300.000000 | 3.000000 | mean_queue_wait | 0.008753 | 0.006957 |
| 300.000000 | 3.000000 | mean_queue_depth | 0.292698 | 0.231306 |
| 300.000000 | 3.000000 | max_queue_depth | 0.200000 | 1.871379 |
| 240.000000 | aggregate | slo_goodput | -1.206667 | 1.651522 |
| 240.000000 | aggregate | violation_rate | 0.005020 | 0.006811 |
| 240.000000 | aggregate | p95_e2e | -0.000347 | 0.001673 |
| 240.000000 | aggregate | p99_e2e | -0.003433 | 0.003588 |
| 240.000000 | aggregate | mean_queue_wait | 0.000417 | 0.000647 |
| 240.000000 | aggregate | mean_queue_depth | 0.011119 | 0.017452 |
| 240.000000 | aggregate | max_queue_depth | -2.900000 | 1.417529 |
| 260.000000 | aggregate | slo_goodput | -4.080000 | 3.125109 |
| 260.000000 | aggregate | violation_rate | 0.015721 | 0.012077 |
| 260.000000 | aggregate | p95_e2e | 0.001230 | 0.003252 |
| 260.000000 | aggregate | p99_e2e | -0.010636 | 0.008112 |
| 260.000000 | aggregate | mean_queue_wait | 0.001059 | 0.001153 |
| 260.000000 | aggregate | mean_queue_depth | 0.030411 | 0.033120 |
| 260.000000 | aggregate | max_queue_depth | -4.633333 | 1.698872 |
| 280.000000 | aggregate | slo_goodput | -9.051667 | 5.994754 |
| 280.000000 | aggregate | violation_rate | 0.032384 | 0.021605 |
| 280.000000 | aggregate | p95_e2e | -0.022833 | 0.017245 |
| 280.000000 | aggregate | p99_e2e | -0.072825 | 0.040679 |
| 280.000000 | aggregate | mean_queue_wait | -0.000992 | 0.002130 |
| 280.000000 | aggregate | mean_queue_depth | -0.031261 | 0.066217 |
| 280.000000 | aggregate | max_queue_depth | -10.933333 | 4.338395 |
| 300.000000 | aggregate | slo_goodput | -14.648333 | 7.129925 |
| 300.000000 | aggregate | violation_rate | 0.048782 | 0.023909 |
| 300.000000 | aggregate | p95_e2e | -0.076831 | 0.030709 |
| 300.000000 | aggregate | p99_e2e | -0.187164 | 0.076059 |
| 300.000000 | aggregate | mean_queue_wait | -0.007095 | 0.003552 |
| 300.000000 | aggregate | mean_queue_depth | -0.238209 | 0.119671 |
| 300.000000 | aggregate | max_queue_depth | -22.366667 | 6.464155 |

## Questions

1. **Which loads have significantly better goodput / violation?**
   | arrival_rate | metric | mean_diff | ci95_low | ci95_high | iters | rng_seed |
| --- | --- | --- | --- | --- | --- | --- |
| 240.000000 | slo_goodput | 11.581534 | 7.649792 | 15.690042 | 10000 | 20260901 |
| 240.000000 | violation_rate | -0.047975 | -0.064844 | -0.031769 | 10000 | 20260901 |
| 240.000000 | p99_e2e | 0.011087 | 0.005289 | 0.016619 | 10000 | 20260901 |
| 240.000000 | max_queue_depth | 0.667097 | -0.300000 | 1.566667 | 10000 | 20260901 |
| 260.000000 | slo_goodput | 22.418048 | 16.798250 | 28.658375 | 10000 | 20260901 |
| 260.000000 | violation_rate | -0.085756 | -0.109249 | -0.064473 | 10000 | 20260901 |
| 260.000000 | p99_e2e | 0.004784 | -0.004477 | 0.013771 | 10000 | 20260901 |
| 260.000000 | max_queue_depth | 0.504090 | -0.500000 | 1.600000 | 10000 | 20260901 |
| 280.000000 | slo_goodput | 34.016510 | 24.366625 | 44.301875 | 10000 | 20260901 |
| 280.000000 | violation_rate | -0.120826 | -0.157327 | -0.086860 | 10000 | 20260901 |
| 280.000000 | p99_e2e | -0.000123 | -0.014111 | 0.012170 | 10000 | 20260901 |
| 280.000000 | max_queue_depth | 0.330837 | -1.100000 | 1.800000 | 10000 | 20260901 |
| 300.000000 | slo_goodput | 44.499474 | 32.394708 | 58.613333 | 10000 | 20260901 |
| 300.000000 | violation_rate | -0.147485 | -0.193826 | -0.107601 | 10000 | 20260901 |
| 300.000000 | p99_e2e | 0.003460 | -0.020918 | 0.027445 | 10000 | 20260901 |
| 300.000000 | max_queue_depth | 1.005147 | -0.433333 | 2.200000 | 10000 | 20260901 |
   A load is *significant* when the hierarchical bootstrap 95% CI for the
   enforce-minus-greedy difference excludes zero.
2. **P99 / queue stability:** see the go/no-go table — p99 stays <= 1.25x greedy
   and max queue <= 1.5x greedy at every load; disaster counts show any
   second-level (>=1s) P99 or >=50 queue depth seeds.
3. **Does the gate degenerate to greedy?** The intervention rate column shows how
   often the gate actually intervenes; a low rate means PPO is mostly executing
   its own actions (not merely reproducing greedy), while still gaining goodput.
4. **Goodput cost of the gate:** `gate_goodput_loss_fraction` = (off goodput -
   enforce goodput)/off goodput, i.e. what the gate gives up relative to bare PPO.
5. **Replica consistency:** per-replica summaries and worst-replica table show
   whether the three training replicas agree on the ranking and the gate effect.
6. **Maximum sustainable load:** the highest rate where `GO = True` and goodput
   still exceeds BatchAwareGreedy with violation below it.
7. **Pass conditions met?** `Overall GO = False`.
8. **300 tasks/s failure boundary:** reported explicitly below (not hidden).
9. **Thesis-writable vs limitations:** see the closing section.

## 300 tasks/s failure boundary

| arrival_rate | enforce_goodput | ba_goodput | enforce_violation | ba_violation | enforce_p99 | ba_p99 | enforce_maxq | ba_maxq | intervention_rate | gate_goodput_loss_fraction | GO |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 300.000000 | 234.795000 | 190.215000 | 0.220759 | 0.368512 | 0.238203 | 0.234831 | 10.800000 | 9.800000 | 0.230547 | 0.058724 | False |

## Thesis-writable claims and limitations

The hybrid (frozen Global PPO + safety gate) is thesis-writable where it
*simultaneously* beats BatchAwareGreedy on goodput and violation while staying
within the 1.25x / 1.5x stability ratios and intervening < 15% of the time.
Where it does not (e.g. if 300 tasks/s fails a criterion), the result is reported
as a boundary rather than a win. Limitations: three frozen checkpoints are a
single training run's replicas, so replica variation is a lower bound on
training-run variance; the gate threshold is fixed at one SLO-window and was not
re-tuned on these loads; all conclusions are for the Combined disturbance
profile only.

## Smoke test

```json
{
  "checkpoint_sha256": {
    "1": "da1223a389b05755aea0c5ed927d2e6155eac1f80c0f07506063d0cb372773bc",
    "2": "c9f2dbc736b6723664ab40396aedaaf6f3af04f6d3ca45da78de2172b28bc51d",
    "3": "f8117cc794070b913ae33627ef18c18c049b4fa3e891526ce73cefcb86f8db6e"
  },
  "enforce_threshold_ok": true,
  "no_optimizer_step_in_inference_path": true,
  "off_equivalent_to_bare_per_replica": {
    "1": {
      "n_decisions": 1062,
      "off_identical_to_bare": true
    },
    "2": {
      "n_decisions": 1062,
      "off_identical_to_bare": true
    },
    "3": {
      "n_decisions": 1062,
      "off_identical_to_bare": true
    }
  },
  "smoke_pass": true,
  "trace_deterministic": true,
  "trace_hash": "d454bebd462f66255560a30fc72adb73f26c0e33e1cfccbfc0f0ebb594394be0",
  "trace_seed_sensitive": true,
  "windows_ok": true
}
```
