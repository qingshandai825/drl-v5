# Local PPO Safety Representation + Decision-Epoch Fix

## Verdict

- `LOCAL_PPO_SAFETY_REPRESENTATION_WORKS = False`
- `LOCAL_PPO_SAFE = False`
- `LOCAL_PPO_RETAINS_NET_BENEFIT = True`
- `LOCAL_PPO_COMPETITIVE_WITH_SAFE_HEURISTIC = False`
- `POSSIBLE_TEMPORAL_CREDIT_ASSIGNMENT_LIMITATION = True`
- `READY_FOR_JOINT_ROUTING_QUEUE_RL = False`

The physical executor, Global `BatchAwareGreedyFIFO`, Reward, CT-GAE, Batch profiles,
workload, SLO and topology remained frozen. Checkpoint 20 was selected
solely by mean validation episodic return (-1620.341849). Train seeds are
`61001-61024`, validation seeds `62001-62003`, and development-test seeds `63001-63010`.

New normalization is fixed before testing. Each candidate risk block has eight values.
Slack, wait, service time and safety margin are represented in seconds divided by max SLO;
slack/margin clip to `[-3, 3]`, nonnegative wait/service clip to `[0, 3]`, and no-bypass
slack/margin uses a documented safe sentinel of `+3`. Counts use a fixed scale of 8.

## A. Decision-epoch cleanup

- Training: 742/47,709 GPU-ready events were true choices
  (1.56%); 46,967 were forced and 1,325
  contained at least one FIFO-equivalent Batch action.
- Primary evaluation: 4,401/304,573 were true choices
  (1.44%); 300,172 were forced and 8,211
  contained a duplicate action.
- Previous training created 48,260 transitions; the new run created 742.
  Approximately 98.46% of the previous transition volume did not survive
  canonical decision cleanup. Forced-event reward was retained between consecutive true
  decisions and in the final truncated interval.

## B. Invalid-action mass

Mean pre-mask invalid mass on true primary decisions is 32.50%, down from the previous
94.67%. Therefore most of the old invalid-mass anomaly came from single-action pseudo-decisions,
although the remaining 32.50% is still nontrivial.

## C-E. Does the Actor use action-specific risk?

No reliable evidence. ResNet Batch probability fell only 1.03% when bypass slack
changed from 0.18s to 0.01s (previously about 1 percentage point). Adding a second bypassed
task and making one risky changed it by 1.07%; the symmetric BERT test changed by
2.40%. On T4, where service time is longer and safety margin smaller, ResNet Batch
probability changed by +0.29%, the wrong direction. At negative ResNet safety margin
the policy still assigned 81.41% to Batch.

| test | gpu_type | fifo_probability | resnet_probability | bert_probability | resnet_bypass_count | resnet_batch_service_time | resnet_min_post_action_slack | bert_bypass_count | bert_batch_service_time | bert_min_post_action_slack |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A_B_resnet_slack_0.18 | A100 | 0.175544 | 0.824456 | 0.000000 | 1 | 0.036000 | 0.144000 | 0 | 0.064000 | nan |
| A_B_resnet_slack_0.10 | A100 | 0.180374 | 0.819626 | 0.000000 | 1 | 0.036000 | 0.064000 | 0 | 0.064000 | nan |
| A_B_resnet_slack_0.06 | A100 | 0.183057 | 0.816943 | 0.000000 | 1 | 0.036000 | 0.024000 | 0 | 0.064000 | nan |
| A_B_resnet_slack_0.03 | A100 | 0.184570 | 0.815430 | 0.000000 | 1 | 0.036000 | -0.006000 | 0 | 0.064000 | nan |
| A_B_resnet_slack_0.01 | A100 | 0.185873 | 0.814127 | 0.000000 | 1 | 0.036000 | -0.026000 | 0 | 0.064000 | nan |
| C_multi_safe | A100 | 0.173035 | 0.826964 | 0.000000 | 2 | 0.036000 | 0.144000 | 0 | 0.064000 | nan |
| C_multi_one_risky | A100 | 0.183728 | 0.816272 | 0.000000 | 2 | 0.036000 | -0.026000 | 0 | 0.064000 | nan |
| D_bert_safe | A100 | 0.527921 | 0.000000 | 0.472079 | 0 | 0.036000 | nan | 1 | 0.064000 | 0.116000 |
| D_bert_risky | A100 | 0.551912 | 0.000000 | 0.448088 | 0 | 0.036000 | nan | 1 | 0.064000 | -0.054000 |
| E_gpu_A100 | A100 | 0.175544 | 0.824456 | 0.000000 | 1 | 0.036000 | 0.144000 | 0 | 0.064000 | nan |
| E_gpu_T4 | T4 | 0.172675 | 0.827325 | 0.000000 | 1 | 0.070000 | 0.110000 | 0 | 0.120000 | nan |
| F_both_batches | A100 | 0.235990 | 0.511902 | 0.252108 | 3 | 0.036000 | 0.144000 | 4 | 0.064000 | 0.116000 |

## F. Bypassed-task violation

Versus Previous PPO, bypassed-task violation decreased by an average 5.37%
over the six primary cells, with paired 95% CI excluding zero in 2/6 cells. This is
a partial improvement, not a reliable safety repair: absolute primary-cell values remain about
7.3%-61.1%, and true-decision Reorder rate remains 59.90%, so the gain was not obtained
by disabling Reorder.

## G-H. Max wait and Safe Heuristic

Max task wait improved by 8.69ms on average versus Previous PPO,
but remained +33.18ms worse on average than Safe Heuristic and was
significantly worse in 5/6 primary cells. New PPO also had
+20.90% higher bypass violation than Safe Heuristic on
average. The previous long-tail safety failure therefore did not disappear.

## I. Aggregate cost versus Previous PPO

Across primary cells, New minus Previous PPO averaged:

- SLO goodput: -3.002 tasks/s
- overall violation: +1.05%
- P99 E2E: +2.57ms
- mean queue length: +0.030
- starvation-threshold count: +30.75

Thus the partial bypass-tail improvement cost measurable aggregate performance.

## J. Net benefit versus FIFO

Net benefit is retained. Across primary cells, New minus FIFO averaged
+10.228 tasks/s goodput, -3.49% violation,
-14.00ms P99 and -0.130 mean queue length.
The continuous 260/280/300 paired tables are in `paired_fifo.csv`.

## Training and failure diagnosis

Validation return selected checkpoint 20, not the final checkpoint. True-decision entropy
remained roughly 0.46-0.70, but only 742 policy samples were available after cleanup.
Critic explained variance stayed noisy and frequently negative, while value loss remained
large. The explicit representation was present, yet the trained policy barely responded to
risk and continued high-probability Reorder at negative margins. This points to severe true-
decision sample scarcity plus possible temporal/action-specific credit-assignment limitation;
it does not justify changing Reward in this round.

Because safety representation did not produce strong sensitivity, long-tail safety still fails,
and Safe Heuristic remains materially safer, `READY_FOR_JOINT_ROUTING_QUEUE_RL=False`.

## Primary paired New-PPO minus Previous-PPO

| scenario | arrival_rate_tasks_per_second | metric | mean_paired_difference | ci95_paired_difference |
| --- | --- | --- | --- | --- |
| static | 260 | slo_goodput | -0.590000 | 1.298523 |
| static | 260 | violation_rate | 0.002204 | 0.004931 |
| static | 260 | p99_e2e | 0.000088 | 0.001882 |
| static | 260 | mean_queue_length | 0.007855 | 0.014521 |
| static | 260 | bypassed_task_violation_rate | -0.064329 | 0.124766 |
| static | 260 | max_task_wait | -0.001921 | 0.018219 |
| static | 260 | p95_bypassed_wait | -0.013160 | 0.010505 |
| static | 260 | max_bypassed_wait | -0.012800 | 0.011973 |
| static | 260 | starvation_count | 1.300000 | 4.225765 |
| static | 280 | slo_goodput | -2.210000 | 1.410786 |
| static | 280 | violation_rate | 0.007882 | 0.005061 |
| static | 280 | p99_e2e | 0.003083 | 0.002032 |
| static | 280 | mean_queue_length | 0.020667 | 0.018534 |
| static | 280 | bypassed_task_violation_rate | -0.014890 | 0.111092 |
| static | 280 | max_task_wait | -0.011871 | 0.020497 |
| static | 280 | p95_bypassed_wait | -0.000980 | 0.004046 |
| static | 280 | max_bypassed_wait | -0.017800 | 0.025301 |
| static | 280 | starvation_count | 14.800000 | 9.270215 |
| static | 300 | slo_goodput | -3.585000 | 2.750760 |
| static | 300 | violation_rate | 0.011935 | 0.009174 |
| static | 300 | p99_e2e | 0.001760 | 0.001404 |
| static | 300 | mean_queue_length | 0.031577 | 0.022768 |
| static | 300 | bypassed_task_violation_rate | -0.059537 | 0.045795 |
| static | 300 | max_task_wait | -0.017227 | 0.023435 |
| static | 300 | p95_bypassed_wait | -0.008120 | 0.012300 |
| static | 300 | max_bypassed_wait | -0.039000 | 0.016957 |
| static | 300 | starvation_count | 32.300000 | 17.843056 |
| combined | 260 | slo_goodput | -1.555000 | 2.742501 |
| combined | 260 | violation_rate | 0.005989 | 0.010544 |
| combined | 260 | p99_e2e | 0.001184 | 0.003481 |
| combined | 260 | mean_queue_length | 0.016712 | 0.021930 |
| combined | 260 | bypassed_task_violation_rate | -0.129264 | 0.120894 |
| combined | 260 | max_task_wait | -0.002414 | 0.032314 |
| combined | 260 | p95_bypassed_wait | -0.008910 | 0.016689 |
| combined | 260 | max_bypassed_wait | -0.030600 | 0.043083 |
| combined | 260 | starvation_count | 10.200000 | 17.819941 |
| combined | 280 | slo_goodput | -4.965000 | 1.942267 |
| combined | 280 | violation_rate | 0.017737 | 0.007000 |
| combined | 280 | p99_e2e | 0.003905 | 0.002809 |
| combined | 280 | mean_queue_length | 0.045131 | 0.016687 |
| combined | 280 | bypassed_task_violation_rate | -0.018191 | 0.033987 |
| combined | 280 | max_task_wait | -0.018436 | 0.039428 |
| combined | 280 | p95_bypassed_wait | -0.010330 | 0.019591 |
| combined | 280 | max_bypassed_wait | -0.044200 | 0.036006 |
| combined | 280 | starvation_count | 30.600000 | 21.406696 |
| combined | 300 | slo_goodput | -5.105000 | 3.537154 |
| combined | 300 | violation_rate | 0.017089 | 0.011830 |
| combined | 300 | p99_e2e | 0.005375 | 0.003642 |
| combined | 300 | mean_queue_length | 0.057621 | 0.029538 |
| combined | 300 | bypassed_task_violation_rate | -0.036094 | 0.061184 |
| combined | 300 | max_task_wait | -0.000254 | 0.035978 |
| combined | 300 | p95_bypassed_wait | -0.015205 | 0.017183 |
| combined | 300 | max_bypassed_wait | -0.017600 | 0.048929 |
| combined | 300 | starvation_count | 95.300000 | 43.859280 |

## Primary paired New-PPO minus Safe Heuristic

| scenario | arrival_rate_tasks_per_second | metric | mean_paired_difference | ci95_paired_difference |
| --- | --- | --- | --- | --- |
| static | 260 | slo_goodput | -0.535000 | 1.102111 |
| static | 260 | violation_rate | 0.002002 | 0.004141 |
| static | 260 | p99_e2e | -0.000190 | 0.001918 |
| static | 260 | mean_queue_length | 0.004645 | 0.012112 |
| static | 260 | bypassed_task_violation_rate | 0.048333 | 0.060123 |
| static | 260 | max_task_wait | 0.005235 | 0.012528 |
| static | 260 | p95_bypassed_wait | -0.003640 | 0.012672 |
| static | 260 | max_bypassed_wait | -0.005200 | 0.016412 |
| static | 260 | starvation_count | 0.000000 | 3.961192 |
| static | 280 | slo_goodput | -0.320000 | 2.514858 |
| static | 280 | violation_rate | 0.001155 | 0.008960 |
| static | 280 | p99_e2e | 0.001405 | 0.002477 |
| static | 280 | mean_queue_length | 0.007356 | 0.020509 |
| static | 280 | bypassed_task_violation_rate | 0.290766 | 0.080609 |
| static | 280 | max_task_wait | 0.017852 | 0.016134 |
| static | 280 | p95_bypassed_wait | 0.012360 | 0.010000 |
| static | 280 | max_bypassed_wait | 0.009600 | 0.010530 |
| static | 280 | starvation_count | 4.700000 | 11.122714 |
| static | 300 | slo_goodput | -2.000000 | 3.295075 |
| static | 300 | violation_rate | 0.006684 | 0.010993 |
| static | 300 | p99_e2e | 0.000335 | 0.003181 |
| static | 300 | mean_queue_length | 0.005938 | 0.033054 |
| static | 300 | bypassed_task_violation_rate | 0.258152 | 0.044894 |
| static | 300 | max_task_wait | 0.028479 | 0.017910 |
| static | 300 | p95_bypassed_wait | 0.000230 | 0.003390 |
| static | 300 | max_bypassed_wait | 0.015600 | 0.015272 |
| static | 300 | starvation_count | 16.700000 | 39.305102 |
| combined | 260 | slo_goodput | 2.110000 | 1.517190 |
| combined | 260 | violation_rate | -0.008094 | 0.005834 |
| combined | 260 | p99_e2e | -0.005688 | 0.002111 |
| combined | 260 | mean_queue_length | -0.022532 | 0.017602 |
| combined | 260 | bypassed_task_violation_rate | 0.246186 | 0.082505 |
| combined | 260 | max_task_wait | 0.036927 | 0.025945 |
| combined | 260 | p95_bypassed_wait | 0.026490 | 0.018368 |
| combined | 260 | max_bypassed_wait | 0.039200 | 0.028181 |
| combined | 260 | starvation_count | -28.900000 | 15.435653 |
| combined | 280 | slo_goodput | 2.475000 | 4.223687 |
| combined | 280 | violation_rate | -0.008771 | 0.015107 |
| combined | 280 | p99_e2e | -0.007532 | 0.008299 |
| combined | 280 | mean_queue_length | -0.028567 | 0.044651 |
| combined | 280 | bypassed_task_violation_rate | 0.233266 | 0.062581 |
| combined | 280 | max_task_wait | 0.049818 | 0.025312 |
| combined | 280 | p95_bypassed_wait | 0.008910 | 0.012108 |
| combined | 280 | max_bypassed_wait | 0.036000 | 0.027203 |
| combined | 280 | starvation_count | -69.700000 | 66.796953 |
| combined | 300 | slo_goodput | 6.580000 | 4.176888 |
| combined | 300 | violation_rate | -0.021749 | 0.013741 |
| combined | 300 | p99_e2e | -0.019245 | 0.007143 |
| combined | 300 | mean_queue_length | -0.098691 | 0.048051 |
| combined | 300 | bypassed_task_violation_rate | 0.177425 | 0.055899 |
| combined | 300 | max_task_wait | 0.060749 | 0.027642 |
| combined | 300 | p95_bypassed_wait | 0.031055 | 0.015378 |
| combined | 300 | max_bypassed_wait | 0.071800 | 0.027875 |
| combined | 300 | starvation_count | -157.100000 | 72.238906 |

## Stop

No Reward/mask safety rule, Global PPO, joint training, counterfactual reward, constrained RL,
MSL, or formal frozen-test evaluation was added. The experiment stops here.
