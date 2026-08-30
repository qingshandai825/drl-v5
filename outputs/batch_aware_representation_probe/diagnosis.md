# Batch-aware Node-wise Representation Probe Diagnosis

## 结论

`READY_FOR_BATCH_PPO=False`

本轮只训练监督 action-ranking probe；没有训练或修改 PPO，没有修改 Reward、baseline、
Batch FIFO 执行器、网络交付或 workload/topology。Oracle 的 `lambda_batch=1.0`。

## A. 是否理解 FIFO 尾部连续同类型任务？

tail direction consistency = 0.3220；
tail=3 相对 tail=0 的平均目标节点概率变化为
-0.004709。

## B. 是否理解 Batch-4 机会？

监督标签显式使用 `max(post_dispatch_tail_fill_ratio, batch-aware potential)` 与
`T1 - T4/4`。模型是否稳定学会该关系由 tail/inflight sensitivity 与 switch 指标共同判断；
inflight direction consistency = 0.1960。

## C. 是否盲目追求 Batch？

Oracle 始终以 `base_cost - estimated_batch_benefit` 排序，Batch 收益不能覆盖更大的
network/backlog/service 成本。真实 tail-3 高成本 vs tail-0 低成本 cases=140，模型选择低成本节点的比例=1.0000。每个 state 的所有候选节点成本分解已保存到压缩 CSV；未改变
FIFO 或主动等待规则。

## D. 是否同时理解 backlog / network / slowdown？

- backlog consistency: 1.0000
- network consistency: 0.9720
- slowdown consistency: 0.9070

## E. action-switch 是否可靠？

overall successful switch ratio = 0.6915
（oracle switch cases = 2000）。

## F. action label 是否塌缩？

最大单节点 label ratio = 0.3267；按预设 0.80 诊断线，
label collapse = False。完整分布见 `oracle_label_distribution.csv`。

## G. 数据集是否覆盖场景和负载？

数据覆盖 static/network/compute/combined × 0.60/0.80/0.95/1.00，train/validation/test
使用严格不同的 trace seeds；未使用 formal frozen-test seeds 100001..100010。

## H. 是否进入 Batch PPO？

门槛为 test top1≥0.90、top2≥0.98、tail/network/slowdown/backlog 方向一致率均≥0.95、
overall switch≥0.85。实测 test top1=0.9919，
top2=0.9996，因此 `READY_FOR_BATCH_PPO=False`。

本轮在此停止，不自动接入 PPO 或进入正式实验。
