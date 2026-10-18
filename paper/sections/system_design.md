# System Design

## Overview

We study online routing and batching for inference tasks in a heterogeneous, geographically distributed compute system. A task \(j\) arrives at time \(a_j\), has type \(\tau_j\), and carries an end-to-end service-level objective (SLO) \(D_j\). Each compute node \(i\) belongs to a center \(c(i)\), has a GPU type \(g_i\), and maintains a local queue. A decision is made at every task arrival: the global scheduler assigns the task to one compatible node. The task then incurs center-dependent network delay before entering that node's queue. Whenever the node becomes idle, a local controller chooses the next execution unit. All tasks in an execution unit have the same type; the unit contains either one task or a supported batch. The completion time \(f_j\) includes network transit, queueing, and GPU execution, so task \(j\) meets its SLO when \(f_j-a_j \leq D_j\).

The design has three components. A batch-aware proximal policy optimization (PPO) actor selects a node using the current task and system state. A deadline-conscious local controller forms homogeneous batches when reordering does not create immediate deadline risk for bypassed tasks. Finally, an inference-time gate checks the PPO choice against SLO-normalized committed backlog and, when necessary, substitutes a batch-aware greedy choice. The global actor and local controller operate at different decision points: the actor can account for tasks already in network transit, whereas the local controller can batch only tasks that have reached the node queue.

For task type \(\tau\), GPU type \(g\), and batch size \(b\), let \(T(\tau,g,b)\) denote the profiled GPU service time. The simulated execution time is \(T(\tau,g,b)m_i(t_s)\), where \(m_i(t_s)\) is the node slowdown factor at compute start \(t_s\). The network delay is fixed when a task is dispatched. This separation lets routing react to current network and compute conditions while preserving an explicit account of work already assigned to each node.

## Global Batch-Aware Routing

The routing observation contains one feature vector \(x_i(j,t)\) per node and a validity mask for task-node compatibility. The 30 features per node describe five groups: the arriving task's type and SLO; the node's GPU type, current network delay, and slowdown; queue depth, busy status, remaining execution time, and committed backlog; same-type tasks waiting locally or in transit and whether a full batch is available; and profile-based estimates of singleton and batch service times, batch savings, and completion slack. In-flight same-type counts matter because a task assigned to a node has already consumed future capacity even though it is not yet eligible for local batching. The actor uses current-state features only; it does not receive future arrivals or disturbance traces.

We define committed backlog \(B_i(t)\) as the estimated time required to clear work already assigned to node \(i\): the remaining time of its running execution unit, estimated singleton service times for delivered queued tasks, and service estimates recorded for in-flight tasks. Queued work uses the node's current slowdown, while each in-flight estimate is recorded at dispatch. This is a routing estimate, not the exact completion time under future batching. In particular, its singleton queue estimate can exceed the time later spent on full batches.

The actor applies the same multilayer perceptron to every node vector and maps each embedding to a scalar logit. A masked softmax over these logits gives the routing distribution

\[
\pi_\theta(i\mid j,s_t)
=\frac{\exp(\ell_\theta(x_i(j,t)))}
{\sum_{k\in\mathcal V_j}\exp(\ell_\theta(x_k(j,t)))},
\qquad i\in\mathcal V_j.
\]

Here \(\mathcal V_j\) is the set of nodes capable of executing task \(j\). The critic receives the concatenated node features and seven system-level features describing unfinished and waiting work, aggregate committed backlog, busy fraction, maximum network delay, maximum slowdown, and progress through the rollout. The shared actor scorer makes each node's logit depend on the same feature-to-score mapping; the critic retains the full system view for value estimation.

## Deadline-Conscious Local Batching

At each GPU-ready event, the local controller can serve the FIFO head or extract the earliest full homogeneous batch of either supported task type from the delivered queue. The FIFO action may itself execute a full batch when the queue begins with enough consecutive same-type tasks. A reorder action takes the first \(B\) queued tasks of a selected type, with \(B=4\) in our implementation, and temporarily bypasses earlier tasks of other types.

For a candidate batch \(C\), let \(P(C)\) be the tasks it would bypass. The controller estimates the candidate's execution time as \(S_C=T(\tau_C,g_i,B)m_i(t)\). It permits reordering only if every bypassed task \(q\) has more remaining end-to-end slack than this execution time:

\[
\min_{q\in P(C)}\left(a_q+D_q-t\right)>S_C.
\]

The condition is vacuously satisfied when no task is bypassed. Among admissible candidates, the controller chooses the largest profiled compute saving, \(\max\{0,BT(\tau_C,g_i,1)-T(\tau_C,g_i,B)\}\); it breaks ties by the oldest same-type queue wait and then a fixed task-type order. If no reorder candidate passes the check, it serves the FIFO head. The test only limits the immediate delay introduced by this one batch. It does not guarantee that all queued tasks will meet their SLOs, since their prior waiting time, subsequent queue evolution, and execution times still matter.

## SLO-Normalized Backlog Gate

At deployment, the routing policy first samples a valid node \(i_{\mathrm{PPO}}\). The gate computes its normalized committed backlog for the arriving task,

\[
r_i(j,t)=\frac{B_i(t)}{D_j},
\qquad
\mathcal S_j(t)=\{i\in\mathcal V_j:r_i(j,t)<1\}.
\]

If \(i_{\mathrm{PPO}}\in\mathcal S_j(t)\), the sampled action is executed. Otherwise, the gate chooses the lowest-cost node in \(\mathcal S_j(t)\) according to a batch-aware greedy score. If this set is empty, it applies the same greedy rule across all valid nodes. Thus, the threshold is one task-SLO window of estimated committed work; a node exactly at the threshold is excluded from the admissible set.

The greedy score combines current network delay \(d_{c(i)}(t)\), committed backlog, estimated singleton service time \(\hat T_i(j,t)\), and a prospective batching credit:

\[
C_i(j,t)=d_{c(i)}(t)+B_i(t)+\hat T_i(j,t)
-\min\!\left(\frac{n_i^{\mathrm{wait}}(\tau_j)+n_i^{\mathrm{flight}}(\tau_j)+1}{B},1\right)
\max\!\left(0,T(\tau_j,g_i,1)-\frac{T(\tau_j,g_i,B)}{B}\right).
\]

Here the two counts represent same-type tasks already waiting at the node and in transit to it. The credit increases as the arriving task brings the committed same-type population closer to a full batch. Ties are resolved by node identifier. The gate's enforced rule uses only normalized backlog; other logged risk quantities, including a quadratic backlog-drift diagnostic, do not reject actions in the evaluated configuration. We therefore interpret the gate as a conservative routing heuristic rather than a formal stability or deadline guarantee.

## Training and Execution

Global routing is trained at arrival events while the local batching rule remains fixed. Let \(H(t)\) be accumulated holding cost, the time integral of unfinished measurement tasks, and let \(M(t)\) be the number of missed deadlines. For consecutive routing decisions at times \(t_k\) and \(t_{k+1}\), the reward is

\[
R_k=-\alpha[H(t_{k+1})-H(t_k)]
-\beta[M(t_{k+1})-M(t_k)].
\]

Since arrivals are not evenly spaced, the PPO trainer uses \(\gamma_k=\exp(-\rho\Delta t_k)\) and \(\lambda_k=\lambda^{\Delta t_k/T_0}\), where \(\Delta t_k=t_{k+1}-t_k\) and \(T_0\) is the advantage-decay time unit. Generalized advantage estimation uses these factors at each event and bootstraps the critic value at a truncated rollout boundary. The actor is updated with PPO's clipped objective. The normalized-backlog gate is applied only when evaluating or deploying a trained actor; it does not alter the training rewards, actions, or model parameters. This separation allows the contribution of the learned router and the inference-time intervention to be measured independently.