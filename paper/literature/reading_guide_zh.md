# 推理调度论文：中文阅读与引用指南

核查日期：2026-10-06。对应项目：drl-v5。

## 1. 先确定核心文献，再写正文

你的思路是合适的。先阅读与你的系统最接近的研究，可以帮助确定问题背景、已有设计和可检验的差异，再围绕自己的实现与实验组织中文正文。

这里建立的是 **17 篇候选文献的核心池**，最终参考文献应随着具体论述调整。纳入文献池并不意味着每篇都必须引用，也不意味着已经证明论文的创新性。引用应连接三项内容：

> 要写的具体论述 → 原论文中的章节或实验 → 本项目中对应的设计或证据。

参考文献解释已有知识与方法来源；自己的代码和实验支持自己的性能结论。其他论文报告的收益不能用来证明本项目有效。

### 本项目的定位

根据当前实现，本项目研究的是：具有端到端时延目标的、异构多计算中心环境中的在线多模型推理调度。现有模拟包括三个计算中心、九个 GPU 节点、两类任务、单任务或四任务同类型批次，以及网络时延变化和计算减速。

当前设计组合为：全局 PPO 节点路由、本地截止时间裕量检查下的组批重排、推理阶段的 SLO 归一化积压门控和贪心回退。全局观测包括已经分配、尚在网络传输中的任务。基础服务时间来自项目配置，不能表述为已经在真实 A100/T4 上测得的性能。

**可继续研究的论文问题（本指南的推断，尚非确认的创新点）：**

在网络与计算性能发生变化时，批处理感知路由、在途任务观测和推理阶段积压门控如何影响按时完成吞吐、尾时延与积压？各模块的收益、代价和适用负载范围是什么？

该定位依据本项目实现及最终评估报告。现有最终测试在 240、260、280 tasks/s 通过项目预设判据，300 tasks/s 未通过；门控相对原始 PPO 也存在按时完成吞吐的代价。这些边界应保留在论文中。

项目证据：

- [全局 PPO 策略](D:/java/develop/drl-v5/src/policies/global_batch_aware_ppo.py)
- [本地重排策略](D:/java/develop/drl-v5/src/policies/safe_batch_reorder.py)
- [门控与回退](D:/java/develop/drl-v5/src/policies/queue_lyapunov_safety_filter.py)
- [训练器](D:/java/develop/drl-v5/src/rl/global_batch_aware_ppo_trainer.py)
- [最终多负载评估](D:/java/develop/drl-v5/outputs/global_ppo_final_combined_load_benchmark/report.md)

## 2. 阅读路线

第一轮不必同时读完 17 篇。按以下顺序建立概念：

| 顺序 | 文献 | 先理解什么 | 优先阅读位置 |
|---|---|---|---|
| 1 | R02 Clipper | 组批为何提高效率，又为何增加等待 | §4.3、§4.3.1、§4.3.2 |
| 2 | R03 Nexus | 全局调度与批处理之间的关系 | §4–§6 |
| 3 | R04 Clockwork | SLO、尾时延、goodput 如何共同评价系统 | §4、§6.1 |
| 4 | R13 Adaptive Inference Batching | PPO、多 GPU、组批和模拟已有多大重合 | §3–§5，特别是 §5.4 |
| 5 | R17 ASET | 网络与计算权衡、强化学习动作的粒度 | §III、§IV |
| 6 | R10 Shielding | 动作干预与形式化安全保证的区别 | Shielded Reinforcement Learning 等方法部分 |

R13、R17 本次按预印本记录，不能与已核实正式发表的会议或期刊论文混同。预印本仍可能与本项目直接重合，应认真比较。

可以先浏览 R01 综述的 §2.1.2 和 §4，建立术语地图。写训练方法时补读 R08 PPO、R09 GAE。正式确定相关工作和贡献前，优先补齐 **R14 Coinf 与 R11 DRS 的全文**；目前对这两篇只核实到摘要。

每篇第一遍按“摘要 → 引言 → 架构/动作定义 → 实验设置 → 局限”阅读，第二遍再查与你设计直接有关的公式和章节。阅读目标是能解释它解决什么、采取什么动作、依赖什么假设、用什么指标验证。

## 3. 核心文献池

阅读状态含义：

- **正文选读**：本次取得正文，阅读了下面列出的相关章节；并非声称逐字通读整篇。
- **摘要核实**：只读取明确的作者/出版方摘要或出版方登记的摘要，不能据此补全算法细节。
- **书目核实**：身份或出版信息已确认，正文尚未阅读。

### R01｜领域地图

**Deep Learning Workload Scheduling in GPU Datacenters: A Survey** — Zhisheng Ye et al., ACM Computing Surveys, 2024。

- 来源：[正式出版记录](https://doi.org/10.1145/3638757)；[作者提供的正文](https://yezhisheng.me/publication/survey/survey.pdf)。
- 阅读状态：正文选读，§2.1.2 推理工作负载、§4 推理调度。
- 用途：建立 GPU 调度与推理服务的分类，帮助筛选原始研究。
- 对照边界：综述不能代替具体系统论文证明某个机制或数值收益。作者 PDF 封面的年份/卷号与最终出版信息不同，BibTeX 使用正式 2024 年记录。
- 阅读问题：训练任务调度与低时延推理请求调度的目标、时间尺度分别是什么？
- 引用键：Ye2024deep。

### R02｜批处理与等待时延

**Clipper: A Low-Latency Online Prediction Serving System** — Daniel Crankshaw et al., NSDI 2017，613–627。

- 来源：[官方记录](https://www.usenix.org/conference/nsdi17/technical-sessions/presentation/crankshaw)；[正文](https://www.usenix.org/system/files/conference/nsdi17/nsdi17-crankshaw.pdf)。
- 阅读状态：正文选读，§4.3–§4.3.2。
- 用途：解释自适应组批、吞吐收益和时延约束之间的关系。
- 项目对照：Clipper 会调整批大小并讨论延迟组批；本项目只支持批大小 1/4，在 GPU 可执行时从已到达队列选择，不包含为了凑满批次主动等待的动作。
- 阅读问题：等更多请求来形成大批次，会把哪部分时延增加到请求上？
- 引用键：Crankshaw2017clipper。

### R03｜最接近的经典系统工作之一

**Nexus: A GPU Cluster Engine for Accelerating DNN-Based Video Analysis** — Haichen Shen et al., SOSP 2019，322–337。

- 来源：[正式记录](https://doi.org/10.1145/3341301.3359658)；[作者正文](https://yuchenjin.github.io/papers/sosp19-Nexus.pdf)。
- 阅读状态：正文选读，§4、§5、§6，特别是批处理感知调度与请求分发。
- 用途：支持“请求分发、资源安排与组批机会需要共同考虑”的背景，作为系统架构比较对象。
- 项目对照：Nexus 包含跨周期的模型资源安排；本项目节点/可执行关系预先配置，全局 PPO 在逐任务到达时选节点，本地启发式决定执行批次。
- 阅读问题：全局把同类请求分散或集中后，本地可形成的批次会怎样变化？
- 引用键：Shen2019nexus。

### R04｜SLO、尾时延与按时完成吞吐

**Serving DNNs like Clockwork: Performance Predictability from the Bottom Up** — Arpan Gujarati et al., OSDI 2020，443–462。

- 来源：[官方记录](https://www.usenix.org/conference/osdi20/presentation/gujarati)；[正文](https://www.usenix.org/system/files/osdi20-gujarati.pdf)。
- 阅读状态：正文选读，§4 系统设计、§6.1 评价，goodput 定义位于正式页码 452。
- 用途：支持同时关注时延约束、尾时延和按时完成请求量。该文 goodput 排除超时及迟于目标 SLO 的响应；比较时还需对齐单位与测量窗口。
- 项目对照：Clockwork 依赖对执行的可预测性与主动安排，可拒绝/中止不能按计划处理的请求；本项目的环境变化、排队与回退机制不同。
- 阅读问题：吞吐很高但大量请求超时，是否代表服务效果好？
- 引用键：Gujarati2020serving。

### R05｜画像、模拟与系统验证

**InferLine: Latency-Aware Provisioning and Scaling for Prediction Serving Pipelines** — Daniel Crankshaw et al., SoCC 2020，477–491。

- 来源：[正式出版记录](https://doi.org/10.1145/3419111.3421285)；[早期作者预印本](https://arxiv.org/abs/1812.01776)。
- 阅读状态：正式版书目核实；正文选读的是早期预印本 §4.1、§4.2、§5，其标题为 *InferLine: ML Prediction Pipeline Provisioning and Management for Tight Latency Objectives*。正式 PDF 本次未成功读取，不能把早期版的章节定位写成正式版定位。
- 用途：参考“执行画像 → 离散事件估计 → 资源配置”的研究方式。
- 项目对照：它研究推理流水线的资源供给与扩缩容；本项目研究固定节点上的在线路由。本文使用画像和估计器，不能据此替本项目的合成服务时间证明真实性。
- 阅读问题：模拟器参数来自何处，预测或仿真结果如何用实测验证？
- 引用键：Crankshaw2020inferline。引用具体早期版方法前应核对正式版是否保留。

### R06｜异构推理服务的另一类决策

**INFaaS: Automated Model-less Inference Serving** — Francisco Romero et al., USENIX ATC 2021，397–411。

- 来源：[官方记录](https://www.usenix.org/conference/atc21/presentation/romero)；[正文](https://www.usenix.org/system/files/atc21-romero.pdf)。
- 阅读状态：正文选读，§3、§4.1。
- 用途：介绍基于需求、硬件与模型性能信息的推理分发。
- 项目对照：INFaaS 可选择模型变体和工作节点并管理资源；本项目任务模型固定，没有准确率约束、模型变体选择或扩缩容。
- 阅读问题：选择“哪个模型变体”和选择“哪台节点”会改变哪些优化目标？
- 引用键：Romero2021infaas。

### R07｜学习调度的系统方法

**Learning Scheduling Algorithms for Data Processing Clusters**（Decima）— Hongzi Mao et al., SIGCOMM 2019，270–288。

- 来源：[作者项目页](https://web.mit.edu/decima/)；[正文](https://arxiv.org/pdf/1810.01963)；[正式记录](https://doi.org/10.1145/3341302.3342080)。
- 阅读状态：正文选读，§5.1–§5.3。
- 用途：参考调度状态表达、策略学习、持续到达工作负载与时间相关奖励的设计。
- 项目对照：它调度 Spark 数据处理 DAG 与执行器，采用图表示；本项目为推理请求选 GPU 节点，共享 MLP 评分，并用 PPO。不能把 Decima 写成直接的 PPO 推理调度前作。
- 阅读问题：相邻决策间隔不同，会怎样影响“每一步奖励”的意义？
- 引用键：Mao2019learning。

### R08｜PPO 原始算法

**Proximal Policy Optimization Algorithms** — John Schulman et al., 2017，arXiv:1707.06347。

- 来源：[作者预印本](https://arxiv.org/abs/1707.06347)。
- 阅读状态：正文选读，§3 截断目标、§5 算法。
- 用途：归属 PPO 更新方法；说明本项目采用的截断代理目标。
- 项目对照：原论文没有验证本项目的推理路由收益，也没有定义本项目的节点特征与门控。
- 阅读问题：PPO 的概率比值与截断目标限制了什么？
- 引用键：Schulman2017proximal。按预印本引用，不能填写未经确认的会议。

### R09｜GAE 原始方法

**High-Dimensional Continuous Control Using Generalized Advantage Estimation** — John Schulman et al., ICLR 2016。

- 来源：[作者论文记录](https://arxiv.org/abs/1506.02438)；[正文](https://arxiv.org/pdf/1506.02438)。
- 阅读状态：正文选读，§3；正文会议标头核实 ICLR 2016，arXiv 最初上传于 2015。
- 用途：归属广义优势估计及偏差—方差权衡。
- 项目对照：按事件间隔计算 gamma、lambda 是本项目对优势估计的适配，不能把当前连续时间公式直接称为原论文公式。
- 阅读问题：lambda 越接近 1，哪些误差来源的影响会发生变化？
- 引用键：Schulman2016high。

### R10｜动作干预的概念与保证边界

**Safe Reinforcement Learning via Shielding** — Mohammed Alshiekh et al., AAAI 2018。

- 来源：[官方记录与正文入口](https://ojs.aaai.org/index.php/AAAI/article/view/11797)。
- 阅读状态：正文选读，Shielded Reinforcement Learning 与 shield 构造相关部分。
- 用途：讨论学习动作在执行前接受外部检查/修正这一方法类别，以及保证所需的假设。
- 项目对照：该文根据形式化规格与抽象模型构造 shield。本项目的积压阈值与贪心回退属于启发式干预，不能沿用其形式化保证，也不能仅凭相似性声称当前实现直接派生自该文。
- 阅读问题：一个经验阈值和一个能证明满足规格的 shield，分别需要什么证据？
- 引用键：Alshiekh2018safe。

### R11｜重要近作：资源与组批联合优化

**Joint Optimization of Resource Allocation and Request Batching for Multi-Tenant Inference Serving on GPU**（DRS）— Yuning Zhang et al., IEEE TPDS 37(1), 2026，287–303。

- 来源：[正式记录](https://doi.org/10.1109/TPDS.2025.3627574)；[IEEE 文献页](https://ieeexplore.ieee.org/document/11223102)。
- 阅读状态：摘要核实；完整方法正文尚未读取。2025 年在线发表、2026 年编入卷期，BibTeX 采用 2026。
- 用途：说明强化学习结合推理资源分配与请求组批已有研究。
- 摘要可确认的对照：采用 DDPG，面向单 GPU 上多租户空间资源分配与组批，关注 makespan/JCT；本项目的跨节点路由与端到端 SLO 评价不同。
- 待核实：具体状态/动作、时变环境、约束机制及实验协议。不能根据摘要断言它没有某种机制。
- 引用键：Zhang2026joint。

### R12｜异构 GPU 与网络也已有相关系统

**PPipe: Efficient Video Analytics Serving on Heterogeneous GPU Clusters via Pool-Based Pipeline Parallelism** — Z. Jonny Kong et al., USENIX ATC 2025，679–698。

- 来源：[官方记录](https://www.usenix.org/conference/atc25/presentation/kong)；[正文](https://www.usenix.org/system/files/atc25-kong.pdf)。
- 阅读状态：正文选读，§5.4 基于资源预留的自适应组批、§7 评价。
- 用途：比较异构 GPU、组批与网络资源的系统级安排。
- 项目对照：它使用按模型层组织的流水线，并预留 GPU 和网络资源；本项目把任务视为单阶段服务，不做模型切分或带宽预留。
- 阅读问题：固定的中心网络时延参数，和可竞争/可预留的网络带宽模型，表达的系统问题有何不同？
- 引用键：Kong2025ppipe。

### R13｜最直接的重合预印本之一

**Adaptive Inference Batching using Policy Gradients** — Ruslan Sharifullin, 2026，arXiv:2607.05272。

- 来源：[作者预印本](https://arxiv.org/abs/2607.05272)；[正文](https://arxiv.org/pdf/2607.05272)。
- 阅读状态：正文选读，§3–§5；按 2026-07-06 的 v1 预印本记录，未确认正式发表。
- 用途：检验“模拟器 + 多 GPU + 策略梯度/PPO + 推理组批”这一组合的已有工作。
- 项目对照：该文联合选择 GPU 和批大小，包含等待动作；§5.4 明确假定无网络时延、给定批大小时执行时间确定。本项目逐到达路由，组批由本地启发式执行，并测试网络/计算扰动与推理门控。
- 结果阅读边界：主要报告包含多项因素的奖励改进，不能把奖励提高直接解释为等幅吞吐提高；没有复现其结果。
- 阅读问题：把动作中的组批决策固定为本地规则后，路由策略的任务和比较基线是否改变？
- 引用键：Sharifullin2026adaptive。

### R14｜贡献判断前必须补齐的近作

**Coinf: QoS-aware DRL-based Inference Task Scheduling Framework with Batching Processing** — Guanglin Zhang et al., ACM TECS 25(1), 2026，1–20。

- 来源：[正式出版记录](https://doi.org/10.1145/3777373)。
- 阅读状态：摘要核实，读取的是出版方提交至 Crossref 的摘要；本次未成功访问完整正文。2025 年在线发表、2026 年卷期。
- 用途：这是 DRL、异构边缘推理、QoS 与组批直接结合的近作，确定相关工作与贡献时优先核对。
- 摘要可确认：利用 DRL 组织请求批次，并用回归模型预测端到端时延。
- 待核实：动作是否同时包含节点/批次选择，网络与计算变化如何建模，是否检查在途任务，是否有执行阶段回退。当前不能写“Coinf 不处理这些问题”。
- 引用键：Zhang2026coinf。

### R15｜扩展阅读：分布式 LLM 与时间尺度

**Temporal-Aware GPU Resource Allocation for Distributed LLM Inference via Reinforcement Learning**（TORTA）— Chengze Du et al., 2025，arXiv:2507.10259。

- 来源：[作者预印本](https://arxiv.org/abs/2507.10259)；[正文](https://arxiv.org/pdf/2507.10259)。
- 阅读状态：正文选读，§IV 框架、§V 资源安排；本次未确认正式发表。
- 用途：参考跨区域资源安排、需求预测与分层决策的研究方向。
- 项目对照：宏观区域资源决策与微观服务器匹配不同于本项目“全局节点路由 + 本地组批”；本项目不使用未来需求预测。
- 阅读问题：两套方法都称分层调度时，层级动作与时间尺度是否实际相同？
- 引用键：Du2025temporal。当前优先级低于直接的多模型推理组批工作。

### R16｜仅在理论讨论需要时阅读

**Stochastic Network Optimization with Application to Communication and Queueing Systems** — Michael J. Neely, 2010，专著。

- 来源：[原出版社简介](https://www.morganclaypoolpublishers.com/catalog_orig/product_info_products_id-134.html)；[现发行版 DOI](https://doi.org/10.1007/978-3-031-79995-2)。
- 阅读状态：书目与出版方简介核实，未阅读完整专著。
- 用途：后续若讨论 Lyapunov 函数、漂移与队列稳定性，可在阅读具体章节后引用。
- 项目对照：当前二次积压量是诊断量，不参与最终门控；没有从本项目的动作规则推出稳定性证明。参考这本书不能填补该证明。
- 版本说明：原版 DOI 为 10.2200/S00271ED1V01Y201006CNT007；Crossref 查询返回现发行版的 Springer 记录。BibTeX 使用后者，避免把两条作为两本不同书重复引用。
- 引用键：Neely2010stochastic。当前系统设计正文可以不引用。

### R17｜网络与计算权衡下的强化学习推理调度

**Scheduling Inference Workloads on Distributed Edge Clusters with Reinforcement Learning**（ASET）— Gabriele Castellano et al., 2023，arXiv:2301.13618。

- 来源：[作者预印本](https://arxiv.org/abs/2301.13618)；[正文](https://arxiv.org/pdf/2301.13618)。
- 阅读状态：正文选读，§III、§IV；本次按预印本记录，未确认对应正式出版版本。
- 用途：讨论分布式边缘推理中的网络与处理时间权衡，以及根据系统状态选择调度策略。
- 项目对照：其 DQN 动作是为接下来的时间窗选择一种分发策略，窗内按该策略处理请求；本项目 PPO 在每个请求到达时直接选节点。动作粒度不同，不能只按“都用了 RL”比较。
- 阅读问题：选择一种规则，与直接为请求选择节点，分别约束了策略能够表达的行为吗？
- 引用键：Castellano2023scheduling。

## 4. 写作时如何让引用有迹可循

下面是可用的引用映射。正文仍应按你实际想说的句子选择来源；表中“项目证据”不能由参考文献替代。

| 拟写论述 | 文献与定位 | 对应章节 | 本项目需要提供的证据/边界 |
|---|---|---|---|
| 组批提高计算效率，但组批等待会影响低时延服务 | R02 §4.3 | 引言、设计动机 | 服务时间表及组批策略；不要引入实现中不存在的等待动作 |
| 请求分发影响组批机会，调度应考虑批处理 | R03 §4–§6 | 引言、相关工作、路由设计动机 | BA Greedy、非批感知策略、观测/机制分析 |
| 评价应区分总完成吞吐与按时完成吞吐，并观察尾部 | R04 §6.1 | 实验指标 | 给出本项目 goodput、SLO miss、p95/p99 的定义与测量窗口 |
| 分布式推理需要权衡网络与计算时延 | R17 §III–§IV；R12 §5.4 是相邻的流水线场景 | 系统模型、相关工作 | 实际网络/计算扰动设置及观测可用时点 |
| 调度策略可以从系统状态与奖励中学习 | R07 §5；直接推理场景还需 R13、R17 | 方法动机、相关工作 | 明确逐请求选节点的动作和状态，不能暗示此类别是首次提出 |
| Actor 使用 PPO 截断目标训练 | R08 §3、§5 | 训练方法 | PPO 配置和实际训练实现 |
| 优势估计采用 GAE 并适配不等间隔事件 | R09 §3；时间间隔适配由本项目说明 | 训练方法 | gamma/lambda 的时间公式与截断自举；不把适配公式归给 R09 |
| 执行前检查并修正学习动作是已有方法类别 | R10 方法部分 | 相关工作、门控动机 | 当前检查指标、阈值、回退规则及吞吐代价；不声称形式化安全 |
| 离散事件估计可用于推理服务设计 | R05 早期版 §4.1–§4.2，正式版待核对 | 模拟环境 | 合成参数来源、敏感性与适用范围；不能声称已经实测校准 |
| 网络、异构 GPU、组批、DRL 已有不同组合 | R03、R11、R12、R13、R14、R17，范围见各条 | 相关工作与贡献判断 | 做状态/动作/时间尺度/约束/指标对照后再确定差异 |

### 对现有中文系统设计草稿的使用建议

现有草稿：[system_design_zh.md](D:/java/develop/drl-v5/paper/sections/system_design_zh.md)。

- 架构与组批动机可参考 R02、R03；关于本项目三个模块、服务时间取值和在途任务统计的描述，由代码支持。
- “策略训练与执行”中为 PPO 和 GAE 补上 R08、R09；事件时间适配继续作为本项目实现解释。
- 门控部分如讨论外部动作干预，可在背景处参考 R10，同时保留“启发式约束、无稳定性/SLO 保证”的边界。
- R13、R14、R17 主要用于相关工作与机制比较，不能仅因主题相近就在每段设计末尾堆叠引用。
- R16 暂不放入设计正文。若以后提出 Lyapunov 理论分析，应先补齐假设、推导和与代码的一致性。

### 当前不能用这些文献支持的说法

- “首次使用 PPO/RL 实现多 GPU 推理组批调度。”
- “已有研究都忽略网络、异构性、批处理或端到端 QoS。”
- “归一化积压小于 1 可以保证请求满足 SLO / 系统稳定。”
- “本地裕量检查保证所有任务最终按时完成。”
- “当前 ResNet/BERT 服务时间来自真实 A100/T4 测量。”
- “本方法在所有负载、所有指标上优于贪心策略。”
- “合成服务时间的模拟结果可直接代表真实部署收益。”

前两项与本次已找到的先行研究冲突；其余需要本项目另外提供相应证据。是否存在可发表的具体新贡献，还需要近作全文比较和针对性实验，当前不作“无人研究过”的结论。

## 5. 每读一篇，留下这一页笔记

复制以下模板，读完一篇填一页即可：

~~~text
编号 / 标题 / 版本 / 链接：
阅读日期与范围（摘要、哪些正文节、全部正文）：
研究问题与评价指标：
系统假设（硬件、网络、模型驻留、到达过程、执行时间）：
决策时点 / 状态 / 动作：
核心机制，用自己的话写 3 句：
主要结果对应哪张图/表，指标和基线是什么：
与本项目重合的地方：
与本项目不同的地方（已确认与待确认分别写）：
我准备引用的具体论述：
支持该论述的章节/页码/公式：
该论述在本项目对应的代码/实验：
尚未理解或需要核实的问题：
~~~

第一轮读完 R02、R03、R04、R13、R17 后，就可以把论文的问题定义与系统设计动机写得更扎实；近作对照未完成前，贡献段落保持暂定。

## 6. 文件、核验与访问范围

- [references.bib](D:/java/develop/drl-v5/paper/literature/references.bib)：17 条领域候选文献，可用于 LaTeX，也可导入 Zotero；引用键与上文一致。
- [metadata_sources.json](D:/java/develop/drl-v5/paper/literature/metadata_sources.json)：逐条保留 Crossref、DataCite 或官方 USENIX 来源、返回信息、核查日期及书目补充记录。
- [citation_validation.json](D:/java/develop/drl-v5/paper/literature/citation_validation.json)：格式检查结果，17 条、0 错误、0 重复，3 条建议字段提示。格式检查不等于每个 DOI 做了独立在线解析，也不等于全文证据核验。
- [research_state.md](D:/java/develop/drl-v5/paper/literature/research_state.md)：检索范围、判断边界及待办。
- references_raw.bib 保留最初 16 条提取结果；references_enriched.bib 补全 Nexus/InferLine 副标题、GAE 作者中间名、专著系列字段，并加入 R17。正式使用 references.bib。

三条格式提示：GAE 未填页码，AAAI 官方记录未提供页码，Neely 条目未填 ISBN。本次不猜测填写。USENIX 无 DOI 的条目保留官方 URL。

本次是围绕项目问题的定向检索，涵盖经典系统与检索到的 2025–2026 年近作，**不是穷尽性系统综述**。没有确认预印本不存在其他正式版本，也没有凭搜索未命中证明研究空白。Coinf、DRS 的全文比较、InferLine 正式版对应章节核对，仍待完成。

### 检索工具出处（与领域参考文献分开）

本次书目管理使用 citation-management 技能的元数据、格式化与检查流程。该工具来源按技能要求单独记录为 [Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents](https://arxiv.org/abs/2609.00065)（2026 年预印本）；BibTeX 在 research_tools.bib。它属于研究工具出处，不用于支持推理调度的技术论点，也不预设要加入论文正文参考文献。

补充待核查：另有 2025 年 IEEE CLOUD 的 [DNN-Adapt](https://doi.org/10.1109/CLOUD67622.2025.00054)，已确认书目，但尚未取得摘要/正文。它列入 research_state.md 的后续重点，当前不从题名推断算法或性能，也未加入上述 17 条技术论据池。
