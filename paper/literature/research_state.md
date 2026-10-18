# 研究状态与检索记录

更新日期：2026-10-06。

## 当前任务

在中文论文正文写作前，为 drl-v5 的异构多中心推理调度建立可追溯的核心参考文献与阅读路线。当前交付是候选文献池、阅读注释、论述映射和书目来源，不是穷尽性综述，也不作已确认创新性的判断。

## 检索范围与过程

检索围绕：推理请求调度、异构 GPU、同模型组批、端到端 SLO、网络与计算权衡、强化学习调度及执行前动作检查。

使用了 Web 定向检索、官方会议/期刊页面、作者公开 PDF、arXiv、Crossref、DataCite，以及两组 OpenAlex 探索查询。检索日期为 2026-10-06。没有采用搜索结果排序推导相关性、研究成熟度或证据强弱。

| 查询族 / 代表性查询 | 目的 | 处理 |
|---|---|---|
| GPU inference serving heterogeneous deadline batching | 建立系统背景 | 跟进 Clipper、Nexus、Clockwork 等原始论文 |
| inference serving SLO heterogeneous GPUs 2024 2025 USENIX | 补充近期系统工作 | 跟进 PPipe，避免只看 RL 文献 |
| reinforcement learning inference batching routing | 找直接方法重合 | 跟进 Coinf、DRS、Adaptive Inference Batching |
| inference PPO batching SLO | 核对 PPO 与组批是否已有组合 | 阅读 Adaptive 的正文与局限 |
| inference serving network heterogeneous deadline 2025 2026 | 找网络/计算权衡与新近研究 | 跟进 ASET 与 TORTA |
| Deep Learning Workload Scheduling in GPU Datacenters survey | 分类和引文扩展 | 核对最终 ACM 书目，选读推理相关章节 |
| Clipper / Nexus / Clockwork / INFaaS / InferLine exact title | 查原始机制和版本 | 优先官方会议与作者 PDF |
| PPO / GAE / Safe Reinforcement Learning via Shielding exact title | 算法来源与保证边界 | 阅读原论文相关方法部分 |
| DNN-Adapt exact title / authors / DOI | 直接近作的补充候选 | 书目核实；正文和摘要尚未取得 |
| Scheduling Inference Workloads... exact title / publication | 核对 ASET 身份和发表状态 | 当前按 2023 arXiv 版本记录 |

OpenAlex 的原始返回保存在 openalex_search.json：

1. inference batching reinforcement learning：前 10 条探索结果，未设时间过滤；“inference”存在统计推断语义噪声。
2. heterogeneous inference serving：2024-01-01 至 2026-10-06，前 10 条探索结果；LLM 主题偏多。

两组探索查询不能代表检索充分性，未据此声明已覆盖最新或全部文献。最终池基于问题匹配、明确原始来源及相关正文/摘要核对。搜索中的不相关 UAV、无线通信、入侵检测等结果未作为推理服务证据。

## 当前证据状态

FULLTEXT_LOCATED 表示取得正文；下表同时记录实际选读范围。ABSTRACT_READ 不允许延伸为全文方法判断。

| 编号 | 状态 | 实际证据定位 / 版本 | 当前角色 |
|---|---|---|---|
| R01 | FULLTEXT_LOCATED | 作者版 §2.1.2、§4；出版书目为 2024 | 分类地图 |
| R02 | FULLTEXT_LOCATED | NSDI 正文 §4.3–§4.3.2 | 组批与等待 |
| R03 | FULLTEXT_LOCATED | SOSP 正文 §4–§6 | 批处理感知系统调度 |
| R04 | FULLTEXT_LOCATED | OSDI 正文 §4、§6.1；452 页 goodput 定义 | SLO 与评价 |
| R05 | FULLTEXT_LOCATED，早期版本 | arXiv:1812.01776 §4.1、§4.2、§5；SoCC 正式版书目已核实 | 画像/离散事件估计，引用前需版本对应 |
| R06 | FULLTEXT_LOCATED | ATC 正文 §3、§4.1 | 异构服务分发 |
| R07 | FULLTEXT_LOCATED | SIGCOMM 标头的作者版 §5.1–§5.3 | 学习调度设计 |
| R08 | FULLTEXT_LOCATED | arXiv:1707.06347 §3、§5 | PPO 方法来源 |
| R09 | FULLTEXT_LOCATED | arXiv:1506.02438 §3，ICLR 2016 标头 | GAE 方法来源 |
| R10 | FULLTEXT_LOCATED | AAAI 正文的 shield 方法部分 | 动作检查与形式化边界 |
| R11 | ABSTRACT_READ | IEEE 原始文献记录/检索到的出版方摘要；Crossref 书目 | RL 与资源/组批联合优化近作 |
| R12 | FULLTEXT_LOCATED | ATC 2025 正文 §5.4、§7 | 异构流水线、组批、网络资源 |
| R13 | FULLTEXT_LOCATED | arXiv:2607.05272v1，§3–§5 | 直接重合预印本 |
| R14 | ABSTRACT_READ | 出版方登记的 Crossref 摘要，DOI 10.1145/3777373 | DRL、QoS、异构边缘组批近作 |
| R15 | FULLTEXT_LOCATED | arXiv:2507.10259 §IV–§V | 跨区域/预测/分层扩展阅读 |
| R16 | ABSTRACT_READ，出版简介 | 原出版社简介；书目 DOI 转到现发行版 | 理论储备，当前不引稳定性结论 |
| R17 | FULLTEXT_LOCATED | arXiv:2301.13618 §III–§IV | 网络/处理权衡与策略选择 |

正文来源链接、使用边界和引用键详见 reading_guide_zh.md。元数据原始 payload 与获取 URL 保留在 metadata_sources.json。

访问局限：

- Coinf 与 DRS 未取得完整正文；不能判断其具体动作、在途观测或执行阶段约束是否与本项目相同。
- InferLine 的正式 PDF 未成功读取，已读取较早 arXiv 版本；未将两版标题/作者顺序混写。
- R13、R15、R17 没有在本次查到并确认正式出版身份；R08 也按预印本记录。“未确认”不等于“没有发表”。
- 仅核对所访问的出版/仓库记录，未做覆盖所有版本的撤稿、更正或重复发表审计。投稿前应再检查版本与可见通知。
- 未复现任何外部论文的实验。不同论文的 reward、JCT、goodput 不能直接横比数值。

## 尚待全文核查的补充候选

**DNN-Adapt: Reinforcement Learning-Based Hybrid Batching for Efficient DNN Serving** — Milind Varma, Sai Venkat Malreddy, Liting Hu，IEEE CLOUD 2025，451–453。

来源：[DOI](https://doi.org/10.1109/CLOUD67622.2025.00054)；Crossref 书目原始记录保存在 dnn_adapt_candidate_metadata.json。

当前状态：METADATA_ONLY。身份、作者、年份和页码已核实，尚未取得明确摘要或正文，未根据题名推断其批处理机制、RL 算法或性能。主题看起来可能直接重合，需要继续查找作者公开稿或正式正文；暂未加入可作技术论据的 17 条核心池。

## 书目处理与质量检查

正式文件：references.bib。该文件包含 17 条领域候选文献；研究工具出处保存在 research_tools.bib，不混入领域参考文献。

书目从 Crossref、DataCite、USENIX 官方导出提取，不凭空补全作者/DOI。处理说明：

- Nexus 与 InferLine 的 Crossref 主标题较短，将同记录副标题合并到完整标题。
- Clipper 官方 BibTeX 将 Giulio 写为 Guilio，依论文标题页修正 Giulio。
- GAE 的 arXiv 首次年份为 2015，但论文标头为 ICLR 2016；使用会议年份，并按标题页补上 Michael I. Jordan 的中间名。
- Neely 的原 DOI 查询返回现发行版书目；采用其返回的 Springer DOI，将 container-title 转为 BibTeX 的 series。
- Coinf 和 DRS 采用卷期年份 2026，保留“2025 在线发表”的版本说明。
- enrichment 的具体记录保存在 metadata_sources.json。enrich_metadata.py 可重复生成补充书目，依赖已安装技能的标准库解析/渲染工具及 DataCite 网络查询。

已运行 citation-management 的 format_bibtex.py 和 validate_citations.py。结构检查结果：17 条有效条目，0 错误，0 重复，3 个推荐字段缺失提示（GAE 页码、AAAI 页码、Neely ISBN）。没有设置会议参考文献数量门槛，也未把工具内的典型数量当作会议规则。

该验证只检查结构/必需字段/重复，本次未在验证器中启用逐 DOI 在线检查。元数据已分别从上列来源获取；全文论述仍需依阅读定位核验。

## 当前判断与下一步

已确认：组批、批处理感知请求分发、SLO 推理、RL 推理组批以及网络/计算权衡都有先行工作。因此，不能以这些关键词的组合直接宣布创新。

本项目可继续调查：在当前固定节点与单阶段任务模型内，在途任务观测、全局路由/本地组批的组合、网络/计算变化下的门控干预，分别带来哪些收益与损失。该定位是研究建议，尚未证明构成新的贡献。

下一步按证据价值排序：

1. 用户先读 R02、R03、R04，并填每篇阅读笔记。
2. 精读 R13、R17；补齐 R14、R11 及 DNN-Adapt 的方法正文。
3. 做状态、动作、决策时间尺度、在途任务、扰动模型、门控、评价指标的逐项对照；未知项保留未知。
4. 依据对照确定中文引言的研究问题与暂定贡献，再为系统设计加入确实使用的算法来源。
5. 若某项差异成为贡献，检查对应消融/机制证据是否充分；保留 rate 300 未通过与门控吞吐代价等现有结果。
6. 引用 InferLine 具体方法前核对正式版；投稿前再核查版本与出版记录。

停止范围：当前核心文献与阅读路线已形成；没有为了增加数量继续泛查不直接相关的 LLM、训练集群或一般任务卸载文献。全文访问受限的项目已明确标注，等待后续公开稿/合法访问补充。
