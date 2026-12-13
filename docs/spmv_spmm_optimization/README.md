# SpMV / SpMM 优化设计与审查

本目录专门存放 FlagSparse SpMV、SpMM 的优化设计、技术评审和验收规范。设计文档不等于实现或性能承诺；日期数据分析继续保存在对应的 `test_mixed_data/<日期>/analysis`，不搬移到本目录。

## 文档清单

| 文档 | 范围 | 当前状态 |
|---|---|---|
| [12.10 AlphaSparse CSR全族静态复核](ALPHASPARSE_CSR_STATIC_REVIEW_20261210.md) | 12入口逐项机制、Raw源码/缓存隔离、同步、边界归并、mixed宽输出及回归用例 | 已修复源码问题并完成静态检查；未运行编译、pytest或算子，不等同硬件通过 |
| [12.09 AlphaSparse CSR全族源码接入台账](ALPHASPARSE_CSR_IMPLEMENTATION_LEDGER_20261209.md) | 12个独立入口、全部CSR族/变体映射、迁移差异、旧实现保护和原测试联动 | 源码及静态审查；GPU编译、正确性和性能未验证；旧算法/默认路由不变 |
| [12.09 CSR选择性状态流TLE/Raw落地设计](CSR_SELECTIVE_OWNER_STREAM_PLAN_20261209.md) | 段首carry、预测搜索、独立warp与显式layout差异，regular/mixed机制消融及整体最佳验收 | 仅设计；两个拟议候选尚未实现；保留旧算法和默认路由 |
| [12.09 AlphaSparse全部GPU SpMV算法与TLE/Raw迁移论证](ALPHASPARSE_SPMV_FULL_TLE_MIGRATION_REVIEW_20261209.md) | CUDA/HIP/旧DCU算法族、真实路由、控制分工、mixed精度修正及逐族迁移与验收 | 源码分析与设计；未修改算子，未运行编译或测试；旧算法与默认路由保留 |
| [12.03 非Raw二次审查与防复发记录](NONRAW_STATIC_REVIEW_AND_REGRESSIONS_20261203.md) | 输出逻辑视图、指针类型透传、异常分类；历史SSA/layout/stride问题的固定检查与回归 | 确定问题已修复，静态检查完成；GPU编译与准确性仍待计算节点验收 |
| [12.03 非Raw状态流、边界与多面板实施方案](NONRAW_STATE_BOUNDARY_MULTIPANEL_IMPLEMENTATION_PLAN_20261203.md) | 四个独立候选的状态、张量、同步、精度/路由契约；只排Raw的benchmark/pytest过滤；原测试及成本门槛 | 四候选、Raw过滤及原测试链路已源码接入；仅静态审查，硬件编译/正确性/收益待验收；保留旧算法与默认路由 |
| [12.03 排除Raw的优化复盘与路线](SPMV_NONRAW_PORTFOLIO_REVIEW_20261203.md) | 官方CUDA/HCU Raw边界；十方向重新排序；纯TL状态流/边界表达、非Raw布局/面板复用、访存与调用成本 | 当前优先规划；仅文档更新，未修改算子；Raw保留对照，暂停作为主线 |
| [12.01 Mixed多方向分批实施计划](MIXED_PORTFOLIO_EXECUTION_PLAN_20261201.md) | W0诊断与Raw契约；W1四独立候选；W2跨格式；W3流水/hash；原测试和泛化门槛 | W0/W1源码接入；原accuracy、compare、runner及包资源联动，硬件编译/正确性/性能待验证；W2/W3保持规划 |
| [12.01 Mixed GM与TLE 0.6/0.7多方向方案](MIXED_GM_TLE06_TLE07_PORTFOLIO_20261201.md) | 十方向完整台账、矩阵结构泛化协议、TLE实测能力复盘、版本与公平验收 | 四候选已源码接入；D1有准确性PASS，三个Raw受工具链阻断，无性能验收；当前调度以12.03非Raw复盘为准，十方向历史台账保留 |
| [11.24 三组实验实际落地方案](SPMV_THREE_TRACK_EXECUTION_PLAN_20261124.md) | 直接算法配置消融、局部行重组/merge事件两个独立候选、局部性与开销诊断、原测试联动 | 两个独立算法与局部性诊断源码接入、静态检查完成；硬件编译/正确性/收益未验证；旧默认不变 |
| [11.24 SpMV多方向理论与实践复盘规划](SPMV_PORTFOLIO_RESEARCH_PLAN_20261124.md) | 已验证方向深化、事件空间分解、局部重排、x局部性、结构复用及实验门槛 | 分析与研究计划；未修改算子，不以方案代替实机证据 |
| [11.24 CSR SpMV 独立静态consumer融合](CSR_SPMV_FUSED_STATIC_PLAN_20261124.md) | 有界中行＋长行静态consumer融合，实际队列/任务粒度诊断 | 源码接入，硬件编译、准确性和性能待验收；保留旧static及默认路由 |
| [11.23 CSR SpMV 长行ticket动态领取方案](CSR_SPMV_TICKET_LONGROW_PLAN_20261123.md) | 首轮静态＋余下隐式分片动态领取；static对照、B1/B4及原测试接入 | 源码/静态检查完成，GPU编译与实机待验收；non-only，保留旧算法及默认路由 |
| [11.22 CSR SpMV 三类任务协作计划及11.23有界中行增量](CSR_SPMV_THREE_TIER_QUEUE_PLAN_20261122.md) | 同批S128、G及L/P验证；新增有界中行＋长行协作独立候选 | 原候选11.22批次零次最佳；修复strided out遗漏，新bounded候选源码接入、硬件待验收；保留默认路由 |
| [CSR non SpMV 定向优化候选](CSR_NON_SPMV_TARGETED_CANDIDATES.md) | scalar-strip、static-tile、长行任务队列及 Triton 实现约束 | 设计提案，待独立评审，未实现 |
| [11.16 CSR SpMV / CSC SpMM 定向方案](CSR_SPMV_CSC_SPMM_TARGETED_PLAN_20261116.md) | 短行条带、静态块、中长行固定分段、CSC non列分段/输出分片及实施门槛 | 短行A/B与CSC non源码接入；静态检查完成，硬件未验证；中长行C待门槛 |
| [11.17 独立SpMV候选与baseline排查计划](SPMV_INDEPENDENT_CANDIDATES_BASELINE_PLAN_20261117.md) | CSR短行、CSR长行GPU队列、CSC trans/conj短列；BF16厂商诊断及原测试接入 | 三个独立候选与baseline诊断已源码接入，静态检查完成；GPU正确性/性能待验收 |

## 使用规则

1. 每份方案分别标明源码实现、GPU正确性、完整调用收益三个状态。
2. 说明旧算法对照、算法实质差异、准备/运行边界和支持范围。
3. 假设、已观察事实、未决设计必须明确分开；不能将历史厂商或其他设备的收益移植为本库收益。
4. 审查意见可追加到对应方案的评审记录；结论必须指向具体问题与证据。
5. 默认保留旧算法、默认路由和数值策略。未经授权，不以设计评审为理由修改算子代码。
6. 候选按结构类型设计，矩阵名称仅作证据索引；现有反复调优数据不能冒称盲测。新数据分析须回写总规划全部候选的状态、证据、下一实验和停止条件，不仅记录当轮赢家。

相关既有文档：[SpMV targeted 算法设计](../SPMV_TARGETED_ALGORITHM_DESIGN.md)。
