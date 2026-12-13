# AlphaSparse CSR SpMV：全族接入台账

2026-12-09创建，2026-12-10复核修正。目标：FlagSparse-main/zyq_sparse。源码接入与静态审查；未执行GPU编译、算子、pytest、性能或离线编译；没有暂存/提交。旧算法、默认路由和原基线计时不变。逐项问题与修复见[12.10静态审查记录](ALPHASPARSE_CSR_STATIC_REVIEW_20261210.md)。

本次覆盖前述完整审计中的全部CSR计算分工，不延伸COO/CSC/BSR。12个公开入口通过原API/compare/pytest到达独立实现，11个Raw，1个非Raw显式布局。以下“接入”不表示硬件验收通过。

## 全部族的映射

| AlphaSparse算法/变体 | FlagSparse独立入口或配置 | 保留的分工及必要适配 |
|---|---|---|
| scalar/unroll | `csr_alpha_scalar_raw`，unroll=1/2/4/8 | 一线程一行、独立展开累加链、最终store |
| vector/memalign/ldsreduce | `csr_alpha_vector_raw`，lanes_per_row=0/2/4/8/16/32/64，aligned | 子组行分工与对齐首部mask；0按现有维度推导保守宽度；64限wave64 |
| 整行row partition | `csr_alpha_partition_raw`，grid_blocks/lanes_per_row | warp按累计NNZ切完整行区间，区间内选子组；定位融合进kernel，无新增计划缓存 |
| Ginkgo row-partition/load balance | `csr_owner_selective_raw_atomic` | 段首归约、选择性保留、预测/短步/指数搜索、warp独立循环 |
| 同状态语义TLE对照 | `csr_owner_selective_tle_atomic` | [worker,lane]显式布局、TL搜索/scan；program级有界搜索，不冒称独立warp动态控制 |
| Generic实际使用的Ginkgo merge | `csr_alpha_merge_atomic_raw` | M+NNZ事件分工；CTA暂存原始A存储位及结构，线程顺序消费，中途atomic、最终warp归约 |
| 另一个merge/fixup | `csr_alpha_merge_boundary_raw` | 完整行直写，CTA内归并线程边界，仅导出首尾两个记录，后续fixup；无浮点atomic |
| line-enhance direct/vector/coalesced-store | `csr_alpha_line_raw`，reducer三选一 | 连续producer；resident consumer跨所有轮次私有累加，最后一次写回；可选CTA-wide输出压紧 |
| FLAT1/4/8与coalescing helper | `csr_alpha_flat_raw`，lanes_per_row/reducer | NNZ tile均衡、shared乘积、按行片段消费、跨tile atomic；coalesced显式接通 |
| HIP ACC | 同`csr_alpha_flat_raw`的reducer变体 | 固定NNZ/shared/reducer同族，不为同义文件再注册别名 |
| 原CSR-adaptive row-block | `csr_alpha_adaptive_raw` | 限定行窗口内按NNZ容量打包；多行shared stream、单行CTA vector、超长行跨CTA分段 |
| adaptive2及未完成adaptive3 | `csr_alpha_bucket_raw`，short/long阈值、segment_nnz | GPU分类scalar/vector/整行CTA；长行每行一任务，segment_nnz只控制CTA内部循环；无浮点atomic |
| 旧DCU CSR trans/conj | `csr_alpha_transpose_raw` | 原始CSR源行复用x并scatter，conj仅共轭A；输出按原列数初始化，修正矩形维度 |

## 接入位置

- [注册、配置及能力](../../src/flagsparse/sparse_operations/_spmv_csr_config.py)：ALPHA_MODES/ALPHA_ALGORITHMS、alpha_config_candidates、resolve_alpha_config。
- [公共调用链](../../src/flagsparse/sparse_operations/spmv_csr.py)：枚举、prepare绑定、strided out、native transpose分流、原执行矩阵及同算法索引回退。
- [runtime与TLE kernel](../../src/flagsparse/sparse_operations/_spmv_csr_kernels.py)：run_alpha_spmv、alpha_selective_tle_kernel、alpha_boundary_fixup。
- [CUDA Raw](../../src/flagsparse/sparse_operations/_spmv_tle_cuda.cu)及[HCU Raw](../../src/flagsparse/sparse_operations/_spmv_tle_hcu.hip)：alpha_scalar/vector/selective/line/window/merge/long/execute；mode16–26、内部长段mode28、整行CTA mode29。
- [原准确性模块](../../tests/pytest/test_spmv_csr_accuracy.py)：alpha_csr_native、alpha_csr_variants、alpha_csr_wide_and_empty；全族regular/mixed、合法op与独立实现断言，零维度及全空矩阵、跨块宽输出不回转；原通用边界和回退覆盖继续有效。
- [纯策略/静态契约测试](../../tests/ci/test_spmv_csr_policy.py)：12名称、配置隔离、类型/atomic能力、单Raw入口和公开枚举契约。
- [原benchmark](../../tests/test_spmv_csr.py)、[mixed benchmark工具](../../tests/benchmark_utils.py)、[统一runner](../../run_flagsparse_pytest.py)：沿用注册枚举，未新增测试入口或第二套运行框架。
- [支持表生成器](../../ops_support.py)、[operator registry](../../conf/operators.yaml)：追加全族能力；native transpose仅trans/conj。

## 实现与原文设计的差异，必须保留在验收中

1. CSR选择性状态流首版每worker固定Q，Raw融合起始行查找；未复制AlphaSparse硬编码SM/NNZ阈值grid倍率和外置起点计划。TLE保留贡献守恒语义，但bounded搜索和scan的执行成本与Raw不同，不能把布局等同独立控制。
2. 整行partition融合计算区间端点，没有全局行列表。容量adaptive在固定行窗口内打包，避免串行遍历整个矩阵；窗口边界可能比原全局greedy多产生row-block，作为明确适配衡量。
3. line/flat暂存计算精度乘积。复核后line跨轮保持私有累加器，仅最终store，不再逐轮读写输出，也不单独清零。flat仍每个tile产生行片段并atomic；两者不能混为相同输出生命周期。coalesced reducer使用独立shared区压紧整个CTA的leader，所有barrier位于CTA一致控制流。
4. merge保留原始A的存储位到shared，索引分别按原宽度读取后在CTA内用int64寻址。CTA arena固定32784字节，低精度只减少有效搬运字节，不能宣传静态shared分配也减半。共享arena由互斥模式或barrier分隔阶段复用，不是跨调用workspace池。
5. boundary merge先CTA内归并到最多两条记录；全局fixup按输出行查找有序记录并以256-lane块循环归约。它是受限局部归约，不宣称实现了多kernel分层压紧。超出数值workspace则按事件CTA批次顺序运行，跨批结果保留计算精度；每批fixup成本在run内。描述符单独计量。
6. adaptive的长行先GPU生成(row,start,end)描述符，CTA独占片段后计算精度atomic。删除原跨工作组自旋，改为同stream初始化→普通行→长段。bucket则每条长行一个CTA完整计算、最终直接store，不采用adaptive分段策略；两者均不用多stream。
7. adaptive/partition/transposition的必要GPU操作、计数读回与等待都在完整run内；process_cpu=0，不把设备等待改叫CPU计划工作。不新增缓存。
8. Raw保留唯一`flagsparse_w1_spmv`签名及旧mode0/1/2，新增独立helper。0.6自动入口和0.7命名入口分别沿用原绑定；HCU使用独立wave64设备源码及编译器身份，不套CUDA mask。新旧源码以预处理宏在绑定前隔离，缓存同时包含实际编译文本与工具链，防止新增arena影响旧Raw对照。

## 数值及支持矩阵

| 输入 | 计算/部分和/atomic | 输出 | op |
|---|---|---|---|
| FP16、BF16 | FP32 | 同输入或FP32 | non/trans/conj，native scatter除外 |
| FP32 | FP64 | FP32 | 同上 |
| FP64 | FP64 | FP64 | 同上 |
| complex64 | FP32分量 | complex64 | 同上 |
| complex128 | FP64分量 | complex128 | 同上 |

native scatter仅trans/conj。其余算法沿用每run重建转置CSR，不重复共轭x或A。合法int32/int64混合索引、实际x/out stride、out身份和重叠检查沿用原入口；FP64 atomic按实际计算类型筛选。仅CUDA及现有reviewed HCU适配范围，所有新组合均未实机验证。

## 旧实现保护与本地审查

- AST比较：既有JIT计算体保持一致；`prepare_w1_raw`增加默认关闭的Alpha源码选择，属于绑定接口增量，不宣称所有宿主函数完全未改。
- 文本比较：CUDA/HCU旧Raw导出函数之前的全部旧helper原样保留；仍只有一个extern导出，旧签名不变。
- Python仅AST语法检查；Raw仅源码/括号结构和同步路径审查，不冒称C++/Triton编译成功。
- 逐算法核对空输入、尾CTA、原始矩阵转置分流、双分量stride、masked地址、边界记录有序性，以及producer与长行consumer的互斥。
- 补充了12个入口的regular/mixed/op准确性和配置消融用例、原索引回退注入点及支持矩阵生成；没有执行pytest。
- 修正先前报告的一处误判：PORTFOLIO/NONRAW已在NEW_ALGORITHMS内，FP32→FP64配置声明原本一致，本轮不改其数值策略。

## 计算节点验收与防止再次遗漏

统一smoke过滤使用`alpha_csr`，regular/mixed由原参数ID区分；正常CSR marker及compare会自动包含全部新名字。`--exclude-raw`只排除11个Raw入口，仍保留新TLE候选和旧非Raw。

先全族quick与normal准确性，再全部30矩阵regular四类型、mixed四组合、全部合法op同批性能；native transpose由注册表在non时自动排除。CUDA保留cuSPARSE，--timing与--perf-metrics，FAIL有效耗时照常记录。完整命令在交付回复中提供，不把尚未实现的CLI写作可执行命令。

| 实验组 | 配置轴 | 必须保留的对照 |
|---|---|---|
| scalar/vector | unroll；lane宽度；aligned | scalar_bound/static/row_vector及旧Raw |
| partition | grid_blocks、自动/显式lane | 全局vector、旧queue/S128 |
| selective | all/selective × upper_bound/predictive，Q，layout | 旧cursor、旧owner、新TLE、新Raw |
| merge | atomic/boundary，events_per_thread，workspace强制分批 | 旧merge及NNZ compact/fixed |
| line/flat/ACC | direct/vector/coalesced，tile，窗口 | 旧TLE line/flat、scalar/static、merge |
| adaptive系列 | window/capacity、short/long阈值、segment | 原adaptive/queue/S128、两个新adaptive独立统计 |
| native transpose | lane宽度、aligned | 旧sharded H1/H>1和重建转置路径 |

报告必须覆盖整张台账，逐项标记编译/正确性/性能状态。旧S128同批完整配置参与non对照。以加入新算法前后逐矩阵最佳GM、胜出占比和回退判断收益；没有收益的族仍保留明确实验结论，不在下一轮计划中消失。没有硬件证据，不宣称“完整移植已验证”或固定提速。
