# TLE 驱动的 SpMV 与 AlphaSparse 移植评审

日期：2026-11-26。状态：**源码论证与初步设计；尚未实施、编译或实机验证**。

2026-11-27完成链接、Markdown代码围栏及新Python片段AST检查；[来源指纹](../../../docs/tle/tle_review_sources_20261126.json)可追溯所读官方源码，不代表设备验收。

目标：`FlagSparse-main/zyq_sparse`，本地基线commit `8965258d949f3f3f55b0f18cfa40f894c825156c`。本次不修改算子、默认路由、测试脚本、计时或数值策略，不暂存/提交。

## 1. 核心判断与阅读路径

TLE最有价值的变化不是“能写shared memory”，而是能分别组织**数据加载的线程布局、按行归约的线程布局，以及两者之间的存储/同步**。这为AlphaSparse中依赖线程级SMEM交换的结构提供更直接的表达。现有通用算法弱于某些CUDA实现，不足以证明问题必然来自Triton；需要隔离行定位、访存、布局转换、同步和跨kernel开销。

建议并行保留两个研究方向：

- **强化已验证主力**：scalar/static/vector及COO runclass的明确layout与有限循环重排，先不增加SMEM或pipeline。
- **攻克长尾与不规则访存**：row-window/NNZ-flat的加载—消费分离，随后才试pipeline和Raw merge-walk。不再仅增加短行阈值或重复动态ticket。

配套文档：[版本与语法](../../../docs/tle/flagtree_tle_instructions.md)、[CUDA/HIP能力映射与成本](../../../docs/tle/flagtree_tle_cuda_capability_mapping.md)。官方实现固定为 `af5824f6a08c0532ccdd6f4470c9e9159252c34a`；新main特性不代表现有SIF已包含。

### 1.1 2026-11-27官方交付版本补核及设计限制

上一轮未充分核对release与wheel tag，现补正：0.6.0+triton3.6发布明确引入pipe；0.7.0+triton3.6明确记录set_layout/SMEM alias等更新。官方推荐NVIDIA wheel `0.7.0`对应源码 `47970467c4d75a9cfffb84426383c7e7a9f2557a`，HCU wheel `0.7.1a1+hcu3.6`对应 `29928cf65d305321b4d8b8d8783c55037d0d680e`。无需为了这些能力升级上游Triton至3.7/3.8；但也不能仅凭triton版本3.6认定安装了FlagTree。

| 设计阶段 | NVIDIA推荐0.7.0 | HCU推荐0.7.1a1+hcu3.6 |
|---|---|---|
| 显式layout、基础SMEM加载/消费分离 | 有后端primitive声明，进入最小验证候选 | 同样有声明；独立验证LDS布局与同步，不照搬warp32 |
| pipe＋warp-specialized producer/consumer | 有声明；SM8x/SM9x compiler有相关路径，A800可做门槛验证 | 白名单未支持，当前设计不启用；不以“同样TLE”绕过检查 |
| Raw局部device helper | 有声明；Raw CUDA要求Clang≥20等工具链 | 有声明；使用对应DTK Clang/llvm-extract/importer，不能直接搬CUDA工具链 |
| 当前main全部签名 | 不能假定，例如alloc没有alignment_bytes参数 | 某些前端参数较新，但不代表全部后端lowering可用 |

依据：[NVIDIA精确版本白名单](https://github.com/flagos-ai/FlagTree/blob/0.7.0/third_party/nvidia/backend/tle_supported.py)、[HCU精确版本白名单](https://github.com/flagos-ai/FlagTree/blob/0.7.1a1%2Bhcu3.6/third_party/hcu/backend/tle_supported.py)。官方容器和包配套已在环境手册记录；用户SIF/venv尚未取得指纹，硬件正确性和性能仍未验证。

## 2. 现有性能证据：先选对对照算法

使用已生成的 [逐条件汇总](../../../test_mixed_data/analysis_20261124/group_meeting/operator_comparison.csv)、[胜出占比](../../../test_mixed_data/analysis_20261124/group_meeting/winner_share.csv) 和 [逐矩阵配对](../../../test_mixed_data/analysis_20261124/group_meeting/matrix_pairs.csv)。本次读取这些记录，不重新构造历史baseline，不改组会报告。

CSR non最新纳入该汇总的是11.23，其他列出的mixed路径主要为11.19；不是所有条件都在同一日重测。下表胜出为相应条件30矩阵内的算法族最优，保留有效FAIL耗时；**不是精度通过率，也不是已证明TLE收益**。baseline异常另行处理，避免由异常厂商时间决定技术方向。

| 条件 | 当前主力及胜出数 | 对设计的含义 |
|---|---|---|
| CSR non FP32 | scalar_bound 14；row_vector 6；static_tile 5；short_rowqueue 2；其他3 | 直接路径仍主导，不能默认队列/scan更先进 |
| CSR non BF16→FP32 | scalar_bound 17；row_vector 4；static_tile 4；short_rowqueue 3；longrow_cooperative 1；three_tier_ticket 1 | 最优组合依赖不同结构；ticket名称不能证明动态领取有效，必须检查配置 |
| CSR trans/conj BF16→FP32 | sharded_atomic各29 | 免CSR重建的路线具有算法族地位；并不意味着H>1必胜H=1 |
| COO non FP32 | coo_atomic 17；runclass 8；stream 3；segmented 2 | FP32不能沿用mixed的赢家结论 |
| COO non BF16→FP32 | runclass 27；coo_atomic 3 | 避免不必要scan是关键，不能强制全部tile走复杂归约 |
| COO trans/conj BF16→FP32 | runclass分别17/19；stream分别6/7 | 局部行段结构影响选择，排序不是默认前提 |
| CSC trans/conj BF16→FP32 | scalar_bound分别20/19；vector均6 | 原生按列归约，适合layout/窗口思想，不需要转CSR |
| CSC non BF16→FP32 | base 18；col_tile_atomic 12 | 主要是散射，列内归约设计不能直接套用 |

代表性完整调用GM（历史报告口径，FlagSparse逐矩阵选最快后对cuSPARSE的几何平均）：CSR non FP32 **0.876×**；CSR non BF16→FP32 **0.636×**；COO non BF16→FP32 **0.352×**；CSC non BF16→FP32 **0.611×**。跨批自身耗时改善分别约+0.17%、+4.06%、+2.06%、−4.98%，是观测差异而非严格同批因果证明。说明仍有提升空间，也说明复杂新算法没有普遍突破。

### 2.1 主力算法的源码、优势与限制

以下均位于 `src/flagsparse/sparse_operations/`：

| 算法/实现位置 | 实际计算结构 | 已有优势 | TLE应该解决的具体问题 |
|---|---|---|---|
| `csr_row_scalar_bound`；[_spmv_csr_kernels.py](../../src/flagsparse/sparse_operations/_spmv_csr_kernels.py)，`row_scalar_bound_kernel` | `[R]`行累加器，按组最大行长逐位置推进，无行内归约 | 短行少归约、少寄存器、无计划 | 保留简单路径，研究lane映射和加载依赖；SMEM可能纯增成本 |
| `csr_row_static_tile`；同文件`row_static_tile_kernel` | `[R,K]`，组内最长≤K一次加载，否则循环，最后行内sum | 短行吞吐与中行适应性 | 明确沿K的子组布局，减少布局转换/无效lane |
| `row_vector`；同文件`row_vector_kernel` | 每program一行，lane分担NNZ，按本行长度循环，结束sum | 中长行连续加载、状态简单 | 对齐加载、明确归约布局；长行太少时仍不能填满GPU |
| `csr_short_rowqueue_vector`；同文件`run_short_rowqueue` | producer完成短行并登记长行，consumer处理队列 | 隔离短行与长尾 | 全局队列不是pipe；如consumer已快，继续减其局部延迟意义小 |
| 三类任务static/ticket；同文件`run_three_tier_ticket` | producer＋中行consumer＋长行partial＋finish | 限制任务粒度、允许跨CTA长行协作 | 不能把多kernel/partial成本归因于未使用TLE；static与ticket分别对照 |
| `coo_runclass_atomic`；[spmv_coo.py](../../src/flagsparse/sparse_operations/spmv_coo.py)，`_coo_runclass_panel_kernel` | 单行tile用sum；无相邻同行直接atomic；其他才segmented scan | 跳过无收益的scan | 只优化需要通信的分支，保留快速分类分支 |
| `csc_col_scalar_bound/vector`；[spmv_csc.py](../../src/flagsparse/sparse_operations/spmv_csc.py) | 原生CSC列内归约；trans/conj输出一列对应一项 | 无转置重建、无atomic | 可复用布局/SMEM数学思路，不能改存储格式 |
| `csr_transpose_sharded_atomic`；CSR kernel/runtime | 原生CSR散射到H个计算精度输出区再归并 | 避免转置CSR处理 | TLE不减少任意目标冲突；H选择、初始化和归并仍要计时 |

本地 `window_grouped_reduce_kernel` 已经做窗口内可选长度排序、R×V分组计算；不是下面的连续NNZ产品暂存。`rowgroup_stream_reduce_kernel` 已经做连续NNZ的owner定位和segmented scan。`merge_event_atomic_kernel` 已有merge-event co-rank、局部游标推进、产品寄存器gather与边界归并。**不能把这些既有数学思想加上TLE前缀就当全新算法。** 后续候选必须说明具体替换了哪种通信/定位成本。

## 3. TLE与mixed：收益必须来自真实成本变化

现有新CSR SpMV数值契约：FP16/BF16用FP32；FP32/FP64用FP64；complex64/128分别使用FP32/FP64实虚分量。COO/CSC保持各自现有规则，不能借移植统一改精度。

半精度输入降低A/x存储量，但索引仍为32/64位，地址运算和行指针读取不减少；FP32累加和部分和成本也不减。SMEM中若存产品，就必须存计算精度。AlphaSparse中若使用模板U作为shared产品/累加类型，不能将U=half的实例原样作为FlagSparse宽输出实现。

对实数int32索引、每NNZ独立读取x的逻辑模型，输入字节约为 `size(A)+4+size(x)`。FP32为12，半精度为8；若新增FP32产品SMEM写/读，则另增加约8字节片上流量。两种带宽层次不能直接相加估计耗时，但足以否定“半精度天然适合所有SMEM流水”的说法。

需要分析的瓶颈应至少分开：

- A/index加载是否碎片化；
- x随机gather的缓存命中与依赖链；
- owner搜索、scan、寄存器gather/布局转换；
- 组内最长行造成的无效工作；
- program数量和极少长行导致的并行度不足；
- 初始化、producer、计数、partial/finish和输出处理的完整成本。

## 4. 已验证方向深化：不先引入SMEM

### 4.1 Scalar/static/vector显式layout候选

保留旧名称和实现；若后续实现，增加独立实验候选或明确的独立实验入口，不改变旧默认layout。

- scalar-bound：研究一行一个lane的明确映射和有限展开；每行仍只保留一个计算精度累加器。
- static-tile：以二维BlockEncoding明确行/lane轴；先保持R/K/warp数和数值顺序，隔离layout变化。再试2/4位置展开，避免同时修改多个因素。
- vector：从AlphaSparse aligned-vector吸取“向前对齐后mask”的思想。对齐起点 `floor(start/V)*V`，前缀及行尾mask；独占输出不变。只在A/index事务浪费明显时有理由尝试，x读取不会因此连续。
- `tle.range(reorder=True, loop_unroll_factor=...)` 仅在对应编译器构建支持时作为独立消融。先取得layout-only对照，不能将compiler升级、展开和layout混成一种收益。

预期适用：短行/中行、已有直接算法较优但访存事务或layout成本仍较高的矩阵。对大量长尾导致的CTA工作量不均衡，本方向不负责解决。

CSC trans/conj采用相同数学映射，但直接读CSC列指针；CSR trans/conj保留原生命周期，不能宣称此候选优化了转置重建。

### 4.2 COO runclass的通信优化

保留三条分类语义。单行tile仍使用sum；无相邻同行仍直接atomic；仅多段tile研究显式owner/value布局。先查普通scan是否已经warp内完成；只有出现跨warp重排/SMEM重复搬运时，才研究两级局部段归并。

两级方案：warp内生成局部段尾，只有跨warp边界的片段进入SMEM；完整局部段直接atomic。必须证明同一行片段没有同时被直接提交和边界提交。无序输入下相同owner的非连续出现仍是不同段，不能无条件合并。实虚部分别归并，保持原计算精度与输出缓冲规则。

预期减少通信而不减少必要atomic；新的分类/边界成本可能抵消收益。因此这是第二优先级，不先把已胜出的runclass全改成SMEM。

## 5. AlphaSparse迁移方向A：row-window产品暂存

建议实验名：`csr_tle_rowwindow_smem_reduce`（尚未注册）。参考：

- [CUDA line_enhance实现](../../../alphasparse/cuda/kernel/level2/line_enhance/line_enhance_spmv_imp.inl)
- [CUDA选择入口](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_line_enhance.h)
- [HIP line_enhance入口](../../../alphasparse/hip/kernel/level2/alphasparse_spmv_csr_line_enhance.h)

### 5.1 算法思想与区别

一个CTA独占R个连续行，但**加载不按行lane逐位置访问**。全CTA连续读取整个行窗口的NNZ块，计算A×x并写计算精度SMEM。随后每行根据行指针与当前块的交集读取自己的产品并归约。

与scalar/static相比：以额外SMEM交换换连续A/index加载。与rowgroup_stream相比：已知每行边界，消费时直接取交集，**不逐NNZ定位owner、不做segmented scan**。与window_grouped相比：不排序行，也不依赖把相似行放一起；改变的是加载/消费布局。

### 5.2 精确执行步骤

设行窗 `[r0,r1)`，NNZ区间 `[P[r0],P[r1])`，tile为 `[b,e)`，e不超过窗口末尾：

1. loader以连续lane读取位置p、列索引及x，先提升再乘，产品写SMEM的 `p-b`。
2. 建立全体参与者可见的完成屏障。
3. 行r的有效交集为 `lo=max(P[r],b)`、`hi=min(P[r+1],e)`。
4. consumer子组的lane j读取 `lo+j+q*V`，仅在小于hi时累加。各行独立mask；循环按本tile各交集的最大长度统一结束。
5. 建立消费结束屏障，再覆盖下一tile。最终每行子组归约一次并写out；空行累加器保持0。

不用 `[R,T]` 全比较矩阵，不用前缀和相减，不生成全局owner-map/plan，不使用浮点atomic。

正确性：CSR每个NNZ唯一属于某行，而该行与连续tile的交集互斥且覆盖其全部NNZ；行窗口之间输出不交叠。SMEM偏移在mask之外先夹到合法范围，避免非法pointer/gather；sync参与不能因空行而早退。

### 5.3 参数与成本

初始仅同步单buffer：R=8/16，T=128/256，V=4/8，4warps，stage=1；R×V与目标线程布局按实际warp宽度校验。SMEM容量为 `T*计算分量字节*分量数`。FP32输入按现有CSR策略使用FP64产品，不偷偷降精度。

每tile增加产品SMEM写读和两处生命周期同步；省去owner搜索/scan，可能改善global加载。极少超长行仍让一个CTA循环很久，因此**不是通用长尾解决方案**。应在中短行参差、窗口NNZ较充足且原scalar加载事务浪费明显的子集试验。

只有同步版本获得收益后才做两槽buffer/warp-specialized producer-consumer。产品producer含索引依赖x gather，不能声称cp.async直接完成A×x。

## 6. AlphaSparse迁移方向B：NNZ-flat的SMEM消费，直接面对长尾

建议实验名：`csr_tle_flat_smem_reduce`（尚未注册）。参考 [HIP flat](../../../alphasparse/hip/kernel/level2/alphasparse_spmv_csr_flat.h) 和 [CUDA flat](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_flat.h)。

原思想：固定NNZ片段把超长行分到多个CTA，产品连续加载进SMEM，再根据行区间消费。与现有NNZ scan/fixed方案的差异不在“按NNZ划分”，而在**每tile只做边界定位，再按行指针交集消费，免逐NNZowner搜索、免全tile segmented scan、免动态压紧边界计划**。

首版设计：

1. 每CTA处理固定T个NNZ。仅对tile首尾有效位置做upper-bound，重复行指针按严格语义处理，得到首尾owner。
2. 连续加载A/index/x，计算精度产品写入SMEM；复数两分量。
3. 首尾同一行时，全CTA普通sum，直接提交一个部分和。
4. 跨行时，按固定R行小组遍历首尾owner区间，各行用 `[max(P[r],b),min(P[r+1],e))` 消费SMEM。空行交集为空，不提交。
5. 输出先初始化计算精度缓冲。第一版全部非空行片段atomic，减少完整行与边界行混写的正确性风险；验证后可在同候选内对照“整行store/跨界atomic”。整行判据必须对该行所有贡献一致。
6. 最后统一窄化或按真实stride写out；FP32输入仍FP64计算buffer，complex按分量精度atomic。

这是有意保留atomic以换掉全局partial/多层finish成本。不能同时宣称“无atomic、无partial、单kernel且任意跨CTA行正确”。不支持实际计算类型atomic的后端明确不可用，不换算法。

极端情况必须先论证：一个tile跨越大量空行，首尾行跨度可能远大于NNZ数。消费遍历此行跨度会变慢；不把平均NNZ小误判为适合本算法。结构诊断记录 `rows_spanned_per_tile`、空行跨度及跨tile长行占比。该限制也解释为什么merge-path仍有探索价值。

初始T=256/512，R=8，V=4/8，4warps，单buffer；参数未调优。预期适用wiki-Talk、mip1、TSOPF这类长尾目标中的实际“少量行占大量NNZ”条件，是否匹配须由分布数据确认，不能按矩阵名直接承诺。

验证需对照既有row_vector、S128队列、三类任务static、compact/fixed NNZ及最新merge_event。若只胜旧NNZ、没改善整体最佳，不作为主要进展。

## 7. AlphaSparse迁移方向C：merge-walk，先Struct再Raw

参考 [CUDA merge](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_merge.h)、[HIP merge](../../../alphasparse/hip/kernel/level2/alphasparse_spmv_csr_merge.h)、[adaptive](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_adaptive.h)。已有FlagSparse `merge_event_atomic_kernel`必须纳入对照，不能重新包装同一分区算法。

合并事件空间包含行结束事件与NNZ事件，以固定事件数分任务，同时约束NNZ工作和空行推进成本。原CUDA实现可由线程保持row/NNZ游标，先合作搬入一段数据，再局部顺序推进，最后处理边界片段。

TLE差异化实现分两级：

- **Struct级**：保留现有co-rank和数值逻辑，只把CTA产品寄存器gather改为明确SMEM消费，使用layout固定loader/consumer映射。若gather原已高效，这一步可能无收益。
- **Raw级**：仅当生成IR证明向量化游标mask、跨lanegather/重排是主要成本时，把“每线程有限步merge-walk＋局部边界结果”封成device helper。由Triton完成输入合法性、任务边界、buffer、最终输出或跨CTA归并，Raw只负责局部任务。

Raw不得带原host launch、全局flag自旋或不匹配的CTA barrier。外层num_warps与device helper的blockDim假设固定匹配；半精度产品转计算精度后再归并。Input/InOut或output_indices须按实际容器API，不照旧wiki签名。

当前Raw CUDA源码要求Clang≥20；HCU经DTK HIP device编译并提取函数闭包。**本次没有用户容器中这条路径的实机证据。** 这应是探索线，不让它阻塞Struct实验。

与AlphaSparse adaptive的区别：不复制CPU row_blocks构建及跨CTA flag spin。若另试行段分类，其计划必须落在FlagSparse既定prepare/run边界，不因原CUDA库有analysis阶段就偷偷缓存。

## 8. 长行流水、CSC与SpMM的补充机会

### 8.1 长行loader/consumer分工

对够长的连续A/index序列，可尝试生产者搬入A/I，消费者依索引取x并计算，capacity=2。这样可能重叠A/I访存，但x依赖链仍在消费者；若x miss占主导，收益有限。另一种产品producer方案会把x读取也放到producer，可能反而使loader成为瓶颈。

同一设备分别测：直接vector、同步SMEM、双缓冲同角色、warp partition。记录两阶段停顿与寄存器/SMEM/occupancy；短行不启用该模式。pipe仅CTA内，不能替代global ticket。极少超长行仍需跨CTA任务划分，否则再好的流水也填不满GPU。

### 8.2 CSC trans/conj与non

trans/conj直接读CSC列指针，可建立原生column-window版本，数学证明与行窗口相同，conj只处理A。不得先转CSR以复用入口。

CSC non和CSR trans是散射。对同一CTA实际出现大量重复目标，才有理由试warp-local/CTA-local归并；不能假定列内行索引相邻或全局排序。shared hash表的插入、冲突、清零和溢出处理很可能超过收益，暂列结构诊断后的研究项。

### 8.3 AlphaSparse SpMM补充

原ALG1已经在 [alpha_spmm_alg1.py](../../src/flagsparse/sparse_operations/alpha_spmm_alg1.py) 移植了s_val/s_col staging；本轮不重复移植。更值得比较的是 [HIP nnz_split](../../../alphasparse/hip/kernel/level3/alphasparse_spmm_csr_nnz_split.h) 的“NNZ任务＋输出面板”及 [flat](../../../alphasparse/hip/kernel/level3/alphasparse_spmm_csr_flat.h)/[merge](../../../alphasparse/hip/kernel/level3/alphasparse_spmm_csr_merge.h) 的消费组织。

TLE可以在同CTA多个输出面板间共享A/index，或按实际B stride安排consumer布局。但普通Triton广播已经可能共享稀疏值，必须用对照证明额外SMEM确实减少指令/事务。AlphaSparse独立partition kernel成本要计入；不复制固定256/512线程、warp32/64和dtype模板假设。N=32与宽N可能得到相反结论。

这只是补充设计，优先级低于SpMV两条主线；不扩展Tensor Core、TLE旧路由mixed能力或改变SpMM默认算法。

## 9. 候选优先级与停止条件

| 顺序 | 实验 | 解决的目标 | 进入下一步的证据 |
|---|---|---|---|
| P0 | 镜像指纹＋primitive验证 | 排除接口/编译器/硬件混淆 | 目标primitive独立编译与正确性；旧算法在同容器可测 |
| P1a | scalar/static/vector layout-only | 主力直接路径的映射/访存开销 | 同配置同数值策略，至少目标子集稳定收益，无spill恶化 |
| P1b | rowwindow SMEM | 短中行加载碎片与owner/scan成本 | 比scalar/static/rowgroup都合理；完整调用能新增赢家 |
| P1c | flat SMEM | 长尾不均衡与复杂plan成本 | 长尾目标胜旧最佳，atomic/空行跨度不吞掉收益 |
| P2 | COO两级局部归并、CSC column-window | 沿已验证分支降低通信 | 不伤快速分支，按op和dtype单独成立 |
| P2 | 长行两槽pipe/warp partition | 可被隐藏的加载停顿 | 同步SMEM先成立，stage/partition增加后仍有完整收益 |
| P3 | Raw merge-walk | 已证明的张量游标/gather表达成本 | IR证据＋工具链可用＋桥接成本被摊薄 |

P1a与P1c可作为不同目标并行实验设计，不以短行优化取代长尾研究。所有名称均为设计候选，**本次没有注册，也没有可直接运行的新算法命令**。

## 10. 验收、统计与实验信息需求

### 10.1 软件与正确性

原默认算法及旧kernel保留；候选通过原注册/prepare/run、高层API、benchmark和pytest marker接入。能力声明要区分layout/SMEM/async/pipe/Raw，不用单一 `tle is not None` 代替。旧ALG1 available helper只检查模块入口，不足以认证新功能。

dtype按原数值契约：六种常规输入与四种半精度组合；没有完成的组合不得先注册。native non作为首个性能目标；CSR转置保留现有生命周期，CSC候选仅在声明op执行。保持opB、out/strided out、索引回退、重叠拒绝和配置隔离。

primitive先于算子；覆盖跨warp、buffer复用、masked尾部、全空行、超长行、重复行指针、未排序列、复数共轭、宽输出和FP64分量。不能仅以Python AST正确当作TLE编译通过。编译/死锁/执行异常不得skip为“不支持”；仅确证缺失能力允许skip。

### 10.2 测量边界与统计

同一对比使用同容器、编译器、输入、精度、prepare/run边界和baseline。若升级编译器，加入旧算法在新编译器的独立对照。保持：

`ms = process_cpu_ms + gpu_ms`。

完整采样不插入分段诊断；SMEM/pipe同步、全局初始化、计划和finish均计入相应完整run。遵守已有采样过滤，保留精度FAIL有效耗时并单独标记。吞吐/逻辑带宽不能解释为实际DRAM利用率。

核心验收仍是算法族整体最佳：对同批矩阵m，令 `t_old(m)=min(旧算法时间)`，`t_new(m)=min(t_old,候选时间)`，报告 `GM(t_old/t_new)`、旧/新对vendor的GM、候选胜出比例及自身回退。不要只比较最弱旧NNZ，也不要混入旧批次baseline来证明TLE收益。

### 10.3 还需要的计算节点数据

| 数据 | 用于辨别的问题 |
|---|---|
| 行长分位数、top长行NNZ占比、窗口max/mean | 组内不均衡还是跨CTA并行不足 |
| tile跨度/连续空行跨度、局部run数 | rowwindow/flat/merge谁有合理成本 |
| x索引局部跨度与去重比例 | 是否有可用局部缓存机会；统计本身不进入生产算法 |
| 完整run及现有producer/consumer/finish诊断 | TLE能优化的kernel占比是否足够大 |
| GPU加载事务、DRAM/L2流量、SMEM bank conflict | 连续加载是否真降低事务；新增SMEM是否冲突 |
| registers/spill、active warps/occupancy、barrier stall | 新布局/pipe是否挤占资源或同步主导 |
| TTGIR/PTX/目标汇编及compiler resources | set_layout/reorder/async是否按设计lower |
| SIF/venv/compiler/Clang/target指纹 | 结果是否可复现，是否误用了旧API |

Profiler是验证机制的后续工具；不以源码张量形状或logical_gbs代替硬件证据。本次没有运行这些采样。

## 11. 本次交付与未解决项

完成：核对两篇指定wiki与当前官方源码；更新版本/语法/能力映射；以本地测量与AlphaSparse源代码给出有区别、有成本模型的设计。

未完成且未宣称完成：用户A800/HCU容器能力认证、各TLE primitive编译、上述新候选实现、正确性或性能收益。官方缺少逐API最低release证明，需要用户环境指纹/官方镜像验证后才能确定实际可落地范围。

后续先补齐环境证据，再选择P1a与P1c的小规模实现；P1b作为加载—消费分离的同步基线。若新增候选未提高整体最佳或只在不一致精度/计时下获胜，停止扩大该方向并记录原因。
