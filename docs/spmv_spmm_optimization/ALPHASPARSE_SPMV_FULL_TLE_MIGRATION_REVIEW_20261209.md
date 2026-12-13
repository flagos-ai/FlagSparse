# AlphaSparse SpMV 算法全景与 TLE / Raw 迁移论证

日期：2026-12-09。状态：源码论证与实施设计，未修改算子、未运行编译/pytest/性能测试，未暂存提交。

后续状态：用户要求全族一次接入后，已按本清单完成源码接入，详见[全族实施台账](ALPHASPARSE_CSR_IMPLEMENTATION_LEDGER_20261209.md)。本文保留设计时的分析；下文原分批建议已由全族接入取代，不表示其余算法仍待立项。硬件验证尚未执行。

本地 AlphaSparse HEAD：`3f1d1a0`；FlagSparse-main HEAD：`9a4cf9f`。结论针对本地源码快照，不代表 AlphaSparse 所有发行版本。已有 FlagSparse 未提交修改保留。

## 1. 范围、证据与结论

本报告覆盖本地 `cuda/kernel/level2`、`hip/kernel/level2` 的 SpMV 实现，以及旧 `dcu/kernel/level2/csrmv` 路径。清点对象是独立计算分工及有实质差异的变体，而不是把每种模板实例、dtype 和包装函数计成一个新算法。

同时交代 COO、CSC、BSR、BSRX；CPU/ARM/SYCL 相关格式列入边界说明。三角求解 SpSV 不属于 SpMV；GEMVI 是稠密矩阵乘稀疏向量，不能混入本次稀疏矩阵乘稠密向量性能比较。

核心结论：

1. 需要迁移的是“任务划分—加载—局部状态—归约—输出所有权”完整链条，不能只保留 shared、shuffle 或 atomic。
2. 两个 `merge` 不是同一个算法：公开 `MERGE` 当前进入 Ginkgo atomic 版本；另一个源码版本采用完整行写回与边界修正。此前仅强调后者不足以代表全部 AlphaSparse。
3. Ginkgo CSR load-balance 的选择性 flush、行预测和指数搜索，是当前 FlagSparse Raw owner 状态流尚未完整保留的重要机制。
4. AlphaSparse 本地也有未接通、占位、数值模板不适合 mixed，以及明显代码缺陷。忠实保留算法分工，不等于复制这些缺陷。
5. CUDA/HIP 共有算法应共享数学和测试契约，不能共享硬编码 warp32、SM 数量、barrier mask 或原生编译资源。
6. 不建议一次新增十几个公开名字。先按算法族实现可验证核心，再将有实质分工差异的版本注册。全部算法列入台账，不以优先级较低为由遗漏论证。

### 证据层级

- **源码事实**：当前文件和调用链中直接可见。
- **设计推断**：由操作数量、依赖关系推导的适用性，不是实测性能。
- **待验证**：编译器是否消除分支、具体向量指令、寄存器/spill、硬件收益。
- **移植修正**：为正确性、数值契约、可移植性作出的有记录的改变。

官方 TLE 将布局/存储/并行控制与 Raw 原生语言接入分层。当前 wiki 同时含架构设计、MLIR Raw 及不同实现时期说明，不能把文档出现的每个 API 当成用户所装 wheel 已支持。以本库已有版本适配、实际导出和计算节点最小编译验证为准：[TLE](https://github.com/flagos-ai/FlagTree/wiki/TLE)、[TLE-Raw](https://github.com/flagos-ai/FlagTree/wiki/TLE-Raw)。

## 2. 完整算法清单与真实路由

源码路径以下均可从文末索引打开。

| 编号 | 算法/变体 | CUDA / HIP / 旧DCU源码状态 | 实际关键分工 | 迁移判断 |
|---|---|---|---|---|
| A01 | CSR scalar，含不同展开因子 | CUDA/HIP公开分支；旧DCU有源码 | 一个线程完整处理一行；多累加链展开 | 保留为低成本原生对照；不必强加shared |
| A02 | CSR vector / memalign / ldsreduce | CUDA/HIP公开分支；旧DCU主路由 | 子组宽度、对齐访问、子组归约 | 第一优先；恢复完整子组设计 |
| A03 | CSR普通row partition | CUDA/HIP有独立头文件；不是当前公开ROW_PARTITION所调用版本 | 根据累计NNZ切整行区间，warp内部选子组 | 有条件迁移；不解决单个超长行拆分 |
| A04 | CSR Ginkgo row partition / load balance | CUDA/HIP公开ROW_PARTITION实际入口 | 连续NNZ分工、owner状态、行预测、选择性flush | 第一优先；与现Raw状态流存在实质差异 |
| A05 | CSR Ginkgo merge | CUDA/HIP公开MERGE实际入口 | M+NNZ事件分工、shared结构数据、线程顺序消费、atomic | 完整忠实对照，不能与边界归并混称 |
| A06 | CSR merge＋边界fixup | CUDA/HIP独立源码；旧DCU有对应及缓存 | 完整行写回、CTA内归并、跨CTA边界修正 | 第一优先长尾方向 |
| A07 | CSR line-enhance direct/vector/coalesced-store | CUDA/HIP；公开入口为line-adaptive配置选择 | 行窗口连续加载，shared重排，再按行消费 | Raw恢复独立consumer；保留非Raw同配置对照 |
| A08 | CSR flat1/4/8 | CUDA/HIP公开三个分支 | 固定NNZ块，shared乘积；1/4/8线程归约行片段 | 是一个族的消费宽度变体，不是三个负载均衡思想 |
| A09 | flat的coalescing reducer | 文件中有helper；当前模板只选direct/vector，第三分支不可由该选择式到达 | 消费结果重排、合并输出线程布局 | 实验变体；不能声称原公开FLAT已使用 |
| A10 | HIP CSR ACC | HIP独立文件，未见当前Generic接入 | 固定NNZ块＋direct/vector/coalescing reducer | 与flat高度重叠；差异配置保留，先不再起同义算法 |
| A11 | CSR-adaptive / row-block stream-vector-longrow | CUDA/HIP独立源码；旧DCU有info描述符版本 | 以NNZ容量构造row-block，短行stream、中行vector、长行多WG | 重点研究；计划与跨WG同步须重做安全适配 |
| A12 | adaptive2 | CUDA/HIP公开ADAPTIVE指向此版本 | GPU分类、scalar/vector/block-per-row、多个stream | 有明确源码问题，先修规格和正确性，再评估是否值得新增 |
| A13 | HIP adaptive3 | 独立文件，非当前Generic入口 | 与adaptive2高度重复，长行调用被注释 | 不计作完整可用新算法；保留缺口记录 |
| A14 | COO Ginkgo segmented atomic | CUDA Generic COO实际入口；HIP有源码但当前switch未见COO入口 | 均衡连续NNZ、跨轮部分和、换行时scan/atomic | 值得忠实对照；现COO Raw与其相近 |
| A15 | COO分层边界归并 | CUDA/HIP有文件，CUDA Generic使用的是A14 | warp内carry、完整段写出、尾记录后处理 | 与atomic分开；有序性和唯一写回必须显式约束 |
| A16 | CSC列散射 | CUDA/HIP源码与Generic分支 | 逐列复用x[col]，向输出行atomic | 本地CUDA启动是1线程参考式；迁移应重做并行分工 |
| A17 | BSR块行计算 | CUDA独立bsrmv API | 原生块行与块内dense乘加，row/col块布局 | 原始启动参考式；Triton块表达通常更合适 |
| A18 | BSRX掩码块行 | CUDA独立bsrxmv API | mask选择块行，row-start/end限定块区间 | 不等价完整BSR；先修beta语义，后谈性能 |
| A19 | 原生CSR trans/conj scatter | 旧DCU独立实现 | 源行复用x，向原列atomic，共轭A | 单独操作族；与重建转置的non内核分开评价 |
| — | PFLAT、ELL、STREAM等枚举 | 部分仅枚举/占位；HIP PFLAT analysis返回NOT_SUPPORTED | 不能由名字推断实现 | 不虚构算法；记录缺失 |

### 路由与平台特别说明

- CUDA `alphasparse_spmv.cu`：`ROW_PARTITION → spmv_csr_load`，`MERGE → spmv_csr_merge_ginkgo`，`ADAPTIVE → spmv_csr_adaptive2`，COO→Ginkgo；不是按头文件名猜测。
- HIP Generic 当前类型入口主要见int32索引FP32/FP64，不能把模板可写半精度解释成其公开混合精度全部可用。
- CUDA存在半精度/整数类型分支，但计算变量有时使用存储类型U；同类型半精度输出、宽输出不能只看dispatch就认定计算精度一致。
- Generic CSR仅显式处理普通TRANSPOSE重建；不能假设CONJ已正确共轭。COO/CSC的op也不能仅凭顶层参数存在认定落实。
- 旧 `dcu_gemv_csr.hpp` 当前只启用vector调度；scalar/partition/adaptive/merge有源码但入口分支注释。旧DCU的merge/adaptive结构缓存也不是本次FlagSparse跨调用缓存授权。
- `hygon/`内可见OpenMP、SSE/FMA和CPU汇编，不能误当作HIP DCU设备kernel。

## 3. 用什么实现：先保留控制语义，再选择原语

| 原语/能力 | 适合承担的内容 | 不应作出的假设 |
|---|---|---|
| 普通Triton `tl.load/store`、mask、constexpr | 初始化、转换、固定块计算、描述符构建 | 张量形状本身不保证访存合并 |
| `tl.sum`、`tl.associative_scan`、`tl.cumsum` | 固定容量局部归约、稳定压紧、统计 | scan可能发生跨warp/shared通信，不等价零成本shuffle |
| TLE `BlockEncoding/SlicedEncoding/set_layout` | 固定子组归约、producer/consumer数据映射、输出布局 | 显式layout不会自动产生独立warp控制流 |
| TLE shared分配、local_ptr、barrier | 连续加载到不规则消费的重排，跨warp交换 | 若数据只消费一次，shared不自动降低总流量 |
| Raw设备线程、shuffle/ballot、warp/wave同步 | 独立warp循环、可变子组、选择性carry、原生merge游标 | 不能使用错误参与mask或把32bit ballot搬到wave64 |
| Raw原生类型/指针与显式加载 | 保留16bit存储、受控packed load、设备函数忠实对照 | 外部调用的常量传播和向量化须看产物 |
| async copy/显式pipe | 后续有足够计算、存在可重叠连续搬运时才考虑 | wiki设计不等于当前0.6/0.7发行支持；不能作为首轮必要依赖 |

当前库已有适配事实：0.5/0.7的部分shared路径、0.7显式布局、0.6/0.7 CUDA Raw分别接入；HCU使用独立资源与能力门槛。新设计沿用这些边界，不把0.7等同全部后端可用。Raw只承担设备代码，主机分配、stream/event和生命周期仍由FlagSparse统一管理。

## 4. CSR直接算法：scalar与vector

### A01 scalar及展开

**原思想。** 线程独占完整行，顺序读取该行非零元，无输出冲突。UNROLL=2/4/8版本用多条独立累加链，减少单一依赖链。并非所有展开实例都被公开默认选择。

**完整迁移。** Raw中保留线程私有行循环、原输入访问顺序、独立累加器及一次最终store。线程仍受warp分歧影响，不能说“线程独立”消除了SIMT最长路径。普通Triton可用多行条带＋编译期展开；TLE布局控制一lane一行，比较编译器布局与显式布局。

**低精度。** 原始半精度加载后FP32乘加，多累加器不能用half。连续的是行内A/index；相邻线程对应不同起点，不能声称跨线程全部合并。极短行经常控制成本占比高，增加预取和展开可能无益。

**成本与验收。** 对照scalar-bound、static。测相同线程数/展开，短行0/1/2/4/8与交错长行；若只在旧Raw上改善而不触及既有scalar最佳，保留基础诊断即可。

### A02 vector、对齐与子组归约

**原思想。** 2/4/8/16/32 lanes服务一行，HIP/旧DCU可到64。子组宽度与行长度相匹配；对较长行从对齐位置起读，mask掉行首前缀。子组归约后唯一lane写回。源码中的`ldsreduce`命名不等价“必然使用LDS”，应检查实际reducer及编译产物。

**完整迁移。** 新独立候选采用可配置V、block线程数及随行数增长的grid，保留对齐开关。Raw保证warp内子组collective的参与mask和宽度正确；不同warp独立。非Raw对照使用显式layout，但不伪称获得与Raw完全相同的控制粒度。

**半精度存储扩展。** 先scalar-load忠实版，再增加2/4元素连续A加载；行首尾用标量/严格mask收尾。打包加载A不等于x可打包：x仍由独立列索引gather。合并存储读取后逐元素FP32转换，不能以half2乘加替代FP32契约。

**性能对象。** 短中行、较均匀长行。单超长行仍只由一个子组负责，不指望这个算法解决跨CTA负载均衡。平均行长规则只作原策略对照，不改变全库默认路由。

**关键差异。** 当前`csr_warp_private_reduce`固定32lane/行、CUDA默认128CTA；不能作为完整Alpha vector的代理。对照还必须包括`row_vector`、aligned、static和scalar-bound。

## 5. 两种row partition不能混为一谈

### A03 整行区间partition

**原思想。** 按累计NNZ为warp分配连续整行区间；每个warp根据自己区间的平均行长再选择子组宽度。区间内行不跨warp，无浮点atomic。

**迁移。** Triton GPU构造区间端点；Raw执行区间内独立行循环和动态/分支特化子组归约。硬编码SM84、1024线程等换为能力解析与显式候选，不复制原机器常数。空区间必须提前处理，不能计算`nnz/rows`时除零。

**本质限制。** 一个超长行无法由整行partition切开；只能均衡由许多完整行组成的任务。重复端点会制造空worker。它与现有queue的差别是一次静态分区，无动态领取；与固定行窗口的差别是按NNZ而非固定行数切区间。

**低精度与实验。** 输入直读，独立FP32累加；分区成本不随value减半。测分区+运行完整成本，检查区间NNZ最大/均值及空worker率。不得偷偷把计划移出run或复用旧DCU缓存。

### A04 Ginkgo NNZ load-balance：优先补齐的状态机

**原始关键链条。** NNZ按warp和cache-line粒度均分；预先给每warp起始行；lane保存`row,row_end,temp_val`。越过行尾时先尝试广播得到的预测行，再短距离推进，随后指数搜索和局部二分，而不是每次全范围搜索。

最重要的是`warp_atomic_add(force_write)`：局部分段scan后，只有需要写出的段代表写回；已经合并给其他lane的值清零；未结束且作为代表保留的部分和继续跨窗口累加。**任一lane变化触发collective，不意味着所有lane的累计量都必须flush。**

**与当前实现差别。** 当前Raw `csr_cursor_stream_atomic`变化时对整warp flush并清零全部partial；miss仍用全范围upper-bound。因此当前负结果尚未验证这一完整Ginkgo状态机。

**Raw落地。** 首先保留原有序CSR的单调owner不变量、warp初始行定位、选择性flush和最终强制flush。所有lane参与collective，尾部用invalid状态，不提前return。scan的代表方向必须与`force_write`及预测lane相配套，不能只摘一个helper。类型改为计算类型，索引/地址保持宽度。

**Triton协同。** 起始行描述符可用tl向量二分；初始化/最终输出转换由TL承担。局部scan可在已验证等价的固定lane映射下用`associative_scan`作非Raw对照，但首先确保选择性保留状态等价。

**成本。** 增加起始行描述符与一次计划kernel，换取后续较少search/atomic。短行变化密集时不一定合算；长行状态复用应较高；大量空行由指数搜索跳过，不能线性扫描全跨度。

**验收。** 独立记录定位次数、短步/指数/二分次数、flush次数、实际atomic数与有效carry保留率。计数诊断另行跑。固定Q、warp数、精度，比较全flush/选择性flush、全二分/预测搜索两因素，不把参数变化混入机制结论。

## 6. 两种merge：不同的完整迁移目标

### A05 Ginkgo merge-path atomic

**原算法。** 把M个行结束事件与NNZ事件归并为M+NNZ条逻辑工作。第一kernel为CTA定位边界，并缩放/初始化输出。CTA将行指针片段、列索引和原始值放入shared；线程在局部数据上co-rank，然后顺序消费IPT个事件。中途完整段atomic；线程末端残片在warp内scan后atomic。

**值得保留。** 事件数量均衡使空行也是显式工作；预分区减少每NNZ定位；shared保存原值和结构，而不是单纯保存乘积。可以完整支持单行分到多个CTA。

**实现。** Raw负责独立线程游标及warp分段；TLE shared可用于结构暂存，普通TL构造CTA坐标、初始化和类型转换。保留两个阶段的完整计时。明确行结束/NNZ相等时排序规则；shared行指针末端加哨兵，禁止在`start_x==block_num_rows`时仍读取未初始化/越界行指针。

**精度修正。** 原文件`U value`可能按输入存储类型累计；迁移必须使用计算类型，宽输出不得先窄化。共享的A仍为storage类型；行指针和列索引分别按实际宽度布局，不能假定二者大小相同。

**边界。** 这个版本本来有atomic。不能用“忠实移植”之名直接把它改成无atomic后仍声称是同一实现；无atomic属于A06单独对照。比较IPT=4/8/16，排除shared容量和占用率不合法配置。

### A06 完整行写回＋CTA边界fixup

**原算法。** 同样用merge-path，但将完整行和分片行分开：线程输出完成行，CTA内合并跨线程片段，最后只保留跨CTA部分和，另一个kernel修正。旧DCU版本还在info中缓存坐标与工作区，本次不扩大这种缓存范围。

**迁移的写回不变量。** 每行只有一种最终写回责任：完全局部的行直接store；跨CTA行的所有贡献交边界路径。不能直接store与后续跨CTA写竞争，也不能将half输出当中途累加区。

**推荐安全组织。** 线程保留首尾至多两个边界片段；CTA内有序分段归并；只导出CTA首尾边界。完整落在单线程的行与边界集合互斥。CTA内完整行归并后唯一store；跨CTA记录由固定容量分层归并写最终值。与原单尾fixup的差异必须记录：这是保留所有权思想、使通用dtype/尾部/分批更清楚的安全适配，不声称逐指令复制。

**TLE/Raw职责。** Raw表达每线程串行事件消费和CTA内部原生归约；固定容量全局分层归并可复用TL helper。每层上限如256条记录，层数按容量推导，不为精确有效数额外同步。原一次单block处理所有边界的写法不能无限扩展。

**空间与批次。** 数值workspace计入计算精度输出工作区和归并双缓冲，描述符另记。默认上限256MiB。顺序波次跨批累加保持FP32/FP64，全部结束才输出窄化；非法容量明确报错。

**区别于旧compact/fixed。** 旧算法在NNZ tile里寻找owner并scan；本方案按事件分工，线程游标顺序推进，并在CTA内先消化线程边界。不重做旧NNZ算法，仅在末级归并复用契约一致的helper。

**成本验证。** 不能只统计atomic减少；还要计坐标构建、CTA同步、边界缓冲、fixup launch、初始化和输出转换。比较A05与A06相同事件块的完整run，才知道边界化是否抵偿额外kernel。

## 7. Line-enhance、flat与ACC：加载与消费分离

### A07 line-enhance的三个reducer

**原算法。** CTA拥有固定连续行窗口；所有线程连续加载该窗口的NNZ、计算乘积并写shared。消费者分别采用：一线程一行direct；V线程一行vector；vector归约后再重排lane，让最终输出更集中。按窗口总NNZ分轮，输出归属不跨CTA，无浮点atomic。

**现移植缺口。** `csr_rowwindow_smem_reduce`消费阶段仍按当前组最大交集长度统一循环。Raw版应让thread/subgroup独立消费自己的shared区间；CTA barrier只放在全部消费者结束本轮后的统一位置，不能置于长短不同的内部循环。

**TLE版本。** 显式producer连续布局和consumer按行布局，共享内存作为布局交换。direct/vector/coalesced-store是明确config，保留同一数学路径的compiler/explicit对照。若TL无法消除组最大等待，应把它记录为控制模型差异，而不是说和Raw已经等价。

**精度。** 原实现`U shared_val`和`U sum`可导致half中间窄化，不能照搬。忠实算子分工版应暂存计算精度乘积；另做storage版暂存A/index、消费时gather x并计算，两者会改变x加载的组织，必须单因素比较，不能只声称“shared减半”。

**适用与风险。** 多短行或适度中行、窗口内NNZ不极端不均匀；单长行仍拖长整个窗口，跨CTA不均衡未解决。coalesced-store额外shared/shuffle只为了较小输出量，通常优先级低于A/index/x读取，应先测是否值得。

### A08/A09 flat1/4/8与输出重排变体

**原算法。** 固定NNZ数量分块，定位该块首尾行，连续计算乘积到shared，然后按行片段消费。FLAT1/4/8表示每行消费子组宽度。跨块行通过atomic合并。固定NNZ比固定行窗口更能拆开超长行。

**需要完整恢复的部分。** Raw中保留thread/subgroup独立行片段循环、统一block barrier和原有reducer。首尾行定位单独描述符与融合定位分别计时；原模板`REDUCE_OPTION=(V==1?0:1)`无法选2，若测试coalescing须明确新增配置，不把不可达分支算已移植。

**重要限制。** NNZ tile跨巨大空行间隔时，按行号逐一访问的成本可能远大于NNZ。Raw独立消费只减少等待，不会改变最坏复杂度。忠实版需要保留作为证据；若用事件分区/指数跳行改善，必须标为算法改造，与A05/A04去重，不再起同义flat名字。

**精度/成本。** FP32乘积shared不能窄化；半精度输入不会降低该缓冲空间。atomic按计算类型执行。统计首尾跨度、有效非空行数、shared round、全局atomic以及窗口尾部，判断适用的是长行连续NNZ还是空行稀疏跨度。

### A10 HIP ACC

当前ACC与flat均采用固定NNZ块、shared乘积和多个reducer，入口固定若干配置。应逐helper确认差异后收敛到flat算法族的配置/实现变体，而不是注册一个没有独立数学分工的新名称。其合并输出helper可作为实验；首轮不把文件名`acc`解读成更高精度或异步能力。

## 8. 两类adaptive及未完成变体

### A11 CSR-adaptive：row-block stream/vector/long-row

**原思想。** 根据NNZ容量和行边界构造row-block描述符。一个描述符可能包含很多短行、少量中行，或长行的某个片段。运行kernel按描述符选择：shared stream消费多行；vector处理一两行；多个WG分担单长行。短行的归约线程数等信息提前编码，减少kernel运行期决策。

**价值。** 与仅按平均行长选一个算法不同，它在同矩阵中匹配多类任务；描述符以容量而非仅阈值组织短行组，值得与现有shortqueue/three-tier比较。

**必须改造的内容。** 原长行路径有跨WG flag、自旋等待首WG初始化及atomic更新；不能直接带入没有调度进展保证的Triton/Raw网格。改为同stream先初始化、后所有分片计算，或独占部分和＋后续归并。数学分工保留，同步协议明确标记为修正。

**计划构建。** 原某些版本将行指针读回CPU并构造位域描述符，旧DCU可缓存。首个忠实诊断可保留CPU算法并准确计process_cpu，但产品候选应评估GPU构建；不能把设备等待记CPU处理，也不能免费缓存。位域32bit行号/24bit片段数不适合无条件推广，使用显式宽字段及范围检查。

**Triton配合。** 分类、计数、前缀和、描述符写入适合普通TL/张量操作；Raw承担consumer中独立线程控制；短行stream可对照TLE shared。不同描述符类型可分kernel，但额外launch与列表必须纳入完整run。

**验收。** 全体任务覆盖且互斥；每个长行片段唯一；空行完整写零；short/mid/long各自NNZ占比与阶段成本。若producer仍承担绝大部分乘加，不能只优化最后consumer。

### A12 adaptive2：阈值分桶、多kernel

原实现GPU分类后，由scalar、vector和block-per-row计算，并尝试多stream并行。它属于按行长分桶，不能与A11容量描述符混称。

当前CUDA源码可见：分类的长行写到type4，后面block-per-row却传type3；shared数组为256，而调用BLOCK_SIZE为1024。这些是明确需修正的源码问题，不能拿此分支作为正确性基准。HIP adaptive2/3也需逐路径审计，不能仅因结构相似认定均正确。

迁移保留三类计算分工，但先用当前设备stream顺序执行，保证计时闭合。只有阶段均有独立收益且成本值得时，才在独立实验里增加多stream，并用事件连接所有分支到结束event。不能在默认stream测起止而漏计其他stream。

当前FlagSparse已有多个分类/队列组合；若只是把TL consumer替换为Raw，不应宣称新的负载均衡算法。先对齐阈值、队列、任务量比较consumer差异；没有整体GM增益就不新增同义公开版本。

### A13 adaptive3

本地HIP版本长行计算调用被注释，不能按文件名视作完整第三种自适应算法。保留其分类/子组选择差异作为审查材料。补齐缺失路径属于正确性修复，不属于新优化证据。

## 9. COO全部两类实现

### A14 Ginkgo atomic stream

COO已有owner数组，省去CSR的行指针定位。每warp连续处理若干轮NNZ；owner不变时lane累加，变化时局部分段归约再atomic；最终强制flush。源码为任一变化触发整warp flush，不能将CSR A04的选择性保留机制错误说成此COO版本已使用。

Raw可以高度保真保留warp轮次、segment helper和atomic；普通TL用scan/carry对照。原80/108SM估算改为设备参数或显式grid候选。FP32部分和独立于输入类型；无序输入要证明按连续段合并，不允许跨不同owner错误归约。

现有COO Raw已较接近此方向且有胜出。优先对齐工作量/warp数/数值策略，判定当前收益来自状态保留、配置、还是编译映射，而不是立即再注册一个同义版本。

### A15 无全量atomic的边界归并COO

原实现warp内保留上一轮尾段，内部完成段写输出，最后每warp尾记录进入后处理。要获得无atomic的唯一写回，需要按输出行有序或能证明相同行段不分散出现；无序COO不能直接套用非原子的`y[row]+=sum`。

设计分两种合法契约：已排序输入且不改变数据；或每次run按实际op的输出owner排序并计时。不能默默要求sorted，也不能以COO名称内部转换CSR。trans/conj以原col为owner时重新评估顺序。

Raw保留线程间carry和shuffle；TL负责边界分层归并。只留下首尾边界记录而非每NNZ部分和。尾block全部lane按统一barrier协议执行；原文件存在提前return后仍有CTA barrier的模式，迁移必须改为mask，不能照抄。

价值是高重复连续行下减少FP32 atomic；风险是排序与额外归并kernel超过收益。因此排序包含完整时间，已排序与无序分别报告。

## 10. CSC、BSR、BSRX和转置

### A16 CSC non列散射

原本自然分工是一线程一列、复用x[col]、遍历列NNZ并atomic到y[row]。但本地CUDA包装实际以`<<<1,1>>>`启动，属于参考式实现，不能原封不动作为优化来源。

可保留的思想是列内复用。Raw用多个线程/子组处理一列、不同warp独立列循环；TLE/普通TL用多列tile。FP32计算缓冲保证半精度atomic精度。行索引未排序时不得假设相邻贡献可归并。多列对同输出行冲突需要测量，不是warp分工可以自动消除。

CSC trans/conj自然变成列内归约，无atomic；此路径可迁移vector的分工到原生CSC，不能假称本地CSC源已完整实现这些op。与FlagSparse现有column算法比较，若无实质变化不重复注册。

### A17 BSR

本地CUDA plain版本一个线程处理整个块行、内部遍历块及块内二维元素，包装也可见单线程启动。值得迁移的是块结构与x复用，而不是串行调度。

推荐普通Triton `[block_rows, block_cols]` 或小dense tile计算、TL归约块内列；TLE显式布局保证块row/col存储对应连续读取；Raw仅用于难以表达的子组共享或特殊小块分工。每块复用一段x，index摊到bs²个value，比非结构CSR更有机会利用低精度。首轮不扩展TensorCore；若将来考虑，需足够块密度和复用，并计packing/填充成本。

保持原生BSR、块布局和边缘mask；不能把CSR转换BSR的结果称原生CSR加速。

### A18 BSRX

mask选择块行，并使用独立起止指针；它不是“只算更少行的完整BSR等价性能”。必须保持未选输出的语义。源plain代码beta缩放位于非零块循环内，会在多个块时重复缩放；迁移应先修正确数学契约。kernel可复用BSR小块计算，但mask映射、输出覆盖、重复mask与起止限制单独测试。低优先级，不能混入六个主算子GM。

### A19 原生CSR trans/conj

旧DCU从原CSR源行出发，复用x[row]，对原列atomic；conj只共轭A。可用Raw子组遍历源行，或TL多行tile，不必排序/重建转置。与FlagSparse已有sharded transpose比较才有意义。

源包装初始化长度使用m，而转置输出长度应为n，矩形情形须修正。半精度累加缓冲用计算精度；复数分量atomic；同stream初始化、scatter、可选输出转换。若增加输出分片，那属于既有sharded方向，不应称新Alpha移植。

## 11. 枚举、CPU/SYCL及缺失格式

- `PFLAT`在HIP analysis返回NOT_SUPPORTED；clear对部分路径也缺明确有效实现。不得按枚举18推断有可迁移预处理算法。
- `ALG_CSR_STREAM/ALG_ELL/ALG_LOAD_BALANCE/ALG_ACC/ALG_FLAT`等名字不能替代当前switch与实际kernel证据。STREAM的思想可见A11，但未必有同名独立入口。
- 本地CUDA/HIP这些目录未发现独立高性能ELL/SELL/DIA/GEBSR/BELL SpMV族。其他树有ELL、DIA、SELL-C-sigma、GEBSR CPU实现；BELL不能仅凭FlagSparse支持而假定AlphaSparse也有对应GPU源。
- ARM/Hygon CPU CSR有NNZ均衡分线程、标量展开、SIMD gather/水平归约；ELL/SELL按填充列或slice向量化；DIA按对角线顺序访问；GEBSR用矩形块复用。这些可启发TL二维tile，但SSE/AVX/ARM汇编不能由CUDA Raw直接移植。需要另立跨架构设计，不称忠实GPU kernel移植。
- SYCL CSR/COO另有实现。其线程组/原子语义需要单独映射，不把文件存在计成新的CUDA/HIP算法；本报告的GPU迁移优先级来自CUDA/HIP/DCU实际计算族。
- GEMVI为dense A乘sparse x，数据访问与当前SpMV不同；SpSV为依赖求解，不能因为文件同在level2就纳入SpMV算法总数。

## 12. 所有族的mixed适配合同

存储类型S、计算类型C、输出类型O必须独立。所有half/BF16输入组合使用FP32乘法、累加、atomic及部分和，同类型或FP32输出。FP32 CSR SpMV继续现有FP64策略，复数分量策略保持。

| 中间数据 | 可以保持16bit吗 | 原因 |
|---|---|---|
| 原始A、x及尚未消费的A暂存 | 可以 | 尚未发生数值运算 |
| 原始索引 | 不因value低精度而缩窄 | 范围安全独立于数值dtype |
| A×x乘积缓存 | 不可以 | 本轮契约要求计算精度，不能先half舍入 |
| lane、warp、CTA、跨CTA部分和 | 不可以 | 防止中间窄化 |
| 原生atomic目标 | 不可以使用half替代FP32 | 改变数值策略且混淆比较 |
| 最终半精度输出 | 可以 | 所有贡献完成后一次转换 |

Raw packed load是存储读取优化，不等于half2算术；x随机gather也不因A连续而变连续。TL中保留half变量不证明物理寄存器自动打包。shared中保存half原值与保存FP32乘积是不同算法数据流，必须单独验证。

对SpMV简化每NNZ逻辑读模型，int32索引且忽略缓存/输出/行指针：FP32存储为4+4+4=12B，half为2+4+2=8B。只是1.5的字节比，不是实际HBM或速度预测；搜索、索引、归约、atomic不随输入减半。比较存储优势时需要计算精度一致的诊断，否则FP32输入FP64计算与half输入FP32计算混在一起。

## 13. 原生—Raw—TLE/TL三角验证

每个迁移族分开三个问题：算法分工是否正确；Raw接入是否保持实现；是否改善FlagSparse整体。

### 13.1 相同核心设备代码对照

在计算节点，用相同设备compute核心构造原生CUDA/HIP wrapper和Raw wrapper。固定dtype四元组、索引、block/grid、配置、融合策略、阶段及workspace。不能拿原生half累加与FlagSparse FP32累加比较，也不能把原生预处理免费排除。

对照输出、kernel数、编译产物、寄存器/shared、执行时间。Raw可能有ABI/常量传播差异，但当前源码不能证明它一定保留每次runtime类型分支；必须检查IR/PTX或对应产物。TLE边界尽量只传地址和标量，避免不必要tensor搬运；不跨Raw边界反复传大块计算结果。

### 13.2 机制消融

| 族 | 必做单因素实验 |
|---|---|
| scalar/vector | 展开；子组宽度；对齐；scalar/packed读取；grid规模 |
| row partition | 同区间下固定/局部子组；计划成本；空worker率 |
| CSR状态流 | 全flush/选择性flush；全二分/预测＋指数；相同warp工作量 |
| merge | Ginkgo atomic/边界fixup；同事件块的global/shared；IPT；分区成本 |
| line | direct/vector；同布局Raw/TLE；shared乘积/storage；输出重排 |
| flat/ACC | V1/4/8；首尾行跨度；consumer独立控制；atomic数量 |
| adaptive | 描述符/阈值方案；producer/consumer；计划重建；长行合并方式 |
| COO | 排序前提；carry轮数；atomic/边界fixup；完整排序成本 |
| CSC/transpose | 列/行子组宽度；冲突度；初始化与转换；对照已有sharded |
| BSR | 块形状与布局；x复用；填充损失；TL/TLE布局 |

### 13.3 正确性先行

原pytest中覆盖四种half组合及regular实数/复数、所有声明op、合法混合索引、矩形、零维度、空行、重复指针、未排序列、重复坐标、tile尾部、单行跨warp/CTA/波次、conj、strided/NaN out、别名、输入不变和输出身份。COO单独覆盖有序/无序语义。

专项：shuffle参与mask、segment代表方向、最后一轮强制flush、barrier前不得局部return、shared哨兵、完整行与边界写回互斥、beta只应用一次。alpha/beta仅在原生诊断中按同一合同使用；不借迁移擅自扩大FlagSparse公共API。

### 13.4 计时与性能判断

保留main生命周期及用户确认口径：`ms=process_cpu_ms+gpu_ms`，gpu_ms为实际执行流完整事件范围。分段诊断另测，不将分段和覆盖完整值。跨stream必须显式闭合；本阶段先使用单实际stream。无缓存授权，不照搬旧DCU info缓存。

保留cuSPARSE/hipSPARSE同格式baseline、吞吐/逻辑带宽、FAIL有效性能。性能FAIL与正确性FAIL独立标识。原始Alpha计时中的异步host提交时间、硬编码stream和缓存边界不可直接作为参考分母。

目标是同条件逐矩阵`min(old algorithms + new candidates)`的改善；旧S128纳入。报告单算法、旧最佳、新最佳GM/AM、胜出、回退，固定dtype四元组/op/layout/索引。合成数据按结构轴设计：空行率、行长方差、长行NNZ占比、owner变化率、x局部性，不能按矩阵文件名路由。现30矩阵是开发集，另留未调参矩阵做泛化验证。

没有ncu也可以先完成源级计数、编译资源和nsys阶段分析；这些不能代替实测HBM事务/命中率。诊断计数另跑，不污染正式性能。

## 14. 迁移排序与交付范围

| 顺序 | 任务族 | 为什么先做 | 停止/继续依据 |
|---|---|---|---|
| 第一批 | 完整vector；Ginkgo CSR选择性状态流；两种merge的可对照核心 | 分别恢复子组映射、有效carry、完整边界分工；正对已有实现缺口 | 正确性、原生/Raw等价，再看结构子集与整体最佳 |
| 第二批 | line三个reducer；flat的独立consumer；COO边界归并 | 控制粒度和输出归并可分离验证，COO已有有效主线 | 额外shared/排序/fixup必须被完整收益抵偿 |
| 第三批 | row-block adaptive；整行partition；修正adaptive2 | 计划成本高，与现有队列重复较多，需要前两批consumer成熟 | 计划＋compute完整时间优于已有分类/queue才保留 |
| 条件推进 | CSC native scatter/归约；BSR/BSRX块路径；storage扩展 | 不假装参考实现本身高性能，依据格式自然结构改造 | 同格式旧最佳及结构适用性；不挤占CSR长尾验收 |
| 不作为新算法交付 | adaptive3未完成、PFLAT占位、ACC与flat同义内容 | 缺实现或机制重叠 | 记录而不虚增注册数 |

每个算法族保留以下五件交付物：源码对应表；同步/写回不变量；类型与op支持表；原生/Raw与TL/TLE对照；完整run结果和失败记录。代码实现继续在既有模块内增量组织，必要设备资源遵循现有打包方式；不修改旧kernel、默认路由、缓存范围或C API ABI。

这份文档不表示已决定一次实现全部候选。它给出全部GPU计算族的迁移依据，并明确了不能忠实照抄的部分。具体实现按批次推进，避免所有候选一起引入而无法定位编译、正确性或性能变化。

## 15. 源码索引

以下为本地可点击源码；函数名用于跨版本定位，行号以当前文件为准。

| 内容 | 源码 |
|---|---|
| CUDA Generic路由/类型 | [alphasparse_spmv.cu](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv.cu) |
| HIP路由/PFLAT占位 | [alphasparse_spmv.hip](../../../alphasparse/hip/kernel/level2/alphasparse_spmv.hip) |
| 枚举 | [spdef.h](../../../alphasparse/include/alphasparse/spdef.h) |
| scalar | [scalar](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_scalar.h) |
| vector / memalign | [vector](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_vector.h) |
| 普通整行partition | [row_partition](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_row_partition.h) |
| Ginkgo状态流 | [row_partition_ginkgo](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_row_partition_ginkgo.h) |
| Ginkgo merge | [merge_ginkgo](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_merge_ginkgo.h) |
| 边界merge | [merge](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_merge.h) |
| line配置 | [line_enhance](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_line_enhance.h) |
| line实现与reducer | [kernel](../../../alphasparse/cuda/kernel/level2/line_enhance/line_enhance_spmv_imp.inl)、[reduce](../../../alphasparse/cuda/kernel/level2/line_enhance/line_enhance_reduce.hpp) |
| flat | [flat](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_flat.h) |
| HIP ACC | [acc](../../../alphasparse/hip/kernel/level2/alphasparse_spmv_csr_acc.h) |
| row-block adaptive | [adaptive](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_adaptive.h) |
| 分桶adaptive | [adaptive2](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_adaptive2.h)、[HIP adaptive3](../../../alphasparse/hip/kernel/level2/alphasparse_spmv_csr_adaptive3.h) |
| COO两族 | [Ginkgo](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_coo_row_partition_ginkgo.h)、[边界归并](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_coo.h) |
| CSC | [csc](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csc.h) |
| BSR/BSRX | [bsrmv](../../../alphasparse/cuda/kernel/level2/alphasparse_bsrmv.h)、[bsrxmv](../../../alphasparse/cuda/kernel/level2/alphasparse_bsrxmv.h) |
| 旧DCU路由 | [dcu_gemv_csr](../../../alphasparse/dcu/kernel/level2/csrmv/dcu_gemv_csr.hpp) |
| 旧DCU转置族 | [trans](../../../alphasparse/dcu/kernel/level2/csrmv/dcu_gemv_csr_trans.hpp)、[conj](../../../alphasparse/dcu/kernel/level2/csrmv/dcu_gemv_csr_conj.hpp) |
| 旧DCU缓存merge | [dcu merge](../../../alphasparse/dcu/kernel/level2/csrmv/dcu_gemv_merge.h) |
| FlagSparse现有TLE/Raw调用 | [CSR kernels](../../src/flagsparse/sparse_operations/_spmv_csr_kernels.py)、[CUDA Raw](../../src/flagsparse/sparse_operations/_spmv_tle_cuda.cu) |

本文拟议的迁移版本尚未实现或注册；源码论证不等于实机正确性与性能验收。
