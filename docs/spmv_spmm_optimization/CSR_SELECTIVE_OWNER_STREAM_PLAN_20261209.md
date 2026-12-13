# CSR SpMV 选择性状态流：TLE / Raw 独立候选实施设计

日期：2026-12-09。状态：设计与源码论证；尚未实现、注册或通过GPU验证。本轮未修改算子、测试、runner；未运行算子/pytest/导入/离线编译，未暂存提交。

前置：[AlphaSparse全部GPU SpMV算法论证](ALPHASPARSE_SPMV_FULL_TLE_MIGRATION_REVIEW_20261209.md)。本方案只细化CSR SpMV的Ginkgo选择性owner状态流，不扩展COO、SpMM、merge或默认路由。

## 1. 交付目标与命名

拟新增两个独立名称（目前不可执行）：

| 名称 | 实现 | 目的 |
|---|---|---|
| `csr_owner_selective_tle_atomic` | 显式warp/wave布局＋普通TL索引、分段scan、atomic | 保留状态数学语义，观察布局与编译器控制成本 |
| `csr_owner_selective_raw_atomic` | Raw原生warp/wave状态机 | 保留独立warp循环、预测搜索、段首carry与选择性flush |

旧`csr_cursor_stream_atomic`、`csr_owner_state_stream_atomic`及所有旧算法保持实现、配置与默认路由。新算法不是修改旧flush helper后的别名。可复用类型/校验/计时/数学辅助，不改变旧计算体。

## 2. 源码核对及本轮真正补齐的机制

| 项目 | AlphaSparse | 现有FlagSparse | 新候选 |
|---|---|---|---|
| NNZ分工 | warp拥有连续、warp宽度对齐区间 | Raw每warp Q个；TL整个T宽program流 | 两实现共享Q、物理warp宽度和任务公式 |
| 行定位 | 当前行复用→预测→短步→指数→局部二分 | 复用或全范围upper-bound | 保留预测搜索；提供upper-bound对照 |
| 段代表 | `segment_scan`把和归到段首 | 现有flush归到段尾 | 固定段首，不能只替换flush条件 |
| 写回 | 已结束段atomic；未结束段首保留部分和 | 任一owner变化后全组写回、清零 | 选择性flush；同新kernel提供全flush消融 |
| 跨轮状态 | 未结束段的累计值继续参与下一轮 | 同owner可累计，任何其他owner变化会打断 | 不因其他段变化强制写出未结束段 |
| 组控制 | warp之间独立 | Raw独立；TL program级循环/判断 | Raw忠实保留；TLE明确记录program级控制差异 |
| 起点计划 | 每warp预先构造起始行 | 现Raw通常lane自行二分 | 首版每worker在kernel内查一次起始行再广播；不新增计划kernel |

最后一项是有意适配：保留“起始行种子”语义，选择融合查找以降低本轮run开销；不声称完整复制AlphaSparse的预处理阶段。外置种子计划作为后续条件性实验，首版不实现、不缓存。

源码证据：AlphaSparse [process_window/warp_atomic_add/find_next_row](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_row_partition_ginkgo.h)，[段首归约helper](../../../alphasparse/include/alphasparse/common.h)；FlagSparse [Raw fs_execute/fs_flush](../../src/flagsparse/sparse_operations/_spmv_tle_cuda.cu)，[owner_state_stream_kernel](../../src/flagsparse/sparse_operations/_spmv_csr_kernels.py)。

## 3. 固定的数值和操作契约

| A与x | 乘法、状态、scan、atomic | 输出 |
|---|---|---|
| FP16 / BF16 | FP32 | 同输入或FP32 |
| FP32 | FP64 | FP32 |
| FP64 | FP64 | FP64 |
| complex64 | FP32实虚分量 | complex64 |
| complex128 | FP64实虚分量 | complex128 |

依据现有CSR状态流的实际执行策略，不新增可选计算精度，不改变融合乘加策略，不用half2乘加代替FP32契约。两种新实现与同实现内部消融采用一致的显式乘加规则；atomic提交顺序仍可非确定，不承诺bitwise一致。

支持non/trans/conj。trans/conj沿用现有CSR每run重建执行矩阵；状态流只处理实际执行CSR。共轭不再在新kernel重复做；x不共轭。不宣传为免重建转置算法。支持现有合法混合索引、strided x/out及安全同算法索引回退。

**复核更正：** PORTFOLIO/NONRAW已经通过追加进入`NEW_ALGORITHMS`，`compute_dtype`因此同样返回FP64；与`run_portfolio`、`run_nonraw_spmv`和Raw launcher一致。此前只看函数局部条件而遗漏集合追加关系，误判存在声明不一致，现予纠正。本轮不改变这些旧路径的精度策略。

## 4. 任务分工与状态

定义Z=执行CSR的NNZ，M=执行行数，V=物理subgroup宽度（CUDA32，支持的HCU64），W=每program的worker数，Q=每worker的NNZ数。

worker `g=pid*W+w`，区间为`[b,e)=[g*Q,min((g+1)*Q,Z))`。Q必须是V的整数倍。轮次k中lane l处理`p=b+k*V+l`，仅`p<e`有效。launch为`ceil(Z/(W*Q))`；不同worker区间不重叠、完整覆盖Z。尾CTA允许完全空worker，Z=0不启动计算kernel。

每lane固定状态：

| 状态 | 类型 | 含义 |
|---|---|---|
| old_owner、old_end、position | int64 | 当前归属、行尾、NNZ位置 |
| old_valid | bool | 当前是否拥有有效NNZ |
| partial_re / partial_im | 计算分量类型 | 尚未写入输出的贡献 |
| predict_owner / predict_end | int64，worker内广播 | 上一轮最后有效lane的行信息 |

没有全局owner-map、分类队列、动态领取或跨调用计划。首版不增加预取、packed load、共享内存或多累加链，避免把状态机制和其他变化混在一起。

## 5. 选择性flush的确定语义

### 5.1 首轮

每个非空worker查`b`对应的起始行，使用`upper_bound(indptr,b)-1`，正确跳过连续相同行指针。Raw由lane0查询后shuffle广播；TL按worker向量查询后broadcast。

各lane从该种子定位自己的p。读取原始A/index/x，提升后乘加，建立owner/end/valid/partial。预测值取本轮**最后有效lane**，不能从padding lane取假owner。

### 5.2 后续轮

按以下顺序执行，不能提前安装new_owner：

1. 得到每lane的new_valid/new_owner/new_end；旧owner仍保留。
2. `changed = old_valid AND (NOT new_valid OR new_owner != old_owner)`。
3. worker内任一changed时，对**旧owner/旧partial**作分段归约。
4. 每个旧段的总和归到其最小lane，即段首head。
5. selective模式：head且changed的段atomic一次；head且未changed保留总和；其他lane归零。
6. 安装新owner/end/valid，再加当前轮乘积。
7. 用当前轮最后有效lane更新下一轮预测值。

没有changed的worker保持原partial分布并继续累加，不为了“规整状态”强制scan。最后一轮后，对所有有效旧段进行一次强制归约/写回；最终状态全部消费完毕。

full模式只用于消融：发生同样changed事件时，把所有旧段head都写出并清零。它使用与selective相同的段首scan、分工、搜索和类型，因此差异仅在写回/保留策略。旧Raw段尾scan仍原样保留，旧Raw与新full不能被说成逐位同一实现。

### 5.3 为什么必须配套段首代表

同一旧段的lane位置有序，head持有最小NNZ位置。下一轮都前进V，所以：

- head仍属于旧行：允许它保存整个旧段部分和，即使后续lane已经进入下一行。
- head已离开旧行：该段其他lane的下一轮位置更大，也不可能仍在旧行；该段可全部写出。
- head失效：后续lane也不会再产生有效NNZ，旧段必须写出。

例：V=4，旧轮owner=`[A,B,B,B]`，下一轮=`[B,B,C,C]`。旧A写出；B段三个lane的和保存在lane1（旧B的head），它下一轮仍为B。lane2/3清零后处理C。若机械保留旧段尾lane3，它下一轮已为C，会失去这种简单正确的状态对应关系。

后续scan可以合并lane0新产生的B贡献与lane1保留的B贡献。这个例子必须作为定向测试，而不是只用单长行测试。

### 5.4 正确性不变量

1. 每个NNZ只由一个worker的一轮一lane产生一次贡献。
2. 任意时刻，每个已处理贡献恰在输出或某个lane的partial中，不重复计入。
3. selective scan只在同owner内移动贡献；非head清零，只有一个代表保留/写回。
4. 保留代表的owner不变；其后安装新owner不会把旧行贡献带入新行。
5. final flush覆盖全部剩余状态；空行由输出初始化写零。
6. worker间允许同一行，使用计算精度atomic合并，无跨worker自旋或全局屏障。

实数和复数采用相同owner与mask，两分量独立计算；证明基于贡献守恒，浮点舍入误差仍用共享容差实测。

## 6. 预测搜索的安全定义

对有效p，owner满足`P[row] <= p < P[row+1]`。读取P前做mask/边界限制，不依靠where阻止越界内存操作。

- 若p仍小于当前row_end，复用当前行。
- miss时从上一轮最后有效lane的owner/end开始。由于下一轮所有有效p大于上一轮最大p，这个预测是合法下界；它不是任意猜测。
- 若预测行已覆盖p，直接命中。
- 最多顺序尝试3个后继行，分别检查row<M，允许跳过空行。
- 仍未命中：按1/2/4/8倍增步长找上界，再在括出的范围内upper-bound。行指针读取最多到P[M]，有效p<Z=P[M]保证终止。
- 索引、步长、地址提升为int64；倍增前按剩余范围夹紧，避免溢出；失效lane不查询P。

`search_mode="upper_bound"`保留当前行复用，但miss使用完整范围二分；`"predictive"`使用上述层次。这样搜索消融不会同时关闭owner复用。

短步最多3次先固定，不再添加一组调优维度。首版不线性扫描无界空行，不因矩阵名切换策略。

## 7. TLE非Raw版本

状态张量为`[W,V]`；CUDA逻辑布局拟为`BlockEncoding([1,1],[1,32],[W,1],[1,0])`，即每行一个warp、每lane一个NNZ。HCU用经过能力确认的wave64布局。SlicedEncoding在构造worker/lane索引时设置，不能在expand/cast后才补layout。

普通TL负责masked加载、owner搜索、乘加、按第1轴分段归约及atomic。实现段首归约可用lane反转gather→带head标记的inclusive segmented scan→反转回来；gather索引始终在[0,V)。实现时先核对所装版本的scan/layout支持，不依赖未经验证的reverse参数。两次lane反转可能产生shuffle/布局成本，要计入比较，不能声称等于原生单条shuffle。

worker级changed用第1轴归约。若需要program级分支，只有任一worker changed才进入；scan可对多worker执行，但只提交changed worker的新状态，其余worker原状态保持。所有循环携带值的rank、dtype、layout固定，不能让标量和[W,V]变量在控制流合并。

**保留程度：** 完整保留NNZ划分、owner复用/预测、段首carry、选择性flush、最终强制写回。**未保证保留：** 不同warp的独立动态控制。TL搜索循环可能等最慢worker，collective是否完全落在warp内还要看编译产物。

不人为加入shared/barrier。此算法局部状态不需要跨warp通信；若编译产物出现shared，要解释是scan/layout lowering而非声称算法需要。`layout_mode=compiler/explicit`作为同一TLE候选的布局消融，元数据记录实际是否使用显式TLE接口。

## 8. Raw版本及旧ABI隔离

Raw保留每warp独立循环、lane局部搜索、warp any/shuffle、段首分段归约、selective保留。活跃warp全部lane遵循相同collective顺序；padding用无效状态，不让部分lane提前return。只有整个空warp可一致退出；不使用CTA barrier或跨warp共享状态。

CUDA固定32lane mask；HCU独立实现64lane ballot/shuffle，不将CUDA掩码和指令文本套过去。complex分量和FP64 shuffle类型也分别审查。

原文件只导出一个`flagsparse_w1_spmv`，0.6使用自动推断入口，0.7命名绑定。不能随意在同文件增加第二个extern入口破坏0.6。建议保留ABI及旧mode0/1/2，新增一个明确mode3，进入独立的selective helper：

- Q继续表达每worker任务长度。
- mode3内把已有两个整数控制槽分别映射为搜索策略/flush策略，封装在专用launcher内；旧mode参数语义保持不变。
- 新helper不修改旧`fs_execute/fs_flush`计算体。源码hash变化可能触发旧Raw重新编译，但其算法不变。
- CUDA0.6/0.7及HCU现有绑定分别通过契约检查；不默认所有版本都可运行。

若未来增加需要新指针的外置seed计划，须另行设计兼容ABI；本轮融合seed不需要新增参数。源码资源、address_space指针、FP16/BF16位加载、FP64 atomic等沿用已有安全适配，不再使用已知会失败的包装类引用转换。

## 9. 第一版配置及能力

| 字段 | 初值 | 消融/合法性 |
|---|---|---|
| nnz_per_warp | 256 | 128/256/512/1024，且为V整数倍 |
| num_warps | 4（目标不合法时按既有内置规则） | 合法的1/2/4/8；显式非法报错 |
| num_stages | 1 | 固定 |
| flush_mode | selective | all/selective |
| search_mode | predictive | upper_bound/predictive |
| layout_mode | explicit，TLE专属 | compiler/explicit；Raw不得接收 |
| workspace_limit_bytes | 268435456 | 计算类型临时输出上限；不足报错 |

V来自规范后端能力，不作为CUDA上任意16/64的伪warp选择。两实现比较固定V/W/Q；不能以Q或launch规模变化冒充状态机收益。首版不恢复AlphaSparse硬编码SM数量及nnz阈值grid倍率。

TLE初步范围是现有显式layout适配支持的FlagTree环境；Raw沿用已存在的CUDA0.6/0.7、HCU独立绑定边界。能力包含int64索引、正确分量精度、对应atomic和scan/shuffle；未知明确排除。TLE0.5不自动获得0.7布局支持；Raw缺编译器不影响非Raw候选。

官方文档说明接口层次，不作为wheel兼容性的充分证据：[TLE](https://github.com/flagos-ai/FlagTree/wiki/TLE)、[Raw](https://github.com/flagos-ai/FlagTree/wiki/TLE-Raw)。不新增对async-copy、Tensor Core、外部LLVM工具的无关依赖。

## 10. 输出、计时和元数据

合法out恰为计算类型时直接初始化并atomic到out，尊重实际stride；否则分配计算类型缓冲，最后copy/cast到out，返回原out对象。输入别名、内部重叠、类型冲突沿用原检查；complex视图按原逻辑元素stride乘2，不能用可能复制的reshape写回。

空NNZ且M>0时依然写零；M=0输出为空。输出buffer和临时数值buffer分开报告，不把用户out字节当临时空间。

完整run包括既有转置重建、必要视图物化、输出初始化、所有查询/scan/atomic和输出转换。融合行定位属于compute；无转置的首版process_gpu=0，process_cpu=0。始终`ms=process_cpu_ms+gpu_ms`，分段另测，不用process_gpu+compute替换完整事件时间。

元数据：算法/实现版本、类型四元组、Q/W/V、search/flush/layout、后端/编译器、转置策略、stride、输出buffer身份、workspace、`seed_strategy=inline_worker_seed`。默认run没有GPU计数读回或诊断缓冲。

## 11. 成本假设及适用范围

设实际atomic提交数为A，row_ptr读取数为R，扫描次数为S。新方案主要希望降低A/R；不会降低必须读取的A/index/x贡献数量。加入预测状态、分支及TLE布局操作有成本，不能只数少了几个atomic。

- 有长行延续且同warp内其他行不断变化：选择性保留有机会减少被迫flush。
- owner变化后跨过大段空行：预测/指数搜索可能减少全范围二分成本；小gap时短步也可能更贵。
- 整个Q全属一个长行：旧算法已基本只在任务结束写一次，新selective没有明显atomic收益。
- 极短行每轮都结束：保留机会少，复杂状态可能不如scalar/static。
- 超长行分到许多worker：跨worker的atomic竞争仍在，selective不会消除全局热点。
- Q增大可降低长行跨worker写回，但减少并行任务、延长寄存器状态生命周期；需要测，不自动放大。

因此按行长分布、连续段长度、空行跳跃、每任务跨行数定义适用域，不按mip1/wiki等名字做路由。本方案不是解决所有长尾问题的单一答案。

## 12. 正确性和机制诊断

原`tests/pytest/test_spmv_csr_accuracy.py`内增加新候选参数化；Raw标记`tle_raw`，非Raw不标记。拟用可读`selective_owner`及regular/mixed参数ID，不新增测试文件或第二入口。

**quick**：两个算法分别覆盖regular四类型×三op、mixed四组合×三op，代表性索引，小矩阵。默认和四个search/flush组合另用小型机制case覆盖。

**normal**：扩展四种合法索引组合、strided x/out、空维度、尾CTA、长归约、配置切换、prepared/op冲突、索引回退、原输入别名。以下边界按代表性类型测试，避免无意义全笛卡尔积：

1. Q/V前后长度、V-1/V/V+1，完全空worker和仅一个有效lane。
2. `[A,B,B,B]→[B,B,C,C]`段首保留；多个旧段同时结束；最后有效lane变化。
3. 一行跨多轮/多Q/多CTA，全部相同owner，频繁换行。
4. 连续空行和巨大行号gap、行尾恰好等于NNZ位置。
5. 正负抵消、非对称复数conj，FP32宽输出可识别half往返，NaN预填out和完整覆盖。
6. non/trans/conj均以实际执行矩阵分工；转置后出现长行或空行。

机制诊断另行执行：行复用命中、种子查询、预测命中、短步/指数/二分row_ptr读取次数、warp changed事件、scan次数、结束段数、保留段数、最终flush及实际atomic数。TLE额外记program进入scan时未变化worker比例，估计组间控制开销。诊断正常输出仍要正确，计数不参与性能采样。

优先采用每worker独占计数槽后CPU汇总，避免诊断全局atomic扭曲待观察行为。不能用partial是否非零判定有效贡献，零值与抵消仍有合法归属。新旧机制计数需统一定义后才能比较。

仅明确环境能力缺失可SKIP；编译、配置、运行错误必须FAIL。共享容差不变，状态守恒小case另作可精确表示输入的严格检查。未运行不声明通过。

## 13. regular与mixed的性能对照矩阵

regular：FP32/FP64/complex64/complex128同类型输入输出，按实际compute列分组。

mixed：FP16/FP16→FP16、FP16/FP16→FP32、BF16/BF16→BF16、BF16/BF16→FP32，均FP32计算。FP32宽输出优先分析，同类型输出不能省略最终转换成本。

| 阶段 | 固定内容 | 改变内容 | 回答的问题 |
|---|---|---|---|
| E0实现核对 | Q256/W4、search upper_bound、flush all、同输入精度 | 旧Raw、新Raw、新TLE | 新框架本身是否增加开销；不声称位级同实现 |
| E1 flush | Q256/W4、upper_bound | all / selective | 减少写回是否降低完整run |
| E2 search | Q256/W4、固定flush | upper_bound / predictive | 预测是否减少定位成本；形成2×2机制对照 |
| E3布局 | 相同新TLE算式和配置 | compiler / explicit | 排除“换了算法”混淆布局收益 |
| E4任务长度 | 固定胜出的search/flush和W | Q128/256/512/1024 | carry收益与并行度的平衡 |
| E5warp规模 | 固定Q及机制 | 合法W1/2/4/8 | TLE等待与Raw独立控制差别 |
| E6操作回归 | 固定候选配置 | non/trans/conj、混合索引 | 非non是否被重建成本淹没 |

两种类型批次分开，CUDA/ROCm也分开。机制测试使用短行、长行、短长交错、大空行gap、长尾等结构合成集；真实集覆盖全部30矩阵，不只取几个收益矩阵。保留未用于调参的结构/矩阵作泛化确认。

旧最佳集合必须包括全部适用旧算法及显式S128：`csr_row_scalar_bound`、`csr_row_static_tile`、`row_vector`、`row_subgroup_stream`、旧owner/cursor、现有merge/队列/Raw等。S128是旧`csr_short_rowqueue_vector`的历史完整配置，读取历史CSV config后原样复跑，不仅改S=128后以新默认填补其余字段。它仅在已声明的non范围参与。

实验分两层：同Q/W的机制比较，以及所有旧算法＋两个新候选的整体最佳比较。旧算法和S128同批复跑，关键配置交错重复至少3轮，使用相同输入种子、设备、精度、计时边界，避免将时段波动解释为收益。

继续原`tests/test_spmv_csr.py`、`run_flagsparse_pytest.py`、`tools/run_cuda_tests.sbatch`。CUDA保留真实cuSPARSE baseline、`--timing`、`--perf-metrics`；profile使用独立nsys诊断，ncu有权限再补，不影响正常性能。CLI新名称及config未接入前不交付伪可执行命令；实施后按实际解析器核对regular/mixed各自smoke、normal、compare、显式消融命令。`--exclude-raw`应只排除Raw候选，不误排TLE。

## 14. 整体收益计算与保留门槛

每个完整条件c、矩阵i，定义旧算法最短有效时间`t_old(i)`（含适用S128）、加入新算法后的`t_new(i)=min(t_old(i),t_TLE(i),t_Raw(i))`。同一baseline `v(i)`用于前后比较：

`GM_old=exp(mean(log(v/t_old)))`；`GM_new=exp(mean(log(v/t_new)))`；`GM_gain=exp(mean(log(t_old/t_new)))`。

在相同配对矩阵集上`GM_gain=GM_new/GM_old`。baseline缺失的矩阵仍可计算自身old/new，但不能冒称厂商加速比。精度FAIL的有效耗时按既定规则保留并标识；编译/运行ERROR无有效耗时不纳入最小值，单独报告缺失。FlagSparse及vendor准确性分别标识。

报告新候选逐矩阵胜出、旧最佳来源、单算法回退、GM/AM、机制计数变化及成本。旧集合仍保留时同一数据集的min包络不应倒退；若报告倒退，先查覆盖、计时/精度口径及批次波动，而不是直接归因新增候选。

不以固定百分比承诺收益。机制指标改善但完整run未改善，不能推荐；只击败旧owner但未改善整体最佳，记录为机制结果；只有重复测量稳定跨过原最佳、且适用结构可泛化，才进入推荐配置。若改变Q才赢而selective开关无收益，明确归因任务粒度，不归因选择性状态流。

## 15. 接入顺序与静态审查清单

1. 固定旧源码/默认配置摘要和同批测试条件；先校正相关compute规格与实际执行不一致的声明。
2. 新增规格、独立config和prepared字段契约，不改默认分派；参数在高层→prepare/run→fallback→kernel完整传递。
3. Raw先以upper-bound＋all实现独立入口，再加入selective，锁定段首正确性；加入predictive。
4. TLE实现相同状态规则，先compiler布局再explicit，核对每个loop-carried值的rank/dtype/layout。
5. 添加诊断和原pytest/策略/公开规格/benchmark枚举、Raw过滤联动；runner继续原参数透传。
6. 本地AST/diff与源码静态审查；计算节点先smoke、再normal和真实矩阵，分阶段解决编译/运行问题。

重点防复发：标量与张量SSA混用；SlicedEncoding错误传播；scan跨worker串段；失效lane越界P；过早覆盖owner；tail/head错配；partial未清零或重复保留；FP32输出半精度回转；complex stride翻倍遗漏；Raw0.6多入口推断破坏；0.7 output_indices遗漏写目标；错误缓存key；HCU误用CUDA mask；能力规格FP32却实际FP64 atomic。

本文件完成的是设计，不代表两个拟议名称已经能从API或CLI调用。旧算法与默认路由保持不变；具体编译、正确性和性能收益均待实施及计算节点验收。
