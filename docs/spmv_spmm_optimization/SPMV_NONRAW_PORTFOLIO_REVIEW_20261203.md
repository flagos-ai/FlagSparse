# 排除 Raw 后的 SpMV / SpMM 优化复盘与实施路线

日期：2026-12-03。目标库：`FlagSparse-main/zyq_sparse`，本次读取 HEAD `cd8660b2fd1b2704b66d449129e83435947954e4`。状态：**官方资料与源码审阅、规划更新；未修改算子、benchmark、pytest 或 runner，未运行编译、算子或 pytest，未暂存提交。** 保留工作区既有改动。

本文调整 [12.01 十方向总规划](MIXED_GM_TLE06_TLE07_PORTFOLIO_20261201.md) 和 [执行计划](MIXED_PORTFOLIO_EXECUTION_PLAN_20261201.md) 的当前优先级，不删除历史设计与负结果。Raw 候选保留原身份与实现，暂不作为本轮主线，也不要求安装 Clang 才能推进其他方向。下面的新名称仅用于设计讨论，**尚未注册或实现**。

后续细化见 [状态流、行边界与多面板实际落地方案](NONRAW_STATE_BOUNDARY_MULTIPANEL_IMPLEMENTATION_PLAN_20261203.md)，包含精度、状态/同步不变量及只排Raw的测试过滤设计；仍为规划，未改算子。

## 1. 官方支持核对：Raw 框架、CUDA Raw 和 HCU Raw 必须分开

| 精确版本或来源 | 官方可确认内容 | 不能据此得出的结论 |
|---|---|---|
| FlagTree 0.6 发布说明 | CUDA→LLVM 的 Raw 路线标注 NVIDIA；HCU 升级 Triton 3.6 是另一条更新 | HCU 支持普通 Triton 不等于支持该 CUDA Raw 实现 |
| `0.7.0+hcu3.6`，commit `47970467c4d75a9cfffb84426383c7e7a9f2557a` | HCU `tle_supported.py` 列出 `cumsum`、`gpu.alloc/copy/local_ptr`、`extract_tile` | 不能从这份清单声明 `set_layout`、Raw、pipe 或 warp specialization 已支持 |
| `0.7.1a1+hcu3.6`，commit `29928cf65d305321b4d8b8d8783c55037d0d680e` | 新增 `gpu.set_layout`、`raw.call/raw.call_smem`；HCU runtime 将 `hcu/hip/cuda` dialect 名映射到 HCU 实现，以 DTK Clang 的 HIP device mode 编译 | `.cu` 扩展名不等于只能 NVIDIA；但 HIP 编译别名不负责把任意 PTX、NVVM 或 warp32 代码自动改写为 DCU 代码 |
| 当前滚动 README / Wiki | 后续 HCU 版本已声明 Raw；安装页与 Wiki 的推荐版本存在时间差 | 不可将 main 或 alpha 的支持倒推到用户旧 wheel |
| 本库当前三个 Raw 候选 | `_spmv_tle_cuda.cu` 含 CUDA 类型头、PTX atomic 和 warp 控制；resolver 限 CUDA/warp32 | 不能删除后端检查、改设备名就声称 DCU 可用 |

因此，“DCU 完全不支持 TLE Raw”不准确；“当前 NVIDIA Raw 算法可直接跨平台”同样不准确。用户实际 DCU wheel 的完整版本、target 与 DTK 工具链尚未确认，不能仅凭 Triton 3.6 判断。

MLIR Raw 也不自动可移植：官方示例使用 `nvvm.read_ptx_sreg_*`，具体 IR 仍有 NVIDIA 依赖。跨平台来自所用操作及后端 lowering 的交集，不来自 Raw、MLIR 或 Python 这些名称。

非 Raw TLE 也逐功能判断。上述 HCU 两份白名单没有声明完整 pipe / warp-specialize / 显式 barrier 能力；`gpu.copy` 不代表自动具备 `cp.async`/TMA。HCU gfx9 路径使用 wave64，与 NVIDIA warp32 的元素映射不同。所有非 Raw 实验仍需 CUDA/HCU 分别编译验证，不能建立新的平行平台白名单。

官方证据：

- [FlagTree 0.6 发布说明](https://docs.flagos.io/projects/FlagTree/en/latest/release_notes/release_notes_v060.html)
- [0.7.0 HCU 支持清单](https://github.com/flagos-ai/FlagTree/blob/47970467c4d75a9cfffb84426383c7e7a9f2557a/third_party/hcu/backend/tle_supported.py)
- [0.7.1a1 HCU 支持清单](https://github.com/flagos-ai/FlagTree/blob/29928cf65d305321b4d8b8d8783c55037d0d680e/third_party/hcu/backend/tle_supported.py)
- [HCU dialect 映射](https://github.com/flagos-ai/FlagTree/blob/29928cf65d305321b4d8b8d8783c55037d0d680e/python/triton/experimental/tle/raw/runtime.py#L98)、[HIP 编译与 target 校验](https://github.com/flagos-ai/FlagTree/blob/29928cf65d305321b4d8b8d8783c55037d0d680e/python/triton/experimental/tle/raw/hcu/runtime.py#L340)
- [Raw 官方指南](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-raw.html)、[HCU 安装文档](https://docs.flagos.io/projects/FlagTree/en/latest/getting_started/multi-backend-prebuilt-docker-image-install/install-hcu.html)、[HCU Wiki](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-hcu)

## 2. 对此前工作的复盘：已获得收益的机制与尚未兑现的设计

最近 W1 四候选中，D1 `csr_storage_layout_reduce` 为非 Raw TLE，D2/E1/E2 三项为 CUDA Raw。不能说此前所有新增算法都是 Raw，但**这一批实现确实过度集中于 Raw，且纯 Triton 数学对照、D3 调度和 D4 真实复用没有同步交付结果**。

`portfolio_183044` 的 D1 有准确性 PASS；三个 Raw 因缺少 Clang 被阻断，COO strict fallback 测试另有已记录修复。不能把环境阻断称为 Raw 性能差，也不能把 D1 的正确性通过称为性能成功。原文统一写“硬件均未验证”的状态不够精确，本文以这批反馈纠正。见 [根因记录](../../../test_mixed_data/12.01data/portfolio_183044/ROOT_CAUSE_AND_FIX.md)。

以下为既有报告的引用，未重新计算或混合批次：

| 证据 | 观察 | 对研发顺序的意义 |
|---|---|---|
| 11.30 完整30矩阵×4 mixed，CSR non | scalar-bound 64/120 次最佳，旧 static-tile 15/120，row-vector 11/120，aligned 7/120，S128 5/120；TLE static-layout 2/120 | 原生 Triton 已构成主力，不能以“增加 TLE 使用率”代替优化目标；表中只列部分算法，次数不应相加当作完整分布 |
| 11.30 七候选加入 | 四 mixed 等权最佳包络改善约0.68%；regular约2.46% | 新候选的机制复杂度尚未转化为明显 mixed GM 收益；不是默认路由收益 |
| 同批 static layout 消融 | explicit 比自身 compiler 快约1.324–1.357×；相对旧 static-tile 仅0.884–0.898× | layout 是真实可调机制，但旧算法是更强的必要对照 |
| 12.01 八个代表矩阵 | 四 mixed 的新候选最佳耗时GM增益均1.000× | 该代表批没有进一步提高 mixed 最佳；不能外推成全30矩阵结果 |
| mip1 cooperative nsys | producer约142.98µs，占kernel活动80.9%；>1024行只占2.118% NNZ | 应先优化 producer 中的中长行主体；producer并非纯预处理 |
| wiki flat | FP16宽输出kernel约4306.72µs；混合tile可跨46053行 | 连续NNZ加载后线性跨空行，工作复杂度仍不对；shared memory不能解决这个问题 |

S128 指 `csr_short_rowqueue_vector` 的短行阈值配置，不是独立算法或数据类型。以上性能保留精度 FAIL；FP16输入溢出与有限输入误差仍单独标注，不将所有记录称为正确性通过。

来源：[11.30分析](../../../test_mixed_data/11.30-newdata/ANALYSIS_REPORT.md)、[12.01分析](../../../test_mixed_data/12.01data/analysis/REPORT.md)、[源码与成本核对](../../../test_mixed_data/12.01data/analysis/source_cost_review.md)。

## 3. 原生 Triton、非 Raw TLE 与算法思想的职责

| 问题 | 优先使用的机制 | 必须避免的误解 |
|---|---|---|
| 连续 A/index 加载与不连续 x gather | `tl.arange/load`、真实 mask、独立指针和存储/计算类型；有限 tile/warp 配置 | `make_block_ptr` 不能把随机 x 访问变连续；错误 `multiple_of` 不是优化 |
| 多个中等行任务的资源粒度 | 原 row-vector/tile 的合法 num_warps、R/V/K；必要时 program grid-stride | 二维张量或 explicit layout 不等于 warp 各自独立 while |
| 行内归约 | lane局部累加后 `tl.sum`；保留旧数值策略 | 增加累加器可能增加寄存器并降低并发，不保证加速 |
| 长尾与大量空行 | 按 NNZ 分工、复用 owner 状态、对失效位置二分跳跃、按实际变更归并 | 不均衡不是一定需要 GPU ticket；平衡 NNZ 也不意味着 owner 定位免费 |
| 载入与依赖延迟 | 循环级 `tl.range(num_stages=...)`、有限展开及不同加载组织 | launch 的 `num_stages` 与循环级 stage 不是同一含义；预取代码不等于硬件异步 |
| lane/warp映射、避免布局转换 | 已证明有差距时用非 Raw `set_layout` | layout不能减少不存在的重复读取，也不改变program级统一控制流 |
| 多消费者读相同稀疏块 | 先纯TL扩大面板/广播，再检查非 Raw shared+layout | A/index只有一个消费者时，搬入shared通常只是新增一轮写读和同步 |
| 热点输出 | 先减少局部提交次数、复用计算精度输出缓冲；再比较分片/有界key归并 | 不得把初始化和计算放在无全局屏障的同一kernel中制造跨CTA竞争 |

Triton 官方 softmax 示例值得迁移的是：减少中间存储、由实际寄存器/共享存储估计并发、用有限 tile 匹配问题。不能照搬其“整行加载”到任意超长 CSR 行。上游 `tl.range` 的自动 warp specialization 对硬件与循环形式有限制，不能直接当成 A800/DCU SpMV 的独立 warp 实现。FlagTree TLE 自己的 pipe lowering是另一套能力，仍需逐版本验证。

半精度并不消除稀疏控制成本。仅按每NNZ的一次逻辑请求计，int32列索引下 `sA+sI+sX` 从FP32的12B变为半精度8B；但索引仍4B、累加器仍FP32、输出可能仍FP32。真实显存流量还受x缓存、事务粒度、重复项和工作空间影响，不能把12/8直接当成速度预测，更不能混用本库regular FP32→FP64计算策略的耗时作为纯存储位宽实验。

## 4. 排除 Raw 的方向组合

| 编号 | 内容与目标结构 | 性质 | 与现有路线的差异 / 首个反例 |
|---|---|---|---|
| N1 | 中长主体的R/V/K/warp资源粒度；短行保留scalar/static/S128 | **已有配置消融** | 不新注册算法；mip1优先producer而非小占比long consumer；参数增加可能提高mask浪费/寄存器压力 |
| N2 | 连续NNZ流的owner状态复用；CSR长尾、空行多，COO长run | **两个独立纯TL候选**，承接E1/E2 | 变化时才scan/flush；无需Raw。但全program统一flush粒度更粗，随机COO/短run可能无收益 |
| N3 | 用行边界生成分段head；行窗口内连续加载 | **独立纯TL机制候选** | 从R个边界生成head，替代T个NNZ逐项二分；histogram可能反而昂贵，不先注册“已优化”算法 |
| N4 | 连续index/A加载与依赖x gather的调度 | **先配置/生成代码实验**；仅真正重写数据流时另立候选 | 旧kernel已有tl.range，不能再包装为创新；短循环与spill为负对照 |
| N5 | half存储映射及自然CSC列归约 | **完成已有D1性能；有依据后独立CSC候选** | 保留compiler/explicit强对照；不能宣称非Raw实现了D2/D5 warp私有循环 |
| N6 | SpMM多面板共享A/index | **纯TL面板对照＋独立非Raw TLE候选** | 同CTA多个实际消费者复用；N小或B gather主导时不值得shared |
| N7 | x局部性、流式A/index与x的缓存策略 | **诊断与有限配置；shared缓存先过机制门槛** | 普通连续tile不保证x局部性；缓存hint按后端筛选，不能把NVIDIA PTX选项直接施加HCU |
| N8 | trans/conj / CSC non的局部同key归并 | **条件探索**，不立即实现hash | 固定小tile键值排序＋分段归约是非Raw候选；排序代价可能超过atomic，需先证实真实局部重复 |
| N9 | 输出、临时分配和提交成本 | **执行路径诊断；确认后形成独立可对照改动** | 无新缓存/图绑定；一次分配复用切片不能掩盖必要初始化，完整事件边界不变 |

工作按瓶颈而不是API分组推进。主线同时覆盖中长行、极端长尾、短/中行边界表达及调用开销；不是再次只深化短行，也不是强行同时注册九个未经证明的名字。

### 4.1 N2：program一致的owner状态流

拟议名称 `csr_owner_state_stream_atomic` / `coo_owner_state_stream_atomic`，不覆盖原Raw名称。每program处理连续Q个NNZ，按T个为一轮，先取T=32/64/128的合法目标配置。T是逻辑张量宽度，不声称就是物理warp宽度。

CSR首轮对每个有效NNZ使用 `upper_bound(indptr,p)-1` 定位。保存固定形状/类型的 `owner/end/partial/valid`。下一轮：

1. 仍在旧行范围的位置复用owner/end；失效位置使用masked二分跳到实际owner，不线性走过空行。
2. 用整数归约得到统一 `changed=any(owner改变或valid改变)`。
3. 若改变，**先**对旧owner、旧partial与旧valid分段scan，在段尾atomic；清空旧partial。
4. 安装新owner/valid，加载A和x并按规定计算类型累加。
5. 若未改变，跳过scan/flush，仅继续累加；退出前提交所有剩余有效partial。

COO直接读取当前输出坐标作为owner，不排序；trans交换坐标角色，conj仅共轭A。即使同key不连续，多个局部段分别atomic仍正确。CSR仍遵守当前op生命周期，不能把non内核优化称作免转置优化。

**正确性：** 每个NNZ属于唯一program及唯一轮次；每个乘积加入一次；flush提交旧状态后清零，尾轮invalid变化不得丢旧贡献；空输出先归零。局部scan按相邻owner分段，不对不同行的普通前缀和作差。累加、atomic缓冲和跨轮状态全程使用既定计算精度，窄输出最后转换。不存在跨CTA等待或浮点全局队列。

**与Raw的区别：** 改为Triton program统一控制，不能独立让某个warp提前flush。因此需量出 `flush轮数/总轮数`、owner重定位次数、有效atomic数，以及保存int64状态带来的寄存器成本。计数只在独立诊断运行；正式run不读回GPU计数。

**对照/停止：** 固定Q/T比较每轮flush与状态flush，再比较现nnz-local/旧COO stream及完整旧最佳。若多数轮都flush，或减少search/scan却增加完整耗时，停止扩大。初始不同时加入指数搜索、shared、prefetch或ticket。

思想来源为本地 AlphaSparse `cuda/kernel/level2/alphasparse_spmv_csr_row_partition_ginkgo.h` 的owner/end复用与变化触发归并，结合Ginkgo的NNZ均衡思路；改变的是分工与状态粒度，不是逐句翻译shuffle/warp vote。

### 4.2 N3：边界驱动的行窗口归约

候选保留R行窗口独占输出、连续读取窗口NNZ，但不再对T个NNZ逐一查owner。每块 `[b,e)`，对每行计算 `lo=max(start,b)`、`hi=min(end,e)` 和 `active=(lo<hi)`。

以 `tl.histogram(lo-b, num_bins=T, mask=active)>0` 构造分段head；每个非空行片段起点互异。跨块延续行在0位置重开段，空行不参与。连续加载乘积后做segmented scan，每行从**已夹到合法范围**的 `hi-b-1` gather段和，再按active屏蔽并累加。结束写一次完整行输出。

不生成全局owner-map、行列表或浮点atomic；不会产生 `[R,T]` 全比较矩阵，也不以普通前缀和相减替代分段归约。该机制并不平衡跨program的极长行，目标是窗口内NNZ可控的短/中行。

与旧 `rowgroup_stream_reduce_kernel` 固定R/T/scan只比较head构造。上游精确v3.6.0已有 `histogram(input,num_bins,mask=None)`，要求一维整数输入；实际FlagTree/HCU构建的lowering仍须验证。若生成昂贵shared atomic、布局转换或更差寄存器行为，终止；不能因“少了二分”便预判成功。首批是机制实验，不因短行是已知赢家就抢占N2和中长主体的资源。

### 4.3 N4：依赖链与流水要有生成代码证据

现row-tile、subgroup-stream、row-vector已经使用循环级stage。先固定分工和数值策略，比较合法stage/unroll组合，核对是否真的改变在途load和寄存器。若要独立实现，差异应是**下一块index/A先发起、当前块x gather/计算消费**的首轮—稳态—尾轮组织，不是增加双累加器后换名。

避免把整块half提前转FP32长期保活；仅在消费时提升。A/index连续搬运可以提前，x地址必须等待index，不能画出不存在的无依赖流水。没有异步指令时可称为软件调度/延迟隐藏实验，不称为硬件异步。A800不采用Hopper TMA假设；HCU按自己lowering验证。

D2独立warp循环在排除Raw后**暂缓该控制机制**。可以通过更合适的program粒度降低等待，但收益与局限不同，不冒称等价实现。长期需控制精度更细时，再评估经过验证的非Raw结构化API，不能以layout本身代替。

### 4.4 N6：TLE只在有真实复用时引入shared

SpMM原 `(row,panel)` 网格使多个输出面板读取同一行A/index。候选让一个CTA内多个面板消费者共享同一稀疏K块：A可保持半精度shared存储，index保留合法宽度，消费时分别gather B并用既定精度累加。

先以纯TL扩大BN/合并面板作强对照，它可能已经实现足够复用。仅在显式shared能减少重复取数或寄存器压力时继续TLE版本；所有消费者循环边界一致，写入—同步—消费—再同步后重用缓冲，masked尾部不能跳过必要同步。producer布局必须保证各shared元素的写入所有权明确，不能由重复lane无同步地覆盖。首版不依赖pipe/warp specialization，后端不支持明确报不可用。

若q个独立面板原本都读A/index，逻辑重复字节上界为 `(q-1)*nnz*(sA+sI)`；硬件L2可能已经消除部分重复。B读取约 `nnz*N*sB`，因此N增加不保证shared收益，barrier与更大累加器必须一起计价。这是SpMM的复用机会，不能套到N=1的SpMV上。

研究依据是Sputnik的1D稀疏tile/输出面板思想和GE-SpMM的行缓存；都不移植原论文加速比，不隐式改格式或Tensor Core策略。

### 4.5 N7/N8/N9的进入条件

- **局部性：** 先按现有诊断看x索引跨度、重复与访问窗口，明确这些不是L2命中率。分别改变A/index流式hint和x的hint；NVIDIA cache modifier不是可无条件套用的HCU参数。只有一个小x窗口被多次消费且检查成本可控，才试寄存器/shared缓存，不能预先复制整个x。
- **任意同key归并：** 原相邻segment只消除相邻重复。固定小tile键值排序后归并可能合并非连续重复，但排序网络至少增加比较、交换和value搬运。上游v3.6.0未公开 `tl.sort_key_value` / `tl.sort_pairs`，不假设现成键值排序API；可研究用 `tl.gather/where` 同步交换key和原位置的固定网络，再gather原value。整数打包排序必须先证明位宽安全，不能无条件左移完整int64 owner。先在受控碰撞率与真实局部key诊断上比较atomic减少量；随机无重复应作为负对照。只有成本收益成立才开展shared hash，当前E5保持暂停。
- **调用成本：** nsys已经发现部分提交空档，但不可用不同实验的 `gpu_ms-kernel时间` 精确计作CPU开销。逐阶段标记分配、初始化与launch；确认后才试减少实际分配/launch次数。保持原out复用约定、初始化语义和完整计时；图重放仅作明确诊断下限，不混入普通run GM。

## 5. 十方向不丢失：本轮处置台账

| 原编号 | 当前处置 | 下一交付 / 退出条件 |
|---|---|---|
| D1 存储布局 | 保留非Raw实现，补性能 | 对旧static/scalar、compiler/explicit同配置；只有自身改善不够 |
| D2 warp-private | Raw原版保留，暂停作为主线 | N1中长主体配置，N4调度；不得以layout声称复现warp私有控制 |
| D3 reorder/vector | 保留，改为普通TL调度优先 | 先stage/unroll生成代码；版本专用reorder独立记录，不要求它才可运行 |
| D4 shared panel | 非Raw重设计，次优先 | 纯TL大面板对照＋TLE实际复用；无重复读取收益即停止 |
| D5 CSC private | 延续自然列归约，暂停Raw私有控制 | D1/N4有效后迁移原生CSC trans/conj；CSC non另走散射，不混称 |
| E1 CSR cursor | 优先N2纯TL独立版本 | 搜索/flush/atomic与整体GM均量化；无收益保留负结果 |
| E2 COO owner | 与E1共享数学审查，独立原格式执行 | 不把任意无序COO当长run；全op与尾部旧状态覆盖 |
| E3 longrow pipeline | N4之后的条件候选 | 只有长循环和实际调度证据才试非Rawpipe；HCU能力未知不强开 |
| E4 peer atomic | N8条件实验 | 真实局部重复要足以偿付键值排序，不能用atomic次数少代替完整时间 |
| E5 shared hash | 暂停实现，保留台账 | 跨warp复用、表容量/冲突/溢出正确性和成本均须先证明 |

N3是新增的行边界表示方向；N7/N9补足此前未并行推进的访存/调用方向，不把其诊断功能当作计算算法收益。

## 6. 分批执行、泛化及验收

### 第一批：不用Raw即可启动

1. 同批保留scalar-bound、static-tile、row-vector、S128、bounded、cooperative、NNZ-local及原生转置scatter强对照；按规格选合法op。原默认不变。
2. N1有限R/V/K/warp对照、D1已实现布局性能、N9提交诊断并行，配置变化不新注册。
3. 先实现N2 CSR纯TL状态流，再迁移COO；N3先做head构造成本/正确性小实验，达到门槛再注册完整候选。
4. N4先少量生成代码机制试验，不把pipeline API接通当性能交付。

### 第二批：条件成立后再扩展

1. 将有效直接归约机制迁移CSC trans/conj；不引入格式转换或重写转置生命周期。
2. SpMM N=32/64/128做纯TL面板复用与非Rawshared对照；不让SpMM工作阻断SpMV中长/长尾验证。
3. N7缓存与N8输出局部聚合按诊断门槛进入；E3/E5未达门槛不增加复杂内核。

### 性能判断

固定设备、类型四元组、op、索引、layout、N、输出约定和计时边界：

\[
G=\exp\left(\frac1M\sum_i\ln\frac{t_{oldbest,i}}{\min(t_{oldbest,i},t_{candidate,i})}\right).
\]

同批使用共同vendor定义时，新旧GM之比等于G。候选被加入离线最优包络后数学上不会变差，因此还必须报告独立候选相对旧最佳的GM、适用子集、胜出比例、回退和重复波动；不能仅凭包络不下降判成功。保留所有有效FAIL耗时，但精度、非有限输入、编译/执行错误分别标识，未通过正确性者不得推荐生产使用。

主性能继续 `ms=process_cpu_ms+gpu_ms`；完整采样无分段事件，诊断另行执行。regular/mixed入口现有prepare/out边界差异写入元数据，不据此制造跨类型收益，不移出必要转换/初始化/归并。吞吐和逻辑带宽仍使用原定义，不冒充实际HBM利用率。

四mixed组合全部正确性回归，性能先两种FP32宽输出；通用新机制按实际计算策略覆盖regular。按行长分位数、NNZ质量分布、空行率、run长度、局部重复分组，矩阵名字只作证据索引。旧30矩阵是开发回归集，参数冻结后再测未参与调参的矩阵家族；构造保持行长但改变列局部性、保持NNZ但改变长尾的受控负对照，检验因果和泛化。

small smoke→原pytest quick/normal→真实矩阵交错重复→nsys/编译元数据，继续使用原入口、marker、共享容差和runner。nsys足以分析kernel数/时序；结合编译寄存器/shared信息可筛掉明显差实现，但没有NCU不能断言cache命中、实际带宽或stall原因。目标子集稳定完整收益约1.2×可作继续参考；更小收益须超过重复噪声，不能预先承诺全体GM增长。

代码设计关卡：固定类型的循环状态；同形状branch合流；尾部masked index；空行/重复指针/重复项；conj只作用A；部分和不提前窄化；合法strided out与别名；索引回退不换算法。不能依靠测试skip掩盖编译错误，也不能以源码审查代替计算节点编译。

## 7. 研究与API依据及可迁移边界

- [Triton fused softmax](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)：复用融合、资源与并发评估方法，不照搬规则稠密行的负载假设。
- [tl.range](https://triton-lang.org/main/python-api/generated/triton.language.range.html)：循环流水与launch stage区别；滚动文档API必须回查实际3.6安装。
- [tl.load](https://triton-lang.org/main/python-api/generated/triton.language.load.html)：mask及NVIDIA cache hint语义；不能虚构跨后端等效。
- [tl.histogram](https://triton-lang.org/main/python-api/generated/triton.language.histogram.html)：N3分段head构造的候选原语，目标后端lowering仍未测。
- [Triton v3.6.0 histogram定义](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/language/core.py#L2545)、[该版本公开language导出](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/language/__init__.py)：核对histogram存在及未公开键值sort；不以滚动文档补全不存在的API。
- [Merrill/Garland merge SpMV](https://mgarland.org/papers/2016/spmv/)：平衡行边界和NNZ事件是思想，不保证本库C×L顺序事件与gather实现高效；已有merge算法不重新换名。
- [Ginkgo CSR策略](https://github.com/ginkgo-project/ginkgo/blob/develop/include/ginkgo/core/matrix/csr.hpp)：区分classical、NNZ load balance和merge-path；不同结构用不同分工，不声称存在单一通用赢家。
- [Sputnik论文](https://people.eecs.berkeley.edu/~matei/papers/2020/sc_sparse_gpu.pdf)、[源码](https://github.com/google-research/sputnik)：子组、对齐与面板复用；其深度学习矩阵行长分布不同于科学矩阵，row swizzle的构建成本不能隐藏。
- [GE-SpMM](https://arxiv.org/abs/2007.03179)：行缓存与合并工作；只迁移能在当前N、布局、实际复用中兑现的部分。
- [非Raw TLE Lite](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-lite.html)、[Struct](https://docs.flagos.io/projects/FlagTree/en/latest/user_guide/use-tle-struct.html)：用于控制布局/存储/可验证的数据流；滚动示例不代表所有0.6/0.7/HCU发布包支持。

本轮只交付上述规划与证据复盘。没有新的性能结果；没有新增公开算法名；没有更改旧算法或默认路由。

## 8. 2026-12-08 实测反馈与优先级修正

本节更新前文规划的验证状态，不修改算子或默认路由。来源为
[`12.08cudadata` 完整复盘](../../../test_mixed_data/12.08cudadata/analysis/REPORT.md)；
其中实际测量目录为 `12.07data`。新旧均使用同批、同条件的逐矩阵最佳，旧集合包含显式S128；
保留精度FAIL的有效耗时，不以分段之和替代完整时间。

| 路线 | 实测反馈 | 后续修正 |
|---|---|---|
| N2 CSR owner-state、Raw cursor | 四mixed×三op×30矩阵均无新增最优胜出；Raw仅regular有少量定向增益 | 不再称为mixed优化成功。保留负结果；下一项先固定Q/warp/精度，验证owner复用、搜索和flush成本。限界单调搜索必须与已有NNZ-local首尾限界区分，不能换名重做 |
| N2 COO owner-state / Raw owner | regular FP32整体最佳GM提升约5.41%/10.38%/9.66%（non/trans/conj）；mixed只有共同11矩阵，宽输出约7.06%–12.79% | 提升优先级，非Raw为主、Raw互补。先补齐mixed30矩阵，再以相同NNZ/program与warp数隔离状态机制和配置收益 |
| N3 CSR rowboundary | mixed零新增胜出；单算法GM较均衡，但长行窗口串行工作明显 | 不扩大R、不向所有结构推广。保留当前候选，只有找到胜旧最佳的结构族和可解释成本后才继续 |
| D2 Raw warp-private | 默认mixed/non相对旧最佳整体慢约6倍 | 降为低优先级有限grid/资源排错；无证据不扩展版本 |
| N1/D1 直接计算与布局 | scalar-bound仍赢四mixed/non的40%–56.7%矩阵；vector/aligned/static等补齐中长行 | 在已有合法字段上做有限配置控制；真正新增指令/加载调度版本需先有生成代码与完整时间证据，不重复双累加改名 |
| 长尾producer/consumer分工 | mip1 cooperative的producer占独立诊断分段和约56.1%；当前新消费者未赢旧分工 | 将producer数据流及中行负担列为主实验；同时保留旧三层、有界队列、S128和NNZ-local，先解释已有方案为何没有兑现收益 |
| D4/N6 SpMM shared multipanel | 仅regular FP32/N1局部套件，337完整条件零胜；没有mixed/N≥8结果 | 当前是N1负对照，不能否定宽面板，也不能宣称成功。下一批优先N32/64/128、mixed宽输出、register/shared同配置，避免N1扫描阻断目标 |
| N9 调用链与baseline | 同次ms公式核对通过；regular COO complex conj有canonical断言、regular CSR转置及SpMM多种baseline适配缺口 | 先修已定位的适配/异常记录。用同一次nsys区分kernel与提交间隙；不把独立compute与full相减认定CPU开销，不移走必要run工作 |

验收顺序修正为：补齐COO mixed与SpMM目标宽度 → 原有强算法有限配置与同形状机制对照 →
结构分组的交错重复和留出验证 → 只有确有新数据流与完整收益证据时才另立独立算法。
三个CSR研究分支（直接映射、长尾producer、owner查找/flush）可以并行，但不再为每个想法立即增加公开名称。
D3/N4流水、E3长行pipeline、E4局部聚合和E5共享哈希仍保留条件门槛，不能因为有TLE/Raw接口就直接进入实现。

baseline诊断单独进行：mixed同半精度输出的高倍转置时间比伴随厂商FAIL；
先选有限输入、有限reference且FlagSparse有PASS的组合做直接Generic诊断，不能据当前通用reason认定初始化故障，
不能用预转FP32或放宽容差掩盖问题。当前硬件结果仅限CUDA，不外推DCU。

同批加入候选后的最优包络不下降是数学性质，不是验收成果；必须同时报告新增胜出、独立候选回退、
重复波动和完整矩阵覆盖。完整命令继续在聊天给出，不在本文加入尚未验证的新CLI。
