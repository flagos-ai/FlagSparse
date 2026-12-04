# 非 Raw 状态流、行边界归约与多面板复用实施方案

日期：2026-12-03。目标：`FlagSparse-main/zyq_sparse`，当前 HEAD `cd8660b2fd1b2704b66d449129e83435947954e4`。本文是 [非 Raw 复盘](SPMV_NONRAW_PORTFOLIO_REVIEW_20261203.md) 的细化方案，**四个候选与 Raw 过滤已完成源码接入，尚未进行硬件编译、正确性和性能验收**。本轮修改既有源码及文档，不运行算子、pytest、功能导入或离线编译，不暂存提交，保留原工作区修改。

## 1. 交付对象与不变项

| 算子 | 独立名称 | 机制 | 最强必要对照 |
|---|---|---|---|
| SpMV CSR | `csr_owner_state_stream_atomic` | NNZ 连续流，复用 owner/end，状态变化才归并提交 | `csr_nnz_local_reduce_atomic`、旧 merge、row-vector、整体旧最佳 |
| SpMV COO | `coo_owner_state_stream_atomic` | 保存全部 lane 的 owner/部分和，变化才提交 | 旧 segmented stream、runclass、整体旧最佳 |
| SpMV CSR | `csr_rowboundary_stream_reduce` | 从行片段起点生成 head，替代逐 NNZ owner 二分 | 同配置 `csr_rowgroup_stream_reduce`，scalar/static/S128 |
| SpMM CSR | `csr_shared_multipanel` | 同 CTA 多面板消费同一 shared A/index 块 | 等覆盖宽度的旧 row-panel、kparallel panels，整体旧最佳 |

四个名称都通过现有 `alg/config` 入口，不新增顶层算子 API。前两项先实现；行边界和 shared 多面板先完成小规模机制验证，再进入完整性能验收。不会为了凑名称改变旧算法计算体。纯 TL 扩大面板是旧配置对照，不另注册同义算法。

保留原默认路由、旧算法和配置、NNZ compact/fixed、prepare 生命周期、缓存/图绑定范围、C API JIT 契约。所有专用配置隔离。无新跨调用 owner-map、排序缓存、调优器或 Python 文件。不引入 Raw、专用汇编、异步拷贝或 Tensor Core。

支持目标是六种输入类型及四种半精度组合，按实际能力逐项接通：

| A 与 RHS 输入 | CSR SpMV 计算/状态/atomic | COO SpMV 计算/状态/atomic | 新 CSR SpMM 计算 | 输出 |
|---|---|---|---|---|
| FP16 / BF16，同类型输入 | FP32 | FP32 | FP32 | 同输入或 FP32 |
| FP32 | FP64 | FP32 | FP32 | FP32 |
| FP64 | FP64 | FP64 | FP64 | FP64 |
| complex64 | FP32 实虚分量 | FP32 实虚分量 | FP32 实虚分量 | complex64 |
| complex128 | FP64 实虚分量 | FP64 实虚分量 | FP64 实虚分量 | complex128 |

这是沿用各格式当前策略，**不把 CSR 的 FP32→FP64规则套给 COO/SpMM**。helper 显式接收 ACC；原 FP 融合策略按调用路径保留，不借共享 helper 统一修改。异类型输入、INT8、其他输出组合不扩展。

## 2. CSR/COO owner 状态流

### 2.1 与旧算法的实质差异

- CSR 旧 NNZ-local 以单 tile 定位、scan和写回；新算法让一个 program 连续处理多个 tile，跨轮保存每个位置的 owner/end/部分和。省的是重复 owner 定位及不必要的 scan/提交，不只是扩大一个 tile。
- COO 旧 stream 每轮执行 scan，再保留最后一段 carry；新算法保留全部位置的状态，owner 向量未改变时整轮不 scan。COO 仍必须读取每轮坐标，不声称省去这些读取。
- 既有 Raw `csr_cursor_stream_atomic` / `coo_owner_stream_atomic` 使用更细的 warp 控制；本方案使用普通 Triton program 一致分支，不能声称等价独立 warp。旧 Raw 名称与实现原样保留。
- 不增加全局任务领取、队列或跨 program 等待。所有 NNZ program 使用原格式输入，跨 program 通过同精度浮点 atomic 合并。

### 2.2 任务与配置

`T=block_nnz`、`B=blocks_per_program`、`Q=T*B`。program `pid` 拥有 `[pid*Q,min((pid+1)*Q,nnz))`；第 j 轮处理 `pid*Q+j*T+arange(T)`。

| 参数 | CSR | COO | 校验/实验范围 |
|---|---:|---:|---|
| block_nnz | 64 | 64 | 32/64/128；逻辑宽度，不等于物理 warp |
| blocks_per_program | 4 | 4 | 1/2/4/8；Q派生，不另暴露冲突参数 |
| num_warps | 2 | 2 | 用原合法 launch 能力校验；内置保守值按既有规则选取 |
| num_stages | 1 | 1 | 首轮固定1，不同时加入流水变量 |
| flush_mode | `change` | `change` | `change/chunk`；chunk每轮提交，作为内部消融 |
| owner_reuse | true | 不接受此字段 | CSR true/false；false每轮定位，不强制改变flush策略 |

数值策略、后端能力和非法配置在 launch 前检查。显式非法参数报错，不裁剪。不要把 `owner_reuse=False`、`flush_mode=chunk` 另注册为算法。

### 2.3 固定类型的状态协议

状态是 `[T]`：`owner:int64`、`valid:int1`、CSR的 `row_end:int64`、`partial_re:ACC`；复数另有 `partial_im:ACC`，实数编译时删除。全局位置和指针算术为 int64。首轮单独 prologue，完成首轮owner定位并将第0轮乘积写入partial；后续从j=1开始，避免遗漏首轮、未初始化状态或空状态 flush。

CSR 首轮用 upper-bound：

```text
owner = upper_bound(indptr, position) - 1
indptr[owner] <= position < indptr[owner+1]
```

对重复行指针必须越过全部空行；不能换 lower-bound。`owner_reuse=True`时，后续仅 `new_valid & (~old_valid | position >= old_end)` 的位置重定位；False时对全部new_valid位置重定位。首版使用 masked 二分，不加入线性走空行、邻行猜测或指数探测。COO每轮按实际op读取输出坐标。

后续轮次协议：

```text
changed = any((old_valid != new_valid) |
              (old_valid & new_valid & (old_owner != new_owner)))
if flush_mode == chunk or changed:
    flush(old_owner, old_valid, partial)
    clear ALL partial lanes
install new owner/end/valid
partial += masked contribution
```

结束后对剩余状态 flush。尾轮有些位置变无效时，也必须先按旧 valid 提交旧贡献。不能先安装新 owner 或用 new_valid 过滤旧部分和。

### 2.4 Flush 的合法 Triton 表达

prev/next 下标先夹到 `[0,T-1]`，不能靠 `where` 避免越界 gather。基于**旧状态**构造：

```text
head = lane==0 | ~valid | ~previous_valid | owner!=previous_owner
tail = valid & (lane==T-1 | ~next_valid | owner!=next_owner)
```

无效数值先置零。`tl.associative_scan` 的纯 `@triton.jit` combine：右输入带head时重开段，否则相加；head用OR传播。复数两个分量共享head。scan后仅tail做 `tl.atomic_add(..., sem="relaxed")`，无效owner对应的地址也用安全owner构造后再mask。首版全部段都atomic，不混入完整行直接store。

COO owner不必单调；相同key不连续会形成多个提交，atomic仍得到同一输出。CSR没有跨空行的线性遍历。只要所有lane的owner未变，每个partial的多轮贡献仍属于同一owner，后续scan合并正确。

### 2.5 正确性不变量与输出

1. `(pid,j,lane)` 对有效NNZ是互斥完备的映射。
2. 每个partial只包含当前owner尚未提交的贡献。
3. flush提交旧状态后清空**全部**partial；只清变化lane会重复计算。
4. owner/valid变化、轮次结束、program结束均有唯一处理路径；无跨CTA自旋/屏障。
5. 输出先清零，空行/空输出正确；FP32宽输出不经过半精度中间缓冲。

目标out恰为计算类型且满足原stride/别名契约时，可直接作为累加目标。否则分配计算精度缓冲，最后写回out；例如CSR FP32输入需FP64缓冲，不能atomic到FP32输出。复数按真实分量stride寻址，不用可能复制的reshape写回。清零、缓冲及最终cast/copy纳入run。无NNZ仍给出全零。

### 2.6 成本与适用条件

设某program实际J轮、有效NNZ为z、重新定位位置数为d、flush次数为F、各次flush的局部段数为s_f：

| 成本 | 每轮定位/提交对照 | 新状态流 |
|---|---|---|
| CSR定位 | 约z次owner定位 | 首轮＋失效位置，共d次；单次仍二分 |
| scan | J次宽T scan | F次，`1<=F<=J`（非空program） |
| atomic | 每轮局部段总数 | `sum(s_f)`；长run可减少，随机COO不保证 |
| 状态 | 短生命周期块数据 | 长期存活owner/end/partial，新增寄存器压力 |
| 控制 | 固定逐块工作 | 每轮统一变化检测及分支 |

固定Q比较 `(T,B)=(32,8)/(64,4)/(128,2)`，避免把program数量和提交粒度同时改变后混称状态收益。CSR分别关闭reuse和改chunk flush；COO只比较flush。计数版每program写独占小计，host汇总在独立诊断，正式采样无计数读回。

长行覆盖多轮、owner稳定且有效program数量足够时有望获益；大量短行、乱序COO短run或寄存器spill是负对照。只减少搜索/atomic但没有完整run收益，不扩张候选。增加空行间隔的实验应保持非空结构，计算主体不应线性走空行，但全输出清零仍随输出长度增加，二者分开解释。

## 3. 行边界驱动归约

### 3.1 分工与旧实现对照

`csr_rowboundary_stream_reduce` 保留旧 rowgroup 的R行窗口独占输出和连续NNZ扫描，**只替换分段head的构造方式**。旧实现给T个位置做upper-bound；新实现从R个行片段起点生成T个head。不是新的跨program长行均衡算法，超长行窗口仍可能拖慢。

起点：`rows_per_program=8, block_nnz=128, num_warps=2, num_stages=1`。候选R=8/16/32、T=64/128/256；与旧rowgroup同R/T/warps/精度/scan对照，不以旧默认和新调参值制造收益。

### 3.2 张量表达

加载 `[R]` 的start/end:int64，窗口NNZ为 `[P[first],P[last])`。每块 `[b,e)`，`e=min(b+T,window_end)`：

```text
lo = max(start,b)
hi = min(end,e)
active = row_valid & (lo < hi)
local_start = where(active, lo-b, 0).to(int32)
head[T] = tl.histogram(local_start[R], num_bins=T, mask=active)>0
```

有效local_start严格在 `[0,T-1]`，所以只有局部bin安全转int32，全局地址不窄化。输入histogram为一维整数 `[R]`，输出 `[T]`。乘积按 `position<e` mask加载，沿T做带head scan。

行片段结果：`pick=clamp(hi-b-1,0,T-1).to(int32)`，先合法gather，再按active屏蔽并加到 `[R]` 行累加器。循环结束直接按out stride写回。全空窗口跳过NNZ循环但仍写零；M=0不launch。

### 3.3 正确性与成本

有效CSR行片段互不重叠，每个起点唯一；跨块行在下一块0位置重开段，两个片段在该行ACC中相加。重复行指针对应空行，不生成head。不是普通前缀和相减，不引入其抵消误差；仍遵守共享容差。

旧定位约T×log2(R)次指针探测，换为R次区间求交及一个T-bin histogram。scan/gather数量基本保持。histogram可能使用shared原子、布局转换或增加寄存器，API存在不代表代价小。上游3.6有mask histogram，但不能由scan能力推导所有FlagTree后端都能高效编译它。

先在原accuracy文件加入head准确性及整算子小测试；若实际lowering不可用，明确能力缺失，不静默换回旧rowgroup；普通编译bug仍FAIL。若同配置完整时间无收益，保留负结论，不继续叠加预取等变量。

## 4. SpMM 多面板复用

### 4.1 已有功能与必须区分的变量

当前 `csr_row_kparallel` 的 `panels` 已对应 `BN=block_n*panels`；`csr_row_panel` 的 `panel_accumulators` 则是行内K位置的累加链数量，不是输出面板数量。

新候选不把这两种旧配置换名。引入shared后，面板consumer从shared取同一A/index块；与独立panel CTA相比理论上减少重复全局请求，但**与同覆盖宽度的纯TL合并面板相比，没有额外必然的全局字节节省**。胜负来自跨warp广播、寄存器生命周期和布局转换的实际代价。

旧AlphaSparse移植内核虽有shared staging，但不能将其没有显式同步的写法当成本方案跨warp交换已验证。新同步协议独立证明和测试。

### 4.2 CTA与配置

逻辑输出 `[R,P,BN]`：R行、P个相邻面板，每面板BN列；grid为 `(ceil(M/R),ceil(N/(P*BN)))`。每CTA统一处理R行最大行长的K分块，消费者无独立while，不声称warp specialization。

首个共享交换原型采用 `tile_rows=2, block_k=W, block_n=W, panels=2, panel_accumulators=2, num_warps=4, num_stages=1`，W为实际subgroup宽度。这样先建立每warp完整覆盖一段K和一个面板的映射，避免首轮就把不足一个warp的物理重复布局混入同步验证。显式block_n不按N裁剪；N=0直接返回空输出。

- 首轮R=1/2、P=1/2/4，限制 `num_warps=R*P` 且目标合法；BN/K先分别取W或2W，不开放无界组合。
- `P=1`量出shared自身开销；P=2/4验证多消费者。
- ACCS固定2先隔离存储机制，后续才比较1/2/4。
- 拟加本算法专用 `staging=shared/register`：shared是主实现，register在相同输出/累加器分工和layout下，由每个P消费组直接读取自己的A/index，不能沿用shared的p==0加载mask；作为内部对照，metadata必须如实记录，绝不静默切换。

CUDA W=32时，多面板收益先观察N=64/128；N=32作为仅一个有效面板的负对照，不能期待共享两个消费者的收益。BN/K小于W（例如BN=16服务N=32）列为第二步布局实验：先验证物理重复lane的写消除、producer所有权及编译结果，再扩展合法配置。HCU W=64单独确定候选，不照搬CUDA的32。complex128若资源压力过高，先降低R/P，不能未验证便缩BN并宣称映射相同。

显式布局候选：sizePerThread `[1,1,1]`，threadsPerWarp `[1,1,W]`，warpsPerCTA `[R,P,1]`，order `[2,1,0]`，W来自目标subgroup。K生产与N消费的末维长度不同，但行/面板映射一致。必须验证TLE实际BlockEncoding/切片布局及broadcast保持warp归属的约束，不能硬编码W=32；不支持的组合明确不可用。

### 4.3 唯一写入、同步与消费

每CTA分配 `sA[R,K]`（存储分量类型）和 `sI[R,K]`（合法执行索引类型）；复数sA有实/虚两份。关闭不适合一维访问的MMA swizzle，使用该版本已支持的普通shared分配接口。

1. 构造 `[R,P,K]` 生产索引，**只有逻辑p=0消费者组负责写**同一行sA/sI。越界K写零/安全index，消费mask仍按实际行长。
2. 所有CTA线程到达块级barrier。
3. 编译期逐K位置从shared读取；按实际B stride加载 `[R,P,BN]`，消费时提升计算类型，以k%ACCS进入独立累加链。没有 `[R,K,P,BN]` 常驻累加器。
4. 所有CTA线程到达第二个barrier后才能重写shared。
5. 完成全部K块后合并ACCS，按实际out stride唯一写回。空行累加器为零，不独立清零输出。

首版采用已在库内使用的 `gpu.alloc/local_ptr` 配合 `tl.store/load` 和**显式** `tl.debug_barrier`，不假设gpu.copy自带跨warp同步，不引入Raw。尾行、尾面板只mask访存，不能让部分线程跳过barrier。producer必须有唯一shared写所有者；不能由多个P组覆盖同一地址。register对照去掉shared和相关barrier，其余循环和累加器归属相同。

### 4.4 成本及平台门槛

数值累加器约 `R*P*BN*ACCS*components*sizeof(ACC)` 字节逻辑存储；实际每线程寄存器由layout/compiler决定。单缓冲shared为 `R*K*(sizeof(A_storage)+sizeof(index_exec))`；复数A按两个分量计。每K轮增加两次CTA barrier和shared读写。

对于一组P个完整面板，独立面板CTA的A/index逻辑重复读取节省上界是 `(P-1)*nnz*(sA+sI)`；全N应使用下述Qn/Gn公式，L2可能已消除部分。B读取约 `nnz*N*sB`，其随机访问不因shared A/index而减少。因此低N、小行或B延迟主导可能无收益；中长行和多个有效面板才是主要目标。

更完整地，令 `Qn=ceil(N/BN)`、`Gn=ceil(Qn/P)`，分离面板与合并面板的A/index逻辑请求分别约 `Qn*nnz*(sA+sI)` 和 `Gn*nnz*(sA+sI)`。对于恰好P个完整面板，忽略cache时，节省占主要输入流量比例约 `(P-1)*(sA+sI)/(P*((sA+sI)+BN*sB))`。FP32+int32、BN32/P2约2.94%；half+int32、BN32/P2约4.29%。这些仅是简化请求模型，说明不能单凭元数据复用预测成倍加速；不含输出、指针及mask开销。

必须同时比较：旧row-panel `tile_n=P*BN`；旧kparallel `block_n=BN,panels=P`；新register；新shared。固定R、有效输出宽度、warp和求和顺序能固定的部分；kparallel的BK维累加是另一分工，不能把差异全归给shared。

CUDA先验证非Raw布局、分配、barrier与real/complex shared交换；HCU需分别确认实际wheel的layout、local_ptr和barrier lowering。0.7.0 HCU未声明set_layout，不能自动标支持；0.7.1a1有layout声明也不是本kernel已验证。普通Triton两类SpMV不依赖这些TLE能力。没有Clang不应阻断任何本方案候选。

## 5. 生命周期、规格与源码落点

| 范围 | 既有文件中的增量 | 关键契约 |
|---|---|---|
| CSR SpMV | `_spmv_csr_config.py`、`_spmv_csr_kernels.py`、`spmv_csr.py` | 新规格/纯TL独立kernel/run；不能放进会触发TLE gate的PORTFOLIO集合 |
| COO SpMV | `spmv_coo.py`、`_spmx_column_config.py` | 独立state集合加入native原子路由；不能加入现Raw专用`_COO_OWNER_ALGORITHMS` |
| CSR SpMM | `_spmm_csr_config.py`、`_spmm_csr_kernels.py`、`_spmm_csr_runtime.py`、`spmm_csr.py` | 独立shared/register分支；config按实际N/stride解析；不进入旧TLE直接绑定 |
| 测试/交付 | 原三个benchmark、`benchmark_utils.py`、原accuracy/CI、runner、registry和支持表 | 同一规格驱动查询、执行、过滤；不新增测试框架 |

CSR SpMV先经过现有`_spmv_execution_matrix`，trans/conj每run重建；conj已作用A，kernel不二次共轭。COO按op交换row/col，conj只改A虚部；新atomic不排序、不coalesce。SpMM继承原route的A准备生命周期，opB只应用一次、按最终stride读B，不额外物化来改善计时。

六种dtype、SpMV三op、SpMM三opA×三opB及row/col/合法strided布局按规格覆盖；不越过原索引限制。CSR prepared固定路由与COO已有可切换run语义各自保留。索引回退只对明确兼容错误做同算法重试，保留ACC、out、op、config。原始输入别名、内部重叠、out形状/类型和返回身份均照常校验。

metadata记录实际kernel/配置/计算与输出类型、owner复用/flush策略或head来源、staging/layout/shared字节、B/out stride、执行边界及未验证状态。诊断计数与正式metadata区分，不为正常run增加GPU计数读回。

## 6. 排除 Raw 的统一测试契约

### 6.1 实施前 CLI 限制（历史说明）

- 现有三脚本均支持逗号`--alg`列表；专用`--config`仅允许单个显式算法。
- 当前没有`--exclude-raw`。CSR SpMV的`--exclude-tle`会同时排除非Raw layout/shared，不等价于禁用Raw。
- 当前Raw名称为CSR `csr_warp_private_reduce`、`csr_cursor_stream_atomic`，COO `coo_owner_stream_atomic`；CSR旧ABC shared/layout与D1不是Raw。
- SpMM CSR目前无这三项Raw候选；旧alpha TLE保持其实际支持范围。现mixed公共选择尚未统一消费SpMM的`exclude_tle`字段，因此未来只排Raw逻辑须在共享选择处明确实现，不能复用一个未覆盖全部路径的过滤分支。
- SpMM regular旧入口不能直接满足全部metrics/opB/N列表要求。当前`--type-combos`解析器只接受四种半精度组合，**也不能用FP32:FP32:FP32借道该入口**。现有regular命令使用`--dtypes`、逐N调用、opB=non；准确性仍由原pytest覆盖其它opB。实现时在原regular SpMM benchmark增量接入现有metrics工具及必要opB传递，不扩大type-combo规则或改用半精度参考链路。
- mixed显式列表严格验证每个算法/op；不能把non-only短行族与trans放进同一显式列表。compare按合法交集枚举。

实施前可用的排除办法：CSR以`compare --exclude-tle`建立纯TL全枚举，再用六个非Raw TLE名称另测；COO用显式非Raw名单；SpMM直接compare。分批结果须按相同条件匹配，不混用不同baseline漂移解释微小收益。这只是过渡；不能误称一次完整非Rawcompare。

### 6.2 已接入的最小支持（源码状态）

1. 在算法规格显式声明 `uses_tle_raw`（与`uses_tle`分开），包括间接依赖；新四项均false。Raw资源准备和Clang解析只在确认选择Raw后发生。
2. 在原共享参数helper增加 `--exclude-raw`，覆盖regular独立脚本和type-combo路径。compare/all按规格过滤，打印原因；显式Raw与该开关冲突报错，不静默改算法。现`--exclude-tle`语义保持。
3. 现pytest注册标准marker `tle_raw`：按Raw参数单元标记，不能整个CSR portfolio函数标记而丢掉D1。硬编码跑Raw但nodeid无算法名的诊断/COO测试也标记。纯策略检查无需GPU Raw时不误标。
4. 原runner透传`--benchmark-args`及`--pytest-args`即可，默认不自动过滤；不新增第二套runner或环境变量开关。
5. 验证过滤后仍保留D1/旧非Raw TLE；无需Clang但有非Raw能力的环境不误skip；新增代码/编译故障仍FAIL。
6. regular SpMM的吞吐/逻辑带宽复用现有`tests.utils`模型，在原计时与参考链路追加字段；其opB选择经原API只处理一次，实际shape/stride纳入case。先用non保持旧结果回归，再覆盖trans/conj；不把仅适用于半精度的公共golden代码直接用于复数regular。

准确性使用标准 `-m 'not tle_raw'`，性能用 `--alg compare --exclude-raw`。**两项过滤现已接通；runner 会把用户 marker 与算子 marker 取交集，避免后一个 -m 覆盖算子范围。** 完整命令直接提供给用户，不写入本规划文件。

## 7. 原 pytest 覆盖

在原CSR/COO SpMV和CSR SpMM accuracy文件增量增加`owner_state`、`rowboundary`、`multipanel`可读test ID，维持原operator marker、QUICK_MODE、共享golden/容差及JSON。新组统一regular/mixed ID；旧套件不能仅靠`-k mixed`声称精确划分全部dtype。

| 组 | quick必须覆盖 | normal扩展 |
|---|---|---|
| 状态流 | NNZ=0/1/T−1/T/T+1/Q−1/Q/Q+1；单lane变owner；仅valid变化；跨program长行；无序/重复COO；change/chunk | 四种合法CSR索引、COO int32/int64；大空行跨度；固定坐标改变run；reuse关闭；长抵消和输出热点 |
| 行边界 | 全空窗口、连续重复P、R尾部、跨块行、尾块；head与CPU期望逐项比较 | R/T组合、超长行负对照、合法混合索引、histogram所需平台能力 |
| 多面板 | P=1/2、R尾部、空行、K尾、N=1/7/16/31/32/33/64/65；shared/register；跨warp多轮交换 | P=4、N=128/256、opB/布局/stride，K/ACCS配置；共享写所有权和同步压力 |
| 通用 | 四mixed组合＋regular四类型、适用全部op；宽输出不回转、NaN out及身份、输入不变 | 合法strided out、别名拒绝、prepared/config/op冲突、int64 auto/strict回退 |

quick使用小矩阵保留类型和op覆盖，normal扩大边界而不是将全部特殊样本做无意义笛卡尔积。复杂conj非对称输入区分A.T/A.H，不能只用实矩阵验证。输入非有限值与reference溢出另记，不放宽容差。

契约测试禁止新候选计算阶段调用旧计算kernel、额外排序或生成owner-map；允许纯数学helper以及原CSR转置生命周期本来需要的排序，不能用全局禁止argsort误伤trans/conj。COO状态流全程不排序。只明确能力缺失允许SKIP；普通Triton编译、配置和执行故障必须FAIL。

## 8. 性能、诊断与停止门槛

计时始终 `ms=process_cpu_ms+gpu_ms`；完整采样不插入分段事件，诊断另跑。保留main各入口prepare/稳态边界和现采样过滤。新增状态定位、head生成、scan、shared同步归入compute；原转置/转换仍按原边界归类。所有必要初始化、cast、copy和归并计入run。保留准确性FAIL有效时间及cuSPARSE字段，不把FAIL计时删掉。

### 同批实验顺序

1. smoke：新四项各自所有类型/op、关键边界、返回身份；仅机制小样本。
2. 原quick/normal非Raw回归；确认新旧默认及索引契约。
3. regular、mixed分别non性能，全30矩阵；SpMM先N=32。compare排Raw保留非Raw TLE；CSR旧S128另行单配置同批加入。
4. 状态流固定Q/T逐项改变reuse/flush；行边界只改变head构造；SpMM等R/总N宽度/warps对照register/shared及旧合并面板。
5. 扩展trans/conj、SpMM opB、两布局、N=8/64/128。这些是泛化与生命周期回归，不能把CSR每run重建成本误归state kernel。
6. 代表结构用单显式算法`--profile nsys`、编译元数据和独立计数版；不要把profile用在compare或正式计时中。

### 诊断指标及解释

- owner：重新定位有效lane数/总NNZ、指针探测、flush轮数/有效轮数、提交段数；不是实际atomic冲突或cache命中率。
- boundary：histogram调用数、有效行片段数、窗口NNZ分布、生成代码寄存器/shared；不能只根据少了二分估计收益。
- multipanel：理论全局A/I请求、shared字节、barrier数、寄存器/shared及nsys活动时间；无硬件计数器不宣称实际HBM流量下降。
- 正常输出保留吞吐、逻辑带宽和prepared wall时间；逻辑带宽不代表实际显存利用率。

按固定条件报告旧最佳与加入候选后的最佳GM、候选自身GM、胜出比例、回退和方差。S128是旧算法的一组配置，不遗漏也不冒称新算法。共同baseline下，最佳改进等于逐矩阵旧最佳时间/新最佳时间的GM；精度标识与有效时间分别保留。Raw排除范围写入结果，不能拿含Raw的旧范围直接解释算法收益。

必须有与目标结构相同但未参与调参的保留矩阵族。另构造固定NNZ/行长改变空行跨度、固定坐标改变COO顺序、固定行长改变x/B局部性的因果对照。名字只作样本索引，不作为路由条件。

机制收益先超过交错重复噪声；目标子集稳定完整收益约1.2×可作继续投入参考，并要求最终改善同条件整体最佳。若状态流大多数轮flush、histogram抵消搜索节省，或shared输给纯TL同宽面板，则停止该配置/分支扩展，保留结果，不能隐式切成旧算法来宣布成功。

## 9. 实施分步与静态审查

1. 固定当前commit/diff和旧kernel摘要；补`uses_tle_raw`、过滤契约及精度规格，不动默认。
2. 实现CSR状态流实数/复数、计数版及原测试；再将同一数学协议用于原生COO，保留各自精度/op处理。
3. 实现行边界head小实验及独立kernel；先确认mask/shape/API，再做完整对照。
4. 多面板先register分工，确认等宽对照；再shared唯一写＋双barrier，分后端验收。
5. 接入原benchmark/pytest/runner/registry/文档；核对高层→prepare/run→fallback→kernel→out所有参数，完成AST/diff检查。
6. 交计算节点依次smoke、normal、性能和消融；源码接入、硬件正确性、性能收益分别记录。

静态重点：循环phi状态类型/形状不变；constexpr分支不污染旧kernel；scan combine纯函数；局部int32转换的范围证明；gather先夹紧；complex stride；同一CTA所有线程经过相同barrier序列；不能只凭AST通过声称Triton可编译。

## 10. 证据与API

- [既有非Raw复盘](SPMV_NONRAW_PORTFOLIO_REVIEW_20261203.md)：官方版本边界、十方向处置及测试数据来源。
- [`_spmv_csr_kernels.py`](../../src/flagsparse/sparse_operations/_spmv_csr_kernels.py)：NNZ-local、rowgroup、portfolio及现非Rawshared实例。
- [`spmv_coo.py`](../../src/flagsparse/sparse_operations/spmv_coo.py)：旧stream、Raw owner集合与原生run。
- [`_spmm_csr_kernels.py`](../../src/flagsparse/sparse_operations/_spmm_csr_kernels.py)、[`_spmm_csr_runtime.py`](../../src/flagsparse/sparse_operations/_spmm_csr_runtime.py)：旧panel/kparallel的真实计算与面板合并。
- [Triton histogram](https://triton-lang.org/main/python-api/generated/triton.language.histogram.html)、[固定v3.6源码](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/language/core.py#L2545)：一维整数mask histogram。
- [associative_scan](https://triton-lang.org/main/python-api/generated/triton.language.associative_scan.html)：tuple scan与纯combine；[debug_barrier](https://triton-lang.org/main/python-api/generated/triton.language.debug_barrier.html)：块内同步，非跨CTA屏障。
- [HCU 0.7.1a1能力清单](https://github.com/flagos-ai/FlagTree/blob/29928cf65d305321b4d8b8d8783c55037d0d680e/third_party/hcu/backend/tle_supported.py)：不以滚动声明代替实际安装与编译结果。

本方案没有把理论节省、源码接入或 API 可用等同于实机加速。用户授权后的源码接入状态见下节，硬件验证仍未执行。


## 11. 2026-12-03 源码交付记录

| 项目 | 已接入内容 | 待计算节点确认 |
|---|---|---|
| CSR owner state | 独立 kernel、复用 owner/end、旧状态先提交、计算精度 atomic；无 Raw/排序计划 | Triton 编译、竞争/抵消误差、完整运行收益 |
| COO owner state | 原始顺序、按程序整体 flush、无序重复项、真实 x/out stride | 不同 owner 顺序及热点的收益/退化 |
| CSR rowboundary | masked histogram 生成 head、segmented scan、夹紧 gather、每行唯一写回 | histogram 后端 lowering、跨块边界与长行成本 |
| CSR multipanel | 非 Raw 显式布局；p=0 唯一 producer；两次 CTA barrier；register/shared 对照 | 布局 lowering、共享读写一致性、shared 是否胜过等宽旧 panel |
| 测试与规格 | 原 accuracy/CI/compare/runner；`uses_tle_raw`；`--exclude-raw`；`tle_raw` 参数标记 | 无 Clang 环境不执行 Raw；能力缺失 SKIP、实际编译/运行故障 FAIL |
| 诊断 | 仅独立计数特化输出 program-wide owner work、histogram/片段计数 | nsys 与完整时间结合；不能把软件工作量称作硬件带宽/原子冲突 |

旧 JIT 计算体和旧默认配置保持对照；新增参数不跨算法继承。公开算法由原查询/prepare/run 调用，未新增顶层 API 或 Python 文件。`ops_support.csv` 中新增记录均为 `UNVERIFIED`。

数值规则仍分别采用 CSR SpMV 的 FP32→FP64 与 COO SpMV/CSR SpMM 的 FP32→FP32，不能跨算子混用。半精度累加与 atomic 全程 FP32；宽输出不先经过半精度缓冲。所有必要清零、转换和最终输出包含于 run。

SpMM regular 入口已增加 N 列表、opB 和现有实数吞吐/逻辑带宽字段；复数指标在现模型未定义时明确 N/A，不虚构 FLOP/字节口径。旧 regular vendor adapter 不支持 opB 转置的组合明确 N/A；mixed Generic baseline 保留其真实操作支持。

当前 CUDA 多面板能力门禁基于已审阅 FlagTree 0.7 包/API；HCU 显式布局依据 0.7.1a1+hcu3.6/wave64 声明，均未获得本次实机验证。普通 ROCm 稳定 0.7 不能仅凭版本号冒称具备 HCU 显式布局。三个纯 Triton 新算法不依赖这些非 Raw TLE API，也不要求 Clang。

完整命令直接交付在对话中，不在文档复制。先 smoke、normal，再同批 compare、S128 与显式配置消融；任何阶段失败先保留日志定位，不能通过创建 ready 文件绕过。

静态验收记录：23 个已修改 Python 文件通过 AST 解析，`git diff --check` 无错误；相对本轮开始时的摘要，三个内核模块原有 84 个 JIT 计算体全部一致。四个新算法各 36 条 dtype/op/index 支持记录均标为 `UNVERIFIED`，三个原 accuracy 文件不存在重复入口。未运行功能导入、Triton 编译、算子、pytest 或性能测试，未暂存/提交。

非 Raw 显式布局审查修正了多面板 rank-zero 控制归约及三维切片展开顺序，shared/store 的指针、数值、mask 使用相同 parent 编码。标量最长行控制的额外 `2R` 行指针读取对 register/shared 两组一致，并写入元数据；不能将这一静态修正称为已通过 FlagTree 实机编译。

## 12. 二次严格审查

后续交叉审查确认并修复了COO状态流与SpMM多面板的lazy out直写问题、regular SpMM指针类型参数未生效，以及部分执行错误被标成SKIP的问题。对应回归仍在原accuracy/CI文件；普通out路径、旧算法与完整计时口径不变。详见[二次审查与防复发记录](NONRAW_STATIC_REVIEW_AND_REGRESSIONS_20261203.md)，其中列出历史错误类别、固定检查要求、官方API依据及尚未实机确认的事项。不能用本节替代GPU编译/正确性验收。
