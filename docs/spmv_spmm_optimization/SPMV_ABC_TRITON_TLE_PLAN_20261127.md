# SpMV 优化三层落地论证：纯 Triton / FlagTree 0.5 TLE / FlagTree 0.7 TLE

日期：2026-11-27。目标：FlagSparse-main/zyq_sparse，基线 commit `8965258d949f3f3f55b0f18cfa40f894c825156c`。

状态更新（2026-11-29）：本轮七个同步候选已接入源码、benchmark 和原 pytest。只做静态检查，尚未执行 Triton 编译、kernel、pytest 或性能验证；未暂存提交。候选名称可以显式传入 benchmark，但不表示实机通过。保留已有算法、配置、默认路由和旧 TLE ALG1。

## 1. 这次决策建立在哪些实测结果上

以 [11.24 完整分析](../../../test_mixed_data/11.24data/analysis/REPORT.md) 为最新 CSR non 依据。旧最佳含 S128，精度 FAIL 的有效时间保留。

| 证据 | 对设计的约束 |
|---|---|
| 新 window/merge 默认均无胜出；regular/mixed 整体最佳 GM 不变 | 不再假设增加排序、队列或 scan 就会快 |
| 全配置事后最佳只提升约 0.159% / 0.137%，均来自 W=R=16 原序 | 作为等配置对照线索，不把它包装成排序成功；容量单轮须复验 |
| scalar/static 在多数短行矩阵胜出，row_vector 在 TSOPF 等胜出 | A/C 首先保留这些直接计算基底，不能用很慢的 window 当唯一对照 |
| BF16 宽输出 mip1/wiki/TSOPF 的 merge Q512 仍比旧最佳慢 2.84/2.58/3.12 倍 | 长尾方向要移除一类主要成本，微小调参不能成为主要成果 |
| mip1 的 >512 行 NNZ 占比约 60.9%，>1024 仅约 2.1% | 优先提高中长行吞吐，不能只盯最大行 |
| wiki 约 93.8% 行为空，>1024 行 NNZ 占比约 53.9% | 需要跨 CTA 分担长行，也必须约束空行遍历成本 |
| TSOPF >128 行 NNZ 占比约 98.2%，>1024 约 21.7% | 向量归约和部分长行拆分是合理基底 |

COO、CSC、SpMM 的主力选择沿用 [此前审阅](TLE_SPMV_ALPHASPARSE_REVIEW_20261126.md)，不是 11.24 新测结果：COO mixed runclass、CSC trans/conj scalar/vector、SpMM CSR row_panel 是后续扩展基底。不得把历史跨批性能数字当成本次同批对照。

实验修复前提：regular 的 all-ops/non 命令曾生成不同 RHS；后续按矩阵/有效形状/dtype/op 固定种子并核对指纹。补 mixed normal，验证诊断附件非零且可解压，记录部署源码和环境指纹。当前文档不实施这些修改。

## 2. A/B/C 是能力边界，不是同一算法的三个包装

| 层级 | 允许使用 | 本阶段不依赖 | 主要意义 |
|---|---|---|---|
| A：纯 Triton | tl.load/store/reduce/scan、普通动态/静态循环、既有 atomic | TLE、Raw、专用汇编 | 可移植的工作划分、直接计算与访问组织 |
| B：FlagTree 0.5 TLE | 该 tag 的 alloc/local_ptr、普通 tl.load/store、同步共享内存交换 | set_layout、BlockEncoding、新版 pipe、warp_specialize、显式 TLE barrier API | 在现有容器改变 loader/consumer 的数据交换方式 |
| C：FlagTree 0.7 TLE | 该 tag 的 set_layout/BlockEncoding、基础 SMEM、pipe/warp specialization 等声明能力 | A800 上的 TMA/WGMMA；未核实 main 新签名 | 明确 lane/warp 映射；成本成立后再做异步角色分工 |

用户已确认 0.5 环境：Python 3.12、Triton 3.6、Torch 2.8.0a0+5228986c39.nv25.05、CUDA 12.9、Ubuntu 24.04、glibc 2.39、GLIBCXX_3.4.33、CXXABI_1.3.15。满足官方 0.7 NVIDIA wheel 已公布的 ABI 要求，可以保留 SIF，用独立 venv 安装 0.7。尚未证明新环境的编译和算子兼容。

### 2.1 0.5 的准确语法边界

本次直接读取官方 `0.5.0` tag，而不是拿最新版 Wiki 反推旧接口：

- `triton.experimental.tle.language.gpu` 导出 alloc、copy、local_ptr、extract_tile/insert_tile、pipeline 和共享内存布局类型。
- `alloc(shape, dtype, layout=None, scope=smem, nv_mma_shared_layout=True)`。没有新版 alias/init_value/alignment 参数。通用稀疏 buffer 显式使用 `nv_mma_shared_layout=False`。
- 0.5 的 alloc 在解包 dtype 前做 `isinstance(dtype, tl.dtype)` 检查。实现保留 `tl.float32`/`tl.float64` 字面量分支，不能直接假设传入 constexpr dtype 一定可用。
- `local_ptr(buffer, indices=...)` 必须给出索引；多维索引须全标量或全为同形张量，没有新版 shape 广播参数。优先使用一维 buffer 和单个 `[R,V]` 偏移张量，减少兼容面。
- 0.5 的普通 copy 接口没有 mask 参数。尾块不要直接套新版 masked copy；用 masked `tl.load/store` 配合 local_ptr，并显式初始化 padding。
- 名为 `gpu.pipeline` 的类是 range 迭代器扩展，不等于新版有 acquire/commit/wait/release 的 `tle.pipe`。
- 发布源码中有旧 Raw CUDA 路径，但不能据此套用 0.7 的 Raw 参数、导入和工具链。B 首轮不依赖 Raw。
- B 的跨线程同步使用普通 `tl.debug_barrier()` 候选，所有 CTA 线程必须一致到达；先做跨 warp、缓冲复用的原子功能验证并检查 IR。不能把历史同索引 SMEM roundtrip 当作生产者/消费者同步已验证。

官方源码：[0.5 GPU 导出](https://github.com/flagos-ai/FlagTree/blob/0.5.0/python/triton/experimental/tle/language/gpu/__init__.py)、[0.5 core](https://github.com/flagos-ai/FlagTree/blob/0.5.0/python/triton/experimental/tle/language/gpu/core.py)、[0.5 types](https://github.com/flagos-ai/FlagTree/blob/0.5.0/python/triton/experimental/tle/language/gpu/types.py)。源码存在不等于用户安装包无补丁，第一次编译前仍需核对本地接口。

### 2.2 0.7 使用固定版本，不追随 main 漂移

NVIDIA wheel 为 `flagtree===0.7.0`、Triton 3.6。其后端声明 set_layout、基础 SMEM、pipe、warp_specialize、barrier 和 Raw。0.7 的 alloc 也不能使用后来 main 才有的 alignment_bytes。

Raw CUDA 的运行时代码检查 Clang >=20；普通 TLE layout/SMEM 候选不因此被迫使用 Raw。当前 A800 不采用 TMA/WGMMA。HCU 的 0.7.1a1+hcu3.6 是另一包和能力集，不因 CUDA C 路线可用就自动启用 HCU pipe。

依据：[0.7 NVIDIA 支持表](https://github.com/flagos-ai/FlagTree/blob/0.7.0/third_party/nvidia/backend/tle_supported.py)、[0.7 GPU 接口](https://github.com/flagos-ai/FlagTree/blob/0.7.0/python/triton/experimental/tle/language/gpu/__init__.py)、[安装 ABI](https://github.com/flagos-ai/FlagTree/wiki/User-Manual)、[CUDA 环境](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-nvidia)、[Raw CUDA](https://github.com/flagos-ai/FlagTree/blob/0.7.0/python/triton/experimental/tle/raw/cuda/runtime.py)。

## 3. A：纯 Triton，直接计算与有界分工分别推进

### A1：中长行对齐向量归约

基底：现有 `row_vector`，参考 AlphaSparse `csr_gemv_vector_memalign`。新实现改变行起点的加载分组，不改变精度，也不引入执行计划。候选名 `csr_aligned_vector_reduce`。

设行区间 `[s,e)`，对齐粒度 D，块长 K：`b=floor(s/D)*D`，第 q 轮处理 `b+q*K+lane`，mask 同时满足 `p>=s` 和 `p<e`。每 lane 累加，最后一次 sum 写回。空行直接零输出；索引和 x 的读取均受有效 NNZ mask 约束。K 是 D 的整数倍；不伪造 tl.multiple_of 的对齐保证。

有限候选 K=128/256/512、D=16/32/64、2/4 warps，先固定 K/warps 对比 aligned/un-aligned。旧 row_vector 同配置作为主要控制，另保留 S128 和全族旧最佳。只改变 K/warps 的实验属于旧算法配置消融，不增加名称。

对齐最多增加 D-1 个前缀逻辑位置，可能增加一个循环。A/index 的加载事务可能减少，但随机 x 不会变连续；masked lane 不应读取无效 x。优先 mip1/TSOPF 的中长行，短行可能纯损失。极少超长行的跨 CTA 并行不足不由此解决。

正确性依据：所有有效 p 只落入一个循环位置；前缀和尾部无贡献；归约顺序可能改变，使用原容差验证。六 dtype 和四组合按原数值策略，合法 strided out 直接按 stride 写回。

### A2：merge 简单任务快路径，保留复杂事件路径

这是诊断门槛后的独立候选 `csr_merge_classified_atomic`，不是改写旧 merge。先补现有 C128/L4/Q512 的缺失配置，确认大 Q/短串行步数的相互作用。

在 program 首尾 co-rank 已知后，仅对合法的整个 program 分支：

1. `pe==pb`：无 NNZ，结束；输出已统一初始化，不能跳过初始化。
2. NNZ 区间全属同一行：用 `upper_bound(P,pb)-1` 找 owner，并核对 `P[row]<=pb<pe<=P[row+1]`。直接普通向量乘加 sum；无需 C 个 strip 起点搜索和 L 步事件循环。完整行可 store，跨 tile 的所有片段均 atomic。
3. 其余走原事件数学语义，但独立 kernel；保留原 strip 和边界归并对照。

不要只用 co-rank 首尾的 row 相同判断：事件末端可能正好越过行结束，还可能包含空行事件。上述 NNZ containment 判断是正确性条件；分支必须 program-uniform。

收益上界需先计算简单 tile 的时间占比。如果被删除成本占旧候选时间 f，忽略新增成本时总加速最多 `1/(1-f)`。当前候选要追回约3倍差距，必须删除约2/3成本；若简单 tile 只占少量时间，应停止本方向，不能靠 NNZ 数占比代替时间占比。

主要对象 wiki/Stanford 等长尾；必须对照已有 NNZ-local 单行 fast path，不能只胜过原 merge 就宣称成功。诊断计数独立运行，不插入正式性能 kernel。

## 4. B：0.5 基础 SMEM，迁移加载与归约分离思想

### B1：连续行窗口，产品暂存后按行消费

候选 `csr_rowwindow_smem_reduce`。参考 [AlphaSparse line_enhance](../../../alphasparse/cuda/kernel/level2/line_enhance/line_enhance_spmv_imp.inl)。这是 B 的首个同步机制基线，不是新窗口排序版本。

每 CTA 拥有 R 个连续行，整个窗口 NNZ 按 T 连续块读取。loader 计算产品，存到计算精度 SMEM；consumer 直接用行指针求交集，不逐 NNZ 搜 owner，也不做全块 segmented scan。

令 tile `[b,e)`，行 r 的交集 `lo=max(P[r],b)`、`hi=min(P[r+1],e)`：

1. 连续 `[T]` load A/index/x，半精度在乘法前提升；产品写入一维 SMEM。padding 写0。
2. 全 CTA 屏障。
3. `[R,V]` consumer 读取 `lo[r]+lane+q*V`；用夹到 `[0,T-1]` 的偏移构造 local_ptr，并用有效交集 mask 加载。各行槽位保持自己的累加器。
4. 全 CTA 屏障，之后才能覆盖下一 tile。
5. 最后沿 V sum，一行唯一写回。空行输出零，无全局清零、atomic 或中间 plan。

开始 R=8/16、V=4/8、T=128/256、4 warps、单 buffer。所有循环和屏障由 CTA 一致推进，不在 lane 条件里早退。0.5 只控制逻辑张量形状和 SMEM地址，不声称已经精准指定 loader/consumer 的物理 warp 布局。

实数每 tile 额外 SMEM 流量约 `2*T*c` 字节，c 为计算字节；复数再乘2；两处同步按每次重用计入。节省的是碎片化 A/index 访问及特定 register gather/owner-search 成本，不是减少数学乘法。它与 scalar/static 比较，而不只对比很慢的 window_grouped。

目标：有足够窗口 NNZ 的中短行/中行，例如 H2O/cfd2/cage12 等结构样本，是否合适由事务与完整计时决定。roadNet/ecology 用作“不值得 SMEM”的反例。一个长行仍由一个 CTA完成，因此不拿 B1 代替长尾实验。

### B2：固定 NNZ tile，原生 CSR 交集消费

候选 `csr_flat_smem_atomic`，参考 [AlphaSparse HIP flat](../../../alphasparse/hip/kernel/level2/alphasparse_spmv_csr_flat.h)。与 B1 同期设计、独立验证；不会等短行方案获得收益才面对长尾。

- 每 CTA 固定 T=256/512 个 NNZ，仅为首尾有效 NNZ 做两次 upper-bound，确定首尾 owner；空矩阵单独处理。
- 单 owner tile 直接向量 sum，无需共享内存；跨行 tile 连续加载产品到 SMEM并建立可见性。
- 以 R=8 行小组遍历首尾行区间，每行读取与 tile 的交集，V=4/8 lane 归约。
- 第一版每个非空片段均 atomic 到计算精度输出。先清零，最后必要时窄化/写 out；不分配 tile×N 全局部分和，不复制原 AlphaSparse 独立 partition kernel。
- 复数使用分量 atomic；FP32 输入在新 CSR SpMV 契约下用 FP64 buffer/atomic，不能用 FP32 替代取得虚假收益。

跨 CTA 长行有多个独立 tile，解决 B1 不拆长行的限制。每个 NNZ属于唯一 tile 与唯一行交集，atomic 完成总和。首尾 owner 相同不能重复提交；行跨度内空行不提交，但必须保留输出零。

**关键限制**：两次边界定位不意味着消费总成本有界。若两个相邻非零行之间夹大量空行，遍历行号会很贵。诊断必须统计每 tile 的行跨度、非空片段数和空行比例，尤其 wiki。算法完整执行所有跨度，不截断、不静默换算法。若此项主导，就不扩大 B2；使用 C2 的事件有界设计，而不是给 B2偷偷添加排序/压缩计划。

与现有 NNZ-local/merge 的真实区别是通过共享产品和已知行交集消费，省逐元素 owner 搜索或跨 lane register gather；负载均衡思想本身并不新。只改善某些“密集中长行/长行”矩阵也有价值，仍按全族新增赢家评价。

### B 路线的扩展顺序

CSC trans/conj 可建立独立 column-window/flat 版本，直接读 CSC 指针，不调用 CSR。conj 仅作用 A。CSR trans/conj 保持原生命周期，因此 B 不宣称优化转置重建。COO runclass 与旧 SpMM TLE ALG1 暂不因“已有 SMEM”而重做；先拿到 B1/B2 同步交换的实际成本。

## 5. C：0.7 明确布局、有界消费、最后才上流水

### C1：从强势直接算法开始做 layout-only

第一组独立版本以 scalar_bound/static_tile/row_vector 为基底；后续是 CSC 自然归约、COO runclass 和 SpMM csr_row_panel。保留原计算体，不用修改共享 helper 的方式同时影响旧算法。

每个对照保持同逻辑 R/V/K、warp 数、循环、数值策略和输出处理，只改变 TLE 布局。候选按机制命名，例如 `csr_vector_layout_reduce`、`csr_static_layout_reduce`；并非给所有算法机械批量加 tle 后缀。

例：NVIDIA `[R,V]`，V=8、2warps时，可用 BlockEncoding 的 threads_per_warp=[4,8]、warps_per_cta=[2,1]、order=[1,0]；R=8时 size_per_thread=[1,1]，R=16可研究[2,1]。这是候选映射，不是已验证最优配置。行向量/列向量用与父布局一致的 SlicedEncoding，避免 set_layout前后反复转换。

收益目标是减少布局重排、改善 A/index load 和行内归约；若原编译器已经生成相同布局，这条线应立即判定无新增机制收益。设置布局后指令/寄存器可能更多，不能只看 Python shape。

SpMM panel 保留 `[R,BN]` 累加器和原双链，不增加 BK 维。B实际 stride(1)==1时优先沿输出列分配连续lane；其他 stride按实测单独选择配置，不因接口名 layout=row 就假定物理连续。N=32先做 layout-only，N>=128才研究跨面板共享 A/index；普通广播已可能共享寄存器，不能预设 SMEM必有收益。旧 Alpha ALG1 的 s_val/s_col 已移植，不重复计为新工作。

### C2：事件有界的 SMEM merge 消费，直接处理空行与长尾

候选 `csr_merge_smem_atomic`。参考 AlphaSparse merge 的“每线程有限事件推进＋共享产品”思想，保留事件空间 `M+NNZ`，不采用 B2 的无界行跨度遍历。

- 每 CTA Q个事件、C条逻辑consumer strip、每条L步，Q=C*L。先以 C64/L8/Q512 与 C128/L4/Q512 作同容量对照。
- tile首尾及strip起点 co-rank，row-end 与 NNZ 相等时的排序规则固定；和现有实现一致。
- loader 对该 CTA 的连续 NNZ区间计算产品并写 SMEM，消费者 local_ptr 按 p-pb 读取。两种逻辑访问布局显式映射；不再每步从 Q维寄存器张量 tl.gather。
- strip执行最多L个事件，空行只占一个 row-end事件；大量空行也不会触发无界消费。L为编译期参数，状态始终保持固定类型/shape。
- 第一版每条strip完成的行片段及最终尾片段分别atomic，作为最简单正确基线。之后独立增加首尾记录压缩归并，与“不归并”对照；不同时混入整行store以掩盖atomic/归并成本。
- 对同一行的多个strip片段允许多次atomic；没有任何片段同时由直接提交和边界归并提交。所有计算精度、中间buffer、输出初始化和转换保持契约。

这个方向同时承担两项工作：事件数约束工作量；SMEM改变数据交换。必须拆开验证，不能将所有收益归因于TLE。控制组包括纯Triton同Q/C/L/提交方式、B2、原merge和旧全族最佳。SMEM方案仍有co-rank和串行walk，如果它们主导，换掉gather不足以追回2.5～3.1倍差距。

同一行产品由单owner快路径直接归约；多行分支才进入SMEM。首版不要增加producer/consumer warp partition，保证通信方式变化是唯一主要变量。

### C3：有证据后再上两槽pipe，不把pipe当全局任务队列

基底是C2同步版或已胜出的长行cooperative consumer；优先有多轮连续加载的大任务。单tile单轮程序没有足够流水空间，不应为了使用pipe盲目让一个CTA领取很多tile，降低整个GPU并行度。

明确比较两种payload：

1. A原始存储值＋index：producer连续加载，consumer读取x并提升计算；buffer小，但不能隐藏consumer的x依赖。
2. 计算精度product：producer同时读取x并乘法，consumer归约；buffer更大，producer可能成为瓶颈。

先固定一种payload：同步单buffer→同步双buffer→两槽pipe＋warp分工。容量2，producer acquire/写入/commit，consumer wait/读取/release；空块仍满足协议、尾块传有效长度、所有读者完成后复用。不能在同一个顺序分区先生产全部块再消费，防止容量耗尽死锁。

理想化单轮开销从 load+consume 变为 max(load,consume)+同步，但实际还要加prologue/epilogue、更多SMEM/寄存器、occupancy下降和角色不均衡。只有旧版的可隐藏load停顿足够大才进入此项。A800使用对应SM8x lowering，不使用TMA/WGMMA；HCU不自动启用。

### C4：Raw只负责已证明表达昂贵的局部任务

最后才评估把一个tile的有限merge-walk/边界结果封成device helper。不能逐NNZ调用，不能搬AlphaSparse host launch、独立partition缓存或跨CTA自旋。必须核对线程参与、CTA大小、地址空间、函数参数及barrier范围，并用0.7对应工具链。

在原生TLE可高效表达时不采用Raw；Raw的桥接可能引入SMEM与同步，不是免费CUDA逃生口。该项不阻塞A/B/C1/C2。

## 6. 全部路线共享的数值、接口与测试契约

| 输入 | 新CSR SpMV计算及部分和 | 输出 |
|---|---|---|
| FP16/BF16 | FP32 | 同类型或FP32 |
| FP32 | FP64 | FP32 |
| FP64 | FP64 | FP64 |
| complex64/128 | 对应FP32/FP64实虚分量 | 同类型 |

COO/CSC/SpMM沿用各自现有规则，不复制CSR FP32高精度策略。AlphaSparse若用存储模板U存产品，不能照搬为半精度SMEM累加。SMEM、atomic、跨批partial都保持计算精度，最后才转换输出。

- 保持原生格式。CSR trans/conj沿既有生命周期；CSC自然归约只声明trans/conj；非对称复数覆盖conj。SpMM opB只处理一次。
- 原API、prepare/run、高层、alg/config、算法查询与compare共享规格。新算法独立实现，不改默认路由。算法切换不继承不适用配置。
- 原始输入别名、合法strided out、NaN预填、返回身份、合法混合索引及同算法安全回退均测试。地址乘法和计数保留所需宽度。
- TLE在可选分支延迟导入；普通Triton环境可正常导入库。0.5不导入0.7类再捕获失败去静默换算法。
- 能力元数据记录backend/target、FlagTree发行版本、实际源码路径、required primitive、实现版本。import成功只说明入口存在。安装/能力明确缺失可SKIP；声明支持后编译或运行失败必须FAIL。
- 原六个accuracy/benchmark与runner接入，不新增第二套测试入口。未来新增TLE名称需检查`--exclude-tle`确实按规格过滤，不能仅识别旧ALG1名字；TLE扫描必须显式包含候选。
- C API旧JIT名及签名不变，不扩大旧缓存/图绑定。每次所需初始化、转换、同步、定位、atomic、finish计入run。
- `ms=process_cpu_ms+gpu_ms`始终不变；完整采样与分段诊断分开，保留prepared_run_ms、吞吐/逻辑带宽和FAIL有效性能，不用分段之和覆盖总时间。

## 7. 验证矩阵：分离编译器收益和算法收益

| 环境/集合 | 必须测试的对照 | 可以回答什么 |
|---|---|---|
| E05：现有0.5 | 原完整算法族+S128；A；B | A/B在现有环境的真实增量 |
| E07：用户已在原venv升级0.7、同一SIF | 相同旧算法族+S128；A；能够兼容的B原代码；C | 同一编译环境中比较算法；不能把跨版本旧结果当作同批控制 |

记旧最佳为 `O05(m)`/`O07(m)`。`GM(O05/O07)`衡量升级编译器的观测收益；`GM(O07/min(O07,C))`衡量C在同编译器的新增收益。不能用旧0.5的单个慢算法直接对比0.7+C并全部归功于TLE。两套环境均重新测同格式cuSPARSE baseline，不自动backfill证明新收益。

计算节点验证顺序：

1. B：FP32/FP64 SMEM，跨warp置换读、两次以上buffer覆盖、非整tile尾部；不能只测同线程读回。C另加layout分布与pipe的0/1/多轮、关闭/释放测试。
2. 新候选regular及四mixed组合quick，然后normal。包含重复指针、零维、全空、单长行、极长空行跨度、非对称复数、取消/抵消输入、宽输出和strided out。遵守共享容差。
3. 小样本先选mip1、wiki-Talk、TSOPF、Stanford；短行roadNet/ecology为回退对照，H2O/cfd2为加载分离样本。通过后扩展30矩阵与三ops。
4. 3～5轮交错旧/新、固定输入，重复轮次先聚合再选赢家。regular与mixed分开，CUDA/HCU分开。
5. 报告每类型/op的旧/新增整体最佳GM、单算法GM、胜出比例、目标子集、回退、精度和阶段成本。无vendor则只报告自身相对改善。

Profiler用于机制验证：A/index访存sector、x的L2/DRAM、SMEM bank conflict、barrier stall、整数指令、register/spill、active warps。逻辑GB/s及源码shape不能替代这些证据。诊断计数另行运行，不污染正式run。

## 8. 执行次序、独立交付与停止条件

| 批次 | 内容 | 类别 | 继续投入依据 |
|---|---|---|---|
| 0 | 固定输入/源码/环境、原baseline与能力验证 | 测试补齐 | 能复现并区分版本；不把空附件当诊断完成 |
| A先行 | row_vector有限配置、C128/L4对照 | 配置消融 | 不新增同义算法 |
| A候选 | aligned vector；条件成立后classified merge | 独立纯Triton实现 | 对应成本确有下降，改善全族而非仅慢候选 |
| B同步 | rowwindow SMEM 与 flat SMEM | 两个独立候选，分别短中行和长尾 | 加载/消费交换收益超过SMEM与同步成本 |
| C第一批 | 主力layout-only；有界SMEM merge | 独立0.7候选 | 明确布局/通信变化，空行长尾有界 |
| C后续 | pipe；必要时Raw | 条件性研究 | 同步版机制成立且存在可隐藏停顿/表达瓶颈 |
| 格式扩展 | CSC自然归约、COO runclass、SpMM panel | 复用已验证机制，不转格式 | 各自原最佳下新增收益；不推定跨dtype通用 |

不把B等成C的缩水版，不要求TLE必须跟随A。B借鉴AlphaSparse line_enhance/flat，C强化现有主力并借鉴有界merge消费；长尾实验与直接计算实验分别保留预算。

目标子集完整run稳定≥1.3×旧最佳可作为继续投入参考，≥1.5×作为重点候选参考，不是承诺。短行小收益须超过重复噪声并提高全族GM。候选即使有明显自身回退，只要声明范围正确、独立保留且新增稳定赢家，也有算法族价值；不自动切默认。

停止：排序/SMEM没有节省实际成本；SMEM版只多一次搬运；pipe隐藏收益小于资源损失；Raw桥接大于省下成本；仅比旧弱NNZ快、始终不改善旧最佳。记录负结果，不再通过更名或强制路由制造进展。

## 9. 实施位置及本次交付边界

现有文件增量接入：`_spmv_csr_kernels.py`、`_spmv_csr_config.py`、`spmv_csr.py`，后续对应COO/CSC/SpMM模块；原accuracy、策略测试、benchmark/runner及支持表。布局候选不借改旧共享计算体影响基线。复杂TLE分支需要分版本能力适配，但不建立平行运行框架。

AlphaSparse参考位置：

- [aligned vector](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_vector.h)：仅借对齐思想，CUDA warp/线程数不照搬。
- [line_enhance](../../../alphasparse/cuda/kernel/level2/line_enhance/line_enhance_spmv_imp.inl)：连续产品暂存、行交集归约。
- [flat](../../../alphasparse/hip/kernel/level2/alphasparse_spmv_csr_flat.h)：NNZ切分、共享产品、片段atomic；本方案不复制独立partition计划。
- [merge](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_merge.h)：事件分区与有限步游标；不机械复制CUDA线程控制和原数值模板。

2026-11-27 设计阶段完成分层能力核对、基底选择、正确性/成本论证和实验设计；当时尚未注册候选。2026-11-29 源码实施状态见下一节。计算节点仍先验证独立小样本，再做0.7同批原算法控制；长尾方案不会因短行方案未胜出而被默认取消。


## 10. 2026-11-29 源码接入记录

### 10.1 本轮实现范围

| 层级 | 注册名称 | 实际执行与对照 | 版本/后端门禁 |
|---|---|---|---|
| A | `csr_aligned_vector_reduce` | 一行一 program；按 D 对齐加载起点，mask 前缀与尾部；最终一次归约；D=1 是无对齐控制 | 普通 Triton，CUDA/ROCm |
| A | `csr_merge_classified_atomic` | 无 NNZ tile 跳过；单 owner 直接向量归约；复杂 tile 保留旧事件 strip、2C 边界 scan、完整行直接写回及跨界 atomic 的数学结构 | 普通 Triton，CUDA/ROCm；需要 scan 和对应分量 atomic |
| B | `csr_rowwindow_smem_reduce` | R 行独占输出；连续产品载入共享内存，按 CSR 行区间交集消费；两处 CTA 屏障保护每轮复用 | CUDA；FlagTree 0.5 公共 API，可在 0.7 作共同基线 |
| B | `csr_flat_smem_atomic` | 固定 NNZ tile；仅首尾 owner 二分；单 owner 直接归约；混合 tile 共享产品、按 R 行一组消费并 atomic | 同 B1；空行跨度可能很贵，绝不截断遍历 |
| C | `csr_vector_layout_reduce` | 行向量归约；显式一维 BlockEncoding；compiler/explicit 同算法控制 | CUDA；FlagTree 0.7 |
| C | `csr_static_layout_reduce` | R×V 行组累加；显式二维 BlockEncoding 分配 lane/warp；最终行内归约 | CUDA；FlagTree 0.7 |
| C | `csr_merge_smem_atomic` | event tile 与 single-owner 控制；复杂 tile 产品经 SMEM 交换，C 个 strip 各消费 L 个事件，局部非空片段 atomic | CUDA；FlagTree 0.7；没有跨 strip 边界 scan |

C merge 与 A classified 不只差一处存储：C 的首版采用全部局部片段 atomic，A 保留边界归并。应分别报告成本，不能将二者时间差全部归给 shared memory。

本轮是计划中的**同步机制阶段**。pipe、warp specialization、Raw CUDA 以及向 COO/CSC/SpMM 迁移仍按原门槛推进；没有声称它们已经实现。B 不调用 set_layout/BlockEncoding、新 pipe 或 Raw；C 的 layout 候选才调用 0.7 布局 API。没有改写旧 AlphaSparse/TLE ALG1。

### 10.2 文件与执行链条

- `_spmv_csr_config.py`：七个名称、独立扁平配置、实际计算类型要求、版本查询、后端及 launch 合法性。
- `_spmv_csr_kernels.py`：七个独立入口、同步 SMEM 数学 helper、延迟环境检查和 `run_abc`。旧 JIT 计算体不变。
- `spmv_csr.py`：既有 query → prepare → run → kernel 路由；原 out/alias/索引回退契约；转置仍每 run 重建。
- `tests/test_spmv_csr.py` / `tests/benchmark_utils.py`：regular/mixed 原入口，`compare/all` 自动枚举；新增 `--exclude-tle`，显式算法与此开关冲突时报错。专用 config 仅允许单个显式算法。
- `tests/pytest/test_spmv_csr_accuracy.py`：沿用 `spmv_csr` marker、quick/normal、类型组合属性及共享容差。原 runner/GPU CI 仍收集这一份文件，没有另一套入口。
- `tests/ci/test_spmv_csr_policy.py` / `test_gpu_ci_policy.py`：版本、枚举、配置隔离、能力未知、原 runner 参数透传的策略检查。
- 原两级公开导出继续使用已有 query/prepare/run API，无新增算法专属顶层函数。`ops_support.py`、`ops_support.csv`、`conf/operators.yaml` 同步候选，状态均为 UNVERIFIED。

TLE 按 prepare 延迟导入，普通 A/旧算法不导入它。版本元数据检查不初始化 GPU。B 仅接受已审阅的 0.5/0.7 家族，C 仅接受 0.7；prepare 再检查实际导入 Triton 3.6 及必要 API 是否存在。安装包自报版本正确但缺 API、导入失败或编译失败属于环境/执行故障，不能降级为算法支持缺失。0.7 CUDA 候选不因 HCU 包同属 0.7 就获支持。

数值规则不变：half/bfloat16 在乘法前提升 FP32；普通 FP32 的新 CSR 路径继续 FP64；复数采用原实虚分量精度。atomic 始终指向计算精度缓冲，最后才窄化；直接路径按实际 out stride 写回。额外全局数值空间受 256 MiB 默认上限约束，共享产品字节另记，不能混作全局 workspace。

### 10.3 测量与诊断

保留 `ms=process_cpu_ms+gpu_ms`，分段诊断另行调用。没有运行计划的 non 路径 CPU/process GPU 时间为零，SMEM 同步、行定位、初始化、atomic、输出转换均归 compute；trans/conj 的原 CSR 重建属于 process。未改变厂商 baseline 和有效 FAIL 性能保留规则。

CSV 增补 `compiler_tier/flagtree_api/flagtree_version/tle_module_path/shared_product_bytes_per_cta`，已有 config、计算类型、stride、workspace 和转换字段保留。`--perf-metrics` 的 `csr_structure` 增加 event tile 的空/单 owner/复杂任务数及单 owner NNZ 比例，来源为测量外 CPU 结构模型，不是 GPU 运行计数或时间占比。原 NNZ tile 行跨度统计继续用于判断 flat 的空行遍历成本。

regular RHS 使用矩阵名、shape、dtype、op 的稳定种子，在 CPU 创建后转设备，位于测量之外；算法与索引组合不改变输入。这样单独 non 与 all-ops 中的 non 能作同批对照。mixed 原有稳定输入规则保留。

### 10.4 计算节点验收要求

先测 B 的跨索引/跨 warp SMEM 交换和三轮缓冲复用，再测各层 native 用例。0.5 环境不应枚举 C 为可执行；0.7 环境应重复 A/B 控制，以免编译器升级收益被误算成新算法收益。

quick 包含四种 half 组合、FP32/FP64/complex64/complex128 及三个 ops；normal 增加四种合法索引组合、零维、长行/空行跨度及配置变体。单独验证 FP32 宽输出不经过半精度回转、NaN 预填 strided out、对象身份、输入不变、同算法安全索引回退。只有能力缺失允许跳过，编译与执行异常必须 FAIL。

性能先 non，再全部 ops；完整家族 compare 与显式配置消融分开。A aligned 固定 K/warps 比较 D=1/32；A classified 比较 fastpath 开关并对照旧 merge 的同 C/L；B 固定 R/V 比较 T，flat 同时查行跨度；C layout 固定计算形状比较 compiler/explicit；C merge 固定 C/L 比较 fastpath。保留 S128 同批单独配置记录。以相同完整条件逐矩阵取旧最佳、新最佳，报告 GM/AM、胜出比例和回退；不以只战胜弱对照判定成功。

当前状态：源码接入；硬件编译、正确性、性能均未验证。静态 AST/diff 检查不替代以上计算节点验收。


本地静态验收记录：9 个修改的 Python 文件 AST 解析通过；`git diff --check` 通过；对照基线 AST，原 kernel 模块 63 个已有函数体全部未变，原 `_defaults` 与默认 transpose 路由判定未变。七个名称的公开常量、执行分支、准确性测试、registry 和支持表逐一核对。Git 暂存区为空。没有执行任何项目功能导入、pytest、算子、Triton 编译或性能采样。

0.7 layout 对象的构造采用官方 [frontend 用例](https://github.com/flagos-ai/FlagTree/blob/0.7.0/python/test/tle/unit/test_tle.py) 的 host 构造、constexpr 参数传入方式；对象只依赖 fixed config，属于 prepare 的不可变 launch 元数据，并非矩阵运行计划或跨调用 GPU 缓存。

### 10.4 2026-11-30：prepared 契约修复与重新验证顺序

11.29/11.30 的七个候选均在 prepare 写入未声明的 slotted 属性时失败。此前的“源码接入”不等于完整调用链通过；这些 ERROR 不能用于判断新算法快慢。完整数据证据见 [11.30 分析](../../../test_mixed_data/11.30data/analysis/REPORT.md)。

ABC 是本方案的路线代号，不是新增格式或调度机制。原 `abc_environment`、`abc_layout` 的用途分别是编译器能力/版本记录与编译期线程布局，命名现改为 `compiler_environment`、`thread_layout`；相应 helper 为 `prepare_compiler_environment`、`prepare_thread_layout`。公开算法名、CSV 的路线分类字段和旧 pytest 的 abc 分组仍保留，便于历史数据与测试选择兼容。普通 Triton 路径不因此导入 TLE。

字段生命周期：

| 场景 | 必须保持的契约 |
|---|---|
| 创建 prepared | slots 显式声明两个字段；环境初始化为空字典，布局初始化为 None |
| 选择候选 | prepare 时检查能力并创建 host 布局；不是设备执行计划 |
| 同一算法换布局配置 | 重新解析并构造，不能继承上一配置的 explicit 布局 |
| 切换到旧算法 | 清空环境与布局；不改变旧算法默认配置 |
| trans/conj 执行副本 | 浅拷贝保留不可变布局和只读环境信息；CSR 重建仍在原 run 边界 |
| int64 安全回退 | 环境字典独立复制，布局对象按不可变元数据共享；保留原始输入别名检查来源 |
| 完整 run | 不新增能力查询、布局构建、缓存或计时外设备工作 |

在原 CI 策略文件补 AST 字段契约检查：class 初始化、route 配置、转置副本和索引回退的属性赋值必须落入 slots；新字段必须初始化、复制和在重绑定时清空。在原 `spmv_csr` accuracy 文件补充 native 执行副本字段检查、regular/mixed 的索引回退及配置重绑定检查。无需新增 marker、测试脚本或 runner 分支。

计算节点按以下关卡推进，完整命令在聊天中提供，不放入本文：

1. 七算法逐个 smoke，regular/mixed 分开，覆盖适用类型、三种 op 和布局字段；任一失败或环境能力跳过均不得视为七算法通过。
2. 通过后运行契约用例和 normal。编译/执行失败保留原 traceback；不通过扩大 SKIP 或放宽容差继续。
3. 原 benchmark 用小目标集开展交错实验：三轮的第1/3轮正序、第2轮逆序，减少固定启动顺序造成的偏差。所有记录独立保存，不取跨轮最小耗时代替重复统计。

| 实验 | 目标矩阵 | 固定条件与开关 | 必须同批保留的对照 |
|---|---|---|---|
| 行起点对齐 | TSOPF，随后 mip1 | K128/warps2，D1 对 D32 | row_vector K128/warps2，以及全族旧最佳 |
| 单 owner 快速路径 | mip1、wiki-Talk | C128/L4，fastpath=false/true | 旧 merge C128/L4 |
| 行窗口 SMEM | neos3、roadNet-TX | R8/V8/warps4，T128/256 | scalar_bound、static_tile、S128 |
| flat SMEM | mip1、wiki-Talk | R8/V8/warps4，T128/256 | 旧 nnz_local；同时核对混合 tile 行跨度 |
| 显式布局 | TSOPF、neos3、roadNet-TX | vector 固定K128/warps2，static固定R8/V8/warps2；compiler/explicit | row_vector、static_tile |
| SMEM merge | mip1、wiki-Talk | C128/L4，fastpath开关 | A classified、旧merge；区分atomic数变化与SMEM变化 |

不预设这批候选有收益。目标集验证后再运行30矩阵的 compare，并独立补 S128。regular四类型和mixed四组合分别统计；non优先，trans/conj随后独立统计。regular转置当前 CuPy baseline 缺失时明确 N/A，不能借用mixed baseline。保留cuSPARSE baseline、分段诊断、吞吐与逻辑带宽，精度FAIL的有效时间仍保留。

验收同时报告：新候选对自身控制的改善、相对旧最佳的差距、加入全族后逐矩阵最佳GM的变化、胜出margin和三轮稳定性。SMEM、布局源码形状不能代替寄存器/spill/访存证据；wiki空行跨度和单owner比例只用于筛选实验，不当成时间占比。

本次修复不改变七个 kernel 的计算体、默认参数、默认路由或计时口径。代码静态检查与实机编译/正确性/性能状态分开记录；计算节点结果仍待用户执行。

本轮静态记录：工作分支 `zyq_sparse`，开始时 HEAD 为 `69ee9a1151fb88dcbab6084301533644729b0173`；4个修改的Python文件AST通过，slots写集合检查通过，kernel模块58个JIT函数与该HEAD逐定义AST一致，`git diff --check`通过。没有导入运行项目模块、执行pytest或编译kernel；没有暂存提交。


### 10.5 2026-11-30：classified 编译失败与七候选静态复核

本轮基线为 `40cca4bf3a923397a2cd43523b22ea6368a8d2ce`，分支 `zyq_sparse`。
用户回传 aligned regular quick 24 个通过；classified 第一个 `regular-f32/non/boundary/int64-index+int32-indptr` 用例在 Triton 编译时失败。失败发生在 kernel 执行之前，不能记为数值误差、厂商 baseline 问题或算法性能退化。后续未完成的候选也不能据此记为已通过。

**已确认根因及修复。** `abc_merge_classified_kernel` 的动态 `if one` 两个分支复用了不同形状的变量。Triton 3.6 不只检查 Python 语法，还要求动态分支的外部变量及共有变量具有兼容类型；即使该变量在分支后不再使用，也会执行此检查。依据为 [Triton 3.6 code_generator.py](https://github.com/triton-lang/triton/blob/v3.6.0/python/triton/compiler/code_generator.py) 的 `visit_if_scf` 分支类型检查。实际 FlagTree 编译 traceback 与这条规则一致。

| 原变量 | 形状冲突 | 修复后职责 |
|---|---|---|
| `start` | program 标量 → `[C]` 行条带起点；本次首先报错 | `program_start` 与 `strip_row_begin` 分离 |
| `owner` | fastpath 标量 → `[2C]` 边界记录 | `fast_owner` 与 `boundary_owner` 分离 |
| `row_start` | fastpath 标量与慢路径 `[C]` 同名 | `fast_row_begin` 与 `strip_row_begin` 分离 |
| `row_end` | fastpath 标量与慢路径 `[2C]` 同名 | `fast_row_end` 与 `boundary_row_end` 分离 |

修复只区分变量的张量作用域，不改变分段归约、完整行直接写回、跨 program 片段 atomic 或求和精度。classified 实现版本升为 2，配置来源仍为原保守 profile。其余六个候选和旧 kernel 均不改计算体。

**本轮审查范围与结论。** 下表的“未发现”仅指源码审阅，不能替代 GPU 编译、数值验证或性能验证。

| 检查项 | 静态结论 / 剩余实机要求 |
|---|---|
| 七个 launch 到 JIT 形参 | 逐项核对位置参数、constexpr、选出的 merge kernel；新增 AST 参数集合契约，防止新增参数只改一端 |
| classified、flat、SMEM merge 的动态分支 | classified 四处冲突已修复；其余两者未发现同类跨分支形状覆盖；新增分支临时名隔离契约 |
| 循环状态 | row/position 使用 int64；实虚累加器保持对应计算类型和固定形状；未发现本轮其它确定的类型漂移 |
| 两种 SMEM 消费与 SMEM merge | 写入后屏障、复用前屏障及均匀 CTA 控制流逐项审阅；`local_ptr` 布局转换、实际屏障 lowering 仍待 0.7 编译验证 |
| C 的显式布局 | host 构造、constexpr 传入、compiler/explicit 两种特化保持原契约；源码合法不等于布局 lowering 已通过 |
| gather 与尾块 | gather 索引先夹至合法范围，masked NNZ 不贡献结果；增加连续空行跨度数据，覆盖只有行界事件、没有 NNZ 的 tile |
| store/atomic 归属 | 完整行独占直接写，跨 program 行统一 atomic；初始化先于计算；未改旧策略，仍需边界数值回归 |
| 输出和精度 | 宽输出由公共 run 分配；atomic 使用计算精度目标；复数 stride 按分量地址处理；最终才转换，保留 strided out 身份 |
| prepare / 转置副本 / int32 回退 | 已有 compiler_environment/thread_layout 字段初始化和复制仍在；转置先重建执行 CSR 再进入候选；未扩大缓存或默认分派 |
| 测试与错误处理 | 只捕获明确 BackendCapabilityUnavailable 为 SKIP；本次编译错误继续 FAIL；baseline 与计时边界未修改 |

**测试改动。** 原 `test_spmv_csr_abc_native` 的 quick 加入 classified 和 SMEM merge 的 `single_row_fastpath=False`；原来只在 normal 覆盖。增加 `event_gap` 数据：两段非空行之间有 513 个空行（normal 为 4097），随后含跨 tile 长行；用于覆盖空事件 tile、跨空行的混合 owner tile、fast/slow consumer 与尾块。沿用全部 regular/mixed 类型、三种 op、共享容差、原 marker/runner 和 JSON 记录。没有增加新测试脚本。

本地执行范围：4 个修改的 Python 文件 AST 解析、分支写集合检查及 `git diff --check`；kernel 模块与基线比较，仅 `abc_merge_classified_kernel` 的函数 AST 改变，其余 74 个函数 AST 未变。新增的 pytest/CI 用例没有在本地执行，也没有导入项目、运行算子或进行离线编译。暂存区保持为空。

重新验收应使用新结果目录：先跑 classified regular/mixed quick（包含默认与关闭 fastpath），再逐个跑其余候选和契约用例。旧目录中 failed 的结果不能通过补建 `smoke_ready` 变成通过；ready 文件只是流程标记，不是诊断或修复方法。normal 与性能阶段仍需前面的实际结果通过后执行。完整命令只在聊天提供。
