# Mixed GM 优先：Triton、FlagTree 0.6/0.7 多方向优化方案

> 2026-12-03优先级更新：见[排除Raw后的复盘与路线](SPMV_NONRAW_PORTFOLIO_REVIEW_20261203.md)。本页保留原十方向设计与历史状态；当前暂停Raw主线，优先纯TL状态流/中长行调度及非Raw布局/真实复用。`portfolio_183044`已出现D1准确性PASS，三个Raw被Clang依赖阻断；不能再把四者统一写成未做硬件正确性测试，也不能称为已有性能收益。HCU Raw须区分0.7.0与0.7.1a1专用HIP适配。

日期：2026-12-01。目标：`FlagSparse-main/zyq_sparse`；本次核查 HEAD 为 `3df0c16b3a3fe034812bacc02a6675eebd5ac4ba`。

后续执行按[分批实施计划](MIXED_PORTFOLIO_EXECUTION_PLAN_20261201.md)推进：W0诊断/契约，W1四个直接与长尾独立候选，W2跨格式/协作，W3流水/hash等机制门槛。本文继续维护十方向总台账，实施文档不替代或删去任何方向。

**实施更新：W0诊断与W1的D1、D2直接版、E1、E2已源码接入；其余方向仍按第13节推进。实施基线HEAD为`7c56f4ff52ffe489171066b4c04aaeb8727fab4c`，旧工作区修改已保留。四个新候选尚未硬件编译、准确性或性能验收，不能与已有五个TLE候选的实测结果混称。12.01主批180份代表条件nsys已分析，均保留驱动兼容/完整性警告，ncu因权限不可用。当前仅做源码、AST和diff检查，未运行算子、pytest、功能导入或离线编译，未暂存提交。** 原kernel、默认路由、数值策略及正式计时保留。

这里的0.6/0.7专指已审阅的官方发布源码；0.7 Raw另按实际wheel对应commit核对，见执行计划第9节。不能把同一FlagTree大版本的其他Triton分支、滚动Wiki、CUDA和HCU能力混为一谈。D1/D2直接版/E1/E2已进入原CLI；其余拟议名称尚未注册。

## 1. 目标、已有证据与评价单位

优先四种组合：A/RHS 都为 FP16 或 BF16，乘加、atomic、部分和为 FP32，输出为输入类型或 FP32。先优化两种 FP32 宽输出，四种组合都回归。普通类型仍按现有计算策略，不能靠降低精度取得不可比收益。

最新完整证据来自 [11.30-newdata 分析](../../../test_mixed_data/11.30-newdata/ANALYSIS_REPORT.md) 及其 `analysis/overall_summary.csv`；该批主数据为 SpMV CSR，不能把结果直接推广成 SpMM/COO/CSC 的最新实测。

| SpMV CSR non 类型 | 七个候选加入前 GM | 加入后 GM | 整体最佳改善 | 新候选胜出矩阵 |
|---|---:|---:|---:|---:|
| FP16 → FP16 | 0.625513× | 0.626220× | 0.113% | 1/30 |
| FP16 → FP32 | 0.570178× | 0.575381× | 0.912% | 3/30 |
| BF16 → BF16 | 0.718848× | 0.720597× | 0.243% | 1/30 |
| BF16 → FP32 | 0.575550× | 0.584000× | 1.468% | 4/30 |

旧最佳包括同条件 S128 对照。S128 是既有短行/队列算法的阈值配置，不是数据类型或硬件型号。四种 mixed 等权的 non 改善约 0.683%，regular 约 2.464%。这是离线逐矩阵最佳包络，不是默认路由已取得的收益。

五个 TLE 候选中，仅 `csr_static_layout_reduce` 在 mixed non 的 120 条矩阵×类型条件中赢了 2 条；另外四个没有赢过完整算法族。其 explicit layout 比自身 compiler layout 快约 1.32–1.36 倍，但整体仍慢于旧 `csr_row_static_tile`。因此不能用“比自己的较慢版本快”证明它提高了整体 GM。

mixed trans/conj 的新七算法没有新增胜出；旧原生 sharded scatter 在每种组合各赢 29/30。FP32 宽输出 GM 约 0.375–0.387；窄输出很大的厂商加速比主要伴随厂商输出类型路径差异，不能归因于这轮优化。

固定类型、op、layout、N、索引与设备，定义：

\[
t_{old,i}=\min_{a\in\mathcal A_{old}}t_{i,a},\qquad
t_{new,i}=\min(t_{old,i},\min_{a\in\mathcal A_{candidate}}t_{i,a})
\]

\[
\frac{GM_{new}}{GM_{old}}=\exp\left(\frac1M\sum_i\ln\frac{t_{old,i}}{t_{new,i}}\right).
\]

同批同条件时厂商分母约掉，因此优化自身的证据不依赖异常大的 vendor 比值。30 个矩阵中一个快 2 倍，整体仅提高约 2.34%；五个快 2 倍约提高 12.25%。低 vendor 加速比的矩阵不具有额外数学权重，但往往值得检查可改善空间。

**研发目标是多个瓶颈子集的稳定收益，不是增加注册名称，也不是一个算法包打所有矩阵。** 候选开发与 profiler 并行；缺乏关键机器码证据的方向先过小实验关卡。

## 2. 结构类型的现有样本与应当解决的工作

本节的矩阵名仅用于回查证据，不是算法分支或固定调优目标。单样本不能证明同类泛化；已有30矩阵均参与过开发，不能重新命名为盲测集。后续按第11节执行结构分组、参数冻结及新增家族验证。

| 子集 | 实测结构或现状 | 要减少的成本 | 不应继续采用的推断 |
|---|---|---|---|
| mip1 | 平均行长 155.8；>128 行占 83.16% NNZ，>1024 仅 2.12%；宽输出约 0.30× | 中长主体的执行粒度、owner/归约开销、访存并发 | 只优化最大行就能解决主体 |
| TSOPF | >128 行占 98.24% NNZ；宽输出约 0.39–0.42× | 中长行并发、加载依赖与归约 | 再做短行分桶就有明显收益 |
| neos3 | p50/p99=4；>1024 行仅占 0.315% NNZ | 让绝大多数短行少付控制、launch、计划成本 | 看到少量长行就对全矩阵做重计划 |
| wheel_601 | p50=2、p99=3，但>128 行占 16.69% NNZ | 极短主体效率与例外处理成本 | p99 短就没有长尾工作量 |
| Stanford | p50=2；>1024 行占 29.52% NNZ | 短行和长 NNZ 流各自效率，避免全局分类成本吞掉收益 | 所有问题都等价于阈值 S 不合适 |
| wiki-Talk | 空行约 93.8%；T256 混合块最大跨度 46,053 行 | 跳过空行、避免逐行遍历跨度、跨块重复定位 | 连续 NNZ 加载后逐个遍历跨度中的行仍是高效均衡 |
| engine、pkustk13 | 中等行长、少量或没有 >1024 行 | warp/CTA 粒度、加载和寄存器效率 | 总要分段/atomic 才能变快 |

以上是假设排序，不能由行长直接断言 HBM 饱和、spill 或 atomic 瓶颈。最新 CSV 能定位慢在哪里，不能单独证明为什么慢。

## 3. FlagTree 版本、平台与调用粒度

### 3.1 官方源码支持边界

| 能力 | 0.6 + Triton 3.6 | 0.7 + Triton 3.6 | 设计约束 |
|---|---|---|---|
| `gpu.alloc/local_ptr/copy` | 有 | 有 | 普通 copy 不等于必然生成异步指令 |
| `extract_tile/insert_tile/cumsum/load` | 有 | 有 | 可以复用局部数学操作 |
| typed `tle.pipe` | 有 | 有 | CTA 内缓冲与生产/消费；不是跨 CTA 队列 |
| `gpu.warp_specialize` | 有 | 有 | 需实际目标编译验证，不能由导入成功判断 |
| `set_layout`、`BlockEncoding/SlicedEncoding` | 没有 | 有 | 0.6 不能直接使用 0.7 layout 示例 |
| 公开 `alloc_barrier(s)/barrier_arrive/wait` | 未导出这组 API | 有 | 不能复用另一版本参数签名 |
| `gpu.copy(mask=..., barrier=...)` | 没有这两个参数 | 有 | 0.6 的尾部必须另做合法处理 |
| `range(..., reorder=True)` | 没有 | 有条件 | 需要 `loop_unroll_factor` 与构建宏 `__FLAGTREE_REORDER_LOOP_LOADS__` |
| Raw CUDA | 有 | 有 | 单独验证工具链、ABI 与 warp 语义 |

依据：[0.6 GPU exports](https://github.com/flagos-ai/FlagTree/blob/0.6.0+triton3.6/python/triton/experimental/tle/language/gpu/__init__.py)、[0.6 GPU core](https://github.com/flagos-ai/FlagTree/blob/0.6.0+triton3.6/python/triton/experimental/tle/language/gpu/core.py)、[0.7 GPU exports](https://github.com/flagos-ai/FlagTree/blob/0.7.0+triton3.6/python/triton/experimental/tle/language/gpu/__init__.py)、[0.7 GPU core](https://github.com/flagos-ai/FlagTree/blob/0.7.0+triton3.6/python/triton/experimental/tle/language/gpu/core.py)。

`reorder=True` 是编译调度候选，不是硬件异步搬运保证。0.6/0.7 NVIDIA compiler 中有 Ampere/Hopper 的 pipe lowering 分支，但通用 warp-specialize lowering 仍存在目标假设；A800 必须有自己的小编译测试和 PTX 检查。A800 不按 Hopper 的 TMA/WGMMA 设计；若研究 Tensor Core，使用适合 sm80 的路径。[0.7 NVIDIA compiler](https://github.com/flagos-ai/FlagTree/blob/0.7.0+triton3.6/third_party/nvidia/backend/compiler.py)、[Ampere 指南](https://docs.nvidia.com/cuda/ampere-tuning-guide/index.html)。

### 3.2 Raw 的重要澄清

**不是所有 Raw 调用都需要把 Triton 张量写到共享内存再读回。** 官方 0.6 vector-add 示例直接传 global pointer 和 scalar；该 ABI 能表达设备函数中的 thread/warp 循环。转换 pass 对 RankedTensor 参数分配并存入共享内存，对已有 MemDesc 主要增加所需同步，不代表再次复制一轮；普通指针/scalar 不触发这项张量桥接。

因此，独立 warp 行循环、连续 NNZ 流可将一个完整局部执行区域放在 Raw helper 中，通过原始指针访问数据，避免每一小块反复做 tensor↔Raw 桥接。它仍是明确的 **TLE-Raw CUDA 专用实现**，不能包装成普通跨平台 Triton。

依据：[0.6 Python 示例](https://github.com/flagos-ai/FlagTree/blob/0.6.0+triton3.6/python/tutorials/tle/raw/cuda/01-vector-add.py)、[对应 CUDA 示例](https://github.com/flagos-ai/FlagTree/blob/0.6.0+triton3.6/python/tutorials/tle/raw/cuda/01-vector-add.cu)、[参数转换 pass](https://github.com/flagos-ai/FlagTree/blob/0.6.0+triton3.6/third_party/tle/dialect/lib/Transforms/ConvertArgToMemDesc.cpp)。

0.7 Raw CUDA runtime 明确要求 clang≥20；0.6 工具发现方式不同。用户此前 `clang++` 不在 PATH 不能证明没有 `clang-20/21/22`。已通过 layout 算法也不能证明 Raw 编译链齐全。[0.6 runtime](https://github.com/flagos-ai/FlagTree/blob/0.6.0+triton3.6/python/triton/experimental/tle/raw/cuda/runtime.py)、[0.7 runtime](https://github.com/flagos-ai/FlagTree/blob/0.7.0+triton3.6/python/triton/experimental/tle/raw/cuda/runtime.py)。

### 3.3 CUDA 与 HCU 分开

必须区分通用release源码与HCU专用发布包。原文将HCU概括为只有`cumsum/gpu.alloc/copy/local_ptr`过于笼统：本地[11.27发布核查记录](../../../docs/tle/tle_review_sources_20261126.json)中的`0.7.1a1+hcu3.6`精确发布包还声明`gpu.set_layout/extract_tile/raw.call/raw.call_smem`，未声明pipe、warp_specialize和该组显式barrier。该记录只证明当时源码声明，不证明用户HCU安装或硬件已通过；本轮固定commit联网重取未成功，不冒充新实机/源码复验。后续按实际wheel和对应backend工具链分别验收，既不能将NVIDIA能力直接套给DCU，也不能笼统排除HCU全部Raw/layout能力。

官方当前 NVIDIA 推荐安装 0.7.0，HCU 为 0.7.1a1+hcu3.6，容器指南是滚动页面，不是旧 0.6 镜像支持证明。现有用户 0.7 环境不需要为了方案新建 `venv07`；缺哪项工具就报告哪项，不要求无依据换容器。[NVIDIA 清单](https://github.com/flagos-ai/FlagTree/blob/0.7.0+triton3.6/third_party/nvidia/backend/tle_supported.py)、[HCU 清单](https://github.com/flagos-ai/FlagTree/blob/0.7.0+triton3.6/third_party/hcu/backend/tle_supported.py)、[NVIDIA 安装](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-nvidia)、[HCU 安装](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-hcu)。

## 4. 候选组合：深化有效方向与探索不同分工

下面是研究候选池，不是一次性注册十个未经论证的名字。每项必须有独立实现差异；配置变化在同一候选内消融。

| 编号 / 拟议候选 | 适用算子与矩阵 | 与现有实现的实质区别 | TLE 路线 | 首轮地位 |
|---|---|---|---|---|
| D1 `csr_storage_layout_reduce` | CSR non 短/中行 mixed | 每 lane 相邻 2/4 个元素的存储映射，区分半精度加载与 FP32 累加；不是两个相距 V 的子块 | 0.7 layout；0.6 Raw 为后续对照 | 第一批布局候选 |
| D2 `csr_warp_private_reduce` | CSR non 中行，mip1/TSOPF/pkustk13 | 同 CTA 多 warp 各自独立行循环；不等组内最长行，不是一 CTA 一行 | 0.6/0.7 Raw 指针 ABI | 第一批核心候选 |
| D3 `csr_reordered_vector_reduce` | 中长行/长列 | 保留分工，显式编译加载重排，先隔离调度收益 | 0.7 reorder，需构建能力 | 小成本编译门槛候选 |
| E1 `csr_cursor_stream_atomic` | CSR non 长尾/大量空行，wiki/Stanford/mip1 | 连续 NNZ 流跨轮保留 owner；跳过重复搜索、按 owner 变化触发 flush | 0.6/0.7 Raw；纯 Triton 对照可后做 | 第一批长尾核心候选 |
| E2 `coo_owner_stream_atomic` | COO 连续长 run；所有 op | 每 lane 跨轮保留 owner/和，仅状态变化时 scan；不同于每块 carry | 0.6/0.7 Raw；TL vote 版作成本对照 | 第二批，复用 E1 数学 helper |
| E3 `csr_longrow_pipeline_reduce` | 足够长、内存依赖显著的行 | 下一块 value/index 与当前 x gather/计算重叠；证明异步或调度后才成立 | 0.6 pipe；0.7 pipe/barrier | 门槛后探索 |
| E4 `csr_transpose_peer_atomic` | CSR trans/conj、CSC non 热点 | warp 内按实际任意相同输出 key 聚合，不要求相邻；减少 atomic 次数 | 0.6/0.7 Raw | 局部碰撞诊断后实施 |
| E5 `csr_transpose_localhash_atomic` | 跨 warp 仍有高重复的 scatter | CTA 有界 shared hash 聚合，多 warp 复用；不只是扩大输出分片 | shared+Raw，先 CUDA；0.7 布局版 | 高风险备用，与 E4 分开 |
| D4 `csr_shared_row_panel` | SpMM CSR N≥32/64，中长行 | 一份 shared 稀疏行块由多个面板 warp 复用 | 0.6 shared+Raw warp分工；0.7 layout+shared | SpMM 优先候选，需新数据定位 |
| D5 `csc_warp_private_reduce` | CSC trans/conj 中长列 | 原生列内独立 warp 循环；不转 CSR | 0.6/0.7 Raw | D2 验证后迁移；SpMM 对应 panel 另评估 |

其中 D 表示已有有效方向的深入，E 表示不同成本结构的探索，编号仅用于报告，不进入公共算法名。短行不是唯一重点：D2/D3/E1/E3 专门覆盖中长行与不均匀工作，E4/E5 覆盖转置散射。

### 4.1 D1：half 存储布局，而不是再加一条累加链

以旧 static-tile/scalar-bound 为对照，在新 kernel 中明确一个 lane 拥有连续 e=1/2/4 个 NNZ，warp/subgroup 映射与 R/V 分开配置。半精度值按消费时点转 FP32，索引保持现有合法宽度；x 仍按 col gather。

要验证的是连续 A/index 的机器码 load 数量与 sector 利用率，而不是仅把 `size_per_thread` 改成 2 就宣称向量化。行首奇数、尾部、mask 会阻止合并，不能给任意 row pointer 写虚假的 alignment hint。对齐处理是单独消融，不同时改变 R/V/warp/累加顺序。

风险：索引 4 字节、x 随机读取、FP32 累加寄存器仍存在；可能增大 live range、降低并发。因此应与旧 static 同配置及当前逐矩阵最佳比较。若没有减少实际 load 或调度成本，只把它记为负结果。

### 4.2 D2：一个 CTA 多个真正独立的行消费者

CUDA 中一个 block 可以包含多个 warp，各 warp 独立执行行循环。当前 `row_vector_kernel` 是一个 Triton program 一行；多行 tile 又常按组内最大行长驱动。仅增加 layout 不会自动生成各 warp 独立的 while。

新候选每 CTA 4 个 warp 起步，每 warp 唯一拥有一行；完成后以固定 grid-stride 进入下一行，不领取全局 ticket、不生成全局队列。warp 内按 32 个 NNZ 一步读取并 FP32 累加，结束 shuffle reduce 后写一次结果。行号 `r=global_warp_id+k*total_warps` 的集合互斥，保证唯一写回；空行写零。

所有 warp 内 collective 使用一致的参与 mask；尾部 lane 贡献零但参与必要 shuffle。warp 私有不等长循环内不出现 CTA barrier，Raw 调用入口和退出保持整个 CTA 合法控制流。整体通过 global pointer ABI 调用，不每行传张量穿过桥接。

**减少：** 小中行的一 CTA 一行资源浪费、多行 tile 的组内等待、全局计划/partial/finish。
**新增：** 更多独立 warp 状态与归约；超长单行仍单 warp，是明确局限。不能据此宣称解决全部长尾。由 E1 负责另一种均衡方式。

旧row-vector默认K=128，新warp每轮32个NNZ时，长度128的行可能从一轮变为四轮，循环和指针更新会增加。需要比较每lane处理1/2/4个元素的成本；不能仅凭warp占用更细就宣布指令减少。

对 mip1/TSOPF，先比较 2/4/8 warp 与固定有限 grid；不同时加对齐和预取。mixed 值转换必须发生在乘法前。原 FP32/FP64/复数策略若扩展也独立传 compute type，不能原样使用 AlphaSparse 输入类型累加。

### 4.3 E1：保留行游标的 NNZ 流，减少实际发生的搜索和 scan

每 warp 分到互不相交的连续 NNZ 区间，跨多轮处理；一个长行自然分散到多个 warp。初始化须定位每个有效 lane 的首个 NNZ，而不是只搜索 warp 首元素就假定整组同一行；之后每 lane 保存 owner、row_end、局部和。

- 新位置仍小于保存的 row_end：不用再次搜索 owner。
- 越过行尾：尝试邻行；不命中时用指数探测建立范围，再 upper-bound 二分。复杂度与搜索范围的对数相关，不能线性遍历 46,053 个空行。
- 全 warp 的 owner 都未变化：直接延续各 lane 累加，不执行 scan。
- 有 lane owner 改变：首版保守地归约并提交整组旧状态，清零后消费新位置；同 owner 的相邻片段合并，剩余片段 atomic。整个旧状态 flush 比选择性复杂 flush 更容易证明，不等价于复制原 Ginkgo 每个细节。
- 区间结束显式 flush 一次；尾部无效元素不能形成有效输出 owner。

状态固定保留 `old_valid/old_owner/old_sum`：先按旧状态 flush，随后更新为新 owner/valid，最后才加入新位置乘积。有效 lane 变为无效也属于需要处理的状态变化，不能被简单的“新位置mask=false”丢弃旧部分和。E2沿用同一状态契约。

每个 NNZ 只在所属 warp 区间加载/相乘一次；每个局部贡献只在状态 flush 时提交一次。输出先初始化，所有跨 warp 累加使用计算精度 atomic。FP16/BF16 输出最后转换一次；宽输出不经半精度缓冲。

与旧队列不同：不做全矩阵行分类、队列压紧、partial、finish。与 nnz-local/merge 不同：不每 tile 重做完整搜索和无条件 scan，不按 row-end+NNZ 事件逐个消耗所有空行。

代价是 owner 状态寄存器、vote、整数分支、atomic 和初始化；短行密集时几乎每轮 flush，可能很差。固定 NNZ 流分配也可能局部性不佳。必须记录每 NNZ 的搜索/flush 数与完整 run，而不是把负载均衡本身等同于性能。

全warp统一flush的收益要求整组状态能持续稳定：即使大部分lane处于长run，一个频繁换owner的lane仍会触发全组flush。因此还需记录 `warp_flushes/processed_warp_chunks`，不能仅靠单个长run存在来预测收益。

### 4.4 E2：COO 跨轮延迟 flush

沿用 E1 的状态机，但 owner 直接来自当前输出行索引，不需要 CSR owner 搜索。每 lane 新 owner 未变化就累计；任一变化触发旧状态 flush。无序输入和非相邻重复坐标仍正确：更多 flush/atomic，只影响速度，不要求排序/coalesce。

这与已有 stream 的“块内 scan＋首尾 carry”、runclass 的“单块识别单行”均不同。归约频率从每块固定一次变为由实际 owner 变化决定。验证使用同一输入顺序，不为了显示收益在测试外偷偷排序。

### 4.5 D3/E3：先编译调度，再共享内存流水

D3 保持一行向量分工，在具备构建能力的 0.7 上比较 reorder 关闭/开启，固定 K/warp，再改变展开倍数。展开后的 load 提前不等于 x 的间接地址依赖消失。

只有 profiler 显示长序列确有可隐藏的 load 等待，才做 E3：将下一块连续 A/index 放入另一个 shared 缓冲，同时消费当前块的 x gather 和累加。0.6 pipe 和 0.7 barrier/copy 分别实现尾部；所有消费前等待、复用前释放都必须有明确同步契约。先用同步版量出 shared 搬运代价，再用异步版检查能否抵消。PTX 没有预期 async 指令或时间线没有重叠时，不能报告“异步流水已生效”。

shared 资源增加可能减少 resident CTA，且 x 仍是间接读取。对只有两三轮的中行，该方向可能不值；不把它统一强加到 D2 或所有类型。

### 4.6 E4/E5：原生 scatter 的局部聚合

E4 保持 CSR trans/conj 或 CSC non 的原格式，映射一个 warp 处理多个源行/列，使不同源对象可能命中同一输出 key。Raw CUDA 可用 match/vote/shuffle 形成 peer 集合，每组只提交一次 FP32 atomic。peer集合仅含本轮有效贡献且拥有唯一leader，只归约相同key；不能用普通 XOR reduction 处理任意非连续 peer mask，首版采用可证明完整的 peer 遍历/归约。conj 仅作用于 A。

先在局部性诊断中测 `有效贡献数/warp内不同输出key数` 和热点频率。全局输出热点不等于 warp 内重复；如果一个 warp 仅看一个无重复 CSC 列，几乎没有可聚合项。

E5 只在跨 warp 重复仍高时探索：每 CTA 初始化有界 shared key/value 表，整数 CAS 占 key、计算精度 atomic 累加 value，所有贡献完成后 CTA 同步并统一 flush。探测步数有上限，未插入的贡献直接执行全局 atomic；这是明示的有界算法路径，不丢项、不动态改算法。表初始化在插入前完成，避免 key 已发布而 value 未初始化的竞态；禁止锁内跨 warp barrier或全局自旋。

在一次flush前不驱逐或重置key。仅当CAS结果为空槽或同key时累加；只有达到探测上限且尚未累加的贡献走全局atomic。初始化与flush屏障必须CTA一致，空warp不能提前return而跳过屏障；每个有效表项只有一个flush负责者。无效key使用不会与合法索引碰撞的表示。

成本诊断包含表命中率、平均/最大probe、fallback比例、shared atomic冲突及初始化/flush，不仅统计global atomic减少数量。对上述状态算法统一要求：每个贡献只能处于“尚未加载、由唯一lane/表项持有、已经提交”之一，状态单向转移；不能在旧贡献未处理前覆盖owner/key。

E4/E5 都必须与旧 sharded H=1 和既有最佳 H 分开比较，不能将免转置重建的收益冒充局部聚合收益。不会先转置 CSR 再声称原生 scatter。

### 4.7 D4：共享内存必须用于真实复用

SpMM 中，同一稀疏 value/index 可以服务多个 RHS 输出列面板，这是比 SpMV “写一遍乘积、再读一遍”更明确的 shared 用途。

新候选一个 CTA 负责一行/小行组的多个面板：协作加载一个 A/index 块，多个 consumer warp 分别读取对应 B 面板；最后写互不相交的 C 列。half 存储保持到消费时提升 FP32；不同 panel 可共享索引预计算但地址乘法保留足够宽度。

对照旧 `csr_row_panel` 的单面板和 kparallel，不把扩大 BN 自身算作新思想。先测试 N=32/64/128，记录每个 A/index 实际重复读取次数、shared/barrier成本与寄存器。N 很小无复用机会时不适合。opB 按真实 stride，不能靠物化未计时的 B 制造连续性。

CSC trans/conj 可以同样以原生列作对象；CSC non 不直接套用这种独占输出模型。

## 5. 研究与开源实现：借鉴什么、不借鉴什么

| 来源 | 可用思想 | 本库改造 | 限制与辨析 |
|---|---|---|---|
| AlphaSparse / Ginkgo CSR row-partition | 持续 owner 游标、预测/跳跃、变化触发 scan | E1；原始 CSR，明确 FP32 mixed 状态 | 原 C++ 模板可能按输入类型累加；HIP 分支也不能假定固定 32 适合 wave64 |
| AlphaSparse CSR vector | 一 warp 一行、warp 独立 grid-stride | D2，用 Raw 提供控制粒度 | 不是把现有一 program 一行改 layout 即完成 |
| Ginkgo COO | owner 稳定时延迟归约 | E2 | 无序输入保正确，不保证有可利用长 run |
| CSR-Adaptive / rocSPARSE LRB | 按工作量选择执行粒度，超长行多执行单元合作 | 检查现有三类分工的成本，保留已验证对照 | 我们已有类似分类；再换阈值不是新的移植。官方明确 preprocessing 需摊销 |
| Merge-path | 对行界与 NNZ 分配工作 | 保留旧 merge 验证 | 已有三个近似方向；不再重复注册 merge 名称；空行很多时事件成本不能忽略 |
| CSR5 | tile 内描述与分段归约、转置存储映射 | 可借鉴局部映射，作为准备复用研究 | 原格式转换是算法的一部分；不在本次单 run 结果中隐藏转换 |
| Sputnik | subwarp、向量加载、行调度、half存储+FP32计算 | D1/D4 的映射与临时量生命周期 | 文献 mixed 使用16位索引，不能把其速度直接套到我们的int32/64；不照搬不满足条件的对齐 |
| GE-SpMM | coalesced row caching、多个输出列共享稀疏数据 | D4 的共享行块/多个 consumer | SpMM有列间复用，SpMV没有同样的N维复用，不能直接外推 |
| PyTorch Triton BSR、Triton教程 | tile/meta配置、尾部mask、编译资源反馈、持久grid | 复用工程方法与资源证据 | BSR块稠密约束不等于任意CSR；没有找到就不声称FlagGems有可直接照抄的CSR实现 |
| Acc-SpMM（PPoPP 2025） | 数据亲和、压缩格式、Tensor Core流水 | 作为后续高密度局部块的独立研究 | 不能仅凭论文A800结果推导本库收益；需计入重排/打包、数值和空算成本 |
| pSpMV等数值分区 mixed | 按可表示精度分拆数据 | 本轮不采用其数值降精度策略 | 我们已经收到固定FP16/BF16输入，且计算契约固定FP32；改变值精度不等价于实现优化 |

本地精确来源：

- [AlphaSparse CSR vector](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_vector.h)：`csr_gemv_vector_memalign`。
- [AlphaSparse CSR Ginkgo](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_csr_row_partition_ginkgo.h)：`find_next_row/process_window/load_balance_spmv_kernel`。
- [AlphaSparse COO Ginkgo](../../../alphasparse/cuda/kernel/level2/alphasparse_spmv_coo_row_partition_ginkgo.h)：`coo_spmv_ginkgo_kernel`。
- [当前 CSR kernels](../../src/flagsparse/sparse_operations/_spmv_csr_kernels.py)：`row_vector_kernel`、`nnz_local_reduce_atomic_kernel`、`abc_rowwindow_smem_kernel`、`abc_vector_layout_kernel` 等为旧对照。

AlphaSparse 本地 CSC wrapper 的单 block/单 thread 启动不是可直接移植的优质并行基底。已有 line-enhance/merge-smem 也已在本库尝试，不能再冒充未探索方向。

研究出处：[Ginkgo CSR 源码](https://github.com/ginkgo-project/ginkgo/blob/develop/common/cuda_hip/matrix/csr_kernels.template.cpp)、[CSR-Adaptive 论文](https://www.computermachines.org/joe/publications/pdfs/hipc2015_spmv.pdf)、[rocSPARSE 7.0算法与预处理说明](https://rocm.docs.amd.com/projects/rocSPARSE/en/docs-7.0.0/reference/generic.html)、[CSR5](https://arxiv.org/abs/1503.05032)、[Merge Path 论文](https://lukeo.cs.illinois.edu/files/2015_DaBaMeOlGa_merge.pdf)、[Sputnik论文](https://arxiv.org/html/2006.10901v2)、[Sputnik源码](https://github.com/google-research/sputnik)、[GE-SpMM论文](https://arxiv.org/abs/2007.03179)、[GE-SpMM源码](https://github.com/hgyhungry/ge-spmm)、[PyTorch Triton BSR](https://github.com/pytorch/pytorch/blob/main/torch/sparse/_triton_ops.py)、[Triton资源反馈教程](https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html)、[Acc-SpMM](https://arxiv.org/abs/2501.09251)、[pSpMV](https://link.springer.com/article/10.1007/s42514-024-00195-x)。

## 6. 进一步探索：可能改变上限，但不混入本轮成绩

以下允许保留研究入口，不因当前不实现就断言没有价值：

1. **重复结构 inspector/executor。** 如果应用实际反复使用同一结构，可探索已校验的 row schedule、NNZ起点和紧凑索引；分开报告准备成本和重复 K 次均摊。盈亏平衡为 `K > T_prepare/(T_old_run-T_new_run)`（分母必须为正）。不能把每次必要构建藏入 prepare；不能与目前完整 run GM 混表。
2. **局部索引压缩。** half 的 A 仅2字节而 int32 index4字节；小列窗口可尝试 base+uint16 offset。必须检查全部范围并计打包成本，不能静默截断。单次run可能无收益，优先作为结构复用方案。
3. **局部块提取/低密度Tensor Core路线。** 先测真实块密度与padding。一般 SpMV N=1 对矩阵乘单元列维利用率差，不能拿Tensor Core峰值作预计吞吐；SpMM N较大才可能合算。重复坐标合并、溢出、FP32累加语义与格式成本须单独验证，当前不自动引入。
4. **x/B局部性变换。** 优先检查现有数据的reuse distance与L2命中。若需重排列和x，必须保持数学等价并计入相应生命周期；不把输出置换或输入构造放在测时之外。纯 cache hint只能先做配置消融，不能猜 `.ca/.cg` 一定有益。

## 7. Profiler可以自动接入，不需要用户手动逐kernel操作

### 7.1 当前有什么、缺什么

现有 `--perf-metrics` 是有用运算吞吐与逻辑带宽模型；`--task-diagnostics/--locality-diagnostics` 是独立软件诊断。它们不是硬件计数器。本次接入 nsys/ncu 的独立采集链；Proton、编译产物自动导出及候选专用机制计数尚未实现。

本次增量位于原文件，不新建 Python 文件：

| 现有位置 | 接入责任 |
|---|---|
| `tests/benchmark_utils.py::add_type_combo_arguments` | 可选 profiler 参数与合法组合检查 |
| 同文件 mixed共用循环 | 保存精确case清单、正式结果落盘、独立诊断调度 |
| `tests/test_spmv_csr.py` regular循环 | 同样诊断hook，不能只覆盖mixed |
| `run_flagsparse_pytest.py` | 复用子进程、超时、日志及原参数透传；结果增加 profile 目录与索引位置 |
| `tools/run_cuda_tests.sbatch` | 原容器/venv流程；发现容器内工具，无需新增venv参数 |

已接入开关为 `--profile nsys|ncu|both`、`--profile-iters`（默认3，范围1–10）、`--profile-timeout`（默认每个采集/导出进程300秒）。第一版覆盖六个 CSR/COO/CSC SpMV/SpMM 的显式 `--type-combos` 路径，以及 SpMV CSR 的 regular 路径。其他 regular 入口明确拒绝该开关；不把未接入路径称为支持。

仅允许单显式算法/配置，并要求 CSV 输出；拒绝 auto/all/compare 及厂商算法扫描同时采集。默认关闭，不改变旧命令。按已输出 CSV 选择“当前赢家＋机制对照”，避免所有矩阵×算法都进行昂贵重放。调用命令随交付直接提供，不在本文重复保存。

### 7.2 运行分离

```text
正常 benchmark（保留 cuSPARSE）→ 正式 CSV 即时落盘
  → 同条件 case manifest
  → 独立诊断进程重建输入/prepare、JIT、warmup
  → 小范围 nsys/ncu 采集完整run
  → profiler文件与结构化摘要，关联原case，不改正式耗时
```

诊断worker禁用其自己的正式采样、q4追加与vendor采集，不代表正式benchmark关闭cuSPARSE。保存当前 case 的实际输入值、shape、stride、storage offset 和指纹，使用相同的原始请求配置重新 prepare，再核对解析后的算法、配置、计算/输出类型。不能把 resolved config 冒充用户显式 config，否则可能触发不同的缓存策略或配置校验。

regular CSR 复现预先分配并复用 out；mixed 复现原有 run 内输出分配。opB 原样传入 run，不提前再应用一次。诊断 worker 使用当前 Python/venv 的实际模块路径；JIT、prepare、预热和路由检查都位于采集区间外，采集通过 CUDA profiler start/stop 限定为完整 prepared run。nsys/ncu 串行执行，不让诊断相互争用 GPU。每个 case 的正式 CSV 行已先 flush，诊断失败不会修改该行及加速比。

新增身份信息：node、GPU UUID（当前 PyTorch 可提供时）、driver/tool/FlagTree/Triton版本、源码commit/dirty状态及case指纹；不能取得的字段留空并记录原因。不同GPU同时跑不是同GPU争用，但仍不能把跨GPU的小波动直接归因于算法。

输出位于 `<CSV文件名去掉扩展名>_profiles/`：`index.jsonl` 汇总 case；各独立子目录保存 `manifest.json`、`summary.json`、工具日志、原始 `.nsys-rep/.ncu-rep` 和导出的 CSV。临时输入 payload 在诊断结束后删除。summary 保留正式结果快照与各工具状态，但不以 profiler 时长覆盖正式 ms。开始/结束会打印 `[profile]`；超时或收到 SIGINT/SIGTERM 时只清理本次创建的进程组。runner 仅在启用 profile 时登记本轮子 benchmark，取消时传递信号并阻止后续任务启动；未启用时保留原行为。

### 7.3 采哪些信息、用来做什么

| 层次 | 自动采集 | 回答的问题 |
|---|---|---|
| nsys时间线 | kernel次数、清零/转换/producer/consumer/finish顺序、CUDA API、GPU空隙 | 慢在计算还是多阶段提交/分配 |
| ncu资源/访存 | 按本机可用 section 选择 LaunchStats、Occupancy、MemoryWorkloadAnalysis、SchedulerStats、WarpStateStats；保存原始指标CSV，实际字段依工具/GPU而定 | 换布局、改并发、减少搜索/scan还是改分工 |
| 编译产物（未接入） | 与配置绑定的TTGIR/PTX，必要时cubin/SASS | 实际load宽度、layout转换、FP32转换、是否生成async |
| 候选专用机制计数（未接入） | searches/NNZ、flushes/NNZ、输出key局部去重率 | 候选理论减少的工作是否真的减少 |

诊断计数只存在于独立instrumented版本，不能为收集它们在正式kernel加入全局计数atomic。

Nsight Compute可能重放并改变cache；其时间不进入GM。队列、ticket、atomic等需每次重建完整状态，不能只抽consumer重放。本次使用独立worker的 application replay、strict匹配、cache-control=all、clock-control=none，并记录设置；工具不能匹配多次launch时明确报告，不拿错误重放作结论。首次只对少量代表矩阵采集；大矩阵的CPU快照、诊断进程输入和应用重放会额外占用内存与时间。[Nsight Compute Guide](https://docs.nvidia.com/nsight-compute/ProfilingGuide/)、[CLI](https://docs.nvidia.com/nsight-compute/NsightComputeCli/)。

Proton可作为后续局部周期工具，不是第一轮硬依赖。上游当前文档说明普通Triton DSL的intra-kernel插桩默认受限，因为编译调度、流水和复制可能移动插桩；不能假定FlagTree0.7 wheel即兼容最新Proton。[Proton文档](https://github.com/triton-lang/triton/blob/main/third_party/proton/docs/intra-kernel.md)。

工具缺失/计数器权限不足记录 `PROFILE_UNAVAILABLE`；执行或导出错误记录 `PROFILE_ERROR`；超时为 `PROFILE_TIMEOUT`；没有捕获 kernel 为 `PROFILE_SKIPPED`。一项工具成功、另一项不可用/跳过时，整体显示 `PROFILE_PARTIAL` 并列出各工具状态；真实ERROR/TIMEOUT仍优先，不被部分成功掩盖。nsys导出后只读既有SQLite的`DIAGNOSTIC_EVENT`，将兼容性及完整性警告写入tool的`warnings`并打印；缺文件/字段或读取失败明确记录，不能称为无警告。

均保留已落盘正式结果，不把没有报告称为采集成功。容器内工具和GPU计数器权限需要集群提供，代码不能绕过管理员限制。[NVIDIA权限说明](https://developer.nvidia.com/nvidia-development-tools-solutions-err-nvgpuctrperm-nsightcompute)。HCU后续使用实际安装的DTK/ROCm工具单独适配，不把CUDA计数器名复制过去。

原 `tests/ci/test_runtime_policies.py` 增加CLI约束、采样隔离、工具错误分类、FAIL耗时保留、Python启动路径及strided输入重建测试；`tests/ci/test_runner_result_format.py` 补充启用profile时的进程登记/取消与signal恢复检查。前者继续遵循原 `FLAGSPARSE_TRITON_SMOKE=1` CI约定；这两份文件均不属于 runner 默认 CSR accuracy 文件集合。当前仅通过源码/AST/diff检查，未执行这些测试或采集工具。

### 7.4 第一批最小数据

先取 neos3、wheel_601、Stanford、mip1、TSOPF、pkustk13，每个当前最佳和一个机制不同的候选，两种宽输出，共24条件做轻量时间线；选8–12个做ncu。E1再增加wiki-Talk，E4另选经局部key诊断确认碰撞的矩阵。无需重跑所有30矩阵×36算法的硬件计数器。

### 7.5 12.01首个smoke反馈

用户返回`profile_104144`：FP16/FP16→FP32的3×4、3 NNZ synthetic中，FlagSparse与cuSPARSE均PASS、最大误差0。nsys捕获1次`row_vector_kernel`（3.104 µs），捕获/导出exit0；ncu exit1，明确`ERR_NVGPUCTRPERM`。该数据验证一条实际采集链，不能代替六算子或真实矩阵的验收。

nsys 2025.3.1数据库另有驱动CUDA API 13.1不受该构建直接支持、使用12.9库采集，以及CUDA/NVTX事件可能不完整的警告。先使用nsys已有可用数据分析调用阶段，同时让管理员处理ncu权限、提供适配当前驱动的nsys；不将缺少硬件计数器解释成已知访存瓶颈。详细数据与原因见[12.01 smoke核验](../../../test_mixed_data/12.01data/PROFILE_SMOKE_REVIEW.md)。

## 8. 初版实施波次和明确门槛

下表保留初版谱系；12.01 profile后的当前任务分工以第13节为准。某方向需额外证据不代表从候选池移除，不能用第10节局部优先级替换十方向台账。

| 波次 | 交付 | 是否新增算法 | 门槛 |
|---|---|---|---|
| 0 | 自动profile入口与精确case身份已源码接入；计算节点采集和Raw ABI小样本待验证 | 否 | 能区分工具不可用与真实编译/执行错误；不污染正式计时 |
| 1A | D1 half存储layout，旧static/scalar消融 | 是，独立kernel；参数变化不新增名字 | 无假对齐、无提前窄化；生成代码确有映射变化 |
| 1B | D2 warp独立行循环 | 是 | warp参与mask、空行、strided out、长尾完整性，Raw小样本通过 |
| 1C | E1 owner-cursor NNZ流 | 是 | 搜索upper-bound、flush完整性、空行与超长行；计数验证减少重复工作 |
| 2 | E2 COO、E4 scatter、D4 SpMM复用 | 各自独立 | E2有跨轮长run；E4有局部重复；D4有面板复用机会 |
| 3 | D3编译重排、E3流水、E5局部hash、D5 CSC迁移 | 按通过机制门槛的方向实施 | 不强求每项都加入，不把只换API的实现当新算法 |

波次不是要求所有任务串行：profile接入、D2/D1实现论证、E1正确性模型可以并行；完整性能结论必须等待对应编译/准确性关卡。当前轮不直接修改上述算子。

配置消融保留旧 scalar-bound/static/row-vector/S128以及旧全算法最佳。新算法专用config仅用于单显式算法，不传给compare。原高层API、prepare/run、规格、query、benchmark、pytest marker和runner必须由同一声明联动，明确op限制，不重犯注册可枚举但prepared字段/返回结构未接通的问题。

## 9. 正确性与公平性能协议

1. 小样本先覆盖四种mixed组合、全部声明op、合法索引、空维度、重复/无序、尾部、宽输出、NaN/strided out、身份和输入不变，再做normal。Raw额外覆盖warp边界、不同warp循环轮数、非连续peer集合。原共享容差不变。
2. FP16输入已有Inf与算法数值错误分别记录；另用有限合成值验证正确性，不用修改真实矩阵数值来改善正式报告。
3. 同批同GPU保留旧、新与S128；关键case按ABBA交错至少5轮，报告中位数和离散程度。选配置与最终验证数据分开，避免在相同噪声里选最小值后宣布收益。
4. 固定每个矩阵的vendor条件，不能按FlagSparse算法挑选更慢baseline。默认vendor与厂商算法扫描是两张表；不从不可用、descriptor错误或不同输出类型借用分母。
5. 始终 `ms=process_cpu_ms+gpu_ms`，同入口同prepare边界。初始化、每次必要计划、转换和全部归约计入run；诊断不改分母。GPU效率指标继续以gpu_ms报告，prepared-run指标保留对应范围。
6. 所有有效耗时保留精度FAIL标签，性能与准确性各自统计；编译/执行错误没有有效耗时，单列缺失原因。正确性未通过的候选不推荐部署。
7. 报告单算法、新旧最佳GM/AM、胜出及>5%胜出比例、移除候选的GM损失、回退矩阵。给出目标子集与全部矩阵两张表，不能只报赢家，也不能把单算法退步说成候选包络倒退。
8. 继续投入参考为目标子集可重复约10%以上收益或整体最佳GM可重复约1%以上提升；这是研发门槛而非承诺。观察波动与收益同量级时继续重复，不据此切默认。

最终需要分开回答三件事：**数学上正确；机器码/硬件成本按设计改变；完整run使mixed整体最佳GM真正提高。** 三者不能互相代替。

## 10. 12.01代表矩阵profile后的优先级调整

本节基于`test_mixed_data/12.01data/nsys_representative_132421`，不以此前synthetic smoke替代真实矩阵证据。主批为8个代表矩阵、30个矩阵×配置对照、regular/mixed共180行；180份nsys均有kernel和三轮一致序列，也均有驱动/CUPTI兼容告警。不是全30矩阵性能验收，不把缺少ncu作为当前推进前提。

### 10.1 证据与决策

| 证据 | 调整后的决策 |
|---|---|
| 四种mixed在已测候选中加入aligned/classified/TLE没有改变最佳包络；FP64只因TSOPF改善 | 优先解决实际主力的瓶颈，不以新增名字数量衡量进展 |
| mip1的513–1024行承担58.735% NNZ，>1024仅2.118%；cooperative producer占kernel活动80.9% | D2收敛为独立warp-private producer＋原长行协作，先已有R/V消融，停止只围绕long consumer扫P |
| wiki fused kernel合计约198µs，NNZ-local约262µs，但完整run约576/313µs | 先定位融合运行时的提交/分配空档；不改分母、不隐藏必要工作 |
| wiki fused init→producer的大部分间隙发生在下一launch尚未进入时 | 补逐run及CPU子阶段标记，不能把全部空档解释成GPU依赖等待 |
| neos3 explicit layout kernel约77µs，compiler约365µs，但完整调用仍输bounded | D1保留布局方向，先把本体收益兑现到完整run，再扩大候选 |
| classified fastpath-on在mixed mip1/wiki计算体及完整时间都更慢；flat wiki本体约4.30ms | 当前fastpath/flat结构不继续扩张；E1必须消除逐空行推进并复用owner状态 |

上述kernel数字来自独立profile，不与正式ms相减得到“精确CPU时间”。regular正式复用out并外层event包public run；mixed每次分配并在公共校验后的内部event计时，profile分别匹配其输出约定。不同类型的时间差不能全归因于dtype。

### 10.2 D2的具体收敛

拟议独立名称`csr_warp_private_cooperative_reduce`，尚未注册实现。保留L1024、原long consumer/finish；仅改变producer：每warp独占一行、执行warp私有while，以warp-grid-stride换行。普通行直接写输出，长行lane0一次整数atomic入队，后续同流kernel处理。无中行队列、排序或槽位scan，区别于three-tier、window、refill和仅改layout。

不等长warp循环内禁止CTA barrier，shuffle参与mask一致；Raw调用全CTA合法进入/退出，使用原始指针/scalar ABI覆盖整个producer。新方式比旧每行组聚合入队可能多整数atomic，必须记录；不是免费控制。0.7 layout已通过不能证明Raw工具链可用，0.6和HCU各自按能力验证，不静默回退。

先用已有cooperative做R/V=`4/16、4/32、8/16、8/32`的2×2对照，固定L1024/P8/G128/K128和warp数；再单独测L512/L256。L512会将约60.85% NNZ送入队列，不能把producer变短误称完整收益。Raw候选另与旧R4/V32/producer warps4同配置对照。

### 10.3 E1保持独立NNZ流，与D2并行

保留`csr_cursor_stream_atomic`规划：warp持有连续NNZ区间，每lane保存owner/end/valid/partial；位置仍在原行则不搜索，owner/valid变化时先flush旧状态、再更新并消费新值。跨空行使用upper-bound或指数探测后二分，不线性逐行推进。尾lane失活也必须flush旧partial。

初始Q128/256/512，按相同Q隔离owner复用、按变化flush两项收益；独立计数版观察搜索/flush/atomic次数，不进入正式计时。输出使用既定计算精度atomic，半精度最终转换；不把已有NNZ-local换名。

### 10.4 诊断先增量，正式接口与统计保持

当前可用warmup变化、shell重复、regular compare共用同一次baseline、单算法nsys。当前没有`--out-reuse`、`--repeat`或`--profile-target vendor`；SpMV也不支持现有CSC SpMM专用vendor-diagnostic，不能写成现成命令。

计划补充默认关闭的逐run/CPU阶段NVTX、profile同步节奏、输出策略消融及vendor sidecar审计。regular CuPy与直接Generic作为不同身份对照，native诊断不替换原vendor_ms。需要分配优化时，先量出分配成本；仅交换empty与zero的顺序没有消除工作，不计为优化。可评估本次调用内打包workspace，但不引入跨调用缓存/全局池。

详细证据、区间NNZ比例、正确性约束和分阶段实验表记录在该日期`analysis/NEXT_STEP_PLAN.md`及其CSV。完整计算节点命令仍在聊天交付，不写入本设计文档。本轮仅追加分析和方案，未改算子/测试源码、未运行GPU或pytest、未暂存提交。

## 11. 泛化协议：优化结构类型，矩阵名只作证据索引

### 11.1 对前一轮推进方式的修正

12.01代表样本用于发现机制：例如同组最长行控制循环、NNZ tile跨空行扫描、kernel之间主机尚未提交launch。它们不能证明某个设计对其他矩阵有效。此前推进说明过度围绕mip1/wiki/neos展开，并未持续展示其他方向，容易把局部诊断误当研发目标；本节与第13节明确纠正这一点。

**算法不能读取矩阵名称、文件路径或指纹来选择实现/参数；不写针对已知矩阵精确shape/NNZ的特判。** 普通维度、dtype、stride、后端资源参数和通用结构指标可以用于配置，但新增结构统计若成为真实执行所需工作，必须计入该算子约定的prepare/run，不能借测试脚本免费提供。当前不新增自动路由或调优器。

一项有价值的优化应满足“具有某结构特征时改善、特征消失时收益减弱或反转”的可检验解释。无需每个算法覆盖全部矩阵，但算法族应覆盖互补结构类型；目标是未参与调参的新输入也能受益。

| 结构维度 | 需要记录的量 | 预测机制与候选 | 不足以支持的推断 |
|---|---|---|---|
| 普遍短行/列 | 长度分位数、各区间NNZ比例、少量尾部工作量 | D1映射；原scalar/static/S128作强对照 | 平均长度短不代表尾部可忽略 |
| 中长主体与局部不均 | 长度分布、实际R行组的最长迭代量、组内空转模型 | D2独立warp；D3加载调度 | 全局方差相同不代表相邻行组等待相同 |
| 极长尾/大量空行 | 长行NNZ占比、空行率、NNZ块跨越行数、owner稳定轮数 | E1固定NNZ分工；E3足够长循环 | 只看最大行，或只看空行率 |
| COO输入顺序 | 真实输出owner的run长度、warp触发flush频率 | E2跨轮状态复用 | 全局同行数量多不代表局部连续 |
| scatter冲突 | 实际warp/CTA映射内不同key数、跨warp重复、全局热点 | E4 peer；E5 bounded hash | 全局热点等价于局部可合并 |
| RHS局部性 | 索引跨度/重复引用、工作集、真实stride | D1/D3/E3成本辨析；D4面板访问 | 软件逻辑带宽等于实际HBM带宽 |
| SpMM列间复用 | N、面板数量、相同A/index重复读取、B/opB布局 | D4 shared row panel | SpMV也有相同的列间复用 |
| 调用规模 | NNZ/输出长度、内核数量、完整run、提交时序 | 贯穿各方向的运行时降本 | 将不同实验时间相减作为精确CPU成本 |

同一矩阵可同时具有多个特征，不按一个平均行长硬分成唯一类别。CSC归约按实际列长度，转置/scatter按实际输出key，不能把CSR non的行指标机械复用。

对R行同组循环，可记录纯软件估计

\[
\eta_{group}=\frac{\sum_r q_r}{\sum_g R\max_{r\in g}q_r},\qquad q_r=\lceil\ell_r/V\rceil.
\]

其中只取该计算路径负责的行，尾组无效槽位取零；分母为零时记N/A。它近似衡量循环槽位的有效比例，**不是硬件occupancy或实际指令利用率**。D2的假设应在低/高eta两侧分别测试，不只挑已知不均矩阵。

### 11.2 三层测试集，防止把反复调参当泛化

| 集合 | 用途 | 规则 |
|---|---|---|
| 现有30个真实矩阵 | 开发、消融、历史回归 | 已多次用于设计和调参，全部视为已见数据；事后family分组不能重新获得盲测身份 |
| 机制控制集 | 验证因果方向、正确性、适用边界 | 在原accuracy/synthetic范式内构造多种子样本，固定主要量逐项改变结构；不并入真实矩阵GM |
| 新真实问题家族 | 冻结配置后的泛化评估 | 首轮目标12–18个未用于设计/调参的矩阵，覆盖短行、中长行、长尾、高空行、局部性、热点/面板复用等条件；规模不够时明确记录覆盖缺口 |

新增真实集先按来源/问题家族登记manifest及结构统计，再冻结候选、有限配置和评价规则，最后测性能。同源尺寸变体、重排版放同一组，不能分到调参与盲测两侧。看完结果再修改算法后，该批转为开发证据，下一次泛化结论需新的留出家族。现在还没有这些新家族的测试结果，不声称已经泛化。

机制控制至少包含：

- 固定总NNZ和长度直方图，改变长行在行组中的集中/分散位置，检验D2，而不是只换平均长度。
- 固定非空行及NNZ，增加空行间隔/总输出长度，分别观察定位和必要清零；E1不能消除输出初始化的O(M)成本。
- 固定行长度，改变列索引局部性/重复引用；不把结构均衡自动解释为cache改善。
- COO固定坐标多重集，改变输入顺序和owner run；E2始终处理原生输入，无序也必须正确。
- scatter固定贡献数，独立改变warp内、跨warp、全局key重复率；E4与E5各自对照。
- SpMM固定稀疏结构，改变N和实际B stride，区分复用增加与访问恶化。
- 每项含适用域两侧、不同规模与多个随机种子；合成数值有限且不放宽共享容差，真实矩阵输入溢出另行标注。

构造行/列置换时保证数学对应关系，并作为**另一个明确标识的输入**交给全部算法；不能在计时外偷偷为候选重排输入。一次只改变欲验证的因素，记录伴随变化。测试生成成本与部署中为加速所需预处理成本不能混同。

### 11.3 整体最佳提升不是充分的泛化证据

第1节的同条件新算法集包含旧算法，所以离线最佳GM增益按定义不小于1；“新增后不下降”本身不证明优化有效。参数先在开发集冻结，每配置先汇总交错重复的稳定统计，再选算法，不能取所有运行中的最小一次值。

每批固定类型四元组/op/layout/N/索引/平台/计时范围，必须同时报告：

1. 开发集、未见家族集各自的旧最佳与新最佳GM/AM；按矩阵等权，补充按结构/问题家族等权，不能混成一个数。
2. 每个独立候选相对旧最佳的GM、胜出率、慢于旧最佳5%/20%的比例及最坏回退；不能只显示被选中的赢家。
3. 从完整候选集中移除某候选后的GM损失，识别真正互补的贡献；贡献相互重叠时不相加。
4. 冻结配置结果与开发集调优结果分开；若未来增加结构选择器，另报其实际选择与离线逐矩阵最优的差距。本轮没有选择器，不把离线最优称为默认API性能。
5. 精度FAIL仍保留有效性能和独立标签；编译/执行错误列为覆盖失败，保留旧算法可用记录，不通过删除困难矩阵提高GM。没有可比有效时间时记缺失及原因，不编造零耗时。

泛化结论先于推荐参数。小于轮间噪声的提升不宣布有效；收益只在一个结构家族出现时明确范围，不能改写成整个mixed库已经改善。

## 12. TLE复盘：能力更强不等于当前实现必然更快

### 12.1 已测效果与尚未测的机制分开

官方将TLE定义为补充表达、布局/内存和硬件控制能力，而不是对任意旧算法的自动加速承诺。[官方架构](https://github.com/flagos-ai/FlagTree/wiki/TLE)和[Raw说明](https://github.com/flagos-ai/FlagTree/wiki/TLE-Raw)本轮重新核查；滚动Wiki不替代0.6/0.7固定源码与实际编译验收。

本库当前五个TLE实现只试了shared暂存/同步和layout。没有在这些算法中实现Raw warp私有循环、pipe流水、warp specialization或加载reorder。因此**尚未充分验证TLE能力**；同时，已经测出的负结果必须接受，不能用“潜力尚未发挥”代替验收。

| 现有实现 | 实际改变 | 已有结果/限制 | 决策 |
|---|---|---|---|
| rowwindow shared | 乘积先写shared再按行读取，两次barrier | 11.30 mixed最终最佳0/120；SpMV缺少SpMM式列间复用 | 作为同步/重组织成本对照，不继续无条件扩大tile |
| flat shared | NNZ分块、shared及按首尾行跨度推进 | 0/120；12.01 wiki FP16宽输出kernel约4.307ms | 空行跨度是算法工作量问题；E1更换定位机制，而不是再加shared |
| vector layout | 保留一program一行，指定布局 | 0/120；没有改变独立warp控制粒度 | 不将失败当D2已验证，保留旧row_vector对照 |
| static layout | 多行布局，但循环仍取组内最长行 | mixed最佳2/120；自身explicit/compiler的30矩阵GM约1.32–1.36 | 布局能有效改变成本；该算法族目前尚未普遍超越纯Triton主力 |
| merge shared | merge事件、shared和atomic | 0/120；wiki有计算体小幅改善但完整调用更慢的case | 拆解新增重组织/同步/调用成本，不只引用kernel改善 |

这五项对应`_spmv_csr_kernels.py`的`abc_rowwindow_smem_kernel`、`abc_flat_smem_kernel`、`abc_vector_layout_kernel`、`abc_static_layout_kernel`、`abc_merge_smem_kernel`；报告别名不能视为新增算法。统计源：[11.30完整报告](../../../test_mixed_data/11.30-newdata/ANALYSIS_REPORT.md)、[12.01成本审查](../../../test_mixed_data/12.01data/analysis/source_cost_review.md)。

neos3 FP16宽输出是机制证据：同R/V/warp下explicit计算体76.960µs，compiler为365.140µs；正式调用252.907µs对453.799µs。但已有bounded完整调用125.205µs，仍约快2.02倍。前两者说明布局生效，后者说明没有打赢已有整体算法。不能从独立profile与正式时间相减精确归因CPU；当前nsys兼容告警也必须保留。

该static计算体为兼容0.7传播问题还多读取2R行指针折叠循环上界，compiler/explicit内部消融共同承担它；与旧static比较时并非只有layout不同。下一轮必须同时给“相同计算体的机制对照”和“纯Triton旧最佳的完整对照”。

### 12.2 下一轮TLE应证明的四个机制

| 机制 | 对应方向 | 成立需要的证据 | 明确可能的代价 |
|---|---|---|---|
| 存储/线程布局更合适 | D1 | 固定数学分工下代码映射变化、kernel及完整run改善 | layout转换、寄存器、尾部/非对齐额外操作 |
| 真正独立warp控制 | D2/D5 | 组内不均实验的改善、无需CTA统一最长循环；正确warp mask/无错误barrier | 每行32lane、循环与shuffle、CTA资源仍共享 |
| 有复用的shared | D4/E5 | 多消费者复用或命中确实覆盖搬运/同步成本 | shared初始化、probe、barrier、驻留资源 |
| 数据搬运/计算重叠 | D3/E3 | 调度/生成指令与同步协议核对，长短循环对照和完整收益 | live range、填充/排空、额外缓冲和同步 |

四种mixed组合中，A/RHS存储为2字节并不意味着所有成本减半：列索引仍4/8字节，累加/atomic/部分和仍FP32，宽输出也为FP32。D1/D4应利用输入存储与临时量生命周期，不能只照搬FP32算法后期待2倍收益；D2/E1等负载均衡机制则可跨dtype受益，但不改变既定计算精度。

当前旧B路径的本库gate允许FlagTree0.5/0.7，旧C仅0.7（`_spmv_csr_config.py::abc_tle_reason`）。第3节官方0.6源码能力不代表本库旧候选已经对0.6开放。每个新方向分别登记0.6/0.7/CUDA/HCU的API审查、工具链、编译和实机状态；0.7 layout通过不能推导Raw可用，CUDA Raw不能冒充HCU实现。

nsys足以继续核查阶段、提交和完整成本。编译产物可补指令与静态资源，独立软件计数版可补search/flush/probe；当前没有硬件计数器时，不声称已确认HBM/L2、warp stall、occupancy或atomic序列化原因，也不因此停止所有研发。

## 13. 十方向持续台账与实际推进规则

### 13.1 十项不能被当轮的两个候选替代

十方向全部保留。2026-12-01实施更新：D1、D2直接版、E1、E2已用表内名称源码接入，尚未编译或实机验证；其余为规划/诊断。D1–D5为有效机制深化，E1–E5为不同成本结构探索；编号保持稳定，不作为公共API名。旧五个TLE算法不是新候选已经验收的证据。

| ID / 原拟议名称 | 泛化目标与主要成本 | 12.01状态与证据 | 下一件可交付工作 | 继续/停止依据 |
|---|---|---|---|---|
| D1 `csr_storage_layout_reduce` | 短/中行mixed的half存储映射与宽临时量 | 独立相邻e=1/2/4版本已源码接入，硬件未验证 | 0.7编译/smoke；固定R/V/e比较compiler/explicit，再改变e | 冻结参数后跨同类矩阵完整收益；若只有额外layout成本则保留负结果 |
| D2 `csr_warp_private_reduce` | 中长主体、局部行组不均，消除共同最长循环 | Raw独立warp直接版源码接入，0.6/0.7 ABI分别适配，硬件未验证 | 编译/smoke及组内不均对照；W2独立长行协作变体 | 高/低组内效率两侧对照；atomic/队列收益须单独计算 |
| D3 `csr_reordered_vector_reduce` | 多轮间接加载依赖，编译调度 | 只有源码能力线索，尚无生成代码/性能证据 | 先配置/编译机制实验，固定K/warp比较reorder与展开 | 无代码变化或完整收益则不注册同义算法；只有形成独立受控实现才接入 |
| D4 `csr_shared_row_panel` | SpMM多个面板重复取A/index | 12.01没有对应SpMM profile，不能沿用CSR SpMV结论 | 补N/stride代表trace和复用成本模型→独立多面板kernel | shared搬运/同步低于节省成本；N小及B访问主导为反例 |
| D5 `csc_warp_private_reduce` | 原生CSC trans/conj中长列及局部不均 | 缺本轮CSC机制数据；不会转CSR补支持 | 列分布/基线trace与D2控制原型并行；独立CSC实现 | 列家族验证；不能由CSR胜出直接宣布CSC有效 |
| E1 `csr_cursor_stream_atomic` | 高不均NNZ流、空行跨度、重复owner搜索 | owner/valid/partial独立状态机源码接入；完整upper-bound与owner复用控制；硬件未验证 | search/flush/atomic独立计数、Q及owner_reuse消融；不按矩阵名路由 | owner稳定与不稳定两侧；atomic/清零计入完整run |
| E2 `coo_owner_stream_atomic` | COO连续owner跨轮稳定，减少固定scan | 原生COO状态机、顺序保持、工作计数与regular profiler已接入；硬件未验证 | 无序/尾部smoke；Q与change/chunk对照；核对预测和实测flush | 任一lane变化可能触发整warp flush，稳定率不足则不推荐 |
| E3 `csr_longrow_pipeline_reduce` | 足够长循环中可隐藏的连续加载等待 | nsys不能确认load stall，未实现async | 同步双缓冲成本控制→版本合法async原型→长行/短行两侧 | 生成代码、正确等待/释放、完整run同时成立；不强加给短循环 |
| E4 `csr_transpose_peer_atomic` | CSR trans/conj及CSC non的warp内重复key | 目前只有旧scatter成绩，没有本地peer证据 | 实际映射重复率诊断→唯一leader的任意peer归约原型 | 减少atomic覆盖vote/shuffle成本；全局热点但局部无重复是反例 |
| E5 `csr_transpose_localhash_atomic` | 跨warp复用、CTA内热点聚合 | 高风险，未证实跨warp收益 | 有界表/probe模型、初始化/flush正确性→满足门槛后独立原型 | 命中率、probe/fallback与资源成本；无共享复用则明确暂缓而不消失 |

D2的`csr_warp_private_cooperative_reduce`是D2协作变体，不是第11个方向：直接版没有长行队列，协作版保留原consumer/finish并新增每长行一次整数atomic。直接版先证明独立warp控制，协作版再证明长尾处理的净收益；不在分析中把两个成本模型混成一个实现。

### 13.2 分工推进，避免十项串行等待或无差别注册

| 工作组 | 首轮实际工作 | 同步产出 | 后续接入 |
|---|---|---|---|
| 已有效方向深化 | D1布局独立实现、D2控制原型；D3低成本编译调度试验 | kernel/完整run、同类有利/不利样本、Raw版本能力 | D5原生列迁移；D4先补SpMM证据再实现 |
| 不均衡与散射探索 | E1/E2共用数学状态契约但分别原生实现；E4局部重复诊断 | owner/flush或peer成本，空行/无序/热点边界 | E3同步/异步控制、E5在跨warp复用成立后推进 |
| 共同验证与调用成本 | 新家族manifest、冻结配置、运行子阶段标记、vendor重复审计 | 同条件完整GM、编译资源、反馈台账 | 诊断证明后减少本次调用分配/提交成本，不增加缓存或偷移测时 |

这不是要求先做完D1/D2才能开始其他项：环境/机制原型、结构诊断和理论成本可以并行。每项先完成最小可证伪实验，再决定是否值得正式注册；停止有记录的无收益原型也是交付，不能为凑十个名字批量加入未经验证算法。

本次W0/W1已同时包含**直接计算候选、长尾不同分工候选、跨格式诊断**。新增四算法、profile-sync/profile-artifacts及扩展locality；其余六方向没有静默删除。实施细节及工具链限制见[执行计划第9节](MIXED_PORTFOLIO_EXECUTION_PLAN_20261201.md#9-本轮源码交付记录与剩余门槛)。

### 13.3 每批数据必须更新的记录

每个ID固定维护以下字段：`假设 / 结构适用域 / 原算法对照 / 配置与源码版本 / 0.6和0.7及后端状态 / 正确性状态 / 实测路径 / 证实或否定的部分 / 新旧最佳贡献 / 泛化状态 / 下一实验 / 停止或重启条件`。

状态只能明确写为：规划、机制原型、源码接入、硬件正确性通过、开发集收益、盲测收益、无收益保留、因具体能力缺失暂缓。阶段分开记录，例如源码接入但编译失败不能写成“已支持”。暂缓项写明解除条件；重新启动必须引用原负结果并说明改变了哪个机制，避免再包装为新方向。

后续每批分析在对应日期目录落盘，并回写**本表十行的状态/下一步**；没有新数据也写“未推进及原因”，不能只更新当轮赢家。每个方向进入实现前关联原benchmark、六算子适用accuracy marker、配置/路由策略与runner透传；不建立第二套测试入口。最终仍保留旧算法、默认路由、同格式cuSPARSE/hipSPARSE、原数值规则、FAIL有效性能、完整run与分段诊断分离。

本轮记录更新：十方向均保留；D1/D2直接版/E1/E2源码接入，编译、正确性与性能均待计算节点。D3仍缺生成代码证据；D4已有面板逻辑模型但缺SpMM trace；D5已有自然列组模型但未迁移kernel；E3未实现异步；E4的真实physical peer映射未完成；E5仍缺跨warp命中证据。后续并行推进D2协作/D5及D4/E4诊断，未推进项保留具体原因，不宣称泛化收益。
