# AlphaSparse CSR SpMV：12入口静态复核与修复

日期：2026-12-10。目标 `FlagSparse-main/zyq_sparse`，基线 HEAD `9a4cf9f`；原算法对照为工作区 AlphaSparse HEAD `3f1d1a0`。保留用户已有修改，不暂存、不提交。本次只审查源码、Python AST和diff；未运行pytest、算子、GPU编译、离线编译或性能测试。

结论：12个名称具有实际计算分工，但上一版确实有机制偏差，不能把“注册完成”当作“忠实保留原算法”。本轮修正line的跨轮累加、adaptive单行分支、bucket整行CTA、coalesced写回和native transpose复用，并隔离新旧Raw编译源。修复后的实现仍包含下表明确列出的适配，不声称逐指令复刻。

## 一、逐入口核对

原始CUDA/HIP源码位于兄弟仓库 `alphasparse/{cuda,hip}/kernel/level2/alphasparse_spmv_csr_*.h`，具体模板及辅助函数见[完整原算法审计](ALPHASPARSE_SPMV_FULL_TLE_MIGRATION_REVIEW_20261209.md)。

| 公开入口 | 原始分工 / 本次保留内容 | 明确的适配或限制 | 复核结论 |
|---|---|---|---|
| `csr_alpha_scalar_raw` | scalar：每线程一行，1/2/4/8条展开累加链 | 原输入类型扩展到半精度/复数；精度遵循本库规则 | 有独立scalar计算体；尾元素逐项mask |
| `csr_alpha_vector_raw` | vector：子组拥有整行，连续加载，对齐首块mask，shuffle归约 | lane宽度按目标warp/wave能力限制；原文件名含ldsreduce不等于必须LDS | 每行唯一写回，空行零；无atomic |
| `csr_alpha_partition_raw` | row_partition：按NNZ切完整行区间，warp区间内用子组计算 | 区间端点融合upper-bound定位，未保留原外置端点数组 | 重复行指针允许零行区间；相邻分区覆盖且互斥 |
| `csr_owner_selective_raw_atomic` | row_partition_ginkgo：owner/end保留，预测搜索，段首保留或atomic，warp独立循环 | 每worker固定Q，未复刻硬编码SM/grid倍率 | 并非旧全flush内核别名；段首归约与选择性保留有独立实现 |
| `csr_owner_selective_tle_atomic` | 同一owner状态数学语义，[worker,lane]显式layout | program级有界搜索/scan，不能等价宣称warp独立动态控制 | 独立TLE kernel；不是Raw接口包装 |
| `csr_alpha_merge_atomic_raw` | merge_ginkgo：M+NNZ事件分工，CTA暂存原始A/index/ptr，线程顺序消费 | bounded shared 1024事件，计算精度扩展 | 中途完整段atomic，最后warp段归并；不等同NNZ-only切块 |
| `csr_alpha_merge_boundary_raw` | merge：完整行直写，线程边界先CTA归并，再全局fixup | 每CTA最多2记录；fixup按行定位+256lane循环，非多kernel分层压紧 | 无浮点atomic；跨批部分和不窄化 |
| `csr_alpha_line_raw` | line-enhance：连续producer共享乘积，resident consumer跨轮私有累加，最后写回 | R×lane不得超过CTA线程数；coalesced使用CTA共享压紧 | **修正**逐轮输出读写；direct/vector/coalesced均保留 |
| `csr_alpha_flat_raw` | flat/ACC：固定NNZ tile，producer→shared→按行片段consumer→atomic | 空行很多时仍需遍历owner范围；未隐式替换成更快算法 | **修正**coalesced为CTA-wide；barrier不进入warp私有循环 |
| `csr_alpha_adaptive_raw` | adaptive：多行stream、单行CTA vector、长行多CTA片段 | 固定行窗口内容量打包；消费子组宽度有界；不用原跨CTA自旋 | **补齐**单行直接vector；每次run生成长段描述符 |
| `csr_alpha_bucket_raw` | adaptive2/3：GPU分short/mid/long；scalar/vector/整行CTA | 修复原错误长队列/禁用long分支；不复刻原多stream与错误shared容量 | **修正**长行每行1任务、CTA内循环，无浮点atomic |
| `csr_alpha_transpose_raw` | 旧DCU trans：原始CSR线程按源行复用x，向输出列scatter | 默认lane=1，可显式更宽；修复原矩形初始化长度 | **修正**x移到NNZ循环外；不重建CSR；conj只作用于A |

adaptive2和adaptive3不再注册同义名称：其正确执行分工一致，原缺失/错误分支不能当成不同算法保留。HIP ACC与flat reducer变体同理。

## 二、确认问题与修复

| 问题 | 后果 | 修复及回归位置 |
|---|---|---|
| line每个producer轮次读写输出并要求初始化 | 不符合原private跨轮累加；额外输出流量 | 新`alpha_line`保留累加器，最后store；`alpha_csr_shared_lifecycle` |
| coalesced仅warp内换lane | 未保留原CTA-wide连续输出机制 | shared压紧所有CTA leader；flat使用独立output切片，不能覆盖仍被其他行条带读取的products |
| adaptive单行仍走共享乘积stream | 单行CTA vector分工缺失 | `alpha_row_segment`直接读A/x；两端barrier保护下一row-block复用arena |
| bucket长行被按segment拆成多CTA并atomic | 与adaptive混同，改变adaptive2关键分工 | GPU每条长行只生成1描述符；内部mode29整行归约后store；mode28保留adaptive跨CTA分段 |
| native transpose逐NNZ重复读取源行x | 未保留原线程行复用 | 循环前加载x实虚分量；默认lane1，宽子组作为显式变体 |
| 新helper和旧mode共处一个Raw编译单元 | 新shared arena可能污染旧路径资源/编译成本，不能依赖后期DCE消除 | 绑定前选择`FLAGSPARSE_ALPHA_RAW`，新旧执行体预处理互斥；旧JIT签名不变 |
| 源文件相同但编译宏不同 | 仅按磁盘文件hash可能混用Raw缓存 | 实际code、工具链、宏选择共同参与cache_key；同步全局Raw依赖hash协议 |
| benchmark对新入口的内部NotImplementedError记SKIP | 编译/实现错误会被伪装成能力缺失 | 新Alpha内部异常ERROR+traceback；仅BackendCapabilityUnavailable允许SKIP |

仅修改本轮新增计算体及必要的Raw绑定，不替换旧算法计算体、默认路由或默认算法配置。新增实现版本为2。

## 三、Raw接口、同步和边界正确性

### Raw绑定

CUDA 0.6使用原单extern自动识别入口；CUDA 0.7使用`extern_func_name`；reviewed HCU使用自身dialect、DTK工具链和wave64源码，不用CUDA的32-bit ballot。唯一导出`flagsparse_w1_spmv`的参数顺序保持不变。

`_AlphaRawSource`提供`read_text`、`str`及文件系统路径协议，在Raw构造器读取源码前加入宏。不会事后修改构造器的不可变`code`，不会修改CLANG环境变量，不写临时编译源码，不新增缓存池。旧入口仍传原Path，不定义Alpha宏。

核对依据：[FlagTree CUDA 0.6 runtime](https://github.com/flagos-ai/FlagTree/blob/0.6.0%2Btriton3.6/python/triton/experimental/tle/raw/cuda/runtime.py)、[CUDA 0.7 runtime快照](https://github.com/flagos-ai/FlagTree/blob/47970467c4d75a9cfffb84426383c7e7a9f2557a/python/triton/experimental/tle/raw/cuda/runtime.py)、[Raw缓存协议](https://github.com/flagos-ai/FlagTree/blob/47970467c4d75a9cfffb84426383c7e7a9f2557a/python/triton/experimental/tle/raw/cache_key.py)、[HCU runtime快照](https://github.com/flagos-ai/FlagTree/blob/29928cf65d305321b4d8b8d8783c55037d0d680e/python/triton/experimental/tle/raw/hcu/runtime.py)。这些是源码接口核对，不代表用户容器编译通过。

### 同步不变量

- line：加载shared→CTA barrier→消费→CTA barrier→下一producer轮。最终CTA压紧在所有消费结束后复用products区。
- flat：所有线程执行相同row-strip循环，coalesced barrier位于该一致循环中。products和压紧输出不重叠。
- adaptive：row-block选择由同一行指针决定，CTA一致；单行vector写warp sum后同步，thread0消费之后再次同步，才允许下一row-block覆盖arena。
- merge：原shared输入全部消费后同步，再复用arena归并线程边界；scan每轮先读入私有值、barrier、写回、barrier。没有跨CTA自旋或隐含全局barrier。
- Raw选择性状态流只在warp一致的分支中执行全warp shuffle/vote，padding lane参与collective但不贡献数值。HCU使用64lane范围。

### 边界归并不变量

事件位置使用int64，row-start事件坐标为`P[r]+r`。行的结束事件完全落在一个线程区间时直接写；跨线程片段归并到CTA；跨CTA行只进入首尾记录。首尾同row时第二记录为零，owners整体非递减；填充记录owner=M，不产生有效输出。先初始化计算缓冲，再依次提交各批merge/fixup；同一行跨批保持计算精度。

固定shared arena为32784字节：merge最大原始complex128值16KiB、int64列8KiB、1026个int64行指针；边界scan及flat输出切片也在该上限内。没有证据宣称所有模式的最终机器码均消除了不需要的arena，实际shared/register占用仍需计算节点编译结果确认。此次只保证旧Raw源码在预处理阶段不包含Alpha arena。

## 四、mixed宽输出和运行边界

| 路径 | 中间结果 | 最终输出 |
|---|---|---|
| scalar/vector/partition/line/bucket | 私有/共享计算精度累加 | 一次store到目标类型；FP32宽输出无半精度中间缓冲 |
| selective/merge-atomic/flat/adaptive/native transpose | 计算精度atomic目标 | 目标本身恰为计算类型时直接用out，否则最终copy/cast |
| merge-boundary | 计算精度部分和、CTA归并、跨批目标 | 全部批次完成后才允许窄化 |

半精度计算FP32；FP32输入计算FP64；complex64/128按FP32/FP64分量。索引回退保留算法、Raw handle/layout、配置、原op和out身份。native transpose直接用原矩阵；其余trans/conj沿用每run重建CSR，再使用该执行矩阵。

新增`long_task_kind/count`基于已经分配的描述符形状，不新增GPU计数读取。继续`ms=process_cpu_ms+gpu_ms`，完整采样与诊断分开；GPU分类/前缀/描述符为process，初始化/乘加/归并/最终转换为compute。必要等待在完整run范围内，不冒充CPU算法工作。精度FAIL不删除有效性能记录。

## 五、防复发覆盖和验收状态

- 原`test_spmv_csr_accuracy.py`：12入口×合法op×regular四类型/mixed四组合；增加`alpha_csr_shared_lifecycle`及`alpha_csr_wide_fallback`。宽输出样本含可被半精度舍入吞掉的尾贡献。
- shared生命周期用例专门覆盖多轮line、跨warp压紧、flat跨1025空行、adaptive多行/单行/长段交替及bucket整行长任务。
- 原CI策略测试：Raw输入源码协议、旧/新宏隔离、cache identity、lane默认值、非法resident窗口、mode28/29区别、内部编译错误不SKIP；HCU绑定增加相同契约。
- 现有边界merge强制最小workspace并检查多批，正负/复数与未排序/重复坐标由原全族native用例覆盖。

静态检查只证明源码语法、契约和所列不变量经过审查，不能证明编译器lowering、shared链接或机器码资源分配。计算节点按原`alpha_csr` smoke→normal→完整性能顺序验收；任何编译/执行错误必须FAIL，能力缺失单独SKIP。旧Raw及旧最佳算法同批保留。最终收益仍由同输入、同精度、同运行边界的实测决定。

本次实际完成的静态检查：9个修改Python文件AST通过；原66个JIT计算体AST与HEAD一致，既有宿主绑定函数仅`prepare_w1_raw`有本轮必要增量；CUDA/HCU旧helper和extern ABI一致；关闭Alpha宏后的旧dispatch除空行外一致且不含Alpha arena；两平台Alpha数学计算体在替换平台helper前缀后相同；Raw词法括号及预处理条件配对通过；测试函数无重复名称；本台账和审查文档本地链接存在；`git diff --check`通过，暂存区为空。Raw词法检查不是C++编译检查。
