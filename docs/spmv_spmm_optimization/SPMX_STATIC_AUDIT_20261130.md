# SpMV / SpMM 静态审查与修复记录（2026-11-30）

## 范围与限制

目标库 `FlagSparse-main`，分支 `zyq_sparse`，HEAD `40cca4bf3a923397a2cd43523b22ea6368a8d2ce`。
保留开始本轮时已有的 classified 分支变量修复、测试与文档修改。本记录描述其后的扩展审查。

本轮重点沿 CSR/COO/CSC 六个算子的注册入口、prepare/run、实际 kernel、类型转换、输出及索引回退检查。对包含 SpMV/SpMM/mixed 的模块，以及根目录对应 benchmark 脚本进行语法和可解析调用检查；BSR/BELL/SELL 纳入基础名称、slots 和调用参数扫描，未声称逐条完成这些格式的 GPU 路径证明。

当前环境不执行项目功能导入、算子、pytest、离线编译或性能测试。静态检查无法证明 Triton/TLE 实际 lowering 成功，也不能替代 CUDA/ROCm 数值与性能回归。

## 确认的问题及最小修复

| 路径 | 触发输入 | 原问题与影响 | 修复位置与方式 |
|---|---|---|---|
| SpMV COO 注册的 `coo_rowrun/coo_atomic` | 非连续的实数 `x`，例如 `storage[::3]` | 校验允许该输入，但旧 kernel 只使用 `X[col]`，没有 stride 参数，会读取间隔中的值 | `spmv_coo.py::flagsparse_spmv_coo_run` 在原 process 阶段为旧算法连续化已解析的 vector；新算法继续读取实际 stride |
| CSC 新注册算法共用路径，SpMV 与 SpMM | 带 lazy negative 标志的 A 或 RHS | 只对部分新算法调用 `resolve_neg`；其余 Triton 路径直接读取底层未取负的数值 | `spmv_csc.py::_run_csc_registered` 在原 process 阶段统一解析 conj/negative view；普通张量无额外副本 |
| CSR SpMM 旧注册算法 | 普通精度的 lazy conjugate/negative 稀疏值 | 原来只有半精度会生成计算副本；普通精度直接传原始指针，会读错负号，或在复数 real view 转换时失败 | `spmm_csr.py::flagsparse_spmm_csr_run` 仅当旧路径需要解析 view 或半精度转换时建立执行副本，保留 prepared 和输入 |
| CSC SpMM base 注册路径 | 同上 | 半精度以外的稀疏值没有统一解析 lazy view，行为依赖其内部计算分支 | `spmm_csc.py::flagsparse_spmm_csc_run` 在现有转换阶段处理，转换方式元数据同步 |

“lazy view”是 PyTorch 只在张量元数据里记录负号/共轭、尚未改写底层数值的视图。例如 `a.conj()` 对复数通常生成此类视图。Triton 接收原始地址，不会自动应用这些 PyTorch 标志，所以应当在传指针前兑现该数学操作。

上述修改是输入语义修复，不是新算法或性能调优。没有新增 catch、静默回退、算法替换、缓存、重试或平台名单；没有修改旧 JIT 签名。连续普通输入不会因这些改动被强制额外复制。半精度仍采用既有计算精度，未改共享容差。

## 静态检查所得结论

| 检查 | 结果及边界 |
|---|---|
| 39 个相关模块/benchmark 文件的 AST 与符号表初筛 | 解析成功；解析 `_common.__all__` 后，SpMV/SpMM/mixed 模块未发现未声明的全局名称 |
| 声明 `__slots__` 的类 | 类内 `self` 属性写集合没有超出 slots；既有 prepared 路由字段契约检查保留。非类内任意别名写入不由该扫描自动证明 |
| 可解析的本模块/同包函数调用 | 未发现显式多余关键字、过多位置参数或缺少必需参数。动态 `**kwargs`、运行时函数选择仍依靠逐项源码检查与实机验证 |
| 七个 A/B/C 内核 | 保留上一轮四处跨分支形状冲突修复；未新增计算体修改。TLE 布局和共享内存实际编译仍待验证 |
| COO/CSC 共用内核 | 核对真实 RHS/out stride、complex 分量寻址和半精度工作缓冲；本轮修改集中在指针输入前的处理边界 |
| CSR SpMM split/atomic 路径 | 核对 FP32 半精度部分和、输出目标及最终转换；本轮未修改其分工、归约和默认配置 |
| 计时与 baseline | 所需物化留在原 run 及对应 process 阶段；完整计时公式、诊断分离、厂商接口及 FAIL 性能保留规则不变 |

这里的“未发现”只说明当前静态审查未确认错误，不代表所有算法、平台或 dtype 已通过实机运行。

## 回归测试交付

沿用现有四个 accuracy 文件及原 marker/runner，不新增 Python 文件：

| 原文件 | 新用例 | 覆盖内容 |
|---|---|---|
| `test_spmv_coo_accuracy.py` | `registered_strided_rhs` | rowrun、atomic 与原生 stream 对照；FP16/BF16/FP32/FP64；三种 op；RHS 间隔写入不同值，防止均匀向量掩盖错误；strided out、高层与 run 一致 |
| `test_spmv_csc_accuracy.py` | `registered_lazy_inputs` | scatter、subgroup、vector、split；A 负号、RHS 负号、A 共轭独立测试，避免两个符号错误相互抵消 |
| `test_spmm_csc_accuracy.py` | `registered_lazy_inputs` | base 及新 scatter/panel/kparallel/split；额外经过 `op_b=conj`，检测两侧操作是否各应用一次 |
| `test_spmm_csr_accuracy.py` | `registered_lazy_sparse_values` | base 与 alg2 通过旧注册转换边界；三种 op，半精度宽输出和普通复数；不改变源张量内容和 view 标志 |

CSC/CSR 新用例包含 FP16/BF16/FP32/complex64，使用 CPU FP64/complex128 构建数学参考，再转换到请求输出类型并调用原共享容差。所有用例保留编译/执行故障为 FAIL，只允许既有明确后端能力异常进入 SKIP。JSON 使用原 `record_property` 记录算法、输入/输出类型及操作。

测试代码已接入但未执行。建议先通过这些定向用例和七个 A/B/C smoke，再运行原六算子 quick/normal；不得将 AST 通过写成 GPU 准确性通过。

## 静态验收

当前工作区全部 12 个修改的 Python 文件通过 AST 解析（包括上一轮 4 个文件）；`git diff --check` 通过。新增/修改测试函数名未重复。未运行任何 pytest 或 GPU 编译；未暂存、未提交。当前源码交付与计算节点验收分别记录。

## static_fix_172200 返回后的修复与二次审查

本节对应基线 `167e246a64e08791e1e9d6e8be0f42f30e1a44c3`、分支 `zyq_sparse`。
上文是前次源码检查记录，不能作为本批硬件验收结论。返回的 smoke 共 246 项通过、3 项失败，853 项因 `-x` 未执行；三项失败均不是数值容差失败。

| 实机证据 | 修复 | 验证边界 |
|---|---|---|
| B rowwindow FP32 输入：`_abc_allocate` 的 FP64 与 FP32 buffered tensor 返回类型冲突 | 用显式 `if/else` 互斥 constexpr 分支分配共享内存，保持 FP32 输入按 FP64 计算；共享该 helper 的 flat/SMEM merge 同步受益 | 源码分支检查完成，FP64 和复数实机编译待复测 |
| C vector FP16：`ConvertTritonToTritonGPU` 触发 `SliceEncodingAttr` 的 parent rank >= 2 断言 | vector 保持每 program 一行，逻辑张量改为 `[1,K]`；BlockEncoding 同为二维，沿轴 1 归约，输出为 `[1]`，不再产生显式一维布局到标量归约 | 是依据本次 IR 设计的修复，不能在未编译前宣称当前 FlagTree 已通过 |
| CSR SpMM base 的 complex64/conjugate view/trans：重排时 `view_as_real` 报错 | `_gather_values` 在复数存储视图之前解析 conj/negative 标志；物化发生在调用者原本的重排阶段，早于旧 legacy 输入转换 | 保留输入、默认路由、格式及计时边界，GPU 用例待复测 |
| 二次复查发现同类遗漏：`_index_add_values` 的只读 complex source 也直接转 real view | 仅解析 source，不复制可写 acc，保持返回对象和原地累加身份 | 新增连续/非连续、复数两种精度、重复目的索引的辅助函数回归，尚未执行 |

C vector 的 compiler 对照也使用 `[1,K]` 计算体，避免对照同时改变布局和逻辑形状。配置字段、每 program 行数、K、warp 数、数值策略均不变；实现版本升为 2。三个共享内存算法也升为版本 2，classified 保留已有版本 2；aligned/static 的实现版本不变。比较历史 C vector 数据时必须区分实现版本。

### 二次审查覆盖与结果

| 审查项 | 实际检查内容 | 结论与保留限制 |
|---|---|---|
| JIT 多返回函数 | 检索 SpMV/SpMM/shared 模块中所有有多个 return 的 JIT helper；核对形状和计算类型 | 分配 helper 的不同 buffered dtype 必须隔离；其余乘积 helper 返回相同形状、相同累加精度的二元组，未进行无意义改写 |
| 显式布局 | vector 的 `[1,K]` 与二维 layout、轴 1 reduce、`[1]` out owner 对齐；static 原二维路径单独保留 | 去掉已观察到的一维父布局触发形式；不能由 AST 推断编译器所有 pass 正确 |
| 动态分支与同步 | classified 的 scalar/strip/record 命名分离；flat/merge 的动态条件为 CTA 统一标量；SMEM 写入后、复用前 barrier 保留 | 不改变旧分工、浮点精度、atomic 策略；实际竞争和编译行为仍需硬件验证 |
| 视图与阶段 | 从 CSR SpMM run 追踪到转置、gather、real view；检查共用 gather 和 scatter-source 边界 | 修复在故障发生之前，而不是在之后补转换；不预转换测试输入来绕过算子 |
| 输出和索引 | vector 输出行张量与归约结果同形状，沿原 YS 写回；索引与地址保持 int64；空行归约初值为零 | 不引入 reshape 输出副本，不扩大索引支持声明 |
| 调用链及范围 | JIT 签名、原 launch 参数、prepared/thread_layout 传递及同算法 fallback；diff 对照基线 | 未改公开签名、默认配置、默认路由、baseline、runner 或计时公式 |

### 回归覆盖更新

- 原 `test_spmv_csr_accuracy.py`：把 C vector/static 的 compiler 对照配置移入 quick（normal 继续包含），原显式配置和七个算法保留。
- 原 `test_spmm_csr_accuracy.py`：lazy sparse 用例补 FP64/complex128 和同时存在 negative/conjugate 标志；继续覆盖 non/trans/conj、strided out、输入不变。
- 原 `test_spmv_csr_transpose_complex_gather.py`：增加 helper 层的复数 gather/index_add 视图回归，覆盖连续/非连续、重复索引及 acc 身份；不新增测试入口。
- 原 `test_spmv_csr_policy.py`：补共享内存返回分支、host layout 与 kernel reduction rank 的源码契约，更新版本断言。源码契约测试不能替代 GPU 编译测试。

二次静态检查：37 个相关源码/accuracy/policy 文件完成 AST 和符号表解析；修改文件无重复顶层测试名，JIT 签名未改变，`git diff --check` 通过。未执行测试函数、功能导入、pytest、Triton 编译或算子；未暂存、未提交。没有新增异常捕获、重试、静默 fallback、容差放宽或编译失败后自动切换布局。

下一次必须先独立复测三个失败路径，再按候选分别运行 smoke，避免首个候选失败阻断其他候选。源码修复完成、编译通过、数值正确是三个不同状态。本次只完成第一个状态及静态复查。

## smoke_repair_185328：C 层布局传播遗漏的后续修复

本轮基线为 `594c71b4605a797903b474efe439e01b7b676c0c`。返回数据中，regular/mixed 的 aligned、classified（含禁用快速路径）、B rowwindow/flat、C SMEM merge（含禁用快速路径）各 36 项通过。C vector/static 及触发 vector 的 contracts 仍有编译错误，没有证据将其归为精度失败。同日 CSR SpMM 的 lazy-view 修复已有 72 项 regular 用例通过。

上一节对 C vector 的修复仅解决归约秩，遗漏了完整的编码传播。依据 FlagTree 0.7 固定源码 `47970467c4d75a9cfffb84426383c7e7a9f2557a` 的 `propagateTleEncodingHints`、StoreOp 转换及 ReduceOp 编码推断，补充以下内容：

| 确认点 | 修复及边界 |
|---|---|
| vector 的 store 指针/值/mask 编码不同 | 专用 `_abc_layout_store` 对三者显式指定相同 row-slice；复数两分量及最终 dtype 转换、真实 stride 保留。旧共享 store 不改 |
| static R=V 时 arange/cast 被 CSE 合并后收到两种硬编码 | 在 cast/expand 之前分别 set_layout，保留 row/lane 两条转换边界 |
| static 一维显式 max→标量还可能产生不合法 slice | 用标量行指针读取与标量折叠构建准确上界；compiler/explicit 均使用该方式，源码额外 2R 次标量指针加载模型写入元数据，收益待测 |
| 布局元数据 | prepared 保存不可变 parent/row-slice/lane-slice 三元组；vector/static 检查 `SlicedEncoding` API；不扩大 B 层依赖 |
| 实现版本 | vector 升为 3，static 升为 2；其余算法版本、默认参数和路由不变 |

新增原 accuracy 用例覆盖等长/不等长轴、compiler/explicit、四 regular/四 mixed 组合及 strided out；继续使用原 marker、共享容差和 JSON。编译失败不跳过或回退。复测将 compiler 与 explicit 独立运行，避免 `-x` 令对照未执行。

本轮再次检查 63 个相关文件的 AST/符号表，原 JIT 签名未改；仅 C vector/static 计算体及相关布局/元数据修改，未改 baseline、runner 或计时口径。详细日志统计、官方源码链接与成本说明存于工作区 `test_mixed_data/11.30data/smoke_repair_185328/REPAIR_REVIEW.md`。本地未执行算子、pytest、功能导入或离线编译，未暂存提交；新修复仍待计算节点验证。
