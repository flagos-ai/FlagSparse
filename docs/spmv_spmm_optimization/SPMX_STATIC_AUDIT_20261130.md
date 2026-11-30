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
