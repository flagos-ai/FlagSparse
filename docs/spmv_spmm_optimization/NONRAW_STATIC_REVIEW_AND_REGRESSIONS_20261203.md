# 非 Raw 算子二次审查与防复发记录（2026-12-03）

## 状态与范围

目标为 `FlagSparse-main/zyq_sparse`，HEAD `cd8660b2fd1b2704b66d449129e83435947954e4`，含此前未提交的修改。本次不是重新实现算法，而是对新调用链交叉复核并修复确定问题。

范围：`csr_owner_state_stream_atomic`、`coo_owner_state_stream_atomic`、`csr_rowboundary_stream_reduce`、`csr_shared_multipanel`，以及它们依赖的注册、配置、prepare/run、类型与索引回退、输出、诊断、原 benchmark、pytest 和 runner。

**结论：下面列出的确定问题已在源码修复，并补原测试；当前没有遗留的已确认阻断问题。静态审查通过不等于 GPU 编译或准确性通过。** 本地没有执行功能导入、pytest、Triton 编译或算子，也没有暂存或提交。

前一轮对输出边界和 benchmark 参数的检查不够完整。尤其是“形状、dtype 和 stride 合法”不足以证明张量可直接按指针写入；解析器接受一个参数，也不足以证明该参数实际改变执行。不能把这些遗漏归咎于 FlagTree。

## 本轮确认的问题与修复

| 编号 | 触发条件与具体影响 | 修复 | 原文件中的回归 |
|---|---|---|---|
| NR-01 | COO owner-state 的 out 带 lazy conjugate 标记时，`view_as_real` 会拒绝；lazy negative 标记下，直接 atomic 到物理存储会使返回逻辑值符号错误 | 仅普通物理 out 可作直接 atomic 目标；特殊视图用计算精度缓冲，在原 compute 阶段经 `out.copy_` 写回，保留对象身份；普通 strided out 不增加复制 | `test_spmv_coo_nonraw_owner_lazy_output`：实数负号、复数共轭、全部 op；同时检查 lazy RHS、padding、输入和 out 身份 |
| NR-02 | SpMM multipanel 的上述 out 视图问题；全局输出指针不会自动兑现 PyTorch 共轭/负号元数据 | 仅该新算法使用临时输出与 compute 阶段逻辑写回；记录实际计算 stride、临时空间、输出缓冲及复制方式；旧计算路径不变 | `test_spmm_csr_nonraw_multipanel_lazy_out`：shared/register、三 op、complex conj/neg+conj、real neg、half 宽输出 |
| NR-03 | regular SpMM CLI 接受 `--indptr-dtypes`，但执行中将指针类型固定为列索引类型；显式混合索引请求被忽略，best 汇总也缺少指针类型轴 | 显式指针列表形成索引×指针组合并传到实际 `.to(...)`；默认未指定时保持原同类型配对；CSV、诊断、终端与 best 记录独立指针类型 | `test_spmm_regular_pointer_types_reach_case_and_preserve_legacy_defaults`；best 测试隔离指针类型 |
| NR-04 | regular SpMM 只有两项算法将编译/执行异常标为 FAIL，其他名称可能被统一记成 SKIP，掩盖代码错误 | 只有明确 `SpmmCsrAlgorithmUnavailable` 或 `BackendCapabilityUnavailable` 允许 SKIP；其他异常 FAIL 并输出 traceback，不依据算法名称改变错误类别 | `test_spmm_regular_execution_errors_are_not_algorithm_name_based_skips` |

NR-04 不过滤纯数值准确性 FAIL 的有效速度。CSV仍保留记录；best 继续保留数值 FAIL，但排除明确执行异常、非有限/非正耗时，防止一次 wall run 失败的条件进入可用排名。完整时间公式及 baseline 调用没有改动。

CSR SpMV 的 public run 本来就明确拒绝 lazy conjugate/negative out；继续保留该契约，不为“统一”改成另一行为。本次补充拒绝及未写坏输出的回归。COO与SpMM保留其已有可写逻辑视图语义，不能把有意支持与明确拒绝混为一谈。

## 历史问题必须如何防复发

| 历史类别 | 原因及历史证据 | 后续每次审查必须做的检查 | 本轮落实 |
|---|---|---|---|
| 动态控制流 SSA 冲突 | 分支中同一名字被赋予 scalar 与 block tensor，或循环回边类型改变 | 列出跨分支/循环状态的形状、dtype、layout；每个回边一致；必要时使用不同变量名 | CSR/COO owner 固定 `[T]` owner/valid/ACC；boundary 固定 `[R]` ACC；检查 reset 与 helper 返回类型 |
| constexpr helper 返回类型冲突 | FP64 与 FP32 shared buffer 返回在编译时未隔离，见 [11.30审查](SPMX_STATIC_AUDIT_20261130.md) | 明确互斥 constexpr 分支，逐 dtype 查 helper 返回；不能仅凭 Python AST 无误作判断 | 新 helper 的实虚部使用显式 ACC；FP32 CSR仍按FP64计算，并保留抵消回归 |
| 显式布局到 rank-zero 的非法 slice | 11.30 vector/static 实机编译错误 | 跟踪每次 expand/reduce 的轴与父 rank；标量控制不要继承无效一维 slice | multipanel 最长行控制使用同样计入 shared/register 的标量折叠，未使用显式一维 max→标量 |
| store 编码不一致、等长轴 CSE 合流 | 11.30后续 smoke 揭示指针/值/mask 编码及硬提示传播错误 | arange 后、cast/expand 前固定合法 slice；store 三操作数使用同一父编码；检查相等/不等轴长度 | multipanel 的 r/p/k 展开分别为1→2、0→2、0→1；slice逆向构造；共享和最终输出的操作数统一编码 |
| 把 PyTorch 逻辑视图当物理数值 | 只读 conj/neg 未 resolve；可写 out 被 reshape/resolve 成副本或错误直写 | 输入和输出分别审查；输入物化仍计时；输出要么明确拒绝，要么计算后逻辑 copy；断言对象身份和间隔元素 | NR-01/02修复；CSR拒绝回归；新路径不 flatten 可写complex strided out |
| 只补注册/参数，没接执行 | 之前prepared字段/回退遗漏；本次指针CLI被忽略 | 逐项检查查询→配置→prepare→run→fallback→kernel→返回；CLI→case→转换→CSV | NR-03补齐；同算法fallback保留类型、op、配置及out；参数冲突仍报错 |
| 把代码故障当能力缺失 | 宽泛 except 转 SKIP 掩盖编译错误 | 明确能力异常与编译/配置/执行异常分离；不加换算法重试；stderr保留traceback | NR-04及现有nonraw accuracy窄异常处理；性能有效性与数值PASS/FAIL分开 |

上述为实际故障类别与检查规则，不保证未来编译器不会出现新的 lowering 问题。测试条目已写入原 accuracy/CI 文件，但本次没有执行。

## 四个实现的逐项复核

| 路径 | 核对的不变量 | 边界与代价 |
|---|---|---|
| CSR owner state | 旧 owner/valid 在替换前 flush；同一 lane 仅在新位置仍属于旧行时复用；尾部 valid 变化触发刷新；mask 后无负 owner 地址 | 无全局计划；atomic使用真实ACC，FP32输入是FP64；无NNZ返回零；搜索与诊断不混进正式kernel计数 |
| COO owner state | 不要求有序；相邻相等owner可归约，不连续同owner依靠atomic；trans交换坐标角色，conj仅作用A | 不排序/coalesce；RHS实际stride；half部分和FP32，最后才窄化；NR-01处理逻辑out |
| 行边界归约 | histogram只接受有交集片段的局部bin；每行gather先clamp再mask；行组互斥拥有输出；跨块片段累加完整 | 空行直接输出零；无全局owner-map/atomic；normal补R16、合法warps1/4/8、全空窗口和尾窗口 |
| 多面板 | p=0且每个shared槽位有唯一物理writer；尾slot写零；统一标量循环上界；写后/覆写前两个CTA barrier；真实B/C stride | register/shared同分工和数值策略；不把layout hint当成已验证机器码；NR-02处理逻辑out |

Raw排除也逐条复查：原CSR的两个Raw名称、COO一个Raw名称均由spec过滤；pytest按参数单元标记，不把同测试内的非Raw候选一并过滤。runner将用户marker与算子marker取交集，防止后一个 `-m` 覆盖算子范围。未引入Clang查找或Raw初始化依赖。

## TLE接口来源与未验证事项

本轮按官方 NVIDIA `0.7.0` 固定commit `47970467c4d75a9cfffb84426383c7e7a9f2557a` 核对，而不是只看滚动wiki：

- [gpu/core.py](https://github.com/flagos-ai/FlagTree/blob/47970467c4d75a9cfffb84426383c7e7a9f2557a/python/triton/experimental/tle/language/gpu/core.py)：alloc、local_ptr、set_layout的实际参数。
- [types.py](https://github.com/flagos-ai/FlagTree/blob/47970467c4d75a9cfffb84426383c7e7a9f2557a/python/triton/experimental/tle/language/gpu/types.py)及[language/core.py](https://github.com/flagos-ai/FlagTree/blob/47970467c4d75a9cfffb84426383c7e7a9f2557a/python/triton/language/core.py)：可哈希layout与None插轴顺序。
- [LocalPointersOpToLLVM.cpp](https://github.com/flagos-ai/FlagTree/blob/47970467c4d75a9cfffb84426383c7e7a9f2557a/third_party/tle/dialect/lib/Conversion/TleToLLVM/LocalPointersOpToLLVM.cpp)：buffer rank与索引数量对应，索引/结果编码一致；允许二维buffer由三维索引张量寻址。
- [semantic.py](https://github.com/flagos-ai/FlagTree/blob/47970467c4d75a9cfffb84426383c7e7a9f2557a/python/triton/experimental/tle/language/gpu/semantic.py)：FP64 shared属于需要单独验证的类型，不能将非标准类型警告误称为已验证或明确拒绝。

HCU按已记录的0.7.1a1固定源码及能力声明保留独立门禁，不因CUDA源码成立便宣称HCU编译通过。普通Triton三个新候选没有这些TLE依赖。

**仍需计算节点验证：** masked histogram及scan/gather的实际lowering；三维layout与跨warp shared组合；FP64/复数shared；所有已声明dtype/op的编译与数值；atomic竞争下的容差。不能将这些未执行项目写成PASS，也不以切回旧算法规避失败。

## 静态验收与下一次交付要求

- 修改的23个Python文件完成AST及符号表解析；顶层测试名无重复。
- 新kernel/host helper的全局名称已核对；COO的torch来自既有`_common.__all__`，不是未定义变量。
- 相对本轮非Raw实现开始时保存的源码SHA256，原84个JIT定义全部一致（CSR SpMV61、COO15、CSR SpMM8）。本次修复不改旧JIT计算体。
- `git diff --check`无错误；没有新增Python文件，没有暂存/提交，没有运行测试或编译。
- 原smoke/normal命令继续有效：新追加用例仍属于原operator marker及`nonraw`筛选，regular/mixed分开。不以创建ready文件替代实际PASS，也不把SKIP计作通过。

下一次任何相关修改应先读本表，对受影响的历史类别逐项审查，并在原测试里保留对应回归。完整测试命令继续在对话交付，不复制进本文件。
