# Mixed多方向优化实施计划：独立算法、机制诊断与泛化验收

> 2026-12-03执行顺序调整：以[排除Raw后的复盘与路线](SPMV_NONRAW_PORTFOLIO_REVIEW_20261203.md)为当前规划。下文W0/W1保留既有实现记录，不要求先解决Clang才能开展纯Triton/非Raw TLE；D1已获得首批准确性PASS，三个Raw仍受工具链阻断。本次仅更新文档，不变更算子、测试或默认路由。

日期：2026-12-01。目标：`FlagSparse-main/zyq_sparse`。状态：**W0诊断与W1四个候选已源码接入，硬件编译、准确性和性能均待验证；W2/W3仍为计划**。依据为[十方向总规划](MIXED_GM_TLE06_TLE07_PORTFOLIO_20261201.md)和[12.01数据分析](../../../test_mixed_data/12.01data/analysis/REPORT.md)。本地未运行算子、pytest或离线编译，不将源码接入称为实机支持。

## 1. 本次交付范围与约束

目标是提高多类矩阵、尤其四种mixed组合的整体最佳完整调用表现，并验证在未参与调参的矩阵上是否仍有效。代表矩阵只用于定位机制，不按名称、路径、指纹或已知精确shape特判。

- 保留旧算法计算体、默认配置、默认路由、原prepare生命周期、C API旧JIT签名和既有缓存范围。候选使用独立kernel和注册分支；配置消融不另起同义算法名。
- 不新增Python文件、测试入口、运行框架、自动调优器或跨调用缓存。Raw若按实际runtime要求读取设备源文件，规划新增一个必要的**私有非Python包资源**`src/flagsparse/sparse_operations/_spmv_tle_cuda.cu`；绑定代码仍在现有模块。该资源不属于C API，不扩展其ABI。
- 当前环境只做源码、AST、diff及文档检查；不导入项目测试功能、不运行算子/pytest/离线编译，不暂存提交。计算节点完成编译、准确性、性能和安装包资源验收。
- 四种mixed组合为FP16/BF16同类型A/RHS输入、FP32计算、同输入或FP32输出。性能优先两种FP32宽输出，四种组合均需正确性覆盖。
- 新SpMV候选目标同时覆盖六种数值输入及合法索引，不把通用机制人为限定为only-mixed；显式算法不通过换kernel/格式补支持。若某后端/操作尚不能满足声明，规格明确不可用，不能先声明再掩盖失败。

### 数值策略不得跨格式复制

| 输入 | CSR SpMV新路径 | COO/CSC SpMV原生新路径 | CSR SpMM新路径 |
|---|---|---|---|
| FP16/BF16 | FP32 | FP32 | FP32 |
| FP32 | **FP64** | **FP32** | FP32 |
| FP64 | FP64 | FP64 | FP64 |
| complex64/128 | 对应FP32/FP64实虚分量 | 对应FP32/FP64实虚分量 | 对应FP32/FP64实虚分量 |

atomic、partial和跨批累加采用实际计算类型；最后才允许窄化。Raw的融合乘加/fast-math也必须匹配对应原路径，不能通过改变数值策略赢得速度。例如CSR现有NNZ-local明确关闭FP融合，E1的同精度对照必须核查这一点。其他格式/旧算法的策略不在本轮顺带统一。

不能只设置Triton的`enable_fp_fusion`而漏掉Raw helper自身Clang的FMA收缩/fast-math选项；分别按对应原路径配置，实际编译选项及设备源码hash纳入诊断记录。

## 2. 执行批次与交付物

| 批次 | 具体交付 | 算法/诊断性质 | 出口条件 |
|---|---|---|---|
| W0 接口与机制基础 | 旧源码指纹；版本/Raw最小契约；增量结构诊断、独立profile标记和资源记录；冻结验证清单 | 不新增公开算法 | 静态完整；计算节点小原型能区分能力缺失与编译错误；原测试命令行为不变 |
| W1 直接与长尾并行 | D1存储布局、D2独立warp直接版、E1 CSR游标流、E2 COO延迟归约 | **4个独立算法**；D3同时做配置/编译机制实验 | 每项单独smoke→normal；通过后才进入该项真实矩阵性能，不等其他项全部完成 |
| W2 跨格式与分工扩展 | D2协作变体；D5原生CSC列归约；D4 SpMM多面板复用；E4 peer聚合 | 根据各自机制证据接入独立实现 | D2 Raw控制已正确；D4/E4的实际复用诊断有机会，不能只凭全局行长/热点 |
| W3 较高成本探索 | E3长行流水、E5有界CTA hash；D3仅在形成有效独立调度实现时注册 | 先原型，后决定是否注册 | 同步/生成代码、完整调用和泛化分别验收；无收益保留结论，不凑算法数量 |

各批是依赖关系，不是所有任务串行：W0诊断、D1布局、D2 Raw契约和E1/E2数学状态审查可并行；D3环境检查、D4/E4/E5结构诊断也无需等待W1性能。不得因短行实验快出结果而长期不推进长尾组。

## 3. W0：先补真实接入条件和可解释的实验

### 3.1 旧实现与接口基线

记录HEAD、工作区diff、旧kernel定义摘要、配置默认值、计时/输出约定和数据指纹；保留当前已有修改，不重置。建立从规格→resolver→prepare字段→run→kernel→out/metadata的静态核对表。

CSR现有`PreparedCsrSpmv`有slots；若新增Raw句柄字段，必须同步声明、所有构造分支初始化、算法重绑定清除、转置执行对象及安全索引回退传递。优先复用`compiler_environment/thread_layout`的既有职责，不再用路线代号命名字段。旧算法不会因此导入TLE或启动Raw编译。

### 3.2 FlagTree与Raw小原型

以**实际安装wheel对应源码**确定调用签名、参数别名/output索引和device symbol，不能直接复制滚动Wiki的旧MLIR调用形式。

| 路径 | 计划适配 | 不可推导的结论 |
|---|---|---|
| D1 layout | 先CUDA FlagTree0.7；实际API/目标匹配 | 0.6没有同一layout接口，不能用Raw替代后冒充同一实现 |
| D2/E1/E2 Raw | CUDA0.6/0.7分别审阅与适配；当前用户0.7优先验收 | 0.7 layout通过不证明Raw工具链完整 |
| HCU | 按实际HCU发布包和device工具链另行核查 | 不能由通用0.7或CUDA声明判断HCU；也不能笼统声称HCU完全没有Raw/layout |

本地11.27来源记录的HCU `0.7.1a1+hcu3.6`含layout及Raw声明，但没有本次硬件验收。固定发布源与实际安装包必须一致；源码声明、库内路由、编译通过、运行正确四层状态分别记录。

实施前主库没有Raw调用封装或设备源文件。本次设备helper放私有`.cu`资源，Python包装留在现有kernel/COO模块；不在每次run临时写源码。`pyproject.toml`已增加package-data声明，原package smoke检查安装后资源及设备入口；wheel/sdist安装验收留计算节点。只验证源码目录可跑不算交付。

Raw原型至少验证：pointer/scalar ABI、完整CTA合法进入退出、2/4/8warp物理线程契约、各warp不同循环长度、尾lane仍参与正确shuffle mask、64位地址、strided x/out、半精度宽输出、复数分量及FP64计算。**不等长warp循环内禁止CTA barrier。** 工具缺失记录具体能力原因；工具存在但编译/执行失败必须FAIL，不切回纯Triton隐藏问题。

### 3.3 复用原结构诊断

在`tests/benchmark_utils.py`增量扩展已有`csr_tile_structure`、`coo_run_structure`、`csc_column_structure`，不新建诊断框架：

- CSR：实际R/V行组空转模型；按候选lane映射模拟owner搜索、稳定轮数、flush比例。统计来源、采样范围/比例明确写入sidecar。
- COO：增加跨轮owner稳定性，保留原始坐标顺序；不能由单tile的同owner比例直接预测E2。
- CSC：自然列组效率；scatter按**实际warp/CTA映射**统计局部不同key数及跨warp重复。
- SpMM：N、opB后的真实stride、同稀疏块面板复用模型；说明A/index可节省部分与仍需读取的B部分。

便宜概要继续由现有`--perf-metrics`记录；较贵诊断已扩展原`--locality-diagnostics`，覆盖六算子mixed以及regular CSR/COO SpMV，不更改其离线模型身份。`--task-diagnostics`仍专用于实际队列任务，不能把不构建队列的E1/E2硬套进去。CSC实际physical peer映射尚未完成，sidecar明确`not_modeled`；当前只提供自然列组及面板逻辑请求模型，不能用它代替E4的局部重复实测。

### 3.4 独立profile增量

复用原`profile_benchmark_case/_profile_worker`：

1. 已给每次完整run及warmup/capture加NVTX编号；新增`--profile-sync batched|per_run`，默认batched，分别记录节奏，不改正式采样。
2. 在独立诊断进程中对已确认热点runtime启用私有阶段hook，区分输出/工作区分配、counter初始化和producer/consumer/finish的**主机提交区间**。hook用try/finally恢复，不全局替换`torch.empty`；不把NVTX区间当GPU kernel时长。
3. 新增`--profile-artifacts`：捕获目标CompiledKernel已有代码/资源信息，按实际属性导出编译特化、寄存器/shared及IR/PTX；字段缺失记录原因，不扫描或清理全局编译缓存。E1/E2另外运行一次带计数的诊断特化，capture结束后读回search/chunks/flush/emitted-runs/atomic-components/owner-reuse计数；该特化不进入正式性能及正常capture。
4. 已有profile覆盖六算子mixed、regular仅CSR SpMV。W1随E2补regular COO的同一hook；W2随D5/D4补regular CSC/CSR SpMM。没有接通的regular入口继续明确拒绝，不能只放宽参数校验。

正式CSV先落盘；工具失败不删除正式性能。nsys可支持阶段/提交分析，不能独自证明cache、warp stall或实际spill。ncu不作为全部工作的前置条件。

## 4. W1四个独立算法的实现约定

### 4.1 D1：`csr_storage_layout_reduce`

每program独占R行，逻辑行内宽度`V*e`；让物理lane拥有相邻e个NNZ。位置集合为`start + q*(V*e) + lane*e + element`，不同q/lane/element互斥且完整。先读原存储类型，消费时提升；保持多行归约，空行直接写零，不额外全输出初始化。

初始R8/V8/e2、2warps、stage1；e候选1/2/4。提供新计算体的`layout_mode=compiler|explicit`内部控制，旧static/scalar/subgroup/S128仍独立保留。先固定R/V/e仅比较layout，再固定layout比较e；e变化也会改变循环和归约组织，不能全部归因为访存向量化。

所有row start均可不对齐，不添加虚假alignment hint。行/NNZ/x读取分别mask；地址乘stride先扩宽；complex按真实分量stride。先0.7 CUDA，能力未知明确排除。六种输入和四mixed目标均从原规格进入同一独立实现。non为性能主目标，trans/conj沿现有CSR生命周期，不宣称转置优化。

### 4.2 D2：`csr_warp_private_reduce`

每CTA4warp起步，每warp32lane私有while。行号`global_warp + k*total_warps`保证唯一覆盖；每lane处理`start + lane + 32*t`，warp归约后lane0写输出，空行零写。一个warp结束当前行可继续下一行，无全局ticket/队列/浮点atomic，也不做槽位cumsum。

初始`num_warps=4, grid_blocks=128, elements_per_lane=1`，实际grid不超过有效任务需要；后续仅分别扫描warp2/4/8和G64/128/256。首版固定每lane一步一个元素，隔离独立控制机制，不同时增加预取/对齐/双累加。

执行矩阵M=0时返回合法空输出，不发起零grid；尾部无任务warp仍保持Raw入口/退出的CTA契约，不因提前return破坏任何必要的collective或桥接同步。

不同warp仍共享CTA资源，单超长行只由一个warp处理是明确反例。比较旧row_vector、static和cooperative，同时保留相近R4/V32/4warp控制；不能只与不合适的旧默认相比。六dtype/四mixed及CSR三种op沿原生命周期接入。

W2协作变体`csr_warp_private_cooperative_reduce`属于D2谱系：普通行仍私有计算，`length>L`由lane0每行一次整数atomic入队，复用原consumer/finish的纯计算kernel。初始L1024/P8/long-G128/K128，consumer4warp，workspace256MiB；容量沿用`min(M, nnz//(L+1))`及既有计数范围检查。它比旧每行组聚合入队可能增加整数atomic，必须单独计入。该变体先按原cooperative的non操作范围接入，不擅自扩展其转置契约；不调用旧runtime后仍报告新名。

### 4.3 E1：`csr_cursor_stream_atomic`

每warp唯一拥有连续Q个NNZ，lane依次处理`begin+lane+32*t`。固定状态为`old_valid/old_owner/old_row_end/old_partial`；complex保持两分量。初始化逐有效lane定位，不以首元素owner代替整warp。

每轮先计算new_valid；仍在old_row_end内复用owner，否则通过合法upper-bound（可有指数探测建立范围）跳过重复行指针，不能线性逐空行推进。任一lane的owner或valid变化时，**先按旧状态相邻run归并并atomic、清零，再更新状态并消费新乘积**。尾lane失活也触发旧partial提交，区间结束再flush一次。

所有lane初始`old_valid=false`、partial=0、owner/end为明确哨兵；仅`old_valid && new_valid && p<old_row_end`才允许复用owner。flush只发射旧有效run的尾项，invalid切断run，不能由padding哨兵形成输出地址。E1/E2全部贡献均atomic到计算精度目标，不混入旧NNZ-local的完整行direct-store分支，避免跨warp同行的store/atomic竞态。

输出初始化、实际计算精度atomic和最终输出处理都在run内；不构建全局owner-map、partial数组或执行队列。FP32 CSR输入需要FP64累加目标，不能直接atomic到FP32 out；半精度宽输出可直接使用合法FP32 out。必要缓冲按实际类型计量。

初始`nnz_per_warp=256, num_warps=4, num_stages=1`，Q候选128/256/512。拟加内部消融`owner_reuse=true|false`、`flush_mode=change|chunk`，分别改变一个因素。正式kernel不带诊断计数；独立诊断版记录search/chunks/flush/emitted-runs/atomic分量数，不把读回混进性能。

### 4.4 E2：`coo_owner_stream_atomic`

复用E1的数学状态契约，owner直接取当前输出坐标，无CSR搜索。trans交换row/col角色，conj仅共轭A。不排序、不coalesce、不转CSR，原始显式COO prepared与run生命周期保持。

**COO owner不单调。** flush按相邻同owner的run做带head分段归约；非相邻重复如`A,B,A`分别atomic，不能按大小关系或首尾相等错误合并。任意peer聚合留给E4，不混进首版。

初始Q256/4warp/stage1，Q候选128/256/512；仅`flush_mode=change|chunk`，没有CSR的owner-search配置。计算精度按COO现有策略，FP32不提升FP64。half使用FP32缓冲后最终窄化；合法计算类型out可直接初始化并累加，保留strided out身份。

E2须同时进入COO的算法集合、atomic集合、规格、配置和执行分支。漏掉atomic集合会误走排序行段构建；将此作为专门回归，而不是只检查compare能列出名字。

## 5. W2/W3其余方向的最小可交付原型

| ID | 原型与配置控制 | 数学/执行不变量 | 必须观察的反例 |
|---|---|---|---|
| D3 | 固定row-vector分工/K/warp；reorder开关、展开倍数分开 | 完整索引覆盖/原精度；构建宏和实际生成代码核对 | 循环很短、展开导致资源增加；无代码变化不注册新名 |
| D4 | 每CTA一行/小行组，shared A/index供2/4个输出面板warp消费；N=1/32/64/128 | 每输出列唯一写、B/out真实stride、shared复用前后同步完整 | N=1无面板复用；B随机读主导使A/index节省不足 |
| D5 | 原生CSC列独立warp，复用D2控制思想但单独kernel/run | 仅trans/conj，空列零写、conj只作用A、不转CSR | 单超长列、短列居多及不同列局部性 |
| E3 | 同步双缓冲先量成本，随后按版本pipe/barrier实现合法搬运与消费 | 等待数据后消费、释放后复用、尾块mask，不能在不一致CTA控制流中barrier | 短循环、shared资源降低并发、x gather仍未隐藏 |
| E4 | 原生CSR trans/conj先实现warp任意相同输出key的唯一leader归约 | peer集合有效且同key；任意非连续mask不能套普通XOR求和 | 全局热点很高但本warp几乎无重复；CSR FP32要求FP64 atomic |
| E5 | 有界shared key/value表，固定probe上限，未插入贡献直接全局atomic | 表先初始化、key一次发布、每贡献仅累加一次、统一flush；不驱逐、不自旋 | 低命中、高冲突、满表和大量fallback |

D4先支持原CSR SpMM类型/opA/opB/布局交集，避免迁入COO SpMM另一种数值策略。E4/E5向CSC non或SpMM扩展是后续原生分支，不能把CSR算法名直接冒充另一格式；每格式独立声明和验收。

shared复用先做成本上界：P个面板、每面板BN列时，理想少读的A/index约为`(P-1)*nnz*(sA+sI)`，而B贡献读取仍约`P*BN*nnz*sB`（这是逻辑请求模型，cache可能减少真实流量）。只有减少项可能覆盖shared/barrier时才扩大D4，不因TLE能写shared就默认有收益。

## 6. 原文件接入清单与接口验收

| 责任 | 既有位置 | 主要变更 |
|---|---|---|
| CSR规格/精度/配置 | `src/flagsparse/sparse_operations/_spmv_csr_config.py` | 新独立算法组、能力交集和resolver；不塞进旧ABC gate借用版本判断 |
| CSR prepared/run | `src/flagsparse/sparse_operations/spmv_csr.py` | 完整字段/重绑定/转置/索引fallback、strided out集合、独立执行分支 |
| CSR kernel/Raw绑定 | `src/flagsparse/sparse_operations/_spmv_csr_kernels.py` | 独立kernel与launch；旧计算体保持；Raw资源延迟加载 |
| COO规格/执行 | `src/flagsparse/sparse_operations/spmv_coo.py` | 新atomic算法声明、独立kernel/run、真实能力筛选及原生坐标角色 |
| COO/CSC配置 | `src/flagsparse/sparse_operations/_spmx_column_config.py` | 算法专属配置、actual compute所需能力、非法参数拒绝 |
| 后续CSC/SpMM | `spmv_csc.py`、`spmm_csr.py`及已有CSR SpMM私有kernel/config/runtime模块 | 仅进入对应方向时增量改动，不搬整套框架 |
| 正式benchmark/诊断 | `tests/benchmark_utils.py`、各原`tests/test_spmv_*`/`test_spmm_*`，CSR测量helper在`src/flagsparse/sparse_operations/_spmv_csr_benchmark.py` | compare由规格驱动、专用config仅显式单算法；新profile/诊断在正式采样外 |
| 准确性 | 原`tests/pytest/test_spmv_{csr,coo,csc}_accuracy.py`、适用SpMM accuracy | 原marker/quick/normal/共享golden和容差/JSON，不新建入口 |
| 策略与接口 | `tests/ci/test_spmv_csr_policy.py`、`test_runtime_policies.py`、`test_public_api.py`、`test_runner_result_format.py`等原文件 | prepared字段契约、能力/配置、输出/索引回退、profile恢复与异常分类 |
| 清单/交付 | `conf/operators.yaml`、`ops_support.py/csv`、`tools/ci/run_gpu_benchmark.py`、原runner | 更新适用算法清单；现有API未新增则不增加顶层算法函数 |

原runner已支持参数透传，且CSR SpMM显式alg/type-combos转现有CSR扫描脚本，不另造runner。两级导出只在必要查询API变化时更新，不每个算法新增一个顶层函数。

元数据明确：请求/实际算法、实现路径、配置来源、版本/target/架构、计算/输出类型、B/x/out stride、实际初始化与转换、workspace、准备/运行边界。诊断增加源码资源hash、编译信息、同步节奏和计数来源；正常run不为这些统计读回GPU计数。

## 7. 计时、正确性与泛化关卡

始终`ms=process_cpu_ms+gpu_ms`，完整采样不插入阶段事件，阶段诊断另跑；保留原采样过滤、吞吐/逻辑带宽和cuSPARSE/hipSPARSE身份。必要初始化、转换、atomic、归约与每run计划均在原运行边界内。regular与mixed当前输出复用/event入口差异继续记录，不追溯修改旧数据。

### G0 本地静态审查

检查AST、diff、旧kernel摘要、字段读写集合、注册到launch全链、Triton循环状态/constexpr/mask/指针宽度、Raw ABI约定和包资源声明。Python AST不能证明CUDA/TLE编译；不作“静态检查后不会再出错”的保证。

### G1 计算节点机制与smoke

先Raw/layout小原型，再每个候选小矩阵；覆盖六输入类型、四mixed和其声明op。D1/D2/E1的CSR三种op均沿原生命周期；E2三种op直接坐标角色；D5仅trans/conj。SpMM适用候选覆盖opA×opB及row/col。

关键边界：空维度、连续空行/列、尾部、未排序/重复项、非对称复数、FP32宽输出、NaN/strided out、返回身份/输入不变、原始输入别名、配置切换、prepared/op冲突、索引安全回退。

- D1：奇数起点、e及R/V尾部、compiler/explicit一致性。
- D2：warp不同轮数、全部空行、单超长行、grid末尾；协作版普通/长行写入互斥、容量及整数counter限制。
- E1/E2：只有一个lane变化、有效转无效、跨Q/warp/CTA同行、旧状态flush先于覆盖；COO专测`A,B,A`和无序输入。
- 无排序/owner-map的路径用现有mock范式确认没有调用计划函数；不能把漏接路由当作支持。

只有明确能力缺失允许SKIP；配置/编译/执行失败为FAIL；工具不可用、精度FAIL和输入溢出分别记录。

### G2 normal与真实性能

normal扩展合法索引组合、大小/长尾边界及输出布局；通过后做现有30矩阵开发回归。固定每个类型/op/layout/N/索引条件，先冻结少量配置，保留同算子旧最佳；CSR SpMV non另显式保留S128。同卡交错重复至少5轮，每轮先按原采样工具得稳定时间，再比较算法，不取最小一次。

首轮性能non、两种宽输出为主，regular FP32/FP64为对照；随后四mixed全输出、复数及其他op。SpMM N32优先，N1/8/64/128/256作为规模/复用边界。各平台独立统计，不把CUDA胜出搬到HCU。

旧30矩阵全部是开发集。机制控制在原synthetic/accuracy范式生成，不混入真实矩阵GM。后续新增真实家族先登记manifest并冻结配置；同源尺寸/重排放同组，测过再调则转为开发数据。报告开发集与未见家族集、候选自身与整体最佳两套结果，精度FAIL有效耗时保留。

### G3 研发保留判断

完整调用改善必须可重复且超过轮间噪声；目标结构家族约10%或整体最佳GM约1%仅作投入参考，不作收益承诺。单kernel改善、同批最佳集合自然不下降、异常慢vendor均不能替代此门槛。性能有价值但正确性未通过的候选继续修复，不推荐使用。

## 8. 后续执行的可审查交付顺序

1. **交付A：W0与诊断。** 字段/版本/包资源契约、结构增量、profile隔离；原入口静态无回归。已存在工具不重写。
2. **交付B：D1与D2。** 独立直接算法、原accuracy与策略测试；Raw门槛未通过时明确D2阻塞原因，D1及其他理论/诊断工作继续。
3. **交付C：E1与E2。** 原生CSR/COO状态机、精度差异、诊断计数和无序正确性；与交付B可并行开发和独立验收。
4. **交付D：W2/W3。** 按第5节证据分别推进，不要求所有方向都注册；每个原型及负结果有记录，十方向台账不删项。
5. **交付E：数据反馈。** 每批在所属日期目录保存完整条件和源路径，回写十方向的状态、已证实/否定部分、下一实验和停止/重启条件。没有数据也说明未推进原因。

每次代码交付后直接在聊天打印已核对CLI的完整计算节点命令，regular/mixed分开，包含smoke、normal、同批性能与有限消融。CUDA使用原`tools/run_cuda_tests.sbatch`：已分配节点用bash、登录节点用sbatch，不增加无必要venv参数，保留cuSPARSE、分段计时和吞吐带宽。**本文不提前给不存在的参数写执行命令，也不将完整命令存入文档。**

完成标准分别记录源码接通、硬件编译/正确性、完整性能、未见家族泛化四种状态。当前仅W0/W1源码接通，不代表任何性能收益。

## 9. 本轮源码交付记录与剩余门槛

| 项目 | 实际落地内容 | 尚需验证或明确限制 |
|---|---|---|
| D1 | 独立`portfolio_storage_layout_kernel`，compiler/explicit、e=1/2/4；CSR注册与高层/prepare/run全链 | CUDA FlagTree0.7；layout寄存器映射、编译及完整收益未验证 |
| D2 | Raw设备入口的warp-private独立循环；G/warp控制，无队列/浮点atomic | 0.6和0.7工具链分别验收；单长行仍单warp，协作版留W2 |
| E1 | 原生CSR owner/end复用；warp-wide旧状态flush、compute precision atomic | 首版owner失效后完整upper-bound，不含指数探测；search/flush收益需数据 |
| E2 | 原生COO任意次序，输出坐标角色切换；与CSR共享数学状态、保留COO精度 | 无序A/B/A、尾lane和跨warp重复待硬件回归；没有排序计划 |
| W0 | CPU结构模型、逐run/阶段NVTX、batched/per_run、编译产物、独立Raw工作计数 | nsys不是cache/stall/真实HBM测量；CSC scatter physical peer诊断留W2 |
| 测试交付 | 原CSR/COO accuracy、纯策略、包资源检查、compare/runner原透传、支持表 | 本地只AST/diff及旧计算体摘要审查；pytest/编译/真实矩阵未执行 |

Raw ABI按官方固定源码核查：0.6使用[`0.6.0+triton3.6`](https://github.com/flagos-ai/FlagTree/blob/0.6.0%2Btriton3.6/python/triton/experimental/tle/language/raw/core.py)，0.7使用wheel对应[`47970467c4d75a9cfffb84426383c7e7a9f2557a`](https://github.com/flagos-ai/FlagTree/blob/47970467c4d75a9cfffb84426383c7e7a9f2557a/python/triton/experimental/tle/raw/cuda/runtime.py)。0.6没有0.7的`extern_func_name/output_indices`参数，分别绑定。0.7官方runtime要求Clang至少20；0.6的CLANG及架构参数由该版runtime拥有，本库不补造同等能力或修改全局编译环境。缺少编译器为能力不可用，工具存在但编译/执行错误为FAIL。

一个私有`.cu`文件共享加载、分量乘法、shuffle和写回helper；D2的独立行控制与E1/E2的stream控制仍是不同分支。默认CSR/COO旧JIT计算体不改变；新路径不进入旧图绑定或prepared拓扑缓存。Raw使用显式round-to-nearest乘法/加法，避免Clang另行收缩FMA改变数值对照。

基线与静态验收记录在本日期的[analysis目录](../../../test_mixed_data/12.01data/analysis/)。本次不新增顶层算法API，不修改统一runner默认交付选择；原GPU benchmark的compare会枚举可用新候选，原marker会收集新增accuracy。主数据仍先落CSV再运行独立profiler。精度FAIL与有效性能分别记录。

下一批优先同时推进：D2协作长行分工的独立原型、D5原生CSC trans/conj、D4多面板真实复用与E4实际peer映射诊断。D3先做编译机制实验；E3/E5需同步或复用证据后推进，保持十项台账，不因为本批四项已接入就删除其他方向。

### portfolio_183044 首批正确性反馈与修复

本批 quick/normal 均为：CSR regular 14 PASS/30 SKIP，CSR mixed 20 PASS/42 SKIP；COO regular 39 SKIP，COO mixed 40 SKIP/1 FAIL。通过项属于 D1；三个 Raw 候选在准备阶段因找不到 Clang ≥20 阻断，尚无 Raw 编译或数值验收结论。COO FAIL 是 strict 回退测试误捕获能力异常后的消息匹配失败，不是数值错误。

修复采用局部改动：注入索引异常使用专用异常类；Raw constexpr 句柄用 `.value` 解包后传给 `raw.call`；容器包装脚本透传显式 `CLANG` 并在容器内检查可执行文件；新 CSR benchmark 仅将明确能力异常记为 SKIP，内部 `NotImplementedError` 保留 ERROR/traceback。Raw 句柄补齐基于源码、编译器版本和参数的稳定 `cache_key`，沿用编译器已有缓存协议，不新增算子缓存。旧算法计算体、默认配置和计时边界不变。

本批结果不能作为进入 Raw 性能测试的依据。须先补齐容器可见的 Clang ≥20，确认三个 Raw 候选实际执行而非 SKIP，再重跑 quick/normal。升级 FlagTree Python 包本身不证明具备外部 CUDA Raw 编译器。详细证据见日期目录 `portfolio_183044/ROOT_CAUSE_AND_FIX.md`；源码静态修复与硬件复测分别记录。
