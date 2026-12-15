# PageRank / PPR 实验模块

海光 DCU 请看 [DCU 首次验证与复测命令](DCU_PAGERANK.md)。数值和排名采集均可加 `--gpu-platform dcu` 强制检查 HIP、FlagTree HCU 和实际编译执行。PyTorch 设备仍填 `--device cuda:0`。

## 2026-12-13 数值缩放、输出位宽与更新消融

使用 `collect_experiments --suite ranking --rank-ablation` 启动独立的固定精度对照。默认使用 controlled 判停、同一批起点和独立 FP64 参考。旧七组采集不加该开关，行为保持不变。新模式只存源码哈希、运行配置、后端信息、逐次指标、失败列、共享参考 Top-K 和汇总，不生成归档、完整分数向量或逐轮排名文件。具体命令和指标见 [复测说明](RANK_ABLATION.md)。

## 2026-12-08 运行成本优化与严格对照

排名采集新增 `--rank-runtime legacy|optimized|controlled`。collector 默认 `optimized`；直接 `run` 默认保持 `legacy`。
三者的离线 Top-100、每查询 Recall≥0.99、NDCG≥0.99完全相同：

- `legacy`：保留逐列排名、原查询准备、每检查点FP64及严格有序列表稳定规则。
- `optimized`：同检查点Top-K复用、批量提取与比较、注册查询描述的设备端状态初始化；仍使用严格停止规则与周期FP64。
- `controlled`：在优化实现上采用局部排名质量稳定判定、有界确认退避、固定策略按需FP64确认，以及排名自适应的搜索成本预算。局部判断不等于最终质量证明，仍由独立离线参考验收。

`--profile-phases` 单独开启逐步同步的诊断计时；其计时协议与正式性能实验隔离，不用于宣称正式加速。新行记录 `phase_timings`、`runtime_counters` 及查询准备阶段时间。共享FP64检查有独立计时；包含关系有明确字段，不能把inclusive子项重复相加。

新采集仍不生成 `bundle.zip`，默认不保存完整分数数组。三种运行版本分别采集，防止跨停止/计时协议自动配对。
实现边界、字段、复测命令见[成本优化实施与复测](../../../PageRank应用创新/PageRank_运行成本优化实施与复测_20261208.md)。

本模块提供图审计、独立 FP64 参考、PageRank/PPR 求解、FlagSparse CSR SpMV/SpMM 接入、六组精度、缩放、固定切换、残差/单步误差自适应、切换成本选择、结果记录及等质量汇总。

## 2026-12-08 排名应用链路（已实现，主实验入口）

应用主问题是：**在保持同等 Top-K 排名质量时，低精度与混合精度能否更快返回结果？** 严格分数误差保留为数值对照，不再作为排名应用的唯一成功标准，也不再要求全量多容差扫描。旧命令默认仍为 `numerical`；新增采集请明确指定 `--suite ranking`，单独求解使用 `--goal ranking`。

主场景固定为 Top-100 有序候选列表：普通 PR 用 SpMV，PPR 用 SpMM、B=32，并在输出候选中排除查询起点。每查询并列感知召回率至少99%及 `NDCG_ref@100` 至少0.99共同验收；这是本课题研究协议，不是行业标准，也不是对真实推荐效果的保证。全部查询和全部重复都合格才获得有效加速比；候选数不大于K或参考全同分记为不适用，防止小图虚假满分。

独立记录 `execution_status`、`termination_reason`、`numerical_quality`、`ranking_quality`。数值误差未过可以排名合格，但不能改写为数值收敛；`MAX_ITER`返回仍做离线排名验收，且不能计为提前停止。在线停止要求连续3个非初始检查点有序列表完全相同，再由当前状态的独立FP64单步确认。确认只探测、不覆盖求解状态；求解器不知道最终参考排名，离线仍须独立验收。

`adaptive_rank_cost`采用同状态逐查询排名质量判断候选精度，并按实测单步耗时加切换成本摊销选择；仅复用时间缓存，每次重新检查质量。所有精度包括FP32/FP64都采用同一停止规则，`rank_query_wall_ms`包含每请求输入构造/传输、全部迭代、排名检查、确认、探测、切换及最终Top-K返回主机。图及算子准备/JIT另计，离线参考与验收另计。不能用预测收益或纯算子耗时替代这一完整时间。

采集主线只有7组：固定FP64、固定FP32、固定FP16/FP32累加、FP32→FP64、FP16/FP32→FP32→FP64、原残差自适应cached、排名自适应cached。默认单K、PPR单B、无缩放与多容差扩展。`--spmv-alg` / `--spmm-alg`可选具体名、`default`或`all`；全算法会增加工作量，建议先完成固定算法的主实验。

默认保存JSONL结果、逐列质量、检查/决策轨迹、首轮Top-K详情及失败/变化的重复、共享参考Top-K和一份代码快照。排名模式不重复输出大嵌套CSV，不保存完整分数数组，也不生成 `bundle.zip`。小型 `application_source.zip`仅是共享的可复查源码证据，不是整个结果的压缩包。

```bash
python -m applications.pagerank.collect_experiments --suite ranking --stage cpu --repeat 2 --output results/pagerank/rank_cpu_01
python -m applications.pagerank.collect_experiments --suite ranking --stage gpu-smoke --repeat 2 --expected-triton-version 3.6 --output results/pagerank/rank_gpu_01
python -m applications.pagerank.collect_experiments --suite ranking --stage pr --matrix tests/data/amazon0601.mtx --repeat 5 --expected-triton-version 3.6 --output results/pagerank/rank_pr_01
python -m applications.pagerank.collect_experiments --suite ranking --stage ppr --matrix tests/data/amazon0601.mtx --batch-sizes 32 --repeat 5 --expected-triton-version 3.6 --output results/pagerank/rank_ppr_01
```

完整环境检查、测试命令、文件用途、结果判读和未达标后的闭环见[排名应用实现与测试采集](../../../PageRank应用创新/PageRank_排名应用实现与测试采集_20261208.md)。指标推导和实验动机见[工作区实验主规划](../../../PageRank应用创新/PageRank_面向排名质量的实验规划与预期结果_20261207.md)。本机验证不等于集群GPU性能结论，实际收益须由目标FlagTree环境的等排名质量结果判断。

## 2026-12-07 多档质量与自适应探测优化（已实现的数值对照）

采集器不指定质量参数时，只运行严格档 `epsilon=1e-6`；`--epsilon` 可显式指定单档。`--epsilons` 不带值时现在只展开 `1e-6,1e-3` 两档；也可显式传列表，必须保留 `1e-6`。每档写独立目录、使用同一图/查询/检查器/迭代预算，重新运行固定 FP32/FP64 基线；汇总拒绝跨容差配对。

这里的epsilon是最终概率向量的L1误差目标，不是每个元素的相对容差。严格档用于回答“同样数值质量下是否更快”；`1e-3`补充档用于观察低精度的误差平台及质量与耗时的关系，不表示这个误差自动满足实际应用需求。这些是保留的数值对照入口，不能替代上面的排名应用验收；不必对所有矩阵运行五档，只有需要定位误差门槛时才在代表性案例中细分。

采集器已取消自动生成 `bundle.zip`，`--no-archive`仅作为旧命令兼容参数。`run`默认保留参考配置、收敛轨迹及质量指标，但不保存完整FP64参考数组；参考计算和在线/离线验收仍完整执行。需要逐节点复查时显式加 `--save-reference-scores`；`--save-scores`独立控制被测解的保存。结果目录、日志和 `bundle_manifest.json`保留，需要传输时自行按需压缩；已有结果不会自动删除。

每档包含六种固定精度、半精度缩放、两种固定切换及自适应对照。新增 `fp32_switch`（前40轮FP32、随后FP64），与 `switch`（前10轮半精度、再30轮FP32、随后FP64）共享最后升到FP64的边界；两种切换均有不缩放/缩放1024对照。修改 `--switches` 时，FP32对照默认跟随最后FP64边界；`--fp32-switch-after` 可显式覆盖，偏离配对边界会记录在计划中。

`--adaptive-variants legacy,cached` 默认保留旧版与优化版。直接运行CLI的默认策略仍为legacy，便于复现旧行为：

- legacy：每次检查都对所有候选执行 `probe_repeats` 次完整一步。
- cached：同一检查点复用FP64残差检查的参考更新；缓存每精度的步时间以及每对精度的切换成本，不缓存误差。采集默认每10轮全搜索，每5轮仍检查原问题残差与当前精度的新鲜单步误差；若当前精度不合格，立即扩大搜索。
- cached的时间估计默认50轮后在下一次实际探测时刷新。缓存不跨solve/重复/图/B复用。
- 采集的成本策略默认要求预计收益至少5%才离开仍满足误差预算的当前精度；当前精度不合格时必须重新选，不受收益门槛阻拦。误差优先策略仍按候选顺序选第一个可行项。

下列命令在已激活的集群虚拟环境、库根目录运行，执行已有数值对照和环境/算子检查，不执行尚未实现的排名早停实验。每次使用新输出目录，不要求为本次规划更新重跑已有数值结果。正式GPU结果尚需目标机器验证，本地CPU测试只能证明行为与采集链路。

```bash
python -m applications.pagerank.collect_experiments --stage cpu --epsilons 1e-6,1e-3 --repeat 2 --output results/pagerank/quality_cpu_01
python -m applications.pagerank.collect_experiments --stage gpu-smoke --expected-triton-version 3.6 --output results/pagerank/quality_gpu_smoke_01
python -m applications.pagerank.collect_experiments --stage pr --matrix tests/data/amazon0601.mtx --epsilon 1e-6 --repeat 5 --max-iter 500 --expected-triton-version 3.6 --output results/pagerank/quality_pr_strict_01
python -m applications.pagerank.collect_experiments --stage ppr --matrix tests/data/amazon0601.mtx --epsilon 1e-6 --batch-sizes 1,8,32 --repeat 5 --max-iter 500 --expected-triton-version 3.6 --output results/pagerank/quality_ppr_strict_01
```

需要补充宽松档时，将上述PR/PPR命令改为 `--epsilon 1e-3` 并使用新输出目录，其他参数保持一致。若两档都尚未运行，可一次指定 `--epsilons 1e-6,1e-3`。默认算法与完整策略组合下，单图5次重复的严格档为PR 110次、PPR 660次完整求解；两档合计PR 220次、PPR 1320次。

可调参数：`--adaptive-probe-interval`（默认2×check_every，必须对齐检查周期）、`--adaptive-timing-refresh-interval`、`--adaptive-min-gain`。`--adaptive-variants cached`只保留优化版；正式对照建议保留二者。默认算法仍为 `legacy_segbin` / `csr_row_panel`，没有增加RAW依赖。

汇总新增 `epsilon_l1`、`residual_threshold`、`policy_variant`、`adaptive_probe_strategy`、`failure_class` 及各类探测计数。`adaptive_profile_ms`是solve内的探测/选择/切换子计时；共享FP64参考在在线检查中计算，完整成本始终包含于 `solve_wall_ms`，不可只凭profile占比宣称加速。旧数据缺少新计数字段时记为空，不伪造为零。

单个summary可用 `--baseline-probe-strategy legacy` 指定旧自适应基线；采集器已按quality、operator、scale分别生成旧版/新版和FP32/FP64对照。`MAX_ITER`表示该质量档的数值未达标，仍保留数据并继续采集，不给予有效加速比；执行异常另行标记。

完整实现说明、调参消融及复测步骤见工作区 `PageRank应用创新/PageRank_多档质量与自适应探测优化实施及复测_20261207.md`。下文2026-12-05的逐检查点全候选探测描述对应legacy。

## 2026-12-06 集群回传结果修复

同日入口审计补充：GPU 采集阶段现在默认验证实际加载的 Triton 属于当前 Python 环境的 FlagTree；不是仅检查安装列表。wheel 安装核对入口和 FlagTree 标识文件的 RECORD 哈希，editable 安装核对源码归属。可以追加 `--expected-triton-version 3.6`，版本或环境不符就在 JIT 前失败。直接 PageRank GPU `run/smoke` 也检查 FlagTree 身份；直接 pytest 可用 `--require-flagtree --expected-triton-version 3.6` 在测试收集前检查，防止环境错误变成全 skip。

```bash
python tools/run_pagerank_experiments.py --stage gpu-smoke --expected-triton-version 3.6 --output results/pagerank/flagtree36_smoke_03
```

两处 SpMM 条件表达式保留为等价兼容写法：官方 Triton 3.6 已支持原来的 constexpr `max`，此次改动不是修复 3.6 缺陷，不改变累加精度或循环步长。入口审计范围、3.6 源码依据及完整复测命令见工作区 `PageRank应用创新/PageRank_入口环境审计与FlagTree36复测_20261206.md`。同步源码时包括 `tools/ci/flagtree_environment.py` 和 `tools/ci/pytest_flagtree.py`。

此次回传 GPU 数据在预热阶段遇到解释器、驱动查找及 SpMM 编译问题，没有形成有效的大图精度/性能对比。CPU 小图 40 条应用求解达标，另有 4 个空图测试触发旧版 Torch 的空索引步长要求。详细证据、结论边界和后续命令见工作区 `PageRank应用创新/PageRank_集群测试分析与修复及后续实验_20261206.md`。

采集器现在保留 `sys.executable` 原路径，避免 POSIX 虚拟环境的 Python 符号链接被解析为系统解释器；GPU 环境检查会真正编译、启动原生 Triton 内核并验证结果。PyTorch CPU 后端显式构造单位步长的空 CSR 索引；SpMM panel 内核使用整数条件表达式生成编译期循环步长。失败异常进入采集日志，运行快照增加算子源码哈希，且只读取本仓库的 Git 信息。

先运行下列两个阶段，两者通过后再运行大图 `pr` / `ppr`。结果目录每次换新名称：

```bash
python tools/run_pagerank_experiments.py --stage cpu --repeat 2 --output results/pagerank/fix_cpu_02
python tools/run_pagerank_experiments.py --stage gpu-smoke --output results/pagerank/fix_gpu_smoke_02
```

检查 `bundle_manifest.json` 中所有命令是否通过，并确认 `gpu_environment.json` 的 `triton_smoke.status` 为 `PASS`。环境探针通过只证明基础编译/启动可用，算子专用编译和数值验收由 GPU pytest 与非空图 smoke 完成。不要用算法列表成功或空图成功代替这一步。本地 CPU 回归不能代替目标 CUDA/DCU 环境复测。

**求解器不依赖 FlagSparse 内部实现。** `pagerank.py` 只调用 `SparseProduct.apply(rhs, out=...)` 和原问题检查器。FlagSparse 的算法名、公共 prepare/run 调用、索引和设备处理都在 `backends/flagsparse_backend.py` 中。算法优化后重新做接入回归；不需要在 PageRank 公式中添加算法分支。

## 统一采集测试结果（2026-12-05）

需要把测试数据交回分析时，优先用收集器。它顺序调用本文已有命令，保存逐命令日志、参数、退出码、pytest XML 和原始结果；失败案例保留并继续收集。当前版本不再自动生成 `bundle.zip`，结果清单仍名为 `bundle_manifest.json`。默认仅执行 CPU 小图验证。

```bash
python -m applications.pagerank.collect_experiments --stage cpu --output results/pagerank/collect_cpu_01
python -m applications.pagerank.collect_experiments --stage gpu-smoke --output results/pagerank/collect_gpu_01
python -m applications.pagerank.collect_experiments --stage pr --matrix tests/data/amazon0601.mtx --repeat 5 --max-iter 500 --output results/pagerank/collect_pr_01
python -m applications.pagerank.collect_experiments --stage ppr --matrix tests/data/amazon0601.mtx --repeat 5 --max-iter 500 --batch-sizes 1,8,32 --output results/pagerank/collect_ppr_01
```

`--stage all` 串行执行各阶段；`--dry-run` 只保存计划、不执行；`--spmv-alg` / `--spmm-alg` 支持指定算法、`auto/default` 或 `all`。默认显式使用 `legacy_segbin` / `csr_row_panel`；全算法扫描不自动排除 RAW 路线。每次换新目录，实验期间不修改源码。`--weighted` 仅与 `--matrix` 配合，manifest 保留各图自己的权重约定。

收集器现在默认包含固定精度、缩放、固定切换，以及有/无缩放的 `adaptive_error` / `adaptive_cost` 对照。`--skip-adaptive` 仅用于排查旧基线；`--policy adaptive_error` 或 `adaptive_cost` 可筛选自适应组，固定对照仍保留。详细说明见工作区 `PageRank应用创新/PageRank_自适应混合精度实现与集群交付_20261205.md`；此前答疑手册的“尚未实现”描述是本次扩展前的状态。

## 自适应精度与源码部署

`adaptive_error` 在每个检查点对同一状态探测各候选的完整一步，要求每列 `eta_p <= theta*rho`，按显式候选顺序选第一个可行精度。`adaptive_cost` 在相同可行集合中最小化 `step_ms + switch_ms / horizon`，包含状态转换/缓冲分配的切换成本。FP64 必须存在作为初始状态和明确回退；没有可行候选时回退也不能跳过原问题最终验收。

探测不推进正式迭代；原问题参考、候选试算、计时同步、选择和实际切换全部计入 `solve_wall_ms`。`adaptive_profile_ms` 是其中的子计时，不能重复相加。所有候选提前绑定，准备/JIT 费用在 setup 中报告。实际内核累加类型仍不能从精度名称推断。

```bash
python -m applications.pagerank run --synthetic tiny4 --backend torch --policy adaptive_error --adaptive-candidates fp32,fp64 --epsilon 1e-10 --repeat 2 --output results/pagerank/adaptive_cpu_error_01
python -m applications.pagerank run --matrix tests/data/amazon0601.mtx --operator spmv --alg legacy_segbin --checker-alg legacy_segbin --policy adaptive_cost --adaptive-candidates fp16_fp32,bf16_fp32,fp32,fp64 --adaptive-theta 0.05 --adaptive-probe-repeats 2 --scale 1024 --repeat 5 --max-iter 500 --output results/pagerank/adaptive_gpu_cost_01
```

新增输出 `adaptive_decisions.jsonl/.csv` 保存逐列 eta/rho、候选可行性、T/C、选择理由和实际切换。`precision` 为初始精度，实际过程看 `policy_kind`、`precision_steps`、`final_precision`。中途发生 Python/内核异常时，已完成的检查点与决策仍会保存。日志落盘在成功求解计时之外。

若报 `No module named applications.pagerank.collect_experiments`，先检查当前仓库是否存在该文件；源码缺失不能靠安装 GPU 依赖或修改 PYTHONPATH 修复。需同步整个应用目录及 `tools` 入口。同步完成后，下面入口从脚本位置寻找仓库，支持任意启动目录：

```bash
python /path/to/FlagSparse/tools/run_pagerank_experiments.py --stage cpu --output /path/to/new-results
```

正式执行仍须使用正确的目标 Python 环境。多设备下，应用 `--device` 与默认设备的 GPU pytest 范围应分别核对。

## 1. 从哪个目录、用哪个环境执行

所有命令在 **FlagSparse-main 仓库根目录** 执行。输出目录必须不存在或为空，重复实验请换目录，程序不会静默覆盖旧结果。

CPU 图处理/参考需要 NumPy、SciPy；测试需要 pytest。真实求解器的 CPU 验证还需要 CPU torch。FlagSparse 运行使用目标 CUDA/DCU 节点已经配置好的 torch、Triton/FlagTree 和驱动环境，不用 CPU 示例环境代替 GPU 环境。

```bash
python -m pip install -r applications/pagerank/requirements-cpu.txt
python -m pip install -e . --no-deps --no-build-isolation
python -m applications.pagerank --help
```

第二行将当前库加入所用解释器的搜索路径。要求已有 setuptools/wheel，GPU 依赖需由环境提供。CPU `audit/reference` 无需安装 FlagSparse 或 torch。也可以使用当前 Python 环境中的其他 FlagSparse 包。实际路径记录在 backend.jsonl 的 environment.flagsparse_import_path，请留意当前目录中同名文件的遮蔽。

本次开发已建立工作区独立环境 `../.venv-pagerank`，包含 CPU torch、SciPy，并继承现有 pytest。在本机 PowerShell 可将命令中的 `python` 换成：

```powershell
& '..\.venv-pagerank\Scripts\python.exe' -m applications.pagerank --help
```

这是 CPU 验证环境，不是已配置好的 FlagSparse GPU 环境。

## 2. 先检验代码与数据

不依赖GPU的测试：

```bash
python -m pytest -c applications/pagerank/pytest.ini applications/pagerank/tests/cpu -q
```

实际 torch 求解器在CPU上的测试：

```bash
python -m pytest -c applications/pagerank/pytest.ini applications/pagerank/tests/solver_cpu -q
```

全部应用测试（设备不具备条件时，GPU模块明确skip）：

```bash
python -m pytest -c applications/pagerank/pytest.ini applications/pagerank/tests -q
```

GPU接入测试必须在目标环境运行；**全部skip不代表GPU通过**。测试覆盖六精度、空行、不同RHS、别名拒绝、SpMM B=1/8/7/33、尾列及PPR单步对照：

```bash
python -m pytest -c applications/pagerank/pytest.ini applications/pagerank/tests/gpu -q
```

审计本地两张开发图，并独立计算小图参考：

```bash
python -m applications.pagerank audit --manifest applications/pagerank/configs/graphs_local.json --output results/pagerank/audit_local
python -m applications.pagerank reference --config applications/pagerank/configs/pr_cpu_smoke.json --output results/pagerank/reference_tiny
python -m applications.pagerank reference --matrix tests/data/amazon0601.mtx --output results/pagerank/reference_amazon
```

输入约定：MTX中的 `A[i,j]` 默认为 i→j；生成 `P=(D^-1 A)^T`，dangling 来自原邻接的出度。`--orientation col_to_row` 可显式指定另一种输入约定。默认无权图，保留非负权重时加 `--weighted`。负权、复数、非方阵、NaN/Inf明确拒绝；对称MTX仅展开一次，矩阵shape中的孤点保留。

## 3. 选择 FlagSparse 算法：默认、指定、全部

`--operator` 选择应用使用的乘法形式：

| 选项 | 实际调用 | 用途 |
|---|---|---|
| `spmv` | CSR SpMV | 普通PageRank |
| `spmm` | CSR SpMM；B=1仍是二维SpMM | 批量个性化PageRank |
| `columnwise_spmv` | 逐列调用CSR SpMV，打包和回填成本计入执行 | 与同一批PPR的SpMM对照 |

`--alg` 的语义：

| 选项 | 行为 |
|---|---|
| `auto` 或 `default`，未指定时也是auto | 原样使用FlagSparse库的默认路线，不被profile悄悄改成另一算法 |
| `legacy_segbin` 等名字 | 只请求这个算法 |
| `row_tile,row_vector` 等逗号列表 | 各算法分别运行，不根据结果选最快后隐藏其余结果 |
| `all` | 枚举该算子的全部公开注册算法；逐项记录支持、执行错误或数值失败，不只挑当前dtype支持者 |

查看运行版本的注册名称：

```bash
python -m applications.pagerank algorithms --operator spmv --device cuda:0
python -m applications.pagerank algorithms --operator spmm --device cuda:0
```

列表是支持声明，不能代替真实设备运行。部分算法有硬件或编译依赖；注册存在并不保证当前设备可用。

先用 `smoke` 验证乘法API。它复用同一product，以不同输入对照CPU对已量化输入的FP64乘法，检查输出身份和输入不变；保存原始输入误差与量化输入误差。其调用墙钟仅作接入诊断，不是正式kernel性能成绩。

```bash
python -m applications.pagerank smoke --synthetic tiny4 --operator spmv --alg auto --precisions fp32,fp64 --output results/pagerank/smoke_mv_auto
python -m applications.pagerank smoke --synthetic tiny4 --operator spmv --alg legacy_segbin --precisions all --output results/pagerank/smoke_mv_segbin
python -m applications.pagerank smoke --synthetic tiny4 --operator spmv --alg all --precisions fp32,fp64 --output results/pagerank/smoke_mv_all
python -m applications.pagerank smoke --synthetic tiny4 --operator spmm --alg csr_row_panel --precisions all --personalization random --batch-sizes 1,8,7,33 --output results/pagerank/smoke_mm_panel
python -m applications.pagerank smoke --synthetic tiny4 --operator spmm --alg all --precisions fp32,fp64 --batch-sizes 8 --output results/pagerank/smoke_mm_all
```

`--algorithm-config` 接受JSON对象，仅允许配一个显式算法；不允许配auto/all，以免参数被忽略或对不同算法含义不一致。复杂参数建议写到后端profile，应用示例见 `backends/profiles/controlled_v1.json`。profile仅提供匹配算法的配置，不改变 `--alg auto` 的含义。

## 4. 运行完整 PageRank 链路

首次建议从小图、常规精度开始：

```bash
python -m applications.pagerank run --synthetic tiny4 --operator spmv --alg legacy_segbin --precisions fp32,fp64 --repeat 2 --output results/pagerank/pr_tiny
```

真实Amazon图，指定/默认/全算法都能通过同一入口选择：

```bash
python -m applications.pagerank run --matrix tests/data/amazon0601.mtx --operator spmv --alg auto --precisions fp32,fp64 --output results/pagerank/pr_amazon_auto
python -m applications.pagerank run --matrix tests/data/amazon0601.mtx --operator spmv --alg legacy_segbin --precisions all --output results/pagerank/pr_amazon_six
python -m applications.pagerank run --synthetic tiny4 --operator spmv --alg all --precisions fp32,fp64 --repeat 1 --output results/pagerank/pr_tiny_all
```

全算法扫描建议先小图、再真图。不同算法可能累加精度不同；所有记录保留请求路线、可获得的解析路线和精度声明，未知实际累加分支不会伪装成已验证。`--checker-alg` 单独控制在线FP64检查器，默认auto；候选算法的配置不会传给检查器。

没有GPU环境时，可以先用CPU诊断后端走完同一solver与结果链路：

```bash
python -m applications.pagerank run --config applications/pagerank/configs/cpu_demo.json --output results/pagerank/cpu_demo --save-scores
```

`--backend torch --device cpu` 仅支持FP32/FP64稀疏CSR，不将大图转稠密，也不在FlagSparse失败时自动接管。CPU成绩标为 `CPU_SOLVER`，不能冒充GPU性能。

## 5. 批量 PPR：相同查询比较 SpMM 与 SpMV

普通PR默认均匀初值和均匀v；PPR默认固定种子查询，所有迭代使用相同V。`--personalization random` 构造不同的、归一化的概率列；随机仅发生在输入生成时，之后rank由迭代更新。固定seed保证不同B使用同一查询序列的前B列。`--seed-nodes` 按图的ID规则解释：MTX默认1based，内置图默认0based。

```bash
python -m applications.pagerank run --matrix tests/data/amazon0601.mtx --operator spmm --alg csr_row_panel --precisions fp32,fp64,fp16_fp32,bf16_fp32 --personalization random --batch-sizes 1,8,32 --seed 42 --output results/pagerank/ppr_pair/spmm
python -m applications.pagerank run --matrix tests/data/amazon0601.mtx --operator columnwise_spmv --alg legacy_segbin --precisions fp32,fp64,fp16_fp32,bf16_fp32 --personalization random --batch-sizes 1,8,32 --seed 42 --output results/pagerank/ppr_pair/spmv
```

两种方式采用相同查询、初值、检查周期和整批终止规则；全部列满足原问题残差才通过。逐列SpMV的连续缓冲打包、回填包含在其执行时间里。B较大时CPU/GPU内存也会增长，OOM保留为失败记录。

也提供成对配置：`ppr_spmm_fixed.json` 与 `ppr_columnwise_spmv_fixed.json`。这两份默认使用小图随机查询，除实验ID和乘法形式之外配置相同；真实图使用上面的命令或修改manifest。

## 6. 低精度、混合精度和固定切换

| 名称 | P/RHS | 乘法输出 | 持久状态 |
|---|---|---|---|
| fp64 | FP64 | FP64 | FP64 |
| fp32 | FP32 | FP32 | FP32 |
| fp16_fp16 | FP16 | FP16 | FP32 |
| fp16_fp32 | FP16 | FP32 | FP32 |
| bf16_bf16 | BF16 | BF16 | FP32 |
| bf16_fp32 | BF16 | FP32 | FP32 |

输入/输出类型不等于累加类型；后者由具体实现决定并单独记录。

以下为先低精度、10轮后FP32、40轮后FP64的完整求解。若提前通过质量检查，会直接结束；切换不会重新初始化rank。

```bash
python -m applications.pagerank run --matrix tests/data/amazon0601.mtx --operator spmv --alg legacy_segbin --start-precision fp16_fp32 --switches 10:fp32,40:fp64 --scale 1024 --output results/pagerank/pr_switch
python -m applications.pagerank run --synthetic tiny4 --backend torch --device cpu --start-precision fp32 --switches 10:fp64 --scale 1024 --repeat 1 --output results/pagerank/cpu_switch
```

`--scale` 使用 `z=s*r`，更新与残差都使用对应尺度；默认1。`--scale n` 是显式实验选项，不保证适合所有图，尤其尖峰PPR可能溢出。发现非有限值会记录失败，不悄悄归一化或改精度。FP64阶段的矩阵和V来自原始母版，状态升级后继续迭代。

默认α=0.85，目标L1误差 `1e-6`，每5轮检查，最多200轮。可用 `--alpha --epsilon --check-every --max-iter` 修改；所有对照需使用同一质量协议。默认初值检查可返回0轮；`--no-initial-check` 必须对整组实验一致使用。

## 7. 输出、计时和结果解读

每次运行保存：

- `run.json`、`environment.json`、`tracked_changes.patch`、`application_source.zip`：配置、代码指纹、依赖、设备与工作树身份；归档本次应用源码，指定profile时另存其快照。
- `graphs.json`、`queries.json`、`references/*.json`：来源、处理规则、图/查询哈希、独立参考配置和收敛残差。`run`默认不写完整参考数组，显式加 `--save-reference-scores`才保存 `references/*.npy`；独立的 `reference`子命令仍导出完整参考解。
- `backend.jsonl`：逐case的公共路线报告、精度声明和准备开销。实际累加精度无法独立证明时为unknown。
- `application.jsonl` / `application.csv`：每次求解的时间、轮数、误差、残差、质量、失败状态和切换记录。
- `checkpoints.jsonl`、`ppr_columns.jsonl/csv`：检查点轨迹与逐列质量；某列失败不伪造其他列的状态。
- `failures.jsonl`：实际错误及traceback。启动环境失败写 `startup_failure.json`。
- `solutions/`：加 `--save-scores` 时保存概率尺度的最终分数。
- `run_timing.json`：整条命令墙钟和代码是否在运行期间变化。

`solve_wall_ms` 包括RHS转换、乘法、PR更新、检查、同步、切换和输出尺度还原；setup、CPU独立参考、最终离线复核另计。`setup_plus_first_solve_ms` 是准备加第一遍求解，不冒称隔离进程测出的冷启动时间。`smoke` 是正确性接入诊断，不能作为正式性能结论。

| 状态 | 意义与下一步 |
|---|---|
| PASS | 在线停止和独立离线质量均通过 |
| MAX_ITER / QUALITY_FAIL | 质量未达标；查看残差/误差，低精度可能停滞，不自动说明程序实现有bug |
| NONFINITE | 产生NaN/Inf；先查缩放范围和精度，再查看输入/算子 |
| UNSUPPORTED | 已确认不满足该后端/算法/类型请求，无替代路线 |
| ERROR | 参数、环境、编译或执行故障，保留traceback；注册支持不代表执行成功 |
| OOM | 资源不足；保留case，按图/批宽/精度副本分析 |

退出码0：至少有成功case，且没有错误/质量失败；全算法扫描中的已确认UNSUPPORTED仍保留但不单独导致失败。退出码2：配置/环境/运行/质量失败，或显式请求不支持、没有成功case、运行时代码发生变化。`--fail-fast` 在首个出现非PASS的case结束后停止后续扫描；该case已完成的重复仍保留。

汇总同一算子的FP32基线：

```bash
python -m applications.pagerank summarize --input results/pagerank/pr_amazon_six --output results/pagerank/summary_pr
```

以逐列SpMV的FP32作为成对PPR基线：

```bash
python -m applications.pagerank summarize --input results/pagerank/ppr_pair --baseline-mode columnwise_spmv --baseline-alg legacy_segbin --baseline-precision fp32 --output results/pagerank/summary_ppr
```

如已安装matplotlib，加 `--plots` 导出时间柱状图和残差轨迹的PNG/SVG。默认输出 `summary.csv/json/md`。只对图、查询、质量/检查协议、代码和环境身份匹配，且所有登记重复均通过的case计算中位时间加速比；不完整记录或基线有歧义时显示N/A，失败覆盖始终保留。CPU只生成诊断比较。

正式论文实验还需要冻结未用于调参的测试图、在目标GPU运行、统计真实精度/性能和平台差异。当前代码和CPU测试通过不等于这些实验成绩已经取得；真实GPU能力以该节点实际执行的smoke、pytest与run结果为准。

## 8. 文件维护边界

| 文件 | 责任 |
|---|---|
| graph_loader.py / inputs.py / reference.py | CPU数据、固定输入和独立数学参考 |
| interfaces.py / models.py | 稳定计算协议与数值数据结构 |
| pagerank.py / precision_policy.py | 迭代、停止、缩放和精度调度 |
| columnwise_product.py | 与厂商无关的逐列乘法组合 |
| checkers.py | 原问题在线检查，不了解FlagSparse内部 |
| backends/flagsparse_backend.py | 唯一调用FlagSparse公共API的适配实现 |
| config.py / benchmark.py / results.py | 配置、装配、时间边界、输出和配对 |

改算法时优先运行应用GPU契约测试；改求解状态机时运行solver_cpu；改数据规则时运行cpu图/参考测试。注册列表与实际运行失败都要记录，不能为了测试通过静默切换算法。
