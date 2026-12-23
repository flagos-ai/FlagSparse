# CUDA 容器测试作业

## 已分配 A800 计算节点上的 CSR SpMV non 全测

在计算节点宿主机的项目根目录执行以下命令。脚本自动加载容器、LLVM 和 vpy。

```bash
bash tools/run_cuda_csr_non.sh full
```

本轮使用实数 CSR、non 和 int32 索引。结果集中保存在
`slurm_results/csr-non-*-full.*/`。查看顶层 `status.tsv` 可确认各阶段的退出码，
子目录保留 `launch.log` 和 `data/`。任一阶段失败时仍继续收集后续对照和轨迹，
最后返回非零。具体原因以各阶段的日志、数值状态和覆盖率为准。

1. `check` 检查 731 个用例。新增的 357 个用例覆盖 51 个算法 × 7 种精度。
   每个用例检查 V1 和 V2 的重复调用、缓存命中、输入输出地址更换和跨流执行。
2. `regular` 顺序为 JIT、V1、V2，`mixed` 顺序相反。所有模式都运行全部算法，
   包括 12 个 TLE Raw。以种子 2026 在 CPU 上生成 FP64 向量，再转成所需精度。
   每种模式在相同计时范围内单独测试 FlagSparse 和 cuSPARSE C API。
3. `dispatch` 对 ecology1、neos3、pkustk13、Stanford、wiki-Talk、mip1、
   filter3D、wave、cage12、net150 逐一执行 7 种精度。先在同一进程中轮换三种
   启动模式，再用独立进程执行 Nsight Systems，每组记录 12 次调用。
   `--timeout 3600` 限制每个子进程的运行时间。容器需要可执行的 `nsys`。

### 启动模式和结果解读

- 默认启用原始 JIT。单独测试时可在命令前设置
  `FLAGSPARSE_CUDA_CSR_LAUNCH=v1` 或 `FLAGSPARSE_CUDA_CSR_LAUNCH=v2`。
  V1 缓存各阶段编译后的启动器。V2 在复用输出的公开调用中进一步减少分派，
  为 21 个固定单核路径预绑定参数，其余 30 个按阶段复用。涉及工作队列、部分和、
  分桶等临时数据的路径仍逐次分配和计算。只在 CUDA Triton 3.6 的适用路径启用。
- `results.csv` 中的 `cuda_launch_mode` 记录请求模式。查看 `cuda_prebound_hits`、
  `cuda_stage_hits`、`cuda_launch_hits`、`cuda_launch_fallbacks` 和 `cuda_launch_reason`
  确认实际执行路径。统计包含首次调用、预热和正式 Event 采样，排除独立的诊断过程。
- `speedup_vs_vendor` 要求双方数值均通过，`strict_speedup_vs_vendor` 还要求计算精度一致。
  `raw_speedup_vs_vendor` 可包含数值失败的计时，仅供诊断。原生不支持的组合保留 SKIP。
  `cupy_fp64_ms` 和 `legacy_internal_ms` 分别给出旧版 CuPy FP64 和 mixed JIT 内层计时对照。
- `dispatch` 的 `data/timer_controls.csv` 记录同一 cuSPARSE 计划在两种同步方式下的前后对照，
  以及 mixed JIT 的内外层计时与输出分配对照。`timings.csv` 是未开启 profiler 的耗时，
  `dispatch.csv` 是逐次轨迹，`overview.csv` 汇总两者。用 `host_sync_count`、
  `host_sync_us` 和 `h2d_16b_count` 检查同步及 16 字节主机到设备复制。
  轨迹可能改变时序，正式加速比使用未开启 profiler 的样本。

### 单独运行

在项目根目录用 Bash 依次执行。每条命令直接使用当前计算节点的 GPU，
自动进入容器并检查 FlagTree。各阶段在 `slurm_results/csr-non-*` 下使用独立目录，
保留 `launch.log` 和 `data/`。同一张卡上请串行运行。

```bash
export FLAGSPARSE_RUN_ROOT=/data01/run01/scwb320/exp_tmp
bash tools/run_cuda_csr_non.sh check
bash tools/run_cuda_csr_non.sh regular
bash tools/run_cuda_csr_non.sh mixed
bash tools/run_cuda_csr_non.sh profile
```

- `check` 执行真实 GPU 正确性回归并写入 `data/accuracy.xml`。所选用例跳过也会返回失败。
  逐一检查 12 个适用于 non 的 TLE Raw 算法与 7 种实数输入输出组合，
  额外覆盖两种 NNZ 方案、两种预取深度、空行、长行、跨步输出和多轮调用。
- `regular` 测 FP32、FP64，`mixed` 测 FP16 和 BF16 各自同精度输出及 FP32 输出，
  以及 FP32 输入、FP64 计算和输出。矩阵和向量的输入精度相同。
  两组都对 `MATRIX_DIR` 下全部 `.mtx` 执行 51 个算法，列索引和行指针均为 int32，
  每项预热 10 次，采样 50 次。每次运行所需的计划、初始化、转换和归约保留在计时内。
  `data/manifest.json` 给出清单，`data/{regular,mixed}/non/results.csv` 是明细，
  `data/summary.json` 检查漏行、重复、分派、精度、计时和 Raw 编译身份。
  regular 要求每个矩阵都具备通过正确性验证的原生 cuSPARSE FP64 基线。
- `profile` 单独运行 Nsight Systems，对 roadNet-TX、filter3D、neos3、mip1 的
  6 个算法和全部 7 种精度各捕获 5 次，关闭 vendor。检查 `data/overview.csv`、
  `data/kernels.csv` 和 `data/dispatch.csv`，保留原始报告及 SQLite。

上面的性能命令启用 `--cuda-csr-public`。普通和混合精度使用同一个外层 Event 采样器，
都复用预先分配的输出。cuSPARSE 使用独立进程的 Generic C API，准备 descriptor 和 workspace
的耗时在采样外。旧版 regular 默认使用 CuPy，历史记录和新结果应分组分析。

`ms = process_cpu_ms + gpu_ms`。当 GPU 追上主机时，Event 间隔可能包含等待提交的时间。
`host_submit_ms` 和 `vendor_host_submit_ms` 单独测量设备排空后主机调用至返回的时间，
包含调用内同步，可能与 GPU 工作重叠，不能从 `ms` 直接扣除。
`dispatch.csv` 通过 NVTX 和 CUPTI 关联每次提交的 kernel。用 `kernel_union_us`
查看 kernel 活跃时长，用 `gap_us` 查看单次调用内的 kernel 间隙，
用 `previous_run_gap_us` 查看相邻调用间隙。内存操作、同步和分析器本身都会影响这些间隙。
采集标为 `PARTIAL` 时要同时检查 `issues` 和 `trace_warnings`。

迁移后的 A800 环境请直接看[存储迁移后在 A800 上运行](#存储迁移后在-a800-上运行)，其中包含副本检查、环境配置、编译验证和提交命令。

统一使用 `tools/run_cuda_tests.sbatch`，无需每个算子复制环境脚本。
在 **库根目录** 提交，Slurm 分配计算节点后依次执行：

1. 登录 Bash 初始化模块环境，`module load apptainer/1.2.4`。
2. `apptainer exec --nv --cleanenv`（无该命令时使用 singularity）。默认绑定 `/data`、库目录及 venv。设置 `FLAGSPARSE_RUN_ROOT` 时，将新目录挂到原位和容器内的 `/data/home/scwb320/run`、`/data/run01/scwb320`，省去 `/data` 父挂载及重复子目录挂载。
3. 在容器中加载可见的 LLVM 环境脚本，恢复显式 `CLANG`，再激活指定 venv。
4. 设置 `TRITON_LIBCUDA_PATH=/usr/local/cuda/compat/lib.real`；设置 PYTHONPATH 优先导入本库源码。
5. 使用激活环境的 Python 运行原测试入口，不安装依赖、不改变测试计时或默认算法。

未设置 `FLAGSPARSE_RUN_ROOT` 时，默认镜像是 `$HOME/run/images/flagtree.sif`。无需先执行交互式 `env1.sh`，也无需在登录节点激活 venv。
venv 选择顺序为 `--venv`、`FLAGSPARSE_VENV`、已激活的 `VIRTUAL_ENV`，最后使用原默认路径 `/data/home/scwb320/run/gcx/vpy`；未设置环境变量时仍可直接运行原命令。
venv 应已基于镜像 Python 创建，且已具备测试依赖；脚本不创建或修复 venv。
venv 校验比较目录身份，允许 `/data/home/...` 和 `/data/run01/...` 等软链接别名；
不要求激活脚本内保存的路径字符串与物理路径完全相同。
Slurm 的 `CUDA_VISIBLE_DEVICES` 显式传入 cleanenv 容器，不固定为 GPU 0。
包装脚本同时设置专用分配标记，runner 的 `--gpus` 此时表示**分配列表中的序号**：
默认 0 使用分配的第一张卡；申请两张卡后 `--gpus 0,1` 使用两张卡。
子进程保留对应物理编号或 UUID，在其单卡视图中使用 device 0。
未使用该包装脚本时，runner 原有 GPU 编号规则保持不变。

## 提交方式

```text
sbatch [调度资源参数] tools/run_cuda_tests.sbatch [环境/入口参数] -- [原测试参数]
```

默认资源为单节点、单任务、1 GPU、8 CPU、2 小时。分区、账户、内存未写死；
按集群要求在**脚本名之前**添加 `--partition=实际分区`、`--account=实际账户`、
`--mem=...`、`--time=...` 等。集群若使用其他 GPU 申请约定，应按管理员要求调整 `--gres`。
同一作业内算子顺序测试；性能比较不要在同一张 GPU 上并行启动多个作业。

### 六个算子的 quick 准确性

```bash
sbatch tools/run_cuda_tests.sbatch -- \
  --ops spmv_csr,spmv_coo,spmv_csc,spmm_csr,spmm_coo,spmm_csc \
  --phase accuracy --mode quick
```

只测试一个算子改为 `--ops spmv_csr`；更完整的准确性测试改为 `--mode normal`。
这是原 pytest 用例集合，包含已接入的 mixed 用例，不是仅测 mixed。

## 真实矩阵集：普通类型与 mixed 分开提交

先区分两种测试任务：

| 目的 | runner 参数 | 实际数据与输出 |
|---|---|---|
| 边界、接口、各算法准确性回归 | `--phase accuracy` | 原 pytest 用例；quick/normal 控制覆盖规模 |
| 真实 `.mtx` 矩阵准确性 **及** 性能 | `--phase performance --benchmark-input 路径` | 原 benchmark 逐矩阵计算 reference、检查结果并计时 |
| 两者都跑 | `--phase both --benchmark-input 路径` | 先 pytest，再矩阵 benchmark；两份结果分别查看 |

**测试真实矩阵不要只传 `--phase accuracy`。** `--benchmark-input` 是性能阶段的输入，
不是为所有 pytest 文件设置外部矩阵集。性能阶段也做正确性检查，不是只计时。
以下命令不使用 `--synthetic`，输入为指定目录中的 `.mtx`；`quick` 不表示只取一个真实矩阵。
请用独立目录放置本轮的 30 个矩阵，并在结果中核对覆盖数量及失败/缺失原因。

下文“普通/非 mixed”指使用 `--dtypes` 的已有同类型输入输出测试分支，
不是承诺每个算法的内部计算类型都与输入相同；原有 FP32→FP64 累加等策略保持不变。
四种半精度组合则使用 `--type-combos` 明确输入和输出，**不能同时传 `--dtypes`**。

### A. 普通 FP32/FP64：六算子、真实矩阵、全部适用非 TLE 算法

在库根目录执行，先将 `MATRIX_DIR` 改成真实路径。此处默认 `non`、int32、
SpMM row 布局和 N=32；厂商 baseline 启用。

```bash
MATRIX_DIR=/data/你的矩阵目录
sbatch --time=08:00:00 tools/run_cuda_tests.sbatch -- \
  --ops spmv_csr,spmv_coo,spmv_csc,spmm_csr,spmm_coo,spmm_csc \
  --phase performance --mode quick --benchmark-input "$MATRIX_DIR" \
  --benchmark-warmup 10 --benchmark-iters 50 \
  --benchmark-args "--dtypes float32,float64 --alg compare --ops non --index-dtypes int32 --timing" \
  --op-benchmark-args "spmm_csr=--layout row --exclude-tle" \
  --op-benchmark-args "spmm_coo=--layout row" \
  --op-benchmark-args "spmm_csc=--layout row"
```

这会分别进入六个原格式测试脚本；CSR SpMM 因显式 `--alg compare` 进入
`tests/test_spmm_csr.py`，而不是默认交付的 `tests/test_spmm.py`。
`compare` 枚举该 dtype/op/后端实际支持的算法，不重复运行 auto。
新 NNZ 均衡算法只声明半精度组合，因此**不会出现在这组 FP32/FP64 扫描中**。
本例排除 CSR SpMM TLE；要扫描包含 TLE 的原算法集合，去掉 `--exclude-tle`，
是否可运行仍取决于集群中 TLE 环境与算法自身的支持范围。

扩展普通测试：

- 复数也测：将 `float32,float64` 改为 `float32,float64,complex64,complex128`。
- A 的转置/共轭转置也测：将 `--ops non` 改为 `--ops all`。
- SpMM 两种存储布局：将三项 `--layout row` 都改为 `--layout all`。
- 两种索引：将 `--index-dtypes int32` 改为 `--index-dtypes int32,int64`。
- SpMM N 扫描：普通分支目前只接受单个 N，分别提交 `--dense-cols 8`、
  `--dense-cols 32`、`--dense-cols 128` 等作业；该参数加在三个 SpMM 的
  `--op-benchmark-args` 中，不要传给 SpMV。

普通分支当前不接受独立 `--op-b trans/conj` 扫描，也不能直接复制 mixed 分支的
N 逗号列表。普通算法是否支持某项能力与当前 benchmark 是否提供该 CLI 是两回事。

### B. 四种 mixed：六算子、真实矩阵、全部适用算法

| `--type-combos` 条目 | A 和 x/B | 计算/部分和 | 输出 |
|---|---|---|---|
| `float16:float16:float16` | FP16 | FP32 | FP16 |
| `float16:float16:float32` | FP16 | FP32 | FP32 |
| `bfloat16:bfloat16:bfloat16` | BF16 | FP32 | BF16 |
| `bfloat16:bfloat16:float32` | BF16 | FP32 | FP32 |

下面不添加 dtype 参数；SpMM 默认 N=32。mixed 注册扫描包含适用的新 NNZ 均衡算法，
本轮组合不包含 TLE。显式选择分支不会额外追加旧 q4 测试。

```bash
COMBOS=float16:float16:float16,float16:float16:float32,bfloat16:bfloat16:bfloat16,bfloat16:bfloat16:float32
MATRIX_DIR=/data/你的矩阵目录
sbatch --time=08:00:00 tools/run_cuda_tests.sbatch -- \
  --ops spmv_csr,spmv_coo,spmv_csc,spmm_csr,spmm_coo,spmm_csc \
  --phase performance --mode quick --benchmark-input "$MATRIX_DIR" \
  --benchmark-warmup 10 --benchmark-iters 50 \
  --benchmark-args "--type-combos $COMBOS --alg compare --ops non --index-dtypes int32 --indptr-dtypes int32 --timing" \
  --op-benchmark-args "spmm_csr=--op-b non --layout row" \
  --op-benchmark-args "spmm_coo=--op-b non --layout row" \
  --op-benchmark-args "spmm_csc=--op-b non --layout row"
```

矩阵路径相对库根目录，需在容器可见路径中。迁移后推荐使用 `"$FLAGSPARSE_RUN_ROOT/matrix"`。
SpMM 不指定 dense-cols 时使用默认 N=32。CUDA 厂商 baseline 保持启用；如要单独检查
FlagSparse，可在 `--benchmark-args` 中增加 `--no-vendor`。
扩展操作时将 `--ops non` 改为 `--ops all`，各 SpMM 的 op-b 改为 `non,trans,conj`。
资源时限仅为示例，请根据矩阵规模调整。

扩展 mixed 全操作/布局时，保持上述提交命令，把对应参数替换为：

```bash
  --benchmark-args "--type-combos $COMBOS --alg compare --ops all --index-dtypes int32,int64 --indptr-dtypes int32,int64 --timing" \
  --op-benchmark-args "spmm_csr=--op-b non,trans,conj --layout all --dense-cols 1,8,16,32,64,128,256" \
  --op-benchmark-args "spmm_coo=--op-b non,trans,conj --layout all --dense-cols 1,8,16,32,64,128,256" \
  --op-benchmark-args "spmm_csc=--op-b non,trans,conj --layout all --dense-cols 1,8,16,32,64,128,256"
```

这是**替换片段，不是独立命令**。CSR/CSC 中两项索引参数分别控制列/行索引及指针；
COO 的第二项对应第二个坐标数组。全组合乘积很大，先完成默认 non/N=32 扫描，
再按算子、操作或类型组合拆分提交；每次作业结果目录独立。

### C. 只测一个算子，或只测一个真实矩阵

上面两类命令都只需修改：

- `--ops spmv_csr`：仅测 SpMV CSR，同时删除三个 SpMM 专属的
  `--op-benchmark-args`。runner 会拒绝给未选中算子传参数。
- `--ops spmm_csc`：仅测 SpMM CSC，只保留它自己的 `--op-benchmark-args`。
- `--benchmark-input /data/矩阵目录/2cubes_sphere.mtx`：先单矩阵检查链路；
  确认后换回矩阵目录，不要用单矩阵结果代表整套矩阵性能。
- `--phase both --mode normal`：同一作业内额外运行完整 pytest 回归；
  dtype/type-combos 参数是 benchmark 透传，不会把 pytest 同步限制成这些类型。

例如，只检查一个真实矩阵上的 SpMV CSR 四组合：

```bash
sbatch tools/run_cuda_tests.sbatch -- \
  --ops spmv_csr --phase performance --mode quick \
  --benchmark-input /data/矩阵目录/2cubes_sphere.mtx \
  --benchmark-warmup 2 --benchmark-iters 5 \
  --benchmark-args "--type-combos float16:float16:float16,float16:float16:float32,bfloat16:bfloat16:bfloat16,bfloat16:bfloat16:float32 --alg compare --ops non --index-dtypes int32 --indptr-dtypes int32 --timing"
```

### D. baseline、准确性与结果怎么读

- 普通分支使用该脚本既有的同格式厂商适配；不要把它统一理解成直接 ctypes C API。
  实际 baseline 身份、可用性及原因以脚本输出/CSV 为准。
- 显式 mixed 分支接入直接 cuSPARSE Generic C API（此处是 CUDA 作业），
  baseline 在隔离子进程中测试。库不可用或组合不支持时记录原因，不据此跳过
  FlagSparse 算法；运行故障单独记录。脚本接通不等于所有 CUDA 版本/格式/操作均支持。
- 只测试 FlagSparse：在 `--benchmark-args` 追加 `--no-vendor`，仍检查准确性并记录自身耗时，
  此时没有可计算的厂商加速比。检查 baseline 时不要带该开关。
- mixed 正确性 reference 使用**先量化为目标输入类型的数据**，在 CPU SciPy/FP64 上计算，
  再按目标输出类型比较，沿用共享容差；不是用 cuSPARSE 的输出充当唯一正确答案。
  普通分支沿用各脚本已有 reference，具体身份以输出为准。
- 真实矩阵转 FP16 时可能超出表示范围；mixed CSV 会记录输入、reference、输出的非有限值。
  这类 FAIL 要与有限值计算误差区分，不通过缩放原矩阵或放宽容差掩盖。
- 查看每算子的原始 `performance.csv` 及日志，核对矩阵名、算法、类型/四元组、操作、
  layout/N、索引、正确性状态、耗时、vendor 状态和原因。mixed 有效加速比为
  `vendor_ms / ms`，FlagSparse FAIL 与有效耗时分别保留。
- `summary.csv` 等交付汇总有自身筛选口径，不能替代 compare 扫描明细，尤其不能用它
  推断“所有算法、30 矩阵都通过”。分析算法最优表现时固定测试条件逐矩阵选最快，
  保留准确性状态，并报告覆盖数。
- 计时仍走原 main 入口；显式 mixed 的完整测量与 `--timing` 诊断分开，
  `ms=process_cpu_ms+gpu_ms`，分段诊断不替换加速比分母。

### 直接测试单算法及配置

```bash
sbatch tools/run_cuda_tests.sbatch --entry tests/test_spmv_csr.py -- \
  --synthetic --type-combos float16:float16:float32 \
  --alg csr_nnz_tile_reduce --ops non \
  --config '{"block_nnz":128,"reduce_block_size":256}' \
  --warmup 10 --iters 50 --timing --csv-csr spmv_nnz_smoke.csv
```

直接 benchmark 模式仍需自行指定唯一 CSV 路径，避免多个作业覆盖同名 CSV。
测试参数逐个传递，不使用 eval；含空格的 `--benchmark-args` 和 JSON 保持引号。

## 路径、日志与退出状态

环境路径可通过脚本参数覆盖，例如：

```bash
sbatch /data/path/FlagSparse-main/tools/run_cuda_tests.sbatch \
  --repo /data/path/FlagSparse-main \
  --image /data/path/flagtree.sif \
  --venv /data/path/vpy \
  --libcuda /usr/local/cuda/compat/lib.real -- \
  --ops spmm_csr --phase accuracy --mode quick
```

- 库目录选择顺序：`--repo`、`FLAGSPARSE_REPO`、当前目录（含 runner 时）、`SLURM_SUBMIT_DIR`。交互式 job 中先 cd 进库再用 bash 启动即可；旧脚本可显式传 `--repo "$PWD"`，避免申请 job 时的提交目录覆盖当前目录。
- 从其他目录提交且该目录不含库时，应设置 `--repo`（或 `FLAGSPARSE_REPO`），因为 Slurm 会复制脚本，无法从脚本自身位置推断源库。
- Slurm 输出：提交目录下 `flagsparse-JOBID.out/.err`，可用 sbatch `--output/--error` 覆盖。
- 作业日志与可复现命令：库内 `slurm_results/JOBID/launch.txt`、`test.log`。
- 默认 runner 结果：`slurm_results/JOBID/results/`；显式 `--results-dir` 优先。
- Triton 缓存：`slurm_results/JOBID/triton_cache/`，避免不同作业争用；JIT/warmup 仍由原入口处理。
- Python 的非零退出状态通过管道传给 Slurm；作业成功不代表所有精度结果 PASS，仍需看 JSON/CSV。
- 不要在该目录测试时清理对应作业缓存；作业结束后按需要归档结果并清理缓存。

本地的语法检查与模拟启动测试无法验证实际挂载、GPU 和调度资源，以下步骤请在集群执行。

## 存储迁移后在 A800 上运行

### 1. 登录节点检查副本

本节的命令在宿主 Bash 中执行。当前 `~/run` 指向 `exp_tmp` 的上级。新存储启用后，替换下文的根目录，再执行配置块并重新创建 `runner`。已展开的环境变量和数组不会自动更新。

```bash
export FLAGSPARSE_RUN_ROOT=/data01/run01/scwb320/exp_tmp
R=$FLAGSPARSE_RUN_ROOT
ls -ld "$R"/{images/flagtree.sif,gcx/vpy/bin/activate,matrix,zyq}
for base in "$R" /data01/copy/run01/scwb320 /data/run01/scwb320; do
    d="$base/soft/llvm"
    printf '\n--- %s ---\n' "$d"
    if [[ -d "$d" ]]; then
        du -sh "$d/"
        ls -ld "$d" "$d"/{bin,lib,env.sh}
        ls -l "$d"/bin/clang* "$d"/bin/llvm-config* 2>/dev/null
        if [[ -r "$d/env.sh" ]]; then
            grep -nE '/data/|LLVM|CLANG|PATH=' "$d/env.sh" || true
        fi
    elif [[ -d "$base/soft" ]]; then
        find "$base/soft" -maxdepth 5 \( -name env.sh -o -name 'clang*' \) -print
    fi
done
grep -HnE '/data/|editable.*true' "$R"/gcx/vpy/lib/python*/site-packages/{*.pth,flagtree*.dist-info/direct_url.json} 2>/dev/null || true
```

如果新目录缺文件，确认源目录后再运行下面的补拷命令。登录节点可以使用原存储，也可使用可见的副本。整个 LLVM 树包含运行库、Clang 资源和链接。保留目标已有文件，最后用只读校验列出差异。若目录本身是软链接，先核对真实目标。若两个候选位置都缺 `env.sh`，根据上面的 `find` 结果定位原安装。不要用空脚本代替环境配置。

```bash
(
    set -e
    R=${FLAGSPARSE_RUN_ROOT:?}
    test -d "$R"
    src=
    for d in /data01/copy/run01/scwb320/soft/llvm /data/run01/scwb320/soft/llvm; do
        if [[ -s "$d/env.sh" && -d "$d/bin" && -d "$d/lib" ]] && compgen -G "$d/bin/clang*" >/dev/null; then
            src=$d
            break
        fi
    done
    [[ -n "$src" ]] || { echo '未找到包含 env.sh、bin/clang* 和 lib 的 LLVM 安装' >&2; exit 1; }
    dst="$R/soft/llvm"
    [[ ! -L "$R/soft" && ! -L "$dst" ]] || { echo '请先核对目标软链接' >&2; exit 1; }
    echo "LLVM $src -> $dst"
    mkdir -p "$dst"
    rsync -a --ignore-existing "$src/" "$dst/"
    rsync -anic "$src/" "$dst/"
    test -s "$dst/env.sh"
)
```

如果有 editable 安装或 `env.sh` 引用其它历史目录，只补拷实际依赖，保持相对旧 run 的布局。例如旧 `/data/run01/scwb320/某目录` 在新宿主机对应 `$R/某目录`。原有 venv 和安装记录保留。核对项目压缩包层级，首次解压可用以下命令。

```bash
cd -P "$FLAGSPARSE_RUN_ROOT/zyq" &&
unzip -l flagsparse-zsparse-41.zip | grep -E '(run_cuda_tests.sbatch|run_cuda_spmv_csr_raw.py|run_flagsparse_pytest.py)$'
# 确认归档顶层为 flagsparse-zsparse-41/ 后执行
unzip -n flagsparse-zsparse-41.zip
```

如果上传的压缩包早于此次修改，解压后单独同步更新后的 `tools/run_cuda_tests.sbatch` 和 `tools/submit_cuda_spmx.sh`，保留 LF 换行。

### 2. 登录节点和计算节点共用配置

在每个新 Bash 会话中执行。显式配置优先，只有设置新根目录后，默认 venv 才会优先选根目录下的副本。若之前设置过失效的 `CLANG`，先 `unset CLANG`。如需覆盖，请使用容器内可执行的编译器路径。

```bash
export FLAGSPARSE_RUN_ROOT=/data01/run01/scwb320/exp_tmp
export MATRIX_DIR="$FLAGSPARSE_RUN_ROOT/matrix"
export FLAGSPARSE_IMAGE="$FLAGSPARSE_RUN_ROOT/images/flagtree.sif"
export FLAGSPARSE_VENV="$FLAGSPARSE_RUN_ROOT/gcx/vpy"
export FLAGSPARSE_LLVM_ENV="$FLAGSPARSE_RUN_ROOT/soft/llvm/env.sh"
cd -P "$FLAGSPARSE_RUN_ROOT/zyq/flagsparse-zsparse-41"
runner=(tools/run_cuda_tests.sbatch --repo "$PWD" --image "$FLAGSPARSE_IMAGE" --venv "$FLAGSPARSE_VENV")
grep -n FLAGSPARSE_RUN_ROOT tools/run_cuda_tests.sbatch
bash -n tools/run_cuda_tests.sbatch
test -f tools/run_cuda_spmv_csr_raw.py && test -w . && test -r "$FLAGSPARSE_IMAGE" && test -r "$FLAGSPARSE_VENV/bin/activate"
find "$MATRIX_DIR" -type f -name '*.mtx' -print -quit
```

检查当前路径和上面各项输出后再提交。Slurm 在包装脚本启动前进入工作目录并打开日志，必须从可写的新库路径提交。默认镜像、venv、矩阵及 LLVM 环境都可以只由 `FLAGSPARSE_RUN_ROOT` 推导。统一 runner 仍需显式传入 `--benchmark-input "$MATRIX_DIR"`，专用 CSR 入口使用位置参数。其他使用者不设置新变量时沿用原流程。

### 3. 已申请的 A800 计算节点，一次验证 JIT、普通 CSR、CUDA Raw 和 Nsight

将 `tools/run_cuda_spmv_csr_profile.py` 与已有的 `tools/run_cuda_spmv_csr_raw.py` 放在同一目录。使用迁移版包装脚本。以下命令在项目根目录的宿主 Bash 中执行，不需要进入容器或提前激活 venv。

```bash
export FLAGSPARSE_RUN_ROOT=/data01/run01/scwb320/exp_tmp
export FLAGSPARSE_LLVM_ENV="$FLAGSPARSE_RUN_ROOT/soft/llvm/env.sh"
prof=(tools/run_cuda_tests.sbatch --repo "$PWD"
      --image "$FLAGSPARSE_RUN_ROOT/images/flagtree.sif"
      --venv "$FLAGSPARSE_RUN_ROOT/gcx/vpy"
      --entry tools/run_cuda_spmv_csr_profile.py --)

# 自动执行 CUDA、FlagTree 和 Triton JIT 预检，并对两个 FP32 算子分别执行 Nsight 重放。
( unset MATRIX_DIR FLAGSPARSE_SPMV_CSR_MTX_DIR
  bash "${prof[@]}" --profile both --profile-iters 3 )
```

冒烟测试使用 2×3 的内存矩阵，`csr_row_scalar_bound` 和 `csr_alpha_scalar_raw` 都应返回 `[7,6]`。Raw 还检查 LLVM 环境文件、实际 Clang 版本、IR 编译参数及执行路径。每条路线先校验并落盘，再由项目独立 worker 采集。默认会尝试两个工具，`nsys` 检查 CUDA kernel 活动和时间线，`ncu` 尝试采集设备计数器。工具必须在容器内可用。若出现 `ERR_NVGPUCTRPERM`，保留错误日志，后续使用 `--profile nsys`。是否提供计数器权限由集群管理方决定。

- `PASS` 表示所请求的工具均有报告与有效导出行。另查 `diagnostics` 和 `warnings`，特别关注 CUPTI 的丢事件和兼容性警告。
- `PARTIAL` 表示请求了两种工具，Nsight Systems 采集可用，至少一项 Nsight Compute 显示 `PROFILE_UNAVAILABLE`。返回码为 0。此时不能从时间线推断实际 DRAM 流量或缓存命中率。
- `FAILED` 或进程异常返回非零。缺行、执行路径错误、单独要求的工具不可用、空采集、超时都会使检查失败。冒烟使用的两个算法还会核对目标 kernel 名称和 Nsight Systems 实例数。

#### 代表矩阵的定向采集

先用少量实际矩阵。沿用上面的 `prof` 数组，以下两条命令可以在同一交互作业中依次运行。若冒烟中两个工具都成功且需要硬件指标，可将 `nsys` 改为 `both`，耗时将增加。

```bash
export MATRIX_DIR="$FLAGSPARSE_RUN_ROOT/matrix"
cases=(--matrix "$MATRIX_DIR/NACA0015.mtx" "$MATRIX_DIR/roadNet-TX.mtx"
       --alg csr_row_scalar_bound csr_alpha_scalar_raw --profile nsys --profile-iters 3)
bash "${prof[@]}" "${cases[@]}" --suite regular
bash "${prof[@]}" "${cases[@]}" --suite mixed
```

这里只选非转置、int32、实数 CSR SpMV。regular 为 FP32/FP64，mixed 包含 FP32→FP64、FP16/BF16 同精度及 FP32 输出。每个算法独立调用原 benchmark，保留 10 次预热和 50 次正式计时，不采集 vendor。采集过程只重放预热后的算子调用，每个工具独立运行。原 regular 路径复用输出，CUDA mixed 路径在调用中分配输出，汇总时需要区分。正式性能与加速比使用原始计时 CSV，Nsight 重放用于诊断。

每次运行在 `slurm_results/<jobid>/csr-profile-*/` 建立独立目录。保存整个采集目录以便离线分析。

- `overview.csv` 汇总矩阵、精度、算法、输出复用、正式计时、工具状态和采集警告。
- `kernels.csv` 汇总 Nsight Systems 导出的各个 kernel、实例数和时长，时间单位为 ns。
- `*_profiles/<case>/` 存放原始报告、日志、`summary.json`、可用的编译信息和导出数据。Nsight Systems 的 SQLite 用于分析提交及执行间隙。Nsight Compute 可用时查看 `ncu_metrics.csv` 的实际指标。
- 若同一分配内重复调用，外层的 `test.log` 和 `launch.txt` 仍由最新一次包装脚本覆盖。每次采集目录互相独立。

#### 无需 profiler 时的自包含冒烟命令

在项目根目录的宿主 Bash 中粘贴整段。命令只调用一次迁移版 `tools/run_cuda_tests.sbatch`，无需手动进入容器或加载 venv。它沿用已设置的 `FLAGSPARSE_RUN_ROOT` 和显式 `CLANG`，在子 shell 中按根目录选择镜像、venv 和 LLVM 环境。每次生成独立的 `slurm_results/csr-smoke.XXXXXXXX/`，包含检查入口、本轮 CSR 测试缓存和完整日志。

```bash
(
    set -eo pipefail
    export FLAGSPARSE_RUN_ROOT=${FLAGSPARSE_RUN_ROOT:-/data01/run01/scwb320/exp_tmp}
    export FLAGSPARSE_IMAGE="$FLAGSPARSE_RUN_ROOT/images/flagtree.sif"
    export FLAGSPARSE_VENV="$FLAGSPARSE_RUN_ROOT/gcx/vpy"
    export FLAGSPARSE_LLVM_ENV="$FLAGSPARSE_RUN_ROOT/soft/llvm/env.sh"
    unset MATRIX_DIR FLAGSPARSE_SPMV_CSR_MTX_DIR
    grep -q FLAGSPARSE_RUN_ROOT tools/run_cuda_tests.sbatch || {
        echo "Please update tools/run_cuda_tests.sbatch first" >&2
        exit 2
    }
    mkdir -p slurm_results
    d=$(mktemp -d slurm_results/csr-smoke.XXXXXXXX)
    echo "Log: $PWD/$d/smoke.log"

    cat > "$d/check.py" <<'PY'
import os
from pathlib import Path

print("[PASS] CUDA / FlagTree / Triton JIT")
os.environ["TRITON_CACHE_DIR"] = str(Path(__file__).resolve().parent / "csr_cache")

import torch
import flagsparse as fs

print("GPU:", torch.cuda.get_device_name())
a = torch.tensor([1., 2., 3.], device="cuda")
col = torch.tensor([0, 2, 1], dtype=torch.int32, device="cuda")
ptr = torch.tensor([0, 2, 3], dtype=torch.int32, device="cuda")
x = torch.tensor([1., 2., 3.], device="cuda")
expected = torch.tensor([7., 6.], device="cuda")

for alg, raw in [("csr_row_scalar_bound", False), ("csr_alpha_scalar_raw", True)]:
    print("[RUN]", alg)
    if raw:
        env = Path(os.environ["FLAGSPARSE_LLVM_ENV"])
        if not env.is_file():
            raise FileNotFoundError(env)
    p = fs.prepare_spmv_csr(a, col, ptr, (2, 3), alg=alg, op="non")
    if raw:
        info = p.compiler_environment
        print("Clang:", info["raw_compiler"])
        print(info["raw_compiler_version"])
        print("Flags:", info["raw_compiler_flags"])
        if "-emit-llvm" not in info["raw_compiler_flags"]:
            raise RuntimeError("Expected Clang LLVM IR compilation")
    y, meta = fs.flagsparse_spmv_csr_run(p, x, return_meta=True)
    torch.cuda.synchronize()
    if meta["alg_resolved"] != alg or meta.get("uses_tle_raw", False) != raw:
        raise RuntimeError(f"Unexpected execution path: {meta}")
    torch.testing.assert_close(y, expected, rtol=0, atol=0)
    print("[PASS]", alg, y.tolist())

print("[ALL PASS] Triton JIT + CSR + LLVM/Clang + TLE Raw")
PY

    bash tools/run_cuda_tests.sbatch --repo "$PWD" --entry "$d/check.py" -- \
        2>&1 | tee "$d/smoke.log"
)
```

包装脚本会先加载 LLVM 配置和 venv，运行 `check_gpu_environment.py --require-cuda --require-flagtree`，编译、启动并核对普通 Triton 核函数的 257 个结果。此项沿用作业缓存，使用新作业可验证首次 JIT。随后两条 CSR 路径在 GPU 上使用相同的 2×3 FP32 矩阵和 3 个非零元，核对实际算法与结果。无需读取矩阵文件或安装 SciPy。

普通 CSR 不依赖外部 LLVM。此组合检查要求 `soft/llvm/env.sh` 可用，并在 Raw 阶段打印 FlagTree 实际选定的 Clang 路径、版本和编译参数。CUDA Raw 通过 Clang 将设备源码编译为 LLVM IR，随后启动内核并校验输出。当前 CUDA 检查没有 HCU Raw 的 `llvm-extract` 要求。只有完整通过时才会打印 `[ALL PASS]`，异常会使命令返回非零退出码。

### 4. 登录节点分开提交真实矩阵作业

```bash
sbatch -p gpu_a800 --chdir="$PWD" --time=12:00:00 --job-name=csr_reg \
    "${runner[@]}" --entry tools/run_cuda_spmv_csr_raw.py -- "$MATRIX_DIR" --suite regular --ops non trans conj
sbatch -p gpu_a800 --chdir="$PWD" --time=12:00:00 --job-name=csr_mix \
    "${runner[@]}" --entry tools/run_cuda_spmv_csr_raw.py -- "$MATRIX_DIR" --suite mixed --ops non trans conj
```

该入口按操作选取可用的 CUDA Raw 算法，并保留一条 TLE 对照。常规组为 FP32、FP64，mixed 组包括 FP32→FP64 和 FP16/BF16 的同精度及 FP32 输出，共五种，均跳过复数。要求目录树中各个 `.mtx` 的文件名唯一。时限按分区和矩阵规模调整。至 `slurm_results/<jobid>/spmv_csr/` 查看 `manifest.json`、`summary.json` 和各组各操作的 `results.csv`。检查每组的 `all_pass`，厂商基线覆盖另看 regular/non 的 `cusparse_fp64_valid_matrices`。

已申请节点可在上面的宿主配置后直接运行以下命令。同一分配共用作业 ID、日志和缓存，重复运行会覆盖同名日志。专用入口要求 `spmv_csr/` 尚不存在，因此在同一分配内两组可用一次 `both` 完成。重新跑整套请使用新作业。

```bash
bash "${runner[@]}" --entry tools/run_cuda_spmv_csr_raw.py -- "$MATRIX_DIR" --suite both --ops non trans conj
```

原统一入口仍可用，例如在已申请节点跑普通 FP32 的非转置 CSR 基准。真实矩阵由宿主 Bash 展开后传入。

```bash
bash "${runner[@]}" -- --ops spmv_csr --phase performance --mode quick \
    --benchmark-input "$MATRIX_DIR" --benchmark-warmup 10 --benchmark-iters 50 \
    --benchmark-args "--alg csr_row_scalar_bound --dtypes float32 --index-dtypes int32 --indptr-dtypes int32 --ops non --timing"
```
