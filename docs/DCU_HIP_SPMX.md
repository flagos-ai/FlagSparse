# DCU / HIP SpMV、SpMM 开发与验证

更新：2026-12-04。本文对应当前共享实现及其后端自动分派。新增策略属于待硬件验证的启发式，未将 CPU 策略测试视作 DCU 正确性或性能实测。

## 后端与优化范围

PyTorch 的 HIP 构建仍使用 `torch.cuda`、`device="cuda"` 和 `torch.cuda.Event`；用 `torch.version.hip` 区分 HIP 与 NVIDIA CUDA。FlagSparse 的后端名称是 `rocm`，包括 Hygon DCU。调用算子时通常无需设置环境变量；测试包装器也接受 `hip`、`dcu` 别名。不要将所有 HIP 设备视为同一架构，也不要将 `gfx936` 的测量结果推广到其它设备。

- **CSR SpMV**：保留已有 gfx936 wave64 profile；其它实际报告 wave32/wave64 的 HIP 目标使用按 wave 宽度计算的行分块。`alg="auto"` 在非转置且平均行长达到一个 wave 时选择整行向量归约，短行使用行分块。gfx936 专属短行固定展开条件限制在该架构。real 行分块内核仅在行指针为 int32、行号与 masked tail 位置均满足边界证明时采用 int32 位置算术，用户 int64 数组不做静默截断。生产路径与 benchmark 共用这个判定。
- **CSR SpMM**：HIP `auto` / 公共默认在 FP16/BF16、`op="non"` 且能力满足时选择原生低精度存储算法。行主序 RHS、N ≥ 8、最长行 ≤ 64 使用 `csr_row_panel`；其它形状使用 `csr_row_kparallel`。在加载时转换并以 FP32 累加，支持原 dtype 或 FP32 输出，避免旧路径对整个 A/B 的 FP32 materialization。转置、其它 dtype、能力不足仍走已支持路径。新 launch 配置按实际 wave 宽度及 RHS strides 控制线程和 tile 大小；显式 `config` 优先。
- **COO / CSC / BSR / BELL**：保留现有原生算法和分派；本次主要增加 COO/CSC benchmark 指标覆盖与 HIP baseline 精度判定，未宣称这些格式新增了实测最优内核。CUDA 现有算子默认和 sbatch 入口保留。

路由元数据记录实际算法、后端、架构、配置来源。`hip_wave32_heuristic` / `hip_wave64_heuristic` 表示配置启发式，不代表测得最优。新自动路径无需 Raw CUDA 或特定 TLE 扩展；显式 TLE 算法仍遵守原有编译器能力门槛。

## 环境检查与 pytest

以下命令从仓库根目录运行。目标机器应使用其 DTK/HIP 对应的 PyTorch 与 Triton/FlagTree，保留厂商版本；测试依赖可用 `python -m pip install -e '.[test]'` 安装，项目不自动替换厂商 torch/triton。hip-python 仅用于 hipSPARSE baseline，缺失不影响 FlagSparse 自身运行，但 baseline 会报告不可用。

CUDA 与 HIP 共用 `tests/pytest/test_spmv_csr_accuracy.py`、`tests/pytest/test_spmm_csr_accuracy.py`，沿用 `spmv_csr` / `spmm_csr` marker。算子由运行时自动识别后端并分派；HIP 自动路由与多卡回归也在这些公用文件内，仅在对应测试用例上检查后端或设备数量。无需独立 HIP pytest 文件或专用入口；下面的包装器用于额外环境检查，也可直接运行公用 pytest。

```bash
# 记录实际 HIP/torch/Triton target、架构、wave 宽度和可见设备；失败返回非零。
python tools/ci/check_gpu_environment.py --require-hip --require-triton --metadata results/hip/environment.json

# 公用 CSR 用例：同一条命令在 CUDA/HIP 上按当前运行时执行。
python -m pytest tests/pytest/test_spmv_csr_accuracy.py tests/pytest/test_spmm_csr_accuracy.py --mode quick -m "(spmv_csr or spmm_csr) and not tle_raw" -q

# 全部现有 SpMV/SpMM pytest 路线；同一个命令在 CUDA/HIP 自动选择后端。
python tools/run_backend_tests.py --backend auto --phase accuracy --mode quick --ops spmv_csr,spmv_coo,spmv_csc,spmv_bsr,spmm_csr,spmm_coo,spmm_csc,spmm_bsr,spmm_bell --gpus 0 --results-dir results/spmx_accuracy --pytest-args='-m "not tle_raw"'

# 目标 DCU 的完整参数覆盖，先从 CSR 开始。
python tools/run_backend_tests.py --backend dcu --phase accuracy --mode normal --ops spmv_csr,spmm_csr --gpus 0 --results-dir results/hip_full --pytest-args='-m "not tle_raw"'

# 无硬件也可检查最终 runner 命令，dry-run 不代表执行通过。
python tools/run_backend_tests.py --backend hip --phase both --ops spmv_csr,spmm_csr --dry-run
```

`tools/run_backend_tests.py` 的默认后端是 `auto`；CUDA/HIP 在进入套件前，按 `--gpus` 中每个编号生成与 worker 相同的可见设备环境，分别检查实际运行时和 Triton target，避免选错设备导致全 SKIP。`--backend cuda` 要求 CUDA 构建，HIP 的 `torch.cuda.is_available()` 不会被误判为 CUDA。已有 `tools/run_cuda_tests.sbatch` 仍用于 CUDA，DCU 不需要改用该脚本。

HIP 的 `--gpus` 是父进程**可见设备列表中的编号**。例如父环境 `HIP_VISIBLE_DEVICES=3,5` 时 `--gpus 1` 选中 5，子进程内编号为 0。`ROCR_VISIBLE_DEVICES` 的调度器限制原样保留；继承的 HIP/CUDA mask 不会被扩成完整物理设备列表。

直接调用 CSR SpMV/SpMM 时，HIP 的 prepare/run、事件计时与默认 mixed 分支也遵循输入张量设备，并恢复调用者的当前设备；双卡测试会检查输入位于另一设备且使用非默认 stream 的情况。

## benchmark 与 baseline

统一 runner 在 HIP 上自动使用 hipSPARSE 能力判断，CSR SpMM 自动进入当前注册算法扫描器并默认 `--alg auto`；六个 CSR/COO/CSC SpMV/SpMM 入口默认开启 `--perf-metrics`，可用 `--benchmark-args='--no-perf-metrics'` 关闭。CUDA 默认保持原有行为，可手动加 `--perf-metrics`。

```bash
# 小规模合成测试：同后端、同 dtype/format/operation 的 vendor baseline（若可用）。
python tools/run_backend_tests.py --backend auto --phase benchmark --ops spmv_csr,spmm_csr --gpus 0 --results-dir results/spmx_synthetic --benchmark-warmup 10 --benchmark-iters 50 --benchmark-args='--synthetic --timing --perf-metrics --alg auto --ops non --dtypes float32'

# 原生低精度和混精度：A:RHS:output；半精度组合以 FP32 累加。
python tests/test_spmv_csr.py --synthetic --alg auto --ops non,trans,conj --type-combos float16:float16:float16,float16:float16:float32,bfloat16:bfloat16:bfloat16,bfloat16:bfloat16:float32 --index-dtype all --timing --perf-metrics --warmup 10 --iters 50 --csv-csr results/hip/spmv_mixed.csv
python tests/test_spmm_csr.py --synthetic --alg auto --ops non,trans,conj --type-combos float16:float16:float16,float16:float16:float32,bfloat16:bfloat16:bfloat16,bfloat16:bfloat16:float32 --index-dtypes int32,int64 --dense-cols 8,32,65,128 --layout all --timing --perf-metrics --warmup 10 --iters 50 --csv-csr results/hip/spmm_mixed.csv

# 同一矩阵比较算法；小 sweep 后再加入更多候选。
python tests/test_spmm_csr.py /path/to/matrices --alg auto,csr_base,csr_row_panel,csr_row_kparallel --ops non --dtypes float16,bfloat16 --dense-cols 8,32,65,128 --layout all --timing --perf-metrics --csv-csr results/hip/spmm_candidates.csv
```

`--no-cusparse` 是兼容历史命名的关闭 vendor baseline 开关，在 HIP 上同样关闭 hipSPARSE。一般先保留 baseline：版本、格式、索引、操作和完整精度四元组都匹配且真实 native 调用成功才可比较。支持表是候选筛选，不能替代本机库探测；hipSPARSE 新版本逐渐增加低精度组合，不能笼统认为所有半精度都不支持。不可用的组合保留 reason 和空 baseline/speedup，不以其它格式或升精度结果冒充。正确性 reference 与性能 baseline 分开。

CSC SpMM 的旧普通半精度入口若实际提升存储到 FP32，其低精度模型指标为 N/A；用 `--type-combos` 进入原生存储精度路径。不要跨这两条精度合同直接比较带宽。

## 指标解释与 profiler

已有 timing 合同保持：`op_ms = process_cpu_ms + op_gpu_ms`；`op_gpu_ms` 来自完整 native run 的 GPU Event。`--timing` 另给出 GPU process 与 compute 时间，不能将单 kernel 时间冒充端到端算子时间。文件读取、输入构造、correctness reference 和 vendor 对象创建不计入 FlagSparse 算子时间。

`--perf-metrics` 的核心列为：

| 列 | 含义 |
| --- | --- |
| `gpu_useful_gflops` / `useful_gflops` | 有用算术量 / 完整 GPU 时间或总算子时间 |
| `gpu_logical_gbs` / `logical_gbs` | 声明的逻辑访问模型字节 / 对应时间；不是实测 HBM 带宽 |
| `gpu_gnnz_s` / `gnnz_s` | 非零元素处理速率 |
| `arithmetic_intensity` | 有用 FLOPs / 模型逻辑字节 |
| `metrics_model`, `metrics_excludes` | 模型定义及未计入的缓存、事务、额外原子或工作区流量等 |
| `reference_bandwidth_source`, `reference_peak_source` | 用户提供的参考上限来源；没有来源不填硬件利用率 |

实数 SpMV 的有用算术量为 `2*nnz`，SpMM 为 `2*nnz*N`。复杂度量按模型支持范围输出；不能把复杂乘加机械当作两个实数 FLOPs。真实硬件分析需要另外采样：HBM 读写量/带宽、L2 命中率、VGPR/SGPR、spill、LDS、wave occupancy、内存等待、原子流量和 kernel dispatch 次数。建议以相同矩阵、dtype、layout、N、时钟设置与软件版本记录结果，并重点查看长尾行和 N 非整 tile 倍数。

AMD ROCm Compute Profiler 面向其文档列出的 AMD GPU；**不能假设 DCU/DTK 支持相同 profiler 或计数器名称**。在 DCU 上使用目标 DTK 提供的 profiler，并先枚举该设备可用的 counters。可兼容 ROCm SDK 的机器可单独运行 `rocprofv3 --help` / `rocprof-compute --help`，按已安装版本采集。profiler replay、诊断 kernel、计数器采样运行与正常 Event benchmark 分开，禁止将重放开销写成算子 latency。Roofline 优先使用本机同精度的实测带宽/峰值作为参考。

项目现有 `--profile` 仍是 Nsight 路径，本次没有将它伪装成 DCU profiler。安装了兼容 ROCprofiler SDK 的机器可先运行 `rocprofv3 --list-avail` 查询 counters；做时序分析需同时请求 HIP API trace 与 kernel trace，例如：

```bash
rocprofv3 --hip-trace --kernel-trace --output-directory results/hip_trace -- python tests/test_spmm_csr.py --synthetic --alg auto --dtypes float16 --ops non --dense-cols 32 --warmup 2 --iters 3 --no-cusparse --csv-csr results/hip_trace/instrumented.csv
```

此命令的 CSV 是被 profiler 干扰的诊断运行，性能报告应使用前面的无 profiler 命令。厂商 DTK 不兼容该 SDK 时，使用厂商对应命令。

## 参考与验证边界

- [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html)：HIP 复用 CUDA Python 接口与正确后端判定。
- [HIP porting guide](https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.1/how-to/hip_porting_guide.html)：查询 wave 宽度，避免硬编码 CUDA warp32。
- [HIP environment variables](https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.1/reference/env_variables.html)：ROCR/HIP/CUDA 可见设备变量。
- [hipSPARSE generic API](https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/reference/generic.html)：SpMV/SpMM 格式、精度与算法支持以安装版本为准。
- [ROCm Compute Profiler](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/what-is-rocprof-compute.html)：计数器与 Roofline 分析方法，硬件支持范围应另行核对。
- [rocprofv3 usage](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html)：API/kernel trace 与可用 counters 查询。

本地 Windows Python 环境没有 torch、Triton，也没有可用的 HIP/DCU 运行时；`nvidia-smi` 能看到 RTX 2060，但这不等于已具备运行本项目的 CUDA/Triton 环境。CPU policy、CLI 组装、baseline 筛选、指标公式和静态语法检查可运行；GPU 编译、accuracy、Event benchmark、profiler 和实际加速比仍需按上述命令在目标 DCU 及 CUDA 回归机器执行。达到“优秀性能”应以这些实测结果为依据，不能由配置启发式或 CPU 测试单独认定。

2026-12-03 本地验证记录：相关算子策略、benchmark、计时、runner、后端 profile、支持表、注册表和包烟测合并运行 **531 passed，3 skipped**。三项跳过是依赖缺失的 CI 模块；新增 HIP GPU 回归因当前解释器没有 torch 而跳过，未产生设备正确性结果。`compileall` 与 `git diff --check` 通过；使用现有构建环境离线生成 wheel 并安装到隔离目录后完成包版本烟测，没有替换全局或厂商依赖。环境检查在没有 HIP/Triton 时按预期返回非零。

2026-12-04 测试组织调整：HIP GPU 回归合并回原有两个 CSR accuracy 文件，保持参数覆盖和算子 marker；后端自动分派无需修改。相关测试组织、后端 profile、runner 与 SpMV 策略检查 **124 passed**；AST 核对确认原有公用用例未变、迁移用例参数轴完整保留，语法检查通过。该调整未进行 GPU 实测。
