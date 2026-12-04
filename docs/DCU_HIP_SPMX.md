# DCU / HIP SpMV、SpMM 开发与验证

更新：2026-12-04。本文对应当前共享实现及其后端自动分派；本轮 HCU TLE / Raw 适配固定为 **FlagTree `0.7.1a1+hcu3.6`（Triton 3.6 基线）**。所有新增 HCU kernel 与 launch 策略均未在 DCU 硬件编译或实测；CPU 策略测试不证明设备正确性或性能提升。

## 固定编译器版本与能力

FlagTree 的 HCU 安装手册推荐 Python 3.10、DTK 26.04、PyTorch 2.10 与上述 HCU alpha 包。版本号中的 `hcu3.6` 是 HCU Triton 基线，不是 Triton 6.0，也不是 DTK 或 Clang 版本。必须匹配 HCU wheel、DTK 编译器和 LLVM 导入链，不能简单用“版本更高”代替兼容性验证。

| HCU FlagTree 版本 | 本轮使用能力的官方声明 | 本仓库处理 |
| --- | --- | --- |
| `0.5.0+hcu3.0` | 旧 HCU Triton 3.0 基线，未包含本轮 TLE 接口 | 不启用本轮 HCU TLE / Raw |
| `0.7.0+hcu3.6` | `cumsum`、`gpu.alloc/copy/local_ptr`、`extract_tile`；没有 `gpu.set_layout` 与 Raw 声明 | 本轮固定版本门槛不放行 |
| `0.7.1a1+hcu3.6` | 在上一行基础上增加 `gpu.set_layout`、`raw.call`、`raw.call_smem` | 按每个算法实际使用的 primitive 检查后启用 |

HCU alpha 的白名单不包含 `pipe`、warp specialization 或 named barrier。CUDA 对应实现与特性不能直接视作 HCU 可用。运行时同时检查安装包版本、`triton._flagtree_backend.FLAGTREE_BACKEND == "hcu"`、实际 HIP target / wave64、primitive 声明；共享内存算法还检查 LDS 容量。仅存在 `triton.experimental.tle` 或 `tle.gpu` 命名空间不算支持证明。普通 Triton 路线不受上述精确 TLE 版本锁定，但仍按实际设备能力选择配置。

HCU Raw 使用自己的 HIP 源码与 FlagTree `raw.hcu` 编译链，通过 DTK clang 生成设备 LLVM，再由 FlagTree 导入；它没有使用 CUDA PTX。外部 DTK Clang 与 FlagTree 构建时 LLVM 是两个版本层次，不套用 CUDA Raw 的 clang 要求。

### K100 / gfx926 的已确认编译阻塞（2026-12-04）

用户在另一份 FlagSparse 目录运行的独立 profiler smoke 没有导入 FlagSparse。环境报告 PyTorch 2.10.0、HIP 6.3.26093、FlagTree `0.7.1a1+hcu3.6`、Triton 3.6.0、HCU compiler，实际设备为 K100 / `gfx926` / wave64。最小 load/multiply/add/store kernel 在 `ConvertTritonHCUGPUToLLVM` 报 `unsupported target: 'gfx926'`，无采样阶段即失败，尚未进入 hipprof trace 或 PMC。因此该结果不能用来评价本轮 FlagSparse 算子修改，也不是 profiler 已经执行失败的证据。

精确发布 commit `29928cf65d305321b4d8b8d8783c55037d0d680e` 的 [ISA 分类函数](https://github.com/flagos-ai/FlagTree/blob/29928cf65d305321b4d8b8d8783c55037d0d680e/third_party/hcu/lib/TritonHCUGPUToLLVM/TargetUtils.cpp#L30)没有 `gfx926`；[LLVM 转换入口](https://github.com/flagos-ai/FlagTree/blob/29928cf65d305321b4d8b8d8783c55037d0d680e/third_party/hcu/lib/TritonHCUGPUToLLVM/TritonGPUToLLVM.cpp#L152)对未知 ISA 直接拒绝，吻合本次报错。此次核对的 main commit `dbdaab9dad1e72bca1efe94309f0f43995093595` 仍缺少该映射，没有“升级 main 即可修复”的依据。官方手册笼统列出 K100，不能替代精确架构的编译验证。

版本、primitive、target/wave 的声明检查通过仍不表示编译通过。该 K100 节点须先使用经过 gfx926 验证的编译器构建，并让独立 Triton smoke 通过，才能继续 FlagSparse 的 smoke / normal 和性能验收；不能通过伪装 `gfx928/gfx936` 或直接套用这些架构的 ISA 分类绕过错误。当前不据此修改 FlagSparse 的 CUDA 算法或数值策略。hipprof 工具本身可另用不依赖 Triton 的 HIP/PyTorch 程序独立验证。

### 新节点 gfx936 的 profiler 预检（2026-12-04）

新节点用户日志报告两张 `gfx936` / BW / wave64，`HIP_VISIBLE_DEVICES=0,1`，PyTorch `2.4.1+das.opt2.dtk2504`、FlagTree `0.6.0+hcu3.6`、DTK 25.04、HIP `6.1.25085`。`hcu_runtime exit=2` 来自当前目录缺少 `tools/ci/check_gpu_environment.py`，检查实际没有执行；不能据此判定 GPU 运行时失败。pip 没有名为 `triton` 的独立发行包也不能替代 `import triton` 检查。

`hipprof -h` 正常，支持 HIP trace 和 PMC；实际路径 `/opt/dtk/bin/hipprof`，指向 DTK 25.04。`rocprof` / `rocprofv2` 在 `/opt/dtk/rocprofiler/bin/`，未在 PATH。此时仍没有实际采集通过的证据。该 FlagTree tag 显式包含 gfx936 映射，但编译兼容性仍需 smoke；`hipcc` 显示 clang15 不等于 Triton 实际选择的 clang。0.6 的外部 clang 选择受 `ROCM_PATH` / `TRITON_HIP_CLANG_PATH` 影响，不根据最新 0.7 手册替旧版本推断 DTK 硬门槛。

独立诊断脚本 [probe_hcu_profiler.sh](../tools/ci/probe_hcu_profiler.sh) 可单独复制到任意目录运行，不导入 FlagSparse、不安装依赖、不修改可见卡限制。下面的编号为父进程当前可见设备的逻辑编号：

```bash
HCU_TEST_DEVICES='0 1' HCU_PROFILE_DEVICE=0 HIPPROF_BIN=/opt/dtk/bin/hipprof \
  bash /absolute/path/to/probe_hcu_profiler.sh
```

每卡顺序执行 FP32 普通 Triton smoke 和边界尺寸数值验证；只在指定卡两项均通过后分别运行 hipprof trace / PMC。报告及隔离 Triton cache 位于 `/tmp/hcu_profiler_smoke.*`，顶层目录显式设为 0755，普通文件按 umask 022 创建；终端直接打印日志、退出码、CSV 表头/数据和 trace 候选事件，不要求下载压缩包。profiler 返回零仍需出现应用数值验证通过标记；空采集或缺少基本数据会返回非零。存在数据仅意味着待核验，仍须检查实际 GPU kernel 事件与 PMC 指标含义，不能将 API 事件或时长列当作有效硬件计数器。

本脚本不是 FlagSparse 算子 smoke / normal 或性能验收，也不覆盖 TLE / Raw。当前 0.6 环境不能代替本轮固定的 `0.7.1a1+hcu3.6` TLE / Raw 验收环境；普通 Triton 的结果也不能放宽该能力门槛。诊断向量与重复执行会受到缓存影响，采集值不作为 HBM 带宽结果。本地仅验证 Bash / 内嵌 Python 语法、空采集与仅表头拒绝，以及合成数据预览；设备执行等待新节点回传。

## 后端与优化范围

PyTorch 的 HIP 构建仍使用 `torch.cuda`、`device="cuda"` 和 `torch.cuda.Event`；用 `torch.version.hip` 区分 HIP 与 NVIDIA CUDA。FlagSparse 的后端名称是 `rocm`，包括 Hygon DCU。调用算子时通常无需设置环境变量；测试包装器也接受 `hip`、`dcu` 别名。不要将所有 HIP 设备视为同一架构，也不要将 `gfx936` 的测量结果推广到其它设备。

- **CSR SpMV**：保留已有 gfx936 wave64 profile；其它实际报告 wave32/wave64 的 HIP 目标使用按 wave 宽度计算的行分块。`alg="auto"` 在非转置且平均行长达到一个 wave 时选择整行向量归约，短行使用行分块。gfx936 专属短行固定展开条件限制在该架构。real 行分块内核仅在行指针为 int32、行号与 masked tail 位置均满足边界证明时采用 int32 位置算术，用户 int64 数组不做静默截断。生产路径与 benchmark 共用这个判定。
- **CSR SpMM**：HIP `auto` / 公共默认在 FP16/BF16、`op="non"` 且能力满足时选择原生低精度存储算法。行主序 RHS、N ≥ 8、最长行 ≤ 64 使用 `csr_row_panel`；其它形状使用 `csr_row_kparallel`。在加载时转换并以 FP32 累加，支持原 dtype 或 FP32 输出，避免旧路径对整个 A/B 的 FP32 materialization。转置、其它 dtype、能力不足仍走已支持路径。新 launch 配置按实际 wave 宽度及 RHS strides 控制线程和 tile 大小；显式 `config` 优先。
- **普通 Alpha SpMM**：公开 `flagsparse_alpha_spmm_alg1` 的 HCU host 策略不依赖 TLE。实数使用单行 CTA、每组最多 64 个逻辑列、最多 2 组累加器，默认 1 wave；complex 原生路径在不超过 64 列时用 1 wave，complex64 的 128 列 tile 用 2 waves。复数静态非零展开按最长行收缩，complex64 / complex128 分别不超过 32 / 16。元数据标识 `hcu_native_alpha_v1` / `hcu_native_complex_v2`，均待硬件验证。
- **COO / CSC**：真实 HCU 编译器才启用按 wave 宽度、有效 tile 与设备线程上限计算的 launch。普通同精度 COO SpMV 与 CSC SpMV/SpMM 的 float32/complex64 路线不再建立旧 CSR 执行计划；HCU CSC SpMV 默认半精度也回到原生 CSC 路线，保留既有 FP32 累加合同。其它历史混合精度路线未在本轮整体重写。COO SpMM 保持已有 `block_nnz=4` 的静态展开策略，避免套用 CSR 的大 K tile。
- **BSR / BELL**：BSR 的默认非零块 tile 按实际最长块行收缩；BSR 与 BELL 的 launch 根据实际工作 tile、wave 宽度和线程上限选择。原生块格式及原有计算精度保持。
- **SELL SpMV**：HCU 直接读取原生 slot-major SELL 数组；按 slice 大小和实际 slice 数量分组，避免旧 HIP 路线生成 CSR 计划。FP16/BF16 继续 FP32 累加，整数和复数保持既有合同；strided / lazy negative / conjugate 输入输出在原生调用边界处理。其它 HIP 编译器保留既有路线。

路由元数据记录实际算法、后端、架构、配置来源。`hip_wave32_heuristic` / `hip_wave64_heuristic`、`hcu_wave_shape_heuristic`、`hcu_wave64_heuristic` 与 `hcu_explicit_lds_v1` 表示策略或实现来源，不代表测得最优。显式配置仍按对应算法规则优先。CUDA kernel 与配置路径保持，既有 CUDA sbatch 入口保留。

普通 CSR SpMV 的 scalar、row queue、long-row、transpose-sharded 以及三级调度/长行协作路线也单独计算 HCU launch。三级调度的 producer 为 128 个行状态，长行协作的 producer 为 `8×16` 个元素，默认都保留 2 wave；consumer 按实际 `block_nnz=64/128/256` 选择 `1/2/4` wave，默认 128 元素不再沿用 CUDA 的 4 warp 数量。显式 producer/consumer 配置优先，ticket/fused 路线继承对应配置。

以下现有算法名新增 HCU 实现，由同一个公开入口根据实际后端切换；**TLE / Raw 不加入 `auto`**，需要显式 `alg`：

| 类别 | 算法 | HCU 实现要点 |
| --- | --- | --- |
| CSR SpMV TLE layout | `csr_vector_layout_reduce`、`csr_static_layout_reduce`、`csr_storage_layout_reduce` | wave64 显式 layout，按精度与行形状配置 |
| CSR SpMV TLE LDS | `csr_rowwindow_smem_reduce`、`csr_flat_smem_atomic`、`csr_merge_smem_atomic` | HCU layout / LDS 配置；原子能力按实际累加 dtype 检查 |
| CSR / COO SpMV Raw | `csr_warp_private_reduce`、`csr_cursor_stream_atomic`、`coo_owner_stream_atomic` | 独立 HIP 源码，默认 2 waves / 128 threads；64 位 ballot / popcount、全 wave shuffle，尾部所有 lane 参与 |
| CSR SpMM TLE | `csr_shared_multipanel` | 按 N、layout、dtype 通常选择 1–2 panels、2–4 waves，并按线程与 LDS 上限调整；显式配置仍优先 |
| Alpha SpMM TLE | 现有 `alpha_alg1_tle_opt` / `alpha_alg1_tle_opt2` 及 direct TLE 系列 | 独立 HCU kernel，窄 N 的 wave 内多行、显式 layout、LDS row-XOR 布局及每 chunk 两次 block 同步 |

Raw 保留既有 ABI 与精度合同：FP16/BF16 用 FP32 累加，CSR real FP32 路线用 FP64 累加，COO FP32 / complex64 保持原有分量精度，并禁用会改变原有数值行为的融合。Alpha FP32/FP64 精度保持，complex 仍走原生路径。Raw 与非 Raw TLE 的 DTK 编译、设备正确性和实际性能均须通过下面的硬件验收。

## 环境检查与 pytest

以下命令从仓库根目录运行。目标机器应使用其 DTK/HIP 对应的 PyTorch 与 Triton/FlagTree，保留厂商版本；测试依赖可用 `python -m pip install -e '.[test]'` 安装，项目不自动替换厂商 torch/triton。hip-python 仅用于 hipSPARSE baseline，缺失不影响 FlagSparse 自身运行，但 baseline 会报告不可用。

CUDA 与 HIP 共用现有 `tests/pytest` 文件和算子 marker。CSR / COO 的 Raw 用例继续保留在对应 accuracy 文件，用 `tle_raw` marker 单独选择；HCU 原生格式回归加入现有 `test_q4_variants_accuracy.py`，Alpha 使用现有 `test_alpha_spmm_alg1_accuracy.py`。无需另建 HIP GPU pytest 文件。算子由运行时自动识别后端并分派；只有后端专属回归或多卡用例按运行时 / 设备数量跳过。

```bash
# 记录真实 HCU 身份、包版本、target、wave 宽度和可见设备；失败返回非零。
python tools/ci/check_gpu_environment.py --require-hcu --require-triton --metadata results/hip/environment.json

# 精确版本与 TLE primitive 检查。
python tools/ci/check_gpu_environment.py --require-hcu --require-hcu-tle --metadata results/hip/tle_environment.json

# Raw 额外检查 DTK clang / llvm-extract 路径与版本；不会编译 kernel。
python tools/ci/check_gpu_environment.py --require-hcu --require-hcu-raw --metadata results/hip/raw_environment.json

# 公用 CSR 用例：同一条命令在 CUDA/HIP 上按当前运行时执行。
python -m pytest tests/pytest/test_spmv_csr_accuracy.py tests/pytest/test_spmm_csr_accuracy.py --mode quick -m "(spmv_csr or spmm_csr) and not tle_raw" -q

# 普通 Triton 与非 Raw TLE：包含 SELL、原生格式回归、Alpha；按算法能力运行。
python -m pytest tests/pytest --mode quick -m "(spmv_csr or spmv_coo or spmv_csc or spmv_bsr or spmv_sell or spmm_csr or spmm_coo or spmm_csc or spmm_bsr or spmm_bell or alpha_spmm_alg1) and not tle_raw" -q

# Raw 独立验收，仍使用上述公用 accuracy 文件；检查实际编译与设备执行。
python -m pytest tests/pytest/test_spmv_csr_accuracy.py tests/pytest/test_spmv_coo_accuracy.py --mode quick -m "tle_raw and (spmv_csr or spmv_coo)" -q

# 九个 CSR/COO/CSC/BSR/BELL 主线；SELL 与 Alpha 可用前面的完整 marker 命令。
python tools/run_backend_tests.py --backend auto --phase accuracy --mode quick --ops spmv_csr,spmv_coo,spmv_csc,spmv_bsr,spmm_csr,spmm_coo,spmm_csc,spmm_bsr,spmm_bell --gpus 0 --results-dir results/spmx_accuracy --pytest-args='-m "not tle_raw"'

# 目标 DCU 的 normal 模式参数覆盖，先从 CSR 开始。
python tools/run_backend_tests.py --backend dcu --phase accuracy --mode normal --ops spmv_csr,spmm_csr --gpus 0 --results-dir results/hip_full --pytest-args='-m "not tle_raw"'

# 无硬件也可检查最终 runner 命令，dry-run 不代表执行通过。
python tools/run_backend_tests.py --backend hip --phase both --ops spmv_csr,spmm_csr --dry-run
```

`tools/run_backend_tests.py` 的默认后端是 `auto`；CUDA/HIP 在进入套件前，按 `--gpus` 中每个编号生成与 worker 相同的可见设备环境，分别检查实际运行时和 Triton target，避免选错设备导致全 SKIP。`--backend cuda` 要求 CUDA 构建，HIP 的 `torch.cuda.is_available()` 不会被误判为 CUDA。已有 `tools/run_cuda_tests.sbatch` 仍用于 CUDA，DCU 不需要改用该脚本。

HIP 的 `--gpus` 是父进程**可见设备列表中的编号**。例如父环境 `HIP_VISIBLE_DEVICES=3,5` 时 `--gpus 1` 选中 5，子进程内编号为 0。`ROCR_VISIBLE_DEVICES` 的调度器限制原样保留；继承的 HIP/CUDA mask 不会被扩成完整物理设备列表。

直接调用 CSR SpMV/SpMM 时，HIP 的 prepare/run、事件计时与默认 mixed 分支遵循输入张量设备，并恢复调用者的当前设备；双卡测试检查输入位于另一设备且使用非默认 stream 的情况。HCU 的 COO/CSC/BSR/SELL SpMV 与 COO/CSC/BSR/BELL SpMM 公开 prepare/run/计算入口也用统一 device guard 将整次调用（包括 Event）绑定到输入设备；异常时恢复调用者设备，CUDA 和其它后端不安装该 wrapper。

`--require-hcu` 验证 HCU compiler 身份，`--require-hip` 仅验证 HIP；二者不能同时传入。Raw 环境检查通过仅表明声明与工具可找到，输出中的 `kernel_compilation: not_run` 不可写成“Raw 编译通过”。硬件报告应同时记录通过与 skip 原因，避免用全 SKIP 作为验收成功。

## DCU sbatch 提交与选卡

[run_hip_tests.sbatch](../tools/run_hip_tests.sbatch) 只负责作业环境、选卡、预检和日志；测试参数放在 `--` 后，继续使用公共 runner、现有 pytest 或指定的 `.py` / `.sh` 文件。默认继承已配置的 DTK / PyTorch / FlagTree 环境，可通过 `--python` 指定 Python；不会自动启动容器或要求 TLE / Raw，因此当前 `0.6.0+hcu3.6` 可先验收普通 Triton 路线。CUDA 继续使用原有 `run_cuda_tests.sbatch`。

以下命令从仓库根目录执行；其他目录使用 `--repo`。Slurm 的分区、时间、资源参数放在脚本文件名**之前**，脚本的 `--gpus` 放在文件名**之后、分隔符 `--` 之前**。`--gres=gpu:2` 申请两张卡，`--gpus 0,1` 选择分配后可见的逻辑卡，不能用它申请资源或指定节点物理卡。GRES 名称和分区以所在集群为准。脚本保留调度器可见范围，将选中卡重新编号为 `0..N-1`，不要在公共 runner 参数中再次传 `--gpus`。

```bash
# 只检查参数、选卡映射和最终命令；不探测 GPU、不执行测试。
bash tools/run_hip_tests.sbatch --gpus 0,1 --dry-run -- \
  --phase accuracy --mode quick --ops spmv_csr,spmm_csr

# 公共 runner 按算子分配：SpMV 到第一张、SpMM 到第二张；先跑 FP32 核心用例。
sbatch --gres=gpu:2 tools/run_hip_tests.sbatch --gpus 0,1 -- \
  --phase accuracy --mode quick --ops spmv_csr,spmm_csr \
  --pytest-args='-k "(matches_dense_reference or op_matches_dense_reference) and float32" --maxfail=1'
```

直接 pytest 只启动一次；给它多张可见卡不会自动分摊用例。下面适用于**已经分配且当前可见两张 DCU** 的节点：卡 0 做 regular、卡 1 做 mixed，两路 smoke 均成功退出才进入 normal，两路 normal 均成功退出才打印完成。这里的 smoke 是明确选取的 quick 用例，不是新的 `--mode` 值；这些命令是所选算法的定向回归，不代表所有 SpMV / SpMM 算法覆盖。

```bash
(
  set -euo pipefail
  regular=(
    tests/pytest/test_spmv_csr_accuracy.py::test_spmv_csr_matches_dense_reference
    tests/pytest/test_spmm_csr_accuracy.py::test_spmm_csr_op_matches_dense_reference
  )
  mixed=(
    tests/pytest/test_spmv_csr_accuracy.py::test_spmv_csr_independent_mixed_boundaries
    tests/pytest/test_spmm_csr_accuracy.py::test_spmm_csr_independent_mixed_boundaries
  )
  run_pair() {
    local mode=$1 regular_filter=$2 mixed_filter=$3 failed=0
    bash tools/run_hip_tests.sbatch --gpus 0 --entry pytest -- \
      "${regular[@]}" --mode "$mode" -k "$regular_filter" -q --maxfail=1 &
    local regular_pid=$!
    bash tools/run_hip_tests.sbatch --gpus 1 --entry pytest -- \
      "${mixed[@]}" --mode "$mode" -k "$mixed_filter" -q --maxfail=1 &
    local mixed_pid=$!
    wait "$regular_pid" || failed=1
    wait "$mixed_pid" || failed=1
    return "$failed"
  }
  run_pair quick float32 tails
  run_pair normal 'float32 or float64 or complex64 or complex128' independent_mixed_boundaries
  printf 'Selected regular/mixed smoke and normal runs completed.\n'
)
```

每次调用写入独立的 `slurm_results/hip-<作业或手动标识>-<PID>/`，包含 `launch.txt`、`environment.json`、`environment.log`、`test.log` 和隔离的 Triton cache；直接 pytest 默认追加 `pytest.xml`，公共 runner 默认写入该目录的 `results/`。检查通过、失败和跳过数量，不能将全 SKIP 当成设备验收通过。自定义脚本可读取 `FLAGSPARSE_JOB_DIR`，显式 `--results-dir` 或 `--junitxml` 可覆盖默认报告路径。

包装器本地验证：既有 HIP runner 回归 27 项、新增 Bash 进程边界回归 9 项均通过，覆盖多卡顺序映射、runner 重编号、参数字面量透传、非法卡号拒绝、预检失败停止和测试退出码传播；Bash / 内嵌 Python 语法及 LF 检查通过。未在 Slurm 或 HCU 设备上执行这些作业。

正确性通过后，可复用公共 runner 做两组性能测试，统一保留每个算子的 CSV / JSON；以下两条顺序运行，不使用 profiler 干扰正式计时。默认 MatrixMarket 输入为 `tests/data`，`--synthetic` 追加合成边界矩阵；实际矩阵集通过 `--benchmark-input` 指定。

```bash
# regular：第一张可见卡，FP32 / FP64。
bash tools/run_hip_tests.sbatch --gpus 0 -- \
  --phase benchmark --ops spmv_csr,spmm_csr \
  --benchmark-warmup 10 --benchmark-iters 50 \
  --benchmark-args='--synthetic --alg auto --ops non --dtypes float32,float64 --index-dtypes int32,int64 --timing --perf-metrics' \
  --op-benchmark-args='spmm_csr=--dense-cols 8,32,65 --layout all'

# mixed：第二张可见卡，FP16 / BF16 输入以及同精度 / FP32 输出。
bash tools/run_hip_tests.sbatch --gpus 1 -- \
  --phase benchmark --ops spmv_csr,spmm_csr \
  --benchmark-warmup 10 --benchmark-iters 50 \
  --benchmark-args='--synthetic --alg auto --ops non --type-combos float16:float16:float16,float16:float16:float32,bfloat16:bfloat16:bfloat16,bfloat16:bfloat16:float32 --index-dtypes int32,int64 --timing --perf-metrics' \
  --op-benchmark-args='spmm_csr=--dense-cols 8,32,65 --layout all'
```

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

# 非 Raw TLE：显式算法名仍通过统一 CSR benchmark 入口分派。
python tests/test_spmv_csr.py --synthetic --alg auto,csr_vector_layout_reduce,csr_rowwindow_smem_reduce --dtypes float32 --ops non --index-dtypes int32,int64 --timing --perf-metrics --warmup 10 --iters 50 --csv-csr results/hip/spmv_tle.csv
python tests/test_spmm_csr.py --synthetic --alg csr_shared_multipanel --dtypes float32 --ops non --dense-cols 8,32,65,128 --layout all --timing --perf-metrics --warmup 10 --iters 50 --csv-csr results/hip/spmm_tle.csv

# Raw：CUDA/HCU 同一算法名，分别选择各自源码与编译链；先运行上面的 Raw pytest。
python tests/test_spmv_csr.py --synthetic --alg csr_warp_private_reduce,csr_cursor_stream_atomic --dtypes float32 --ops non --index-dtypes int32,int64 --timing --perf-metrics --warmup 10 --iters 50 --csv-csr results/hip/spmv_csr_raw.csv
python tests/test_spmv_coo.py --synthetic --alg coo_owner_stream_atomic --dtypes float32 --ops non,trans,conj --index-dtypes int32,int64 --timing --perf-metrics --warmup 10 --iters 50 --csv-coo results/hip/spmv_coo_raw.csv
```

`--no-cusparse` 是兼容历史命名的关闭 vendor baseline 开关，在 HIP 上同样关闭 hipSPARSE。一般先保留 baseline：版本、格式、索引、操作和完整精度四元组都匹配且真实 native 调用成功才可比较。支持表是候选筛选，不能替代本机库探测；不能笼统认为所有半精度都不支持。不可用的低精度 / 混精度组合保留 reason、N/A（CSV 空值）的 baseline / speedup，并继续报告支持的逻辑带宽等指标，不以其它格式或升精度结果冒充。正确性 reference 与性能 baseline 分开。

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

- [FlagTree HCU 安装手册](https://github.com/flagos-ai/FlagTree/wiki/User-manual-for-hcu)：HCU 推荐安装组合；本轮固定 `0.7.1a1+hcu3.6`，不是 NVIDIA 最新包的能力推断。
- [HCU alpha TLE 精确 tag 白名单](https://github.com/flagos-ai/FlagTree/blob/0.7.1a1%2Bhcu3.6/third_party/hcu/backend/tle_supported.py)、[HCU stable 白名单](https://github.com/flagos-ai/FlagTree/blob/0.7.0%2Bhcu3.6/third_party/hcu/backend/tle_supported.py)：版本间 layout / Raw 能力差异。
- [HCU Raw runtime](https://github.com/flagos-ai/FlagTree/blob/0.7.1a1%2Bhcu3.6/python/triton/experimental/tle/raw/hcu/runtime.py)：HIP 设备源码编译、LLVM 提取及导入；以精确 tag 的实现为准。
- [PyTorch HIP semantics](https://docs.pytorch.org/docs/stable/notes/hip.html)：HIP 复用 CUDA Python 接口与正确后端判定。
- [HIP porting guide](https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.1/how-to/hip_porting_guide.html)：查询 wave 宽度，避免硬编码 CUDA warp32。
- [HIP environment variables](https://rocm.docs.amd.com/projects/HIP/en/docs-6.4.1/reference/env_variables.html)：ROCR/HIP/CUDA 可见设备变量。
- [hipSPARSE generic API](https://rocm.docs.amd.com/projects/hipSPARSE/en/latest/reference/generic.html)：SpMV/SpMM 格式、精度与算法支持以安装版本为准。
- [ROCm Compute Profiler](https://rocm.docs.amd.com/projects/rocprofiler-compute/en/latest/what-is-rocprof-compute.html)：计数器与 Roofline 分析方法，硬件支持范围应另行核对。
- [rocprofv3 usage](https://rocm.docs.amd.com/projects/rocprofiler-sdk/en/latest/how-to/using-rocprofv3.html)：API/kernel trace 与可用 counters 查询。

本地 Windows Python 环境没有 torch、Triton，也没有可用的 HIP/DCU 运行时；`nvidia-smi` 能看到 RTX 2060，但这不等于已具备运行本项目的 CUDA/Triton 环境。CPU policy、CLI 组装、baseline 筛选、指标公式和静态语法检查可运行；GPU 编译、accuracy、Event benchmark、profiler 和实际加速比仍需按上述命令在目标 DCU 及 CUDA 回归机器执行。达到“优秀性能”应以这些实测结果为依据，不能由配置启发式或 CPU 测试单独认定。

2026-12-03 本地验证记录：相关算子策略、benchmark、计时、runner、后端 profile、支持表、注册表和包烟测合并运行 **531 passed，3 skipped**。三项跳过是依赖缺失的 CI 模块；新增 HIP GPU 回归因当前解释器没有 torch 而跳过，未产生设备正确性结果。`compileall` 与 `git diff --check` 通过；使用现有构建环境离线生成 wheel 并安装到隔离目录后完成包版本烟测，没有替换全局或厂商依赖。环境检查在没有 HIP/Triton 时按预期返回非零。

2026-12-04 测试组织调整：HIP GPU 回归合并回原有两个 CSR accuracy 文件，保持参数覆盖和算子 marker；后端自动分派无需修改。相关测试组织、后端 profile、runner 与 SpMV 策略检查 **124 passed**；AST 核对确认原有公用用例未变、迁移用例参数轴完整保留，语法检查通过。该调整未进行 GPU 实测。

2026-12-04 本轮非 CSR 补充核验：wave / tile 配置、HCU 与其它编译器隔离、device guard 的正常返回与异常恢复、既有 GPU 测试组织检查合计 **44 passed，2 skipped**；两个 skip 依赖当前解释器缺失的 torch。原有八个非 CSR 模块的 73 个 Triton JIT kernel AST 与改造前一致，调整集中在 HCU 路由、准备阶段及 launch。现有 Q4 公用 pytest 增补原生格式、精度和 logical-view 用例，但未在本机执行 GPU 验证。上述分组记录不是全仓库设备验收结果。

2026-12-04 最终联合验证：本轮相关的 HCU/HIP 策略、Raw ABI 与 wave64 模型、CSR/非 CSR 路由、设备上下文、runner、计时、benchmark 指标与 baseline、注册表和打包检查合计 **1448 passed，5 skipped**。5 个 skip 来自本机缺失的依赖；GPU accuracy 文件的单独 collection 因缺少 torch 报 5 个导入错误，未执行任何 GPU 用例。环境预检在缺少 HCU/Triton 时按预期返回非零。离线 wheel 构建、隔离安装烟测 **1 passed**，并核对 8 个关键模块/源码资源与最终工作区一致；语法与 `git diff --check` 通过。8 条直接 benchmark 命令通过实际 argparse 声明验证，12 个文档 marker 已注册，runner dry-run 通过。

CUDA 对照以本轮起点 `b53346a` 为准：修改文件中原有 **181 个 Triton JIT kernel AST** 与 CUDA Raw 源码均未改变；656 组 CSR SpMV、648 组 CSR SpMM、576 组 COO 配置以及最后队列调整的 470 组 CUDA 配置/拒绝行为对照一致。这些是静态及 host 配置证据，不代替 CUDA 设备回归。

完整 `tests/ci` 的首轮检查并非全绿：**1376 passed，23 skipped，14 failed**。其中 6 项是 Windows 默认编码读取既有 YAML 失败（设置 `PYTHONUTF8=1` 后对应组 **9 passed**），1 项要求预先安装 wheel（上述隔离安装后已通过）；另外 4 项依赖本机缺少权限的 Windows symlink，3 项是既有 delivery/Ascend 源码断言与当前实现不一致。本轮没有改这些无关实现或放宽断言，故不把相关分组通过写成全仓库 CI 通过。
