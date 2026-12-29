# CSR SpMV 标准输入与 CPU 参考

从 FlagSparse-main 根目录运行。CPU 端需要 PyTorch、NumPy、SciPy 和支持扩展精度 long double 的 C++17 编译器。默认调用 g++，可通过 CXX 指定兼容编译器的可执行文件。首次构建参考时在临时目录编译，进程内复用动态库。LDBL_MANT_DIG 必须大于 53，运行时也要通过有效位数探测，否则报告错误。CPU 核验无需 Triton。

## 只检查输入与参考计算

```bash
python -m unittest tests.test_standard_spmv
STORE=../FLAGSPARSE_STORE
MANIFEST=$(dirname "$(find "$STORE" -name matrix_check.csv -print -quit)")
python -m benchmark.standard.audit --manifest-dir "$MANIFEST" \
  "$STORE/suitesparse_validation_100" "$STORE/suitesparse_sample_100" > audit.jsonl
```

核对目录需要 matrix_check.csv 和对应数据集的同名 JSON。按 dataset_id 和 matrix_id 关联记录，每套清单应有 100 个不同 ID。清单缺项、重复或核对表冲突会中止该次运行。单个文件读取、结构校验或参考计算失败会保留 ERROR 行，整个命令返回非零。每个矩阵先加载 FP64，再独立加载 FP32，比对结构后分块统计从非零变成零的条目。大矩阵需要足够内存同时容纳两份 CSR 和加载临时数组。

每行 JSON 的 PASS 表示已核对输入并完成参考计算。这里不运行被测算子。参考值和绝对乘积和在内存中保留扩展精度，audit.jsonl 只写元数据。单行调试可调用 Reference(case).inspect_row(i)，返回用于展示的双精度值和存储行长。

## 在已有设备测试中启用

在已配置 FlagSparse 和 Triton 的 CUDA 或 HCU 环境中执行。

```bash
python tests/test_spmv_csr.py "$STORE/suitesparse_validation_100/Trec3.mtx" \
  --standard-input --alg auto --no-vendor --csv-csr trec3.csv

python tests/test_spmv_csr.py "$STORE/suitesparse_validation_100" \
  --standard-input --manifest-dir "$MANIFEST" --alg auto --csv-csr validation.csv
```

常规标准模式只支持真实矩阵文件、op=non、int32 列索引与行指针，以及 A、x、y 同为 FP32 或 FP64。省略 --manifest-dir 可单独检查本地文件。设备运行每次只使用一种精度，fp32_underflow_count 未配对时记作 N/A，配对统计见 CPU 核验。

- 复用 tests.mtx_fast.load_csr，保留显式零及下溢零。零基列号 j 的分子为 ((17*j+13) % 31)-15，分子和 7 按目标类型相除。CPU 参考与设备使用同一份已舍入的 A 和 x。
- 每个乘数先提升到 long double，逐行按 CSR 顺序累加乘积和绝对乘积。行长按实际存储条目计算。FP32 和 FP64 分别取 u = 2⁻²⁴ 和 2⁻⁵³。
- 实际值非有限时失败。尺度 s 为零的行必须输出零。其他行若 s / max(|ref|, LDBL_MIN) × 行长 × u ≥ 1，计入 noise_rows 并排除。剩余行要求 |y-ref| / s ≤ 4 × 行长 × u。max_bound_ratio 表示归一化误差与该上界之比，行号从零开始。
- 对同一份 FlagSparse 输出分别记录 allclose_status、row_bound_status。两者均通过时 status 才为 PASS。原有 max_error 属于 allclose，max_abs_error 来自扩展精度判定。出现错误请核对 status 和 reason，设备脚本保持原有退出码约定。
- HCU 标准模式下，hipSPARSE C API 的计时输出也按同一份参考值做两项检查，分别记为 vendor_allclose_status、vendor_row_bound_status。任一项失败时 vendor_status 为 FAIL，保留 vendor_ms。仅当双方均通过、计算精度一致且计时有效时，才填写 speedup_vs_vendor。raw_speedup_vs_vendor 仅用于诊断。
- 参考计算、输出回传和精度检查均在计时区间外。沿用已有 measure_route 计时，未实现独立的标准性能采样或排名。检查 CSV 中的 status 和 vendor_status，命令返回 0 也可能存在失败行。

### HCU Mixed

在 HCU 上给 CSR Non 的 `--type-combos` 增加 `--standard-input` 可使用同一周期向量。A 和 x 同为 float16 或 bfloat16，输出为同类型或 float32。需要复查旧用例时用 `--hcu-mixed-row-check` 替换 `--standard-input`，恢复 seed 2026 的随机向量。两个选项均省略时保持普通组合测试的原有行为。

先按实际存储精度量化 A 和 x，再精确提升到 FP32 供扩展精度参考计算。allclose 沿用原组合测试的 FP64 参考、目标输出舍入及容差。逐行上界使用 FP32 累加的 u；窄输出额外允许一次最终舍入的半个输出 ULP，包含次正规数。全零尺度仍要求精确为零。allclose_failed_rows 保存前 32 个失败位置的诊断，failed_elements 为总数。有限输入或参考结果转为目标类型时溢出记为 SKIP，分别记录 input_overflow_count 和 output_overflow_count，不自动缩放。实际算子产生的非有限输出仍为 FAIL。
