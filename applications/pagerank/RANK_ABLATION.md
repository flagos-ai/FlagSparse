# 数值缩放与更新优化的 GPU 复测

默认自动识别 CUDA 或 HIP。海光平台建议先按 [DCU 验证步骤](DCU_PAGERANK.md) 跑通两种算子，再对照本文指标。正式采集加 `--gpu-platform dcu`，设备名仍为 `cuda:0`。

在已同步源码的 FlagSparse 仓库根目录使用 Bash。当前 Python 应能加载 FlagTree、PyTorch 和本库。以下命令默认使用 Triton 3.6 和 PyTorch 的 cuda:0 设备名。根据安装版本调整版本检查。输出目录使用时间和进程号，重复运行不会覆盖已有数据。

~~~bash
PR_PY="$(python -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$PWD/results/pagerank/ablation_$(date +%Y%m%d_%H%M%S)_$$"
COMMON=(--suite ranking --rank-ablation --rank-runtime controlled --scale 256
        --expected-triton-version 3.6 --device cuda:0 --seed 42
        --max-iter 500 --check-every 5 --warmup 2 --batch-sizes 32
        --spmv-alg csr_row_scalar_bound,csr_static_layout_reduce
        --spmm-alg csr_row_panel,csr_base)
echo "$ROOT"
"$PR_PY" -m applications.pagerank.collect_experiments "${COMMON[@]}" \
  --stage gpu-smoke --repeat 1 --output "$ROOT/smoke"
~~~

先检查 smoke 的 logs、junit 与 failures.jsonl。若环境、编译或算子执行出错，先排查，避免整批重复失败。若仅个别低精度组排名失败，仍可继续正式实验。下面两条独立执行，不使用 `&&` 串联。

~~~bash
"$PR_PY" -m applications.pagerank.collect_experiments "${COMMON[@]}" \
  --stage pr --repeat 5 --output "$ROOT/pr" \
  --matrix tests/data/amazon0601.mtx --matrix tests/data/auto.mtx \
  --matrix tests/data/cage12.mtx --matrix tests/data/NACA0015.mtx \
  --matrix tests/data/roadNet-TX.mtx --matrix tests/data/wave.mtx

"$PR_PY" -m applications.pagerank.collect_experiments "${COMMON[@]}" \
  --stage ppr --repeat 5 --output "$ROOT/ppr" \
  --matrix tests/data/amazon0601.mtx --matrix tests/data/auto.mtx \
  --matrix tests/data/cage12.mtx --matrix tests/data/roadNet-TX.mtx
~~~

如需检查计划，附加 `--dry-run` 并指定独立新目录。快速验证可各只用 cage12 和 amazon0601，覆盖无悬挂节点、有悬挂节点两种分支。可使用 `--rank-updates original,combined` 缩减到原版与完整优化。在有悬挂节点的图上 combined 实际执行 fused。只跑原版精度与缩放对照可用 `--rank-updates original`。默认执行全部适用路径。另开独立目录加 `--profile-phases` 可测正式迭代累计时间，该测量逐步同步，不与普通查询合并。

## 实验设计

- 每张图每批查询只求一次独立 FP64 参考。每个稀疏算法在相同查询和判停条件下，FP64 只测 scale=1，FP32、fp16_fp16、fp16_fp32 各测 1 和 256。低精度输入下两个模式都保留 FP32 迭代状态，区别在乘积输出精度。FP32 的两档用于核验缩放等价性。配置顺序按种子打乱，同一配置的五次重复连续运行。
- original 保留原版。skip 只对无悬挂节点图省略质量求和，预先生成固定跳转系数。fused 保留正常求和，用独立 Triton 内核融合阻尼、跳转项、状态写回和下一轮输入转换。combined 同时使用两项。存在悬挂节点时只运行 original 与 fused，保证概率质量正确分配。每个算法无悬挂节点时 28 组，有悬挂时 14 组。CPU 阶段仅 FP32/FP64 和非融合路径。
- 所有路径先预热一次完整更新，再计查询时间。融合内核只读取 FlagSparse 输出，不依赖其内部实现。首次 RHS 会在每次正式求解时重新初始化。无额外精度切换、自适应探测或在线读取最终答案。
- 每列 Top-100 并列感知召回率与 NDCG 均至少 0.99，PPR 排除起点。所有列、所有重复均合格才给加速比。MAX_ITER 时的最终输出也会独立验收，要另外检查 termination_counts。数值残差只作诊断。

## 读结果

优先看各目录 summaries 下的 summary.csv。rank_update、scale、precision、algorithm 标识各组。median_rank_query_ms 包括查询准备、迭代、在线 Top-K、确认和输出。不包含 JIT、一次性图准备及离线 FP64 计算。倍率为对照时间除以当前时间，大于 1 表示更快。

|字段|对照组|
|---|---|
|speedup|同算法同更新的未缩放 FP32|
|vs_same_scale_fp32|同算法同更新同缩放的 FP32|
|vs_fp64|同算法同更新的未缩放 FP64|
|vs_unscaled|同算法同更新同精度的未缩放版本|
|vs_original_update|同算法同精度同缩放的原版更新|
|vs_original_fp32|同算法原版未缩放 FP32|
|vs_fastest_fp32|同更新下此次所有算法中最快的合格未缩放 FP32|
|vs_best_fp32_overall|同一查询下此次所有算法、更新、缩放中最快的合格 FP32|

倍率空缺时查 failure_class、eligible、通过列数和最差分数。对照本身不合格也不给倍率。若只有 vs_original_fp32 大于 1，不能归功于精度降低。小幅差距需换顺序复测。缩放作用看未缩放和缩放的通过率、迭代次数及耗时。输出位宽作用比较同条件下的 fp16_fp16 和 fp16_fp32。

bundle_manifest.json 仅记录目录清单。返回码 2 可能源于预期的排名不合格，后续组和汇总仍会执行。看 experiments 下的 application.jsonl 和 failures.jsonl 区分 RANKING_FAIL、UNSUPPORTED 和执行错误。环境预检失败会阻止 GPU 阶段。保留整个结果目录即可，不需要原矩阵副本或压缩包。
