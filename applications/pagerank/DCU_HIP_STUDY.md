# DCU 全算法 PageRank 与 hipSPARSE FP64 对照

## 要回答的三个问题

1. 在同一张图上拿到合格的 Top-100，使用 FlagSparse 能否比原生 hipSPARSE FP64 更快？
2. 用同一个 FlagSparse 算法时，收益有多少来自降精度？保留该算法的 FP32、FP64 结果，避免把更换实现带来的提升都归给低精度。
3. 从 FP32 切到 FP64 能否兼顾速度和质量？同时看实际切换次数、排名、残差、数值通过次数以及计入转换后的耗时。只达到排名要求不能声称数值收敛。

入口为 `python -m applications.pagerank.collect_hip_study`。旧的 `collect_dcu` 和切换试验继续可用。此次只变乘法实现与精度策略，所有组用同一套原版更新和停止逻辑。

## 对照设计

|组名|每轮调用|目的|
|---|---|---|
|hipsparse_default / fp64|系统 hipSPARSE 通用 CSR SpMV 或 SpMM，默认算法，全 FP64|跨库性能基准|
|fp64、fp32|对应 FlagSparse 算法全程同精度|区分实现差异和精度差异|
|fp32_to_fp64|前 10 轮 FP32，之后换原始 FP64 转移矩阵及 FP64 状态|观察前段节省和后段精化|
|fp16、mixed|FP16 输入，分别写 FP16、FP32，迭代状态均保留 FP32|区分窄输出和宽输出|
|bf16_bf16、bf16_fp32|支持时用 BF16 输入，分别写 BF16、FP32，状态 FP32|覆盖 BF16 路径|
|direct、staged|前 10 轮 fp16，direct 随后转 FP32，staged 第 11 到 15 轮用 mixed，之后转 FP32|保留前期低精度切换对照|

`--switch-after` 只改变 fp32_to_fp64 的边界，要求为 5 的正整数倍并小于两个上限。FP32→FP64 是分段求解，当前库没有注册 FP32 输入直接写 FP64 的单步乘法。切换时将现有状态升精度，无法恢复已舍入的位。每种矩阵直接从同一份原始 FP64 转移矩阵构造，提前绑定和预热。注册图常驻显存，准备多份矩阵有额外空间开销。若停止时还未用到后一种精度，按实际步数解释，查 `switched_runs` 和每次的 `steps`。

PR 用均匀跳转向量，每轮一次 SpMV。PPR 用 32 个种子查询，每轮一次 SpMM，种子固定随机数种子 42，排名排除各自的种子。矩阵按行指向列、无权边处理，归一化成转移矩阵。阻尼 0.85，初始状态取跳转向量。所有组把状态放大 256 倍，跳转项同步放大，悬挂质量按放大的状态计算，验收时恢复原尺度。放大可以缓解小数下溢，无法消除舍入误差。

**在线任务**每 5 轮比较相邻检查点的 Top-100，按本地集合重合与按前一次分数计算的 NDCG 稳定规则，阈值各 0.99，全部列连续满足 3 次才停，上限 500 轮。在线不调用 FP64 单步确认。**等轮任务**从相同初值独立运行 45 轮，只在最后提榜。单独的 CPU FP64 参考解以 1e-12 为精度目标，离线逐列检查考虑并列的 Recall@100 和 NDCG@100 均至少 0.99。到上限后榜单达标也可以计入排名任务，停止原因另记。残差和 1e-6 数值质量另报。

## 图和算法覆盖

- 之前的四张对照图为 amazon0601、auto、cage12、roadNet-TX。另加仓库内 NACA0015、wave，两张均无悬挂点，平均每行分别约 6 和 14 个非零元。
- 扩展候选为 roadNet-CA、webbase-1M、amazon-2008、amazon0312、delaunay_n21、Hamrle3。按文件名在 `../matrix` 和 `tests/data` 查找。支持 `--data` 指定外部根目录，也可以重复传 `--matrix 路径` 替换整个名单。
- 运行前检查方阵、候选节点数、原始值非负、有效边和重复图。超过一千万节点或估算展开后超过一亿非零元的图暂缓，原因保存在 `screen.json`。工程矩阵按连接结构解释，用来检验不同稀疏结构，不能直接当作真实网页推荐案例。
- 由目标机当前 FlagSparse 公共 API 按六组输入输出精度分别列出 HIP CSR 非转置算法，SpMM 采用行主序。在并集上逐名调用，不用 auto 代替枚举。未满足请求的注册名在 `registry.json` 的 `outside_request`，个别精度不支持的组合记为 UNSUPPORTED。验证预热后的实际分派名称。范围限当前 PR/PPR 的 CSR 路径，不含 COO、CSC、块格式、转置和不同调参组合。
- hipSPARSE 通过仓库 `tests/cusparse_generic_baseline.py` 的原生绑定执行，保留此文件。记录库名、版本、算法、类型和工作区。厂商调用在独立进程运行。缺少库、接口不支持或执行失败时保留原因，不用其他库替代。

## DCU 执行

在集群加载 DCU 环境并激活 FlagTree HCU 3.6 虚拟环境，进入含 applications、src、tests 的目录。不限制仓库名称。子进程沿用当前解释器。默认选择本仓库 src，也可加 `--flagsparse-src /path/to/src` 并核对 environment.json 中的实际导入路径。每次使用新输出目录。

```bash
PR_PY="$(python -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FLAGSPARSE_BACKEND=rocm AMDGCN_USE_BUFFER_OPS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
OUT="results/pagerank/hip64_$(date +%Y%m%d_%H%M%S)"
MOD=applications.pagerank.collect_hip_study

# 先核对图，无需 GPU
"$PR_PY" -m "$MOD" --dry-run --data ../matrix --output "$OUT/plan"

# 只枚举当前 DCU 支持的算法
"$PR_PY" -m "$MOD" --probe-only --matrix tests/data/wave.mtx --output "$OUT/probe"

# 单图全算法，执行两类算子，只做一次重复用于排查
"$PR_PY" -m "$MOD" --matrix tests/data/wave.mtx --repeat 1 --output "$OUT/check"

# 正式全量任务
"$PR_PY" -m "$MOD" --stage all --data ../matrix --switch-after 10 \
  --fixed-rounds 45 --repeat 5 --output "$OUT/full"
```

如果队列有作业时长限制，可以将最后一条换成下面两条，分别提交。每个作业独立统计，不要再重复跑 all。

```bash
"$PR_PY" -m "$MOD" --stage pr  --data ../matrix --repeat 5 --output "$OUT/pr"
"$PR_PY" -m "$MOD" --stage ppr --data ../matrix --repeat 5 --output "$OUT/ppr"
```

## 结果与计时

|字段|区间|用途|
|---|---|---|
|product_ms|固定精度对预备好的同一输入连续调用 20 次，整段同步后除以 20，独立于查询|单次公开乘法 API 的平均成本，含调用开销|
|core_ms|固定轮数，从第一轮前同步到最后一轮后同步|传播、更新、类型转换和实际切换的总成本|
|query_ms|从注册请求物化至主机取得 Top-100 并完成同步|应用主指标，含必要的查询准备、更新、切换、在线判停、最终提榜与传输|

在线主结果用 `fixed_rounds` 为空且 `metric=query_ms` 的行。固定轮数任务也报告独立的查询总耗时。三个指标互有包含，不能相加。构图、预处理、矩阵上传、编译、绑定、预热、独立参考求解、全量分数回传、离线验收和写文件均在主计时之外。使用已有的 registered_query_to_host_topk_v4 计时，不从历史耗时估算扣减。该口径适用于重复查询，不代表首次加载成本。

先读 `audit.json` 查看覆盖、异常和源码一致性。再读 `summary.csv`，同一算子、显式算法、精度策略、轮次和指标分别汇总。每图取 5 次中位数，要求候选与基准所有重复、所有查询列排名均达标，且图、输入、参考、判停、设备、代码及计时协议一致。用基准耗时除以候选耗时，再对有效图等权取几何平均。每个比值旁的 pairs 为有效图数，空白代表没有可用配对。不同列的配对集合可能不同，必要时用 `pairs.csv` 取相同图的交集复核。厂商行用于展示基准耗时，不计算自比。

- vendor64_gm 衡量相对 hipSPARSE FP64 的应用收益。
- same32_gm 和 same64_gm 分别衡量相对同算法固定 FP32、FP64 的收益。只有前者也大于 1，才有证据说明候选优于该算法的常规 FP32。
- 用 `cases.jsonl` 查重复耗时、各阶段步数、失败列、停止原因、质量指标、分派与报错。无自动压缩包、无全量分数数组。实际运行需要保留 plan、screen、environment、registry、audit、cases 和两张 CSV。
- 退出 1 表示执行、覆盖或代码一致性异常，退出 2 表示存在缺图、筛除或厂商基准未通过。即使退出 0 也要看各策略通过数。单个低精度排名失败是实验结果。源码变化时停止生成加速比。
