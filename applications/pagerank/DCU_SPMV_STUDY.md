# 海光 DCU 上的 PageRank 混合精度复测

核心问题是，FP32 也用同等优化之后，FP16 输入、FP32 输出的 SpMV 能否让用户更快拿到合格的前 100 名。实验只做全局 PageRank，用一列分数向量调用 FlagSparse。已有的 `retest_dcu_spmv.sh` 仍可复现缩放前后的旧四图实验。

## 运行

在有 `applications/` 和 `src/flagsparse/` 的目录运行。先进入海光的 FlagTree 3.6 环境，使用已分配的可见设备。新版本应完整同步 `applications/pagerank/`，另需提供带这五个算法的 FlagSparse。

推荐直接运行脚本。第一行只预览，第二行完成 GPU 测试、短验收和正式采集。脚本会为两次运行分配不同目录。可用 PR_OUTPUT 指定一个新目录，用 PR_DATA 和 PR_LEGACY 覆盖矩阵路径。

```bash
bash applications/pagerank/retest_dcu_spmv_study.sh --dry-run
bash applications/pagerank/retest_dcu_spmv_study.sh --stage all --fixed-rounds 45 --repeat 5
```

等效的分步命令如下，已执行脚本就无需重复。

```bash
(
set -e
if [ -f "$HOME/.hcu-flagtree.env" ]; then source "$HOME/.hcu-flagtree.env"; fi
PR_PY="$(python -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
export FLAGSPARSE_BACKEND=rocm AMDGCN_USE_BUFFER_OPS=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
ROOT="results/pagerank/spmv_study_$(date +%Y%m%d_%H%M%S)_$$"
echo "$PR_PY  $ROOT"
"$PR_PY" -m pytest -q -c applications/pagerank/pytest.ini \
  applications/pagerank/tests/gpu/test_fused_update.py \
  --require-flagtree --expected-triton-version 3.6
rc=0
"$PR_PY" -m applications.pagerank.collect_spmv_study \
  --stage all --legacy-dir tests/data --data-dir ../matrix \
  --fixed-rounds 45 --repeat 5 --output "$ROOT" || rc=$?
if [ "$rc" -eq 2 ] && [ -f "$ROOT/formal/pr/geomeans.csv" ]; then
  echo "有排名未达标，已保留合格对照和失败诊断"
elif [ "$rc" -ne 0 ]; then
  echo "执行异常，请检查 $ROOT 下的 screen.json、check/pr/logs 或 formal/pr/logs"
  exit "$rc"
fi
cat "$ROOT/status.json"
echo
echo "实验目录 $ROOT"
)
```

- 只检查计划可单独运行 `python -m applications.pagerank.collect_spmv_study --dry-run --output results/pagerank/plan_01`。每次用新目录。预览不读取矩阵内容，不编译核函数。
- `--stage all` 先取 cage12 做一次短验收（缺失时用第一张合格图），包含固定 10 轮和在线两部分。然后独立采集全部可用图。短验收不参与正式统计。可换成 `--stage check` 或 `--stage formal` 单独跑一段。
- 重跑单例可追加 `--matrix ../matrix/amazon-2008.mtx --spmv-alg csr_rowboundary_stream_reduce`。多个文件重复写 `--matrix`，多个算法用逗号。需要更多固定轮次时改成 `--fixed-rounds 20,45,60`。正式阶段每增加一个轮次都会新增一组独立查询。
- 可以用 `--flagsparse-src /实际位置/src` 指定算子库。默认选择当前项目的 src，找不到时检查环境中安装的包。每次输出解释器和包路径，采集器检查 ROCm、海光 HCU、FlagTree 3.6 和实际算法路由。HIP 版 PyTorch 的设备名沿用 `cuda:0`。
- 返回 0 表示最后阶段全部合格，2 且存在正式汇总表示有质量失败，1 或异常中止要先查日志。运行中不要改源码。没有本次的真实设备结果前，不能把脚本测试当成提速证据。

## 为什么选这些图和算法

旧四图优先从 tests/data 读取，新增图优先从 ../matrix 读取。找不到时互相补查，兼容同名子目录。按行指向列解释为无权图，合并重边、保留自环、按出度归一化并转置。负权、复数、缺失、非方阵等不符合规则的输入记录到 screen.json，内容相同的图只收一次。筛选仅检查输入，不按速度或排名好坏删图。筛选上限 1000 万节点、展开后最多 1 亿个条目。先核对实际覆盖再汇报。

| 图 | 用途 |
|---|---|
| amazon0601、roadNet-TX | 与上周 CUDA 和前一轮 DCU 对齐，观察长尾和大量短行 |
| auto、cage12 | 无悬挂节点，最适合验证减少中间状态写回 |
| roadNet-CA、webbase-1M | 道路网络和网页图，检验行长差异较大时的访存表现 |
| amazon-2008、amazon0312 | 商品关联图，检验同类图上结果能否重复 |
| delaunay_n21、Hamrle3 | 三角网格和工程矩阵的结构测试。若原始值含负数，按原有规则拒绝，绝不取绝对值 |

旧对照为逐行处理的 `csr_row_scalar_bound` 和多线程协作归约的 `csr_static_layout_reduce`。新增 `csr_rowboundary_stream_reduce`、`csr_owner_state_stream_atomic`、`csr_owner_selective_tle_atomic`，分别考察按行边界归约、分段原子累加、选择性合并后原子写入。独立算子测试中三者混合精度分别在 19/32、8/31、5/30 张自身合格图上快于这三者中最好的 FP32。归一化后矩阵和向量都会改变，必须在应用中重新测。算法通过 prepare_spmv_csr 和 flagsparse_spmv_csr_run 的公开接口调用，应用只操作输入、输出和控制逻辑。

## 测哪些处理

使用均匀初值和个性化向量，阻尼 0.85。主对照都放大 256 倍。FP32、FP16 输入和输出、FP16 输入和 FP32 输出三组均参与。后两种的分数更新用 FP32，不能称为全流程 FP16。原版额外测未缩放的 FP32 与 FP64。未缩放的两种低精度已经在旧四图采过，这批不重复。

| 记录名 | 改动 | 主要比较 |
|---|---|---|
| original | 保留逐步复制、悬挂求和和分开的更新 | 原始参照 |
| skip | 仅无悬挂点时跳过求和 | 能节省多少通用工作 |
| combined 或 fused | 旧 Triton 融合，写出分数和下轮输入。有悬挂点时记作 fused | 与 skip 或 original 比，拆出旧融合效果 |
| stream | 新融合。无悬挂点时，低精度中间轮只写下一轮实际读取的 FP16 输入。检查轮和终轮仍直接计算 FP32 分数。有悬挂点时预存节点索引，每轮从完整分数中求和。FP32 直接读状态缓冲 | 与旧融合比，检验减少写入是否对低精度更有利 |
| late | 原更新，第一次排名观察推迟到第 10 轮 | 单独测减少检查的影响 |
| stream_late | 新融合和推迟检查一起启用 | 与 late 和 stream 分别比较 |

原来在第 0、5、10 轮等观察排名。推迟后从第 10 轮开始，每 5 轮观察，预算末尾一定检查。初始有限性检查保留。连续三次非初始排名稳定后做 FP64 单步确认。最早可能停止的轮次由 15 变成 20，所以必须同时看多跑了几轮和少查了几次。上限 500 轮。两种在线策略分开汇总，固定轮数不运行 late 和 stream_late。

单次 SpMV 用已准备的算子连续调用 20 次取均值，只在原版在线配置测。固定 45 轮不做中间检查，分别计传播和含准备、最终 Top-K 返回的查询。在线查询计入实际停止检查和返回。离线参考解、编译、绑定、预热和最终质量审计不算入热查询耗时。每配置正式重复 5 次取中位数，每次前 100 名的并列感知召回率和 NDCG 均需达到 0.99。固定 45 轮若质量不达标，原始时间仍可诊断，但不进入合格加速比。

## 拿到数据后如何判定

把整个新结果目录保留即可。不会生成自动压缩包、完整分数数组、每轮排名列表或矩阵副本。bundle_manifest.json 只是采集清单。

1. 查根目录 screen.json 和 status.json。确认实际入选的图、是否存在执行异常。正式统计只看 formal/pr。
2. 在 geomeans.csv 先筛 rounds 为 online，precision 为 fp16_fp32，algorithm 为某个固定算法。vs_fp32 为同图、同算法、同更新的 FP32 查询时间除以混合精度时间，再对各图比值求几何平均。每列旁的 _n 是有效配对图数。qualified 是该精度自身合格数。两者都要报。不同旧融合分支的图集不同。
3. 对比 original_matched 和 new_matched。它们只用原版和改版两种精度全合格的交集。precision_gain 是后者除以前者，超过 1 才说明精度优势扩大。same_precision_gain 仅反映同精度更新前后是否加快。若两种精度都快了 20%，这一项可以很高，precision_gain 仍约等于 1。
4. vs_fastest_arm 对照同种更新下最快的合格 FP32。vs_fastest_all_updates 进一步允许 FP32 使用所有更新和检查时机，均在 256 倍下比较。best_per_graph 表示分别按各精度实测最快结果事后选算法，仅作潜力估计。它不能代表无需调优的部署收益。
5. 在 study_pairs.csv 对齐到同图。original_product 是原版单次算子比值，固定轮的 propagation 是平均每轮传播比值。timings.csv 的 observed_skipped_state_writes、observed_rank_observations、observed_topk_extractions、observed_fp64_checker_calls 和 observed_iterations 分别说明减少了多少次完整写回、查了多少轮、提取了几次榜单、调用了几次校验、共跑了多少轮。检查和确认计时可能嵌套，不直接相加。
6. 单次快、传播不快，优先查数据写回和悬挂求和。传播快、在线不快，优先查额外迭代和确认。若达标覆盖下降或差异处在重复计时的波动范围，保留原策略，并把优势限定在复现过的图类。只有同等质量下持续胜过同样优化的强 FP32，才可称为应用层的净加速。
