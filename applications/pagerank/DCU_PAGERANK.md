# 海光 DCU 上验证 PageRank

## 12 月 16 日补测上周 CUDA 的两个 SpMV 算法

在含有 `applications/` 的项目目录中，用已分配海光卡的 Bash 环境运行。项目目录名可任意。脚本会在存在时加载 `~/.hcu-flagtree.env`，沿用当前 Python 和可见卡设置，优先使用项目的 `src/flagsparse`。采集前检查 HCU 和 FlagTree 的 Triton 3.6 环境。PyTorch HIP 使用 `cuda:0` 设备名。

~~~bash
# 可选，只检查本地文件并生成命令，不做编译或实测
bash applications/pagerank/retest_dcu_spmv.sh --dry-run

# 正式执行，自动先在 cage12 上检查两个算法
bash applications/pagerank/retest_dcu_spmv.sh
~~~

默认在 `tests/data` 读取与上周相同的四个文件。若它们放在相邻的 matrix 目录，可以用 `PR_DATA=../matrix bash applications/pagerank/retest_dcu_spmv.sh`。只读取所列文件，目录下其他矩阵不参与。指定 `PR_OUTPUT` 可以改用一个尚不存在的输出目录。

选择 `csr_row_scalar_bound` 和 `csr_static_layout_reduce`。12 月 16 日首批 DCU 的 SpMV 用了另两种算法，不能直接归因于平台。SpMM 的 `csr_row_panel` 已测，本次连预检都只运行 PR / SpMV。若 `csr_static_layout_reduce` 在当前 FlagTree 缺少 TLE 的 `gpu.set_layout` 或编译失败，保留报错目录。可以用以下命令单独采完另一个算法，单算法结果只代表这一种实现。

~~~bash
PR_MV=csr_row_scalar_bound bash applications/pagerank/retest_dcu_spmv.sh
~~~

正式阶段等价于以下命令。已执行上面的脚本就无需重复跑。直接调用时没有脚本末尾与历史输入哈希的自动核对。

~~~bash
if [[ -f "$HOME/.hcu-flagtree.env" ]]; then source "$HOME/.hcu-flagtree.env"; fi
PR_PY="$(python -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$PWD/results/pagerank/dcu_spmv_$(date +%Y%m%d_%H%M%S)_$$"
"$PR_PY" -m applications.pagerank.collect_dcu \
  --stage pr --data-dir tests/data \
  --matrix amazon0601.mtx --matrix auto.mtx --matrix cage12.mtx --matrix roadNet-TX.mtx \
  --spmv-alg csr_row_scalar_bound,csr_static_layout_reduce \
  --rank-updates original --repeat 5 --fixed-rounds 10,20,30,45,60 \
  --output "$ROOT/formal"
~~~

### 控制变量与计时

沿用 12 月 9 日 CUDA 的无权图、行到列方向、均匀初值和均匀跳转、阻尼系数 0.85、种子 42、预热参数 2、重复 5 次。保留原版更新，关闭融合、跳过悬挂节点、跨轮换精度与自适应。每图每算法有七组，FP64 只测原尺度，FP32、FP16 输入且 FP16 输出、FP16 输入且 FP32 输出各测 1 和 256 倍。两种 FP16 输入方案都保留 FP32 迭代状态。缩放只改变计算中数值的量级，评分前恢复原尺度。脚本末尾将图和查询哈希与历史 CUDA 记录逐项核对，四图一致应显示 `CUDA input identities verified: 4/4`。这只能证明输入一致，硬件、编译器和算子版本仍可能不同。

| 观察对象 | 测量方法 | 回答的问题 |
|---|---|---|
| 单次 SpMV | 在每次在线查询和离线验收结束后，准备好初始输入，重复调用同一绑定的 API 20 次，用整段同步墙钟时间除以 20，取 5 组的中位数 | 在这张图上混合精度乘法本身快不快？包含 API 调用和发射开销，不能当作纯内核计时 |
| 固定轮次传播 | 每个 N 独立重启，连续跑 N 轮，只在整段首尾同步计时，包含输入转换、SpMV、悬挂质量和分数更新 | 单次优势还剩多少？每轮均值为整段时间除以 N |
| 固定轮次查询 | 计入查询准备、初始化、上述传播、最终一次 Top-100 提取和返回。中间没有排名检查、FP64 确认和提前停止 | 相同轮数下谁更快，排名是否足够好？ |
| 在线查询 | 维持 controlled 规则，每 5 轮检查，稳定检查参数 3，按需使用 FP64 的 legacy_segbin 确认，上限 500 轮 | 计入实际停止代价后，最终交付合格排名能否加速？ |

离线 FP64 参考解、最终质量评估、绑定和编译不计入查询。所有查询都用同一严格验收，Top-100 的并列感知召回率和 NDCG 均须达到 0.99。五次都达标才进入正式加速比比较。固定轮次标记为 `FIXED_ROUNDS`，不能当作提前收敛。单次、固定传播与在线计时来自不同测量，不能直接相减来精确分摊开销。

### 如何读取结果

脚本默认生成 `results/pagerank/dcu_spmv_时间_进程号/`。只使用 `formal/` 做正式统计，`check/` 单独保留。默认正式阶段每种停止方式为 4 图 × 2 算法 × 7 组，共 56 项。在线加五档固定轮数共 336 项、1680 次查询。仅保存紧凑证据，不保存完整向量、逐轮排名数组或压缩包。

- `formal/status.json` 为最终状态。底层命令遇到不合格排名可显示 FAILED 和退出码 2。外层会核对实际算法、重复数、计时和检查次数，只有确认完整时才分为 PASS 或 QUALITY_MISS。脚本接受这两种状态。ERROR 要查看 `formal/pr/logs/` 和对应的 `failures.jsonl`，小试出错则先看 `check/pr/`。
- `formal/pr/timings.csv` 含 336 条配置记录，通过 `mode` 和 `fixed_rounds` 区分在线与各轮次。`observed_*` 为执行成功的实测中位数，涵盖排名未达标的情况。`raw_product_ratio_fp32` 和 `raw_step_ratio_fp32` 分别表示同尺度 FP32 与候选的单次乘法、每轮传播时间之比，仅供定位性能。前者记录在在线行，后者记录在固定轮次行。
- 先看 `passed`、`eligible` 和两项最差排名指标，再看完整查询比值。`vs_same_scale_fp32` 控制相同缩放，`vs_original_fp32` 对照未缩放 FP32，`vs_fp64` 对照未缩放 FP64，`vs_unscaled` 对照同精度未缩放版本。都限定同图、同算法、同停止方式和轮数。大于 1 才更快。缺值不能记为 0 或 1，缩放挽救的失败案例应报告通过率变化。
- `formal/pr/best.csv` 有 96 条，逐图逐轮次列出各精度合格的最快配置。正式判断先看逐对比较，再看最快实现，避免把换算法的收益记到精度上。保留整个输出目录方便核查实际路由、重复记录和失败日志。

## 12 月 15 日后的正式实验

**要回答的问题是，在同一张海光卡上，达到同样的 Top-100 质量时，低精度输入配合缩放和更新优化，能否缩短一次完整查询？**

海光 BW / gfx936 的交接批次已经验证 192 项公共算子测试、60 项应用乘法和 1 项独立检查。30 组实际求解使用 128 节点的 ranktoy，PPR 只有 8 列，未缩放，重复一次。10 组 FP32/FP64 达到残差要求，20 组 FP16/BF16 输入在第 200 轮仍超限。该批次可以确认调用链，无法回答真实图排名和性能问题。旧脚本中的 PR_MTX 只追加乘法测试，HCU_PR_SOLVE=1 仍求解小图。新入口直接调用现有排名采集器，不用启动旧脚本或并行运行 Raw。

### 运行

在海光节点用 Bash 执行。只需当前 Python 能找到更新后的 applications.pagerank 及配套 tools/ci。通常在包含 applications 的目录启动即可，也可从其他目录通过 PYTHONPATH 引入应用。无固定目录名、版本后缀或 Git 仓库要求。若节点已分卡，保留现有可见卡设置，尽量独占一张卡。

~~~bash
if [[ -f "$HOME/.hcu-flagtree.env" ]]; then source "$HOME/.hcu-flagtree.env"; fi
PR_PY="$(python -c 'import sys; print(sys.executable)')"
ROOT="$PWD/results/pagerank/dcu_$(date +%Y%m%d_%H%M%S)_$$"
echo "$PR_PY  $ROOT"
run_pr_dcu() { "$PR_PY" -m applications.pagerank.collect_dcu "$@"; }
"$PR_PY" -m applications.pagerank.screen_matrices --data-dir ../matrix --output "$ROOT/scan" &&
run_pr_dcu --stage all --manifest "$ROOT/scan/selected.json" --output "$ROOT/run"
~~~

默认依次跑 smoke、PR、PPR。每次指定**新目录**。collect_dcu 优先使用同一项目的 src/flagsparse，即使环境里装了其他版本。只有本地源码不存在时才提示并查找当前 Python 环境的包。需要切换算子库时在 collect_dcu 命令加 --flagsparse-src /另一个项目/src，参数指向包含 flagsparse 的目录。显式路径错误直接报错。子进程加载路径与本次所选路径不一致也会报错。启动日志打印选择结果，实际路径查 backend.jsonl 的 environment.flagsparse_import_path。输入矩阵和算子库可以在不同位置。预检仍要求 HCU 版 FlagTree 和 Triton 3.6，使用首张可见卡 cuda:0。

### 矩阵路径和选图依据

默认目录是 PageRank 所在项目根目录的上一级 matrix。从项目根目录执行时即 ../matrix。省略 --data-dir 时始终按应用位置找，显式传入相对路径时以启动位置为准。筛选只用 CPU，递归读取 .mtx 文件。结果写入 scan，正式采集写入 run，保留两者供分析。若只想先看选图，先单独执行上面的 screen_matrices 命令。

|输出|作用|
|---|---|
|screen.csv|逐文件记录状态、原因、行列数、传播矩阵非零元、行长和悬挂节点等。selected 是首批，其余通过的标为 eligible。重复图标为 duplicate|
|selected.json|默认最多六张。先保留可用的历史六图，缺项时按悬挂节点、规模、行长、行长差异补齐。只看结构，不按性能选图|
|eligible.json|所有通过结构检查且去重的图，包含首批。需要全测时用这个文件替代 selected.json，无需连续跑两份|

筛选要求方阵、实数非负或 pattern，至少 102 个节点，确保 PPR 排除起点后仍有超过 100 个候选。正式加载器会检查非有限值、负值和归一化，筛选时还会排除空图和只有自环的图。按传播矩阵和图语义的哈希去重。通过筛选仍需正式 FP64 排名验收，不能据此保证每个查询都有可区分的排名。

默认暂缓超过 200 万节点或对称展开上界超过 2000 万条目的矩阵，标为 deferred。此为首批资源预算，不是硬件上限。可按节点资源调整 --max-nodes 和 --max-expanded-nnz，选图数用 --limit 调整。清单记录绝对路径和 SHA256，文件移位或内容变化后应重新筛选。没有可用图时保留报告并返回 2，命令中的 && 阻止 GPU 采集。

不使用清单时可以重复传 --matrix 指定文件，覆盖任务的默认列表。绝对路径直接使用，相对文件名按数据目录解析。--stage all 的 smoke 仍用 ranktoy，PR 和 PPR 都使用指定清单。未指定 --matrix 或 --manifest 时只按下面的历史文件名加载，不扫描目录。

本地 tests/data 的 10 张示例矩阵中，6 张能直接通过当前无权图加载器。ASIC_680ks、cfd2、filter3D 包含负值，当前加载器先检查原始值再转无权图。GL7d14 是 171375 × 47271 的矩形矩阵。这些数量只适用于示例目录，节点 ../matrix 的统计以 screen.csv 为准。

默认 PPR 的四图沿用此前的共同对照集，涵盖长短行差异大的商品共购图、短行道路网，以及两张规模不同的中等行长结构图。NACA0015 和 wave 也是可用的结构图。原先为节省 32 列求解耗时只对这两张做 PR。如果要两种任务都测六图，可以用下面的命令**替代**上面的默认 all。按当前数据共 560 组、2800 次正式求解。

~~~bash
graphs=()
for name in amazon0601 auto cage12 NACA0015 roadNet-TX wave; do
    graphs+=(--matrix "$name.mtx")
done
run_pr_dcu --stage all "${graphs[@]}" --output "${ROOT}_six"
~~~

若已跑完默认任务，只需补测两张 PPR。相同文件放在其他目录时加 --data-dir 指定该目录。

~~~bash
run_pr_dcu --stage ppr --matrix NACA0015.mtx --matrix wave.mtx --output "${ROOT}_extra"
~~~

以下为可选命令，各行独立使用。已跑 all 无需再跑分项。使用筛选集时给除 smoke 外的命令加 --manifest "$ROOT/scan/selected.json"。pilot 传入清单时每张图跑一次。

~~~bash
# 仅生成命令计划，不加载 GPU
run_pr_dcu --stage all --dry-run --output "${ROOT}_plan"
# 仅做环境、GPU pytest、ranktoy 上的两类算子和正式更新路径检查
run_pr_dcu --stage smoke --output "${ROOT}_smoke"
# 两张真实图，各算子跑一遍，不用来下性能结论
run_pr_dcu --stage pilot --output "${ROOT}_pilot"
# 已经跑过 smoke 可以单独安排或补跑某个任务
run_pr_dcu --stage pr --output "${ROOT}_pr"
run_pr_dcu --stage ppr --output "${ROOT}_ppr"
# 若仅融合更新编译或等价性测试失败，先保留原版与无悬挂优化
run_pr_dcu --stage all --plain --output "${ROOT}_plain"
# 可选的历史算法对照，先在海光重验，单独统计
run_pr_dcu --stage all --spmv-alg csr_row_scalar_bound,csr_static_layout_reduce \
  --spmm-alg csr_row_panel,csr_base --output "${ROOT}_previous"
~~~

### 固定的比较条件

|任务|正式输入|海光主算法|在线 FP64 检查器|
|---|---|---|---|
|PR，SpMV|amazon0601、auto、cage12、NACA0015、roadNet-TX、wave，均匀初始向量|csr_rowboundary_stream_reduce、csr_owner_state_stream_atomic|legacy_segbin|
|PPR，SpMM|amazon0601、auto、cage12、roadNet-TX，32 个种子列|csr_row_panel、csr_shared_multipanel|csr_row_panel|

这四个算法在交接批次都实际执行过。SpMV 选流式归约与原子写回两条路径，SpMM 选行面板与共享存储多面板，后者使用非 Raw TLE。暂不额外加入第三条 SpMV 原子路径 csr_owner_selective_tle_atomic，控制运行时间。选择依据是接入证据和算法差异，尚未证明它们是海光上最快的算法。可用 --spmv-alg 或 --spmm-alg 传显式名称，多个名称用英文逗号放在同一次调用中。不同批次的最快值不混算。

1. 以非零结构为无权图，行指向列，由出度归一化得到传播矩阵。来自非网络领域的矩阵只作为结构压力测试。固定随机种子 42，PPR 排名排除起点。查看 queries.json 确认列起点。小图允许重复，四张正式 PPR 图按本地数据生成的 32 列各自无重复。
2. 每个算法和更新版本测 7 组。FP64 只测 1 倍。FP32、FP16 输入/FP16 乘积输出、FP16 输入/FP32 乘积输出各测 1 倍和 256 倍。两种 FP16 输入均保留 FP32 迭代状态。放大状态能减少微小值下溢，无法恢复已经舍入的矩阵权重。此处检验固定精度算子，不额外加入分阶段切换或自适应探测。
3. 无悬挂节点时测原版、只省略悬挂求和、只做 Triton 融合更新、两者同时开启。amazon0601 和 roadNet-TX 分别有 955 和 13466 个悬挂节点，保留正常求和，只测原版和融合版。pilot 用 cage12 和 amazon0601 各覆盖一种情况。正式 PR 有 280 组，PPR 有 168 组，每组重复 5 次，共 2240 次求解，另有小图检查。原版与其他版本使用同样的 controlled 排名判停。
4. 阻尼系数 0.85，每 5 轮检查，稳定窗口 3，最多 500 轮。最终按独立 CPU FP64 参考验收。每次重复每列的并列感知 Top-100 召回率和 NDCG 都须达到 0.99。迭代到上限的输出也做验收，需同时报告这种情况的数量。数值残差保留作诊断。每组先预热算子 2 次及完整更新 1 次，比较完整查询耗时的中位数，含准备、迭代、在线检查、确认和输出，不含初次编译、一次性图处理和离线验收。

### 返回码和交付数据

- 根目录 status.json 的 PASS 表示该阶段全通过。QUALITY_MISS 表示采集完成，有排名未过或不适用，剩余阶段继续。ERROR 表示执行、证据或路由异常，smoke 出现 ERROR 时不启动正式批次。单独运行 pr、ppr 或 pilot 会各自执行设备预检，但不会自动执行 smoke。返回码分别是 0、2、1，参数错误也可能返回 2，先确认 status.json 是否存在。底层 bundle_manifest.json 的 FAILED 可能仅因某组排名未达标。
- 先看 pr/best.csv 和 ppr/best.csv，每张图按精度统计合格组数和总组数，列出最快合格配置。vs_best_fp32 和 vs_best_fp64 为相应最快合格对照耗时除以当前耗时，大于 1 才快。空白表示缺少合格数据。每图挑最快只能说明本批观测上限。论文主表仍应给出固定配置在全图上的合格率、胜图数以及共同合格图上的加速比几何平均，PR 与 PPR 分开。
- 用 summaries 下的 summary.csv 比较同算法、同缩放、同更新的 vs_same_scale_fp32，区分精度收益与更新优化。看 vs_unscaled、vs_original_update、median_iterations、termination_counts、median_rank_check_ms 解释差异。完整指标见 [消融实验说明](RANK_ABLATION.md)。
- 出错先看各阶段 logs、junit 和 experiments 下的 application.jsonl、backend.jsonl、failures.jsonl。新入口核验每个主算法实际路由、FP64 检查器请求和预执行状态、重复编号与汇总覆盖。检查器元数据可能只给出 alg_requested，不能据此声称其内部路线已独立核实。保留整次结果目录即可，不复制矩阵、不导出完整分数数组、不自动压缩。

---

## 手动调用原采集器的参考命令

以下保留早期算法组合，供独立排查。与上面的默认海光组合分开统计。

在已分配的海光节点上激活能跑通 FlagSparse 的 DTK、HIP PyTorch 和 FlagTree HCU 环境。进入本次同步的仓库根目录，使用 Bash。不要把 NVIDIA 的虚拟环境直接复制到海光节点。沿用作业分配的可见设备，命令使用首张可见卡。多卡时确保目标卡是当前默认卡，预检和 GPU pytest 使用默认卡。

PyTorch 的 [HIP 接口说明](https://docs.pytorch.org/docs/stable/notes/hip.html)规定 HIP 沿用 cuda:0 和 torch.cuda。FlagSparse 查询使用 rocm，Triton 目标为 hip，海光版 [FlagTree](https://github.com/flagos-ai/FlagTree/blob/main/README.md) 的编译后端为 hcu。不要把设备字符串改成 hip:0。采集器的 --gpu-platform 可选 auto、cuda、hip、dcu。auto 保留原来的自动识别，hip 接受一般 HIP，dcu 额外要求海光编译器。这个选项做环境校验，不能将 CUDA 安装转成 HIP 安装。

## 1. 先验证普通 Triton、SpMV 和 SpMM

~~~bash
PR_PY="$(python -c 'import sys; print(sys.executable)')"
export PYTHONPATH="$PWD/src:$PWD${PYTHONPATH:+:$PYTHONPATH}"
ROOT="$PWD/results/pagerank/dcu_$(date +%Y%m%d_%H%M%S)_$$"
echo "$ROOT"
COMMON=(--suite ranking --rank-ablation --gpu-platform dcu --device cuda:0
        --expected-triton-version 3.6 --rank-runtime controlled --scale 256
        --seed 42 --batch-sizes 32 --check-every 5 --max-iter 500 --warmup 2)
BASE=(--spmv-alg csr_row_scalar_bound --spmm-alg csr_row_panel,csr_base)
"$PR_PY" -m applications.pagerank.collect_experiments "${COMMON[@]}" "${BASE[@]}" \
  --stage gpu-smoke --repeat 1 --output "$ROOT/smoke"
~~~

预检使用同一 Python 执行 tools/ci/check_gpu_environment.py --require-hcu --require-flagtree --require-triton。检查 smoke/gpu_environment.json 的 backend 为 rocm、triton.compiler_backend 为 hcu、triton.target.backend 为 hip、triton_smoke.status 为 PASS、validation_errors 为空。确认设备名和架构。失败时先看 logs/000_gpu_environment.log。预检失败会阻止后续 GPU 任务。

GPU pytest 包含融合更新数值对照。若仅融合编译或对照失败，可单独复测未融合路径，保留两份结果分别排查。

~~~bash
"$PR_PY" -m applications.pagerank.collect_experiments "${COMMON[@]}" "${BASE[@]}" \
  --stage gpu-smoke --rank-updates original,skip --repeat 1 --output "$ROOT/smoke_plain"
~~~

只跑原版及 skip 时显式排除融合单测，不能作为融合通过的证据。不要把未执行的项目计入性能结论。

## 2. 正式采集

普通版本先用 csr_row_scalar_bound、csr_row_panel 和 csr_base。若要与之前 CUDA 四算法实验完全对齐，在以下命令前另执行第 3 节的能力检查并按结果设置 MV。cage12 没有悬挂节点，amazon0601 有悬挂节点，时间紧可以先各测这两张图。

~~~bash
MV=csr_row_scalar_bound
~~~

~~~bash
"$PR_PY" -m applications.pagerank.collect_experiments "${COMMON[@]}" \
  --stage pr --repeat 5 --spmv-alg "$MV" --output "$ROOT/pr" \
  --matrix tests/data/amazon0601.mtx --matrix tests/data/auto.mtx \
  --matrix tests/data/cage12.mtx --matrix tests/data/NACA0015.mtx \
  --matrix tests/data/roadNet-TX.mtx --matrix tests/data/wave.mtx

"$PR_PY" -m applications.pagerank.collect_experiments "${COMMON[@]}" \
  --stage ppr --repeat 5 --spmm-alg csr_row_panel,csr_base --output "$ROOT/ppr" \
  --matrix tests/data/amazon0601.mtx --matrix tests/data/auto.mtx \
  --matrix tests/data/cage12.mtx --matrix tests/data/roadNet-TX.mtx
~~~

## 3. 可选的 HCU TLE 算法

csr_static_layout_reduce 需要 gpu.set_layout。当前库的 HCU TLE 路径另有版本与 wave64 限制，见 [DCU 算子说明](../../docs/DCU_HIP_SPMX.md)。普通融合更新不需要 TLE RAW。通过以下检查后再将静态布局算法加入第 2 节，预检通过仍需看实际算法编译和排名。

~~~bash
if "$PR_PY" tools/ci/check_gpu_environment.py --require-hcu --require-flagtree \
    --require-hcu-tle --expected-triton-version 3.6 --metadata "$ROOT/hcu_tle.json"; then
    MV=csr_row_scalar_bound,csr_static_layout_reduce
fi
~~~

## 4. 判断结果

GPU 环境通过只表明基本编译链可用。查看 experiments 中的 environment.json 和 backend.jsonl，确认 accelerator=dcu、platform=rocm、实际算法和精度。application.jsonl 的 execution_status=OK 才说明求解执行完成，ranking_quality=PASS 才说明排名达标。未通过组保留记录，不计算加速比。汇总见 [指标解释](RANK_ABLATION.md)。结果目录只保留紧凑信息，不自动打包。不同平台分别与各自合格的 FP32 基线比较。
