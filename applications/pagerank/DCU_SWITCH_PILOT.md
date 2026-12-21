# 海光 PR 与 PPR 分阶段精度实验

目标是测出切换开销计入查询后，先低精度再提高精度能否同时胜过固定 FP32 和固定混合精度。已启用原版分数更新、全程 256 倍缩放和相同的排名检查。无需改动 FlagSparse 算子实现。

## 在 DCU 运行

同步完整的 applications/pagerank 目录，进入带有 applications/ 和 src/ 的代码库，激活 FlagTree 3.6 环境。使用 Bash 和已分配的可见设备。

```bash
# 只预览，不执行算子
bash applications/pagerank/retest_dcu_switch_pilot.sh --dry-run

# 一次采集 SpMV 和 SpMM，输出到新的时间戳目录
bash applications/pagerank/retest_dcu_switch_pilot.sh
```

默认读取 tests/data。可用 PR_DATA=../matrix 覆盖。若存在 ~/.hcu-flagtree.env，脚本会先加载它，再取当前 Python 解释器。预检查验证 HCU、ROCm 和 FlagTree，正式审计核对各阶段请求的算法与实际算法。PyTorch 的 HIP 设备名仍写作 cuda:0。

可选命令只在需要时执行，避免重复采集。

```bash
# 仅一轮重复的连通性检查，不作为性能证据
PR_REPEAT=1 bash applications/pagerank/retest_dcu_switch_pilot.sh

# 单独运行 PR 或 PPR
PR_STAGE=pr PR_MV=csr_row_scalar_bound bash applications/pagerank/retest_dcu_switch_pilot.sh
PR_STAGE=ppr PR_MM=csr_row_panel bash applications/pagerank/retest_dcu_switch_pilot.sh

# 另一组切换点，单独作敏感性分析
PR_SWITCH=5,10 PR_ROUNDS=20,45 bash applications/pagerank/retest_dcu_switch_pilot.sh
```

等效的 Python 入口如下，已经执行正式脚本时不再执行。

```bash
python -m applications.pagerank.collect_dcu \
  --stage pilot --data-dir tests/data \
  --matrix auto.mtx --matrix cage12.mtx --matrix roadNet-TX.mtx \
  --spmv-alg csr_row_scalar_bound --spmm-alg csr_row_panel \
  --switch-pilot 10,15 --fixed-rounds 45 --repeat 5 \
  --output "results/pagerank/switch_pilot_$(date +%Y%m%d_%H%M%S)_$$"
```

## 五组策略

| arm | 第 1～10 轮 | 第 11～15 轮 | 第 16 轮起 | 固定 45 轮实际切换数 |
|---|---|---|---|---:|
| fp32 | FP32 | FP32 | FP32 | 0 |
| mixed | 混合 | 混合 | 混合 | 0 |
| fp16 | FP16 输出 | FP16 输出 | FP16 输出 | 0 |
| direct | FP16 输出 | FP32 | FP32 | 1 |
| staged | FP16 输出 | 混合 | FP32 | 2 |

FP16 输出为 FP16 矩阵、FP16 乘法输入和 FP16 乘积输出。混合为 FP16 矩阵和乘法输入、FP32 乘积输出。五组的迭代状态均为 FP32。缩放只改变分数单位，初始化和跳转项放大，一轮接一轮沿用放大后的状态，最后还原。

边界选在原有的 5 轮检查点上。先完成第 10 或第 15 轮，再决定下一轮使用的算子。若恰好在边界提前停止，不切换到不会使用的算子。固定 45 轮时，direct 的实际分配为 10 和 35 轮，staged 为 10、5 和 30 轮。两个边界均须小于所有固定轮数和在线上限。

## 选择和计时

- auto 的逐行 SpMV 有单次优势，且在线轮数较少，适合检验切换成本。cage12 检验精度不足导致的排名失准。roadNet-TX 检验跑到上限的额外代价。三图来自既有结果，属于探索集，无法据此声称全图集加速。
- 全局 PR 用一列均匀分数。PPR 使用 32 列固定种子查询，验收时每列排除自己的起点。分别看每种任务的算法，不把两种任务的毫秒数直接合并。
- 固定 45 轮不做中途排序或单步确认，末尾只取一次榜单，随后离线验收。在线每 5 轮检查，连续 3 次稳定后用 FP64 单步确认，最多 500 轮。两种计时都包括查询准备、传播、分数更新、实际切换和最终榜单返回。固定轮数同样需要离线验收，不保证每张图都通过。
- 所有会用到的精度算子都预先绑定并预热。切换时的选择、状态处理和缓冲区调整留在计时范围。没有在每次切换前后强制同步，所以比较的是含切换的实际总收益。仅凭 direct 和 staged 耗时之差无法单独估计切换耗时，因为第 11～15 轮的算子也不同。
- setup_ms 包含绑定、预热和检查准备。setup_plus_first_ms 记录准备加首次查询成本，反映不易摊薄准备开销时的情况，受编译缓存影响。独立 FP64 参考解和离线审计不进入热查询耗时。
- 每图 5 策略 × 2 计时方式 × 5 次重复。3 图 × 2 任务共 300 次求解。每个查询的并列感知召回率和 NDCG 都要达到 0.99，每列和每次重复都通过才记为合格。

## 结果与判断

结果保存在 results/pagerank/switch_pilot_*，可用 PR_OUTPUT 指定新目录。仅保留紧凑记录、运行配置、日志和小型汇总，不导出完整分数、每轮榜单、矩阵副本或压缩包。bundle_manifest.json 是命令清单。

1. 查看 status.json。0 表示全部通过，2 且状态为 QUALITY_MISS 表示存在排名失败，结果仍有效。1 或 ERROR 要查对应任务 logs、failures.jsonl 和 backend.jsonl。若只出现参数错误而无状态文件，不能按质量失败处理。
2. 分别看 pr 和 ppr 下的 switch_pairs.csv。query_ms 是重复运行的查询时间中位数。未达标仍保留诊断耗时，但不写对应加速比。检查 iterations、switch_count、fp16_steps、mixed_steps、fp32_steps，确认实际走完哪些阶段。max_iter_runs 表示跑满上限而未触发排名规则的次数。
3. 查看 switch_means.csv。vs_fp32、vs_mixed 均为基准除以候选的几何平均。各列的 _n 表示合格配对图数。比较 direct 和 staged 时优先看 matched_n、matched_vs_fp32、matched_vs_mixed，它们要求两个切换方案、固定 FP32 和固定混合精度都合格。wins_vs_both 为同时快于两项基准的图数。
4. 先看合格覆盖，再看在线收益。若固定 45 轮略快但在线更慢，要查额外轮数和排名确认。若只在一张图加速或差距与 iqr_ms 的波动相当，应独立复测。若固定混合精度更快且覆盖相同，就保留固定方案。两种切换都胜过固定对照时，按共同合格图和准备成本决定是否值得多切换一次。
