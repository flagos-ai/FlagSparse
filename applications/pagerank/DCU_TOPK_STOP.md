# DCU 上的纯 Top-100 停止对照

在库根目录使用已激活的 HCU / FlagTree 3.6 环境。脚本默认取 tests/data，可用 PR_DATA 指向包含四个 .mtx 文件的目录。每次运行使用新目录。若手动指定 PR_OUTPUT，预演和正式采集要分别指定未使用的路径。

```bash
PR_STAGE=pilot bash applications/pagerank/retest_dcu_topk.sh --dry-run
PR_STAGE=pilot bash applications/pagerank/retest_dcu_topk.sh
```

pilot 在此脚本中表示同时测试两个任务，显式指定四图、各两种算法和 5 次正式测量。只测 PR 可用 PR_STAGE=pr，只测 PPR 可用 PR_STAGE=ppr。脚本使用当前 Python，若存在 ~/.hcu-flagtree.env 会先加载它。日志显示所用解释器和 FlagSparse 路径。无自动打包，无逐轮大数组。

## 一次实验改变一个条件

- 四图为 amazon0601、auto、cage12、roadNet-TX。PR 测 csr_row_scalar_bound 与 csr_static_layout_reduce。PPR 测 csr_row_panel 与 csr_shared_multipanel，32 列，种子 42，各列排除自己的起点。
- 三种固定精度分别是 FP32 输入输出、FP16 输入与 FP32 输出、FP16 输入输出。统一缩放 256，阻尼 0.85，原版更新，预热 2 次。每种规则每个任务共 4 × 2 × 3 × 5 = 120 次查询。
- controlled 每 5 轮提取前百名。连续三张有效榜单的两次相邻比较都要求成员重合率与按上一榜分数计算的 NDCG 至少 0.99。所有列稳定才做 FP64 单步试算。试算不写回。v4 在达到上限时也不额外执行仅用于诊断的残差检查。
- topk 在同一稳定条件首次满足时返回，最早第 15 轮。初值不计。500 轮仍不稳定则返回当时结果并记为 MAX_ITER。整个在线求解的确认时间、FP64 检查器调用数均应为零。运行前保留后端绑定检查，计时外仍生成独立 FP64 参考并验收榜单。
- 每列对独立参考的并列感知召回率和 NDCG 都要 ≥ 0.99，一组 5 次全部通过才合格。早停失败、到上限仍合格、到上限不合格必须区分。此规则只评价返回榜单，不能证明分数收敛。

## 优先读两个结果文件

正式采集使用 registered_query_to_host_topk_v4，从准备已登记的请求到主机端 Top-K 可用且设备完成同步。真正执行的输入构造、转换、更新、精度切换、停止判断、排名所需的数据回传都保留在查询内。controlled 只有在判稳后才做在线确认。到上限未判稳时不做无助于决定返回的残差检查。固定轮数另有后缀 _fixed_rounds_v1，核心时间取 phase_timings.formal_iteration_ms，只包含连续迭代及实际切换。

输入一致性、初值有效性和候选集合校验值在预检完成。初始榜不算作一次观察。查询内不为细分计时强制设备同步，不能独立归因的字段留空。host_prepare_submit_ms 是主机提交准备工作的时间，不是设备完成时间。不要把各阶段耗时相加或从总时长中扣减。供离线评估的全量分数转换和收尾另记 post_query_diagnostics_ms，后续验收另记 offline_verify_ms。未参加正式精简采集的通用诊断路径保留 v3。v2 包含全量分数转换，v3 还包含阶段同步。不同版本禁止混合配对，必须整批重测。

stop_pairs.csv 显示每图、算法和精度的查询中位耗时、确认耗时、轮数、达到上限次数、错误判稳次数、双方合格状态与比值。stop_means.csv 按任务和算法汇总。all 行按图与算法组合等权，不能把 PR 和 PPR 混到一起。

- controlled_pass 和 topk_pass 是各自合格组数。stops、wrong_stops 和 caps 是各次运行的判稳返回、判稳后验收失败、达到上限未判稳的次数。错误放行率用 wrong_stops / stops，分母为零时不计算。
- common_n 要求两种规则下候选与 FP32 都通过。各自的 vs_fp32 是同规则 FP32 查询中位时间除以候选时间，再按共同样本取几何平均。same_precision_speedup 则比较相同精度下原版时间除以纯早停时间。两者分别回答换精度和换停止规则的收益。
- three_precision_n 额外要求三种精度在两种规则下全部合格，three_vs_fp32 才适合横向比较 FP16 与混合精度。不要用三精度子集替代全部合格混合精度结果。
- 输出目录还保留两套协议各自的 switch_pairs.csv 与 switch_means.csv。fixed 表示仅运行三种固定精度，不执行固定 45 轮。新脚本不混入分阶段切换。阶段切换的独立实验见 DCU_SWITCH_PILOT.md。

退出码 2 且出现 QUALITY_MISS 代表至少有一组验收未通过，脚本仍会继续另一套规则并生成汇总。若出现 ERROR，先看对应 logs 和 failures.jsonl。两边均采集成功后可在同一环境中单独执行 python -m applications.pagerank.compare_stops 结果根目录 重建汇总。
