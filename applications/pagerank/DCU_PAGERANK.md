# 海光 DCU 上验证 PageRank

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
