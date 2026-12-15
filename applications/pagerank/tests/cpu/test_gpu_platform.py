import sys

import pytest

from applications.pagerank import collect_experiments as collect
from tools.ci import check_gpu_environment as probe


def plan(out, *flags):
    return collect.build_plan(collect.parser().parse_args(["--output", str(out), *flags]))


@pytest.mark.parametrize("suite", ["numerical", "ranking"])
@pytest.mark.parametrize("stage", ["gpu-smoke", "pr", "ppr"])
@pytest.mark.parametrize("platform,flag", [("auto","--require-gpu"), ("cuda","--require-cuda"),
                                          ("hip","--require-hip"), ("dcu","--require-hcu")])
def test_platform_selection(tmp_path, suite, stage, platform, flag):
    p = plan(tmp_path, "--stage", stage, "--suite", suite, "--gpu-platform", platform,
             "--expected-triton-version", "3.6")
    cmd, = [c for c in p["commands"] if c["kind"] == "environment_probe"]
    assert p["gpu_platform"] == platform and cmd["argv"][0] == sys.executable
    assert set(cmd["argv"]).intersection(collect.GPU_REQUIREMENTS.values()) == {flag}
    assert {"--require-flagtree", "--require-triton", "--expected-triton-version", "3.6"} <= set(cmd["argv"])


def test_dcu_is_not_generic_hip_or_cuda(tmp_path, monkeypatch):
    p = plan(tmp_path, "--suite", "ranking", "--rank-ablation", "--gpu-platform", "dcu",
             "--stage", "gpu-smoke", "--rank-updates", "original,skip")
    tests, = [c for c in p["commands"] if c["kind"] == "gpu_pytest"]
    assert any(arg.endswith("test_fused_update.py") for arg in tests["argv"] if arg.startswith("--ignore="))
    cmd = p["commands"][0]
    monkeypatch.setattr(sys, "argv", cmd["argv"][1:])
    args = probe._parse_args()
    meta = dict(prefix=sys.prefix, backend="rocm", cuda_available=True, cuda_device_count=1,
                flagtree_identity={"status":"PASS", "ownership":{"verified":True}},
                triton={"compiler_backend":"hcu", "target":{"backend":"hip"}},
                triton_smoke={"status":"PASS"})
    assert not probe.validation_errors(meta, args)
    meta["triton"]["compiler_backend"] = "amd"
    assert any("HCU requires" in e for e in probe.validation_errors(meta, args))
    meta.update(backend="cuda", triton={"target":{"backend":"cuda"}})
    assert any("Expected rocm" in e for e in probe.validation_errors(meta, args))


def test_hip_device_spelling(tmp_path):
    with pytest.raises(ValueError, match="cuda:0"):
        plan(tmp_path, "--stage", "pr", "--device", "hip:0")
