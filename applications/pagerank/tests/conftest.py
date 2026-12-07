"""Include runner failure artifacts in captured pytest evidence."""

import pytest

pytest_plugins = ["tools.ci.pytest_flagtree"]


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    temporary = item.funcargs.get("tmp_path")
    if not report.failed or temporary is None or not temporary.exists():
        return
    for pattern in ("failures.jsonl", "startup_failure.json"):
        for path in sorted(temporary.rglob(pattern)):
            try:
                content = path.read_text(encoding="utf-8")
            except OSError as exc:
                content = f"Unable to read failure artifact: {type(exc).__name__}: {exc}"
            report.sections.append((f"PageRank failure artifact: {path.relative_to(temporary)}", content))
