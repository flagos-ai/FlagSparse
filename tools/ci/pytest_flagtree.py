"""Opt-in compiler identity gate for direct pytest invocations.

This gate runs before test collection, including before GPU modules can skip.
It checks package/interpreter identity only; GPU execution is tested separately.
"""

import json

import pytest


def pytest_addoption(parser):
    group = parser.getgroup("FlagSparse compiler identity")
    group.addoption("--require-flagtree", action="store_true", default=False,
                    help="Fail before collection unless the imported Triton belongs to the current environment's FlagTree.")
    group.addoption("--expected-triton-version", default=None, metavar="VERSION",
                    help="Require the expected Triton version (for example 3.6); implies --require-flagtree.")


def _identity_helpers():
    # CPU pytest remains usable without either compiler installed.
    from tools.ci.flagtree_environment import collect_flagtree_identity, flagtree_identity_errors

    return collect_flagtree_identity, flagtree_identity_errors


@pytest.hookimpl(tryfirst=True)
def pytest_sessionstart(session):
    config = session.config
    expected = config.getoption("expected_triton_version", default=None)
    if not config.getoption("require_flagtree", default=False) and expected is None:
        return
    try:
        collect, validate = _identity_helpers()
        identity = collect()
        errors = validate(identity, expected_triton_version=expected)
    except Exception as exc:
        raise pytest.UsageError(
            f"FlagTree identity check failed before collection: {type(exc).__name__}: {exc}"
        ) from exc
    config._flagtree_identity = identity
    metadata = json.dumps(identity, ensure_ascii=False, sort_keys=True, default=str)
    if errors:
        raise pytest.UsageError("FlagTree identity check failed before collection:\n"
                                + "\n".join(f"- {error}" for error in errors)
                                + "\nActual compiler identity: " + metadata)
    reporter = config.pluginmanager.getplugin("terminalreporter")
    message = "FlagTree identity verified before collection: " + metadata
    if reporter is not None:
        reporter.write_line(message)
    else:
        print(message, flush=True)
