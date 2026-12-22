"""Run inside a stock SWE-smith image via python -I -B -c."""

import json
import shlex
import sys

import pytest

passed = {}
failed = set()


@pytest.hookimpl(optionalhook=True)
def pytest_xdist_setupnodes(specs):
    for spec in specs:
        spec.python = shlex.quote(sys.executable) + " -I -B"


def pytest_runtest_logreport(report):
    if report.failed:
        failed.add(report.nodeid)
    if report.when == "call" or not report.passed:
        xfail = hasattr(report, "wasxfail")
        successful = (report.passed and not xfail) or (report.skipped and xfail)
        passed[report.nodeid] = passed.get(report.nodeid, True) and successful


if __name__ == "__main__":
    # Import the installed pytest before exposing the task repository on sys.path.
    sys.path.insert(0, sys.argv.pop(1))
    prefix = sys.argv.pop(1)
    nodes = json.load(sys.stdin)
    exit_code = None
    try:
        exit_code = pytest.main([*sys.argv[1:], *nodes], plugins=[sys.modules[__name__]])
    finally:
        if exit_code is None or exit_code == pytest.ExitCode.INTERNAL_ERROR:
            report = {"passed": passed, "interrupted": True, "failed": sorted(failed)}
        else:
            report = {"passed": passed}
        print("\n" + prefix + json.dumps(report), flush=True)
    raise SystemExit(exit_code)
