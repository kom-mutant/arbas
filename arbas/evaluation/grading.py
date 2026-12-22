"""Interpret SWE-smith test results independently of the container runtime."""

from __future__ import annotations

import json
from typing import Any, NamedTuple, TypedDict

EXIT_TIMEOUT = 124
REPORT_PREFIX = "ARBAS_PYTEST_REPORT "


class _Completed(TypedDict):
    passed: dict[str, bool]


class _Interrupted(_Completed):
    interrupted: bool
    failed: list[str]


PytestReport = _Completed | _Interrupted


def parse_report(stdout: str) -> tuple[PytestReport | None, str]:
    output, marker, encoded = stdout.rpartition("\n" + REPORT_PREFIX)
    if not marker:
        return None, stdout
    try:
        report = json.loads(encoded.partition("\n")[0])
    except json.JSONDecodeError:
        return None, stdout
    return report, output if report is not None else stdout


def select_eval_nodes(eval_meta: dict[str, Any], *, f2p_only: bool) -> tuple[list[str], list[str]]:
    """Return pytest selectors; in f2p_only mode keep regressions from the selected failure files."""

    def normalize_node(node: str) -> str:
        path, separator, selector = node.partition("::")
        # SWE-smith can export a whole-file test with an empty pytest selector.
        return path if separator and not selector else node

    fail_to_pass = [normalize_node(node) for node in eval_meta.get("FAIL_TO_PASS", [])]
    pass_to_pass = [normalize_node(node) for node in eval_meta.get("PASS_TO_PASS", [])]
    if f2p_only:
        files = {node.partition("::")[0] for node in fail_to_pass}
        pass_to_pass = [node for node in pass_to_pass if node.partition("::")[0] in files]
    return fail_to_pass, pass_to_pass


class TestCounts(TypedDict):
    f2p_passed: int
    f2p_total: int
    p2p_passed: int
    p2p_total: int


class Evaluation(NamedTuple):
    """Result of running the task's tests."""

    resolved: bool
    reason: str
    timed_out: bool
    infrastructure_error: bool = False
    test_counts: TestCounts | None = None


def grade(
    report: PytestReport | None,
    rc: int,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    timeout: int,
    f2p_only: bool,
    *,
    collection_regression: bool,
    patch_applied: bool = False,
) -> Evaluation:
    if rc == EXIT_TIMEOUT:
        return Evaluation(False, f"EVAL TIMEOUT after {timeout}s", True, infrastructure_error=not patch_applied)
    if report is None:
        return Evaluation(False, f"pytest did not return test results (exit {rc})", False, True)
    if "interrupted" in report and report["interrupted"] is True:
        # A recorded required failure determines the binary outcome even if the suite stopped early.
        required = set(fail_to_pass + pass_to_pass)
        for node in report["failed"]:
            if node in required or node.partition("::")[0] in required:
                return Evaluation(False, f"required test failed before pytest stopped: {node} (exit {rc})", False)
        return Evaluation(False, f"pytest was interrupted before a reliable test result (exit {rc})", False, True)
    if rc not in (0, 1) and not collection_regression:
        return Evaluation(False, f"pytest execution failed (exit {rc})", False, True)
    statuses = report["passed"]
    files: dict[str, bool] = {}
    for node, passed in statuses.items():
        path = node.partition("::")[0]
        files[path] = files.get(path, True) and passed
    f2p_pass = sum(statuses.get(test, files.get(test, False)) for test in fail_to_pass)
    p2p_ok = sum(statuses.get(test, files.get(test, False)) for test in pass_to_pass)
    resolved = rc == 0 and f2p_pass == len(fail_to_pass) and p2p_ok == len(pass_to_pass)
    suffix = " (f2p_only)" if f2p_only else ""
    reason = f"FAIL_TO_PASS {f2p_pass}/{len(fail_to_pass)} passed, PASS_TO_PASS {p2p_ok}/{len(pass_to_pass)} ok{suffix}"
    return Evaluation(
        resolved,
        reason,
        False,
        test_counts=TestCounts(
            f2p_passed=f2p_pass, f2p_total=len(fail_to_pass), p2p_passed=p2p_ok, p2p_total=len(pass_to_pass)
        ),
    )
