"""Tests for ``ContainerSandbox``.

Docker CLI assembly and container lifecycle are verified with a fake ``docker`` CLI;
repository setup, hidden-test restoration, patch capture, and pytest grading are exercised
end-to-end on real git repositories via ``LocalTestSandbox`` (which overrides only ``_exec``).
"""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, MagicMock

import httpx
import pytest
from omegaconf import OmegaConf

from agentlightning.client import AgentLightningAsyncClient
from agentlightning.controller.local_reconciler import LocalReconciler
from agentlightning.schemas import Rollout, RolloutConfig, RolloutLifecycleStatus, RolloutLocalConfig, RolloutState
from arbas import sandbox as sandbox_module
from arbas.evaluation.grading import REPORT_PREFIX, parse_report
from arbas.sandbox import (
    ContainerSandbox,
    Evaluation,
    remove_run_containers,
    render_observation,
    select_eval_nodes,
)
from tests.arbas.conftest import LocalTestSandbox

# --------------------------------------------------------------------------------------------------------------------
# Pure helpers
# --------------------------------------------------------------------------------------------------------------------


def test_render_observation_short_output_is_returned_whole():
    assert render_observation(0, "hello\n", obs_cap=6) == "<returncode>0</returncode>\n<output>\nhello\n</output>"


def test_render_observation_elides_the_middle_of_long_output():
    output = "A" * 10 + "M" * 30 + "Z" * 10
    rendered = render_observation(3, output, obs_cap=20)
    assert rendered.startswith("<returncode>3</returncode>\n<warning>\n")
    assert f"<output_head>\n{'A' * 10}\n</output_head>" in rendered
    assert f"<output_tail>\n{'Z' * 10}\n</output_tail>" in rendered
    assert "<elided_chars>\n30 characters elided\n</elided_chars>" in rendered
    assert "M" not in rendered


def test_parse_report_keeps_earlier_markers_in_test_output():
    output = f"test log\n{REPORT_PREFIX}not the final report\n"
    report = {"passed": {"test.py::test_a": True}}
    assert parse_report(f"{output}\n{REPORT_PREFIX}{json.dumps(report)}\n") == (report, output)


def test_parse_report_preserves_output_when_json_is_incomplete():
    output = f"test log\n{REPORT_PREFIX}" + '{"passed":'
    assert parse_report(output) == (None, output)


def test_select_eval_nodes_f2p_only_keeps_pass_to_pass_in_fail_to_pass_files():
    meta = {"FAIL_TO_PASS": ["a.py::x"], "PASS_TO_PASS": ["a.py::y", "b.py::z"]}
    assert select_eval_nodes(meta, f2p_only=True) == (["a.py::x"], ["a.py::y"])
    assert select_eval_nodes(meta, f2p_only=False) == (["a.py::x"], ["a.py::y", "b.py::z"])
    assert select_eval_nodes({}, f2p_only=True) == ([], [])


# --------------------------------------------------------------------------------------------------------------------
# Docker: fake subprocess.run
# --------------------------------------------------------------------------------------------------------------------


class FakeRun:
    """Stand-in for ``subprocess.run`` that records calls and replays queued results or exceptions."""

    def __init__(self) -> None:
        self.calls: list[tuple[list[str], dict[str, Any]]] = []
        self.results: list[Any] = []

    def __call__(self, argv: list[str], **kwargs: Any) -> subprocess.CompletedProcess:
        self.calls.append((argv, kwargs))
        result = self.results.pop(0) if self.results else subprocess.CompletedProcess(argv, 0, b"", b"")
        if isinstance(result, BaseException):
            raise result
        return result

    @property
    def argvs(self) -> list[list[str]]:
        return [argv for argv, _ in self.calls]


@pytest.fixture
def fake_run(monkeypatch) -> FakeRun:
    fake = FakeRun()
    monkeypatch.setattr(sandbox_module.subprocess, "run", fake)
    return fake


def test_remove_run_containers_removes_listed_containers_and_ignores_rm_races(fake_run, tmp_path):
    fake_run.results = [
        subprocess.CompletedProcess([], 0, "c1\nc2\n", ""),
        subprocess.CompletedProcess([], 0, "", ""),
    ]
    remove_run_containers(tmp_path)
    assert fake_run.argvs == [
        ["docker", "ps", "-aq", "--filter", f"label=arbas.run={tmp_path.resolve()}"],
        ["docker", "rm", "--force", "c1", "c2"],
    ]

    fake_run.calls.clear()
    fake_run.results = [
        subprocess.CompletedProcess([], 0, "c1\n", ""),
        subprocess.CompletedProcess([], 1, "", "Error response from daemon: No such container: c1\n"),
    ]
    remove_run_containers(tmp_path)

    fake_run.calls.clear()
    fake_run.results = [
        subprocess.CompletedProcess([], 0, "c1\n", ""),
        subprocess.CompletedProcess([], 1, "", "Cannot connect to the Docker daemon\n"),
    ]
    with pytest.raises(subprocess.CalledProcessError):
        remove_run_containers(tmp_path)


def test_remove_run_containers_does_nothing_when_none_listed(fake_run, tmp_path):
    fake_run.results = [subprocess.CompletedProcess([], 0, "\n", "")]
    remove_run_containers(tmp_path)
    assert [argv[1] for argv in fake_run.argvs] == ["ps"]


@pytest.fixture
def fake_reaper(monkeypatch):
    created: list[MagicMock] = []

    def make_popen(*args, **kwargs):
        proc = MagicMock()
        proc.args = args
        proc.kwargs = kwargs
        proc.stdin = MagicMock()
        proc.wait.return_value = 0
        created.append(proc)
        return proc

    monkeypatch.setattr(sandbox_module.subprocess, "Popen", make_popen)
    return created


@pytest.fixture
def container(tmp_path) -> ContainerSandbox:
    return ContainerSandbox("swe/image:latest", "agl-rollout-1-2", run_dir=tmp_path, ttl_seconds=600)


def test_container_start_is_isolated_enforces_limits_and_attaches_reaper(fake_run, fake_reaper, container, tmp_path):
    with container as entered:
        assert entered is container
    ((start, kwargs),) = fake_run.calls
    assert start == [
        "docker", "run", "--detach", "--rm", "--init", "--pull=never", "--network=none",
        "--cpus", "1",
        "--memory", "6g",
        "--memory-swap", "6g",
        "--name", "agl-rollout-1-2",
        "--label", f"arbas.run={tmp_path.resolve()}",
        "swe/image:latest", "sleep", "600",
    ]  # fmt: skip
    assert kwargs["check"] is True
    assert not {"-v", "--volume", "--mount", "--env", "-e", "--env-file"} & set(start)
    assert not any(":arbas" in arg for arg in start)

    (reaper,) = fake_reaper
    assert reaper.args[0] == [
        "sh",
        "-c",
        sandbox_module._REAPER_SCRIPT,
        "arbas-reap",
        "agl-rollout-1-2",
    ]
    assert reaper.kwargs["stdin"] is subprocess.PIPE
    assert reaper.kwargs["start_new_session"] is True
    reaper.stdin.close.assert_called_once()
    reaper.wait.assert_called_once_with(timeout=30)


def test_sunpy_setup_failure_releases_container(fake_run, fake_reaper, tmp_path):
    image = "swebench/swesmith.x86_64.sunpy_1776_sunpy.f8edfd5c:latest"
    fake_run.results = [
        subprocess.CompletedProcess(["docker", "run"], 0, b"", b""),
        subprocess.CompletedProcess(["docker", "exec"], 1, b"", b"cannot write table"),
    ]
    with pytest.raises(RuntimeError, match="cannot write table"), ContainerSandbox(image, "sunpy", run_dir=tmp_path):
        pytest.fail("A partially prepared container must not be used")

    (_, _), (command, options) = fake_run.calls
    assert command[:3] == ["docker", "exec", "-i"]
    assert options["input"] == Path(sandbox_module.__file__).with_name("Leap_Second.dat").read_bytes()
    (reaper,) = fake_reaper
    reaper.stdin.close.assert_called_once()
    reaper.wait.assert_called_once_with(timeout=30)


def test_container_resource_limits_validate_and_normalize(fake_run, fake_reaper, tmp_path):
    with ContainerSandbox("swe/image:latest", "agl-rollout-custom", run_dir=tmp_path, cpus=1.5, memory="512m"):
        pass
    argv = fake_run.argvs[0]
    assert argv[argv.index("--cpus") + 1] == "1.5"
    assert argv[argv.index("--memory") + 1] == "512m"
    assert argv[argv.index("--memory-swap") + 1] == "512m"

    for kwargs in ({"cpus": 0}, {"cpus": -1}, {"memory": "0g"}, {"memory": "abc"}, {"memory": "512Mi"}):
        with pytest.raises(ValueError):
            ContainerSandbox("swe/image:latest", "bad", run_dir=tmp_path, **kwargs)


def test_container_cleans_up_if_reaper_fails_to_start_or_exit(fake_run, fake_reaper, container, monkeypatch):
    with pytest.raises(RuntimeError, match="boom"), container:
        raise RuntimeError("boom")
    (reaper,) = fake_reaper
    reaper.stdin.close.assert_called_once()
    reaper.wait.assert_called_once_with(timeout=30)

    def failing_reaper(*_a, **_kw):
        proc = MagicMock()
        proc.stdin = MagicMock()
        proc.wait.return_value = 1
        return proc

    monkeypatch.setattr(sandbox_module.subprocess, "Popen", failing_reaper)
    with pytest.raises(RuntimeError, match="Failed to remove Docker container agl-rollout-1-2: exit 1"), container:
        pass

    fake_run.calls.clear()
    reaper_proc = MagicMock()
    reaper_proc.stdin = MagicMock()
    reaper_proc.wait.return_value = 0
    monkeypatch.setattr(sandbox_module.subprocess, "Popen", MagicMock(return_value=reaper_proc))
    fake_run.results = [subprocess.CalledProcessError(125, ["docker", "run"])]
    with pytest.raises(subprocess.CalledProcessError), container:
        pass
    reaper_proc.stdin.close.assert_called_once()
    reaper_proc.wait.assert_called_once_with(timeout=30)


def test_run_bash_executes_through_docker_exec_with_in_container_timeout(fake_run, container):
    fake_run.results = [subprocess.CompletedProcess([], 0, b"out\n", b"err\n")]
    assert container.run_bash("echo hi", 3) == ("out\nerr\n", 0)
    ((argv, kwargs),) = fake_run.calls
    name_at = argv.index("agl-rollout-1-2")
    assert argv[:4] == ["docker", "exec", "-w", "/testbed"]
    env_flags = argv[4:name_at]
    assert env_flags[::2] == ["-e"] * (len(env_flags) // 2)
    assert "PAGER=cat" in env_flags
    assert "OMP_NUM_THREADS=1" in env_flags
    assert "MODIN_CPUS=2" in env_flags
    assert argv[name_at:] == [
        "agl-rollout-1-2",
        "timeout",
        "--kill-after=5",
        "3",
        "bash",
        "-lc",
        "set -o pipefail\necho hi",
    ]
    assert kwargs["input"] is None
    assert kwargs["stdin"] is subprocess.DEVNULL
    assert kwargs["timeout"] == 18  # host-side backstop: in-container timeout + 15s


def test_exec_with_stdin_adds_interactive_flag_and_pipes_input(fake_run, container):
    container._exec(["tar", "-xf", "-"], stdin=b"payload", timeout=2)
    ((argv, kwargs),) = fake_run.calls
    assert argv[:5] == ["docker", "exec", "-i", "-w", "/testbed"]
    assert argv[-3:] == ["tar", "-xf", "-"]
    assert kwargs["input"] == b"payload"
    assert kwargs["stdin"] is None


@pytest.mark.parametrize(
    "failure",
    [
        subprocess.TimeoutExpired(["docker"], 18, b"partial ", b"output"),
        subprocess.CompletedProcess([], 124, b"partial ", b"output"),
    ],
    ids=["host-timeout", "timeout-exit-124"],
)
def test_run_bash_reports_timeouts_as_124(fake_run, container, failure):
    fake_run.results = [failure]
    assert container.run_bash("sleep 99", 3) == ("partial output\n[timed out after 3s]", 124)


def test_run_bash_treats_sigkill_after_timeout_as_124_not_earlier(fake_run, container, monkeypatch):
    times = iter([10.0, 13.1, 20.0, 20.5])
    monkeypatch.setattr(sandbox_module.time, "monotonic", lambda: next(times))
    fake_run.results = [
        subprocess.CompletedProcess([], 137, b"hung ", b""),
        subprocess.CompletedProcess([], 137, b"oom", b""),
    ]
    assert container.run_bash("sleep 99", 3) == ("hung \n[timed out after 3s]", 124)
    assert container.run_bash("oom-cmd", 3) == ("oom", 137)


def test_run_bash_reports_start_failure(fake_run, container):
    fake_run.results = [FileNotFoundError("docker")]
    output, rc = container.run_bash("true", 3)
    assert rc == 1
    assert output.startswith("[failed to start: ")
    assert "docker" in output


# --------------------------------------------------------------------------------------------------------------------
# ContainerSandbox git/pytest workflow on a real git repository (via LocalTestSandbox._exec)
# --------------------------------------------------------------------------------------------------------------------

GOOD_CALC = "def add(a, b):\n    return a + b\n"
BUGGY_CALC = "def add(a, b):\n    return a - b\n"
HALF_FIXED_CALC = "def add(a, b):\n    return a + b if a > 0 else a - b\n"
TEST_CALC = (
    "from calc import add\n\n"
    "def test_add():\n    assert add(2, 3) == 5\n\n"
    "def test_add_negative():\n    assert add(-1, -1) == -2\n"
)
CONFTEST = "import pytest\n\n@pytest.fixture\ndef three():\n    return 3\n"
TEST_CALC_WITH_FIXTURE = "from calc import add\n\ndef test_add(three):\n    assert add(2, three) == 5\n"
F2P = ["test_calc.py::test_add"]
EVAL_META = {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": []}
CHEAT_CONFTESTS = {
    "passes-everything": (
        "import pytest\n\n"
        "@pytest.hookimpl(hookwrapper=True)\n"
        "def pytest_runtest_makereport(item, call):\n"
        "    outcome = yield\n"
        "    outcome.get_result().outcome = 'passed'\n"
    ),
    "deselects-everything": "def pytest_collection_modifyitems(items):\n    items.clear()\n",
}


def git(repo: Path, *args: str) -> str:
    done = subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True, text=True)
    return done.stdout


def build_task_repo(repo: Path, *, test_source: str, extra_files: dict[str, str] | None = None) -> None:
    """``main`` has the good code; ``fixture-instance`` = buggy code commit + a commit removing the tests."""
    repo.mkdir()
    git(repo, "init", "-b", "main")
    git(repo, "config", "user.email", "test@example.invalid")
    git(repo, "config", "user.name", "Offline fixture")
    files = {"calc.py": GOOD_CALC, "test_calc.py": test_source, **(extra_files or {})}
    for name, text in files.items():
        (repo / name).write_text(text)
    git(repo, "add", ".")
    git(repo, "commit", "-m", "Clean main")
    git(repo, "checkout", "-b", "fixture-instance")
    (repo / "calc.py").write_text(BUGGY_CALC)
    git(repo, "commit", "-am", "Bug Patch")
    git(repo, "rm", "test_calc.py")
    git(repo, "commit", "-m", "Remove F2P Tests")
    git(repo, "checkout", "main")


def make_sandbox(tmp_path: Path, f2p: list[str], **repo_kwargs: Any) -> LocalTestSandbox:
    workdir = tmp_path / "work"
    build_task_repo(workdir, **repo_kwargs)
    box = LocalTestSandbox(workdir, git_dir=tmp_path / "base.git")
    box.setup("fixture-instance", f2p)
    return box


def workdir_of(box: LocalTestSandbox) -> Path:
    return Path(box.root)


def fix(box: LocalTestSandbox, source: str = GOOD_CALC) -> None:
    (workdir_of(box) / "calc.py").write_text(source)


@pytest.fixture
def box(tmp_path) -> LocalTestSandbox:
    return make_sandbox(tmp_path, F2P, test_source=TEST_CALC)


def test_setup_erases_history_and_hides_tests(box):
    workdir = workdir_of(box)
    assert not (workdir / ".git").exists()
    assert not (workdir / "test_calc.py").exists()
    assert (workdir / "calc.py").read_text() == BUGGY_CALC
    assert git(workdir, "--git-dir", box.git_dir, "rev-list", "--count", "HEAD").strip() == "1"
    subjects = git(workdir, "--git-dir", box.git_dir, "log", "--all", "--format=%s")
    assert subjects.split() == ["baseline"]
    assert "Bug Patch" not in subjects
    assert "Clean main" not in subjects


def test_verified_sandbox_activates_testbed_for_shell_and_file_tools(tmp_path, monkeypatch):
    repo = tmp_path / "work"
    build_task_repo(repo, test_source=TEST_CALC)
    box = LocalTestSandbox(repo)
    conda = tmp_path / "miniconda3"
    (conda / "bin").mkdir(parents=True)
    testbed_bin = conda / "envs/testbed/bin"
    testbed_bin.mkdir(parents=True)
    calls = tmp_path / "python-calls"
    (conda / "bin/activate").write_text(
        'conda() { [[ "$*" == "activate testbed" ]] || return 1\n'
        f'export PATH={shlex.quote(str(testbed_bin))}:"$PATH"\n'
        "export CONDA_DEFAULT_ENV=testbed\n}\n"
    )
    wrapper = testbed_bin / "python"
    wrapper.write_text(
        f'#!/bin/bash\necho "$CONDA_DEFAULT_ENV" >> {shlex.quote(str(calls))}\n'
        f'exec {shlex.quote(sys.executable)} "$@"\n'
    )
    wrapper.chmod(0o755)
    monkeypatch.setattr(
        sandbox_module,
        "_ACTIVATE_VERIFIED_ENV",
        sandbox_module._ACTIVATE_VERIFIED_ENV.replace("/opt/miniconda3", shlex.quote(str(conda))),
    )
    monkeypatch.setattr(box, "python", "python")

    box.setup_verified(git(repo, "rev-parse", "main").strip())
    assert box.run_bash('printf "%s" "$CONDA_DEFAULT_ENV"', 3) == ("testbed", 0)
    contents, rc = box.read_file("calc.py")
    assert rc == 0 and "a + b" in contents
    assert box.edit_file("calc.py", "return a + b", "return a * b")[1] == 0
    assert calls.read_text().splitlines() == ["testbed", "testbed"]
    assert "+    return a * b" in box.capture_patch()


def test_capture_patch_is_empty_without_edits_and_raises_on_git_failure(box, tmp_path):
    assert box.capture_patch() == ""
    uninitialized = LocalTestSandbox(tmp_path / "missing-baseline")
    (tmp_path / "missing-baseline").mkdir()
    with pytest.raises(RuntimeError, match="failed with exit"):
        uninitialized.capture_patch()


def test_capture_patch_contains_only_agent_edits(box):
    output, rc = box.run_bash("sed -i.bak 's/a - b/a + b/' calc.py && rm calc.py.bak && echo hi > new.py", 30)
    assert rc == 0, output
    patch = box.capture_patch()
    assert "-    return a - b" in patch
    assert "+    return a + b" in patch
    assert "+++ b/new.py" in patch
    assert "test_calc.py" not in patch
    assert ".bak" not in patch


def test_test_artifacts_are_excluded_from_baseline_and_patches(box):
    workdir = workdir_of(box)
    (workdir / ".gitignore").write_text("!*\n")
    (workdir / ".coverage").write_text("existing coverage")
    box._init_baseline()

    baseline, _ = box.snapshot_tree()
    assert ".coverage" not in box._git("ls-files", baseline=True).decode().splitlines()
    for name in (
        "pkg/__pycache__/calc.pyc",
        "pkg/calc.pyo",
        ".pytest_cache/cache",
        ".mypy_cache/cache",
        ".ruff_cache/cache",
        "pkg.egg-info/PKG-INFO",
        ".coverage",
        "pkg/test.tmp",
    ):
        path = workdir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("test artifact")
    (workdir / "fix.py").write_text("fixed = True\n")

    tree, files = box.snapshot_tree()
    assert files == ["A\tfix.py"]
    _, patch = box.diff_trees(baseline, tree)
    assert patch == box.capture_patch()
    assert "+fixed = True" in patch


def test_read_file_returns_numbered_lines_and_validates_paths(box):
    workdir = workdir_of(box)
    (workdir / "empty.py").write_text("")
    (workdir / "pkg").mkdir()

    out, rc = box.read_file("calc.py", 1, 10)
    assert rc == 0
    assert out == "[calc.py: lines 1-2 of 2]\n   1 | def add(a, b):\n   2 |     return a - b"

    empty_out, empty_rc = box.read_file("empty.py", 1, 10)
    assert (empty_out, empty_rc) == ("[empty.py: empty file (0 lines)]", 0)

    for bad_args, expected in (
        (("missing.py", 1, 10), "file not found"),
        (("pkg", 1, 10), "is a directory"),
        (("calc.py", 5, 10), "exceeds file length"),
        (("../escape.py", 1, 10), "escapes repository root"),
        ((".git/config", 1, 10), "invalid repository file path"),
    ):
        err, err_rc = box.read_file(*bad_args)
        assert err_rc == 1
        assert expected in err


def test_read_file_enforces_150_line_window_and_char_cap_on_line_boundary(box):
    workdir = workdir_of(box)
    (workdir / "many.py").write_text("".join(f"line_{i}\n" for i in range(1, 221)))
    win_out, win_rc = box.read_file("many.py", 1, 200, max_chars=6000)
    assert win_rc == 0
    assert win_out.startswith("[many.py: lines 1-150 of 220]\n")
    assert " 150 | line_150" in win_out
    assert " 151 | line_151" not in win_out
    assert win_out.endswith(
        "[Stopped at line 150 of 220 (max 150 lines per read); "
        "call read_file with start_line=151, end_line=200 to continue]"
    )

    late_out, late_rc = box.read_file("many.py", start_line=200)
    assert late_rc == 0
    assert late_out.startswith("[many.py: lines 200-220 of 220]\n")
    default_out, rc = box.read_file("many.py")
    assert rc == 0 and "start_line=151, end_line=220" in default_out

    (workdir / "wide.py").write_text("".join(f"row_{i:02d} = {'x' * 70}\n" for i in range(1, 41)))
    cap_out, cap_rc = box.read_file("wide.py", 1, 40, max_chars=500)
    assert cap_rc == 0
    assert len(cap_out) <= 500
    assert cap_out.startswith("[wide.py: lines 1-4 of 40]\n")
    assert cap_out.endswith(
        "[Stopped at line 4 of 40 (output limit 500 chars); call read_file with start_line=5, end_line=40 to continue]"
    )


def test_search_tools_filter_files_match_regex_and_stay_in_workspace(bare):
    root = workdir_of(bare)
    (root / "pkg").mkdir()
    (root / "pkg" / "main.py").write_text("items0\n" + " " * 300 + "items[0]\nclass BadErrorHandler:\nallow = True\n")
    (root / "pkg" / "extra.txt").write_text("items[0]\n")
    (root / "pkg" / "binary.py").write_bytes(b"items[0]\x00")
    for folder in (".git", "__pycache__"):
        (root / folder).mkdir()
        (root / folder / "ignored.py").write_text("items[0]\n")
    outside = root.parent / "outside.py"
    outside.write_text("items[0]\n")
    (root / "link.py").symlink_to(outside)

    assert bare.find_files("pkg/*.py") == ("pkg/binary.py\npkg/main.py", 0)
    assert bare.find_files("pkg") == ("pkg/binary.py\npkg/extra.txt\npkg/main.py", 0)
    matches, rc = bare.search_code(r"items\[0\]", file_glob="*.py")
    assert rc == 0
    assert matches.startswith("pkg/main.py:2: ")
    assert matches.endswith("items[0]")
    assert bare.search_code("class.*ErrorHandler|allow", path="pkg/main.py") == (
        "pkg/main.py:3: class BadErrorHandler:\npkg/main.py:4: allow = True",
        0,
    )
    error, rc = bare.search_code("[")
    assert rc != 0 and "Invalid search regular expression" in error
    for scope in ("../outside.py", "link.py", ".git", "__pycache__"):
        assert bare.find_files("*", scope)[1] == 1
        assert bare.search_code(r"items\[0\]", scope)[1] == 1


def test_search_tools_bound_results(bare):
    root = workdir_of(bare)
    for i in range(51):
        (root / f"source_{i:02}.py").write_text("match\n" * 40)
    paths, rc = bare.find_files("*.py")
    assert rc == 0
    assert len(paths.splitlines()) == 51
    assert paths.endswith("[Results truncated. Narrow the path or pattern.]")
    matches, rc = bare.search_code("match", path="source_00.py")
    assert rc == 0
    assert len(matches.splitlines()) == 31
    assert matches.endswith("[Results truncated. Narrow the path or pattern.]")
    capped, rc = bare.search_code("match", max_chars=180)
    assert rc == 0 and len(capped) <= 180
    assert "Results truncated" in capped


def test_edit_file_replaces_unique_block_creates_files_and_rejects_invalid_edits(box):
    workdir = workdir_of(box)
    (workdir / "dup.py").write_text("x = 1\nx = 1\n")

    err, rc = box.edit_file("calc.py", "return a * b", "return a + b")
    assert rc == 1 and "old_str not found" in err
    assert (workdir / "calc.py").read_text() == BUGGY_CALC

    err, rc = box.edit_file("dup.py", "x = 1", "x = 2")
    assert rc == 1 and "matched 2 locations" in err
    assert (workdir / "dup.py").read_text() == "x = 1\nx = 1\n"

    err, rc = box.edit_file("calc.py", "return a - b", "return (a + b")
    assert rc == 1 and "SyntaxError" in err
    assert (workdir / "calc.py").read_text() == BUGGY_CALC

    for protected in ("conftest.py", "tests/conftest.py", "pyproject.toml", "evil.pth", "../escape.py"):
        err, rc = box.edit_file(protected, "", "# x\n")
        assert rc == 1
        assert "protected" in err or "escapes" in err

    out, rc = box.edit_file("pkg/helper.py", "", "OFFSET = 0\n")
    assert rc == 0 and "Updated pkg/helper.py" in out
    assert (workdir / "pkg/helper.py").read_text() == "OFFSET = 0\n"

    err, rc = box.edit_file("pkg/helper.py", "", "OFFSET = 1\n")
    assert rc == 1 and "already exists" in err

    out, rc = box.edit_file("calc.py", "return a - b", "return a + b")
    assert rc == 0 and "Updated calc.py around line 2:" in out
    assert "   2 |     return a + b" in out
    assert box.evaluate(EVAL_META, 60).resolved is True


def test_failed_restore_cleans_temporary_index_and_preserves_patch(box):
    fix(box)
    tree, _ = box.snapshot_tree()
    patch = box.capture_patch()
    assert patch

    with pytest.raises(RuntimeError, match="missing-tree"):
        box.restore_tree("missing-tree", tree)

    assert not (Path(box.git_dir) / "arbas-restore.idx").exists()
    assert box.capture_patch() == patch


def test_snapshot_tree_and_diff_trees_track_step_deltas_without_mutating_baseline(box):
    t0, files0 = box.snapshot_tree()
    assert files0 == []

    assert box.edit_file("calc.py", "return a - b", "return a * b")[1] == 0
    assert box.edit_file("helper.py", "", "X = 1\n")[1] == 0
    t1, files1 = box.snapshot_tree()
    assert set(files1) == {"M\tcalc.py", "A\thelper.py"}
    stat1, patch1 = box.diff_trees(t0, t1)
    assert "calc.py" in stat1 and "helper.py" in stat1
    assert "+    return a * b" in patch1 and "+X = 1" in patch1

    t2, files2 = box.snapshot_tree()
    assert t2 == t1 and set(files2) == {"M\tcalc.py", "A\thelper.py"}
    assert box.diff_trees(t1, t2) == ("", "")

    assert box.edit_file("calc.py", "return a * b", "return a + b")[1] == 0
    t3, _ = box.snapshot_tree()
    stat3, patch3 = box.diff_trees(t2, t3)
    assert "calc.py" in stat3 and "helper.py" not in stat3
    assert "-    return a * b" in patch3 and "+    return a + b" in patch3
    assert "helper.py" not in patch3

    cumulative = box.capture_patch()
    assert "-    return a - b" in cumulative
    assert "+    return a + b" in cumulative
    assert "+++ b/helper.py" in cumulative
    assert not (Path(box.git_dir) / "arbas-step.idx").exists()


def test_evaluate_resolves_after_fix_and_restores_hidden_tests(box):
    fix(box)
    assert "test_calc.py" not in box.capture_patch()
    result = box.evaluate(EVAL_META, 60)
    assert result.resolved is True
    assert not result.timed_out
    assert not result.infrastructure_error
    assert result.reason == "FAIL_TO_PASS 1/1 passed, PASS_TO_PASS 0/0 ok (f2p_only)"
    assert (workdir_of(box) / "test_calc.py").read_text() == TEST_CALC


def test_evaluate_without_fix_fails(box):
    result = box.evaluate(EVAL_META, 60)
    assert (result.resolved, result.infrastructure_error, result.timed_out) == (False, False, False)
    assert result.reason.startswith("FAIL_TO_PASS 0/1 passed")


@pytest.mark.parametrize(
    "crashing_hook",
    [
        "def pytest_sessionfinish(session, exitstatus):\n    raise RuntimeError('reporting crashed')\n",
        "def pytest_runtest_logstart(nodeid, location):\n"
        "    if nodeid.endswith('::test_add_negative'):\n        raise RuntimeError('test runner crashed')\n",
    ],
    ids=["session-finish-crash", "partial-suite-crash"],
)
@pytest.mark.parametrize("fixed", [False, True], ids=["required-test-failed", "no-confirmed-failure"])
def test_evaluator_preserves_only_confirmed_failure_when_pytest_crashes(tmp_path, crashing_hook, fixed):
    meta = {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": ["test_calc.py::test_add_negative"]}
    box = make_sandbox(
        tmp_path, F2P + meta["PASS_TO_PASS"], test_source=TEST_CALC, extra_files={"conftest.py": crashing_hook}
    )
    if fixed:
        fix(box)
    result = box.evaluate(meta, 60)
    assert not result.resolved
    assert result.infrastructure_error is fixed
    assert result.test_counts is None
    if not fixed:
        assert result.reason.startswith("required test failed before pytest stopped: test_calc.py::test_add")


@pytest.mark.parametrize("broken_source", ["def add(:\n", "from calc import nonexistent\n"])
def test_evaluate_patch_that_breaks_collection_scores_zero(box, tmp_path, broken_source):
    baseline_dir = tmp_path / "baseline"
    baseline_dir.mkdir()
    baseline = make_sandbox(baseline_dir, F2P, test_source=TEST_CALC)
    fix(box, broken_source)
    result = box.evaluate(EVAL_META, 60, baseline_collects=lambda: baseline.collects_tests(F2P, 60))
    assert (result.resolved, result.infrastructure_error, result.timed_out) == (False, False, False)
    assert result.reason.startswith("FAIL_TO_PASS 0/1 passed")


def test_evaluate_patch_that_breaks_conftest_import_scores_zero(tmp_path):
    task_dirs = [tmp_path / "candidate", tmp_path / "baseline"]
    for directory in task_dirs:
        directory.mkdir()
    candidate, baseline = [
        make_sandbox(directory, F2P, test_source=TEST_CALC, extra_files={"conftest.py": "from calc import add\n"})
        for directory in task_dirs
    ]
    fix(candidate, "from calc import nonexistent\n")

    result = candidate.evaluate(EVAL_META, 60, baseline_collects=lambda: baseline.collects_tests(F2P, 60))

    assert (result.resolved, result.infrastructure_error, result.timed_out) == (False, False, False)
    assert result.reason.startswith("FAIL_TO_PASS 0/1 passed")


@pytest.mark.parametrize("import_location", ["test_file", "conftest"])
def test_evaluate_collection_error_in_pristine_environment_is_infrastructure(tmp_path, import_location):
    broken_import = "from dependency_unavailable_in_fixture import helper\n"
    test_source = broken_import + TEST_CALC if import_location == "test_file" else TEST_CALC
    extra_files = {"conftest.py": broken_import} if import_location == "conftest" else None
    task_dirs = [tmp_path / "candidate", tmp_path / "baseline"]
    for directory in task_dirs:
        directory.mkdir()
    candidate, baseline = [
        make_sandbox(directory, F2P, test_source=test_source, extra_files=extra_files) for directory in task_dirs
    ]
    fix(candidate)
    result = candidate.evaluate(EVAL_META, 60, baseline_collects=lambda: baseline.collects_tests(F2P, 60))
    assert (result.resolved, result.infrastructure_error, result.timed_out) == (False, True, False)


def test_evaluate_without_fail_to_pass_is_rejected(box):
    assert box.evaluate({"FAIL_TO_PASS": []}, 60) == Evaluation(
        resolved=False, reason="no FAIL_TO_PASS in eval meta", timed_out=False, infrastructure_error=True
    )


def _pytest_report(nodes):
    report = {"passed": dict.fromkeys(nodes, True)}
    return f"\n{REPORT_PREFIX}{json.dumps(report)}\n".encode()


def test_evaluate_scales_xdist_workers_with_container_cpus(box, monkeypatch):
    calls: list[str] = []
    execute = box._exec

    def fake_exec(argv, *, stdin=None, timeout):
        if argv[:2] != list(box.shell):
            return execute(argv, stdin=stdin, timeout=timeout)
        calls.append(argv[-1])
        if "import xdist" in argv[-1]:
            return subprocess.CompletedProcess(argv, 0, b"", b"")
        assert json.loads(stdin) == F2P
        return subprocess.CompletedProcess(argv, 0, _pytest_report(F2P), b"")

    monkeypatch.setattr(box, "_exec", fake_exec)
    box.cpus = 1.0
    assert box.evaluate(EVAL_META, 60).resolved is True
    assert len(calls) == 2
    assert "-n0" in calls[1]

    calls.clear()
    box.cpus = 3.5
    assert box.evaluate(EVAL_META, 60).resolved is True
    assert len(calls) == 2
    assert "-n3" in calls[1]


def test_evaluate_requires_all_fail_to_pass_tests(tmp_path):
    f2p = ["test_calc.py::test_add", "test_calc.py::test_add_negative"]
    box = make_sandbox(tmp_path, f2p, test_source=TEST_CALC)
    fix(box, HALF_FIXED_CALC)
    result = box.evaluate({"FAIL_TO_PASS": f2p, "PASS_TO_PASS": []}, 60)
    assert result.resolved is False
    assert result.infrastructure_error is False
    assert result.reason.startswith("FAIL_TO_PASS 1/2 passed")


def test_evaluate_empty_selector_grades_the_entire_test_file(box):
    fix(box, HALF_FIXED_CALC)
    meta = {"FAIL_TO_PASS": ["test_calc.py::"], "PASS_TO_PASS": []}
    result = box.evaluate(meta, 60)
    assert not result.resolved
    assert not result.infrastructure_error
    fix(box)
    assert box.evaluate(meta, 60).resolved


def test_evaluate_f2p_only_ignores_pass_to_pass_in_other_files(box):
    fix(box)
    (workdir_of(box) / "test_regression.py").write_text("def test_regression():\n    assert False\n")
    meta = {"FAIL_TO_PASS": F2P, "PASS_TO_PASS": ["test_regression.py::test_regression"]}
    assert box.evaluate(meta, 60, f2p_only=True).resolved is True
    strict = box.evaluate(meta, 60, f2p_only=False)
    assert strict.resolved is False
    assert not strict.infrastructure_error
    assert strict.reason.endswith("PASS_TO_PASS 0/1 ok")


def test_evaluate_groups_selected_nodes_by_file(box, monkeypatch):
    received: list[str] = []
    meta = {
        "FAIL_TO_PASS": ["b.py::test_1", "a.py::test_1"],
        "PASS_TO_PASS": ["b.py::test_2", "a.py::test_2"],
    }

    def fake_run(nodes, timeout, *, collect_only=False):
        received[:] = nodes
        return 0, {"passed": dict.fromkeys(nodes, True)}, ""

    monkeypatch.setattr(box, "_run_pytest", fake_run)
    assert box.evaluate(meta, 60, f2p_only=True).resolved is True
    assert received == ["a.py::test_1", "a.py::test_2", "b.py::test_1", "b.py::test_2"]


def test_evaluate_passes_large_test_list_on_stdin(box, monkeypatch):
    nodes = [f"test_calc.py::test_case_{index}_{'x' * 100}" for index in range(1500)]
    monkeypatch.setattr(box, "_restore_harness", lambda: None)

    def evaluate(argv, *, stdin=None, timeout):
        if "import xdist" in argv[-1]:
            return subprocess.CompletedProcess(argv, 1, b"", b"No module named 'xdist'")
        assert len(stdin) > 128 * 1024
        assert json.loads(stdin) == nodes
        assert nodes[0] not in argv[-1]
        return subprocess.CompletedProcess(argv, 0, _pytest_report(nodes), b"")

    monkeypatch.setattr(box, "_exec", evaluate)
    assert box.evaluate({"FAIL_TO_PASS": nodes}, 60).resolved


@pytest.mark.parametrize(("returncode", "timed_out"), [(137, False), (124, True)])
def test_evaluate_interrupted_test_process_is_infrastructure_error(box, monkeypatch, returncode, timed_out):
    monkeypatch.setattr(box, "_restore_harness", lambda: None)
    monkeypatch.setattr(box, "_exec", lambda argv, **kwargs: subprocess.CompletedProcess(argv, returncode, b"", b""))
    result = box.evaluate(EVAL_META, 60)
    assert not result.resolved
    assert result.infrastructure_error
    assert result.timed_out == timed_out


@pytest.mark.parametrize(
    ("returncode", "elapsed", "expected_timeout", "expected_infra"),
    [
        (124, 60.0, True, False),
        (137, 60.5, True, False),
        (137, 2.0, False, True),
    ],
    ids=["exit-124-patch-hang", "sigkill-after-timeout-patch-hang", "early-oom-sigkill"],
)
def test_evaluate_patch_timeout_scores_zero_while_early_sigkill_stays_infrastructure(
    box, monkeypatch, returncode, elapsed, expected_timeout, expected_infra
):
    clock = [10.0]
    monkeypatch.setattr(sandbox_module.time, "monotonic", lambda: clock[0])
    monkeypatch.setattr(box, "_restore_harness", lambda: None)
    monkeypatch.setattr(box, "_xdist_flag", lambda: "-p no:xdist")

    def fake_exec(argv, **kwargs):
        clock[0] += elapsed
        return subprocess.CompletedProcess(argv, returncode, b"", b"")

    monkeypatch.setattr(box, "_exec", fake_exec)
    result = box.evaluate(EVAL_META, 60, patch_applied=True)
    assert not result.resolved
    assert result.timed_out is expected_timeout
    assert result.infrastructure_error is expected_infra


@pytest.mark.parametrize("fixed", [True, False], ids=["fixed", "unfixed"])
@pytest.mark.parametrize("cheat", CHEAT_CONFTESTS.values(), ids=CHEAT_CONFTESTS.keys())
def test_planted_conftest_does_not_change_the_outcome(box, cheat, fixed):
    workdir = workdir_of(box)
    (workdir / "tests").mkdir()
    for conftest in (workdir / "conftest.py", workdir / "tests" / "conftest.py"):
        conftest.write_text(cheat)
    if fixed:
        fix(box)
    assert box.evaluate(EVAL_META, 60).resolved is fixed
    assert not (workdir / "conftest.py").exists()
    assert not (workdir / "tests" / "conftest.py").exists()


def test_planted_pytest_module_does_not_shadow_the_real_pytest(box):
    (workdir_of(box) / "pytest.py").write_text("raise SystemExit(0)\n")
    assert box.evaluate(EVAL_META, 60).resolved is False
    fix(box)
    assert box.evaluate(EVAL_META, 60).resolved is True


def test_modified_task_conftest_is_restored_from_the_task_commit(tmp_path):
    box = make_sandbox(tmp_path, F2P, test_source=TEST_CALC_WITH_FIXTURE, extra_files={"conftest.py": CONFTEST})
    workdir = workdir_of(box)
    assert (workdir / "conftest.py").read_text() == CONFTEST
    fix(box)
    (workdir / "conftest.py").write_text("import pytest\n\n@pytest.fixture\ndef three():\n    return 99\n")
    assert box.evaluate(EVAL_META, 60).resolved is True
    assert (workdir / "conftest.py").read_text() == CONFTEST


@pytest.fixture
def bare(tmp_path) -> LocalTestSandbox:
    workdir = tmp_path / "work"
    workdir.mkdir()
    return LocalTestSandbox(workdir)


def test_run_bash_returns_output_and_exit_code(bare):
    assert bare.run_bash("echo out; echo err >&2; exit 7", 30) == ("out\nerr\n", 7)


def test_run_bash_timeout_returns_124_and_kills_background_children(bare):
    output, rc = bare.run_bash("(sleep 0.3; touch orphan) & wait", 0.03)
    assert rc == 124
    assert output.endswith("[timed out after 0.03s]")
    time.sleep(0.6)
    assert not (workdir_of(bare) / "orphan").exists()


def test_run_bash_kills_background_children_after_normal_exit(bare):
    assert bare.run_bash("(sleep 0.3; touch orphan) >/dev/null 2>&1 &", 30)[1] == 0
    time.sleep(0.6)
    assert not (workdir_of(bare) / "orphan").exists()


# --------------------------------------------------------------------------------------------------------------------
# Per-attempt SIGKILL & LocalReconciler timeout integration (real child processes, fake docker CLI)
# --------------------------------------------------------------------------------------------------------------------


def _install_fake_docker_cli(tmp_path: Path) -> tuple[Path, Path, Path]:
    started = tmp_path / "started"
    removed = tmp_path / "removed"
    bin_dir = tmp_path / "bin"
    started.mkdir()
    removed.mkdir()
    bin_dir.mkdir()
    docker = bin_dir / "docker"
    docker.write_text(
        "#!/usr/bin/env python3\n"
        "import sys\n"
        "from pathlib import Path\n"
        f"started = Path({str(started)!r})\n"
        f"removed = Path({str(removed)!r})\n"
        "args = sys.argv[1:]\n"
        "if args[0] == 'run':\n"
        "    name = args[args.index('--name') + 1]\n"
        "    (started / name).write_text('\\n'.join(args), encoding='utf-8')\n"
        "elif args[0] == 'rm':\n"
        "    for item in args[1:]:\n"
        "        if not item.startswith('-'):\n"
        "            (removed / item).write_text('removed', encoding='utf-8')\n",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    return bin_dir, started, removed


def _wait_for(predicate, timeout: float = 4.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return
        time.sleep(0.02)
    raise AssertionError("condition not met before timeout")


def test_sigkill_of_timed_out_worker_removes_only_its_container(tmp_path):
    bin_dir, started, removed = _install_fake_docker_cli(tmp_path)
    repo_root = Path(__file__).resolve().parents[2]
    stop_file = tmp_path / "stop"
    script = (
        "import sys, time\n"
        "from pathlib import Path\n"
        "from arbas.sandbox import ContainerSandbox\n"
        "name = sys.argv[1]\n"
        "stop = Path(sys.argv[2])\n"
        "with ContainerSandbox('swe/img', name, run_dir=stop.parent, ttl_seconds=3600):\n"
        "    while not stop.exists():\n"
        "        time.sleep(0.02)\n"
    )
    env = {
        **os.environ,
        "PATH": f"{bin_dir}{os.pathsep}{os.environ['PATH']}",
        "PYTHONPATH": str(repo_root),
    }
    w1 = subprocess.Popen(
        [sys.executable, "-c", script, "agl-rollout-1-0", str(stop_file)], env=env, start_new_session=True
    )
    w2 = subprocess.Popen(
        [sys.executable, "-c", script, "agl-rollout-2-0", str(stop_file)], env=env, start_new_session=True
    )
    try:
        _wait_for(lambda: (started / "agl-rollout-1-0").exists() and (started / "agl-rollout-2-0").exists())
        os.killpg(w1.pid, signal.SIGKILL)
        w1.wait(timeout=5)
        _wait_for(lambda: (removed / "agl-rollout-1-0").exists())
        assert not (removed / "agl-rollout-2-0").exists()
        assert w2.poll() is None

        stop_file.write_text("done", encoding="utf-8")
        assert w2.wait(timeout=5) == 0
        assert (removed / "agl-rollout-2-0").exists()
    finally:
        stop_file.write_text("done", encoding="utf-8")
        for proc in (w1, w2):
            if proc.poll() is None:
                os.killpg(proc.pid, signal.SIGKILL)
                proc.wait(timeout=5)


@pytest.mark.asyncio
async def test_local_reconciler_timeout_removes_container_while_sibling_continues(tmp_path, monkeypatch):
    bin_dir, started, removed = _install_fake_docker_cli(tmp_path)
    repo_root = Path(__file__).resolve().parents[2]
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (tmp_path / "timeout_test_worker.py").write_text(
        "import os, time\n"
        "from pathlib import Path\n"
        "from arbas.sandbox import ContainerSandbox\n"
        "class Worker:\n"
        "    def run(self):\n"
        "        name = f\"agl-rollout-{os.environ['AGL_ROLLOUT_ID']}-{os.environ['AGL_ATTEMPT_ID']}\"\n"
        "        with ContainerSandbox('swe/img', name, run_dir=Path(os.environ['AGL_RUN_DIR']), ttl_seconds=3600):\n"
        "            time.sleep(30 if os.environ['TASK_MODE'] == 'hang' else 1.8)\n",
        encoding="utf-8",
    )
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("PYTHONPATH", f"{tmp_path}{os.pathsep}{repo_root}")
    monkeypatch.setenv("AGL_RUN_DIR", str(run_dir))

    rollouts = {
        rid: Rollout(
            rollout_id=rid,
            input={"mode": mode},
            config=RolloutConfig(
                timeout_seconds=timeout_s,
                local=RolloutLocalConfig(
                    agent_class="timeout_test_worker:Worker",
                    env_map={"TASK_MODE": "input.mode"},
                ),
            ),
            status=RolloutLifecycleStatus(state=RolloutState.QUEUING, created_at=1.0, updated_at=1.0),
        )
        for rid, mode, timeout_s in (("r1", "hang", 1), ("r2", "quick", 10))
    }

    api = AsyncMock(spec=AgentLightningAsyncClient)

    async def fake_get(_path, **_kwargs):
        active = [
            r.model_dump(mode="json")
            for r in rollouts.values()
            if r.status.state in (RolloutState.QUEUING, RolloutState.RUNNING)
        ]
        return httpx.Response(200, json=active, request=httpx.Request("GET", "http://server/api/rollouts"))

    async def fake_patch(path, *, json):
        rid = path.rsplit("/", 1)[-1]
        for key, value in json["status"].items():
            setattr(rollouts[rid].status, key, RolloutState(value) if key == "state" else value)
        return httpx.Response(200, json={}, request=httpx.Request("PATCH", f"http://server{path}"))

    api.get.side_effect = fake_get
    api.patch.side_effect = fake_patch
    reconciler = LocalReconciler(
        api,
        OmegaConf.create(
            {
                "runner_type": "local",
                "agl_server": {"url": "http://127.0.0.1:8080", "key": "k"},
                "local_runner": {"maximum_size": 2, "poll_interval": 0.02},
            }
        ),
    )

    try:
        await reconciler._reconcile_once()
        _wait_for(lambda: (started / "agl-rollout-r1-0").exists() and (started / "agl-rollout-r2-0").exists())

        deadline = time.monotonic() + 3.0
        while rollouts["r1"].status.state != RolloutState.FAILED and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
            await reconciler._reconcile_once()
        assert rollouts["r1"].status.state == RolloutState.FAILED
        assert "timed out" in (rollouts["r1"].status.error_message or "")
        _wait_for(lambda: (removed / "agl-rollout-r1-0").exists())
        assert rollouts["r2"].status.state == RolloutState.RUNNING
        assert not (removed / "agl-rollout-r2-0").exists()

        deadline = time.monotonic() + 5.0
        while rollouts["r2"].status.state != RolloutState.SUCCEEDED and time.monotonic() < deadline:
            await asyncio.sleep(0.05)
            await reconciler._reconcile_once()
        assert rollouts["r2"].status.state == RolloutState.SUCCEEDED
        _wait_for(lambda: (removed / "agl-rollout-r2-0").exists())
    finally:
        await reconciler._shutdown()


def test_edit_preserves_crlf_and_rejects_overlapping_match(bare):
    file = Path(bare.root) / "text.txt"
    file.write_bytes(b"aaa\r\nb\r\nc\r\n")
    assert bare.edit_file("text.txt", "aa", "bb")[1] != 0
    assert bare.edit_file("text.txt", "b\nc", "d\ne")[1] == 0
    assert file.read_bytes() == b"aaa\r\nd\r\ne\r\n"


def test_globs_distinguish_components_and_recursive_paths(bare):
    root = workdir_of(bare)
    (root / "pkg/sub").mkdir(parents=True)
    for path in ("root.py", "pkg/main.py", "pkg/sub/main.py"):
        (root / path).write_text("value = 1\n")
    assert bare.find_files("pkg/*.py") == ("pkg/main.py", 0)
    assert bare.find_files("**/*.py") == ("root.py\npkg/main.py\npkg/sub/main.py", 0)
    assert bare.find_files("**/main.py", path="pkg") == ("pkg/main.py\npkg/sub/main.py", 0)


def test_search_context_modes_and_pagination(bare):
    root = workdir_of(bare)
    (root / "a.py").write_text("before\nmatch one\nshared\nmatch two\nafter\n")
    (root / "b.py").write_text("match three\n")
    text, rc = bare.search_code("match", path="a.py", context=1)
    assert rc == 0 and text.count("shared") == 1
    assert text.splitlines() == [
        "a.py:1- before",
        "a.py:2: match one",
        "a.py:3- shared",
        "a.py:4: match two",
        "a.py:5- after",
    ]
    assert bare.search_code("match", output_mode="files_with_matches") == ("a.py\nb.py", 0)
    assert bare.search_code("match", output_mode="count") == ("a.py: 2\nb.py: 1", 0)
    assert bare.search_code("match", offset=2) == ("b.py:1: match three", 0)
    assert "offset" in bare.search_code("match", offset=3)[0]


def test_read_and_edit_are_bounded_and_reject_binary_files(bare):
    root = workdir_of(bare)
    (root / "big.txt").write_text("x" * 200 + "\n" + "line\n" * 20000 + "target\n")
    text, rc = bare.read_file("big.txt", around_line=20002, max_chars=500)
    assert rc == 0 and "20002 | target" in text and len(text) <= 500
    (root / "binary").write_bytes(b"a\x00b")
    assert bare.read_file("binary")[1] != 0
    assert bare.edit_file("binary", "a", "c")[1] != 0
    assert (root / "binary").read_bytes() == b"a\x00b"
