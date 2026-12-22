"""Docker sandbox holding the task repository that subagents edit and hidden tests grade.

The agent runs on the host; ``ContainerSandbox`` starts a stock SWE-smith image with
``--network=none``, CPU/RAM limits, and no secrets, executing commands via ``docker exec``.
"""

from __future__ import annotations

import json
import logging
import shlex
import subprocess
import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path, PurePosixPath
from typing import Any

from arbas.config import normalize_memory_limit
from arbas.evaluation.grading import (
    EXIT_TIMEOUT,
    REPORT_PREFIX,
    Evaluation,
    PytestReport,
    grade,
    parse_report,
    select_eval_nodes,
)
from arbas.evaluation.grading import TestCounts as TestCounts
from arbas.images import cached_image
from arbas.source_view import FileWindow, SearchHits
from arbas.source_view import render_observation as render_observation
from arbas.source_view import truncate_excerpt as truncate_excerpt
from arbas.types import EditFileArgs, FindFilesArgs, ReadFileArgs, SearchCodeArgs, SearchMode

RUN_LABEL = "arbas.run"
TESTBED = "/testbed"
log = logging.getLogger(__name__)

_CONTAINER_GIT_DIR = "/tmp/.arbas-base.git"
_CMD_ENV = {
    "PAGER": "cat",
    "MANPAGER": "cat",
    "LESS": "-R",
    "PIP_PROGRESS_BAR": "off",
    "TQDM_DISABLE": "1",
    "PYTHONDONTWRITEBYTECODE": "1",
    # Docker `--cpus` limits CFS quota without hiding host CPUs from `os.cpu_count()` (e.g. 192 on H200 nodes);
    # cap parallel runtimes inside containers (Modin/Ray, Dask, BLAS) to stay within Slurm's 4096-PID cgroup.
    "OMP_NUM_THREADS": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
    "NUMEXPR_NUM_THREADS": "1",
    "NUMEXPR_MAX_THREADS": "1",
    "VECLIB_MAXIMUM_THREADS": "1",
    "TOKENIZERS_PARALLELISM": "false",
    "RAYON_NUM_THREADS": "1",
    "GOMAXPROCS": "1",
    "LOKY_MAX_CPU_COUNT": "1",
    "MODIN_CPUS": "2",
    "DASK_NUM_WORKERS": "2",
}
_PROTECTED_NAMES = frozenset(
    {"conftest.py", "pytest.ini", "tox.ini", "setup.cfg", "pyproject.toml", "sitecustomize.py", "usercustomize.py"}
)
_ARTIFACT_IGNORES = (
    ".venv/",
    "__pycache__/",
    "*.py[cod]",
    ".pytest_cache/",
    ".mypy_cache/",
    ".ruff_cache/",
    "*.egg-info/",
    ".coverage",
    "*.tmp",
)
# A repository's .gitignore can override info/exclude, so staging must exclude artifacts too.
_PATCH_PATHS = (
    ".",
    *(f":(exclude,glob)**/{pattern}" for pattern in _ARTIFACT_IGNORES if not pattern.endswith("/")),
    *(f":(exclude,glob)**/{pattern.rstrip('/')}/**" for pattern in _ARTIFACT_IGNORES),
)
_KILL_AFTER_SECONDS = 5
_EXEC_HOST_MARGIN_SECONDS = 15
_REAPER_STOP_TIMEOUT_SECONDS = 30
_EXIT_SIGKILL = 137
_PYTEST_RUNNER = (Path(__file__).parent / "evaluation" / "pytest_runner.py").read_text(encoding="utf-8")
_WORKSPACE_TOOLS = Path(__file__).with_name("workspace_tools.py").read_text(encoding="utf-8")
_ACTIVATE_VERIFIED_ENV = (
    "if [[ -d /opt/miniconda3/envs/testbed ]]; then\n"
    "    source /opt/miniconda3/bin/activate && conda activate testbed || exit $?\n"
    "fi\n"
)


class TaskSetupError(RuntimeError):
    """A task cannot run with the branch, tests, or Python supplied by its image."""


class ContainerSandbox:
    """Throwaway SWE-smith container: ``--network=none``, CPU/RAM capped, no secrets or bind mounts."""

    root = TESTBED
    git_dir = _CONTAINER_GIT_DIR
    cpus: float = 1.0
    python = "python"
    shell: tuple[str, ...] = ("bash", "-lc")  # login shell activates the image's conda env
    _shell_prefix = ""

    def __init__(
        self,
        image: str,
        name: str,
        *,
        run_dir: Path,
        cpus: float = 1.0,
        memory: str = "6g",
        ttl_seconds: int = 7200,
        image_cache_gib: int = 0,
    ) -> None:
        if cpus <= 0:
            raise ValueError("cpus must be positive")
        self.image = image
        self.name = name
        self.run_dir = run_dir
        self.cpus = float(cpus)
        self.memory = normalize_memory_limit(memory)
        self.ttl_seconds = ttl_seconds
        self.image_cache_bytes = image_cache_gib * 1024**3
        self._tests = b""
        self._configs = b""
        self._reaper: subprocess.Popen[bytes] | None = None

    def __enter__(self) -> ContainerSandbox:
        reaper = subprocess.Popen(
            ["sh", "-c", _REAPER_SCRIPT, "arbas-reap", self.name],
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            start_new_session=True,
        )
        try:
            self._start_container()
            if self.image.removesuffix(":latest") == "swebench/swesmith.x86_64.sunpy_1776_sunpy.f8edfd5c":
                self._update_sunpy_leap_seconds()
        except BaseException:
            self._close_reaper(reaper)
            raise
        self._reaper = reaper
        return self

    def __exit__(self, exc_type: object, *_: object) -> None:
        reaper = self._reaper
        self._reaper = None
        if reaper is not None:
            status = self._close_reaper(reaper)
            if status and exc_type is None:
                raise RuntimeError(f"Failed to remove Docker container {self.name}: exit {status}")

    @staticmethod
    def _close_reaper(reaper: subprocess.Popen[bytes]) -> int:
        assert reaper.stdin is not None
        reaper.stdin.close()
        try:
            return reaper.wait(timeout=_REAPER_STOP_TIMEOUT_SECONDS)
        except subprocess.TimeoutExpired:
            reaper.kill()
            reaper.wait()
            return EXIT_TIMEOUT

    def _start_container(self) -> None:
        with cached_image(self.image, self.image_cache_bytes):
            subprocess.run(
                [
                    "docker", "run", "--detach", "--rm", "--init", "--pull=never", "--network=none",
                    "--cpus", _format_cpus(self.cpus),
                    "--memory", self.memory,
                    "--memory-swap", self.memory,
                    "--name", self.name,
                    "--label", f"{RUN_LABEL}={self.run_dir.resolve()}",
                    self.image, "sleep", str(self.ttl_seconds),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )  # fmt: skip

    def _update_sunpy_leap_seconds(self) -> None:
        # The stock SunPy image uses an expired Astropy table and elevates its warning to an error.
        self._run_python(
            "import sys\n"
            "from pathlib import Path\n"
            "from astropy.utils import iers\n"
            "Path(iers.IERS_LEAP_SECOND_FILE).write_bytes(sys.stdin.buffer.read())",
            self.root,
            stdin=Path(__file__).with_name("Leap_Second.dat").read_bytes(),
        )

    def _exec(
        self, argv: list[str], *, stdin: bytes | None = None, timeout: float
    ) -> subprocess.CompletedProcess[bytes]:
        env = [arg for key, value in _CMD_ENV.items() for arg in ("-e", f"{key}={value}")]
        command = [
            "docker", "exec", *(["-i"] if stdin is not None else []), "-w", self.root, *env, self.name,
            "timeout", f"--kill-after={_KILL_AFTER_SECONDS}", str(timeout), *argv,
        ]  # fmt: skip
        return subprocess.run(
            command,
            input=stdin,
            stdin=None if stdin is not None else subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout + _EXEC_HOST_MARGIN_SECONDS,
        )

    def _run(self, argv: list[str], *, stdin: bytes | None = None, timeout: float = 120) -> bytes:
        proc = self._exec(argv, stdin=stdin, timeout=timeout)
        if proc.returncode != 0:
            detail = (proc.stdout + proc.stderr).decode(errors="replace").strip()
            raise RuntimeError(f"{shlex.join(argv)} failed with exit {proc.returncode}: {detail}")
        return proc.stdout

    def _git(self, *args: str, baseline: bool = False, index: str | None = None, timeout: float = 120) -> bytes:
        command = ["git", "-c", "safe.directory=*", "-c", "user.name=arbas", "-c", "user.email=arbas@local"]
        if baseline:
            command[1:1] = ["--git-dir", self.git_dir, "--work-tree", self.root]
        if index is not None:
            command[:0] = ["env", f"GIT_INDEX_FILE={index}"]
        return self._run([*command, *args], timeout=timeout)

    def _archive(self, rev: str, paths: list[str], *, require_all: bool = False) -> bytes:
        if not paths:
            return b""
        listed = self._git("ls-tree", "-r", "-z", "--name-only", rev, "--", *paths)
        existing = [path for path in listed.decode().split("\0") if path]
        if require_all and (missing := sorted(set(paths) - set(existing))):
            raise TaskSetupError(f"Tests missing in {rev}: {', '.join(missing)}")
        return self._git("archive", "--format=tar", rev, "--", *existing) if existing else b""

    def setup(self, instance_id: str, test_nodes: list[str]) -> None:
        """Check out the task branch, set aside hidden tests in host RAM, and delete ``.git``."""
        refs = self._git(
            "for-each-ref", "--format=%(refname)", f"refs/heads/{instance_id}", f"refs/remotes/*/{instance_id}"
        )
        if not refs:
            raise TaskSetupError(f"Task branch {instance_id} is missing")
        self._git("checkout", instance_id)
        self._tests = self._archive("HEAD~1", _test_files(test_nodes), require_all=True)
        self._prepare_python()
        tracked = self._git("ls-files", "-z").decode().split("\0")
        self._configs = self._archive("HEAD", [path for path in tracked if path and _is_protected(path)])
        self._init_baseline()

    def _prepare_python(self) -> None:
        venv = f"{self.root}/.venv"
        if self._exec(["test", "-d", venv], timeout=30).returncode == 0:
            self.python = f"{venv}/bin/python"
            self._shell_prefix = f"export PATH={shlex.quote(venv + '/bin')}:$PATH\n"
        proc = self._exec(self._python_command("import pytest, sys; print(sys.executable)", self.root), timeout=30)
        if proc.returncode:
            output = (proc.stdout + proc.stderr).decode(errors="replace")
            log.error("Image Python preflight: python=%s exit=%d tail=%s", self.python, proc.returncode, output[-2000:])
            raise TaskSetupError(f"Cannot import pytest using {self.python} (exit {proc.returncode})")
        self.python = proc.stdout.decode().splitlines()[-1]
        log.info("Task Python: %s", self.python)

    def setup_verified(self, base_commit: str) -> None:
        """Initialize a worktree from the unpatched Verified instance image."""
        self._git("checkout", "--detach", base_commit)
        self._init_baseline()
        self._shell_prefix = _ACTIVATE_VERIFIED_ENV

    def _init_baseline(self) -> None:
        self._run(["rm", "-rf", f"{self.root}/.git", self.git_dir])
        self._git("init", "-q", baseline=True)
        info_dir = f"{self.git_dir}/info"
        self._run(["mkdir", "-p", info_dir])
        self._run(["tee", "-a", f"{info_dir}/exclude"], stdin=("\n" + "\n".join(_ARTIFACT_IGNORES) + "\n").encode())
        self._git("add", "-A", "--", *_PATCH_PATHS, baseline=True)
        self._git("commit", "-q", "-m", "baseline", "--allow-empty", baseline=True)

    def run_bash(self, command: str, timeout: float) -> tuple[str, int]:
        try:
            return self.execute_bash(command, timeout)
        except OSError as exc:
            return f"[failed to start: {exc}]", 1

    def execute_bash(self, command: str, timeout: float) -> tuple[str, int]:
        started = time.monotonic()
        try:
            proc = self._exec([*self.shell, self._shell_prefix + "set -o pipefail\n" + command], timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            output = ((exc.stdout or b"") + (exc.stderr or b"")).decode(errors="replace")
            return f"{output}\n[timed out after {timeout}s]", EXIT_TIMEOUT
        output = (proc.stdout + proc.stderr).decode(errors="replace")
        rc = _exit_code(proc.returncode, started, timeout)
        if rc == EXIT_TIMEOUT:
            return f"{output}\n[timed out after {timeout}s]", rc
        return output, rc

    def _run_python(self, code: str, path: str, *, stdin: bytes | None = None) -> bytes:
        return self._run(self._python_command(code, path), stdin=stdin, timeout=30)

    def _python_command(self, code: str, path: str) -> list[str]:
        return [
            *self.shell,
            self._shell_prefix + 'exec "$@"',
            "arbas-python",
            self.python,
            "-I",
            "-B",
            "-c",
            code,
            path,
        ]

    def source_tool(
        self, args: FindFilesArgs | SearchCodeArgs | ReadFileArgs | EditFileArgs
    ) -> tuple[SearchHits | FileWindow | str, int]:
        if not args.path.strip() or "\x00" in args.path:
            return "Error: invalid repository path", 1
        request = args.model_dump(exclude={"path"})
        if isinstance(args, (FindFilesArgs, SearchCodeArgs)):
            request["limit"] = 50 if isinstance(args, FindFilesArgs) else 30
        elif isinstance(args, EditFileArgs):
            request["protected"] = sorted(_PROTECTED_NAMES)

        try:
            proc = self._exec(
                self._python_command(_WORKSPACE_TOOLS, args.path), stdin=json.dumps(request).encode(), timeout=30
            )
        except subprocess.TimeoutExpired:
            return "Error: workspace operation timed out", EXIT_TIMEOUT
        if proc.returncode:
            detail = proc.stderr.decode(errors="replace").strip()
            return f"Error: {detail or f'exit {proc.returncode}'}", proc.returncode

        data = json.loads(proc.stdout)
        if isinstance(args, (FindFilesArgs, SearchCodeArgs)):
            return SearchHits(data, request["limit"], request.get("offset", 0)), 0
        return FileWindow(**data, edited=isinstance(args, EditFileArgs)), 0

    def _source_text(
        self, args: FindFilesArgs | SearchCodeArgs | ReadFileArgs | EditFileArgs, max_chars: int
    ) -> tuple[str, int]:
        value, rc = self.source_tool(args)
        if isinstance(value, str):
            return value[:max_chars], rc
        if isinstance(value, SearchHits):
            return value.render(max_chars, group_paths=False)[0], rc
        return value.render(max_chars)[0], rc

    def find_files(self, pattern: str, path: str = ".", *, max_chars: int = 6000) -> tuple[str, int]:
        return self._source_text(FindFilesArgs(pattern=pattern, path=path), max_chars)

    def search_code(
        self,
        query: str,
        path: str = ".",
        file_glob: str | None = None,
        *,
        context: int = 0,
        output_mode: SearchMode = "content",
        offset: int = 0,
        max_chars: int = 6000,
    ) -> tuple[str, int]:
        args = SearchCodeArgs(
            query=query, path=path, file_glob=file_glob, context=context, output_mode=output_mode, offset=offset
        )
        return self._source_text(args, max_chars)

    def read_file(
        self,
        path: str,
        start_line: int = 1,
        end_line: int | None = None,
        *,
        around_line: int | None = None,
        max_chars: int = 6000,
    ) -> tuple[str, int]:
        if around_line is not None and start_line == 1:
            args = ReadFileArgs(path=path, around_line=around_line, end_line=end_line)
        else:
            args = ReadFileArgs(path=path, start_line=start_line, end_line=end_line, around_line=around_line)
        return self._source_text(args, max_chars)

    def edit_file(self, path: str, old_str: str, new_str: str, *, max_chars: int = 6000) -> tuple[str, int]:
        return self._source_text(EditFileArgs(path=path, old_str=old_str, new_str=new_str), max_chars)

    @contextmanager
    def _temporary_index(self, name: str, tree: str) -> Iterator[str]:
        """Stage against a snapshot without changing the index used by capture_patch."""
        index = f"{self.git_dir}/arbas-{name}.idx"
        try:
            self._git("read-tree", tree, baseline=True, index=index, timeout=60)
            yield index
        finally:
            self._run(["rm", "-f", "--", index], timeout=60)

    def snapshot_tree(self) -> tuple[str, list[str]]:
        """Snapshot the worktree without changing its baseline or primary index."""
        with self._temporary_index("step", "HEAD") as index:
            self._git("add", "-A", "--", *_PATCH_PATHS, baseline=True, index=index, timeout=60)
            tree = self._git("write-tree", baseline=True, index=index, timeout=60).decode().strip()
        files = self._diff("--name-status", "HEAD", tree)
        return tree, files.splitlines()

    def _diff(self, *args: str) -> str:
        diff = self._git("-c", "core.fileMode=false", "diff", *args, baseline=True, timeout=60)
        return diff.decode(errors="replace")

    def diff_stat(self, before_tree: str, after_tree: str, *stat_options: str) -> str:
        return self._diff("--stat", *stat_options, before_tree, after_tree).strip()

    def diff_trees(self, before_tree: str, after_tree: str) -> tuple[str, str]:
        """Return (diff_stat, unified_diff) between two worktree snapshots."""
        if before_tree == after_tree:
            return "", ""
        return self.diff_stat(before_tree, after_tree), self._diff(before_tree, after_tree)

    def restore_tree(self, before: str, after: str) -> list[str]:
        with self._temporary_index("restore", after) as index:
            self._git("read-tree", "--reset", "-u", before, baseline=True, index=index, timeout=60)
        restored, files = self.snapshot_tree()
        if restored != before:
            raise RuntimeError("Read-only assignment rollback did not restore the source tree")
        return files

    def apply_patch(self, patch: str) -> None:
        if patch:
            self._run(
                [
                    "git",
                    "--git-dir",
                    self.git_dir,
                    "--work-tree",
                    self.root,
                    "apply",
                    "--binary",
                    "--exclude=.venv",
                    "--exclude=.venv/*",
                    "-",
                ],
                stdin=patch.encode(),
                timeout=60,
            )

    def capture_patch(self) -> str:
        """Return ``git diff`` against the baseline commit, raising if Git fails."""
        self._git("add", "--intent-to-add", "--", *_PATCH_PATHS, baseline=True, timeout=60)
        return self._diff("--binary", "HEAD")

    def _restore_harness(self) -> None:
        names = [arg for name in sorted(_PROTECTED_NAMES) for arg in ("-name", name, "-o")]
        command = [
            "find", self.root,
            "-path", f"{self.root}/.venv", "-prune", "-o",
            "(", "-type", "f", "-o", "-type", "l", ")",
            "(", *names, "-name", "*.pth", ")",
            "-exec", "rm", "-f", "{}", "+",
        ]  # fmt: skip
        self._run(command, timeout=60)
        for archive in (self._configs, self._tests):
            if archive:
                self._run(["tar", "-xmf", "-", "-C", self.root], stdin=archive, timeout=60)

    def _xdist_flag(self) -> str:
        workers = int(self.cpus)
        has_xdist = self.run_bash(f"{shlex.quote(self.python)} -I -B -c 'import xdist'", 30)[1] == 0
        # pytest.ini can use --dist even when only one CPU is available.
        return f"-n{workers if workers > 1 else 0}" if has_xdist else "-p no:xdist"

    def evaluate(
        self,
        eval_meta: dict[str, Any],
        timeout: int,
        *,
        f2p_only: bool = True,
        baseline_collects: Callable[[], bool] | None = None,
        patch_applied: bool = False,
    ) -> Evaluation:
        fail_to_pass, pass_to_pass = select_eval_nodes(eval_meta, f2p_only=f2p_only)
        if not fail_to_pass:
            return Evaluation(False, "no FAIL_TO_PASS in eval meta", False, infrastructure_error=True)
        # Keep nodes from the same test file contiguous so module-level state matches stock pytest.
        selected = sorted(dict.fromkeys(fail_to_pass + pass_to_pass), key=lambda node: node.partition("::")[0])
        rc, report, output = self._run_pytest(selected, timeout)
        collection_regression = False
        if rc in (2, 4) and report is not None and baseline_collects is not None:
            # A conftest import failure can stop pytest before any collection hook runs.
            collection_regression = baseline_collects()
        result = grade(
            report,
            rc,
            fail_to_pass,
            pass_to_pass,
            timeout,
            f2p_only,
            collection_regression=collection_regression,
            patch_applied=patch_applied,
        )
        if result.infrastructure_error:
            log.error("Evaluator: python=%s exit=%d pytest tail=%s", self.python, rc, output[-2000:])
        elif result.test_counts is None:
            log.warning("Evaluator: %s; pytest tail=%s", result.reason, output[-2000:])
        return result

    def collects_tests(self, nodes: list[str], timeout: int) -> bool:
        rc, report, output = self._run_pytest(nodes, timeout, collect_only=True)
        if rc != 0 or report is None:
            log.error("Baseline collection: python=%s exit=%d pytest tail=%s", self.python, rc, output[-2000:])
            return False
        return True

    def _run_pytest(
        self, nodes: list[str], timeout: int, *, collect_only: bool = False
    ) -> tuple[int, PytestReport | None, str]:
        self._restore_harness()
        flags = self._xdist_flag()
        if collect_only and flags.startswith("-n"):
            flags = "-n0"
        # The grading suite selects explicit nodes. Snail's timing data is unused, and its
        # pytest_unconfigure passes a plugin name as the plugin object to Pluggy.
        command = [
            "exec", self.python, "-I", "-B", "-c", _PYTEST_RUNNER, self.root, REPORT_PREFIX,
            "--color=no", "-p", "no:cacheprovider", "-p", "no:snail", *flags.split(),
        ]  # fmt: skip
        if collect_only:
            command.append("--collect-only")
        started = time.monotonic()
        try:
            proc = self._exec(
                [*self.shell, self._shell_prefix + shlex.join(command)],
                stdin=json.dumps(nodes).encode(),
                timeout=timeout,
            )
        except subprocess.TimeoutExpired as exc:
            output = ((exc.stdout or b"") + (exc.stderr or b"")).decode(errors="replace")
            return EXIT_TIMEOUT, None, output
        report, output = parse_report(proc.stdout.decode(errors="replace"))
        output += proc.stderr.decode(errors="replace")
        return _exit_code(proc.returncode, started, timeout), report, output


# The worker owns the pipe. When it exits, even via SIGKILL, the script sees EOF and removes its container.
_REAPER_SCRIPT = r"""
cat >/dev/null
err=$(docker rm --force "$1" 2>&1 >/dev/null) && exit 0
case "$err" in
    *"No such container"*|*"already in progress"*) exit 0 ;;
esac
printf '%s\n' "$err" >&2
exit 1
"""


def _is_benign_rm_race(stderr: str) -> bool:
    lines = [line.strip() for line in stderr.splitlines() if line.strip()]
    return bool(lines) and all("No such container" in line or "already in progress" in line for line in lines)


def remove_run_containers(run_dir: Path) -> None:
    """Remove every sandbox container started for ``run_dir``."""
    listed = subprocess.run(
        ["docker", "ps", "-aq", "--filter", f"label={RUN_LABEL}={run_dir.resolve()}"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    )
    if containers := listed.stdout.split():
        removed = subprocess.run(
            ["docker", "rm", "--force", *containers],
            capture_output=True,
            text=True,
            timeout=_REAPER_STOP_TIMEOUT_SECONDS,
        )
        if removed.returncode != 0 and not _is_benign_rm_race(removed.stderr):
            raise subprocess.CalledProcessError(removed.returncode, removed.args, removed.stdout, removed.stderr)


def _test_files(test_nodes: list[str]) -> list[str]:
    test_files = set()
    if not test_nodes:
        raise TaskSetupError("No test nodes supplied")
    for node in test_nodes:
        filename, separator, test = node.partition("::")
        path = PurePosixPath(filename)
        if (
            not path.parts
            or path.is_absolute()
            or str(path) != filename
            or ".." in path.parts
            or filename.startswith("-")
            or any(char in node for char in "\0\r\n")
            or (separator and not test.strip())
        ):
            raise TaskSetupError(f"Invalid pytest node: {node!r}")
        test_files.add(filename)
    return sorted(test_files)


def _is_protected(path: str) -> bool:
    return PurePosixPath(path).name in _PROTECTED_NAMES or path.endswith(".pth")


def _exit_code(returncode: int, started: float, timeout: float) -> int:
    # GNU timeout can kill a process that ignored SIGTERM. An earlier SIGKILL may be an OOM.
    if returncode == _EXIT_SIGKILL and time.monotonic() - started >= timeout:
        return EXIT_TIMEOUT
    return returncode


def _format_cpus(cpus: float) -> str:
    return str(int(cpus)) if cpus.is_integer() else str(cpus)
