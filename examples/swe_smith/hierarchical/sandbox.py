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
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path, PurePosixPath
from typing import Any, NamedTuple, TypedDict

from ..pull_images import cached_image
from .config import normalize_memory_limit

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
_EXIT_TIMEOUT = 124
_EXIT_SIGKILL = 137
_PYTEST_REPORT = "ARBAS_PYTEST_REPORT "
_SEARCH_WORKSPACE = Path(__file__).with_name("search_workspace.py").read_text(encoding="utf-8")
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
            if self.image.removesuffix(":latest") == "swebench/swesmith.x86_64.sunpy_1776_sunpy.f8edfd5c":
                # The stock SunPy image uses an expired Astropy table and elevates its warning to an error.
                self._run_python(
                    "import sys\n"
                    "from pathlib import Path\n"
                    "from astropy.utils import iers\n"
                    "Path(iers.IERS_LEAP_SECOND_FILE).write_bytes(sys.stdin.buffer.read())",
                    self.root,
                    stdin=Path(__file__).with_name("Leap_Second.dat").read_bytes(),
                )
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
            return _EXIT_TIMEOUT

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
        self._tests = self._archive("HEAD~1", sorted(test_files), require_all=True)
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
        started = time.monotonic()
        try:
            proc = self._exec([*self.shell, self._shell_prefix + "set -o pipefail\n" + command], timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            output = ((exc.stdout or b"") + (exc.stderr or b"")).decode(errors="replace")
            return f"{output}\n[timed out after {timeout}s]", _EXIT_TIMEOUT
        except OSError as exc:
            return f"[failed to start: {exc}]", 1
        output = (proc.stdout + proc.stderr).decode(errors="replace")
        # GNU `timeout --kill-after` exits 137 (128+SIGKILL) when the child ignores SIGTERM,
        # whereas an immediate container OOM kill also exits 137 before `timeout` elapses.
        timed_out = proc.returncode == _EXIT_TIMEOUT or (
            proc.returncode == _EXIT_SIGKILL and time.monotonic() - started >= timeout
        )
        if timed_out:
            return f"{output}\n[timed out after {timeout}s]", _EXIT_TIMEOUT
        return output, proc.returncode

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

    def _workspace_file(self, path: str) -> tuple[str, str, bool]:
        if not path.strip() or "\x00" in path:
            raise ValueError(f"invalid path {path!r}")
        raw = self._run_python(
            "import json, sys\n"
            "from pathlib import Path\n"
            "target = Path(sys.argv[1]).resolve()\n"
            "print(json.dumps([str(Path.cwd()), str(target), target.is_file(), target.is_dir(), target.exists()]))",
            path,
        )
        root, resolved, is_file, is_dir, exists = json.loads(raw)
        target = PurePosixPath(resolved)
        if not target.is_relative_to(root):
            raise ValueError(f"path {path!r} escapes repository root")
        relative = target.relative_to(root)
        if ".git" in relative.parts or not relative.parts:
            raise ValueError(f"invalid repository file path {path!r}")
        if is_dir:
            raise ValueError(f"{relative} is a directory, not a file")
        if exists and not is_file:
            raise ValueError(f"{relative} is not a regular file")
        return resolved, relative.as_posix(), exists

    def find_files(self, pattern: str, path: str = ".", *, max_chars: int = 6000) -> tuple[str, int]:
        return self._search_workspace(path, pattern, None, max_chars)

    def search_code(
        self, query: str, path: str = ".", file_glob: str | None = None, *, max_chars: int = 6000
    ) -> tuple[str, int]:
        return self._search_workspace(path, file_glob, query, max_chars)

    def _search_workspace(self, path: str, pattern: str | None, query: str | None, max_chars: int) -> tuple[str, int]:
        if not path.strip() or "\x00" in path:
            return "Error: invalid repository path", 1
        payload = json.dumps({"pattern": pattern, "query": query, "max_chars": max_chars}).encode()
        try:
            proc = self._exec(self._python_command(_SEARCH_WORKSPACE, path), stdin=payload, timeout=30)
        except subprocess.TimeoutExpired:
            return "Error: search timed out", _EXIT_TIMEOUT
        except OSError as exc:
            return f"Error: {exc}"[:max_chars], 1
        if proc.returncode:
            detail = proc.stderr.decode(errors="replace").strip()
            return f"Error: {detail or f'search exited with status {proc.returncode}'}"[:max_chars], proc.returncode
        return proc.stdout.decode(errors="replace").strip(), 0

    def read_file(
        self, path: str, start_line: int = 1, end_line: int | None = None, *, max_chars: int = 6000
    ) -> tuple[str, int]:
        """Read a bounded, numbered range from a repository file."""
        try:
            target, relative, exists = self._workspace_file(path)
            if not exists:
                raise ValueError(f"file not found: {relative}")
            contents = self._run(["cat", "--", target], timeout=30).decode(errors="replace")
            return _numbered_window(contents, relative, start_line, end_line, max_chars), 0
        except subprocess.TimeoutExpired:
            return "Error: reading file timed out", _EXIT_TIMEOUT
        except (ValueError, RuntimeError, OSError) as exc:
            return f"Error: {exc}", 1

    def edit_file(self, path: str, old_str: str, new_str: str, *, max_chars: int = 6000) -> tuple[str, int]:
        """Replace one exact match in a source file, or create a file if old_str is empty."""
        try:
            target, relative, exists = self._workspace_file(path)
            if _is_protected(relative):
                raise ValueError(f"modifying protected test/build file {relative!r} is forbidden")
            if not exists and old_str:
                raise ValueError(f"file not found: {relative}")
            if exists and not old_str:
                raise ValueError(f"{relative} already exists; pass a non-empty old_str")

            content = ""
            if exists:
                content = self._run(["cat", "--", target], timeout=30).decode("utf-8")
                content = content.replace("\r\n", "\n").replace("\r", "\n")
            updated, line = _replace_unique(content, relative, old_str, new_str)
            program = (
                "import sys\n"
                "from pathlib import Path\n"
                "path = Path(sys.argv[1])\n"
                "updated = sys.stdin.buffer.read()\n"
                "if path.name.endswith('.py'):\n"
                "    try:\n"
                "        compile(updated.decode('utf-8'), str(path), 'exec')\n"
                "    except SyntaxError as exc:\n"
                "        raise SystemExit(f'SyntaxError at line {exc.lineno}: {exc.msg}') from None\n"
                "path.parent.mkdir(parents=True, exist_ok=True)\n"
                "path.write_bytes(updated)"
            )
            proc = self._exec(
                self._python_command(program, target),
                stdin=updated.encode("utf-8"),
                timeout=30,
            )
            if proc.returncode:
                detail = (proc.stderr or proc.stdout).decode(errors="replace").strip()
                return f"Error: {detail[-500:] or f'exit {proc.returncode}'}", proc.returncode
            header = f"Updated {relative} around line {line}:"
            if len(header) >= max_chars - 1:
                return header[:max_chars], 0
            snippet = _numbered_window(updated, relative, max(1, line - 10), line + 10, max_chars - len(header) - 1)
            return f"{header}\n{snippet}", 0
        except subprocess.TimeoutExpired:
            return "Error: editing file timed out", _EXIT_TIMEOUT
        except (ValueError, RuntimeError, OSError) as exc:
            return f"Error: {exc}", 1

    def snapshot_tree(self) -> tuple[str, list[str]]:
        """Snapshot the worktree without changing its baseline or primary index."""
        index = f"{self.git_dir}/arbas-step.idx"
        try:
            self._git("read-tree", "HEAD", baseline=True, index=index, timeout=60)
            self._git("add", "-A", "--", *_PATCH_PATHS, baseline=True, index=index, timeout=60)
            tree = self._git("write-tree", baseline=True, index=index, timeout=60).decode().strip()
        finally:
            self._run(["rm", "-f", "--", index], timeout=60)
        files = self._git("-c", "core.fileMode=false", "diff", "--name-status", "HEAD", tree, baseline=True, timeout=60)
        return tree, files.decode(errors="replace").splitlines()

    def diff_stat(self, before_tree: str, after_tree: str, *stat_options: str) -> str:
        return (
            self._git(
                "-c",
                "core.fileMode=false",
                "diff",
                "--stat",
                *stat_options,
                before_tree,
                after_tree,
                baseline=True,
                timeout=60,
            )
            .decode(errors="replace")
            .strip()
        )

    def diff_trees(self, before_tree: str, after_tree: str) -> tuple[str, str]:
        """Return ``(diff_stat, unified_diff)`` between two worktree snapshots."""
        if before_tree == after_tree:
            return "", ""
        stat = self.diff_stat(before_tree, after_tree)
        patch = self._git(
            "-c", "core.fileMode=false", "diff", before_tree, after_tree, baseline=True, timeout=60
        ).decode(errors="replace")
        return stat, patch

    def restore_tree(self, before: str, after: str) -> list[str]:
        index = f"{self.git_dir}/arbas-restore.idx"
        try:
            self._git("read-tree", after, baseline=True, index=index, timeout=60)
            self._git("read-tree", "--reset", "-u", before, baseline=True, index=index, timeout=60)
        finally:
            self._run(["rm", "-f", "--", index], timeout=60)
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
        return self._git("-c", "core.fileMode=false", "diff", "--binary", "HEAD", baseline=True, timeout=60).decode(
            errors="replace"
        )

    def _restore_harness(self) -> None:
        names = [arg for name in sorted(_PROTECTED_NAMES) for arg in ("-name", name, "-o")]
        self._run(
            [
                "find",
                self.root,
                "-path",
                f"{self.root}/.venv",
                "-prune",
                "-o",
                "(",
                "-type",
                "f",
                "-o",
                "-type",
                "l",
                ")",
                "(",
                *names,
                "-name",
                "*.pth",
                ")",
                "-exec",
                "rm",
                "-f",
                "{}",
                "+",
            ],
            timeout=60,
        )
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
        result = _grade(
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
    ) -> tuple[int, dict[str, Any] | None, str]:
        self._restore_harness()
        flags = self._xdist_flag()
        if collect_only and flags.startswith("-n"):
            flags = "-n0"
        # The grading suite selects explicit nodes. Snail's timing data is unused, and its
        # pytest_unconfigure passes a plugin name as the plugin object to Pluggy.
        command = [
            "exec", self.python, "-I", "-B", "-c", _PYTEST_RUNNER, self.root,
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
            return _EXIT_TIMEOUT, None, output
        stdout = proc.stdout.decode(errors="replace")
        output, separator, encoded = stdout.rpartition("\n" + _PYTEST_REPORT)
        report = None
        if separator:
            with suppress(json.JSONDecodeError):
                report = json.loads(encoded.partition("\n")[0])
        pytest_output = (output if report is not None else stdout) + proc.stderr.decode(errors="replace")
        # GNU `timeout --kill-after` exits 137 when pytest ignores SIGTERM; distinguish that from earlier OOM kills.
        rc = (
            _EXIT_TIMEOUT
            if proc.returncode == _EXIT_SIGKILL and time.monotonic() - started >= timeout
            else proc.returncode
        )
        return rc, report, pytest_output


# Passed via `python -I -B -c` because stock SWE-smith containers have no bind mounts or custom packages:
# imports installed `pytest` before adding `/testbed` to `sys.path` so agent edits cannot shadow `pytest`.
_PYTEST_RUNNER = (
    f"REPORT_PREFIX = {_PYTEST_REPORT!r}\n"
    + """import json
import shlex
import sys
import pytest

passed = {}
failed = set()
sys.path.insert(0, sys.argv.pop(1))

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

nodes = json.load(sys.stdin)
exit_code = None
try:
    exit_code = pytest.main([*sys.argv[1:], *nodes], plugins=[sys.modules[__name__]])
finally:
    report = {"passed": passed}
    if exit_code is None or exit_code == pytest.ExitCode.INTERNAL_ERROR:
        report.update(interrupted=True, failed=sorted(failed))
    print("\\n" + REPORT_PREFIX + json.dumps(report), flush=True)
raise SystemExit(exit_code)
"""
)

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


def truncate_excerpt(text: str, label: str, limit: int) -> str:
    if len(text) <= limit:
        return text
    marker = f"\n... [{label} truncated: original length {len(text)} chars] ...\n"
    budget = limit - len(marker)
    if budget <= 0:
        return text[:limit]
    head = budget // 2
    tail = budget - head
    return text[:head] + marker + text[-tail:]


def render_observation(returncode: int, output: str, obs_cap: int) -> str:
    """Format a command result, eliding overlong outputs to a head+tail window."""
    if len(output) <= obs_cap:
        return f"<returncode>{returncode}</returncode>\n<output>\n{output}</output>"
    half = obs_cap // 2
    return (
        f"<returncode>{returncode}</returncode>\n"
        "<warning>\nOutput truncated. Use read_file for a line range or narrow the bash command.\n</warning>\n"
        f"<output_head>\n{output[:half]}\n</output_head>\n"
        f"<elided_chars>\n{len(output) - obs_cap} characters elided\n</elided_chars>\n"
        f"<output_tail>\n{output[-half:]}\n</output_tail>"
    )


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


def _grade(
    report: dict[str, Any] | None,
    rc: int,
    fail_to_pass: list[str],
    pass_to_pass: list[str],
    timeout: int,
    f2p_only: bool,
    *,
    collection_regression: bool,
    patch_applied: bool = False,
) -> Evaluation:
    if rc == _EXIT_TIMEOUT:
        return Evaluation(False, f"EVAL TIMEOUT after {timeout}s", True, infrastructure_error=not patch_applied)
    if report is None:
        return Evaluation(False, f"pytest did not return test results (exit {rc})", False, True)
    if report.get("interrupted"):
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


def _is_protected(path: str) -> bool:
    return PurePosixPath(path).name in _PROTECTED_NAMES or path.endswith(".pth")


def _format_cpus(cpus: float) -> str:
    return str(int(cpus)) if cpus.is_integer() else str(cpus)


def _numbered_window(contents: str, path: str, start: int, end: int | None, max_chars: int) -> str:
    lines = contents.splitlines()
    total = len(lines)
    if not lines:
        return f"[{path}: empty file (0 lines)]"[:max_chars]
    if start > total:
        raise ValueError(f"start_line={start} exceeds file length ({total} lines) in {path}")
    target_end = min(end, total) if end is not None else total
    line_limit = 150
    window_end = min(target_end, start + line_limit - 1)

    numbered = []
    for line in range(start, window_end + 1):
        text = lines[line - 1]
        if len(text) > 500:
            text = f"{text[:500]} ... [+{len(text) - 500} chars]"
        numbered.append(f"{line:4d} | {text}")

    while numbered:
        last = start + len(numbered) - 1
        parts = [f"[{path}: lines {start}-{last} of {total}]", *numbered]
        if last < target_end:
            reason = f"output limit {max_chars} chars" if last < window_end else f"max {line_limit} lines per read"
            parts.append(
                f"[Stopped at line {last} of {total} ({reason}); "
                f"call read_file with start_line={last + 1}, end_line={min(target_end, last + line_limit)} to continue]"
            )
        output = "\n".join(parts)
        if len(output) <= max_chars:
            return output
        numbered.pop()
    return f"[Stopped before line {start}. Continue at line {start} with Bash to read this long line.]"[:max_chars]


def _replace_unique(content: str, path: str, old_str: str, new_str: str) -> tuple[str, int]:
    if not old_str:
        return new_str, 1
    matches = content.count(old_str)
    if matches == 0:
        raise ValueError(f"old_str not found in {path}; read the target lines and match exact indentation")
    if matches > 1:
        raise ValueError(f"old_str matched {matches} locations in {path}; include surrounding lines")
    line = content.count("\n", 0, content.index(old_str)) + 1
    return content.replace(old_str, new_str, 1), line
