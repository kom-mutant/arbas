from __future__ import annotations

import fcntl
import os
import socket
import subprocess
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def _stop_process(process: subprocess.Popen[str] | subprocess.Popen[bytes] | None, *, timeout: float = 5.0) -> None:
    if process is None or process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


@contextmanager
def _lock_run_dir(path: Path) -> Iterator[None]:
    run_dir = path.expanduser().resolve()
    run_dir.mkdir(parents=True, exist_ok=True)
    with (run_dir / ".run.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another training process owns {run_dir}") from None
        yield


def _scratch_dir() -> Path:
    return Path(
        os.environ.get("AGL_TMPDIR") or os.environ.get("SLURM_JOB_SCRATCH") or os.environ.get("TMPDIR") or "/tmp"
    ).expanduser()


def _allocate_ephemeral_port(bind_host: str) -> int:
    family = socket.AF_INET6 if ":" in bind_host else socket.AF_INET
    with socket.socket(family) as listener:
        listener.bind((bind_host, 0))
        return int(listener.getsockname()[1])
