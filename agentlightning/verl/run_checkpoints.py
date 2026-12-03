"""Publish and recover complete local trainer checkpoints."""

from __future__ import annotations

import json
import os
import shutil
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

STATE_FILE = "run_state.json"


def _sync(path: Path) -> None:
    fd = os.open(path, os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def read_checkpoint_state(folder: Path) -> dict[str, Any]:
    state = json.loads((folder / STATE_FILE).read_text())
    if folder.name != f"global_step_{state['step']}":
        raise ValueError("Checkpoint step does not match its directory")
    files = state["files"]
    world_size = json.loads((folder / "actor/fsdp_config.json").read_text())["world_size"]
    if not isinstance(world_size, int) or world_size < 1:
        raise ValueError("Invalid FSDP world size in checkpoint")
    expected = {"data.pt", "actor/fsdp_config.json"} | {
        f"actor/{kind}_world_size_{world_size}_rank_{rank}.pt"
        for kind in ("model", "optim", "extra_state")
        for rank in range(world_size)
    }
    if missing := expected - files.keys():
        raise ValueError(f"Checkpoint is missing {', '.join(sorted(missing))}")
    for name, size in files.items():
        if size <= 0 or (folder / name).stat().st_size != size:
            raise ValueError(f"Checkpoint file size changed: {name}")
    return state


def complete_checkpoints(root: Path) -> list[Path]:
    complete: list[tuple[int, Path]] = []
    for folder in root.glob("global_step_*"):
        try:
            step = read_checkpoint_state(folder)["step"]
        except (OSError, ValueError, KeyError, TypeError):
            continue
        complete.append((step, folder))
    return [folder for _, folder in sorted(complete, reverse=True)]


def discard_unpublished_checkpoints(root: Path) -> None:
    """Remove staging directories left behind by a killed trainer. Caller owns the run lock."""
    for folder in root.glob(".checkpoint-*"):
        if folder.is_dir() and not folder.is_symlink():
            shutil.rmtree(folder)


def publish_checkpoint(
    root: Path,
    step: int,
    epoch: int,
    write_trainer: Callable[[Path], None],
    oracle_file: Path | None,
    *,
    keep: int = 2,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    previous = complete_checkpoints(root)
    if previous:
        expected_bytes = sum(read_checkpoint_state(previous[0])["files"].values())
        if shutil.disk_usage(root).free < expected_bytes:
            raise OSError(f"Insufficient disk space for another full checkpoint in {root}")
    destination = root / f"global_step_{step}"
    with TemporaryDirectory(prefix=".checkpoint-", dir=root) as staging:
        staging_root = Path(staging)
        write_trainer(staging_root)
        checkpoint = staging_root / destination.name
        if oracle_file is not None and oracle_file.is_file():
            shutil.copyfile(oracle_file, checkpoint / "linucb.pkl")
        files = {
            str(path.relative_to(checkpoint)): path.stat().st_size
            for path in checkpoint.rglob("*")
            if path.is_file() and path.stat().st_size
        }
        (checkpoint / STATE_FILE).write_text(json.dumps({"step": step, "epoch": epoch, "files": files}))
        read_checkpoint_state(checkpoint)
        for folder, _, names in os.walk(checkpoint, topdown=False):
            for name in names:
                _sync(Path(folder) / name)
            _sync(Path(folder))
        checkpoint.rename(destination)
        _sync(root)

        tracker = staging_root / "latest_checkpointed_iteration.txt"
        tracker.write_text(str(step))
        _sync(tracker)
        tracker.replace(root / tracker.name)
        _sync(root)

    for older in complete_checkpoints(root)[keep:]:
        shutil.rmtree(older)
    return destination


def restore_oracle(checkpoint: Path | None, oracle_file: Path) -> None:
    snapshot = checkpoint / "linucb.pkl" if checkpoint is not None else None
    if snapshot is None or not snapshot.is_file():
        oracle_file.unlink(missing_ok=True)
        return
    oracle_file.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".restore-", dir=oracle_file.parent) as temporary:
        copy = Path(temporary) / oracle_file.name
        shutil.copyfile(snapshot, copy)
        _sync(copy)
        copy.replace(oracle_file)
        _sync(oracle_file.parent)


def prune_rollout_traces(root: Path, limit_bytes: int) -> None:
    """Keep recent completed episodes and leave directories still being written alone."""
    if limit_bytes <= 0:
        return
    completed = []
    for folder in root.glob("agl-rollout-*"):
        if not folder.is_dir() or folder.is_symlink():
            continue
        files = [path for path in folder.iterdir() if path.is_file()]
        if any(path.name.endswith((".json", ".json.gz")) for path in files):
            completed.append((folder.stat().st_mtime_ns, folder, sum(path.stat().st_size for path in files)))
    total = sum(size for _, _, size in completed)
    for _, folder, size in sorted(completed):
        if total <= limit_bytes:
            break
        shutil.rmtree(folder)
        total -= size
