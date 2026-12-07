# Copyright (c) Microsoft. All rights reserved.

from __future__ import annotations

import json
import subprocess
import sys
from contextlib import nullcontext
from unittest.mock import Mock

import pytest

from examples.swe_smith import pull_images


class _FakeDocker:
    def __init__(self, existing: set[str] | None = None, *, pull_error: str | None = None) -> None:
        self.existing = set(existing or set())
        self.pull_error = pull_error
        self.calls: list[list[str]] = []
        self.envs: list[dict[str, str] | None] = []

    def __call__(self, argv: list[str], **kwargs) -> subprocess.CompletedProcess[str]:
        self.calls.append(argv)
        self.envs.append(kwargs.get("env"))
        if argv[:3] == ["docker", "image", "inspect"]:
            rc = 0 if argv[3] in self.existing else 1
            return subprocess.CompletedProcess(argv, rc, "", "")
        if argv[:2] == ["docker", "pull"]:
            if self.pull_error is not None:
                return subprocess.CompletedProcess(argv, 1, "", self.pull_error)
            self.existing.add(argv[2])
            return subprocess.CompletedProcess(argv, 0, "", "")
        raise AssertionError(f"Unexpected command: {argv}")


def _mock_docker(monkeypatch, execute):
    def popen(argv, **kwargs):
        completed = execute(argv, **kwargs)
        process = Mock()
        process.returncode = completed.returncode
        process.poll.return_value = completed.returncode
        process.communicate.return_value = (completed.stdout, completed.stderr)
        return nullcontext(process)

    monkeypatch.setattr(pull_images.subprocess, "run", execute)
    monkeypatch.setattr(pull_images.subprocess, "Popen", popen)


def test_image_limit_selects_the_same_distinct_instances_as_training() -> None:
    rows = [
        {"instance_id": "a", "image_name": "image-a"},
        {"instance_id": "a", "image_name": "duplicate"},
        {"instance_id": "b", "image_name": "image-b"},
    ]
    assert pull_images.distinct_images(rows, 2) == ["image-a", "image-b"]
    with pytest.raises(ValueError, match="Need 3 distinct"):
        pull_images.distinct_images(rows, 3)


@pytest.mark.parametrize(
    ("trainer", "expected"),
    [
        ("val_before_train: false", ["repo/a"]),
        ("val_before_train: false\n  test_freq: 1", ["repo/a", "repo/val"]),
        ("test_freq: -1", ["repo/a", "repo/val"]),
    ],
)
def test_list_images_from_experiment(tmp_path, monkeypatch, capsys, trainer, expected) -> None:
    data_dir = tmp_path / "data"
    data_dir.mkdir()
    (data_dir / "train.jsonl").write_text(
        "\n".join(
            json.dumps(row)
            for row in [
                {"instance_id": "a", "image_name": "repo/a"},
                {"instance_id": "b", "image_name": "repo/b"},
            ]
        )
    )
    (tmp_path / "val.jsonl").write_text(json.dumps({"instance_id": "v", "image_name": "repo/val"}))
    config = tmp_path / "training.yaml"
    config.write_text(
        "data:\n"
        "  train_files: data/train.jsonl\n"
        "  val_files: val.jsonl\n"
        "  max_train_instances: 1\n"
        f"trainer:\n  {trainer}\n"
    )
    override_dir = tmp_path / "profiles"
    override_dir.mkdir()
    override = override_dir / "smoke.yaml"
    override.write_text("base: ../training.yaml\ndata:\n  max_train_instances: 1\n")
    monkeypatch.setattr(sys, "argv", ["pull_images.py", "--config", str(override), "--list"])
    pull_images.main()
    assert json.loads(capsys.readouterr().out) == expected


def test_docker_calls_scrub_api_keys(monkeypatch) -> None:
    fake = _FakeDocker()
    _mock_docker(monkeypatch, fake)
    monkeypatch.setenv("OPENROUTER_API_KEY", "or-secret")
    monkeypatch.setenv("POLZA_API_KEY", "polza-secret")
    monkeypatch.setenv("CUSTOM_API_KEY", "custom-secret")
    monkeypatch.setenv("AGL_KEY", "agl-secret")
    monkeypatch.setenv("DOCKER_HOST", "unix:///tmp/custom.sock")

    assert pull_images.prepare_one("repo/image", pull_missing=True) == pull_images.ImageResult("repo/image", "pulled")
    assert len(fake.envs) == 2
    for env in fake.envs:
        assert env is not None
        assert env["DOCKER_HOST"] == "unix:///tmp/custom.sock"
        assert "OPENROUTER_API_KEY" not in env
        assert "POLZA_API_KEY" not in env
        assert "CUSTOM_API_KEY" not in env
        assert "AGL_KEY" not in env


def test_image_exists_uses_docker_image_inspect(monkeypatch) -> None:
    fake = _FakeDocker({"repo/present"})
    _mock_docker(monkeypatch, fake)

    assert pull_images.image_exists("repo/present") is True
    assert pull_images.image_exists("repo/missing") is False
    assert fake.calls == [
        ["docker", "image", "inspect", "repo/present"],
        ["docker", "image", "inspect", "repo/missing"],
    ]


def test_prepare_one_skips_pull_when_base_image_already_exists(monkeypatch) -> None:
    fake = _FakeDocker({"repo/image"})
    _mock_docker(monkeypatch, fake)

    result = pull_images.prepare_one("repo/image", pull_missing=True)

    assert result == pull_images.ImageResult("repo/image", "exists")
    assert fake.calls == [["docker", "image", "inspect", "repo/image"]]


def test_prepare_one_pulls_missing_base_image_when_allowed(monkeypatch) -> None:
    fake = _FakeDocker()
    _mock_docker(monkeypatch, fake)

    result = pull_images.prepare_one("repo/image", pull_missing=True)

    assert result == pull_images.ImageResult("repo/image", "pulled")
    assert fake.calls == [
        ["docker", "image", "inspect", "repo/image"],
        ["docker", "pull", "repo/image"],
    ]


def test_prepare_one_can_require_preloaded_base_image(monkeypatch) -> None:
    fake = _FakeDocker()
    _mock_docker(monkeypatch, fake)

    result = pull_images.prepare_one("repo/image", pull_missing=False)

    assert result.status == "failed"
    assert "image is not loaded" in (result.error or "")
    assert fake.calls == [["docker", "image", "inspect", "repo/image"]]


def test_prepare_one_reports_docker_pull_error(monkeypatch) -> None:
    fake = _FakeDocker(pull_error="pull access denied")
    _mock_docker(monkeypatch, fake)

    result = pull_images.prepare_one("repo/image", pull_missing=True)

    assert result == pull_images.ImageResult("repo/image", "failed", "pull access denied")


def test_prepare_images_and_main_pull_unique_images_and_fail_on_error(monkeypatch, capsys) -> None:
    fake = _FakeDocker({"repo/a"})
    _mock_docker(monkeypatch, fake)

    pull_images.prepare_images(["repo/a", "repo/b", "repo/a"])
    out = capsys.readouterr().out
    assert "EXISTS  repo/a" in out
    assert "PULLED  repo/b" in out
    assert "Prepared 2 SWE-smith images." in out
    assert [c for c in fake.calls if c[1] == "pull"] == [["docker", "pull", "repo/b"]]

    _mock_docker(monkeypatch, _FakeDocker(pull_error=""))
    monkeypatch.setattr(sys, "argv", ["pull_images.py", "--image", "repo/missing"])
    with pytest.raises(SystemExit, match="Failed to prepare SWE-smith images: repo/missing"):
        pull_images.main()


def test_cached_image_pulls_distinct_images_in_parallel(tmp_path, monkeypatch) -> None:
    import threading

    images: set[str] = set()
    lock = threading.Lock()
    pull_barrier = threading.Barrier(2, timeout=2.0)

    def docker(argv, **_):
        match argv[1:]:
            case ["info", "--format", "{{.DockerRootDir}}"]:
                return b"/docker-root"
            case ["image", "inspect", "--format", "{{.Size}}", _]:
                return b"100"
            case ["image", "inspect", name]:
                with lock:
                    return subprocess.CompletedProcess(argv, int(name not in images))
            case ["pull", name]:
                pull_barrier.wait()
                with lock:
                    images.add(name)
                return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")
            case ["ps", "-aq", "--filter", _]:
                return b""
        pytest.fail(f"Unexpected Docker command: {argv}")

    _mock_docker(monkeypatch, docker)
    monkeypatch.setattr(pull_images.subprocess, "check_output", docker)
    monkeypatch.setenv("SLURM_CACHE_DIR", str(tmp_path))

    errors: list[BaseException] = []

    def worker(name: str) -> None:
        try:
            with pull_images.cached_image(name, 1000):
                pass
        except BaseException as exc:
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(img,)) for img in ("repo/a", "repo/b")]
    for t in threads:
        t.start()
    for t in threads:
        t.join(timeout=5)
    assert errors == []
    assert images == {"repo/a", "repo/b"}


def test_cached_image_use_lock_prevents_eviction_while_lru_evicts_unused(tmp_path, monkeypatch) -> None:
    import json
    import threading
    import time

    images: set[str] = {"repo/old", "repo/active"}
    removed: list[str] = []

    def docker(argv, **_):
        match argv[1:]:
            case ["info", "--format", "{{.DockerRootDir}}"]:
                return b"/docker-root"
            case ["image", "inspect", "--format", "{{.Size}}", _]:
                return b"60"
            case ["image", "inspect", name]:
                return subprocess.CompletedProcess(argv, int(name not in images))
            case ["pull", name]:
                images.add(name)
                return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")
            case ["ps", "-aq", "--filter", _]:
                return b""
            case ["image", "rm", name]:
                images.discard(name)
                removed.append(name)
                return subprocess.CompletedProcess(argv, 0)
        pytest.fail(f"Unexpected Docker command: {argv}")

    _mock_docker(monkeypatch, docker)
    monkeypatch.setattr(pull_images.subprocess, "check_output", docker)
    monkeypatch.setenv("SLURM_CACHE_DIR", str(tmp_path))

    with pull_images.cached_image("repo/active", 120):
        pass
    time.sleep(0.01)
    with pull_images.cached_image("repo/old", 120):
        pass
    (index,) = tmp_path.glob("arbas-images-*/index.json")
    entries = json.loads(index.read_text())
    entries["repo/active"][1] = 1.0
    entries["repo/old"][1] = 2.0
    index.write_text(json.dumps(entries))

    pinned = threading.Event()
    release = threading.Event()
    errors: list[BaseException] = []

    def hold_active() -> None:
        try:
            with pull_images.cached_image("repo/active", 120):
                pinned.set()
                assert release.wait(timeout=5)
        except BaseException as exc:
            errors.append(exc)

    holder = threading.Thread(target=hold_active)
    holder.start()
    try:
        assert pinned.wait(timeout=5)
        with pull_images.cached_image("repo/new", 120):
            assert "repo/active" in images
            assert "repo/new" in images
    finally:
        release.set()
        holder.join(timeout=5)
    assert errors == []
    assert removed == ["repo/old"]
    assert images == {"repo/active", "repo/new"}


def test_prefetch_images_skips_cleanly_when_active_images_fill_cache(tmp_path, monkeypatch) -> None:
    import json

    images: set[str] = {"repo/active1", "repo/active2"}
    removed: list[str] = []

    def docker(argv, **_):
        match argv[1:]:
            case ["info", "--format", "{{.DockerRootDir}}"]:
                return b"/docker-root"
            case ["image", "inspect", "--format", "{{.Size}}", _]:
                return b"60"
            case ["image", "inspect", name]:
                return subprocess.CompletedProcess(argv, int(name not in images))
            case ["pull", name]:
                images.add(name)
                return subprocess.CompletedProcess(argv, 0, stdout=b"", stderr=b"")
            case ["ps", "-aq", "--filter", expr]:
                _, _, name = expr.partition("=")
                return b"cid-1\n" if name in {"repo/active1", "repo/active2"} else b""
            case ["image", "rm", name]:
                images.discard(name)
                removed.append(name)
                return subprocess.CompletedProcess(argv, 0)
        pytest.fail(f"Unexpected Docker command: {argv}")

    _mock_docker(monkeypatch, docker)
    monkeypatch.setattr(pull_images.subprocess, "check_output", docker)
    monkeypatch.setenv("SLURM_CACHE_DIR", str(tmp_path))

    with pull_images.cached_images(["repo/active1", "repo/active2"], 120):
        pass

    results = pull_images.prefetch_images(["repo/next"], cache_bytes=120)
    assert len(results) == 1
    assert results[0].image == "repo/next"
    assert results[0].status == "skipped"
    assert removed == ["repo/next"]
    assert images == {"repo/active1", "repo/active2"}
    (index,) = tmp_path.glob("arbas-images-*/index.json")
    assert set(json.loads(index.read_text())) == {"repo/active1", "repo/active2"}


@pytest.mark.parametrize("cancelled", [False, True])
def test_timed_out_or_cancelled_pull_stops_child_and_releases_image_lock(tmp_path, monkeypatch, cancelled):
    import fcntl
    import os
    import threading

    marker = tmp_path / "pid"
    docker = tmp_path / "docker"
    docker.write_text(
        '#!/bin/sh\nif [ "$1" = image ]; then exit 1; fi\nprintf "%s" "$$" > "$ARBAS_TEST_PULL_PID"\nexec sleep 60\n'
    )
    docker.chmod(0o700)
    monkeypatch.setenv("PATH", f"{tmp_path}:{os.environ['PATH']}")
    monkeypatch.setenv("ARBAS_TEST_PULL_PID", str(marker))
    cancel = threading.Event() if cancelled else None
    monkeypatch.setattr(pull_images, "_PULL_TIMEOUT_S", 5 if cancelled else 0.4)
    setter = threading.Timer(0.3, cancel.set) if cancel is not None else nullcontext()
    if cancel is not None:
        setter.start()
    try:
        result, handle = pull_images._prepare_cached_one(
            "repo/slow",
            tmp_path,
            120,
            pull_images._docker_env(),
            required=(),
            hold_pin=True,
            best_effort=True,
            cancel=cancel,
        )
    finally:
        if cancel is not None:
            setter.join(timeout=1)
    assert handle is None
    assert result.status == ("skipped" if cancelled else "failed")
    assert ("cancelled" if cancelled else "timed out") in result.error
    with pytest.raises(ProcessLookupError):
        os.kill(int(marker.read_text()), 0)
    lock, _ = pull_images._image_lock_paths(tmp_path, "repo/slow")
    with lock.open("a+") as file:
        fcntl.flock(file, fcntl.LOCK_EX | fcntl.LOCK_NB)
