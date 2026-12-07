"""Pull the SWE-smith repository images that rollout sandboxes start from."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import threading
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import Future, ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir
from typing import IO, Any

from agentlightning.hooks import RolloutHooks

from .experiment import distinct_images, experiment_images, load_dataset, load_experiment_config

EXAMPLE_DIR = Path(__file__).resolve().parent
_PULL_TIMEOUT_S = 1200


def prepare_images(
    images: Sequence[str], *, pull_missing: bool = True, max_workers: int = 4, cache_bytes: int = 0
) -> None:
    unique = list(dict.fromkeys(str(image) for image in images))
    if not unique:
        return
    print("Preparing images for the current experiment", flush=True)
    if cache_bytes:
        cache = _cache_dir(_docker_env())
        with ThreadPoolExecutor(max_workers=min(max_workers, len(unique))) as pool:
            futures = [
                pool.submit(
                    _prepare_cached_one,
                    image,
                    cache,
                    cache_bytes,
                    _docker_env(),
                    required=(),
                    hold_pin=False,
                    best_effort=False,
                )
                for image in unique
            ]
            for future in futures:
                future.result()
        return
    with ThreadPoolExecutor(max_workers=max_workers) as pool:
        results = list(pool.map(lambda image: prepare_one(image, pull_missing=pull_missing), unique))
    for result in results:
        print(f"  {result.status.upper():7} {result.image}" + (f": {result.error}" if result.error else ""))
    failed = [result.image for result in results if result.status == "failed"]
    if failed:
        raise SystemExit(f"Failed to prepare SWE-smith images: {', '.join(failed)}")
    print(f"Prepared {len(unique)} SWE-smith images.", flush=True)


@dataclass(frozen=True)
class ImageResult:
    image: str
    status: str
    error: str | None = None


def _docker_env() -> dict[str, str]:
    env = {key: value for key, value in os.environ.items() if key != "AGL_KEY" and not key.endswith("_API_KEY")}
    env.setdefault("GOMAXPROCS", "2")
    return env


def image_exists(image: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True, env=_docker_env()).returncode == 0


def prepare_one(image: str, *, pull_missing: bool, cancel: threading.Event | None = None) -> ImageResult:
    if cancel is not None and cancel.is_set():
        return ImageResult(image, "skipped", "prefetch cancelled")
    if image_exists(image):
        return ImageResult(image, "exists")
    if not pull_missing:
        return ImageResult(image, "failed", "image is not loaded in the active Docker daemon; pass --pull-missing")
    started = time.monotonic()
    print(f"Pulling {image}", flush=True)
    command = ["docker", "pull", image]
    error = None
    status = "failed"
    try:
        with subprocess.Popen(
            command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, env=_docker_env()
        ) as pull:
            try:
                while True:
                    remaining = _PULL_TIMEOUT_S - (time.monotonic() - started)
                    if remaining <= 0:
                        error = f"pull timed out after {_PULL_TIMEOUT_S}s"
                        break
                    if cancel is not None and cancel.is_set():
                        status, error = "skipped", "prefetch cancelled"
                        break
                    try:
                        stdout, stderr = pull.communicate(
                            timeout=min(remaining, 1) if cancel is not None else remaining
                        )
                    except subprocess.TimeoutExpired:
                        continue
                    if pull.returncode:
                        error = (stderr or stdout).strip()[-2000:] or f"docker pull exited with {pull.returncode}"
                    else:
                        status = "pulled"
                    break
            finally:
                if pull.poll() is None:
                    pull.kill()
                    pull.communicate()
    except (OSError, KeyboardInterrupt) as exc:
        error = str(exc) or type(exc).__name__
        if isinstance(exc, KeyboardInterrupt):
            print(f"Pull cancelled {image} ({time.monotonic() - started:.1f}s)", flush=True)
            raise
    print(f"Pull {status} {image} ({time.monotonic() - started:.1f}s)" + (f": {error}" if error else ""), flush=True)
    return ImageResult(image, status, error)


def _cache_dir(env: dict[str, str]) -> Path:
    data_root = subprocess.check_output(
        ["docker", "info", "--format", "{{.DockerRootDir}}"], env=env, timeout=20
    ).strip()
    root_key = hashlib.sha256(data_root + env.get("DOCKER_HOST", "").encode()).hexdigest()[:16]
    base = os.environ.get("SLURM_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME") or gettempdir()
    cache = Path(base) / f"arbas-images-{os.getuid()}-{root_key}"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    (cache / "locks").mkdir(mode=0o700, parents=True, exist_ok=True)
    return cache


def _image_lock_paths(cache: Path, image: str) -> tuple[Path, Path]:
    key = hashlib.sha256(image.encode()).hexdigest()[:16]
    locks_dir = cache / "locks"
    locks_dir.mkdir(mode=0o700, parents=True, exist_ok=True)
    return locks_dir / f"{key}.pull.lock", locks_dir / f"{key}.use.lock"


def _try_eviction_locks(cache: Path, candidate: str, stack: ExitStack) -> bool:
    pull_path, use_path = _image_lock_paths(cache, candidate)
    try:
        pull_lock = stack.enter_context(pull_path.open("a+"))
        fcntl.flock(pull_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        use_lock = stack.enter_context(use_path.open("a+"))
        fcntl.flock(use_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return False
    return True


def _prepare_cached_one(
    image: str,
    cache: Path,
    limit: int,
    env: dict[str, str],
    *,
    required: set[str] | tuple[()],
    hold_pin: bool,
    best_effort: bool,
    cancel: threading.Event | None = None,
) -> tuple[ImageResult, IO[str] | None]:
    pull_path, use_path = _image_lock_paths(cache, image)
    index = cache / "index.json"
    meta_lock_path = cache / "meta.lock"
    use_handle: IO[str] | None = None

    with pull_path.open("a+") as pull_lock:
        if cancel is None:
            fcntl.flock(pull_lock, fcntl.LOCK_EX)
        else:
            while not cancel.is_set():
                try:
                    fcntl.flock(pull_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                    break
                except BlockingIOError:
                    cancel.wait(0.2)
        result = prepare_one(image, pull_missing=True, cancel=cancel)
        if result.status in {"failed", "skipped"}:
            if best_effort:
                return result, None
            raise RuntimeError(f"Cannot prepare {image}: {result.error}")

        # Acquire the shared use lock before releasing pull.lock or meta.lock so eviction cannot race startup.
        if hold_pin:
            use_handle = use_path.open("a+")
            fcntl.flock(use_handle, fcntl.LOCK_SH)

        try:
            with meta_lock_path.open("a+") as meta_lock:
                fcntl.flock(meta_lock, fcntl.LOCK_EX)
                entries: dict[str, list[int | float]] = json.loads(index.read_text()) if index.is_file() else {}
                if image not in entries or result.status == "pulled":
                    size = int(
                        subprocess.check_output(
                            ["docker", "image", "inspect", "--format", "{{.Size}}", image], env=env, timeout=20
                        )
                    )
                else:
                    size = int(entries[image][0])
                entries[image] = [size, time.time()]
                total = sum(entry[0] for entry in entries.values())
                for candidate in sorted(entries, key=lambda name: entries[name][1]):
                    if total <= limit:
                        break
                    if candidate == image or candidate in required:
                        continue
                    if not image_exists(candidate):
                        total -= entries.pop(candidate)[0]
                        continue
                    with ExitStack() as cand_stack:
                        if not _try_eviction_locks(cache, candidate, cand_stack):
                            continue
                        active = subprocess.check_output(
                            ["docker", "ps", "-aq", "--filter", f"ancestor={candidate}"], env=env, timeout=20
                        )
                        if not active:
                            removed = subprocess.run(
                                ["docker", "image", "rm", candidate], env=env, capture_output=True, timeout=60
                            )
                            if removed.returncode == 0 or not image_exists(candidate):
                                total -= entries.pop(candidate)[0]

                rolled_back = False
                if total > limit and result.status == "pulled":
                    removed = subprocess.run(["docker", "image", "rm", image], env=env, capture_output=True, timeout=60)
                    if removed.returncode == 0:
                        entries.pop(image, None)
                        rolled_back = True

                temporary = cache / f"index.{os.getpid()}.{threading.get_ident()}.tmp"
                temporary.write_text(json.dumps(entries))
                temporary.replace(index)

                if rolled_back or total > limit:
                    reason = f"Docker cache exceeds {limit / 1024**3:.1f} GiB; cannot prepare {image}"
                    if best_effort:
                        if use_handle is not None:
                            use_handle.close()
                            use_handle = None
                        return ImageResult(image, "skipped", reason), None
                    raise RuntimeError(reason)
            return result, use_handle
        except BaseException:
            if use_handle is not None:
                use_handle.close()
            raise


def prefetch_images(
    images: Sequence[str], *, cache_bytes: int = 0, max_workers: int = 2, cancel: threading.Event | None = None
) -> list[ImageResult]:
    """Best-effort parallel background prefetch that never fails or evicts active images."""
    unique = list(dict.fromkeys(str(image) for image in images if image))
    if not unique:
        return []
    workers = max(1, min(max_workers, len(unique)))
    if not cache_bytes:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            return list(pool.map(lambda image: prepare_one(image, pull_missing=True, cancel=cancel), unique))
    env = _docker_env()
    cache = _cache_dir(env)
    required = set(unique)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        results = list(
            pool.map(
                lambda image: _prepare_cached_one(
                    image,
                    cache,
                    cache_bytes,
                    env,
                    required=required,
                    hold_pin=False,
                    best_effort=True,
                    cancel=cancel,
                )[0],
                unique,
            )
        )
    return results


def _batch_images(batch: dict[str, Any] | None) -> list[str]:
    if not batch:
        return []
    raw = batch.get("image_name")
    if raw is None:
        return []
    return list(dict.fromkeys(str(image) for image in raw if image))


class ImagePrefetchHook(RolloutHooks):
    """Background per-step Docker image prefetcher for SWE-smith rollouts."""

    def __init__(self, *, cache_gib: int | None = None, current_workers: int = 4, next_workers: int = 1) -> None:
        resolved_gib = int(os.environ.get("ARBAS_IMAGE_CACHE_GIB") or 0) if cache_gib is None else cache_gib
        self.cache_bytes = max(0, resolved_gib) * 1024**3
        self.current_workers = max(1, current_workers)
        self.next_workers = max(1, next_workers)
        self._lock = threading.Lock()
        self._generation = 0
        self._closed = threading.Event()
        self._coordinator = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arbas-image-prefetch")
        self._active_future: Future[tuple[list[ImageResult], list[ImageResult]]] | None = None

    def on_step_batches(
        self,
        current_batch: dict[str, Any],
        next_batch: dict[str, Any] | None = None,
    ) -> None:
        current_images = _batch_images(current_batch)
        current_set = set(current_images)
        next_images = [image for image in _batch_images(next_batch) if image not in current_set]
        if not current_images and not next_images:
            return
        with self._lock:
            if self._closed.is_set():
                return
            self._generation += 1
            generation = self._generation
            if self._active_future is not None:
                self._active_future.cancel()
            self._active_future = self._coordinator.submit(self._prefetch_step, generation, current_images, next_images)

    def _prefetch_step(
        self, generation: int, current_images: list[str], next_images: list[str]
    ) -> tuple[list[ImageResult], list[ImageResult]]:
        current_results: list[ImageResult] = []
        next_results: list[ImageResult] = []
        if current_images and self._is_current(generation):
            current_results = prefetch_images(
                current_images, cache_bytes=self.cache_bytes, max_workers=self.current_workers, cancel=self._closed
            )
        if next_images and self._is_current(generation):
            next_results = prefetch_images(
                next_images, cache_bytes=self.cache_bytes, max_workers=self.next_workers, cancel=self._closed
            )
        return current_results, next_results

    def _is_current(self, generation: int) -> bool:
        with self._lock:
            return not self._closed.is_set() and generation == self._generation

    def wait_idle(self, timeout: float | None = None) -> tuple[list[ImageResult], list[ImageResult]] | None:
        with self._lock:
            future = self._active_future
        if future is None:
            return None
        return future.result(timeout=timeout)

    def on_shutdown(self) -> None:
        with self._lock:
            self._closed.set()
            self._generation += 1
            if self._active_future is not None:
                self._active_future.cancel()
        self._coordinator.shutdown(wait=False, cancel_futures=True)


@contextmanager
def cached_image(image: str, limit: int) -> Iterator[None]:
    """Lock image preparation through container startup and evict only unused LRU images."""
    if not limit:
        yield
        return
    with cached_images((image,), limit):
        yield


@contextmanager
def cached_images(images: Sequence[str], limit: int, *, max_workers: int = 4) -> Iterator[None]:
    """Keep a batch of images available in the daemon until both prediction and grading finish."""
    if not limit:
        prepare_images(images, max_workers=max_workers)
        yield
        return

    required_list = list(dict.fromkeys(images))
    if not required_list:
        yield
        return
    required = set(required_list)
    env = _docker_env()
    cache = _cache_dir(env)
    use_handles: list[IO[str]] = []
    try:
        if len(required_list) == 1:
            _, handle = _prepare_cached_one(
                required_list[0],
                cache,
                limit,
                env,
                required=required,
                hold_pin=True,
                best_effort=False,
            )
            if handle is not None:
                use_handles.append(handle)
        else:
            errors: list[BaseException] = []
            workers = max(1, min(max_workers, len(required_list)))
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futures = [
                    pool.submit(
                        _prepare_cached_one,
                        image,
                        cache,
                        limit,
                        env,
                        required=required,
                        hold_pin=True,
                        best_effort=False,
                    )
                    for image in required_list
                ]
                for future in futures:
                    try:
                        _, handle = future.result()
                        if handle is not None:
                            use_handles.append(handle)
                    except BaseException as exc:
                        errors.append(exc)
            if errors:
                raise errors[0]
        yield
    finally:
        for handle in use_handles:
            handle.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Pull SWE-smith per-repo Docker images")
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument("--dataset", type=Path, action="append", help="SWE-smith JSONL path (repeatable).")
    selection.add_argument("--image", action="append", help="Pull an image directly (repeatable).")
    selection.add_argument("--config", type=Path, help="Select images using an experiment YAML.")
    parser.add_argument("--list", action="store_true", help="Print selected images as JSON without pulling them.")
    parser.add_argument("--limit", type=int, default=None, help="Only consider the first N distinct instances.")
    parser.add_argument("--max-workers", type=int, default=4)
    parser.add_argument(
        "--pull-missing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Pull an image only if missing locally (default: true).",
    )
    args = parser.parse_args()
    if args.config:
        images = experiment_images(load_experiment_config(args.config))
    elif args.image:
        images = list(dict.fromkeys(args.image))
    else:
        dataset_paths = args.dataset or [EXAMPLE_DIR / "train.jsonl", EXAMPLE_DIR / "val.jsonl"]
        rows = [item for path in dataset_paths for item in load_dataset(path)]
        images = distinct_images(rows, args.limit)
    if args.list:
        print(json.dumps(images))
        return
    prepare_images(images, pull_missing=args.pull_missing, max_workers=args.max_workers)


if __name__ == "__main__":
    main()
