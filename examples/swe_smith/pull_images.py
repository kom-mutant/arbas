"""Pull the SWE-smith repository images that rollout sandboxes start from."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import time
from collections.abc import Iterator, Sequence
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import gettempdir

from .experiment import distinct_images, experiment_images, load_dataset, load_experiment_config

EXAMPLE_DIR = Path(__file__).resolve().parent


def prepare_images(
    images: Sequence[str], *, pull_missing: bool = True, max_workers: int = 4, cache_bytes: int = 0
) -> None:
    unique = list(dict.fromkeys(str(image) for image in images))
    if not unique:
        return
    print("Preparing images for the current experiment", flush=True)
    if cache_bytes:
        for image in unique:
            with cached_image(image, cache_bytes):
                pass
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
    return {key: value for key, value in os.environ.items() if key != "AGL_KEY" and not key.endswith("_API_KEY")}


def image_exists(image: str) -> bool:
    return subprocess.run(["docker", "image", "inspect", image], capture_output=True, env=_docker_env()).returncode == 0


def prepare_one(image: str, *, pull_missing: bool) -> ImageResult:
    if image_exists(image):
        return ImageResult(image, "exists")
    if not pull_missing:
        return ImageResult(image, "failed", "image is not loaded in the active Docker daemon; pass --pull-missing")
    pulled = subprocess.run(["docker", "pull", image], capture_output=True, text=True, env=_docker_env())
    if pulled.returncode != 0:
        return ImageResult(image, "failed", (pulled.stderr or pulled.stdout).strip())
    return ImageResult(image, "pulled")


@contextmanager
def cached_image(image: str, limit: int) -> Iterator[None]:
    """Lock image preparation through container startup and evict only images pulled here."""
    if not limit:
        yield
        return
    with cached_images((image,), limit):
        yield


@contextmanager
def cached_images(images: Sequence[str], limit: int) -> Iterator[None]:
    """Keep a batch of images available in the daemon until both prediction and grading finish."""
    if not limit:
        prepare_images(images)
        yield
        return

    required = dict.fromkeys(images)
    env = _docker_env()
    data_root = subprocess.check_output(
        ["docker", "info", "--format", "{{.DockerRootDir}}"], env=env, timeout=20
    ).strip()
    root_key = hashlib.sha256(data_root + env.get("DOCKER_HOST", "").encode()).hexdigest()[:16]
    base = os.environ.get("SLURM_CACHE_DIR") or os.environ.get("XDG_CACHE_HOME") or gettempdir()
    cache = Path(base) / f"arbas-images-{os.getuid()}-{root_key}"
    cache.mkdir(mode=0o700, parents=True, exist_ok=True)
    index = cache / "index.json"
    with (cache / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        entries: dict[str, list[int | float]] = json.loads(index.read_text()) if index.is_file() else {}
        for image in required:
            result = prepare_one(image, pull_missing=True)
            if result.status == "failed":
                raise RuntimeError(f"Cannot prepare {image}: {result.error}")
            if image in entries or result.status == "pulled":
                size = int(
                    subprocess.check_output(
                        ["docker", "image", "inspect", "--format", "{{.Size}}", image], env=env, timeout=20
                    )
                )
                entries[image] = [size, time.time()]
            total = sum(entry[0] for entry in entries.values())
            for candidate in sorted(entries, key=lambda name: entries[name][1]):
                if total <= limit:
                    break
                if candidate == image:
                    continue
                if not image_exists(candidate):
                    total -= entries.pop(candidate)[0]
                    continue
                if candidate in required:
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
            if total > limit and result.status == "pulled":
                removed = subprocess.run(["docker", "image", "rm", image], env=env, capture_output=True, timeout=60)
                if removed.returncode == 0:
                    entries.pop(image, None)
            temporary = index.with_suffix(".tmp")
            temporary.write_text(json.dumps(entries))
            temporary.replace(index)
            if total > limit:
                raise RuntimeError(f"Docker cache exceeds {limit / 1024**3:.1f} GiB; cannot prepare {image}")
            if result.status == "pulled":
                print(f"PULLED {image}", flush=True)
        yield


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
