from __future__ import annotations

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor
from typing import Any

from agentlightning.hooks import RolloutHooks
from arbas.images import ImageResult, prefetch_images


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
