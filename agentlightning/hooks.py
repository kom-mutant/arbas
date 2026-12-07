# Copyright (c) Microsoft. All rights reserved.

"""Rollout lifecycle hooks used by enqueue and fit flows."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol

from agentlightning.schemas import RolloutCreate

if TYPE_CHECKING:
    from agentlightning.schemas import Rollout


class TraceWriter(Protocol):
    def add_event(self, rollout_id: str, attempt_id: str, event_type: str, data: dict[str, Any]) -> Any: ...


class RolloutHooks:
    """Base class for synchronous rollout lifecycle hooks."""

    def on_startup(self, store: Any | None = None) -> None:
        """Initialize hook state once after startup."""

    def on_step_batches(
        self,
        current_batch: dict[str, Any],
        next_batch: dict[str, Any] | None = None,
    ) -> None:
        """Run before rollouts are enqueued for the current step's batch."""

    def on_enqueue(self, request: RolloutCreate) -> RolloutCreate:
        """Transform a rollout request before it is persisted."""
        return request

    def on_succeeded(self, rollout: Rollout, events: dict[str, list[Any]], store: TraceWriter) -> None:
        """Run after a rollout transitions to SUCCEEDED."""

    def on_failed(self, rollout: Rollout, store: TraceWriter) -> None:
        """Run after a rollout transitions to FAILED."""

    def on_shutdown(self) -> None:
        """Release hook background resources when training finishes."""


def load_hooks(path: str) -> RolloutHooks:
    """Load a ``RolloutHooks`` subclass from ``module:ClassName`` or a Python file."""
    import importlib
    import importlib.util
    import inspect
    from pathlib import Path

    if ":" in path and not Path(path).exists():
        module_name, _, class_name = path.partition(":")
        module = importlib.import_module(module_name)
        hook_cls = getattr(module, class_name, None)
        if not inspect.isclass(hook_cls) or not issubclass(hook_cls, RolloutHooks) or hook_cls is RolloutHooks:
            raise ValueError(f"{path!r} is not a RolloutHooks subclass")
        return hook_cls()

    module_path = Path(path).resolve()
    if not module_path.exists():
        raise FileNotFoundError(f"Hooks module not found: {module_path}")

    spec = importlib.util.spec_from_file_location("_agl_hooks", str(module_path))
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)

    hook_classes = [
        obj
        for _, obj in inspect.getmembers(module, inspect.isclass)
        if issubclass(obj, RolloutHooks) and obj is not RolloutHooks
    ]

    if len(hook_classes) == 0:
        raise ValueError(f"No RolloutHooks subclass found in {path}")
    if len(hook_classes) > 1:
        names = [cls.__name__ for cls in hook_classes]
        raise ValueError(f"Multiple RolloutHooks subclasses found in {path}: {names}")

    return hook_classes[0]()
