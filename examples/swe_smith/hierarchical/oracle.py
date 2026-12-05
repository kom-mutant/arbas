from __future__ import annotations

import fcntl
import math
import os
import pickle
import re
import tempfile
import time
from collections import Counter
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple
from uuid import uuid4

import numpy as np

from .config import Config
from .types import AgentSpec, AssignmentResult, ModelSettings, Profile, TaskAssignment

_RESERVATION_SECONDS = 3600


class ModelRouter:
    """Routes subagent assignments across candidate models and persists LinUCB state."""

    def __init__(self, config: Config, *, run_dir: Path | None = None) -> None:
        oracle = config.oracle
        self.models = list(oracle.models)
        if oracle.checkpoint:
            self.checkpoint = Path(oracle.checkpoint)
        elif run_dir is not None:
            self.checkpoint = run_dir / "oracle" / "linucb.pkl"
        else:
            raise ValueError("oracle.checkpoint must be set when run_dir is not provided")
        self.learn = oracle.learn and config.mode != "val"
        self.seed = oracle.seed
        self.warmup_assignments = oracle.warmup_assignments
        self.alpha_ucb = oracle.alpha_ucb
        self.cost_weight = oracle.cost_weight
        self.cost_ref = oracle.cost_ref
        self.token_ref = oracle.token_ref
        self.max_turns = config.orchestrator.max_turns
        self.score_source = "semantic_judge" if oracle.feedback == "semantic" else "final_swe_raw_reward"
        self.reward_parameters = (
            (self.score_source, self.cost_weight, self.cost_ref, self.token_ref) if self.token_ref is not None else None
        )
        self.selector = self._load()
        self.episode_id = uuid4().hex
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(self.episode_id, 16)]))
        self.reservations: set[str] = set()
        self.choices: list[tuple[np.ndarray, dict[str, Any]]] = []

    def _load(self) -> LinUCB:
        if not self.checkpoint.exists():
            selector = LinUCB(
                self.models, feature_names=_AssignmentFeatures._fields, alpha_ucb=self.alpha_ucb, seed=self.seed
            )
            selector.reward_parameters = self.reward_parameters
            return selector
        selector = LinUCB.load(self.checkpoint)
        if selector.models != self.models:
            raise ValueError("oracle.models differs from the checkpoint pool; use a new oracle.checkpoint")
        if getattr(selector, "feature_names", None) != _AssignmentFeatures._fields:
            raise ValueError(
                f"Oracle checkpoint {self.checkpoint} has an incompatible feature schema. "
                "Use a compatible checkpoint or start a new run."
            )
        if self.learn and getattr(selector, "reward_parameters", None) != self.reward_parameters:
            raise ValueError("Oracle checkpoint uses a different reward. Start training with a fresh oracle state.")
        selector.alpha_ucb = self.alpha_ucb
        return selector

    @contextmanager
    def _training_state(self) -> Iterator[LinUCB]:
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        with self.checkpoint.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            self.selector = self._load()
            yield self.selector
            self._save()

    def _save(self) -> None:
        # Readers never see a partial file: write to a unique sibling, then atomically replace.
        fd, temporary = tempfile.mkstemp(dir=self.checkpoint.parent, prefix=f".{self.checkpoint.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as file:
                pickle.dump(self.selector, file)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary, self.checkpoint)
        except BaseException:
            Path(temporary).unlink(missing_ok=True)
            raise

    def select(
        self,
        problem: str,
        agent: AgentSpec,
        assignment: TaskAssignment,
        defaults: ModelSettings,
        *,
        turn: int,
        previous_assignments: Sequence[AssignmentResult],
        workspace_files: Sequence[str] | None,
    ) -> ModelSettings:
        features = np.asarray(
            _assignment_features(
                problem,
                agent.profile,
                assignment,
                turn=turn,
                max_turns=self.max_turns,
                previous_assignments=previous_assignments,
                workspace_files=workspace_files,
            ),
            dtype=float,
        )
        program_id = f"{self.episode_id}:{len(self.choices)}"
        if self.learn:
            with self._training_state() as selector:
                now = time.time()
                selector.reservations = {key: value for key, value in selector.reservations.items() if value[1] > now}
                live = Counter(model for model, _ in selector.reservations.values())
                uncovered = [
                    model for model in self.models if selector.pulls[selector.index[model]] < self.warmup_assignments
                ]
                if uncovered:
                    counts = [selector.pulls[selector.index[model]] + live[model] for model in uncovered]
                    least_assigned = min(counts)
                    candidates = [
                        model for model, count in zip(uncovered, counts, strict=True) if count == least_assigned
                    ]
                    model = str(self.rng.choice(candidates))
                else:
                    model = selector.choose(features, self.rng)
                selector.reservations[program_id] = (model, now + _RESERVATION_SECONDS)
            self.reservations.add(program_id)
        else:
            model = self.selector.choose(features, self.rng, explore=False)
        decision: dict[str, Any] = {
            "program_id": program_id,
            "agent_name": agent.name,
            "profile": agent.profile,
            "model": model,
            "features": features.tolist(),
        }
        self.choices.append((features, decision))
        return defaults.model_copy(update={"model": model})

    def feedback(self, scores: Sequence[float | None], results: Sequence[AssignmentResult], *, resolved: bool) -> None:
        for (_, decision), result, score in zip(self.choices, results, scores, strict=True):
            cost = result.usage.cost_usd
            tokens = result.usage.total_tokens
            quality = None if score is None or result.infrastructure_error else score * (1.0 if resolved else 0.25)
            reward = (
                oracle_reward(quality, cost, self.cost_weight, self.cost_ref, tokens=tokens, token_ref=self.token_ref)
                if quality is not None
                else None
            )
            decision.update(
                score=score,
                cost=cost,
                cost_estimated=result.usage.cost_estimated,
                tokens=tokens,
                resolved=resolved,
                reward=reward,
                status=result.status,
                learned=False,
            )
        if not self.learn or not self.reservations:
            return

        with self._training_state() as selector:
            for (features, decision), result in zip(self.choices, results, strict=True):
                selector.reservations.pop(decision["program_id"], None)
                if result.infrastructure_error:
                    continue
                selector.record_selection(decision["model"])
                if decision["reward"] is not None:
                    selector.update(features, decision["model"], decision["reward"])
                    decision["learned"] = True
        self.reservations.clear()

    def release(self) -> None:
        if self.reservations:
            with self._training_state() as selector:
                for program_id in self.reservations:
                    selector.reservations.pop(program_id, None)
            self.reservations.clear()

    def report(self) -> dict[str, Any]:
        return {
            "learning": self.learn,
            "checkpoint": str(self.checkpoint),
            "score_source": self.score_source,
            "cost_unit": "usd",
            "decisions": [decision for _, decision in self.choices],
            "selector": self.selector.state(),
        }


_ERROR_MARKER = re.compile(r"\b(?:[Tt]raceback|[Ee]rror|\w+Error)\b")
_PYTHON_FILE = re.compile(r"\b[\w./-]+\.py\b")


class _AssignmentFeatures(NamedTuple):
    profile_research: bool
    profile_fix: bool
    profile_verify: bool
    turn_progress: float
    assignment_progress: float
    is_repeat_profile: bool
    prev_failed_or_limit: bool
    has_workspace_changes: bool
    workspace_file_count: float
    issue_length: float
    assignment_prompt_length: float
    context_length: float
    has_error_marker: bool
    mentions_multiple_python_files: bool
    bias: float


def _assignment_features(
    problem: str,
    profile: Profile,
    assignment: TaskAssignment,
    *,
    turn: int,
    max_turns: int,
    previous_assignments: Sequence[AssignmentResult],
    workspace_files: Sequence[str] | None,
) -> _AssignmentFeatures:
    changed_files = len(workspace_files) if workspace_files is not None else 0
    previous = previous_assignments[-1] if previous_assignments else None
    issue_and_context = f"{problem}\n{assignment.context}"
    python_files = set(_PYTHON_FILE.findall(f"{issue_and_context}\n{assignment.prompt}"))
    # Lengths count characters and saturate so one long issue cannot dominate the vector.
    return _AssignmentFeatures(
        profile_research=profile == "research",
        profile_fix=profile == "fix",
        profile_verify=profile == "verify",
        turn_progress=turn / max_turns,
        assignment_progress=(len(previous_assignments) + 1) / max(1, max_turns - 1),
        is_repeat_profile=any(result.profile == profile for result in previous_assignments),
        prev_failed_or_limit=previous is not None and previous.status in {"failed", "step_limit"},
        has_workspace_changes=changed_files > 0,
        workspace_file_count=min(changed_files / 8, 1.0),
        issue_length=min(len(problem) / 2500, 1.0),
        assignment_prompt_length=min(len(assignment.prompt) / 1024, 1.0),
        context_length=min(len(assignment.context) / 2000, 1.0),
        has_error_marker=_ERROR_MARKER.search(issue_and_context) is not None,
        mentions_multiple_python_files=len(python_files) >= 2,
        bias=1.0,
    )


def oracle_reward(
    score: float, cost: float, cost_weight: float, cost_ref: float, *, tokens: int = 0, token_ref: int | None = None
) -> float:
    """Combine assignment quality with normalized API cost and token use."""
    if not 0.0 <= cost_weight <= 1.0:
        raise ValueError("cost_weight must be in [0, 1]")
    if cost_ref <= 0:
        raise ValueError("cost_ref must be positive")
    cost = max(cost, 0.0)
    if token_ref is None:
        resource_penalty = min(cost / cost_ref, 1.0)
    else:
        resource_penalty = 0.5 * (cost / (cost + cost_ref) + tokens / (tokens + token_ref))
    return (1.0 - cost_weight) * score - cost_weight * resource_penalty


def _check_features(features: np.ndarray, dim: int) -> np.ndarray:
    x = np.asarray(features, dtype=float)
    if x.shape != (dim,):
        raise ValueError(f"feature shape {x.shape} != selector dim ({dim},)")
    return x


class LinUCB:
    """Disjoint LinUCB (Li et al. 2010): one ridge-regression arm per model."""

    name = "linucb"

    def __init__(
        self,
        models: Sequence[str],
        *,
        feature_names: Sequence[str],
        alpha_ucb: float,
        lam: float = 1.0,
        seed: int = 0,
    ) -> None:
        self.models = list(models)
        if not self.models:
            raise ValueError("models must be non-empty")
        self.index = {model: i for i, model in enumerate(self.models)}
        self.feature_names = tuple(feature_names)
        self.d = len(self.feature_names)
        self.alpha_ucb = float(alpha_ucb)
        self.rng = np.random.default_rng(seed)
        k = len(self.models)
        self.A = np.stack([lam * np.eye(self.d) for _ in range(k)])
        self.b = np.zeros((k, self.d))
        self._Ainv = np.stack([np.eye(self.d) / lam for _ in range(k)])
        self.pulls = np.zeros(k, dtype=int)
        self.n_select = 0
        self.n_update = 0
        self.reservations: dict[str, tuple[str, float]] = {}
        self.reward_parameters: tuple[str, float, float, int] | None = None

    def scores(self, features: np.ndarray, *, explore: bool = True) -> dict[str, float]:
        x = _check_features(features, self.d)
        out: dict[str, float] = {}
        for j, model in enumerate(self.models):
            a_inv = self._Ainv[j]
            theta = a_inv @ self.b[j]
            score = float(theta @ x)
            if explore:
                score += self.alpha_ucb * math.sqrt(max(float(x @ a_inv @ x), 0.0))
            out[model] = score
        return out

    def select(self, features: np.ndarray) -> str:
        model = self.choose(features, self.rng)
        self.record_selection(model)
        return model

    def choose(self, features: np.ndarray, rng: np.random.Generator, *, explore: bool = True) -> str:
        vals = np.array(list(self.scores(features, explore=explore).values()))
        best = np.flatnonzero(vals >= vals.max() - 1e-12)
        return self.models[int(rng.choice(best))]

    def record_selection(self, model: str) -> None:
        self.n_select += 1
        self.pulls[self.index[model]] += 1

    def update(self, features: np.ndarray, model: str, reward: float) -> None:
        self.n_update += 1
        j = self.index[model]
        x = _check_features(features, self.d)
        self.A[j] += np.outer(x, x)
        self.b[j] += reward * x
        self._Ainv[j] = np.linalg.inv(self.A[j])

    def state(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "models": self.models,
            "n_select": self.n_select,
            "n_update": self.n_update,
            "alpha_ucb": self.alpha_ucb,
            "dim": self.d,
            "feature_names": list(self.feature_names),
            "theta": {model: (self._Ainv[j] @ self.b[j]).tolist() for j, model in enumerate(self.models)},
            "pulls": {model: int(self.pulls[j]) for j, model in enumerate(self.models)},
        }

    def save(self, path: str | Path) -> None:
        with open(path, "wb") as f:
            pickle.dump(self, f)

    @staticmethod
    def load(path: str | Path) -> LinUCB:
        with open(path, "rb") as f:
            return pickle.load(f)
