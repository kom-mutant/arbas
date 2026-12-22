from __future__ import annotations

import fcntl
import os
import pickle
import re
import tempfile
import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path
from typing import Any, NamedTuple
from uuid import uuid4

import numpy as np

from arbas.config import Config
from arbas.types import AgentSpec, AssignmentResult, ModelSettings, Profile, TaskAssignment

from .linucb import LinUCB, _Reservation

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
        self.reward_parameters = (self.score_source, self.cost_weight, self.cost_ref, self.token_ref)
        self.feature_names = _AssignmentFeatures._fields + tuple(f"previous_model:{model}" for model in self.models)
        self.selector = self._load()
        self.episode_id = uuid4().hex
        self.rng = np.random.default_rng(np.random.SeedSequence([self.seed, int(self.episode_id, 16)]))
        self.reservations: set[str] = set()
        self.choices: list[tuple[np.ndarray, dict[str, Any]]] = []

    def _load(self) -> LinUCB:
        if not self.checkpoint.exists():
            selector = LinUCB(self.models, feature_names=self.feature_names, alpha_ucb=self.alpha_ucb, seed=self.seed)
            selector.reward_parameters = self.reward_parameters
            return selector
        selector = LinUCB.load(self.checkpoint)
        if selector.models != self.models:
            raise ValueError("oracle.models differs from the checkpoint pool; use a new oracle.checkpoint")
        if getattr(selector, "feature_names", None) != self.feature_names:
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
            selector = self._load()
            yield selector
            self._save(selector)
            self.selector = selector

    def _save(self, selector: LinUCB) -> None:
        # Readers never see a partial file: write to a unique sibling, then atomically replace.
        fd, temporary = tempfile.mkstemp(dir=self.checkpoint.parent, prefix=f".{self.checkpoint.name}.", suffix=".tmp")
        try:
            with os.fdopen(fd, "wb") as file:
                pickle.dump(selector, file)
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
        prior_results: str = "",
    ) -> ModelSettings:
        same_role = [result for result in previous_assignments if result.profile == agent.profile]
        last_model = same_role[-1].model if same_role else None
        shared = _assignment_features(
            problem,
            agent.profile,
            assignment,
            turn=turn,
            max_turns=self.max_turns,
            same_role=same_role,
            workspace_files=workspace_files,
            prior_results=prior_results,
        )
        previous_model = [last_model == model for model in self.models]
        features = np.asarray([*shared, *previous_model], dtype=float)
        program_id = f"{self.episode_id}:{len(self.choices)}"
        model = self._choose_model(program_id, features)
        decision: dict[str, Any] = {
            "program_id": program_id,
            "agent_name": agent.name,
            "profile": agent.profile,
            "model": model,
            "features": features.tolist(),
        }
        self.choices.append((features, decision))
        return defaults.model_copy(update={"model": model})

    def _choose_model(self, program_id: str, features: np.ndarray) -> str:
        if not self.learn:
            return self.selector.choose(features, self.rng, explore=False)

        with self._training_state() as selector:
            now = time.time()
            selector.reservations = {key: item for key, item in selector.reservations.items() if item.expires_at > now}
            model = selector.choose(features, self.rng, warmup=self.warmup_assignments)
            selector.reservations[program_id] = _Reservation(model, now + _RESERVATION_SECONDS, features)
        self.reservations.add(program_id)
        return model

    def feedback(self, scores: Sequence[float | None], results: Sequence[AssignmentResult], *, resolved: bool) -> None:
        for (_, decision), result, score in zip(self.choices, results, scores, strict=True):
            missing_cost = any(
                call.usage.actual_cost_usd is None and call.usage.estimated_cost_usd is None
                for call in result.model_calls
            )
            cost = None if missing_cost else result.usage.cost_usd
            tokens = result.usage.total_tokens
            reward = (
                oracle_reward(score, cost, self.cost_weight, self.cost_ref, tokens=tokens, token_ref=self.token_ref)
                if score is not None and cost is not None and not result.infrastructure_error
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
        if self.learn and self.reservations:
            self._learn_from_episode(results)

    def _learn_from_episode(self, results: Sequence[AssignmentResult]) -> None:
        updated = []
        with self._training_state() as selector:
            for (features, decision), result in zip(self.choices, results, strict=True):
                selector.reservations.pop(decision["program_id"], None)
                if result.infrastructure_error:
                    continue
                selector.record_selection(decision["model"])
                if decision["reward"] is not None:
                    selector.update(features, decision["model"], decision["reward"])
                    updated.append(decision)

        # Metrics must count only updates committed to the shared checkpoint.
        for decision in updated:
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
_EDIT_REQUEST = re.compile(r"(fix|implement|apply|modify|replace|patch|correct|repair|update)\b", re.IGNORECASE)
_CALL_SYNTAX = re.compile(r"\w+\(")


class _AssignmentFeatures(NamedTuple):
    profile_research: bool
    profile_fix: bool
    profile_verify: bool
    turn_progress: float
    same_role_attempts: float
    previous_failed: bool
    previous_no_change: bool
    previous_tool_error: bool
    previous_tokens: float
    has_workspace_changes: bool
    workspace_file_count: float
    issue_length: float
    assignment_prompt_length: float
    starts_with_edit_verb: bool
    mentions_call_syntax: bool
    prior_results_length: float
    has_source_locations: bool
    has_error_marker: bool
    python_file_count: float
    bias: float


def _assignment_features(
    problem: str,
    profile: Profile,
    assignment: TaskAssignment,
    *,
    turn: int,
    max_turns: int,
    same_role: Sequence[AssignmentResult],
    workspace_files: Sequence[str] | None,
    prior_results: str,
) -> _AssignmentFeatures:
    changed_files = len(workspace_files) if workspace_files is not None else 0
    previous = same_role[-1] if same_role else None
    context = prior_results or assignment.context
    text = f"{problem}\n{assignment.prompt}\n{context}"
    python_files = set(_PYTHON_FILE.findall(text))
    # Lengths count characters and saturate so one long issue cannot dominate the vector.
    return _AssignmentFeatures(
        profile_research=profile == "research",
        profile_fix=profile == "fix",
        profile_verify=profile == "verify",
        turn_progress=turn / max_turns,
        same_role_attempts=len(same_role) / max_turns,
        previous_failed=previous is not None and previous.status == "failed",
        previous_no_change=profile == "fix" and previous is not None and previous.step_patch == "",
        previous_tool_error=previous is not None and bool(previous.tool_errors),
        previous_tokens=previous.usage.total_tokens / (previous.usage.total_tokens + 25000) if previous else 0.0,
        has_workspace_changes=changed_files > 0,
        workspace_file_count=min(changed_files / 8, 1.0),
        issue_length=min(len(problem) / 2500, 1.0),
        assignment_prompt_length=min(len(assignment.prompt) / 1024, 1.0),
        starts_with_edit_verb=bool(_EDIT_REQUEST.match(assignment.prompt.lstrip())),
        mentions_call_syntax=bool(_CALL_SYNTAX.search(assignment.prompt)),
        prior_results_length=min(len(context) / 4000, 1.0),
        has_source_locations=bool(re.search(r"\.py:\d+", text)),
        has_error_marker=_ERROR_MARKER.search(text) is not None,
        python_file_count=min(len(python_files) / 8, 1.0),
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
