from __future__ import annotations

import gzip
import json
import logging
import os
import re
import subprocess
import sys
import time
from collections import defaultdict
from collections.abc import Iterator
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

from arbas.agents import solve
from arbas.config import Config, RewardSettings, load_config
from arbas.routing.judge import evaluate_assignment as evaluate_assignment
from arbas.routing.judge import judge_assignments, judge_connection
from arbas.routing.oracle import ModelRouter
from arbas.sandbox import ContainerSandbox, Evaluation, TaskSetupError, select_eval_nodes
from arbas.types import AgentRunResult, SwarmResult

log = logging.getLogger(__name__)

_EVENT_TIMEOUT_S = 15.0
_EVENT_MAX_ATTEMPTS = 4


class RolloutWorker:
    """Entrypoint that ``LocalReconciler`` instantiates for every rollout."""

    def run(self) -> None:
        main()


def main(sandbox: ContainerSandbox | None = None) -> None:
    """Run a host-side rollout against a container workspace."""
    run_dir = Path(os.environ["AGL_RUN_DIR"]).resolve()
    job_name = _rollout_job_name()
    output_dir = run_dir / "rollouts" / job_name
    output_dir.mkdir(parents=True, exist_ok=True)
    with _episode_log(output_dir / f"{job_name}.log"):
        _run_episode(run_dir, job_name, output_dir, sandbox)


def _load_rollout_input() -> dict[str, Any]:
    if url := os.environ.get("AGL_ROLLOUT_URL"):
        response = httpx.get(
            url,
            headers={"Authorization": f"Bearer {os.environ['AGL_KEY']}"},
            timeout=_EVENT_TIMEOUT_S,
        )
        response.raise_for_status()
        return response.json()["rollout"]["input"]
    return {
        "problem_statement": os.environ["AGL_TASK_INPUT"],
        "eval_meta": os.environ["AGL_EVAL_META"],
        "image_name": os.environ.get("IMAGE_NAME"),
    }


def _run_episode(run_dir: Path, job_name: str, output_dir: Path, sandbox: ContainerSandbox | None) -> None:
    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()  # noqa: UP017

    task = _load_rollout_input()
    problem = task["problem_statement"].strip()
    if not problem:
        raise ValueError("The rollout is missing its problem statement")
    eval_meta = json.loads(task["eval_meta"])
    instance_id = eval_meta.get("instance_id", "")
    if not instance_id:
        raise ValueError("Test metadata is missing instance_id")

    config = load_config()
    environment = _EpisodeEnvironment(run_dir, job_name, task.get("image_name"), config, eval_meta)
    router: ModelRouter | None = None
    swarm: SwarmResult | None = None
    outcome = EpisodeOutcome(
        run_id=os.environ.get("AGL_RUN_NAME"),
        job_name=job_name,
        instance_id=instance_id,
        repo=eval_meta.get("repo", ""),
        started_at=started_at,
        mode=config.mode,
    )

    try:
        if config.agent_mode == "hierarchical" and config.oracle.models:
            router = ModelRouter(config, run_dir=run_dir)
        judge_address = judge_connection(config) if router and config.oracle.feedback == "semantic" else None

        log.info("Episode start: task=%s stage=setup", instance_id)
        with environment.workspace(sandbox) as box:
            solve_started = time.perf_counter()
            outcome.timings_s["setup"] = solve_started - started
            log.info("Episode stage: task=%s stage=solve setup_s=%.1f", instance_id, solve_started - started)
            swarm = solve(problem, config, box, router)
            outcome.timings_s["solve"] = time.perf_counter() - solve_started
            outcome.patch = _capture_solution(box, swarm, outcome)

        eval_started = time.perf_counter()
        log.info("Episode stage: task=%s stage=evaluate patch_bytes=%d", instance_id, len(outcome.patch.encode()))
        environment.evaluate(outcome, sandbox)
        assert outcome.evaluation is not None
        outcome.timings_s["evaluation"] = time.perf_counter() - eval_started
        if outcome.evaluation.infrastructure_error:
            raise RuntimeError(outcome.evaluation.reason)

        subagent_tokens = sum(agent.usage.total_tokens for agent in swarm.assignments)
        outcome.reward = training_reward(outcome.evaluation, swarm.orchestrator, config, subagent_tokens)
        outcome.reward_published = publish_outcome(outcome)
        if os.environ.get("AGL_ROLLOUT_URL") and not outcome.reward_published:
            raise RuntimeError("The gateway did not accept the episode reward")

        if router is not None:
            _router_feedback(router, problem, swarm, outcome, config, judge_address)
    except Exception as exc:
        outcome.task_setup_failed = isinstance(exc, TaskSetupError)
        outcome.infrastructure_error = str(exc)
        raise
    finally:
        outcome.timings_s["rollout_wall"] = time.perf_counter() - started
        _finish_episode(output_dir, outcome, config, swarm, router)


class _EpisodeEnvironment:
    """The solver, evaluator and baseline use the same task and test selection."""

    def __init__(
        self, run_dir: Path, job_name: str, image: str | None, config: Config, eval_meta: dict[str, Any]
    ) -> None:
        self.run_dir = run_dir
        self.job_name = job_name
        self.image = image
        self.settings = config.sandbox
        self.eval_meta = eval_meta
        self.instance_id = eval_meta["instance_id"]
        self.f2p_only = config.mode == "train" and self.settings.f2p_only
        failures, regressions = select_eval_nodes(eval_meta, f2p_only=self.f2p_only)
        self.test_nodes = failures + regressions
        self.has_required_tests = bool(failures)

    @contextmanager
    def _container(self, name: str) -> Iterator[ContainerSandbox]:
        if not self.image:
            raise ValueError("Missing task image")
        with ContainerSandbox(
            self.image,
            name,
            run_dir=self.run_dir,
            cpus=self.settings.cpus,
            memory=self.settings.memory,
            ttl_seconds=max(self.settings.eval_timeout + 3600, 7200),
            image_cache_gib=self.settings.image_cache_gib,
        ) as box:
            box.setup(self.instance_id, self.test_nodes)
            yield box

    @contextmanager
    def workspace(self, sandbox: ContainerSandbox | None) -> Iterator[ContainerSandbox]:
        if not self.has_required_tests:
            raise TaskSetupError("No FAIL_TO_PASS nodes")
        if sandbox is not None:
            sandbox.setup(self.instance_id, self.test_nodes)
            yield sandbox
        else:
            with self._container(self.job_name) as box:
                yield box

    def evaluate(self, outcome: EpisodeOutcome, sandbox: ContainerSandbox | None) -> None:
        assert outcome.patch is not None
        # Only the source patch crosses into grading. A supplied local sandbox is already patched.
        evaluator = self._container(f"{self.job_name}-eval") if sandbox is None else nullcontext(sandbox)
        with evaluator as clean:
            if sandbox is None:
                clean.apply_patch(outcome.patch)
            outcome.evaluation = clean.evaluate(
                self.eval_meta,
                self.settings.eval_timeout,
                f2p_only=self.f2p_only,
                baseline_collects=self._baseline_collects if sandbox is None and outcome.patch else None,
                patch_applied=bool(outcome.patch),
            )

    def _baseline_collects(self) -> bool:
        with self._container(f"{self.job_name}-baseline") as baseline:
            return baseline.collects_tests(self.test_nodes, self.settings.eval_timeout)


def _capture_solution(box: ContainerSandbox, swarm: SwarmResult, outcome: EpisodeOutcome) -> str:
    outcome.submitted = swarm.orchestrator.status == "completed"
    outcome.turns = swarm.orchestrator.steps_taken
    outcome.max_prompt_tokens = swarm.orchestrator.usage.max_prompt_tokens
    if failed := swarm.failed_agent:
        raise RuntimeError(f"Rollout failed for {failed.agent_name}: {failed.error}")

    try:
        return box.capture_patch()
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        outcome.patch_error = str(exc)
        raise


def _router_feedback(
    router: ModelRouter,
    problem: str,
    swarm: SwarmResult,
    outcome: EpisodeOutcome,
    config: Config,
    judge_address: tuple[str, str] | None,
) -> None:
    assert outcome.evaluation is not None
    assignments = swarm.assignments
    resolved = outcome.evaluation.resolved
    if not assignments:
        return
    if config.oracle.feedback == "episode":
        scores = [float(resolved)] * len(assignments)
    else:
        assert judge_address is not None
        started = time.perf_counter()
        scores = judge_assignments(problem, assignments, config, judge_address)
        outcome.timings_s["judge"] = time.perf_counter() - started
        outcome.judged_assignments = sum(score is not None for score in scores)
        log.info(
            "Judge stage: assignments=%d scored=%d wall_s=%.2f",
            len(assignments),
            outcome.judged_assignments,
            outcome.timings_s["judge"],
        )
    if outcome.reward_published:
        router.feedback(scores, assignments, resolved=resolved)


def _finish_episode(
    output_dir: Path, outcome: EpisodeOutcome, config: Config, swarm: SwarmResult | None, router: ModelRouter | None
) -> None:
    try:
        if router is not None:
            router.release()
    except Exception as exc:
        if outcome.infrastructure_error is None:
            outcome.infrastructure_error = str(exc)
            raise
        log.exception("Failed to release ORACLE reservations after episode failure")
    finally:
        economy = rollout_metrics(outcome, swarm, router)
        if os.environ.get("AGL_ROLLOUT_URL"):
            post_event("episode_metrics", economy)
        _log_summary(outcome, economy)
        write_episode_file(output_dir, outcome, config, swarm, router, economy)


@dataclass
class EpisodeOutcome:
    run_id: str | None
    job_name: str
    instance_id: str
    repo: str
    started_at: str
    mode: str
    submitted: bool = False
    patch: str | None = None
    patch_error: str | None = None
    infrastructure_error: str | None = None
    task_setup_failed: bool = False
    evaluation: Evaluation | None = None
    reward: float | None = None
    reward_published: bool = False
    turns: int = 0
    max_prompt_tokens: int = 0
    judged_assignments: int = 0
    timings_s: dict[str, float | None] = field(
        default_factory=lambda: {"setup": None, "solve": None, "judge": None, "evaluation": None, "rollout_wall": None}
    )

    def metrics(self) -> dict[str, Any]:
        ev = self.evaluation
        return {
            "run_id": self.run_id,
            "started_at": self.started_at,
            "job_name": self.job_name,
            "instance_id": self.instance_id,
            "reward": self.reward,
            "raw_reward": float(ev.resolved) if ev is not None and not ev.infrastructure_error else None,
            "reward_computed": self.reward is not None,
            "reward_published": self.reward_published,
            "resolved": ev.resolved if ev is not None else False,
            "submitted": self.submitted,
            "reason": ev.reason if ev is not None else "evaluation did not complete",
            "test_counts": ev.test_counts if ev is not None else None,
            "eval_timeout": ev.timed_out if ev is not None else False,
            "patch_error": self.patch_error,
            "infrastructure_error": self.infrastructure_error,
            "task_setup_failed": self.task_setup_failed,
            "turns": self.turns,
            "max_prompt_tokens": self.max_prompt_tokens,
            "judged_assignments": self.judged_assignments,
            "timings_s": self.timings_s,
        }


def post_event(event_type: str, data: dict[str, Any], retry: bool = False) -> bool:
    event_url = os.environ.get("AGL_EVENT_URL")
    if not event_url:
        log.warning("AGL_EVENT_URL not set; skip %s event", event_type)
        return False
    headers: dict[str, str] = {}
    if agl_key := os.environ.get("AGL_KEY"):
        headers["Authorization"] = f"Bearer {agl_key}"
    attempts = _EVENT_MAX_ATTEMPTS if retry else 1
    for attempt in range(1, attempts + 1):
        try:
            response = httpx.post(
                event_url,
                json={"event_type": event_type, "data": data},
                headers=headers,
                timeout=_EVENT_TIMEOUT_S,
            )
            response.raise_for_status()
            return True
        except httpx.HTTPError as exc:
            status = exc.response.status_code if isinstance(exc, httpx.HTTPStatusError) else None
            rejected = status is not None and 400 <= status < 500 and status != 429
            if rejected or attempt == attempts:
                log.warning("failed to post %s event: %s", event_type, exc)
                return False
            backoff = 2**attempt
            log.warning("failed to post %s event (attempt %d): %s; retrying in %ds", event_type, attempt, exc, backoff)
            time.sleep(backoff)
    return False


def training_reward(evaluation: Evaluation, result: AgentRunResult, config: Config, subagent_tokens: int = 0) -> float:
    """Reduce the reward of solved tasks by the cost of obtaining the patch."""
    binary_reward = float(evaluation.resolved)
    if not evaluation.resolved or config.mode != "train":
        return binary_reward
    cfg = config.reward
    if isinstance(cfg, RewardSettings):
        tokens = result.usage.total_tokens + subagent_tokens
        return 1.0 - cfg.token_penalty * tokens / (tokens + cfg.token_ref)

    # Preserve the reward of older runs when resumed from their saved configuration.
    max_turns = config.single_max_turns if config.agent_mode == "single" else config.orchestrator.max_turns
    turn_frac = min(max(0, result.steps_taken - cfg.len_pen_t0) / max(1, max_turns - cfg.len_pen_t0), 1.0)
    max_prompt = result.usage.max_prompt_tokens
    prompt_frac = min(
        max(0, max_prompt - cfg.prompt_pen_soft_start) / (cfg.prompt_pen_hard_cap - cfg.prompt_pen_soft_start),
        1.0,
    )
    subagent_frac = min(subagent_tokens / cfg.subagent_token_ref, 1.0)
    penalty = cfg.len_pen_lambda * turn_frac + cfg.prompt_pen_max * prompt_frac + cfg.subagent_pen_max * subagent_frac
    return 1.0 - min(penalty, 0.9)


def publish_outcome(outcome: EpisodeOutcome) -> bool:
    if outcome.evaluation is None or outcome.reward is None:
        return False
    base = {"instance_id": outcome.instance_id, "repo": outcome.repo}
    patch_text = outcome.patch or ""
    if not post_event(
        "agent_output",
        {
            **base,
            "patch": patch_text,
            "patch_size": len(patch_text),
            "patch_error": outcome.patch_error,
            "submitted": outcome.submitted,
        },
        retry=True,
    ):
        return False
    delivered = post_event(
        "reward",
        {
            **base,
            "value": outcome.reward,
            "raw_value": float(outcome.evaluation.resolved),
            "resolved": outcome.evaluation.resolved,
            "reason": outcome.evaluation.reason,
            "test_counts": outcome.evaluation.test_counts,
            "n_turns": outcome.turns,
            "max_prompt_tokens": outcome.max_prompt_tokens,
            "eval_timeout": outcome.evaluation.timed_out,
            "source": "agent",
        },
        retry=True,
    )
    return bool(delivered)


def rollout_metrics(outcome: EpisodeOutcome, swarm: SwarmResult | None, router: ModelRouter | None) -> dict[str, float]:
    metrics: dict[str, float] = defaultdict(float)
    for name, elapsed in outcome.timings_s.items():
        if elapsed is not None:
            metrics[f"episode_seconds/{name}"] = elapsed
    metrics["episodes"] = 1
    metrics["infrastructure_failures"] = float(outcome.infrastructure_error is not None)
    metrics["task_setup_failures"] = float(outcome.task_setup_failed)
    if swarm is None:
        return dict(metrics)

    usages = [("policy", swarm.orchestrator.model, swarm.orchestrator.usage, swarm.orchestrator.steps_taken)]
    for assignment in swarm.assignments:
        usages.append(("subagent", assignment.model, assignment.usage, assignment.steps_taken))
        if assignment.judgment is not None:
            usages.append(("judge", assignment.judgment.model, assignment.judgment.usage, 1))
    for role, model, usage, calls in usages:
        for key in (role, f"{role}/{model}"):
            metrics[f"usage/{key}/calls"] += calls
            metrics[f"usage/{key}/prompt_tokens"] += usage.prompt_tokens
            metrics[f"usage/{key}/completion_tokens"] += usage.completion_tokens
            metrics[f"usage/{key}/usd"] += usage.cost_usd
            metrics[f"usage/{key}/estimated_cost_assignments"] += usage.cost_estimated
            if usage.actual_cost_usd is not None:
                metrics[f"usage/{key}/actual_usd"] += usage.actual_cost_usd
            if usage.estimated_cost_usd is not None:
                metrics[f"usage/{key}/estimated_usd"] += usage.estimated_cost_usd
            if usage.cached_tokens is not None:
                metrics[f"usage/{key}/cached_tokens"] += usage.cached_tokens
    metrics["assignments"] = len(swarm.assignments)
    if router is not None:
        for _, decision in router.choices:
            model = decision["model"]
            metrics[f"oracle/{model}/selections"] += 1
            if decision.get("score") is not None:
                metrics[f"oracle/{model}/judged"] += 1
                metrics[f"oracle/{model}/score_sum"] += decision["score"]
            if decision.get("learned"):
                metrics[f"oracle/{model}/updates"] += 1
                metrics[f"oracle/{model}/reward_sum"] += decision["reward"]
    return dict(metrics)


def _log_summary(outcome: EpisodeOutcome, economy: dict[str, float]) -> None:
    evaluation = outcome.evaluation
    status = "solved" if evaluation and evaluation.resolved else "unsolved"
    if outcome.infrastructure_error is not None:
        status = "invalid"
    log.info(
        "done: task=%s status=%s submitted=%s reward=%s published=%s turns=%d delegations=%d "
        "policy_in=%d policy_out=%d subagent_in=%d subagent_out=%d wall_s=%.1f reason=%s",
        outcome.instance_id,
        status,
        outcome.submitted,
        f"{outcome.reward:.3f}" if outcome.reward is not None else "none",
        outcome.reward_published,
        outcome.turns,
        economy.get("assignments", 0),
        economy.get("usage/policy/prompt_tokens", 0),
        economy.get("usage/policy/completion_tokens", 0),
        economy.get("usage/subagent/prompt_tokens", 0),
        economy.get("usage/subagent/completion_tokens", 0),
        outcome.timings_s["rollout_wall"],
        " ".join((outcome.infrastructure_error or (evaluation.reason if evaluation else "incomplete")).split()),
    )


def write_episode_file(
    output_dir: Path,
    outcome: EpisodeOutcome,
    config: Config,
    swarm: SwarmResult | None,
    router: ModelRouter | None,
    economy: dict[str, float],
) -> Path:
    suffix = ".json.gz" if config.sandbox.compress_traces else ".json"
    output_path = output_dir / (outcome.instance_id.replace("/", "__") + suffix)
    metrics = outcome.metrics()
    metrics["assignment_count"] = len(swarm.assignments) if swarm is not None else 0
    metrics["economy"] = economy
    payload: dict[str, Any] = {
        **metrics,
        "patch": outcome.patch,
        "config": config.model_dump(exclude={"orchestrator_api_key", "subagent_api_key", "judge_api_key"}),
    }
    if swarm is not None:
        payload.update(swarm.model_dump(mode="json"))
    if router is not None:
        payload["oracle"] = router.report()
    temporary = output_path.with_suffix(".tmp")
    if config.sandbox.compress_traces:
        with gzip.open(temporary, "wt", encoding="utf-8", compresslevel=3) as file:
            json.dump(payload, file, ensure_ascii=False)
    else:
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    temporary.replace(output_path)
    log.info("saved episode: %s (rollout_wall=%.2fs)", output_path, outcome.timings_s["rollout_wall"])
    return output_path


@contextmanager
def _episode_log(path: Path) -> Iterator[None]:
    formatter = logging.Formatter(f"%(asctime)s %(levelname)s rollout={path.stem} %(message)s")
    stdout = logging.StreamHandler(sys.stdout)
    stdout.setFormatter(formatter)
    file = logging.FileHandler(path, encoding="utf-8")
    file.setFormatter(formatter)
    root = logging.getLogger()
    previous_level = root.level
    http_logger = logging.getLogger("httpx")
    previous_http_level = http_logger.level
    root.setLevel(logging.INFO)
    http_logger.setLevel(logging.WARNING)
    root.addHandler(stdout)
    root.addHandler(file)
    try:
        yield
    finally:
        root.removeHandler(stdout)
        root.removeHandler(file)
        file.close()
        root.setLevel(previous_level)
        http_logger.setLevel(previous_http_level)


def _rollout_job_name() -> str:
    rollout_id = os.environ.get("AGL_ROLLOUT_ID", "").strip()
    attempt_id = os.environ.get("AGL_ATTEMPT_ID", "").strip()
    if not re.fullmatch(r"[A-Za-z0-9._-]+", rollout_id) or not re.fullmatch(r"[A-Za-z0-9._-]+", attempt_id):
        raise ValueError("AGL_ROLLOUT_ID and AGL_ATTEMPT_ID are required and must be safe identifiers")
    return f"agl-rollout-{rollout_id}-{attempt_id}"
