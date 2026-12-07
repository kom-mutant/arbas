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
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager, nullcontext
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from openai import APIError, OpenAI
from pydantic import ValidationError

from .agents import Orchestrator
from .config import Config, RewardSettings, load_config
from .oracle import ModelRouter
from .prompts import JUDGE_PROMPT
from .sandbox import ContainerSandbox, Evaluation, TaskSetupError, select_eval_nodes, truncate_excerpt
from .types import AgentRunResult, AssignmentResult, Judgment, SemanticScore, SwarmResult

log = logging.getLogger(__name__)

_EVENT_TIMEOUT_S = 15.0
_EVENT_MAX_ATTEMPTS = 4
_JUDGE_CONCURRENCY = 4
_JUDGE_EVIDENCE_CHAR_CAP = 3000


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
    oracle_cfg = config.oracle
    router = ModelRouter(config, run_dir=run_dir) if config.agent_mode == "hierarchical" and oracle_cfg.models else None
    judge_address = judge_connection(config) if router and oracle_cfg.feedback == "semantic" else None
    f2p_only = config.mode == "train" and config.sandbox.f2p_only
    fail_to_pass, pass_to_pass = select_eval_nodes(eval_meta, f2p_only=f2p_only)

    swarm: SwarmResult | None = None
    outcome = EpisodeOutcome(
        run_id=os.environ.get("AGL_RUN_NAME"),
        job_name=job_name,
        instance_id=instance_id,
        repo=eval_meta.get("repo", ""),
        started_at=started_at,
        mode=config.mode,
    )

    def make_container(name: str) -> ContainerSandbox:
        return ContainerSandbox(
            task["image_name"],
            name,
            run_dir=run_dir,
            cpus=config.sandbox.cpus,
            memory=config.sandbox.memory,
            ttl_seconds=max(config.sandbox.eval_timeout + 3600, 7200),
            image_cache_gib=config.sandbox.image_cache_gib,
        )

    container: AbstractContextManager[ContainerSandbox] = (
        nullcontext(sandbox) if sandbox is not None else make_container(job_name)
    )
    test_nodes = fail_to_pass + pass_to_pass

    def baseline_collects() -> bool:
        with make_container(f"{job_name}-baseline") as baseline:
            baseline.setup(instance_id, test_nodes)
            return baseline.collects_tests(test_nodes, config.sandbox.eval_timeout)

    try:
        log.info("Episode start: task=%s stage=setup", instance_id)
        with container as box:
            if not fail_to_pass:
                raise TaskSetupError("No FAIL_TO_PASS nodes")
            box.setup(instance_id, test_nodes)
            solve_started = time.perf_counter()
            outcome.timings_s["setup"] = solve_started - started
            log.info("Episode stage: task=%s stage=solve setup_s=%.1f", instance_id, solve_started - started)
            swarm = _solve(problem, config, box, router)
            outcome.timings_s["solve"] = time.perf_counter() - solve_started
            outcome.submitted = swarm.orchestrator.status == "completed"
            outcome.turns = swarm.orchestrator.steps_taken
            outcome.max_prompt_tokens = swarm.orchestrator.usage.max_prompt_tokens
            failed = next(
                (agent for agent in [swarm.orchestrator, *swarm.assignments] if agent.infrastructure_error),
                None,
            )
            if failed is not None:
                raise RuntimeError(f"Rollout failed for {failed.agent_name}: {failed.error}")

            try:
                outcome.patch = box.capture_patch()
            except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
                outcome.patch_error = str(exc)
                raise

        eval_started = time.perf_counter()
        log.info(
            "Episode stage: task=%s stage=evaluate patch_bytes=%d", instance_id, len((outcome.patch or "").encode())
        )
        # Commands can change the image's Python and its packages in the agent container.
        # Grade the captured source patch in a second container with the stock environment.
        evaluator = make_container(f"{job_name}-eval") if sandbox is None else nullcontext(box)
        with evaluator as clean:
            if sandbox is None:
                clean.setup(instance_id, test_nodes)
                clean.apply_patch(outcome.patch)
            outcome.evaluation = clean.evaluate(
                eval_meta,
                config.sandbox.eval_timeout,
                f2p_only=f2p_only,
                baseline_collects=baseline_collects if sandbox is None and outcome.patch else None,
                patch_applied=bool(outcome.patch),
            )
        outcome.timings_s["evaluation"] = time.perf_counter() - eval_started
        if outcome.evaluation.infrastructure_error:
            raise RuntimeError(outcome.evaluation.reason)

        subagent_tokens = sum(agent.usage.total_tokens for agent in swarm.assignments)
        outcome.reward = training_reward(outcome.evaluation, swarm.orchestrator, config, subagent_tokens)
        outcome.reward_published = publish_outcome(outcome)
        if os.environ.get("AGL_ROLLOUT_URL") and not outcome.reward_published:
            raise RuntimeError("The gateway did not accept the episode reward")

        scores: list[float | None] = []
        if judge_address is not None and swarm.assignments:
            judge_started = time.perf_counter()
            scores = judge_assignments(problem, swarm.assignments, config, judge_address)
            outcome.timings_s["judge"] = time.perf_counter() - judge_started
            outcome.judged_assignments = sum(score is not None for score in scores)
            log.info(
                "Judge stage: assignments=%d scored=%d wall_s=%.2f",
                len(scores),
                outcome.judged_assignments,
                outcome.timings_s["judge"],
            )
        if router is not None and oracle_cfg.feedback == "episode":
            scores = [float(outcome.evaluation.resolved)] * len(swarm.assignments)
        if router is not None and outcome.reward_published:
            router.feedback(scores, swarm.assignments, resolved=outcome.evaluation.resolved)
    except Exception as exc:
        outcome.task_setup_failed = isinstance(exc, TaskSetupError)
        outcome.infrastructure_error = str(exc)
        raise
    finally:
        outcome.timings_s["rollout_wall"] = time.perf_counter() - started
        if router is not None:
            router.release()
        economy = rollout_metrics(outcome, swarm, router)
        if os.environ.get("AGL_ROLLOUT_URL"):
            post_event("episode_metrics", economy)
        evaluation = outcome.evaluation
        status = "solved" if evaluation and evaluation.resolved else "unsolved"
        if outcome.infrastructure_error is not None:
            status = "invalid"
        log.info(
            "done: task=%s status=%s submitted=%s reward=%s published=%s turns=%d delegations=%d "
            "policy_in=%d policy_out=%d subagent_in=%d subagent_out=%d wall_s=%.1f reason=%s",
            instance_id,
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
        write_episode_file(output_dir, outcome, config, swarm, router, economy)


def _solve(problem: str, config: Config, box: ContainerSandbox, router: ModelRouter | None) -> SwarmResult:
    timeout = config.sandbox.api_timeout
    subagent_connection = (
        nullcontext(None)
        if config.agent_mode == "single"
        else OpenAI(base_url=config.subagent.base_url, api_key=config.subagent_api_key, timeout=timeout, max_retries=3)
    )
    with (
        OpenAI(
            base_url=config.orchestrator_base_url, api_key=config.orchestrator_api_key, timeout=timeout, max_retries=3
        ) as client,
        subagent_connection as subagent_client,
    ):
        return Orchestrator(config, client, subagent_client, box, router=router).run(problem)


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


def judge_connection(config: Config) -> tuple[str, str]:
    if config.judge.base_url.strip():
        if not config.judge_api_key:
            raise ValueError("Set JUDGE_API_KEY for the separate judge.base_url endpoint.")
        return config.judge.base_url, config.judge_api_key
    return config.subagent.base_url, config.judge_api_key or config.subagent_api_key


def _judge_observations(result: AssignmentResult) -> dict[str, Any]:
    commands = [item for item in result.observations if item.tool == "bash"]
    reads = []
    if result.profile == "research":
        reads = [
            item.output
            for item in result.observations
            if item.tool in {"read_file", "search_code"} and item.exit_code == 0 and item.output != "No matches."
        ][-2:]

    share = _JUDGE_EVIDENCE_CHAR_CAP // max(1, len(reads) + len(commands))
    bash_results = []
    for item in commands:
        assert item.command is not None
        command = truncate_excerpt(item.command, "command", min(320, share // 2))
        bash_results.append(
            {
                "turn": item.turn,
                "command": command,
                "exit_code": item.exit_code,
                "output": truncate_excerpt(item.output, "output", min(400, share - len(command))),
            }
        )
    evidence = {"bash_results": bash_results}
    if result.profile == "research":
        evidence["source_evidence"] = [truncate_excerpt(text, "source", min(450, share)) for text in reads]
    return evidence


def evaluate_assignment(client: OpenAI, problem: str, result: AssignmentResult, config: Config) -> Judgment:
    settings = config.judge
    judgment = Judgment(model=settings.model)
    if result.assignment is None:
        judgment.error = "Missing task assignment metadata"
        return judgment
    evidence = {
        "original_issue": truncate_excerpt(problem, "issue", 1600),
        "profile": result.profile,
        "assignment": result.assignment.prompt,
        "report": truncate_excerpt(result.summary, "report", 700),
        "status": result.status,
        "error": result.error,
    }
    if result.assignment.context and result.assignment.context not in result.assignment.prompt:
        evidence["context"] = truncate_excerpt(result.assignment.context, "context", 500)
    if result.profile == "fix":
        evidence["step_patch"] = (
            truncate_excerpt(result.step_patch, "step_patch", _JUDGE_EVIDENCE_CHAR_CAP)
            if result.step_patch is not None
            else None
        )
    else:
        evidence["workspace_changed"] = None if result.step_patch is None else bool(result.step_patch)
    evidence.update(_judge_observations(result))
    t0 = time.perf_counter()
    try:
        response = client.chat.completions.create(
            messages=[
                {"role": "system", "content": JUDGE_PROMPT},
                {"role": "user", "content": json.dumps(evidence, ensure_ascii=False, separators=(",", ":"))},
            ],
            response_format={"type": "json_object"},
            **settings.request_kwargs(base_url=str(client.base_url)),
        )
        judgment.usage.add(response.usage, config.openrouter_prices.get(settings.model))
        choice = response.choices[0]
        judgment.response = choice.message.content or ""
        if choice.finish_reason != "stop" or choice.message.tool_calls:
            judgment.error = f"Incomplete judge response: {choice.finish_reason}"
        else:
            verdict = SemanticScore.model_validate_json(judgment.response)
            judgment.score, judgment.reason = verdict.score, verdict.reason
    except (APIError, ValidationError) as exc:
        judgment.error = str(exc)
    finally:
        judgment.latency_s = time.perf_counter() - t0

    if judgment.error:
        log.warning("Judge could not score %s: %s (took %.2fs)", result.agent_name, judgment.error, judgment.latency_s)
    else:
        log.info(
            "Judge %s evaluated %s in %.2fs (score=%s)",
            settings.model,
            result.agent_name,
            judgment.latency_s,
            judgment.score,
        )
    return judgment


def judge_assignments(
    problem: str,
    assignments: list[AssignmentResult],
    config: Config,
    address: tuple[str, str],
) -> list[float | None]:
    if not assignments:
        return []
    judge_url, judge_key = address
    scores: list[float | None] = []
    with (
        OpenAI(base_url=judge_url, api_key=judge_key, timeout=config.sandbox.api_timeout, max_retries=3) as client,
        ThreadPoolExecutor(max_workers=min(_JUDGE_CONCURRENCY, len(assignments))) as executor,
    ):
        futures = [executor.submit(evaluate_assignment, client, problem, result, config) for result in assignments]
        for result, future in zip(assignments, futures, strict=True):
            result.judgment = future.result()
            scores.append(result.judgment.score)
    return scores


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
