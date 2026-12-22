"""Score individual assignments for semantic ORACLE feedback."""

from __future__ import annotations

import json
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

from openai import APIError, OpenAI
from pydantic import ValidationError

from arbas.config import Config
from arbas.prompts import JUDGE_PROMPT
from arbas.source_view import truncate_excerpt
from arbas.types import AssignmentResult, Judgment, SemanticScore

log = logging.getLogger(__name__)

_JUDGE_CONCURRENCY = 4
_JUDGE_EVIDENCE_CHAR_CAP = 3000


def judge_connection(config: Config) -> tuple[str, str]:
    if config.judge.base_url.strip():
        if not config.judge_api_key:
            raise ValueError("Set JUDGE_API_KEY for the separate judge.base_url endpoint.")
        return config.judge.base_url, config.judge_api_key
    return config.subagent.base_url, config.judge_api_key or config.subagent_api_key


def _judge_observations(result: AssignmentResult) -> dict[str, Any]:
    commands = [item for item in result.observations if item.tool == "bash" and item.command is not None]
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


def _judge_evidence(problem: str, result: AssignmentResult) -> dict[str, Any] | None:
    if result.assignment is None:
        return None
    evidence: dict[str, Any] = {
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
    return evidence


def evaluate_assignment(client: OpenAI, problem: str, result: AssignmentResult, config: Config) -> Judgment:
    settings = config.judge
    evidence = _judge_evidence(problem, result)
    if evidence is None:
        return Judgment(model=settings.model, error="Missing task assignment metadata")

    judgment = Judgment(model=settings.model)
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
