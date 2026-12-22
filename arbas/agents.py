from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from typing import TYPE_CHECKING, Any, TypeGuard

from openai import APIError, OpenAI
from openai.types.chat import ChatCompletionMessageFunctionToolCall, ChatCompletionMessageToolCallUnion
from openai.types.chat.chat_completion import Choice
from pydantic import ValidationError

from .config import Config
from .models import PolicySession, assistant_message, context_limit_error, generate_worker_response
from .prompts import (
    ORCHESTRATOR_PROMPT,
    PROFILE_PROMPTS,
    SINGLE_AGENT_PROMPT,
    SUBAGENT_PROMPT,
)
from .source_view import truncate_excerpt
from .types import (
    AgentRunResult,
    AgentSpec,
    AssignmentResult,
    AssignTaskArgs,
    ModelSettings,
    SummaryArgs,
    SwarmResult,
    TaskAssignment,
)
from .workspace import WorkspaceBatch, execute_workspace_calls, tool_schema, validation_error, workspace_tools

if TYPE_CHECKING:
    from arbas.routing.oracle import ModelRouter
    from arbas.sandbox import ContainerSandbox

log = logging.getLogger(__name__)


def solve(problem: str, config: Config, sandbox: ContainerSandbox, router: ModelRouter | None = None) -> SwarmResult:
    """Run one policy in an already prepared workspace. The caller owns patch capture and grading."""
    timeout = config.sandbox.api_timeout
    with OpenAI(
        base_url=config.orchestrator_base_url, api_key=config.orchestrator_api_key, timeout=timeout, max_retries=3
    ) as client:
        if config.agent_mode == "single":
            return SingleAgent(config, client, sandbox).run(problem)

        with OpenAI(
            base_url=config.subagent.base_url, api_key=config.subagent_api_key, timeout=timeout, max_retries=3
        ) as worker:
            return Orchestrator(config, client, worker, sandbox, router).run(problem)


def _finalize_run(result: AgentRunResult, started: float) -> None:
    if result.status != "completed":
        result.summary = f"Stopped: {result.error or 'step limit reached'}."
    result.duration_s = time.perf_counter() - started


def _record_workspace_batch(result: AgentRunResult, batch: WorkspaceBatch) -> None:
    for error in batch.errors:
        result.tool_error(error)
    for reply in batch.replies:
        result.tool_reply(reply.call_id, reply.text)
    if batch.infrastructure_error is not None:
        result.status = "failed"
        result.error = batch.infrastructure_error
        result.infrastructure_error = True


def _facts(report: AssignmentResult, number: int) -> dict[str, Any]:
    commands = [item for item in report.observations if item.command is not None]
    last_failure = next((item for item in reversed(commands) if item.exit_code), None)
    recent = commands[-3:]
    if last_failure is not None and all(item is not last_failure for item in recent):
        recent.insert(0, last_failure)
    locations = dict.fromkeys(location[:180] for item in report.observations for location in item.locations[:4])
    facts = {
        "id": number,
        "profile": report.profile,
        "status": report.status,
        "summary": truncate_excerpt(report.summary, "summary", 1200),
        "changes": (report.step_diff_stat or "")[:400],
        "files": list(locations)[-12:],
        "commands": [
            {
                "command": truncate_excerpt(item.command or "", "command", 180),
                "exit_code": item.exit_code,
                "output": truncate_excerpt(item.output, "output", 300),
            }
            for item in recent
        ],
    }
    edit = next((item for item in reversed(report.observations) if item.tool == "edit_file"), None)
    if edit and edit.exit_code:
        facts["edit_error"] = edit.output[:240]
    if report.error:
        facts["error"] = report.error[:300]
    return facts


def _assignment_message(
    problem: str,
    assignment: TaskAssignment,
    selected: list[dict[str, Any]] | None,
    workspace_files: list[str] | None,
    workspace_diff_stat: str,
) -> str:
    payload: dict[str, Any] = {
        "original_issue": problem,
        "assignment": assignment.prompt,
    }
    if selected:
        payload["prior_results"] = selected
    elif assignment.context:
        payload["context"] = assignment.context
    if workspace_files is not None:
        payload["workspace_files"] = workspace_files[:8]
        if len(workspace_files) > 8:
            payload["other_changed_files"] = len(workspace_files) - 8
    if workspace_diff_stat:
        payload["workspace_diff_stat"] = workspace_diff_stat
    return json.dumps(payload, ensure_ascii=False)


def _function_calls(
    calls: list[ChatCompletionMessageToolCallUnion], result: AgentRunResult
) -> TypeGuard[list[ChatCompletionMessageFunctionToolCall]]:
    if all(call.type == "function" for call in calls):
        return True
    result.tool_error("unknown_tool")
    for call in calls:
        result.tool_reply(call.id, "Use only the provided function tools. No tools executed.")
    return False


def _policy_turn(session: PolicySession, result: AgentRunResult, *, reporting: bool = False) -> Choice | None:
    try:
        response = session.generate(result.messages, reporting=reporting)
    except APIError as exc:
        result.status, result.error = "failed", str(exc)
        result.infrastructure_error = not context_limit_error(exc)
        return None

    result.record_response(response)
    choice = response.choices[0]
    result.messages.append(assistant_message(choice))
    if choice.finish_reason not in ("stop", "tool_calls"):
        result.status, result.error = "failed", f"Incomplete response: {choice.finish_reason}"
        return None
    if error := session.advance(response, len(result.messages)):
        result.status, result.error = "failed", error
        result.infrastructure_error = True
        return None

    return choice


class SingleAgent:
    def __init__(self, config: Config, client: OpenAI, sandbox: ContainerSandbox) -> None:
        self.config = config
        self.client = client
        self.sandbox = sandbox

    def run(self, problem: str) -> SwarmResult:
        started = time.perf_counter()
        tools = workspace_tools(editable=True)
        tool_names = tuple(tool["function"]["name"] for tool in tools)
        max_turns = self.config.single_max_turns
        prompt = SINGLE_AGENT_PROMPT + f"\nAvailable turns including the final report: {max_turns}."
        result = AgentRunResult(
            agent_name="single",
            model=self.config.orchestrator.model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": problem},
            ],
        )
        session = PolicySession(self.client, self.config, tools)
        corrected_format = False
        for turn in range(max_turns):
            reporting = turn == max_turns - 1
            if reporting:
                result.messages.append({"role": "user", "content": _FINAL_REPORT})
            choice = _policy_turn(session, result, reporting=reporting)
            if choice is None:
                break
            calls = choice.message.tool_calls
            if not calls:
                error = _response_format_error(choice, tool_names)
                if not error:
                    result.status, result.summary = "completed", (choice.message.content or "").strip()
                    break
                result.tool_error(error)
                if corrected_format or reporting:
                    result.status, result.error = "failed", _format_error_message(error, "policy")
                    break
                corrected_format = True
                result.messages.append({"role": "user", "content": _FORMAT_CORRECTION})
                continue

            if reporting:
                result.tool_error("unexpected_call")
                result.status, result.error = "failed", "Tool call returned during final report"
                break
            if not _function_calls(calls, result):
                continue
            batch = execute_workspace_calls(
                calls,
                tool_names,
                self.sandbox,
                self.config.sandbox,
                turn=result.steps_taken,
                turns_remaining=max_turns - result.steps_taken - 1,
            )
            _record_workspace_batch(result, batch)
            if result.infrastructure_error:
                break

        _finalize_run(result, started)
        return SwarmResult(orchestrator=result, assignments=[])


class Orchestrator:
    def __init__(
        self,
        config: Config,
        client: OpenAI,
        subagent_client: OpenAI,
        sandbox: ContainerSandbox,
        router: ModelRouter | None = None,
    ) -> None:
        self.config = config
        self.client = client
        self.subagent_client = subagent_client
        self.sandbox = sandbox
        self.router = router
        self.assignments: list[AssignmentResult] = []
        self._workspace_files: list[str] | None = None

    def run(self, problem: str) -> SwarmResult:
        started = time.perf_counter()
        self.assignments = []
        self._workspace_files = None
        result = AgentRunResult(
            agent_name="orchestrator",
            model=self.config.orchestrator.model,
            messages=[
                {"role": "system", "content": ORCHESTRATOR_PROMPT},
                {"role": "user", "content": problem},
            ],
        )
        session = PolicySession(self.client, self.config, ORCHESTRATOR_TOOLS)
        corrected_format = False
        for _ in range(self.config.orchestrator.max_turns):
            choice = _policy_turn(session, result)
            if choice is None:
                break
            calls = choice.message.tool_calls
            if not calls:
                error = _response_format_error(choice, ("assign_task", "submit"))
                result.tool_error(error or "missing_tool")
                if corrected_format:
                    result.status = "failed"
                    result.error = _format_error_message(error, "policy") if error else "Expected assign_task or submit"
                    break
                corrected_format = True
                result.messages.append(
                    {"role": "user", "content": "Use the tool interface to call assign_task or submit."}
                )
                continue
            if not _function_calls(calls, result):
                continue
            self._execute_tool_calls(problem, result, calls)
            if result.submission or result.infrastructure_error:
                break

        _finalize_run(result, started)
        return SwarmResult(orchestrator=result, assignments=self.assignments)

    def _execute_tool_calls(
        self, problem: str, result: AgentRunResult, calls: list[ChatCompletionMessageFunctionToolCall]
    ) -> None:
        if len(calls) != 1:
            result.tool_error("multiple_calls")
            for call in calls:
                result.tool_reply(call.id, "Call one tool at a time and read its result.")
            return
        call = calls[0]
        if call.function.name == "submit":
            self._submit(call, result)
        elif call.function.name == "assign_task":
            self._delegate(problem, call, result)
        else:
            result.tool_error("unknown_tool")
            result.tool_reply(call.id, "Use assign_task or submit.")

    def _submit(self, call: ChatCompletionMessageFunctionToolCall, result: AgentRunResult) -> None:
        try:
            submission = SummaryArgs.model_validate_json(call.function.arguments)
        except ValidationError as exc:
            result.tool_error("invalid_arguments")
            result.tool_reply(call.id, validation_error(exc))
            return
        if not self._workspace_files:
            result.tool_error("empty_patch")
            result.tool_reply(call.id, "No patch. Assign fix to implement the change.")
            return
        result.submission = submission
        result.status, result.summary = "completed", submission.summary

    def _delegate(self, problem: str, call: ChatCompletionMessageFunctionToolCall, result: AgentRunResult) -> None:
        try:
            args = AssignTaskArgs.model_validate_json(call.function.arguments)
        except ValidationError as exc:
            result.tool_error("invalid_arguments")
            result.tool_reply(call.id, f"Invalid assign_task arguments: {validation_error(exc)}")
            return

        ids = args.context_from
        if len(set(ids)) != len(ids) or any(i < 1 or i > len(self.assignments) for i in ids):
            result.tool_error("invalid_arguments")
            result.tool_reply(call.id, "Use distinct result IDs from earlier assignments.")
            return

        log.info("Delegation start: turn=%d profile=%s", result.steps_taken, args.profile)
        started = time.perf_counter()
        report = self.assign_task(problem, args, turn=result.steps_taken)
        log.info(
            "Delegation done: turn=%d profile=%s status=%s worker_turns=%d in=%d out=%d wall_s=%.1f",
            result.steps_taken,
            args.profile,
            report.status,
            report.steps_taken,
            report.usage.prompt_tokens,
            report.usage.completion_tokens,
            time.perf_counter() - started,
        )
        if report.infrastructure_error:
            result.status, result.error = "failed", report.error
            result.infrastructure_error = True
        facts = _facts(report, len(self.assignments))
        facts["workspace_files"] = (self._workspace_files or [])[:8]
        result.tool_reply(call.id, json.dumps(facts, ensure_ascii=False))

    def assign_task(self, problem: str, args: AssignTaskArgs, *, turn: int) -> AssignmentResult:
        profile = args.profile
        agent_name = f"{profile}_{len(self.assignments) + 1}"
        spec = AgentSpec(name=agent_name, profile=profile, system_prompt=PROFILE_PROMPTS[profile])
        selected = [_facts(self.assignments[i - 1], i) for i in args.context_from]
        assignment = TaskAssignment(
            agent_name=agent_name,
            prompt=args.prompt,
            context_from=args.context_from,
            context="\n".join(report["summary"] for report in selected),
        )
        try:
            before, self._workspace_files = self.sandbox.snapshot_tree()
            workspace_diff_stat = (
                self.sandbox.diff_stat("HEAD", before, "--stat-width=100", "--stat-count=3")
                if self._workspace_files
                else ""
            )
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            result = AssignmentResult(
                agent_name=agent_name,
                profile=profile,
                model=self.config.subagent.model,
                assignment=assignment,
                status="failed",
                error=f"Cannot snapshot source state before {agent_name}: {exc}",
                infrastructure_error=True,
            )
            self.assignments.append(result)
            return result

        settings = self.config.subagent
        if self.router is not None:
            settings = self.router.select(
                problem,
                spec,
                assignment,
                self.config.subagent,
                turn=turn,
                previous_assignments=self.assignments,
                workspace_files=self._workspace_files,
                prior_results=json.dumps(selected, ensure_ascii=False) if selected else "",
            )

        worker = SubAgent(spec, self.subagent_client, self.config, self.sandbox)
        try:
            result = worker.execute(
                problem,
                assignment,
                settings,
                workspace_files=self._workspace_files,
                workspace_diff_stat=workspace_diff_stat,
                selected=selected,
            )
        except BaseException:
            if profile != "fix":
                after, _ = self.sandbox.snapshot_tree()
                if after != before:
                    self.sandbox.restore_tree(before, after)
            raise

        self._capture_changes(before, result)
        self.assignments.append(result)
        return result

    def _capture_changes(self, before: str, result: AssignmentResult) -> None:
        try:
            after, files = self.sandbox.snapshot_tree()
            if result.profile != "fix" and after != before:
                files = self.sandbox.restore_tree(before, after)
                after = before
                result.status = "failed"
                result.error = "Read-only assignment changed source files. Source changes were reverted."
            result.step_diff_stat, result.step_patch = self.sandbox.diff_trees(before, after)
            self._workspace_files = files
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            result.status, result.error = "failed", f"Cannot verify source state after {result.agent_name}: {exc}"
            result.infrastructure_error = True


class SubAgent:
    def __init__(self, spec: AgentSpec, client: OpenAI, config: Config, sandbox: ContainerSandbox) -> None:
        self.spec = spec
        self.client = client
        self.config = config
        self.sandbox = sandbox

    def execute(
        self,
        problem: str,
        assignment: TaskAssignment,
        settings: ModelSettings,
        workspace_files: list[str] | None = None,
        *,
        workspace_diff_stat: str = "",
        selected: list[dict[str, Any]] | None = None,
    ) -> AssignmentResult:
        started = time.perf_counter()
        message = _assignment_message(problem, assignment, selected, workspace_files, workspace_diff_stat)
        prompt = SUBAGENT_PROMPT + "\n" + self.spec.system_prompt
        result = AssignmentResult(
            agent_name=self.spec.name,
            model=settings.model,
            assignment=assignment,
            profile=self.spec.profile,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": message},
            ],
        )
        self._run_steps(result, settings)
        _finalize_run(result, started)
        return result

    def _run_steps(self, result: AssignmentResult, settings: ModelSettings) -> None:
        tools = workspace_tools(editable=self.spec.profile == "fix")
        tool_names = tuple(tool["function"]["name"] for tool in tools)
        tools.append(tool_schema("finish", SummaryArgs, "End this assignment with a brief summary. Call alone."))

        max_steps = self.config.subagent.max_steps_for(self.spec.profile)
        used_length_recovery = False
        corrected_format = False
        price = self.config.openrouter_prices.get(settings.model)
        for step in range(max_steps):
            try:
                response = generate_worker_response(self.client, settings, result.messages, tools)
            except APIError as exc:
                result.status, result.error = "failed", str(exc)
                result.infrastructure_error = True
                break

            result.record_response(response, price)
            choice = response.choices[0]
            if choice.finish_reason == "length" and not used_length_recovery and step < max_steps - 1:
                used_length_recovery = True
                # The cutoff can leave partial tool calls that have no result to send back.
                result.messages.append({"role": "user", "content": "Output limit reached. Make one short tool call."})
                continue

            result.messages.append(assistant_message(choice))
            if choice.finish_reason not in ("stop", "tool_calls"):
                result.status, result.error = "failed", f"Incomplete response: {choice.finish_reason}"
                break

            calls = choice.message.tool_calls
            if not calls:
                error = _response_format_error(choice, (*tool_names, "finish"))
                result.tool_error(error or "missing_tool")
                if corrected_format:
                    result.status = "failed"
                    result.error = _format_error_message(error, "worker") if error else "Expected a tool call or finish"
                    break
                corrected_format = True
                result.messages.append({"role": "user", "content": "Use the tool interface or call finish."})
                continue
            if not _function_calls(calls, result):
                continue
            if any(call.function.name == "finish" for call in calls):
                self._finish(result, calls)
                if result.status == "completed":
                    break
                continue
            batch = execute_workspace_calls(
                calls, tool_names, self.sandbox, self.config.sandbox, turn=result.steps_taken
            )
            _record_workspace_batch(result, batch)
            result.observations.extend(reply.observation for reply in batch.replies if reply.observation is not None)
            if result.infrastructure_error:
                break

    @staticmethod
    def _finish(result: AssignmentResult, calls: list[ChatCompletionMessageFunctionToolCall]) -> None:
        if len(calls) != 1:
            result.tool_error("multiple_calls")
            for call in calls:
                result.tool_reply(call.id, "Call finish alone. No tools executed.")
            return
        call = calls[0]
        try:
            result.summary = SummaryArgs.model_validate_json(call.function.arguments).summary
        except ValidationError as exc:
            result.tool_error("invalid_arguments")
            result.tool_reply(call.id, validation_error(exc))
            return
        result.status = "completed"


_FORMAT_CORRECTION = (
    "The previous reply was empty or contained a tool call in plain text. "
    "Use the tool interface if a tool is needed and available, or return a nonempty final report."
)
_FINAL_REPORT = (
    "Your action budget is exhausted. Return a short final report without tool calls. "
    "Include findings, changed files, checks actually run, and any remaining work."
)

_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.S)


ORCHESTRATOR_TOOLS = [
    tool_schema("assign_task", AssignTaskArgs, "Delegate one concrete assignment. Reference earlier reports by ID."),
    tool_schema("submit", SummaryArgs, "Submit the current patch for independent evaluation and end this episode."),
]


def _response_format_error(choice: Choice, tool_names: tuple[str, ...]) -> str | None:
    if _unparsed_call(choice, tool_names):
        return "unrecognized_call"
    if not (choice.message.content or "").strip():
        return "empty_response"
    return None


def _format_error_message(error: str, role: str) -> str:
    if error == "unrecognized_call":
        return "Tool call was returned as unparsed text"
    return f"Empty {role} response"


def _unparsed_call(choice: Choice, tool_names: tuple[str, ...]) -> bool:
    """Detect malformed tool calls emitted as plain text when upstream tool parsing misses them."""
    if choice.finish_reason == "tool_calls":
        return True
    content = choice.message.content or ""
    if "<tool_call>" in content or "<function=" in content:
        return True
    visible = _THINK_BLOCK_RE.sub("", content)
    if "</think>" in visible:
        visible = visible.split("</think>")[-1]
    names = "|".join(re.escape(name) for name in tool_names)
    return bool(re.search(rf"(?m)(?:^|\s)(?:{names})\s*\(", visible))
