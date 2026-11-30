from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from typing import TYPE_CHECKING, Any

from openai import APIError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletion
from pydantic import BaseModel, ValidationError

from .config import Config
from .prompts import ORCHESTRATOR_PROMPT, PROFILE_PROMPTS, SUBAGENT_PROMPT
from .sandbox import ContainerSandbox, render_observation
from .types import (
    AgentRunResult,
    AgentSpec,
    AssignmentResult,
    AssignTaskArgs,
    BashArgs,
    EditFileArgs,
    ModelSettings,
    Profile,
    ReadFileArgs,
    SwarmResult,
    TaskAssignment,
)

if TYPE_CHECKING:
    from .oracle import ModelRouter

log = logging.getLogger(__name__)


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
        self._prev_tree: str | None = None
        self._workspace_files: list[str] | None = None

    def assign_task(self, problem: str, profile: Profile, prompt: str, context: str = "") -> AssignmentResult:
        agent_name = f"{profile}_{len(self.assignments) + 1}"
        spec = AgentSpec(name=agent_name, profile=profile, system_prompt=PROFILE_PROMPTS[profile])
        worker = SubAgent(spec, self.subagent_client, self.config, self.sandbox)
        assignment = TaskAssignment(agent_name=agent_name, prompt=prompt, context=context)
        settings = (
            self.router.select(problem, spec, assignment, self.config.subagent)
            if self.router is not None
            else self.config.subagent
        )
        result = worker.execute(problem, assignment, settings, workspace_files=self._workspace_files)
        after_tree, self._workspace_files = _try_snapshot_tree(self.sandbox, f"after {agent_name}")
        if self._prev_tree is not None and after_tree is not None:
            result.step_diff_stat, result.step_patch = _try_diff_trees(
                self.sandbox, self._prev_tree, after_tree, agent_name
            )
        else:
            result.step_diff_stat, result.step_patch = None, None
        self._prev_tree = after_tree
        self.assignments.append(result)
        return result

    def run(self, problem: str) -> SwarmResult:
        started = time.perf_counter()
        self._prev_tree, self._workspace_files = _try_snapshot_tree(self.sandbox, "initial")
        result = AgentRunResult(
            agent_name="orchestrator",
            model=self.config.orchestrator.model,
            messages=[
                {"role": "system", "content": ORCHESTRATOR_PROMPT},
                {"role": "user", "content": problem},
            ],
        )
        prefix: list[int] | None = [] if self.config.orchestrator.preserve_token_history else None
        new_messages_start = 0
        for _ in range(self.config.orchestrator.max_turns):
            try:
                response = _query(
                    self.client,
                    self.config.orchestrator,
                    result,
                    ORCHESTRATOR_TOOLS,
                    self.config.sandbox.gateway_wait_s,
                    parallel_tool_calls=False,
                    message_start=new_messages_start,
                    prompt_prefix_token_ids=prefix,
                )
            except APIError as exc:
                result.status, result.error = "failed", str(exc)
                break

            choice = response.choices[0]
            if choice.finish_reason not in ("stop", "tool_calls"):
                result.status, result.error = "failed", f"Incomplete response: {choice.finish_reason}"
                break

            if prefix is not None:
                prompt = getattr(response, "prompt_token_ids", None)
                completion = getattr(choice, "token_ids", None)
                if prompt is None or completion is None:
                    result.status, result.error = "failed", "Gateway response omitted prompt or completion token IDs"
                    break
                prefix = prompt + completion
                new_messages_start = len(result.messages)

            message = choice.message
            if message.tool_calls:
                self._execute_tool_calls(problem, result, message.tool_calls)
            elif _unparsed_call(choice, ("assign_task",)):
                _tool_error(result, "unrecognized_call")
                result.messages.append({"role": "user", "content": TOOL_RETRY})
            elif (message.content or "").strip():
                result.status, result.summary = "completed", message.content
                result.duration_s = time.perf_counter() - started
                return SwarmResult(orchestrator=result, assignments=self.assignments)
            else:
                result.messages.append({"role": "user", "content": "Continue delegating or provide a final answer."})

        result.summary = f"Stopped: {result.error or 'step limit reached'}."
        result.duration_s = time.perf_counter() - started
        return SwarmResult(orchestrator=result, assignments=self.assignments)

    def _execute_tool_calls(self, problem: str, result: AgentRunResult, calls: list[Any]) -> None:
        if len(calls) != 1:
            _tool_error(result, "multiple_calls")
            for call in calls:
                _tool_reply(result, call, "Call one tool at a time and read its result.")
            return
        call = calls[0]
        if call.function.name != "assign_task":
            _tool_error(result, "unknown_tool")
            _tool_reply(result, call, "Only assign_task is available.")
            return
        try:
            args = AssignTaskArgs.model_validate_json(call.function.arguments)
        except ValidationError as exc:
            _tool_error(result, "invalid_arguments")
            _tool_reply(result, call, f"Invalid arguments: {exc}")
            return
        report = self.assign_task(problem, args.profile, args.prompt, args.context)
        output = {
            "agent_name": report.agent_name,
            "profile": args.profile,
            "status": report.status,
            "step_diff_stat": report.step_diff_stat,
            "workspace_files": self._workspace_files,
            "summary": report.summary,
            "error": report.error,
        }
        _tool_reply(result, call, json.dumps(output, ensure_ascii=False))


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
    ) -> AssignmentResult:
        started = time.perf_counter()
        tool_names = tuple(_WORKER_TOOLS) if self.spec.profile == "fix" else ("read_file", "bash")
        tools = [_tool_schema(name, *_WORKER_TOOLS[name]) for name in tool_names]
        payload: dict[str, Any] = {
            "original_issue": problem,
            "assignment": assignment.prompt,
            "context": assignment.context,
        }
        if workspace_files is not None:
            payload["workspace_files"] = workspace_files

        result = AssignmentResult(
            agent_name=self.spec.name,
            model=settings.model,
            assignment=assignment,
            messages=[
                {"role": "system", "content": SUBAGENT_PROMPT + "\n" + self.spec.system_prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        max_steps = self.config.subagent.max_steps
        for step in range(max_steps):
            reporting = step == max_steps - 1
            if reporting:
                result.messages.append(
                    {
                        "role": "user",
                        "content": (
                            "Your action budget is exhausted. Return your final report now, without tool calls. "
                            "Summarize findings, file changes, checks actually run and unfinished work "
                            "from this conversation."
                        ),
                    }
                )
            try:
                response = _query(
                    self.client,
                    settings,
                    result,
                    [] if reporting else tools,
                    parallel_tool_calls=not reporting,
                )
            except APIError as exc:
                result.status, result.error = "failed", str(exc)
                break

            choice = response.choices[0]
            if choice.finish_reason not in ("stop", "tool_calls"):
                result.status, result.error = "failed", f"Incomplete response: {choice.finish_reason}"
                break

            message = choice.message
            if reporting and message.tool_calls:
                _tool_error(result, "unexpected_call")
                result.error = "Tool call returned during final report"
                break
            if message.tool_calls:
                self._execute_tool_calls(result, message.tool_calls, tool_names)
            elif _unparsed_call(choice, tool_names):
                _tool_error(result, "unrecognized_call")
                result.messages.append({"role": "user", "content": TOOL_RETRY})
            elif (message.content or "").strip():
                result.status = "completed"
                result.summary = message.content
                result.duration_s = time.perf_counter() - started
                return result
            else:
                result.messages.append({"role": "user", "content": "Provide a nonempty final report or use a tool."})

        result.summary = f"Stopped: {result.error or 'step limit reached'}."
        result.duration_s = time.perf_counter() - started
        return result

    def _execute_tool_calls(self, result: AssignmentResult, calls: list[Any], tool_names: tuple[str, ...]) -> None:
        if len(calls) > 1 and (
            len(calls) > _MAX_READ_BATCH or any(call.function.name != "read_file" for call in calls)
        ):
            _tool_error(result, "multiple_calls")
            message = f"Only read_file may be batched (up to {_MAX_READ_BATCH} per turn)."
            for call in calls:
                _tool_reply(result, call, message + " Call other tools one at a time.")
            return

        for call in calls:
            self._execute_single_call(result, call, tool_names)

    def _execute_single_call(self, result: AssignmentResult, call: Any, tool_names: tuple[str, ...]) -> None:
        name = call.function.name
        if name not in tool_names:
            _tool_error(result, "unknown_tool")
            _tool_reply(result, call, f"Unknown tool {name!r}; available tools: {', '.join(tool_names)}.")
            return

        arguments, _ = _WORKER_TOOLS[name]
        try:
            args = arguments.model_validate_json(call.function.arguments)
        except ValidationError as exc:
            _tool_error(result, "invalid_arguments")
            _tool_reply(result, call, f"Invalid arguments: {exc}")
            return

        if isinstance(args, ReadFileArgs):
            output, rc = self.sandbox.read_file(
                args.path, args.start_line, args.end_line, max_chars=self.config.sandbox.obs_char_cap
            )
        elif isinstance(args, EditFileArgs):
            output, rc = self.sandbox.edit_file(args.path, args.old_str, args.new_str)
        else:
            output, rc = self.sandbox.run_bash(args.command, self.config.sandbox.cmd_timeout)
            output = f"Command: {args.command}\n" + render_observation(rc, output, self.config.sandbox.obs_char_cap)

        if rc != 0:
            _tool_error(result, "command_failed")
        _tool_reply(result, call, output)


_MAX_READ_BATCH = 4

_WORKER_TOOLS = {
    "read_file": (
        ReadFileArgs,
        f"Read numbered lines from a repository file. Batch up to {_MAX_READ_BATCH} reads per turn.",
    ),
    "edit_file": (
        EditFileArgs,
        "Replace a unique block, or create a file when old_str is empty. Call one edit_file at a time.",
    ),
    "bash": (
        BashArgs,
        "Run one shell command for repository search or tests.",
    ),
}
TOOL_RETRY = "Your tool call could not be read. Retry one tool call with its required arguments."
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.S)


def _tool_schema(name: str, arguments: type[BaseModel], description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": arguments.model_json_schema()},
    }


ORCHESTRATOR_TOOLS = [
    _tool_schema("assign_task", AssignTaskArgs, "Assign one focused task and wait for the worker's report."),
]


def _gateway_retry_delay(exc: RateLimitError) -> float | None:
    """Return retry delay in seconds when ``agl-server`` returns ``X-Agl-Paused: true`` during weight sync."""
    headers = exc.response.headers
    if headers.get("x-agl-paused", "").lower() != "true":
        return None
    try:
        delay = float(headers.get("retry-after", "5"))
    except ValueError:
        return 5.0
    return delay if delay > 0 else 5.0


def _query(
    client: OpenAI,
    settings: ModelSettings,
    result: AgentRunResult,
    tools: list[dict[str, Any]],
    gateway_wait: float = 0,
    *,
    parallel_tool_calls: bool = False,
    message_start: int = 0,
    prompt_prefix_token_ids: list[int] | None = None,
) -> ChatCompletion:
    request = settings.request_kwargs()
    if tools:
        request.update(tools=tools, parallel_tool_calls=parallel_tool_calls)
    if prompt_prefix_token_ids:
        request.setdefault("extra_body", {})["prompt_prefix_token_ids"] = prompt_prefix_token_ids

    messages = result.messages[message_start:]
    started = time.monotonic()
    while True:
        try:
            response = client.chat.completions.create(messages=messages, **request)
            break
        except RateLimitError as exc:
            delay = _gateway_retry_delay(exc)
            remaining = gateway_wait - (time.monotonic() - started)
            if delay is None or remaining <= 0:
                raise
            time.sleep(min(delay, remaining))
    result.usage.add(response.usage)
    result.steps_taken += 1
    choice = response.choices[0]
    result.messages.append(
        choice.message.model_dump(
            mode="json",
            exclude_none=True,
            include={"role", "content", "tool_calls", "reasoning", "reasoning_content", "reasoning_details"},
        )
    )
    return response


def _tool_reply(result: AgentRunResult, call: Any, output: str) -> None:
    result.messages.append({"role": "tool", "tool_call_id": call.id, "content": output})


def _tool_error(result: AgentRunResult, kind: str) -> None:
    result.tool_errors[kind] = result.tool_errors.get(kind, 0) + 1


def _unparsed_call(choice: Any, tool_names: tuple[str, ...]) -> bool:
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


def _try_snapshot_tree(sandbox: ContainerSandbox, stage: str) -> tuple[str | None, list[str] | None]:
    try:
        return sandbox.snapshot_tree()
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        log.warning("Could not snapshot workspace %s: %s", stage, exc)
        return None, None


def _try_diff_trees(
    sandbox: ContainerSandbox, before_tree: str, after_tree: str, agent_name: str
) -> tuple[str | None, str | None]:
    try:
        return sandbox.diff_trees(before_tree, after_tree)
    except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
        log.warning("Could not diff workspace trees for %s: %s", agent_name, exc)
        return None, None
