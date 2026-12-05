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

from .config import Config, SandboxSettings
from .prompts import ORCHESTRATOR_PROMPT, PROFILE_PROMPTS, SINGLE_AGENT_PROMPT, SUBAGENT_PROMPT
from .sandbox import ContainerSandbox, render_observation, truncate_excerpt
from .types import (
    AgentRunResult,
    AgentSpec,
    AssignmentResult,
    AssignTaskArgs,
    BashArgs,
    EditFileArgs,
    FindFilesArgs,
    ModelSettings,
    ReadFileArgs,
    SearchCodeArgs,
    SwarmResult,
    TaskAssignment,
    WorkspaceObservation,
    is_openrouter,
)

if TYPE_CHECKING:
    from .oracle import ModelRouter

log = logging.getLogger(__name__)


class Orchestrator:
    def __init__(
        self,
        config: Config,
        client: OpenAI,
        subagent_client: OpenAI | None,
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

    def assign_task(self, problem: str, args: AssignTaskArgs, *, turn: int) -> AssignmentResult:
        assert self.subagent_client is not None
        profile = args.profile
        agent_name = f"{profile}_{len(self.assignments) + 1}"
        spec = AgentSpec(name=agent_name, profile=profile, system_prompt=PROFILE_PROMPTS[profile])
        worker = SubAgent(spec, self.subagent_client, self.config, self.sandbox)
        assignment = TaskAssignment(agent_name=agent_name, prompt=args.prompt, context=args.context)
        settings = (
            self.router.select(
                problem,
                spec,
                assignment,
                self.config.subagent,
                turn=turn,
                previous_assignments=self.assignments,
                workspace_files=self._workspace_files,
            )
            if self.router is not None
            else self.config.subagent
        )
        result = worker.execute(
            problem,
            assignment,
            settings,
            workspace_files=self._workspace_files,
            prior_progress=self._prior_progress(),
        )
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

    def _prior_progress(self) -> list[dict[str, Any]]:
        return [
            {
                "profile": report.profile,
                "status": report.status,
                "summary": report.summary[:450],
            }
            for report in self.assignments[-2:]
        ]

    def run(self, problem: str) -> SwarmResult:
        started = time.perf_counter()
        single = self.config.agent_mode == "single"
        if not single:
            self._prev_tree, self._workspace_files = _try_snapshot_tree(self.sandbox, "initial")
        tool_names = tuple(_WORKER_TOOLS) if single else ("assign_task",)
        tools = [_tool_schema(name, *_WORKER_TOOLS[name]) for name in tool_names] if single else ORCHESTRATOR_TOOLS
        max_turns = self.config.single_max_turns if single else self.config.orchestrator.max_turns
        if single:
            prompt = f"{SINGLE_AGENT_PROMPT}\nTotal turns available: {max_turns}. Report within that budget."
        else:
            prompt = f"{ORCHESTRATOR_PROMPT}\nDelegations available: {max_turns - 1}. Report on a separate turn."
        result = AgentRunResult(
            agent_name="single" if single else "orchestrator",
            model=self.config.orchestrator.model,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": problem},
            ],
        )
        prefix: list[int] | None = [] if self.config.orchestrator.preserve_token_history else None
        new_messages_start = 0
        for turn in range(max_turns):
            reporting = not single and turn == max_turns - 1
            if reporting:
                result.messages.append({"role": "user", "content": _FINAL_REPORT})
            try:
                response = _query(
                    self.client,
                    self.config.orchestrator,
                    result,
                    [] if reporting else tools,
                    self.config.sandbox.gateway_wait_s,
                    parallel_tool_calls=single,
                    message_start=new_messages_start,
                    prompt_prefix_token_ids=prefix,
                )
            except APIError as exc:
                result.status, result.error = "failed", str(exc)
                result.infrastructure_error = True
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
                    result.infrastructure_error = True
                    break
                prefix = prompt + completion
                new_messages_start = len(result.messages)

            message = choice.message
            if message.tool_calls:
                if reporting:
                    _tool_error(result, "unexpected_call")
                    result.error = "Tool call returned during final report"
                    break
                if single:
                    _execute_workspace_calls(
                        result,
                        message.tool_calls,
                        tool_names,
                        self.sandbox,
                        self.config.sandbox,
                        turns_remaining=max_turns - result.steps_taken,
                    )
                else:
                    self._execute_tool_calls(problem, result, message.tool_calls)
                    if result.infrastructure_error:
                        break
            elif _unparsed_call(choice, tool_names):
                _tool_error(result, "unrecognized_call")
                result.messages.append({"role": "user", "content": TOOL_RETRY})
            elif (message.content or "").strip():
                result.status, result.summary = "completed", message.content
                result.duration_s = time.perf_counter() - started
                return SwarmResult(orchestrator=result, assignments=self.assignments)
            else:
                result.messages.append({"role": "user", "content": "Use a tool or provide a final answer."})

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
            _tool_reply(result, call, f"Invalid assign_task arguments: {exc.errors(include_input=False)[0]['msg']}")
            return
        report = self.assign_task(problem, args, turn=result.steps_taken)
        if report.infrastructure_error:
            result.status, result.error = "failed", report.error
            result.infrastructure_error = True
        output = {
            "profile": args.profile,
            "status": report.status,
            "step_diff_stat": report.step_diff_stat[:400] if report.step_diff_stat else report.step_diff_stat,
            "summary": report.summary[:650],
            "delegations_remaining": self.config.orchestrator.max_turns - result.steps_taken - 1,
        }
        if report.step_patch:
            output["diff_excerpt"] = truncate_excerpt(report.step_patch, "diff", 600)
        commands = [item for item in report.observations if item.tool == "bash"]
        if commands:
            last_command = commands[-1]
            evidence = {"last_command": last_command}
            if last_command.exit_code == 0:
                failure = next((item for item in reversed(commands[:-1]) if item.exit_code != 0), None)
                if failure is not None:
                    evidence["earlier_failed_command"] = failure
            for key, item in evidence.items():
                assert item.command is not None
                output[key] = {
                    "command": truncate_excerpt(item.command, "command", 320),
                    "exit_code": item.exit_code,
                    "output": truncate_excerpt(item.output, "output", 400),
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
        *,
        prior_progress: list[dict[str, Any]] | None = None,
    ) -> AssignmentResult:
        started = time.perf_counter()
        tool_names = tuple(_WORKER_TOOLS) if self.spec.profile == "fix" else (*_READ_TOOLS, "bash")
        tools = [_tool_schema(name, *_WORKER_TOOLS[name]) for name in tool_names]
        payload: dict[str, Any] = {
            "original_issue": problem,
            "assignment": assignment.prompt,
        }
        if assignment.context and assignment.context not in assignment.prompt:
            payload["context"] = assignment.context
        if workspace_files is not None:
            payload["workspace_files"] = workspace_files[:8]
            if len(workspace_files) > 8:
                payload["other_changed_files"] = len(workspace_files) - 8
        if prior_progress:
            payload["prior_progress"] = prior_progress

        max_steps = self.config.subagent.max_steps
        prompt = (
            f"{SUBAGENT_PROMPT}\n{self.spec.system_prompt}\n"
            f"Tool turns available: {max_steps - 1}. The final report has a separate turn."
        )
        result = AssignmentResult(
            agent_name=self.spec.name,
            model=settings.model,
            assignment=assignment,
            profile=self.spec.profile,
            messages=[
                {"role": "system", "content": prompt},
                {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
            ],
        )
        used_length_recovery = False
        for step in range(max_steps):
            reporting = step == max_steps - 1
            if reporting:
                result.messages.append({"role": "user", "content": _FINAL_REPORT})
            try:
                response = _query(
                    self.client,
                    settings,
                    result,
                    [] if reporting else tools,
                    price=self.config.openrouter_prices.get(settings.model),
                )
            except APIError as exc:
                result.status, result.error = "failed", str(exc)
                result.infrastructure_error = True
                break

            choice = response.choices[0]
            if choice.finish_reason == "length" and not used_length_recovery and step < max_steps - 2:
                used_length_recovery = True
                # The cutoff can leave partial tool calls that have no result to send back.
                result.messages.pop()
                result.messages.append(
                    {
                        "role": "user",
                        "content": "Output limit reached. Make one short tool call or give a brief final report.",
                    }
                )
                continue
            if choice.finish_reason not in ("stop", "tool_calls"):
                result.status, result.error = "failed", f"Incomplete response: {choice.finish_reason}"
                break

            message = choice.message
            if reporting and message.tool_calls:
                _tool_error(result, "unexpected_call")
                result.error = "Tool call returned during final report"
                break
            if message.tool_calls:
                _execute_workspace_calls(
                    result,
                    message.tool_calls,
                    tool_names,
                    self.sandbox,
                    self.config.sandbox,
                    turns_remaining=max_steps - result.steps_taken - 1,
                )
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


def _execute_workspace_calls(
    result: AgentRunResult,
    calls: list[Any],
    tool_names: tuple[str, ...],
    sandbox: ContainerSandbox,
    settings: SandboxSettings,
    *,
    turns_remaining: int,
) -> None:
    footer = f"\n[Tool turns remaining: {turns_remaining}]"
    if len(calls) > 1 and (
        len(calls) > _MAX_READ_BATCH or any(call.function.name not in _READ_TOOLS for call in calls)
    ):
        _tool_error(result, "multiple_calls")
        message = (
            f"Only read-only tools ({', '.join(_READ_TOOLS)}) may be batched, up to {_MAX_READ_BATCH} per turn. "
            "For search, inspection and tests in one turn, combine the commands in one bash call by itself."
        )
        for call in calls:
            _tool_reply(result, call, message)
    else:
        # Share two observation budgets across the batch, including the turn footer.
        budget = min(len(calls), 2) * settings.obs_char_cap - len(footer)
        max_chars = max(1, budget // len(calls))
        for call in calls:
            _execute_workspace_call(result, call, tool_names, sandbox, settings.cmd_timeout, max_chars)
    result.messages[-1]["content"] += footer


def _execute_workspace_call(
    result: AgentRunResult,
    call: Any,
    tool_names: tuple[str, ...],
    sandbox: ContainerSandbox,
    cmd_timeout: int,
    max_chars: int,
) -> None:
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
        _tool_reply(result, call, f"Invalid {name} arguments: {exc.errors(include_input=False)[0]['msg']}")
        return

    if isinstance(args, FindFilesArgs):
        output, rc = sandbox.find_files(args.pattern, args.path, max_chars=max_chars)
    elif isinstance(args, SearchCodeArgs):
        output, rc = sandbox.search_code(args.query, args.path, args.file_glob, max_chars=max_chars)
    elif isinstance(args, ReadFileArgs):
        output, rc = sandbox.read_file(args.path, args.start_line, args.end_line, max_chars=max_chars)
    elif isinstance(args, EditFileArgs):
        output, rc = sandbox.edit_file(args.path, args.old_str, args.new_str, max_chars=max_chars)
    else:
        output, rc = sandbox.run_bash(args.command, cmd_timeout)

    if isinstance(result, AssignmentResult):
        result.observations.append(
            WorkspaceObservation(
                tool=name,
                turn=result.steps_taken,
                exit_code=rc,
                output=truncate_excerpt(output, "output", max_chars),
                command=args.command if isinstance(args, BashArgs) else None,
            )
        )
    if isinstance(args, BashArgs):
        output = render_observation(rc, output, max_chars)
    elif name in _READ_TOOLS and rc != 0:
        output = output[:max_chars]

    if rc != 0:
        _tool_error(result, "command_failed")
    _tool_reply(result, call, output)


_MAX_READ_BATCH = 4
_READ_TOOLS = ("find_files", "search_code", "read_file")
_FINAL_REPORT = (
    "Your action budget is exhausted. Return a short final report without tool calls. "
    "Include findings, changed files, checks actually run, and any remaining work."
)

_WORKER_TOOLS = {
    "find_files": (FindFilesArgs, "Find repository files matching a glob. Can share a turn with other read tools."),
    "search_code": (
        SearchCodeArgs,
        "Search by regex in files up to 2 MiB. Returns file:line and an excerpt. "
        "Can share a turn with other read tools.",
    ),
    "read_file": (
        ReadFileArgs,
        f"Read numbered lines. Batch up to {_MAX_READ_BATCH} calls to find_files, search_code or read_file per turn.",
    ),
    "edit_file": (
        EditFileArgs,
        "Replace a unique block, or create a file when old_str is empty. Send edit_file as the only call in the turn.",
    ),
    "bash": (
        BashArgs,
        "Send bash as the only call in the turn. One script can search, inspect and test. "
        "Use && between dependent commands so a failed check stops the script.",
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
    _tool_schema(
        "assign_task",
        AssignTaskArgs,
        "Assign one focused task and wait for the result. For a known cause, assign the patch and its check together.",
    ),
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
    parallel_tool_calls: bool = True,
    message_start: int = 0,
    prompt_prefix_token_ids: list[int] | None = None,
    price: tuple[float, float] | None = None,
) -> ChatCompletion:
    base_url = str(client.base_url)
    request = settings.request_kwargs(base_url=base_url)
    if tools:
        request["tools"] = tools
        # OpenRouter's require_parameters applies to provider selection. Leave the
        # flag unspecified there so providers can send batches without a new filter.
        if not is_openrouter(base_url):
            request["parallel_tool_calls"] = parallel_tool_calls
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
    result.usage.add(response.usage, price)
    result.steps_taken += 1
    choice = response.choices[0]
    if content := choice.message.content:
        choice.message.content = re.sub(r"<\|im_end\|>\s*$", "", content)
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
