from __future__ import annotations

import json
import logging
import re
import subprocess
import time
from typing import TYPE_CHECKING, Any

from openai import APIError, APIStatusError, OpenAI, RateLimitError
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
    ModelCall,
    ModelSettings,
    ReadFileArgs,
    SearchCodeArgs,
    SwarmResult,
    TaskAssignment,
    TokenUsage,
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
        self._workspace_files: list[str] | None = None

    def assign_task(self, problem: str, args: AssignTaskArgs, *, turn: int) -> AssignmentResult:
        assert self.subagent_client is not None
        profile = args.profile
        agent_name = f"{profile}_{len(self.assignments) + 1}"
        spec = AgentSpec(name=agent_name, profile=profile, system_prompt=PROFILE_PROMPTS[profile])
        worker = SubAgent(spec, self.subagent_client, self.config, self.sandbox)
        assignment = TaskAssignment(agent_name=agent_name, prompt=args.prompt, context=args.context)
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
            workspace_diff_stat=workspace_diff_stat,
        )
        try:
            after, files = self.sandbox.snapshot_tree()
            if profile != "fix" and after != before:
                files = self.sandbox.restore_tree(before, after)
                after = before
                result.status = "failed"
                result.error = "Read-only assignment changed source files. Source changes were reverted."
            result.step_diff_stat, result.step_patch = self.sandbox.diff_trees(before, after)
            self._workspace_files = files
        except (RuntimeError, subprocess.SubprocessError, OSError) as exc:
            result.status, result.error = "failed", f"Cannot verify source state after {agent_name}: {exc}"
            result.infrastructure_error = True
        self.assignments.append(result)
        return result

    def run(self, problem: str) -> SwarmResult:
        started = time.perf_counter()
        single = self.config.agent_mode == "single"
        tool_names = tuple(_WORKER_TOOLS) if single else ("assign_task",)
        tools = [_tool_schema(name, *_WORKER_TOOLS[name]) for name in tool_names] if single else ORCHESTRATOR_TOOLS
        max_turns = self.config.single_max_turns if single else self.config.orchestrator.max_turns
        prompt = SINGLE_AGENT_PROMPT if single else ORCHESTRATOR_PROMPT
        prompt += f"\nAvailable turns including the final report: {max_turns}."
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
        corrected_early_report = False
        corrected_format = False
        continuation_limit = None
        for turn in range(max_turns):
            reporting = turn == max_turns - 1
            if reporting:
                result.messages.append({"role": "user", "content": _FINAL_REPORT})
            try:
                while True:
                    try:
                        response = _query(
                            self.client,
                            self.config.orchestrator,
                            result,
                            tools,
                            self.config.sandbox.gateway_wait_s,
                            reporting=reporting,
                            parallel_tool_calls=single,
                            message_start=new_messages_start,
                            prompt_prefix_token_ids=prefix,
                            continuation_token_limit=continuation_limit,
                        )
                        break
                    except APIStatusError as exc:
                        if not _context_limit_error(exc):
                            raise
                        if not self._compact_pending_report(result, new_messages_start):
                            raise
            except APIError as exc:
                result.status, result.error = "failed", str(exc)
                result.infrastructure_error = not _context_limit_error(exc)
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
                if not prefix and self.config.orchestrator.trajectory_max_response_length is not None:
                    continuation_limit = min(
                        len(prompt) + self.config.orchestrator.trajectory_max_response_length,
                        self.config.orchestrator.trajectory_max_total_length,
                    )
                prefix = prompt + completion
                new_messages_start = len(result.messages)

            message = choice.message
            if message.tool_calls:
                if reporting:
                    _tool_error(result, "unexpected_call")
                    result.status, result.error = "failed", "Tool call returned during final report"
                    break
                if single:
                    _execute_workspace_calls(
                        result,
                        message.tool_calls,
                        tool_names,
                        self.sandbox,
                        self.config.sandbox,
                        turns_remaining=max_turns - result.steps_taken - 1,
                    )
                else:
                    self._execute_tool_calls(problem, result, message.tool_calls)
                    if result.infrastructure_error:
                        break
            elif format_error := _response_format_error(choice, tool_names):
                _tool_error(result, format_error)
                if not corrected_format and not reporting:
                    corrected_format = True
                    result.messages.append({"role": "user", "content": _FORMAT_CORRECTION})
                    continue
                result.status, result.error = "failed", _format_error_message(format_error, "policy")
                break
            else:
                if not single and not self.assignments:
                    if corrected_early_report or reporting:
                        result.status, result.error = "failed", "Final report before any delegation"
                        break
                    corrected_early_report = True
                    result.messages.append({"role": "user", "content": "Delegate one concrete task before reporting."})
                    continue
                result.status, result.summary = "completed", message.content.strip()
                result.duration_s = time.perf_counter() - started
                return SwarmResult(orchestrator=result, assignments=self.assignments)

        result.summary = f"Stopped: {result.error or 'step limit reached'}."
        result.duration_s = time.perf_counter() - started
        return SwarmResult(orchestrator=result, assignments=self.assignments)

    def _compact_pending_report(self, result: AgentRunResult, start: int) -> bool:
        # Only fresh tool replies may change. The gateway has already generated from every earlier token.
        for message in result.messages[start:]:
            if message["role"] != "tool" or not message["content"].startswith("{"):
                continue
            output = json.loads(message["content"])
            if "summary" not in output or output.get("report_truncated"):
                continue
            sections = re.split(
                r"(?im)(?=^\s*(?:#+\s*)?(?:\*\*)?(?:Findings|Changes|Checks|Remaining)\b)",
                output["summary"],
            )
            section_budget = 1200 // max(1, len(sections))
            compact = "\n".join(
                truncate_excerpt(section.strip(), "report section", section_budget)
                for section in sections
                if section.strip()
            )
            if len(compact) >= len(output["summary"]):
                return False
            output["summary"] = compact
            output["report_truncated"] = True
            message["content"] = json.dumps(output, ensure_ascii=False)
            return True
        return False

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
            _tool_reply(result, call, f"Invalid assign_task arguments: {_format_validation_error(exc)}")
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
        output = {
            "profile": args.profile,
            "status": report.status,
            "step_diff_stat": report.step_diff_stat[:400] if report.step_diff_stat else report.step_diff_stat,
            "summary": report.summary,
            "workspace_files": (self._workspace_files or [])[:8],
        }
        if report.error:
            output["error"] = truncate_excerpt(report.error, "error", 400)
        remaining = self.config.orchestrator.max_turns - result.steps_taken - 1
        if remaining <= 2:
            output["delegations_remaining"] = remaining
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
            earlier = [
                {"command": truncate_excerpt(item.command, "command", 160), "exit_code": item.exit_code}
                for item in commands
                if not any(item is kept for kept in evidence.values()) and item.command is not None
            ]
            if earlier:
                output["other_commands"] = earlier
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
        workspace_diff_stat: str = "",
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
        if workspace_diff_stat:
            payload["workspace_diff_stat"] = workspace_diff_stat

        max_steps = self.config.subagent.max_steps_for(self.spec.profile)
        prompt = (
            f"{SUBAGENT_PROMPT}\n{self.spec.system_prompt}\nAvailable turns including the final report: {max_steps}."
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
        corrected_format = False
        for step in range(max_steps):
            reporting = step == max_steps - 1
            if reporting:
                result.messages.append({"role": "user", "content": _FINAL_REPORT})
            try:
                response = _query(
                    self.client,
                    settings,
                    result,
                    tools,
                    reporting=reporting,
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
                result.status, result.error = "failed", "Tool call returned during final report"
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
            elif format_error := _response_format_error(choice, tool_names):
                _tool_error(result, format_error)
                if not corrected_format and not reporting:
                    corrected_format = True
                    result.messages.append({"role": "user", "content": _FORMAT_CORRECTION})
                    continue
                result.status, result.error = "failed", _format_error_message(format_error, "worker")
                break
            else:
                result.status = "completed"
                result.summary = message.content.strip()
                result.duration_s = time.perf_counter() - started
                return result

        result.summary = f"Stopped: {result.error or 'step limit reached'}."
        result.duration_s = time.perf_counter() - started
        return result


def _format_validation_error(exc: ValidationError) -> str:
    parts = []
    for err in exc.errors(include_input=False):
        loc = ".".join(str(part) for part in err.get("loc", ()))
        msg = err.get("msg", "invalid value")
        parts.append(f"{loc}: {msg}" if loc else msg)
    return "; ".join(parts)


def _execute_workspace_calls(
    result: AgentRunResult,
    calls: list[Any],
    tool_names: tuple[str, ...],
    sandbox: ContainerSandbox,
    settings: SandboxSettings,
    *,
    turns_remaining: int,
) -> None:
    footer = f"\n[Tool turns remaining: {turns_remaining}]" if turns_remaining <= 2 else ""
    if len(calls) > _MAX_TOOL_BATCH:
        _tool_error(result, "multiple_calls")
        for call in calls:
            _tool_reply(result, call, f"At most {_MAX_TOOL_BATCH} tool calls may be batched in one turn.")
        return

    remaining_chars = _TURN_OUTPUT_CHAR_CAP - len(footer)
    for index, call in enumerate(calls):
        # Reserve a share for every later result, including a check following a long read or edit.
        share = remaining_chars // (len(calls) - index)
        cap = min(share, settings.obs_char_cap, _TOOL_CHAR_CAPS.get(call.function.name, settings.obs_char_cap))
        _execute_workspace_call(result, call, tool_names, sandbox, settings.cmd_timeout, cap)
        content = result.messages[-1]["content"]
        result.messages[-1]["content"] = truncate_excerpt(content, "tool result", share)
        remaining_chars -= len(result.messages[-1]["content"])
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
        _tool_reply(result, call, f"Invalid {name} arguments: {_format_validation_error(exc)}")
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
        markup = len(render_observation(rc, "", max_chars))
        output = render_observation(
            rc, truncate_excerpt(output, "command output", max(0, max_chars - markup)), max_chars
        )
    elif name in _READ_TOOLS and rc != 0:
        output = output[:max_chars]

    if rc != 0:
        _tool_error(result, "command_failed")
    _tool_reply(result, call, output)


_MAX_TOOL_BATCH = 8
_TURN_OUTPUT_CHAR_CAP = 4500
_READ_TOOLS = ("find_files", "search_code", "read_file")
_TOOL_CHAR_CAPS = {
    "read_file": 3000,
    "bash": 2500,
    "search_code": 2000,
    "find_files": 2000,
    "edit_file": 1500,
}
_FORMAT_CORRECTION = (
    "The previous reply was empty or contained a tool call in plain text. "
    "Use the tool interface if a tool is needed and available, or return a nonempty final report."
)
_FINAL_REPORT = (
    "Your action budget is exhausted. Return a short final report without tool calls. "
    "Include findings, changed files, checks actually run, and any remaining work."
)

_WORKER_TOOLS = {
    "find_files": (FindFilesArgs, "Find repository files by filename, path substring, or glob."),
    "search_code": (
        SearchCodeArgs,
        "Search by regex in files up to 2 MiB. Returns file:line and an excerpt.",
    ),
    "read_file": (
        ReadFileArgs,
        "Read up to 150 numbered lines from a repository file.",
    ),
    "edit_file": (
        EditFileArgs,
        "Replace a unique exact block in a file, or create a file when old_str is empty.",
    ),
    "bash": (
        BashArgs,
        "Run a shell command in the repository root (e.g. targeted pytest or reproduction). "
        "Use && between dependent commands so a failure stops immediately.",
    ),
}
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
    reporting: bool = False,
    continuation_token_limit: int | None = None,
) -> ChatCompletion:
    base_url = str(client.base_url)
    request = settings.request_kwargs(base_url=base_url)
    if tools:
        request["tools"] = tools
        if reporting:
            request["tool_choice"] = "none"
        # OpenRouter's require_parameters applies to provider selection. Leave the
        # flag unspecified there so providers can send batches without a new filter.
        if not is_openrouter(base_url):
            request["parallel_tool_calls"] = parallel_tool_calls
    if prompt_prefix_token_ids:
        extra = request.setdefault("extra_body", {})
        extra["prompt_prefix_token_ids"] = prompt_prefix_token_ids
        if continuation_token_limit is not None:
            extra["continuation_token_limit"] = continuation_token_limit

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
    if isinstance(result, AssignmentResult):
        usage = TokenUsage()
        usage.add(response.usage, price)
        result.model_calls.append(
            ModelCall(provider=getattr(response, "provider", None), finish_reason=choice.finish_reason, usage=usage)
        )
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


def _response_format_error(choice: Any, tool_names: tuple[str, ...]) -> str | None:
    if _unparsed_call(choice, tool_names):
        return "unrecognized_call"
    if not (choice.message.content or "").strip():
        return "empty_response"
    return None


def _format_error_message(error: str, role: str) -> str:
    if error == "unrecognized_call":
        return "Tool call was returned as unparsed text"
    return f"Empty {role} response"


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


def _context_limit_error(exc: APIError) -> bool:
    if not isinstance(exc, APIStatusError) or exc.status_code != 422 or not isinstance(exc.body, dict):
        return False
    detail = exc.body.get("detail")
    return isinstance(detail, dict) and detail.get("code") == "continuation_context_limit"
