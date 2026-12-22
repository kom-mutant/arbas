"""Sequential workspace execution with bounded, order-preserving tool replies."""

from __future__ import annotations

import subprocess
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from openai.types.chat import ChatCompletionMessageFunctionToolCall
from pydantic import BaseModel, ValidationError

from .config import SandboxSettings
from .source_view import FileWindow, SearchHits, render_observation, truncate_excerpt
from .types import (
    BashArgs,
    EditFileArgs,
    FindFilesArgs,
    ReadFileArgs,
    SearchCodeArgs,
    WorkspaceObservation,
)

if TYPE_CHECKING:
    from arbas.sandbox import ContainerSandbox

_MAX_TOOL_BATCH = 8
_TURN_OUTPUT_CHAR_CAP = 4500


@dataclass(frozen=True)
class _Tool:
    arguments: type[FindFilesArgs | SearchCodeArgs | ReadFileArgs | EditFileArgs | BashArgs]
    max_chars: int
    description: str


_TOOLS = {
    "find_files": _Tool(FindFilesArgs, 2000, "Find paths by filename, substring or glob. Narrow with path."),
    "search_code": _Tool(
        SearchCodeArgs,
        2000,
        "Search text files up to 2 MiB by Python regex. ':' marks matches and '-' marks context.",
    ),
    "read_file": _Tool(
        ReadFileArgs,
        3000,
        "Read around a match or an inclusive range. Size depends on the batch. Follow the returned range to continue.",
    ),
    "edit_file": _Tool(
        EditFileArgs, 1500, "Replace one unique exact block. Use empty old_str only to create a new file."
    ),
    "bash": _Tool(
        BashArgs,
        2500,
        "Run in the repository root. Chain dependent commands with &&.",
    ),
}


def tool_schema(name: str, arguments: type[BaseModel], description: str) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {"name": name, "description": description, "parameters": arguments.model_json_schema()},
    }


def workspace_tools(*, editable: bool) -> list[dict[str, Any]]:
    tools = []
    for name, tool in _TOOLS.items():
        if name == "edit_file" and not editable:
            continue
        tools.append(tool_schema(name, tool.arguments, tool.description))
    return tools


def validation_error(exc: ValidationError) -> str:
    parts = []
    for error in exc.errors(include_input=False):
        loc = ".".join(map(str, error["loc"]))
        parts.append(f"{loc}: {error['msg']}" if loc else error["msg"])
    return "; ".join(parts)


@dataclass
class ToolReply:
    call_id: str
    text: str
    observation: WorkspaceObservation | None = None


@dataclass
class WorkspaceBatch:
    replies: list[ToolReply] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    infrastructure_error: str | None = None


@dataclass
class _Output:
    call: ChatCompletionMessageFunctionToolCall
    value: str | SearchHits | FileWindow
    code: int
    command: str | None = None
    error: str | None = None

    def render(self, cap: int, turn: int) -> ToolReply:
        locations: list[str] = []
        if isinstance(self.value, (SearchHits, FileWindow)):
            text, locations = self.value.render(cap)
            excerpt = text
        elif self.command is not None:
            markup = len(render_observation(self.code, "", cap))
            excerpt = truncate_excerpt(self.value, "command output", max(0, cap - markup))
            text = render_observation(self.code, excerpt, cap)[:cap]
        else:
            text = excerpt = truncate_excerpt(self.value, "result", cap)

        observation = WorkspaceObservation(
            tool=self.call.function.name,
            turn=turn,
            exit_code=self.code,
            output=excerpt,
            command=self.command,
            locations=locations,
        )
        return ToolReply(self.call.id, text, observation)


def _execute_call(
    call: ChatCompletionMessageFunctionToolCall,
    tool_names: tuple[str, ...],
    sandbox: ContainerSandbox,
    settings: SandboxSettings,
) -> _Output:
    name = call.function.name
    if name not in tool_names:
        message = f"Unknown tool {name!r}. Available tools: {', '.join(tool_names)}."
        return _Output(call, message, 1, error="unknown_tool")

    try:
        args = _TOOLS[name].arguments.model_validate_json(call.function.arguments)
    except ValidationError as exc:
        return _Output(call, f"Invalid {name} arguments: {validation_error(exc)}", 1, error="invalid_arguments")

    if isinstance(args, BashArgs):
        text, code = sandbox.execute_bash(args.command, settings.cmd_timeout)
        output = _Output(call, text, code, command=args.command)
    else:
        output = _Output(call, *sandbox.source_tool(args))
    if output.code:
        output.error = "edit_failed" if name == "edit_file" else "command_failed"
    return output


def execute_workspace_calls(
    calls: list[ChatCompletionMessageFunctionToolCall],
    tool_names: tuple[str, ...],
    sandbox: ContainerSandbox,
    settings: SandboxSettings,
    *,
    turn: int,
    turns_remaining: int | None = None,
) -> WorkspaceBatch:
    if len(calls) > _MAX_TOOL_BATCH:
        message = f"At most {_MAX_TOOL_BATCH} tool calls may be batched in one turn."
        return WorkspaceBatch(replies=[ToolReply(call.id, message) for call in calls], errors=["multiple_calls"])

    outputs: list[_Output] = []
    infrastructure_error = None
    for call in calls:
        try:
            output = _execute_call(call, tool_names, sandbox, settings)
        except (OSError, RuntimeError, subprocess.SubprocessError) as exc:
            infrastructure_error = str(exc)
            error = "spawn_failed" if isinstance(exc, OSError) else "workspace_failed"
            outputs.append(_Output(call, f"Workspace unavailable: {exc}", 1, error=error))
            break
        outputs.append(output)

    return WorkspaceBatch(
        replies=_render_outputs(outputs, turn, settings.obs_char_cap, turns_remaining),
        errors=[output.error for output in outputs if output.error],
        infrastructure_error=infrastructure_error,
    )


def _render_outputs(outputs: list[_Output], turn: int, max_chars: int, turns_remaining: int | None) -> list[ToolReply]:
    footer = "" if turns_remaining is None else f"\n[Tool turns remaining: {turns_remaining}]"
    remaining = _TURN_OUTPUT_CHAR_CAP - len(footer)
    rendered = []
    for output in outputs:
        tool = _TOOLS.get(output.call.function.name)
        cap = min(max_chars, tool.max_chars) if tool else max_chars
        rendered.append(output.render(cap, turn))

    # Allocate short replies first. Only render again, never repeat a command.
    shortest_first = sorted(range(len(outputs)), key=lambda i: len(rendered[i].text))
    for count, index in enumerate(shortest_first):
        share = remaining // (len(outputs) - count)
        if len(rendered[index].text) > share:
            rendered[index] = outputs[index].render(share, turn)
        remaining -= len(rendered[index].text)
    if footer and rendered:
        rendered[-1].text += footer
    return rendered
