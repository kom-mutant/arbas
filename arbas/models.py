"""Model requests, token continuity for one SWE episode."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from openai import APIError, APIStatusError, OpenAI, RateLimitError
from openai.types.chat import ChatCompletion
from openai.types.chat.chat_completion import Choice

from .config import Config
from .source_view import truncate_excerpt
from .types import ModelSettings, is_openrouter


class PolicySession:
    """Keep the gateway token prefix and the corresponding message boundary together for one episode."""

    def __init__(self, client: OpenAI, config: Config, tools: list[dict[str, Any]]) -> None:
        self.client = client
        self.settings = config.orchestrator
        self.tools = tools
        self.single = config.agent_mode == "single"
        self.gateway_wait = config.sandbox.gateway_wait_s
        self.prefix: list[int] | None = [] if self.settings.preserve_token_history else None
        self.message_start = 0
        self.continuation_limit: int | None = None

    def generate(self, messages: list[dict[str, Any]], *, reporting: bool) -> ChatCompletion:
        pending = messages[self.message_start :]
        request = _model_request(self.client, self.settings, self.tools, pending, parallel=self.single)
        if reporting:
            request["tool_choice"] = "none"
        if self.prefix:
            extra = request.setdefault("extra_body", {})
            extra["prompt_prefix_token_ids"] = self.prefix
            if self.continuation_limit is not None:
                extra["continuation_token_limit"] = self.continuation_limit

        # The pending messages are shared with the episode history. Keep the accepted prefix fixed.
        while True:
            try:
                return self._query_gateway(request)
            except APIError as exc:
                if not context_limit_error(exc) or not _compact_pending_report(pending):
                    raise

    def _query_gateway(self, request: dict[str, Any]) -> ChatCompletion:
        started = time.monotonic()
        while True:
            try:
                return _query(self.client, request)
            except RateLimitError as exc:
                delay = _gateway_retry_delay(exc)
                remaining = self.gateway_wait - (time.monotonic() - started)
                if delay is None or remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))

    def advance(self, response: ChatCompletion, message_count: int) -> str | None:
        """Keep the token prefix aligned with the accepted messages."""
        if self.prefix is None:
            return None
        choice = response.choices[0]
        prompt_ids = (response.model_extra or {}).get("prompt_token_ids")
        completion_ids = (choice.model_extra or {}).get("token_ids")
        if prompt_ids is None or completion_ids is None:
            return "Gateway response omitted prompt or completion token IDs"
        if not self.single and prompt_ids[: len(self.prefix)] != self.prefix:
            return "Gateway changed the policy token prefix"
        if not self.prefix and self.settings.trajectory_max_response_length is not None:
            self.continuation_limit = min(
                len(prompt_ids) + self.settings.trajectory_max_response_length,
                self.settings.trajectory_max_total_length,
            )
        self.prefix = prompt_ids + completion_ids
        self.message_start = message_count
        return None


def _compact_pending_report(pending: list[dict[str, Any]]) -> bool:
    for message in pending:
        if message["role"] != "tool" or not message["content"].startswith("{"):
            continue
        output = json.loads(message["content"])
        if "summary" not in output or output.get("report_truncated"):
            continue
        output["summary"] = truncate_excerpt(output["summary"], "summary", 400)
        output.pop("files", None)
        for command in output.get("commands", []):
            command["output"] = truncate_excerpt(command["output"], "output", 100)
        output["report_truncated"] = True
        compact_report = json.dumps(output, ensure_ascii=False)
        if len(compact_report) >= len(message["content"]):
            return False
        message["content"] = compact_report
        return True
    return False


def generate_worker_response(
    client: OpenAI,
    settings: ModelSettings,
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]],
) -> ChatCompletion:
    request = _model_request(client, settings, tools, messages[:], parallel=True)
    return _query(client, request)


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


def _model_request(
    client: OpenAI,
    settings: ModelSettings,
    tools: list[dict[str, Any]],
    messages: list[dict[str, Any]],
    *,
    parallel: bool,
) -> dict[str, Any]:
    base_url = str(client.base_url)
    request = settings.request_kwargs(base_url=base_url)
    request["messages"] = messages
    request["tools"] = tools
    # OpenRouter would use this flag to filter providers when require_parameters is set.
    if not is_openrouter(base_url):
        request["parallel_tool_calls"] = parallel
    return request


def _query(client: OpenAI, request: dict[str, Any]) -> ChatCompletion:
    response = client.chat.completions.create(**request)
    choice = response.choices[0]
    if content := choice.message.content:
        choice.message.content = re.sub(r"<\|im_end\|>\s*$", "", content)
    return response


def assistant_message(choice: Choice) -> dict[str, Any]:
    return choice.message.model_dump(
        mode="json",
        exclude_none=True,
        include={"role", "content", "tool_calls", "reasoning", "reasoning_content", "reasoning_details"},
    )


def context_limit_error(exc: APIError) -> bool:
    if not isinstance(exc, APIStatusError) or exc.status_code != 422 or not isinstance(exc.body, dict):
        return False
    detail = exc.body.get("detail")
    return isinstance(detail, dict) and detail.get("code") == "continuation_context_limit"
