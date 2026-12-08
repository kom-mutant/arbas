from typing import Any, Literal, Self
from urllib.parse import urlsplit

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

Profile = Literal["research", "fix", "verify"]


def is_openrouter(base_url: str) -> bool:
    return urlsplit(base_url).hostname in {"openrouter.ai", "vm-863041.tail2a708c.ts.net"}


class ModelSettings(BaseModel):
    model: str
    temperature: float
    max_tokens: int
    reasoning: dict[str, Any] | None = None
    max_price: dict[Literal["prompt", "completion"], float] | None = None

    @field_validator("max_price")
    @classmethod
    def _check_max_price(
        cls, value: dict[Literal["prompt", "completion"], float] | None
    ) -> dict[Literal["prompt", "completion"], float] | None:
        if value is not None:
            for key, limit in value.items():
                if not (limit > 0) or limit == float("inf"):
                    raise ValueError(f"max_price[{key!r}] must be a finite positive number, got {limit}")
        return value

    def request_kwargs(self, *, base_url: str) -> dict[str, Any]:
        params: dict[str, Any] = {
            "model": self.model,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
        }
        if self.reasoning is not None:
            params["extra_body"] = {"reasoning": self.reasoning}
        if is_openrouter(base_url):
            provider: dict[str, Any] = {
                "require_parameters": True,
                "sort": "price",
                "quantizations": ["bf16", "fp16", "fp8", "mxfp8", "unknown"],
            }
            if self.max_price:
                provider["max_price"] = dict(self.max_price)
            params.setdefault("extra_body", {})["provider"] = provider
        return params


class AgentSpec(BaseModel):
    name: str
    profile: Profile
    system_prompt: str


class TaskAssignment(BaseModel):
    agent_name: str
    prompt: str
    context: str = ""


class TokenUsage(BaseModel):
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    max_prompt_tokens: int = 0
    cost_usd: float = 0.0
    cost_estimated: bool = False
    actual_cost_usd: float | None = None
    estimated_cost_usd: float | None = None
    cached_tokens: int | None = None

    def add(self, usage: Any, price: tuple[float, float] | None = None) -> None:
        if usage is not None:
            prompt = usage.prompt_tokens or 0
            completion = usage.completion_tokens or 0
            total = usage.total_tokens or (prompt + completion)
            self.prompt_tokens += prompt
            self.completion_tokens += completion
            self.total_tokens += total
            self.max_prompt_tokens = max(self.max_prompt_tokens, prompt)
            if (cost := getattr(usage, "cost", None)) is not None:
                self.actual_cost_usd = (self.actual_cost_usd or 0.0) + float(cost)
                self.cost_usd += float(cost)
            elif price is not None:
                estimated = (prompt * price[0] + completion * price[1]) / 1_000_000
                self.estimated_cost_usd = (self.estimated_cost_usd or 0.0) + estimated
                self.cost_usd += estimated
                self.cost_estimated = True
            details = getattr(usage, "prompt_tokens_details", None)
            if (cached := getattr(details, "cached_tokens", None)) is not None:
                self.cached_tokens = (self.cached_tokens or 0) + cached


class Judgment(BaseModel):
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model: str
    score: float | None = None
    reason: str = ""
    error: str | None = None
    response: str = ""
    latency_s: float | None = None


class ModelCall(BaseModel):
    provider: str | None = None
    finish_reason: str
    usage: TokenUsage


class AgentRunResult(BaseModel):
    agent_name: str
    model: str
    summary: str = ""
    status: Literal["completed", "failed", "step_limit"] = "step_limit"
    error: str | None = None
    infrastructure_error: bool = False
    steps_taken: int = 0
    duration_s: float = 0.0
    usage: TokenUsage = Field(default_factory=TokenUsage)
    model_calls: list[ModelCall] = Field(default_factory=list)
    tool_errors: dict[str, int] = Field(default_factory=dict)
    messages: list[dict[str, Any]] = Field(default_factory=list)


class WorkspaceObservation(BaseModel):
    tool: str
    turn: int
    exit_code: int
    output: str
    command: str | None = None


class AssignmentResult(AgentRunResult):
    assignment: TaskAssignment | None = None
    profile: Profile | None = None
    step_patch: str | None = None
    step_diff_stat: str | None = None
    judgment: Judgment | None = None
    observations: list[WorkspaceObservation] = Field(default_factory=list)


class SwarmResult(BaseModel):
    orchestrator: AgentRunResult
    assignments: list[AssignmentResult]


class AssignTaskArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    profile: Profile = Field(description="Worker role: research, fix, or verify.")
    prompt: str = Field(
        min_length=1,
        description="Required non-empty task instruction for the worker.",
    )
    context: str = Field(
        default="",
        description="Optional paths, lines or constraints. Avoid repeating the assignment or prior reports.",
    )

    @field_validator("prompt")
    @classmethod
    def _require_non_blank_prompt(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("prompt must be a non-empty task instruction")
        return value


class FindFilesArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    pattern: str = Field(
        min_length=1, description="Filename or repository-relative glob, e.g. '*.py' or 'src/*/views.py'."
    )
    path: str = Field(default=".", min_length=1, description="Directory to search within the repository.")


class SearchCodeArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    query: str = Field(
        min_length=1,
        pattern=r"^[^\r\n]+$",
        description="Python regex per line, e.g. class.*ErrorHandler or allow|ignore. Escape literal punctuation.",
    )
    path: str = Field(default=".", min_length=1, description="Repository-relative file or directory to search.")
    file_glob: str | None = Field(default=None, min_length=1, description="Only search files matching this glob.")


class ReadFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, description="Repository-relative file path to read.")
    start_line: int = Field(default=1, ge=1, description="1-indexed first line to read.")
    end_line: int | None = Field(default=None, ge=1, description="Last line, inclusive. Defaults to a 150-line window.")

    @model_validator(mode="after")
    def _check_line_range(self) -> Self:
        if self.end_line is not None and self.end_line < self.start_line:
            raise ValueError("end_line must be >= start_line")
        return self


class EditFileArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    path: str = Field(min_length=1, description="Repository-relative source file path to edit.")
    old_str: str = Field(description="Exact unique text to replace (empty only when creating a new file).")
    new_str: str = Field(description="Replacement text.")

    @model_validator(mode="after")
    def _check_non_identical(self) -> Self:
        if self.old_str == self.new_str:
            raise ValueError("old_str and new_str must differ")
        return self


class BashArgs(BaseModel):
    model_config = ConfigDict(extra="forbid")

    command: str


class SemanticScore(BaseModel):
    score: float = Field(ge=0, le=1, allow_inf_nan=False)
    reason: str
