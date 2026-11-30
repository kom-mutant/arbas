import os
import re
from collections.abc import Mapping
from typing import Literal, Self

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .types import ModelSettings


class OrchestratorSettings(ModelSettings):
    model_config = ConfigDict(extra="forbid")

    max_turns: int = Field(ge=1)
    preserve_token_history: bool = False


class SubagentSettings(ModelSettings):
    model_config = ConfigDict(extra="forbid")

    base_url: str
    api_key_env: str | None = Field(default=None, min_length=1)
    max_steps: int = Field(ge=2)


class JudgeSettings(ModelSettings):
    model_config = ConfigDict(extra="forbid")

    base_url: str = ""


class SandboxSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_workers: int = Field(ge=1)
    cpus: float = Field(gt=0)
    memory: str
    cmd_timeout: int = Field(gt=0)
    eval_timeout: int = Field(gt=0)
    api_timeout: float = Field(gt=0)
    gateway_wait_s: float = Field(ge=0)
    obs_char_cap: int = Field(gt=0)
    f2p_only: bool

    @field_validator("memory")
    @classmethod
    def _check_memory(cls, value: str) -> str:
        return normalize_memory_limit(value)


class RewardSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    partial_credit: bool = False
    len_pen_t0: int = Field(ge=0)
    len_pen_lambda: float = Field(ge=0.0, le=1.0)
    prompt_pen_soft_start: int = Field(ge=0)
    prompt_pen_hard_cap: int = Field(gt=0)
    prompt_pen_max: float = Field(ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_prompt_penalty_range(self) -> Self:
        if self.prompt_pen_hard_cap <= self.prompt_pen_soft_start:
            raise ValueError("prompt_pen_hard_cap must be greater than prompt_pen_soft_start")
        return self


class OracleSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    models: list[str]
    checkpoint: str | None = None
    cost_weight: float = Field(ge=0.0, le=1.0)
    cost_ref: float = Field(gt=0)
    learn: bool
    seed: int
    feedback: Literal["semantic", "episode"]

    @field_validator("checkpoint")
    @classmethod
    def _check_checkpoint(cls, value: str | None) -> str | None:
        if value is not None and value.strip() in {"", "auto"}:
            raise ValueError("Set oracle.checkpoint to a file path or null.")
        return value


class AgentSettings(BaseModel):
    model_config = ConfigDict(extra="forbid")

    orchestrator: OrchestratorSettings
    subagent: SubagentSettings
    sandbox: SandboxSettings
    reward: RewardSettings
    oracle: OracleSettings
    judge: JudgeSettings


class Config(AgentSettings):
    mode: Literal["train", "val", "inference"] = "inference"
    orchestrator_base_url: str
    orchestrator_api_key: str = Field(repr=False)
    subagent_api_key: str = Field(repr=False)
    judge_api_key: str | None = Field(default=None, repr=False)


def _subagent_key(settings: SubagentSettings, env: Mapping[str, str]) -> str:
    variable = settings.api_key_env or "SUBAGENT_API_KEY"
    key = env.get("SUBAGENT_API_KEY") or env.get(variable)
    if not key:
        raise ValueError(f"Set {variable} for the subagent endpoint.")
    return key


def resolve_worker_api_keys(settings: AgentSettings, env: Mapping[str, str]) -> tuple[str, str | None]:
    """Check worker credentials before launching local training."""
    subagent_key = _subagent_key(settings.subagent, env)
    judge_key = env.get("JUDGE_API_KEY")
    uses_judge = bool(settings.oracle.models) and settings.oracle.feedback == "semantic"
    if uses_judge and settings.judge.base_url.strip() and not judge_key:
        raise ValueError("Set JUDGE_API_KEY for the separate judge.base_url endpoint.")
    return subagent_key, judge_key


def load_config() -> Config:
    env = os.environ
    raw = env.get("ARBAS_AGENT_CONFIG")
    if not raw:
        raise ValueError("ARBAS_AGENT_CONFIG environment variable is required")
    settings = AgentSettings.model_validate_json(raw)

    direct_url = env.get("ORCHESTRATOR_BASE_URL")
    if direct_url:
        settings.orchestrator.preserve_token_history = False
    key_variable = "ORCHESTRATOR_API_KEY" if direct_url else "AGL_KEY"
    orchestrator_key = env.get(key_variable)
    if not orchestrator_key:
        raise ValueError(f"Set {key_variable} for the orchestrator endpoint.")

    return Config.model_validate(
        {
            **settings.model_dump(),
            "mode": env.get("AGL_ROLLOUT_MODE") or "inference",
            "orchestrator_base_url": direct_url or env["AGL_OPENAI_BASE_URL"],
            "orchestrator_api_key": orchestrator_key,
            "subagent_api_key": _subagent_key(settings.subagent, env),
            "judge_api_key": env.get("JUDGE_API_KEY"),
        }
    )


_MEMORY_UNITS = {"b": 1, "k": 1024, "m": 1024**2, "g": 1024**3}


def normalize_memory_limit(spec: str) -> str:
    value = spec.strip().lower()
    if re.fullmatch(r"[1-9][0-9]*[bkmg]?", value) is None:
        raise ValueError(f"invalid memory limit {spec!r}; expected e.g. '6g' or '512m'")
    return value


def parse_memory_bytes(spec: str) -> int:
    value = normalize_memory_limit(spec)
    unit = _MEMORY_UNITS.get(value[-1])
    return int(value[:-1]) * unit if unit is not None else int(value)
