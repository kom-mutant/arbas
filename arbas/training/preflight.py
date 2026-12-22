"""Validate the data and resources for a SWE-smith training run."""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import TYPE_CHECKING, Any

from omegaconf import OmegaConf

from agentlightning.verl.run_checkpoints import (
    complete_checkpoints,
    discard_unpublished_checkpoints,
    read_checkpoint_state,
)
from arbas.config import AgentSettings, resolve_worker_api_keys
from arbas.experiment import images_for_splits, load_dataset, uses_validation
from arbas.types import SemanticScore, is_openrouter

if TYPE_CHECKING:
    from omegaconf import DictConfig


def sha256_file(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def normalize_repo(repo: str) -> str:
    if repo.startswith("swesmith/"):
        repo = re.sub(r"\.[0-9a-f]{7,40}$", "", repo.removeprefix("swesmith/")).replace("__", "/", 1)
    return repo.strip("/").casefold()


def prepare_datasets(config: DictConfig, *, bind_run: bool) -> tuple[list[str], dict[str, str] | None]:
    train = load_dataset(Path(config.data.train_files))
    val = load_dataset(Path(config.data.val_files))
    images = images_for_splits(train, val if uses_validation(config) else [], config.data.get("max_train_instances"))
    require_manifest = OmegaConf.select(config, "experiment.require_dataset_manifest", default=False)
    if not (bind_run or require_manifest):
        return images, None
    hashes = _dataset_hashes(config)
    if require_manifest:
        _validate_manifest(config, hashes, train, val)
    return images, hashes


def _dataset_hashes(config: DictConfig) -> dict[str, str]:
    return {"train": sha256_file(Path(config.data.train_files)), "val": sha256_file(Path(config.data.val_files))}


def validate_data(config: DictConfig) -> dict[str, str]:
    hashes = _dataset_hashes(config)
    if OmegaConf.select(config, "experiment.require_dataset_manifest", default=False):
        train = load_dataset(Path(config.data.train_files))
        val = load_dataset(Path(config.data.val_files))
        _validate_manifest(config, hashes, train, val)
    return hashes


def _validate_manifest(
    config: DictConfig, hashes: dict[str, str], train: list[dict[str, Any]], val: list[dict[str, Any]]
) -> None:
    train_path = Path(config.data.train_files)
    val_path = Path(config.data.val_files)
    manifest_path = train_path.parent / "sources.json"
    if not manifest_path.is_file() or val_path.parent != train_path.parent:
        raise ValueError("Supply train.jsonl, val.jsonl and sources.json with --data-dir")
    manifest = json.loads(manifest_path.read_text())
    if manifest.get("checksums") != hashes:
        raise ValueError("Train/validation SHA-256 differs from sources.json")

    for split, rows, count, image_key in (
        ("train", train, manifest.get("train_tasks"), "image_name"),
        ("val", val, 500, "image"),
    ):
        if len(rows) != count or len({row.get("instance_id") for row in rows}) != count:
            raise ValueError(f"Invalid row count or duplicate instance_id in {split}.jsonl")
        for row in rows:
            fields = ("instance_id", "repo", "problem_statement", image_key)
            if any(not isinstance(row.get(key), str) or not row[key].strip() for key in fields):
                raise ValueError(f"Missing task field in {split}.jsonl ({row.get('instance_id')})")
            for key in ("FAIL_TO_PASS", "PASS_TO_PASS"):
                if not isinstance(row.get(key), list) or any(not isinstance(node, str) for node in row[key]):
                    raise ValueError(f"Invalid {key} in {row['instance_id']}")
            if not row["FAIL_TO_PASS"]:
                raise ValueError(f"No target tests for {row['instance_id']}")
    overlap = {normalize_repo(row["repo"]) for row in train} & {normalize_repo(row["repo"]) for row in val}
    if overlap:
        raise ValueError(f"Train/Verified repository overlap: {sorted(overlap)}")
    trainer = config.trainer
    if trainer.get("val_before_train", False) or int(trainer.get("test_freq", -1)) > 0:
        raise ValueError("Run Verified validation with the official evaluator after training")


def validate_resources(run_dir: Path, config: DictConfig, settings: AgentSettings, *, local_workers: bool) -> None:
    import torch

    if torch.cuda.device_count() != 1:
        raise RuntimeError("This profile needs one visible CUDA device")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    checkpoint_root = run_dir / "checkpoints"
    discard_unpublished_checkpoints(checkpoint_root)
    checkpoints = complete_checkpoints(checkpoint_root)
    largest = max((sum(read_checkpoint_state(path)["files"].values()) for path in checkpoints), default=0)
    disk = shutil.disk_usage(run_dir)
    if disk.free < max(largest, 24 * 1024**3):
        raise RuntimeError(f"Insufficient free space for the next full checkpoint under {run_dir}")
    print(f"Checkpoint filesystem free: {disk.free / 1024**3:.1f} GiB")
    if local_workers:
        data_root = Path(
            subprocess.check_output(
                ["docker", "info", "--format", "{{.DockerRootDir}}"],
                text=True,
                timeout=20,
            ).strip()
        )
        print(f"Docker data-root: {data_root}")
        if data_root.is_relative_to(Path.home()):
            print("WARNING: Docker images are on the home filesystem. Use node-local storage for training.")
        validate_openrouter(settings)
    if "wandb" in config.trainer.logger and os.environ.get("WANDB_MODE") != "offline":
        import wandb

        if not wandb.Api().api_key:
            raise RuntimeError("Set WANDB_API_KEY or log in with wandb before starting training")


def validate_openrouter(settings: AgentSettings) -> None:
    if settings.agent_mode == "single":
        return
    subagent_url = settings.subagent.base_url
    judge_url = settings.judge.base_url or subagent_url
    check_subagents = is_openrouter(subagent_url)
    check_judge = settings.oracle.models and settings.oracle.feedback == "semantic" and is_openrouter(judge_url)
    if not (check_subagents or check_judge):
        return

    from openai import OpenAI

    key, judge_key = resolve_worker_api_keys(settings, os.environ)
    if check_subagents:
        with OpenAI(base_url=subagent_url, api_key=key, timeout=45, max_retries=1) as client:
            for model in settings.oracle.models or [settings.subagent.model]:
                response = client.chat.completions.create(
                    messages=[{"role": "user", "content": "Call the check tool once to confirm readiness."}],
                    tools=[
                        {
                            "type": "function",
                            "function": {
                                "name": "check",
                                "description": "Confirm readiness.",
                                "parameters": {"type": "object", "properties": {}},
                            },
                        }
                    ],
                    **settings.subagent.model_copy(update={"model": model}).request_kwargs(base_url=subagent_url),
                )
                choice = response.choices[0] if response.choices else None
                if (
                    choice is None
                    or choice.finish_reason not in ("tool_calls", "stop")
                    or not any(
                        call.type == "function" and call.function.name == "check"
                        for call in choice.message.tool_calls or ()
                    )
                ):
                    reason = choice.finish_reason if choice else "no choices"
                    raise RuntimeError(f"OpenRouter model {model} did not call check (finish_reason={reason})")
                print(f"OpenRouter tools verified: {model}")
    if check_judge:
        with OpenAI(base_url=judge_url, api_key=judge_key or key, timeout=45, max_retries=1) as client:
            response = client.chat.completions.create(
                messages=[{"role": "user", "content": 'Return JSON {"score": 1, "reason": "check"}.'}],
                response_format={"type": "json_object"},
                **settings.judge.request_kwargs(base_url=judge_url),
            )
            choice = response.choices[0] if response.choices else None
            if choice is None or choice.finish_reason != "stop" or choice.message.tool_calls:
                reason = choice.finish_reason if choice else "no choices"
                raise RuntimeError(f"OpenRouter judge {settings.judge.model} did not finish (finish_reason={reason})")
            SemanticScore.model_validate_json(choice.message.content or "")
            print(f"OpenRouter judge verified: {settings.judge.model}")
