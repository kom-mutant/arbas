from __future__ import annotations

import argparse
import importlib.resources
import json
import os
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

from .experiment import load_dataset, load_experiment_config, select_distinct_instances
from .hierarchical.config import AgentSettings

EXAMPLE_DIR = Path(__file__).resolve().parent
DEFAULT_CONFIG = EXAMPLE_DIR / "training.yaml"
DATA_SOURCE = "swe_smith"


def main() -> None:
    args, config_overrides = parse_args()
    experiment = resolve_experiment(args.config, config_overrides)
    agent_config_json = build_agent_config(experiment)
    config = build_config(
        config_path=experiment,
        agl_base_url=args.agl_base_url,
        agl_key=args.agl_key,
        run_name=args.run_name,
    )
    train(config, agent_config_json=agent_config_json, run_name=config.trainer.experiment_name)


def log(message: str) -> None:
    print(message, flush=True)


def resolve_experiment(config_source: Path | DictConfig, config_overrides: Sequence[str] = ()) -> DictConfig:
    experiment = load_experiment_config(config_source) if isinstance(config_source, Path) else config_source
    if config_overrides:
        experiment = OmegaConf.merge(experiment, OmegaConf.from_dotlist(list(config_overrides)))
    return experiment


def build_agent_config(config_path: Path | DictConfig, config_overrides: Sequence[str] = ()) -> str:
    experiment = resolve_experiment(config_path, config_overrides)
    agents = OmegaConf.to_container(experiment.agents, resolve=True)
    if not isinstance(agents, dict):
        raise ValueError("agents section in config must be a mapping")
    settings = AgentSettings.model_validate(agents)
    model_path = str(OmegaConf.select(experiment, "actor_rollout_ref.model.path", default=""))
    settings.orchestrator.preserve_token_history = (
        _uses_qwen35(model_path)
        and OmegaConf.select(experiment, "actor_rollout_ref.rollout.name") == "vllm"
        and not OmegaConf.select(experiment, "actor_rollout_ref.rollout.engine_kwargs.vllm.chat_template")
    )
    if settings.orchestrator.preserve_token_history:
        settings.orchestrator.trajectory_max_response_length = int(
            OmegaConf.select(
                experiment,
                "agentlightning.trace_aggregator.trajectory_max_response_length",
                default=experiment.data.max_response_length,
            )
        )
        settings.orchestrator.trajectory_max_total_length = int(
            OmegaConf.select(
                experiment,
                "agentlightning.trace_aggregator.trajectory_max_total_length",
                default=experiment.actor_rollout_ref.rollout.max_model_len,
            )
        )
    return settings.model_dump_json()


def _uses_qwen35(model_path: str) -> bool:
    model_config = Path(model_path) / "config.json"
    model_type = (
        json.loads(model_config.read_text()).get("model_type") if model_path and model_config.is_file() else None
    )
    return model_type in {"qwen3_5", "qwen3_5_moe"} if model_type else "qwen3.5" in model_path.lower()


def _project(instance: dict[str, Any], agent_config_json: str, run_name: str) -> dict[str, Any]:
    instance_id = str(instance.get("instance_id") or "")
    return {
        "instance_id": instance_id,
        "data_id": instance_id,
        "data_source": DATA_SOURCE,
        "image_name": instance.get("image_name"),
        "problem_statement": instance.get("problem_statement"),
        "eval_meta": json.dumps(
            {
                "instance_id": instance_id,
                "repo": instance.get("repo") or "",
                "FAIL_TO_PASS": instance.get("FAIL_TO_PASS") or [],
                "PASS_TO_PASS": instance.get("PASS_TO_PASS") or [],
            },
            ensure_ascii=False,
        ),
        "arbas_agent_config": agent_config_json,
        "agl_run_name": run_name,
    }


def load_split_file(
    path: str,
    *,
    max_instances: int | None = None,
    agent_config_json: str,
    run_name: str,
) -> list[dict[str, Any]]:
    """Load a pre-split JSONL dataset and project to the VERL schema."""
    selected = [_project(row, agent_config_json, run_name) for row in load_dataset(Path(path))]
    if max_instances:
        selected = selected[:max_instances]
    return selected


def build_config(
    *,
    config_path: Path | DictConfig = DEFAULT_CONFIG,
    agl_base_url: str | None = None,
    agl_key: str | None = None,
    run_name: str | None = None,
    config_overrides: Sequence[str] = (),
) -> DictConfig:
    verl_pkg = importlib.resources.files("agentlightning.verl")
    with initialize_config_dir(config_dir=str(verl_pkg), version_base=None):
        base_cfg = compose(config_name="config")

    experiment = resolve_experiment(config_path, config_overrides)
    experiment_name = (
        OmegaConf.select(experiment, "experiment.name")
        or OmegaConf.select(experiment, "trainer.experiment_name")
        or base_cfg.trainer.experiment_name
    )
    OmegaConf.set_struct(base_cfg, False)
    base_cfg.agentlightning.local.agent_class = "examples.swe_smith.hierarchical.run:RolloutWorker"
    base_cfg.agentlightning.local.env_map = {
        "ARBAS_AGENT_CONFIG": "input.arbas_agent_config",
        "AGL_RUN_NAME": "input.agl_run_name",
        "DATA_ID": "input.data_id",
    }
    config = OmegaConf.merge(base_cfg, experiment)
    OmegaConf.set_struct(config, False)
    config.pop("experiment", None)
    config.pop("agents", None)

    if agl_base_url:
        config.agentlightning.agl_base_url = agl_base_url
    if agl_key is not None:
        config.agentlightning.agl_key = agl_key

    model_path = str(config.actor_rollout_ref.model.path)
    revision = OmegaConf.select(experiment, "experiment.model_revision")
    vllm_defaults = (
        {
            "tool_call_parser": "qwen3_coder",
            "reasoning_parser": "qwen3",
            "chat_template": str(EXAMPLE_DIR / "qwen35_chat_template.jinja"),
        }
        if _uses_qwen35(model_path)
        else {
            "tool_call_parser": "hermes",
            "chat_template": str(EXAMPLE_DIR / "swe_smith_chat_template.jinja"),
        }
    )
    existing_vllm = OmegaConf.select(config, "actor_rollout_ref.rollout.engine_kwargs.vllm") or OmegaConf.create({})
    if revision:
        config.agentlightning.model_revision = str(revision)
        config.agentlightning.model_name = model_path
        vllm_defaults["served_model_name"] = [model_path]
    OmegaConf.update(
        config,
        "actor_rollout_ref.rollout.engine_kwargs.vllm",
        OmegaConf.merge(vllm_defaults, existing_vllm),
        merge=False,
    )

    config.trainer.experiment_name = run_name or experiment_name
    if os.environ.get("AGL_RUN_DIR"):
        run_dir = Path(os.environ["AGL_RUN_DIR"])
        config.trainer.default_local_dir = str(run_dir / "checkpoints")
        settings = AgentSettings.model_validate(OmegaConf.to_container(experiment.agents, resolve=True))
        if settings.agent_mode == "hierarchical" and settings.oracle.learn and settings.oracle.models:
            if config.agentlightning.get("checkpoint_retention") and settings.oracle.checkpoint:
                raise ValueError("Set oracle.checkpoint to null for training with run checkpoints")
            config.agentlightning.oracle_state_path = str(run_dir / "oracle" / "linucb.pkl")
    if stop_file := os.environ.get("ARBAS_STOP_FILE"):
        config.agentlightning.stop_file = stop_file
    if (
        os.environ.get("ARBAS_PREFETCH_LOCAL_IMAGES") == "1"
        and not config.agentlightning.get("hooks")
        and int(os.environ.get("ARBAS_IMAGE_CACHE_GIB") or 0) > 0
    ):
        config.agentlightning.hooks = "examples.swe_smith.pull_images:ImagePrefetchHook"

    env_vars = OmegaConf.select(config, "ray_kwargs.ray_init.runtime_env.env_vars")
    if env_vars is not None and env_vars.get("MAX_JOBS") is not None:
        env_vars.MAX_JOBS = str(env_vars.MAX_JOBS)
    return config


def prepare_ray(config: DictConfig) -> None:
    from verl.trainer.constants_ppo import get_ppo_ray_runtime_env

    env_path = "ray_kwargs.ray_init.runtime_env.env_vars"
    defaults = get_ppo_ray_runtime_env()["env_vars"]
    env_vars = OmegaConf.merge(defaults, OmegaConf.select(config, env_path))
    if ipc_dir := os.environ.get("VERL_WEIGHT_TRANSFER_IPC_DIR"):
        env_vars.VERL_WEIGHT_TRANSFER_IPC_DIR = ipc_dir
    if cpath := os.environ.get("CPATH"):
        env_vars.CPATH = cpath
    OmegaConf.update(config, env_path, env_vars)


def train(config: DictConfig, *, agent_config_json: str, run_name: str) -> None:
    max_jobs = OmegaConf.select(config, "ray_kwargs.ray_init.runtime_env.env_vars.MAX_JOBS")
    if max_jobs is not None:
        os.environ["MAX_JOBS"] = str(max_jobs)

    import ray

    from agentlightning.verl.entrypoint import run_ppo

    if not config.agentlightning.agl_key:
        raise RuntimeError("AGL_KEY is required")
    if not os.environ.get("AGL_RUN_DIR"):
        raise RuntimeError("Start training with 'bash examples/swe_smith/run.sh train'.")

    train_dataset_path = config.data.train_files
    val_dataset_path = config.data.val_files
    train_dataset = load_split_file(train_dataset_path, agent_config_json=agent_config_json, run_name=run_name)
    count = config.data.get("max_train_instances")
    if count is not None:
        train_dataset = select_distinct_instances(train_dataset, count)
    val_dataset = load_split_file(val_dataset_path, agent_config_json=agent_config_json, run_name=run_name)
    instances = train_dataset + val_dataset
    distinct_repos = sorted({json.loads(row["eval_meta"])["repo"] for row in instances})

    log("=== Preflight ===")
    log(f"  Agent Lightning: {config.agentlightning.agl_base_url}")
    log(f"  model:        {config.actor_rollout_ref.model.path}")
    log(f"  LoRA rank:    {config.actor_rollout_ref.model.lora_rank}")
    log(f"  train file:   {train_dataset_path}")
    log(f"  val file:     {val_dataset_path}")
    log(f"  instances:    {len(instances)}  (train {len(train_dataset)} / val {len(val_dataset)})")
    log(f"  distinct repos (images to prepare): {len(distinct_repos)}")
    gdn_prefill = OmegaConf.select(config, "actor_rollout_ref.rollout.engine_kwargs.vllm.gdn_prefill_backend")
    log(f"  GDN prefill:  {gdn_prefill}")
    log(f"  MAX_JOBS:     {os.environ.get('MAX_JOBS', 'unset')}")

    log("\n=== Start VERL training ===")
    if revision := config.agentlightning.get("model_revision"):
        from huggingface_hub import snapshot_download

        model = config.actor_rollout_ref.model
        log(f"Pinned model snapshot: {model.path}@{revision}")
        model.path = snapshot_download(repo_id=str(model.path), revision=str(revision))

    ray_was_initialized = ray.is_initialized()
    if not ray_was_initialized:
        prepare_ray(config)
    started = time.perf_counter()
    completed = False
    try:
        run_ppo(config=config, train_dataset=train_dataset, val_dataset=val_dataset)
        completed = True
    finally:
        log(f"VERL finished: completed={completed} trainer_wall_s={time.perf_counter() - started:.2f}")
        if not ray_was_initialized:
            ray.shutdown(wait_for_processes=True)


def parse_args() -> tuple[argparse.Namespace, list[str]]:
    parser = argparse.ArgumentParser(description="Train a SWE-smith agent with VERL/GRPO via Agent Lightning")
    parser.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    parser.add_argument("--agl-base-url", default="http://localhost:8080")
    parser.add_argument("--agl-key", default=os.environ.get("AGL_KEY", ""))
    parser.add_argument("--run-name", default=os.environ.get("AGL_RUN_NAME"))
    return parser.parse_known_args()


if __name__ == "__main__":
    main()
