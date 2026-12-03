"""Generate checkpoint-bound predictions and grade them with SWE-bench Verified."""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack, contextmanager
from functools import partial
from pathlib import Path
from tempfile import NamedTemporaryFile, TemporaryDirectory
from typing import TYPE_CHECKING, Any

import httpx
from omegaconf import OmegaConf

from agentlightning.verl.run_checkpoints import complete_checkpoints, read_checkpoint_state

from .experiment import EXAMPLE_DIR, load_dataset
from .hierarchical.config import AgentSettings, Config, resolve_worker_api_keys
from .hierarchical.oracle import ModelRouter
from .hierarchical.run import _solve
from .hierarchical.sandbox import ContainerSandbox
from .preflight import sha256_file, validate_openrouter
from .pull_images import cached_images

if TYPE_CHECKING:
    from collections.abc import Iterator


HARNESS_VERSION = "5.0.2"
POLICY_NAME = "arbas-policy"


def evaluate(
    run_dir: Path,
    *,
    data_dir: Path | None,
    checkpoint: Path | None,
    fixed_subagent: str | None,
    max_workers: int,
) -> None:
    """Resume evaluation of a complete checkpoint using the original held-out split."""
    from .launch import _lock_run_dir

    run_dir = run_dir.expanduser().resolve()
    checkpoint = (
        checkpoint.expanduser().resolve()
        if checkpoint
        else next(iter(complete_checkpoints(run_dir / "checkpoints")), None)
    )
    if checkpoint is None or checkpoint.parent != run_dir / "checkpoints":
        raise ValueError("Choose a complete checkpoint from this run's checkpoints directory")
    state = read_checkpoint_state(checkpoint)
    training_path = run_dir / "training.yaml"
    training = OmegaConf.load(training_path)
    val_path = (
        ((data_dir / "val.jsonl") if data_dir is not None else Path(training.data.val_files)).expanduser().resolve()
    )
    identity = json.loads((run_dir / "run_identity.json").read_text())
    val_hash = sha256_file(val_path)
    if val_hash != identity["data_sha256"]["val"]:
        raise ValueError("Verified data does not match the training run's held-out split")
    rows = load_dataset(val_path)
    if len(rows) != 500 or len({row["instance_id"] for row in rows}) != 500:
        raise ValueError("Expected the full 500-instance Verified split")

    settings = AgentSettings.model_validate(OmegaConf.to_container(training.agents, resolve=True))
    settings.oracle.learn = False
    settings.oracle.feedback = "episode"
    oracle_file = checkpoint / "linucb.pkl"
    if fixed_subagent is not None:
        if settings.agent_mode != "hierarchical" or fixed_subagent not in settings.oracle.models:
            raise ValueError("Select a fixed subagent from this hierarchical run's model pool")
        settings.oracle.models = []
        settings.subagent.model = fixed_subagent
    elif settings.agent_mode == "hierarchical" and settings.oracle.models:
        if not oracle_file.is_file():
            raise ValueError("The chosen hierarchical checkpoint has no LinUCB state")
        settings.oracle.checkpoint = str(oracle_file)
    settings.orchestrator.model = POLICY_NAME
    settings.orchestrator.temperature = float(training.actor_rollout_ref.rollout.val_kwargs.temperature)
    settings.orchestrator.preserve_token_history = False

    rollout = training.actor_rollout_ref.rollout
    template = Path(
        OmegaConf.select(rollout, "engine_kwargs.vllm.chat_template") or (EXAMPLE_DIR / "qwen35_chat_template.jinja")
    ).resolve()
    weights = {
        name: sha256_file(checkpoint / name)
        for name in sorted(state["files"])
        if name.startswith("actor/model_world_size_")
    }
    binding = {
        "checkpoint": state["step"],
        "weights_sha256": weights,
        "training_config_sha256": sha256_file(training_path),
        "seed_model_revision": training.experiment.model_revision,
        "chat_template_sha256": sha256_file(template),
        "verified_sha256": val_hash,
        "linucb_sha256": sha256_file(oracle_file) if settings.oracle.checkpoint == str(oracle_file) else None,
        "fixed_subagent": fixed_subagent,
        "harness": HARNESS_VERSION,
    }
    fingerprint = hashlib.sha256(json.dumps(binding, sort_keys=True).encode()).hexdigest()
    output = run_dir / "verified" / fingerprint[:20]
    harness_python = EXAMPLE_DIR.parent.parent / ".venv-verified" / "bin" / "python"
    if not harness_python.is_file():
        raise RuntimeError("Install the evaluation environment with setup_training.sh --verified")
    subprocess.run(
        [
            str(harness_python),
            "-c",
            f'from importlib.metadata import version; assert version("swebench") == "{HARNESS_VERSION}"',
        ],
        check=True,
    )
    with _lock_run_dir(output):
        manifest = output / "identity.json"
        if manifest.exists() and json.loads(manifest.read_text()) != binding:
            raise ValueError("Evaluation directory contains a different checkpoint or configuration")
        _save_json(manifest, binding)
        prediction_dir = output / "predictions"
        prediction_dir.mkdir(exist_ok=True)
        predictions = {}
        for row in rows:
            instance_id = row["instance_id"]
            path = prediction_dir / (instance_id + ".json")
            if path.is_file():
                prediction = json.loads(path.read_text())
                if prediction["instance_id"] != instance_id or prediction["model_name_or_path"] != fingerprint:
                    raise ValueError(f"Prediction {path} belongs to a different instance or checkpoint")
                predictions[instance_id] = prediction
        logs_dir = output / "logs" / "run_evaluation" / "verified" / fingerprint
        pending = [
            row
            for row in rows
            if row["instance_id"] not in predictions
            or (
                predictions[row["instance_id"]]["model_patch"]
                and not (logs_dir / row["instance_id"] / "report.json").is_file()
            )
        ]
        with ExitStack() as serving:
            config = None
            if len(predictions) < len(rows):
                validate_openrouter(settings)
                url, key = serving.enter_context(_serve_checkpoint(checkpoint, output, template, rollout))
                subagent_key, _ = resolve_worker_api_keys(settings, os.environ)
                config = Config(
                    **settings.model_dump(),
                    mode="inference",
                    orchestrator_base_url=url,
                    orchestrator_api_key=key,
                    subagent_api_key=subagent_key,
                )
            cache_bytes = settings.sandbox.image_cache_gib * 1024**3
            for start in range(0, len(pending), max_workers):
                batch = pending[start : start + max_workers]
                missing = [row for row in batch if row["instance_id"] not in predictions]
                with cached_images([row["image"] for row in batch], cache_bytes):
                    if missing:
                        assert config is not None
                        predict = partial(
                            _predict,
                            config=config,
                            output=output,
                            prediction_dir=prediction_dir,
                            fingerprint=fingerprint,
                        )
                        with ThreadPoolExecutor(max_workers=max_workers) as pool:
                            for prediction in pool.map(predict, missing):
                                predictions[prediction["instance_id"]] = prediction
                    instance_ids = [
                        row["instance_id"] for row in batch if predictions[row["instance_id"]]["model_patch"]
                    ]
                    if instance_ids:
                        with NamedTemporaryFile(mode="w", dir=output, suffix=".jsonl", encoding="utf-8") as batch_file:
                            batch_file.writelines(json.dumps(predictions[i]) + "\n" for i in instance_ids)
                            batch_file.flush()
                            _grade(harness_python, val_path, output, Path(batch_file.name), max_workers, instance_ids)

        predictions_path = output / "predictions.jsonl"
        temporary = predictions_path.with_suffix(".tmp")
        temporary.write_text("".join(json.dumps(predictions[row["instance_id"]]) + "\n" for row in rows))
        temporary.replace(predictions_path)
        _grade(harness_python, val_path, output, predictions_path, max_workers)


@contextmanager
def _serve_checkpoint(checkpoint: Path, output: Path, template: Path, rollout: Any) -> Iterator[tuple[str, str]]:
    from .launch import _allocate_ephemeral_port, _scratch_dir, _stop_process

    with TemporaryDirectory(dir=_scratch_dir(), prefix="arbas-eval-") as scratch:
        model = str(Path(scratch) / "model")
        subprocess.run(
            [
                sys.executable,
                "-m",
                "verl.model_merger",
                "merge",
                "--backend",
                "fsdp",
                "--local_dir",
                str(checkpoint / "actor"),
                "--target_dir",
                model,
            ],
            check=True,
        )
        host = "127.0.0.1"
        port = _allocate_ephemeral_port(host)
        key = secrets.token_urlsafe(24)
        command = [
            str(Path(sys.executable).with_name("vllm")), "serve", model,
            "--host", host, "--port", str(port), "--served-model-name", POLICY_NAME,
            "--chat-template", str(template), "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_coder",
            "--reasoning-parser", "qwen3", "--gdn-prefill-backend", "triton",
            "--max-model-len", str(rollout.max_model_len), "--dtype", "bfloat16", "--enforce-eager",
            "--gpu-memory-utilization", str(rollout.gpu_memory_utilization),
        ]  # fmt: skip
        with (output / "vllm.log").open("a") as log:
            process = subprocess.Popen(
                command,
                stdout=log,
                stderr=subprocess.STDOUT,
                env={**os.environ, "VLLM_API_KEY": key},
                start_new_session=True,
            )
            try:
                url = f"http://{host}:{port}/v1"
                with httpx.Client(timeout=3, headers={"Authorization": f"Bearer {key}"}) as client:
                    for _ in range(600):
                        if process.poll() is not None:
                            break
                        try:
                            if client.get(f"{url}/models").is_success:
                                break
                        except httpx.HTTPError:
                            pass
                        time.sleep(1)
                    else:
                        raise RuntimeError("Evaluation vLLM did not become ready within ten minutes")
                if process.poll() is not None:
                    raise RuntimeError(f"Evaluation vLLM exited; see {output / 'vllm.log'}")
                yield url, key
            finally:
                _stop_process(process)


def _predict(
    row: dict[str, Any], config: Config, output: Path, prediction_dir: Path, fingerprint: str
) -> dict[str, Any]:
    instance_id = row["instance_id"]
    with ContainerSandbox(
        row["image"],
        f"arbas-verified-{secrets.token_hex(8)}",
        run_dir=output,
        cpus=config.sandbox.cpus,
        memory=config.sandbox.memory,
    ) as box:
        box.setup_verified(row["base_commit"])
        router = (
            ModelRouter(config, run_dir=output)
            if config.agent_mode == "hierarchical" and config.oracle.models
            else None
        )
        swarm = _solve(row["problem_statement"], config, box, router)
        if swarm.orchestrator.infrastructure_error or any(a.infrastructure_error for a in swarm.assignments):
            raise RuntimeError(f"Model request failed on {instance_id}; restart evaluation to retry")
        patch = box.capture_patch()
    prediction = {"instance_id": instance_id, "model_name_or_path": fingerprint, "model_patch": patch}
    _save_json(prediction_dir / (instance_id + ".json"), prediction)
    return prediction


def _grade(
    python: Path,
    val: Path,
    output: Path,
    predictions_path: Path,
    max_workers: int,
    instance_ids: list[str] | None = None,
) -> None:
    command = [
        str(python), "-m", "swebench.harness.run_evaluation", "--dataset_name", str(val),
        "--predictions_path", str(predictions_path), "--run_id", "verified",
        "--max_workers", str(max_workers),
    ]  # fmt: skip
    if instance_ids is None:
        command.extend(["--rewrite_reports", "true"])
    else:
        command.extend(["--instance_ids", *instance_ids])
    subprocess.run(command, cwd=output, check=True)


def _save_json(path: Path, payload: dict[str, Any]) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2))
    temporary.replace(path)
