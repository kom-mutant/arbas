"""Load SWE-smith experiment settings and select their datasets and images."""

from __future__ import annotations

import json
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from omegaconf import DictConfig, OmegaConf

from arbas.config import AgentSettings

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def load_experiment_config(config_path: Path) -> DictConfig:
    path = config_path.expanduser().resolve()
    config = _load_mapping(path)
    override_data = config.get("data")
    if override_data is not None and not isinstance(override_data, Mapping):
        raise ValueError(f"Expected mapping in data section of {path}")

    base_path = path
    if base_file := config.pop("base", None):
        base_file = Path(base_file).expanduser()
        base_path = path.parent / base_file
        if not base_path.is_file():
            base_path = CONFIG_DIR / base_file
        base = _load_mapping(base_path)
        if "base" in base:
            raise ValueError(f"Base config {base_path} cannot include another base config.")
        base.merge_with(config)
        config = base

    data = config.get("data")
    if data is not None:
        if not isinstance(data, DictConfig):
            raise ValueError(f"Expected mapping in data section of {path}")
        for field in ("train_files", "val_files"):
            if data.get(field):
                origin = path if field in (override_data or {}) else base_path.resolve()
                data[field] = str(origin.parent / Path(str(data[field])).expanduser())
    return config


def agent_settings(experiment: DictConfig) -> AgentSettings:
    agents = OmegaConf.to_container(experiment.agents, resolve=True)
    if not isinstance(agents, dict):
        raise ValueError("agents section in config must be a mapping")
    return AgentSettings.model_validate(agents)


def _load_mapping(path: Path) -> DictConfig:
    config = OmegaConf.load(path)
    if not isinstance(config, DictConfig):
        raise ValueError(f"Expected mapping in {path}")
    return config


def select_distinct_instances(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    if count <= 0:
        raise ValueError("max_train_instances must be positive")
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        selected.setdefault(row["instance_id"], row)
        if len(selected) == count:
            return list(selected.values())
    raise ValueError(f"Need {count} distinct training tasks, found {len(selected)}")


def load_dataset(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as file:
        items = [json.loads(line) for line in file if line.strip()]
    if not items:
        raise ValueError(f"Dataset is empty: {path}")
    return items


def distinct_images(dataset: list[dict[str, Any]], limit: int | None) -> list[str]:
    if limit is not None:
        dataset = select_distinct_instances(dataset, limit)
    images: dict[str, None] = {}
    for item in dataset:
        image = item.get("image_name")
        if not image:
            raise ValueError(f"Instance {item.get('instance_id')} missing 'image_name'")
        images[image] = None
    return list(images)


def uses_validation(config: Mapping[str, Any]) -> bool:
    trainer = config.get("trainer") or {}
    return trainer.get("val_before_train", True) or (trainer.get("test_freq") or -1) > 0


def images_for_splits(train: list[dict[str, Any]], val: list[dict[str, Any]], limit: int | None) -> list[str]:
    images = distinct_images(train, limit)
    return list(dict.fromkeys(images + distinct_images(val, None)))


def experiment_images(config: Mapping[str, Any]) -> list[str]:
    data = config["data"]
    train = load_dataset(Path(data["train_files"]))
    val = load_dataset(Path(data["val_files"])) if uses_validation(config) else []
    return images_for_splits(train, val, data.get("max_train_instances"))
