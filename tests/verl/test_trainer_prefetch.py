from __future__ import annotations

import importlib
import importlib.util
import json
import sys
import types
from contextlib import nullcontext
from pathlib import Path
from typing import ClassVar
from unittest.mock import Mock

import numpy as np
from omegaconf import OmegaConf

from agentlightning.hooks import RolloutHooks, load_hooks
from agentlightning.verl.run_checkpoints import read_checkpoint_state
from examples.swe_smith import pull_images, train_smith_agent


class _FakeStatefulDataLoader:
    """Minimal stateful dataloader mirroring StatefulDataLoader index persistence."""

    def __init__(self, batches: list[dict[str, object]]) -> None:
        self._batches = list(batches)
        self._index = 0

    def __len__(self) -> int:
        return len(self._batches)

    def __iter__(self):
        idx = self._index
        while idx < len(self._batches):
            self._index = idx + 1
            yield self._batches[idx]
            idx += 1
        self._index = 0

    def state_dict(self) -> dict[str, int]:
        return {"next_idx": self._index}

    def load_state_dict(self, state: dict[str, int]) -> None:
        self._index = int(state["next_idx"])


class _RecordingHook(RolloutHooks):
    def __init__(self) -> None:
        self.calls: list[tuple[list[str], list[str] | None]] = []
        self.shut_down = False

    def on_step_batches(self, current_batch, next_batch=None) -> None:
        curr = [str(x) for x in current_batch["image_name"]]
        nxt = [str(x) for x in next_batch["image_name"]] if next_batch is not None else None
        self.calls.append((curr, nxt))

    def on_shutdown(self) -> None:
        self.shut_down = True


def _import_trainer_module(monkeypatch):
    class _DummyRayPPOTrainer:
        saved_loader_states: ClassVar[list[dict[str, int]]] = []
        saved_dirs: ClassVar[list[str]] = []

        def _save_checkpoint(self) -> None:
            self.saved_dirs.append(self.config.trainer.default_local_dir)
            state = self.train_dataloader.state_dict()
            self.saved_loader_states.append(state)
            ckpt = Path(self.config.trainer.default_local_dir) / f"global_step_{self.global_steps}"
            actor = ckpt / "actor"
            actor.mkdir(parents=True, exist_ok=True)
            (ckpt / "data.pt").write_text(json.dumps(state))
            (actor / "fsdp_config.json").write_text(json.dumps({"world_size": 1}))
            for kind in ("model", "optim", "extra_state"):
                (actor / f"{kind}_world_size_1_rank_0.pt").write_bytes(b"ok")

        def _load_checkpoint(self) -> None:
            return None

    if importlib.util.find_spec("verl") is not None:
        trainer_module = importlib.import_module("agentlightning.verl.trainer")
        base = trainer_module.RayPPOTrainer
        monkeypatch.setattr(base, "_save_checkpoint", _DummyRayPPOTrainer._save_checkpoint)
        monkeypatch.setattr(base, "_load_checkpoint", _DummyRayPPOTrainer._load_checkpoint)
        monkeypatch.setattr(base, "saved_loader_states", [], raising=False)
        monkeypatch.setattr(base, "saved_dirs", [], raising=False)
        return trainer_module, base

    def pkg(name: str) -> types.ModuleType:
        mod = types.ModuleType(name)
        mod.__path__ = []
        return mod

    verl_pkg = pkg("verl")
    verl_pkg.DataProto = object
    verl_trainer_pkg = pkg("verl.trainer")
    verl_ppo_pkg = pkg("verl.trainer.ppo")
    ray_trainer_mod = types.ModuleType("verl.trainer.ppo.ray_trainer")
    ray_trainer_mod.AdvantageEstimator = object
    ray_trainer_mod.RayPPOTrainer = _DummyRayPPOTrainer
    ray_trainer_mod.apply_kl_penalty = lambda *a, **kw: None
    ray_trainer_mod.compute_advantage = lambda *a, **kw: None
    ray_trainer_mod.compute_response_mask = lambda *a, **kw: None
    core_algos_mod = types.ModuleType("verl.trainer.ppo.core_algos")
    core_algos_mod.register_policy_loss = lambda _name: lambda fn: fn
    metric_mod = types.ModuleType("verl.trainer.ppo.metric_utils")
    metric_mod.compute_data_metrics = lambda *a, **kw: {}
    metric_mod.compute_throughout_metrics = lambda *a, **kw: {}
    metric_mod.compute_timing_metrics = lambda *a, **kw: {}
    corr_mod = types.ModuleType("verl.trainer.ppo.rollout_corr_helper")
    corr_mod.apply_bypass_mode = lambda *a, **kw: None
    verl_utils_pkg = pkg("verl.utils")
    verl_tf_mod = types.ModuleType("verl.utils.torch_functional")
    verl_metric_mod = types.ModuleType("verl.utils.metric")
    verl_metric_mod.reduce_metrics = lambda x: x
    prof_mod = pkg("verl.utils.profiler")
    prof_perf_mod = types.ModuleType("verl.utils.profiler.performance")
    prof_perf_mod.marked_timer = lambda *a, **kw: None
    ray_utils_mod = types.ModuleType("verl.utils.ray_utils")
    ray_utils_mod.auto_await = lambda fn: fn
    tracking_mod = types.ModuleType("verl.utils.tracking")
    tracking_mod.Tracking = object

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = object
    tensordict_mod = types.ModuleType("tensordict")
    tensordict_mod.TensorDict = dict

    stubs = {
        "torch": torch_mod,
        "tensordict": tensordict_mod,
        "verl": verl_pkg,
        "verl.trainer": verl_trainer_pkg,
        "verl.trainer.ppo": verl_ppo_pkg,
        "verl.trainer.ppo.ray_trainer": ray_trainer_mod,
        "verl.trainer.ppo.core_algos": core_algos_mod,
        "verl.trainer.ppo.metric_utils": metric_mod,
        "verl.trainer.ppo.rollout_corr_helper": corr_mod,
        "verl.utils": verl_utils_pkg,
        "verl.utils.torch_functional": verl_tf_mod,
        "verl.utils.metric": verl_metric_mod,
        "verl.utils.profiler": prof_mod,
        "verl.utils.profiler.performance": prof_perf_mod,
        "verl.utils.ray_utils": ray_utils_mod,
        "verl.utils.tracking": tracking_mod,
    }
    for name, mod in stubs.items():
        if name not in sys.modules:
            monkeypatch.setitem(sys.modules, name, mod)
    for mod_name in (
        "agentlightning.verl.per_rollout_loss",
        "agentlightning.verl.rollout_adapter",
        "agentlightning.verl.rollout_level_advantage",
        "agentlightning.verl.trainer",
    ):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)
    return importlib.import_module("agentlightning.verl.trainer"), _DummyRayPPOTrainer


def _make_trainer(
    trainer_cls, batches: list[dict[str, object]], hook: RolloutHooks, tmp_path: Path, retention: int = 1
):
    trainer = object.__new__(trainer_cls)
    trainer.is_async = False
    trainer.epoch = 1
    trainer.global_steps = 1
    trainer.total_training_steps = 6
    trainer.train_dataloader = _FakeStatefulDataLoader(batches)
    trainer._train_dataloader_iter = None
    trainer._prefetched_batch = None
    trainer._checkpoint_dataloader_state = None
    trainer._checkpoint_epoch = None
    trainer._hooks = hook
    trainer._carry_over_rollouts = []
    trainer.config = OmegaConf.create(
        {
            "trainer": {
                "total_epochs": 2,
                "default_local_dir": str(tmp_path / "checkpoints"),
            },
            "agentlightning": {
                "hooks": "in-memory",
                "checkpoint_retention": retention,
                "oracle_state_path": None,
                "rollout_trace_limit_gib": 0,
            },
        }
    )
    return trainer


def test_wandb_step_keeps_only_dashboard_metrics_without_filtering_console(monkeypatch) -> None:
    trainer_module, _ = _import_trainer_module(monkeypatch)
    tracking = Mock()
    wandb = Mock()
    tracking.logger = {"console": object(), "wandb": wandb}
    data = {"quality/rollout_solve_rate": 0.5, "actor/grad_norm": 1.2, "rollout_corr/diagnostic": 0.9}

    trainer_module._log_step_metrics(tracking, data, 4, wandb_metrics=["quality/*", "actor/grad_norm"])

    tracking.log.assert_called_once_with(data=data, step=4, backend={"console"})
    wandb.log.assert_called_once_with(
        data={"quality/rollout_solve_rate": 0.5, "actor/grad_norm": 1.2}, step=4, commit=True
    )


def test_image_prefetch_hook_runs_current_then_next_and_shuts_down(monkeypatch) -> None:
    monkeypatch.setenv("ARBAS_IMAGE_CACHE_GIB", "120")
    hook = load_hooks("examples.swe_smith.pull_images:ImagePrefetchHook")

    calls: list[tuple[list[str], int, int]] = []

    def fake_prefetch(images, *, cache_bytes=0, max_workers=2, cancel=None):
        calls.append((list(images), cache_bytes, max_workers))
        return []

    monkeypatch.setattr(pull_images, "prefetch_images", fake_prefetch)
    try:
        hook.on_step_batches(
            {"image_name": np.array(["img/a", "img/b", "img/a"], dtype=object)},
            {"image_name": np.array(["img/b", "img/c"], dtype=object)},
        )
        hook.wait_idle(timeout=5.0)
    finally:
        hook.on_shutdown()

    assert calls == [
        (["img/a", "img/b"], 120 * 1024**3, 4),
        (["img/c"], 120 * 1024**3, 2),
    ]


def test_trainer_lookahead_prefetch_preserves_sequence_and_checkpoint_resume(monkeypatch, tmp_path) -> None:
    trainer_mod, base_cls = _import_trainer_module(monkeypatch)
    base_cls.saved_loader_states = []
    base_cls.saved_dirs = []

    batches = [
        {"image_name": ["img/0"]},
        {"image_name": ["img/1"]},
        {"image_name": ["img/2"]},
    ]
    hook = _RecordingHook()
    trainer = _make_trainer(trainer_mod.AgentLightningRayPPOTrainer, batches, hook, tmp_path, retention=1)

    yielded: list[tuple[str, int]] = []
    saved_states: list[tuple[int, dict[str, int], int, dict[str, int]]] = []
    for step in range(1, 7):
        trainer.global_steps = step
        batch = trainer._next_train_batch_dict_for_rollout()
        yielded.append((batch["image_name"][0], trainer.epoch))
        trainer._save_checkpoint()
        latest = Path(trainer.config.trainer.default_local_dir) / f"global_step_{step}"
        state = read_checkpoint_state(latest)
        disk_data_state = json.loads((latest / "data.pt").read_text())
        saved_states.append((step, base_cls.saved_loader_states[-1], state["epoch"], disk_data_state))

    assert yielded == [
        ("img/0", 1),
        ("img/1", 1),
        ("img/2", 1),
        ("img/0", 2),
        ("img/1", 2),
        ("img/2", 2),
    ]
    assert hook.calls == [
        (["img/0"], ["img/1"]),
        (["img/1"], ["img/2"]),
        (["img/2"], ["img/0"]),
        (["img/0"], ["img/1"]),
        (["img/1"], ["img/2"]),
        (["img/2"], None),
    ]

    # Resuming from step 1 (mid-epoch, when step 1 already peeked batch 1!) must NOT skip batch 1.
    _, step1_mem_state, step1_epoch, step1_disk_state = saved_states[0]
    assert step1_mem_state == {"next_idx": 1}
    assert step1_disk_state == {"next_idx": 1}
    assert step1_epoch == 1

    # Resuming from step 3 (last batch of epoch 1, when lookahead peeked epoch 2 batch 0) must keep epoch=1 in metadata
    # and resume into epoch 2 batch 0 cleanly.
    _, step3_mem_state, step3_epoch, step3_disk_state = saved_states[2]
    assert step3_mem_state == {"next_idx": 3}
    assert step3_disk_state == {"next_idx": 3}
    assert step3_epoch == 1

    resumed_loader = _FakeStatefulDataLoader(batches)
    resumed_loader.load_state_dict(step1_disk_state)
    resumed_hook = _RecordingHook()
    resumed = _make_trainer(
        trainer_mod.AgentLightningRayPPOTrainer, batches, resumed_hook, tmp_path / "resumed", retention=1
    )
    resumed.train_dataloader = resumed_loader
    resumed.global_steps = 1
    resumed._prefetched_batch = ({"image_name": ["stale"]}, 99)
    resumed._load_checkpoint()
    assert resumed._prefetched_batch is None
    assert resumed.epoch == 1
    resumed.global_steps = 2
    assert resumed._next_train_batch_dict_for_rollout()["image_name"] == ["img/1"]

    resumed_e2_loader = _FakeStatefulDataLoader(batches)
    resumed_e2_loader.load_state_dict(step3_disk_state)
    resumed_e2 = _make_trainer(
        trainer_mod.AgentLightningRayPPOTrainer, batches, _RecordingHook(), tmp_path / "resumed-e2", retention=1
    )
    resumed_e2.train_dataloader = resumed_e2_loader
    resumed_e2.epoch = 1
    resumed_e2.global_steps = 4
    assert resumed_e2._next_train_batch_dict_for_rollout()["image_name"] == ["img/0"]
    assert resumed_e2.epoch == 2

    # Also verify non-retention checkpoint_retention=0 path preserves pre-peek dataloader state_dict.
    plain_trainer = _make_trainer(
        trainer_mod.AgentLightningRayPPOTrainer, batches, _RecordingHook(), tmp_path / "plain", retention=0
    )
    plain_trainer.global_steps = 1
    assert plain_trainer._next_train_batch_dict_for_rollout()["image_name"] == ["img/0"]
    assert plain_trainer.train_dataloader.state_dict() == {"next_idx": 2}
    plain_trainer._save_checkpoint()
    assert base_cls.saved_loader_states[-1] == {"next_idx": 1}
    assert plain_trainer.train_dataloader.state_dict() == {"next_idx": 2}


def test_build_config_wires_prefetch_hook_only_for_local_cached_runs(monkeypatch) -> None:
    cfg_path = train_smith_agent.EXAMPLE_DIR / "training.yaml"
    if importlib.util.find_spec("verl") is None:
        base_cfg = OmegaConf.load(Path(__file__).resolve().parents[2] / "agentlightning" / "verl" / "config.yaml")
        base_cfg.pop("defaults", None)
        base_cfg.pop("hydra", None)
        base_cfg.trainer = OmegaConf.create({"experiment_name": "default"})
        monkeypatch.setattr(train_smith_agent, "initialize_config_dir", lambda **_: nullcontext())
        monkeypatch.setattr(
            train_smith_agent, "compose", lambda **_: OmegaConf.create(OmegaConf.to_container(base_cfg))
        )

    monkeypatch.delenv("ARBAS_PREFETCH_LOCAL_IMAGES", raising=False)
    monkeypatch.delenv("ARBAS_IMAGE_CACHE_GIB", raising=False)
    monkeypatch.delenv("ARBAS_STOP_FILE", raising=False)
    assert train_smith_agent.build_config(config_path=cfg_path).agentlightning.hooks is None

    monkeypatch.setenv("ARBAS_PREFETCH_LOCAL_IMAGES", "1")
    monkeypatch.setenv("ARBAS_IMAGE_CACHE_GIB", "0")
    assert train_smith_agent.build_config(config_path=cfg_path).agentlightning.hooks is None

    monkeypatch.setenv("ARBAS_IMAGE_CACHE_GIB", "120")
    configured = train_smith_agent.build_config(config_path=cfg_path)
    assert configured.agentlightning.hooks == "examples.swe_smith.pull_images:ImagePrefetchHook"
