import os
from pathlib import Path

import pytest

from agentlightning.verl.run_checkpoints import (
    complete_checkpoints,
    discard_unpublished_checkpoints,
    prune_rollout_traces,
    publish_checkpoint,
    restore_oracle,
)


def _write_checkpoint(root: Path, step: int) -> None:
    checkpoint = root / f"global_step_{step}"
    actor = checkpoint / "actor"
    actor.mkdir(parents=True)
    (actor / "fsdp_config.json").write_text('{"world_size": 1}')
    for kind in ("model", "optim", "extra_state"):
        (actor / f"{kind}_world_size_1_rank_0.pt").write_bytes(kind.encode())
    (checkpoint / "data.pt").write_bytes(b"dataset state")


@pytest.mark.parametrize("keep", [1, 2])
def test_interrupted_checkpoint_preserves_weights_and_router_state(tmp_path, keep):
    root = tmp_path / "checkpoints"
    oracle = tmp_path / "linucb.pkl"
    oracle.write_bytes(b"router at step 1")
    first = publish_checkpoint(root, 1, 1, lambda staging: _write_checkpoint(staging, 1), oracle, keep=keep)

    oracle.write_bytes(b"uncommitted router update")

    def interrupted(staging):
        (staging / "global_step_2").mkdir()
        raise RuntimeError("checkpoint writer stopped")

    with pytest.raises(RuntimeError, match="checkpoint writer stopped"):
        publish_checkpoint(root, 2, 1, interrupted, oracle, keep=keep)

    abandoned = root / ".checkpoint-abandoned"
    _write_checkpoint(abandoned, 3)
    assert complete_checkpoints(root) == [first]
    assert (root / "latest_checkpointed_iteration.txt").read_text() == "1"

    discard_unpublished_checkpoints(root)
    restore_oracle(first, oracle)
    assert not abandoned.exists()
    assert oracle.read_bytes() == b"router at step 1"


@pytest.mark.parametrize("keep", [1, 2])
def test_retention_prunes_complete_checkpoints_and_rejects_missing_rank_state(tmp_path, keep):
    for step in range(1, 4):
        publish_checkpoint(
            tmp_path, step, 1, lambda staging, current=step: _write_checkpoint(staging, current), None, keep=keep
        )

    latest, *previous = complete_checkpoints(tmp_path)
    assert latest.name == "global_step_3"
    assert [path.name for path in previous] == (["global_step_2"] if keep == 2 else [])
    assert not (tmp_path / "global_step_1").exists()
    assert (tmp_path / "global_step_2").exists() == (keep == 2)

    (latest / "actor/extra_state_world_size_1_rank_0.pt").unlink()
    assert complete_checkpoints(tmp_path) == previous


def test_trace_pruning_preserves_the_recent_episode_and_an_inflight_worker(tmp_path):
    old = tmp_path / "agl-rollout-old"
    recent = tmp_path / "agl-rollout-recent"
    inflight = tmp_path / "agl-rollout-inflight"
    for directory in (old, recent, inflight):
        directory.mkdir()
    (old / "episode.json.gz").write_bytes(b"a" * 100)
    (recent / "episode.json.gz").write_bytes(b"b" * 100)
    (inflight / "episode.log").write_text("running")
    os.utime(old, (1, 1))
    os.utime(recent, (2, 2))

    prune_rollout_traces(tmp_path, 100)

    assert not old.exists()
    assert recent.exists()
    assert inflight.exists()
