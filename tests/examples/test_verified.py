import json
import subprocess
from contextlib import contextmanager
from pathlib import Path
from threading import Barrier

import pytest
from omegaconf import OmegaConf

from examples.swe_smith import pull_images, verified
from examples.swe_smith.experiment import load_experiment_config


def test_image_cache_drops_missing_entries_and_keeps_the_current_batch(tmp_path, monkeypatch):
    images: set[str] = set()

    def docker(argv, **_):
        match argv[1:]:
            case ["info", "--format", "{{.DockerRootDir}}"]:
                return b"/docker-root"
            case ["image", "inspect", "--format", "{{.Size}}", name]:
                assert name in images
                return b"60"
            case ["image", "inspect", name]:
                return subprocess.CompletedProcess(argv, int(name not in images))
            case ["pull", name]:
                images.add(name)
                return subprocess.CompletedProcess(argv, 0)
            case ["ps", "-aq", "--filter", _]:
                return b""
            case ["image", "rm", name]:
                images.remove(name)
                return subprocess.CompletedProcess(argv, 0)
        pytest.fail(f"Unexpected Docker command: {argv}")

    from tests.examples.test_swe_smith_images import _mock_docker

    _mock_docker(monkeypatch, docker)
    monkeypatch.setattr(pull_images.subprocess, "check_output", docker)
    monkeypatch.setenv("SLURM_CACHE_DIR", str(tmp_path))
    with pull_images.cached_image("removed-outside", 120):
        assert images == {"removed-outside"}
    images.remove("removed-outside")

    with pull_images.cached_images(["first", "second"], 120):
        assert images == {"first", "second"}
    (index,) = tmp_path.glob("arbas-images-*/index.json")
    assert set(json.loads(index.read_text())) == {"first", "second"}


def test_verified_predicts_in_parallel_grades_each_batch_and_resumes(tmp_path, monkeypatch):
    run_dir = tmp_path / "run"
    checkpoint = run_dir / "checkpoints" / "global_step_1"
    checkpoint.mkdir(parents=True)
    monkeypatch.setattr(verified, "read_checkpoint_state", lambda _: {"step": 1, "files": {}})

    training = load_experiment_config(verified.EXAMPLE_DIR / "training.yaml")
    training.agents.agent_mode = "single"
    training.actor_rollout_ref.rollout.engine_kwargs.vllm.chat_template = str(
        verified.EXAMPLE_DIR / "qwen35_chat_template.jinja"
    )
    OmegaConf.save(training, run_dir / "training.yaml")
    val_path = tmp_path / "val.jsonl"
    rows = [{"instance_id": str(i), "image": f"image-{i}"} for i in range(500)]
    val_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    verified._save_json(run_dir / "run_identity.json", {"data_sha256": {"val": verified.sha256_file(val_path)}})
    monkeypatch.setattr(verified, "EXAMPLE_DIR", tmp_path / "examples" / "swe_smith")
    harness_python = tmp_path / ".venv-verified" / "bin" / "python"
    harness_python.parent.mkdir(parents=True)
    harness_python.touch()

    ready = Barrier(2, timeout=5)
    predicted = []
    protected = set()
    graded = []
    serve_count = 0
    report_count = 0

    @contextmanager
    def serve(*_):
        nonlocal serve_count
        serve_count += 1
        yield "http://127.0.0.1/v1", "fixture"

    @contextmanager
    def cache(images, _):
        assert not protected
        protected.update(images)
        try:
            yield
        finally:
            protected.clear()

    def predict(row, *, config, output, prediction_dir, fingerprint):
        assert row["image"] in protected
        instance_id = row["instance_id"]
        if instance_id in {"0", "1"}:
            ready.wait()
        predicted.append(instance_id)
        prediction = {
            "instance_id": instance_id,
            "model_name_or_path": fingerprint,
            "model_patch": "patch" if int(instance_id) < 4 else "",
        }
        verified._save_json(prediction_dir / (instance_id + ".json"), prediction)
        return prediction

    def harness(argv, *, check, cwd=None):
        nonlocal report_count
        assert argv[0] == str(harness_python) and check
        if argv[1] == "-c":
            assert 'version("swebench") == "5.0.2"' in argv[2]
            return
        assert argv[1:3] == ["-m", "swebench.harness.run_evaluation"]
        predictions = verified.load_dataset(Path(argv[argv.index("--predictions_path") + 1]))
        if "--rewrite_reports" in argv:
            assert not protected
            assert [p["instance_id"] for p in predictions] == [row["instance_id"] for row in rows]
            report_count += 1
            return
        instances = argv[argv.index("--instance_ids") + 1 :]
        assert [p["instance_id"] for p in predictions] == instances
        assert all(f"image-{i}" in protected for i in instances)
        graded.append(instances)
        for prediction in predictions:
            report = cwd / "logs/run_evaluation/verified" / prediction["model_name_or_path"] / prediction["instance_id"]
            report.mkdir(parents=True)
            (report / "report.json").write_text("{}")
            if len(graded) == 1:
                raise subprocess.CalledProcessError(1, argv)  # interruption after grading one task

    monkeypatch.setattr(verified, "_serve_checkpoint", serve)
    monkeypatch.setattr(verified, "_predict", predict)
    monkeypatch.setattr(verified, "cached_images", cache)
    monkeypatch.setattr(verified.subprocess, "run", harness)

    def evaluate():
        verified.evaluate(run_dir, data_dir=tmp_path, checkpoint=checkpoint, fixed_subagent=None, max_workers=2)

    with pytest.raises(subprocess.CalledProcessError):
        evaluate()
    (manifest,) = run_dir.glob("verified/*/identity.json")
    identity = manifest.read_bytes()
    assert sorted(predicted) == ["0", "1"]

    evaluate()
    assert len(predicted) == 500 and len(set(predicted)) == 500
    assert graded == [["0", "1"], ["1", "2"], ["3"]]
    assert manifest.read_bytes() == identity
    assert serve_count == 2
    assert report_count == 1

    evaluate()
    assert len(predicted) == 500 and len(graded) == 3
    assert serve_count == 2
    assert report_count == 2
