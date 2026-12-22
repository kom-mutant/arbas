"""Reproduce the feature audit on the first 11 steps of hierarchical-grpo-12229."""

import gzip
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np

from arbas.routing.oracle import _assignment_features
from arbas.types import AssignmentResult, TaskAssignment


def episodes(root: Path):
    windows = []
    for line in (root / "hierarchical-trainer.log").read_text().splitlines():
        if "timing/step_start_wall:" in line:
            start = float(line.split("timing/step_start_wall:")[1].split()[0])
            duration = float(line.split("timing_s/step:")[1].split()[0])
            windows.append((start, start + duration))
    for path in sorted(root.glob("rollouts/*/*.json.gz")):
        with gzip.open(path) as stream:
            episode = json.load(stream)
        timestamp = datetime.fromisoformat(episode["started_at"]).timestamp()
        if episode["reward_published"] and any(start <= timestamp <= end for start, end in windows[:11]):
            yield episode


def rows(episode):
    history = []
    turn = 0
    for message in episode["orchestrator"]["messages"]:
        turn += message["role"] == "assistant"
        if message["role"] != "tool" or not message["content"].startswith('{"profile"'):
            continue
        raw = episode["assignments"][len(history)]
        payload = json.loads(raw["messages"][1]["content"])
        role = raw["profile"]
        assert json.loads(message["content"])["profile"] == role
        assignment = TaskAssignment.model_validate(raw["assignment"])
        same_role = [result for result in history if result.profile == role]
        features = _assignment_features(
            payload["original_issue"],
            role,
            assignment,
            turn=turn,
            max_turns=episode["config"]["orchestrator"]["max_turns"],
            same_role=same_role,
            workspace_files=payload["workspace_files"],
            prior_results="",
        )._asdict()
        assert raw["model"] == "deepseek/deepseek-v4.1-flash"
        features["previous_model"] = bool(same_role)
        edit_first = features.pop("starts_with_edit_verb")
        symbol = features.pop("mentions_call_syntax")
        prompt = assignment.prompt.strip()
        features.update(
            edit_intent=bool(
                re.search(r"\b(fix|implement|apply|modify|replace|patch|correct|repair|update)\b", prompt, re.I)
            ),
            edit_first=edit_first,
            check_first=bool(re.match(r"(run|test|verify|check|reproduce|execute)\b", prompt, re.I)),
            read_first=bool(
                re.match(r"(read|examine|inspect|view|show|look|investigate|explore|find)\b", prompt, re.I)
            ),
            test_command=bool(re.search(r"\b(pytest|unittest|tox|test_\w+)\b", prompt)),
            code_given="```" in prompt,
            issue_code="```" in payload["original_issue"],
            symbol=symbol,
        )
        usage = raw["usage"]
        labels = (
            float(bool(raw["step_patch"])) if role == "fix" else np.nan,
            np.log(usage["total_tokens"]),
            np.log(usage["actual_cost_usd"]),
            float(episode["resolved"]) if not history else np.nan,
        )
        yield features, labels
        history.append(AssignmentResult.model_validate(raw))
    assert len(history) == len(episode["assignments"])


def errors(design, targets, groups):
    losses = np.zeros_like(targets)
    for column, target in enumerate(targets.T):
        valid = np.isfinite(target)
        for group in np.unique(groups):
            train = valid & (groups != group)
            test = valid & (groups == group)
            matrix = design[train]
            weights = np.linalg.solve(matrix.T @ matrix + np.eye(matrix.shape[1]), matrix.T @ target[train])
            prediction = design[test] @ weights
            if column in (0, 3):
                prediction = prediction.clip(0, 1)
            losses[test, column] = (prediction - target[test]) ** 2
    return losses


def main(root: Path):
    sample = list(episodes(root))
    tasks = Counter(item["instance_id"] for item in sample)
    assert len(tasks) == 88 and set(tasks.values()) == {4}
    records = [
        (episode["instance_id"].split(".")[0], features, labels)
        for episode in sample
        for features, labels in rows(episode)
    ]
    repos, features, labels = zip(*records, strict=True)
    names = list(features[0])
    matrix = np.array([list(row.values()) for row in features], dtype=float)
    targets = np.array(labels)
    unique, groups = np.unique(repos, return_inverse=True)
    counts = np.isfinite(targets).sum(axis=0)
    assert counts.tolist() == [916, 1488, 1488, 350]
    print(len(unique), "repos, target counts", counts)
    for name, column in zip(names, matrix.T, strict=True):
        print(name, round(column.mean(), 3), round(column.std(), 3))
    varying = matrix.std(axis=0) > 0
    correlations = np.corrcoef(matrix[:, varying].T)
    for left, right in zip(*np.where(np.triu(abs(correlations), 1) >= 0.8), strict=True):
        print(np.array(names)[varying][[left, right]], round(correlations[left, right], 3))

    base = names[: names.index("edit_intent")]
    variants = {
        "role": [*base[:3], "bias"],
        "verbs": [*base, "edit_first", "read_first", "check_first"],
        "details": [*base, "test_command", "code_given", "issue_code", "symbol"],
        "all": names,
        "selected": [*base, "edit_first", "symbol"],
        "with_code": [*base, "edit_first", "symbol", "code_given"],
    }
    for field in names:
        if field in base:
            variants[f"drop {field}"] = [name for name in base if name != field]
        else:
            variants[f"add {field}"] = [*base, field]

    reference = errors(matrix[:, : len(base)], targets, groups)
    masks = np.arange(len(unique))[:, None] == groups
    sizes = masks.astype(int) @ np.isfinite(targets)
    samples = np.random.default_rng(42).integers(len(unique), size=(5000, len(unique)))
    print("MSE: fix patch, log tokens, log USD, first-assignment episode outcome")
    print("base", (reference.sum(axis=0) / counts).round(5))
    for name, selected in variants.items():
        design = matrix[:, [names.index(field) for field in selected]]
        loss = errors(design, targets, groups)
        print(name, (loss.sum(axis=0) / counts).round(5))
        if name in {"selected", "with_code"}:
            delta = masks @ (loss - reference)
            bootstrap = delta[samples].sum(axis=1) / sizes[samples].sum(axis=1)
            print("Improved repos", (delta < 0).sum(axis=0))
            print("Paired delta percentiles", np.quantile(bootstrap, [0.025, 0.975], axis=0).round(5))


if __name__ == "__main__":
    main(Path(sys.argv[1]))
