import json
import os
import pickle
import shlex
import shutil
import subprocess
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import httpx
import numpy as np
import pytest
from omegaconf import OmegaConf
from openai import APIError, OpenAI, RateLimitError, UnprocessableEntityError
from openai.types.chat import ChatCompletion
from pydantic import ValidationError

from arbas import agents
from arbas.agents import Orchestrator, SingleAgent, SubAgent, _unparsed_call
from arbas.config import AgentSettings, load_config
from arbas.routing import judge
from arbas.routing.linucb import LinUCB, _Reservation
from arbas.routing.oracle import ModelRouter
from arbas.sandbox import Evaluation
from arbas.training import worker as run
from arbas.training.preflight import validate_openrouter
from arbas.training.train_smith_agent import build_agent_config, load_experiment_config
from arbas.types import (
    AgentRunResult,
    AgentSpec,
    AssignmentResult,
    ModelCall,
    ModelSettings,
    TaskAssignment,
    TokenUsage,
    WorkspaceObservation,
)
from tests.arbas.conftest import LocalTestSandbox

TRAINING_YAML = Path(__file__).resolve().parents[2] / "configs/training.yaml"
OPENROUTER_URL = "https://openrouter.ai/api/v1/"
OPENROUTER_VPS_URL = "https://vm-863041.tail2a708c.ts.net/v1"
OPENROUTER_PROVIDER = {
    "require_parameters": True,
    "sort": "price",
    "quantizations": ["bf16", "fp16", "fp8", "mxfp8", "unknown"],
}


def reply(text=None, tool=None, arguments=None, *, calls=None, finish=None, **fields):
    if calls is not None:
        tool_calls = [
            {
                "id": f"call-{idx}",
                "type": "function",
                "function": {"name": name, "arguments": json.dumps(args)},
            }
            for idx, (name, args) in enumerate(calls, start=1)
        ]
    elif tool is not None:
        tool_calls = [
            {
                "id": "call-1",
                "type": "function",
                "function": {"name": tool, "arguments": json.dumps(arguments or {})},
            }
        ]
    else:
        tool_calls = []
    return ChatCompletion.model_validate(
        {
            "id": "offline",
            "object": "chat.completion",
            "created": 0,
            "model": "offline",
            "choices": [
                {
                    "index": 0,
                    "finish_reason": finish or ("tool_calls" if tool_calls else "stop"),
                    "message": {"role": "assistant", "content": text, "tool_calls": tool_calls, **fields},
                }
            ],
            "usage": {"prompt_tokens": 100, "completion_tokens": 20, "total_tokens": 120},
        }
    )


def finish(summary):
    return reply(tool="finish", arguments={"summary": summary})


def submit(summary):
    return reply(tool="submit", arguments={"summary": summary})


class Client:
    def __init__(self, replies, base_url="http://127.0.0.1/v1"):
        self.replies, self.requests = list(replies), []
        self.base_url = base_url
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self.create))

    def create(self, **kwargs):
        self.requests.append(json.loads(json.dumps(kwargs)))
        item = self.replies.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def base_agent_settings_dict() -> dict:
    config = load_experiment_config(TRAINING_YAML)
    return OmegaConf.to_container(config.agents, resolve=True)


@pytest.fixture
def config():
    agent_cfg = base_agent_settings_dict()
    agent_cfg["orchestrator"]["model"] = "trainable"
    agent_cfg["orchestrator"]["max_turns"] = 100
    agent_cfg["subagent"]["base_url"] = "https://workers.invalid/v1"
    agent_cfg["subagent"]["model"] = "worker"
    agent_cfg["sandbox"]["compress_traces"] = False
    agent_cfg["oracle"]["models"] = []
    agent_cfg["oracle"]["learn"] = True
    settings = {
        "ARBAS_AGENT_CONFIG": AgentSettings.model_validate(agent_cfg).model_dump_json(),
        "AGL_ROLLOUT_MODE": "train",
        "AGL_OPENAI_BASE_URL": "https://gateway.invalid/v1",
        "AGL_KEY": "gateway-only",
        "SUBAGENT_API_KEY": "worker-only",
    }
    with patch.dict("os.environ", settings, clear=True):
        return load_config()


@pytest.fixture
def sandbox(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    box = LocalTestSandbox(repo)
    box._init_baseline()
    return box


@pytest.fixture
def task(sandbox):
    repo = Path(sandbox.root)

    def git(*args):
        subprocess.run(["git", *args], cwd=repo, check=True, capture_output=True)

    git("init", "-b", "main")
    git("config", "user.email", "test@example.invalid")
    git("config", "user.name", "Offline fixture")
    (repo / "calc.py").write_text("def add(a, b):\n    return a + b\n")
    (repo / "test_calc.py").write_text("from calc import add\n\ndef test_add():\n    assert add(2, 3) == 5\n")
    git("add", ".")
    git("commit", "-m", "Clean main")
    git("checkout", "-b", "fixture-instance")
    (repo / "calc.py").write_text("def add(a, b):\n    return a - b\n")
    git("commit", "-am", "Bug Patch")
    git("rm", "test_calc.py")
    git("commit", "-m", "Remove F2P Tests")
    git("checkout", "main")
    return {
        "instance_id": "fixture-instance",
        "repo": "offline/fixture",
        "FAIL_TO_PASS": ["test_calc.py::test_add"],
        "PASS_TO_PASS": [],
    }


def scripted_openai(replies):
    """An ``OpenAI`` factory whose transport answers from per-host reply queues."""

    def respond(request):
        return httpx.Response(200, json=replies[request.url.host].pop(0).model_dump(mode="json"))

    def make_client(**kwargs):
        return OpenAI(
            **kwargs,
            http_client=httpx.Client(transport=httpx.MockTransport(respond)),
        )

    return make_client


@pytest.fixture
def rollout_result(task, tmp_path, monkeypatch):
    """Set the environment of one rollout attempt; return the path ``run.main`` saves its episode to."""
    run_dir = tmp_path / "run"
    monkeypatch.setenv("AGL_RUN_DIR", str(run_dir))
    monkeypatch.setenv("AGL_ROLLOUT_ID", "r1")
    monkeypatch.setenv("AGL_ATTEMPT_ID", "a1")
    monkeypatch.setenv("AGL_ROLLOUT_MODE", "train")
    monkeypatch.setenv("AGL_EVENT_URL", "http://events.invalid/api/rollouts/r1/attempt/a1/events")
    monkeypatch.setenv("AGL_TASK_INPUT", "Fix addition")
    monkeypatch.setenv("AGL_EVAL_META", json.dumps(task))
    return run_dir / "rollouts/agl-rollout-r1-a1/fixture-instance.json"


def checkpoint_updates(path):
    """Number of learned updates in a router checkpoint; 0 while no feedback has created it."""
    return LinUCB.load(path).n_update if Path(path).exists() else 0


def test_sequential_assignments_share_files_but_not_histories(config, sandbox):
    (Path(sandbox.root) / "worker_stdout.txt").write_text("PRIVATE")
    command = "printf shared > module.py && cat worker_stdout.txt"
    worker = Client(
        [
            reply(tool="bash", arguments={"command": command}),
            finish("Created module.py"),
            reply(tool="bash", arguments={"command": "cat module.py"}),
            finish("Verified shared"),
            finish("Fresh follow-up fix"),
        ]
    )
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "FIRST Create file"}),
            reply(tool="assign_task", arguments={"profile": "verify", "prompt": "SECOND Verify"}),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "THIRD Follow-up"}),
            submit("Done"),
        ]
    )
    settings = [
        ModelSettings(model="small", temperature=0.7, max_tokens=4096, reasoning=None),
        ModelSettings(model="large", temperature=0.7, max_tokens=4096, reasoning={"effort": "low"}),
        ModelSettings(model="small", temperature=0.7, max_tokens=4096, reasoning=None),
    ]
    router = SimpleNamespace(select=MagicMock(side_effect=settings))
    result = Orchestrator(config, root, worker, sandbox, router=router).run("Original issue")
    assert router.select.call_count == 3
    assert isinstance(result.orchestrator, AgentRunResult)
    assert not hasattr(result.orchestrator, "assignment")
    assert not hasattr(result.orchestrator, "step_patch")
    assert [r.model for r in result.assignments] == ["small", "large", "small"]
    assert [r.agent_name for r in result.assignments] == ["fix_1", "verify_2", "fix_3"]
    assert [r.usage.total_tokens for r in result.assignments] == [240, 240, 120]
    assert result.orchestrator.usage.total_tokens == 480
    assert len(worker.requests[2]["messages"]) == 2
    assert "FIRST" not in json.dumps(worker.requests[2]["messages"])
    assert "SECOND" in worker.requests[2]["messages"][1]["content"]
    assert "Original issue" in worker.requests[2]["messages"][1]["content"]
    assert len(worker.requests[4]["messages"]) == 2
    assert "FIRST" not in json.dumps(worker.requests[4]["messages"])
    assert "SECOND" not in json.dumps(worker.requests[4]["messages"])
    assert worker.requests[2]["extra_body"] == {"reasoning": {"effort": "low"}}
    assert "PRIVATE" in result.assignments[0].messages[-2]["content"]
    handoff = json.loads(root.requests[1]["messages"][-1]["content"])
    assert handoff["summary"] == "Created module.py"
    assert handoff["commands"][-1] == {"command": command, "exit_code": 0, "output": "PRIVATE"}
    assert "shared" in result.assignments[1].messages[-2]["content"]
    assert {t["function"]["name"] for t in root.requests[0]["tools"]} == {"assign_task", "submit"}
    assert root.requests[0]["parallel_tool_calls"] is False
    assert "extra_body" not in root.requests[0]
    assert worker.requests[0]["parallel_tool_calls"] is True
    assert {t["function"]["name"] for t in worker.requests[0]["tools"]} == {
        "find_files",
        "search_code",
        "read_file",
        "edit_file",
        "bash",
        "finish",
    }
    assert {t["function"]["name"] for t in worker.requests[2]["tools"]} == {
        "find_files",
        "search_code",
        "read_file",
        "bash",
        "finish",
    }


def test_invalid_tools_and_arguments_are_feedback_not_execution(config, sandbox):
    config.orchestrator.max_turns = 4
    client = Client(
        [
            reply(tool="bash", arguments={"command": "touch unexpected"}),
            reply(tool="create_subagent", arguments={"name": "fix"}),
            reply(tool="assign_task", arguments={"profile": "unknown", "prompt": "Fix"}),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": ""}),
        ]
    )
    result = Orchestrator(config, client, Client([]), sandbox).run("Issue")
    assert not (Path(sandbox.root) / "unexpected").exists()
    assert result.assignments == []
    assert "Use assign_task or submit" in client.requests[1]["messages"][-1]["content"]
    assert "Use assign_task or submit" in client.requests[2]["messages"][-1]["content"]
    assert "Invalid assign_task arguments" in client.requests[3]["messages"][-1]["content"]
    assert "Invalid assign_task arguments" in result.orchestrator.messages[-1]["content"]
    assert result.orchestrator.tool_errors == {"unknown_tool": 2, "invalid_arguments": 2}


def test_orchestrator_recovers_from_tool_call_returned_as_text(config, sandbox):
    root = Client(
        [
            reply('<think>Delegate</think>\n<tool_call>\n{"name": "assign_task",'),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Inspect"}),
            submit("Done"),
        ]
    )
    worker = Client([reply(tool="bash", arguments={"command": "touch fixed.py"}), finish("Inspected")])

    result = Orchestrator(config, root, worker, sandbox).run("Issue")

    assert len(root.requests) == 3
    assert "assign_task or submit" in root.requests[1]["messages"][-1]["content"]
    assert len(result.assignments) == 1
    assert len(worker.requests) == 2
    assert result.orchestrator.status == "completed"
    assert result.orchestrator.tool_errors == {"unrecognized_call": 1}


def test_orchestrator_preserves_tokens_after_successful_and_rejected_calls(config, sandbox):
    config.orchestrator.preserve_token_history = True
    accepted = reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Inspect"})
    rejected = reply(tool="assign_task", arguments={"profile": "fix"})
    final = submit("Done")
    for response, prompt, completion in (
        (accepted, [1], [271, 2665]),
        (rejected, [1, 271, 2665, 2], [13, 87020, 5495, 15115]),
        (final, [1, 271, 2665, 2, 13, 87020, 5495, 15115, 3], [9]),
    ):
        response.prompt_token_ids = prompt
        response.choices[0].token_ids = completion
    root = Client([accepted, rejected, final])
    worker = Client([reply(tool="bash", arguments={"command": "touch fixed.py"}), finish("Inspected")])

    result = Orchestrator(config, root, worker, sandbox).run("Issue")

    assert [m["role"] for m in root.requests[0]["messages"]] == ["system", "user"]
    assert root.requests[1]["extra_body"]["prompt_prefix_token_ids"] == [1, 271, 2665]
    assert [m["role"] for m in root.requests[1]["messages"]] == ["tool"]
    assert "Inspected" in root.requests[1]["messages"][0]["content"]
    assert root.requests[2]["extra_body"]["prompt_prefix_token_ids"] == [1, 271, 2665, 2, 13, 87020, 5495, 15115]
    assert [m["role"] for m in root.requests[2]["messages"]] == ["tool"]
    assert "Invalid assign_task arguments" in root.requests[2]["messages"][0]["content"]
    assert len(result.assignments) == 1
    assert result.orchestrator.summary == "Done"


@pytest.mark.parametrize("first", ["", "Attempting Bash"])
def test_worker_recovers_from_one_format_error(config, sandbox, first):
    invalid = reply(first, finish="tool_calls" if first else "stop")
    client = Client([invalid, finish("Done")])
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)

    assert len(client.requests) == result.steps_taken == 2
    assert "call finish" in client.requests[1]["messages"][-1]["content"]
    assert result.status == "completed"
    assert result.summary == "Done"
    assert result.observations == []
    assert result.tool_errors == {("unrecognized_call" if first else "empty_response"): 1}


def test_worker_stops_after_a_second_format_error(config, sandbox):
    config.subagent.max_steps = 4
    client = Client([reply(""), reply("Attempting Bash", finish="tool_calls"), reply("Unused")])
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)

    assert len(client.requests) == result.steps_taken == 2
    assert result.status == "failed"
    assert result.error == "Tool call was returned as unparsed text"
    assert result.tool_errors == {"empty_response": 1, "unrecognized_call": 1}


@pytest.mark.parametrize(
    ("text", "finish", "tools", "expected"),
    [
        ("Attempting", "tool_calls", ("bash",), True),
        ('<tool_call>{"name": "bash"}</tool_call>', "stop", ("bash",), True),
        ("<function=assign_task>\n<parameter=profile>fix</parameter>", "stop", ("assign_task",), True),
        ('assign_task(profile="research", prompt="x")', "stop", ("assign_task",), True),
        ('Next:\nassign_task(profile="fix", prompt="x")', "stop", ("assign_task",), True),
        ('I will call bash(command="ls") now.', "stop", ("bash",), True),
        ('<think>Maybe bash(command="ls")</think>\nFixed calc.py.', "stop", ("bash",), False),
        ('Maybe bash(command="ls")</think>\nFixed calc.py.', "stop", ("bash",), False),
        ('Done</think>\nbash(command="ls")', "stop", ("bash",), True),
        ("Used assign_task to fix the bug.", "stop", ("assign_task",), False),
        ("The helper `bash(cmd)` was checked.", "stop", ("bash",), False),
        ("my_bash(x) works properly.", "stop", ("bash",), False),
    ],
)
def test_unparsed_call_detector_distinguishes_text_calls_from_reports(text, finish, tools, expected):
    choice = reply(text, finish=finish).choices[0]
    assert _unparsed_call(choice, tools) is expected


@pytest.mark.parametrize("actor", ["orchestrator", "worker"])
def test_length_cutoff_never_executes_tools(config, actor, sandbox):
    attempts = 1 if actor == "orchestrator" else 2
    client = Client(
        [reply(tool="bash", arguments={"command": "touch unexpected"}, finish="length") for _ in range(attempts)]
    )
    if actor == "orchestrator":
        result = Orchestrator(config, client, Client([]), sandbox).run("Issue").orchestrator
    else:
        config.subagent.max_steps = 2
        worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
        result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)
    assert result.status == "failed"
    assert result.usage.total_tokens == 120 * attempts
    assert result.messages[-1]["role"] == "assistant"
    assert result.messages[-1]["tool_calls"][0]["function"]["name"] == "bash"
    assert not (Path(sandbox.root) / "unexpected").exists()


@pytest.mark.parametrize("second_cutoff", [False, True])
def test_worker_recovers_from_one_length_cutoff(config, sandbox, second_cutoff):
    cutoff = reply(tool="bash", arguments={"command": "touch unexpected"}, finish="length")
    recovery = reply(tool="bash", arguments={"command": "touch recovered"})
    client = Client([cutoff, cutoff] if second_cutoff else [cutoff, recovery, finish("Done")])
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    config.subagent.max_steps = 4

    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)

    reasons = [call.finish_reason for call in result.model_calls]
    assert reasons == (["length", "length"] if second_cutoff else ["length", "tool_calls", "tool_calls"])
    assert sum(call.usage.total_tokens for call in result.model_calls) == result.usage.total_tokens
    messages = client.requests[1]["messages"]
    assert messages[-1]["role"] == "user"
    assert "output limit" in messages[-1]["content"].lower()
    assert all(not message.get("tool_calls") for message in messages)
    assert not (Path(sandbox.root) / "unexpected").exists()
    assert (Path(sandbox.root) / "recovered").exists() == (not second_cutoff)
    assert result.status == ("failed" if second_cutoff else "completed")
    assert result.steps_taken == (2 if second_cutoff else 3)
    assert result.usage.total_tokens == 120 * result.steps_taken


def test_api_failure_keeps_command_evidence_and_tokens(config, sandbox):
    error = APIError("offline", httpx.Request("POST", "https://workers.invalid"), body=None)
    client = Client([reply(tool="bash", arguments={"command": "printf partial > partial.py && cat partial.py"}), error])
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)
    assert result.status == "failed"
    assert result.usage.total_tokens == 120
    assert result.summary == "Stopped: offline."
    assert "partial" in result.messages[-1]["content"]
    assert result.messages[-1]["role"] == "tool"
    assert (Path(sandbox.root) / "partial.py").read_text() == "partial"


def test_router_programming_error_is_not_hidden(config, sandbox):
    root = Client([reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix"})])
    router = SimpleNamespace(select=MagicMock(side_effect=ValueError("router bug")))
    with pytest.raises(ValueError, match="router bug"):
        Orchestrator(config, root, Client([]), sandbox, router=router).run("Issue")


def test_single_agent_never_executes_tools_during_final_report(config, sandbox):
    config.agent_mode = "single"
    config.single_max_turns = 2
    client = Client(
        [
            reply(tool="bash", arguments={"command": "printf inspected"}),
            reply(tool="bash", arguments={"command": "touch unexpected"}),
        ]
    )
    result = SingleAgent(config, client, sandbox).run("Inspect the repository").orchestrator

    assert client.requests[-1]["tool_choice"] == "none"
    assert result.status == "failed"
    assert result.tool_errors == {"unexpected_call": 1}
    assert result.steps_taken == 2
    assert not (Path(sandbox.root) / "unexpected").exists()


def test_gateway_pause_waits_without_consuming_a_step(config, sandbox):
    config.agent_mode = "single"
    request = httpx.Request("POST", "https://gateway.invalid")
    paused = RateLimitError(
        "rate limited",
        response=httpx.Response(429, headers={"X-Agl-Paused": "true", "Retry-After": "2"}, request=request),
        body=None,
    )
    client = Client([paused, reply("Done", reasoning_content="provider reasoning")])
    with patch("arbas.models.time.sleep") as sleep:
        result = SingleAgent(config, client, sandbox).run("Issue").orchestrator
    sleep.assert_called_once_with(2.0)
    original, retry = client.requests
    assert retry == original
    assert result.steps_taken == 1
    assert result.usage.total_tokens == 120
    assert result.messages[-1]["reasoning_content"] == "provider reasoning"

    unpaused_429 = RateLimitError("upstream 429", response=httpx.Response(429, request=request), body=None)
    failed = SingleAgent(config, Client([unpaused_429]), sandbox).run("Issue").orchestrator
    assert failed.status == "failed"


@pytest.mark.parametrize(
    ("error", "attempts"),
    [
        (
            httpx.HTTPStatusError(
                "Unauthorized",
                request=httpx.Request("POST", "https://events.invalid"),
                response=httpx.Response(401, request=httpx.Request("POST", "https://events.invalid")),
            ),
            1,
        ),
        (
            httpx.HTTPStatusError(
                "Too Many Requests",
                request=httpx.Request("POST", "https://events.invalid"),
                response=httpx.Response(429, request=httpx.Request("POST", "https://events.invalid")),
            ),
            4,
        ),
        (httpx.ConnectError("offline"), 4),
        (httpx.RemoteProtocolError("connection closed"), 4),
    ],
)
def test_reward_retries_are_finite(error, attempts):
    with (
        patch.dict("os.environ", {"AGL_EVENT_URL": "https://events.invalid"}),
        patch.object(run.httpx, "post", side_effect=error) as send,
        patch.object(run.time, "sleep"),
    ):
        assert run.post_event("reward", {"value": 0}, retry=True) is False
    assert send.call_count == attempts


@pytest.mark.parametrize(
    ("router_enabled", "feedback_mode", "fixes_bug", "judge_valid"),
    [
        (False, "semantic", True, True),
        (True, "episode", True, True),
        (True, "semantic", True, True),
        (True, "semantic", False, True),
        (True, "semantic", True, False),
    ],
)
def test_main_with_real_sdk_prepares_fixes_grades_and_publishes(
    sandbox, config, tmp_path, rollout_result, router_enabled, feedback_mode, fixes_bug, judge_valid
):
    config.orchestrator.max_turns = 2
    config.oracle.feedback = feedback_mode
    config.judge.base_url = "https://judge.invalid/v1"
    config.judge_api_key = "judge-only"
    config.judge.model = "judge-model"
    config.judge.temperature = 0
    config.judge.max_tokens = 512
    config.judge.reasoning = None
    semantic = router_enabled and feedback_mode == "semantic"
    learned = router_enabled and (not semantic or judge_valid)
    if router_enabled:
        config.oracle.models = ["test/small", "test/large"]
        config.oracle.checkpoint = str(tmp_path / "router.pkl")
    task_prompt = "Fix addition" if fixes_bug else "Locate the arithmetic mistake and explain it"
    command = "sed -i.bak 's/a - b/a + b/' calc.py && rm calc.py.bak" if fixes_bug else "cat calc.py"
    score = 0.75 if fixes_bug else 1.0
    reasoning_details = [{"type": "reasoning.text", "text": "Provider reasoning details"}]
    commands = [
        reply(
            tool="bash",
            arguments={"command": command + (" && printf helper > helper.py" if fixes_bug else "")},
            reasoning_details=reasoning_details,
        ),
        finish("Fixed calc.py" if fixes_bug else "Found subtraction in calc.py; no fix requested"),
    ]
    for response in commands:
        response.usage.cost = 0.0005
    replies = {
        "gateway.invalid": [
            reply(
                tool="assign_task",
                arguments={"profile": "fix", "prompt": task_prompt},
                reasoning_details=reasoning_details,
            ),
            submit("Fixed"),
        ],
        "workers.invalid": commands,
        "judge.invalid": [
            reply(
                json.dumps({"score": score, "reason": "Evidence supports the assigned work"}) if judge_valid else "bad"
            )
        ],
    }
    requests = []

    def respond(request):
        requests.append(request)
        if request.url.host == "workers.invalid":
            assert not (Path(sandbox.root) / "test_calc.py").exists()
        if request.url.host == "judge.invalid":
            body = json.loads(request.content)
            assert body["model"] == "judge-model"
            assert "tools" not in body
            evidence = json.loads(body["messages"][1]["content"])
            assert evidence["assignment"] == task_prompt
            assert evidence["profile"] == "fix"
            assert "worker_instructions" not in evidence
            (check,) = evidence["bash_results"]
            assert check["turn"] == 1
            assert check["command"] == command + (" && printf helper > helper.py" if fixes_bug else "")
            assert check["exit_code"] == 0
            assert check["output"] == "" if fixes_bug else "return a - b" in check["output"]
            assert "patch_before" not in evidence
            assert "patch_after" not in evidence
            if fixes_bug:
                assert "helper.py" in evidence["step_patch"]
                assert "+    return a + b" in evidence["step_patch"]
            else:
                assert evidence["step_patch"] == ""
        return httpx.Response(200, json=replies[request.url.host].pop(0).model_dump(mode="json"))

    def make_client(**kwargs):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

    def publish(*args, **kwargs):
        if semantic:
            assert len(replies["judge.invalid"]) == 1
        if router_enabled:
            assert checkpoint_updates(config.oracle.checkpoint) == 0
        return True

    with (
        patch.object(run, "load_config", return_value=config),
        patch.object(agents, "OpenAI", side_effect=make_client),
        patch.object(judge, "OpenAI", side_effect=make_client),
        patch.object(run, "post_event", side_effect=publish) as send,
    ):
        run.main(sandbox=sandbox)
    saved_text = rollout_result.read_text()
    saved = json.loads(saved_text)
    initial, action, finish_request, submission = [json.loads(r.content) for r in requests[:4]]
    assert initial["messages"][-1] == {"role": "user", "content": "Fix addition"}
    assert [tool["function"]["name"] for tool in initial["tools"]] == ["assign_task", "submit"]
    assert json.loads(action["messages"][-1]["content"]) == {
        "original_issue": "Fix addition",
        "assignment": task_prompt,
        "workspace_files": [],
    }
    assert finish_request["messages"][:-2] == action["messages"]
    assert finish_request["messages"][-1]["role"] == "tool"
    report = json.loads(submission["messages"][-1]["content"])
    assert report["id"] == 1 and report["profile"] == "fix" and report["status"] == "completed"
    assert saved["assignment_count"] == 1
    assert saved["economy"]["usage/policy/calls"] == 2
    assert saved["economy"]["usage/subagent/calls"] == 2
    assert saved["economy"]["usage/subagent/actual_usd"] == pytest.approx(0.001)
    for request in requests[2:4]:
        assert any(
            message.get("reasoning_details") == reasoning_details for message in json.loads(request.content)["messages"]
        )
    expected_reward = 1.0 - 0.35 * 480 / 120_480 if fixes_bug else 0.0
    assert saved["raw_reward"] == int(fixes_bug)
    counts = {"f2p_passed": int(fixes_bug), "f2p_total": 1, "p2p_passed": 0, "p2p_total": 0}
    assert saved["test_counts"] == counts
    reward_event = next(call.args[1] for call in send.call_args_list if call.args[0] == "reward")
    assert reward_event["test_counts"] == counts
    assert reward_event["resolved"] is fixes_bug
    assert saved["reward"] == pytest.approx(expected_reward)
    assert saved["reward_computed"] is True
    assert saved["reward_published"] is True
    assert saved["patch_error"] is None
    assert saved["timings_s"]["rollout_wall"] >= saved["timings_s"]["evaluation"] >= 0
    assert (saved["timings_s"]["judge"] is not None) == semantic
    if fixes_bug:
        assert "helper.py" in saved["patch"]
    else:
        assert saved["patch"] == ""
    assert "test_calc.py" not in saved["patch"]
    assert (Path(sandbox.root) / "test_calc.py").is_file()
    assert not (Path(sandbox.root) / ".git").exists()
    episode_log = rollout_result.with_name("agl-rollout-r1-a1.log").read_text()
    assert "rollout=agl-rollout-r1-a1 Delegation done:" in episode_log
    assert f"done: task=fixture-instance status={'solved' if fixes_bug else 'unsolved'}" in episode_log
    assert [r.url.host for r in requests] == [
        "gateway.invalid",
        "workers.invalid",
        "workers.invalid",
        "gateway.invalid",
    ] + (["judge.invalid"] if semantic else [])
    for request in requests:
        expected = {
            "workers.invalid": config.subagent_api_key,
            "gateway.invalid": config.orchestrator_api_key,
            "judge.invalid": config.judge_api_key,
        }[request.url.host]
        assert request.headers["authorization"] == f"Bearer {expected}"
    assert config.orchestrator_api_key not in saved_text
    assert config.subagent_api_key not in saved_text
    assert config.judge_api_key not in saved_text
    assert [c.args[0] for c in send.call_args_list] == ["agent_output", "reward"]
    assert send.call_args_list[0].args[1]["patch"] == saved["patch"]
    assert send.call_args_list[1].args[1]["value"] == pytest.approx(expected_reward)
    if router_enabled:
        (decision,) = saved["oracle"]["decisions"]
        names = saved["oracle"]["selector"]["feature_names"]
        features = dict(zip(names, decision["features"], strict=True))
        assert features["issue_length"] == pytest.approx(len("Fix addition") / 2500)
        assert action["model"] == finish_request["model"] == decision["model"]
        assert decision["model"] in config.oracle.models
        expected_score = (score if judge_valid else None) if semantic else int(fixes_bug)
        assert decision["score"] == expected_score
        assert decision["cost"] == pytest.approx(0.001)
        assert decision["tokens"] == 240
        if expected_score is None:
            assert decision["reward"] is None
            assert saved["assignments"][0]["judgment"]["error"]
        else:
            weight = config.oracle.cost_weight
            resource_penalty = (0.001 / 0.004 + 240 / 25_240) / 2
            assert decision["reward"] == pytest.approx((1 - weight) * expected_score - weight * resource_penalty)
        assert decision["learned"] == learned
        assert not LinUCB.load(config.oracle.checkpoint).reservations
        assert checkpoint_updates(config.oracle.checkpoint) == int(learned)
    else:
        assert action["model"] == finish_request["model"] == config.subagent.model
        assert "oracle" not in saved


@pytest.mark.parametrize("replacement", ["a + b", "a + b\n\nfrom calc import missing"], ids=["fix", "collection-error"])
def test_worker_grades_only_the_patch_in_a_fresh_checkout(
    sandbox, config, tmp_path, rollout_result, monkeypatch, replacement
):
    monkeypatch.setenv("IMAGE_NAME", "fixture")
    config.agent_mode = "single"
    checkouts = []

    def local_container(image, name, **kwargs):
        assert image == "fixture"
        root = shutil.copytree(sandbox.root, tmp_path / name)
        checkouts.append(root)
        return LocalTestSandbox(root)

    replies = {
        "gateway.invalid": [
            reply(tool="bash", arguments={"command": "echo local > solver.tmp"}),
            reply(tool="edit_file", arguments={"path": "calc.py", "old_str": "a - b", "new_str": replacement}),
            reply("Done"),
        ]
    }
    with (
        patch.object(run, "load_config", return_value=config),
        patch.object(run, "ContainerSandbox", side_effect=local_container),
        patch.object(agents, "OpenAI", side_effect=scripted_openai(replies)),
        patch.object(run, "post_event", return_value=True),
    ):
        run.main()

    solver, evaluator, *baselines = checkouts
    assert (solver / "solver.tmp").exists()
    assert not (evaluator / "solver.tmp").exists()
    assert (solver / "calc.py").read_bytes() == (evaluator / "calc.py").read_bytes()
    saved = json.loads(rollout_result.read_text())
    assert saved["patch"] and saved["reward_published"] and saved["infrastructure_error"] is None
    if replacement == "a + b":
        assert saved["resolved"] and not baselines
    else:
        (baseline,) = baselines
        assert "return a - b" in (baseline / "calc.py").read_text()
        assert not saved["resolved"] and saved["reward"] == 0


def test_episode_does_not_publish_reward_when_patch_capture_fails(sandbox, config, rollout_result):
    config.orchestrator.max_turns = 2
    replies = {
        "gateway.invalid": [
            reply(tool="assign_task", arguments={"profile": "research", "prompt": "Inspect"}),
            submit("Done"),
        ],
        "workers.invalid": [finish("No edits needed")],
    }
    with (
        patch.object(run, "load_config", return_value=config),
        patch.object(agents, "OpenAI", side_effect=scripted_openai(replies)),
        patch.object(sandbox, "capture_patch", side_effect=RuntimeError("git index corrupted")),
        patch.object(run, "post_event") as send,
        pytest.raises(RuntimeError, match="git index corrupted"),
    ):
        run.main(sandbox=sandbox)

    saved = json.loads(rollout_result.read_text())
    assert saved["patch"] is None
    assert "git index corrupted" in saved["patch_error"]
    assert saved["assignments"][0]["summary"] == "No edits needed"
    assert saved["reward_computed"] is False
    assert saved["reward_published"] is False
    send.assert_not_called()


def test_main_resolves_default_checkpoint_under_run_dir_without_mutating_config(
    sandbox, config, tmp_path, rollout_result
):
    config.oracle.models = ["test/small", "test/large"]
    config.oracle.checkpoint = None
    config.oracle.feedback = "episode"
    config.openrouter_prices = dict.fromkeys(config.oracle.models, (0.1, 0.2))
    replies = {
        "gateway.invalid": [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix addition"}),
            submit("Fixed"),
        ],
        "workers.invalid": [
            reply(tool="bash", arguments={"command": "sed -i.bak 's/a - b/a + b/' calc.py && rm calc.py.bak"}),
            finish("Fixed calc.py"),
        ],
    }
    with (
        patch.object(run, "load_config", return_value=config),
        patch.object(agents, "OpenAI", side_effect=scripted_openai(replies)),
        patch.object(run, "post_event", return_value=True),
    ):
        run.main(sandbox=sandbox)

    checkpoint = tmp_path / "run/oracle/linucb.pkl"
    assert config.oracle.checkpoint is None
    assert checkpoint.is_file()
    assert LinUCB.load(checkpoint).n_update == 1
    assert json.loads(rollout_result.read_text())["oracle"]["checkpoint"] == str(checkpoint)


def test_rollout_worker_runs_main():
    with patch.object(run, "main") as main:
        run.RolloutWorker().run()
    main.assert_called_once_with()


def test_single_rollout_fetches_large_test_metadata_and_keeps_token_history(
    config, task, sandbox, rollout_result, monkeypatch
):
    config.agent_mode = "single"
    config.orchestrator.preserve_token_history = True
    config.oracle.models = ["unused/router-arm"]
    monkeypatch.setenv("ARBAS_AGENT_CONFIG", config.model_dump_json(include=set(AgentSettings.model_fields)))
    monkeypatch.setenv("AGL_KEY", config.orchestrator_api_key)
    monkeypatch.setenv("AGL_OPENAI_BASE_URL", config.orchestrator_base_url)
    monkeypatch.delenv("ORCHESTRATOR_BASE_URL", raising=False)
    monkeypatch.delenv("SUBAGENT_API_KEY", raising=False)
    monkeypatch.delenv("OPENROUTER_API_KEY", raising=False)
    monkeypatch.delenv("AGL_TASK_INPUT")
    monkeypatch.delenv("AGL_EVAL_META")
    rollout_url = "http://events.invalid/api/rollouts/r1"
    monkeypatch.setenv("AGL_ROLLOUT_URL", rollout_url)
    metadata = json.dumps(
        {
            **task,
            "PASS_TO_PASS": [f"test_other_files.py::test_regression_{index}" for index in range(5000)],
        }
    )
    assert len(metadata.encode()) > 128 * 1024
    response = httpx.Response(
        200,
        request=httpx.Request("GET", rollout_url),
        json={"rollout": {"input": {"problem_statement": "Fix addition", "eval_meta": metadata}}},
    )

    reads = reply(
        calls=[
            ("read_file", {"path": "calc.py", "start_line": 1, "end_line": 1}),
            ("read_file", {"path": "calc.py", "start_line": 2, "end_line": 2}),
        ]
    )
    reads.prompt_token_ids = [1, 2]
    reads.choices[0].token_ids = [3, 4]
    edit = reply(tool="edit_file", arguments={"path": "calc.py", "old_str": "a - b", "new_str": "a + b"})
    edit.prompt_token_ids = [1, 2, 3, 4, 5]
    edit.choices[0].token_ids = [6]
    final = reply("Fixed addition")
    final.prompt_token_ids = [1, 2, 3, 4, 5, 6, 7]
    final.choices[0].token_ids = [8]
    client = Client([reads, edit, final])

    with (
        patch.object(run.httpx, "get", return_value=response) as fetch,
        patch.object(agents, "OpenAI") as openai,
        patch.object(run, "post_event", return_value=True) as send,
    ):
        openai.return_value.__enter__.return_value = client
        run.main(sandbox=sandbox)

    fetch.assert_called_once()
    assert fetch.call_args.args == (rollout_url,)
    assert fetch.call_args.kwargs["headers"]["Authorization"] == f"Bearer {config.orchestrator_api_key}"
    openai.assert_called_once()
    assert client.requests[0]["messages"][-1] == {"role": "user", "content": "Fix addition"}
    assert {tool["function"]["name"] for tool in client.requests[0]["tools"]} == {
        "find_files",
        "search_code",
        "read_file",
        "edit_file",
        "bash",
    }
    assert client.requests[0]["parallel_tool_calls"] is True
    assert client.requests[1]["extra_body"]["prompt_prefix_token_ids"] == [1, 2, 3, 4]
    first, second = client.requests[1]["messages"]
    assert (first["role"], first["tool_call_id"]) == ("tool", "call-1")
    assert (second["role"], second["tool_call_id"]) == ("tool", "call-2")
    assert "def add" in first["content"]
    assert "return a - b" in second["content"]
    assert "Available turns including the final report: 20." in client.requests[0]["messages"][0]["content"]
    assert second["content"].endswith("\n[Tool turns remaining: 18]")
    assert client.requests[2]["extra_body"]["prompt_prefix_token_ids"] == [1, 2, 3, 4, 5, 6]
    saved = json.loads(rollout_result.read_text())
    assert saved["reward"] == pytest.approx(1.0 - 0.35 * 360 / 120_360)
    assert saved["assignment_count"] == 0
    assert saved["orchestrator"]["steps_taken"] == 3
    assert saved["orchestrator"]["usage"]["total_tokens"] == 360
    assert saved["assignments"] == []
    assert "oracle" not in saved
    assert "+    return a + b" in saved["patch"]
    assert [call.args[0] for call in send.call_args_list] == ["agent_output", "reward", "episode_metrics"]
    assert send.call_args_list[0].args[1]["patch"] == saved["patch"]
    assert send.call_args_list[1].args[1]["value"] == saved["reward"]


@pytest.mark.parametrize("published", [True, False])
def test_router_cleanup_failure_preserves_trace_and_first_error(sandbox, config, tmp_path, rollout_result, published):
    checkpoint = tmp_path / "router.pkl"
    config.oracle.models = ["test/small"]
    config.oracle.checkpoint = str(checkpoint)
    config.oracle.feedback = "episode"
    config.orchestrator.max_turns = 1
    replies = {
        "gateway.invalid": [reply(tool="assign_task", arguments={"profile": "research", "prompt": "Inspect"})],
        "workers.invalid": [finish("No changes")],
    }
    replace = os.replace
    errors = ["feedback failed", "release failed"] if published else ["release failed"]
    expected = errors[0]

    def fail_after_reservation(source, destination):
        if destination == checkpoint and checkpoint.exists():
            raise OSError(errors.pop(0))
        return replace(source, destination)

    with (
        patch.object(run, "load_config", return_value=config),
        patch.object(agents, "OpenAI", side_effect=scripted_openai(replies)),
        patch.object(run, "post_event", side_effect=[True, published]) as send,
        patch("os.replace", side_effect=fail_after_reservation),
        pytest.raises(OSError, match=expected),
    ):
        run.main(sandbox=sandbox)

    assert not errors
    assert [call.args[0] for call in send.call_args_list] == ["agent_output", "reward"]
    saved = json.loads(rollout_result.read_text())
    assert saved["infrastructure_error"] == expected
    assert saved["reward_published"] is published
    assert saved["assignments"][0]["summary"] == "No changes"
    assert saved["oracle"]["selector"]["n_update"] == 0
    assert saved["economy"]["infrastructure_failures"] == 1


@pytest.mark.parametrize("failure_stage", ["judge", "feedback"])
def test_main_publishes_and_saves_even_when_judge_or_feedback_raises(
    sandbox, config, tmp_path, rollout_result, failure_stage
):
    config.oracle.models = ["test/small", "test/large"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    config.oracle.feedback = "semantic"
    config.judge.base_url = "https://judge.invalid/v1"
    config.judge_api_key = "judge-only"

    replies = {
        "gateway.invalid": [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix addition"}),
            submit("Fixed"),
        ],
        "workers.invalid": [
            reply(tool="bash", arguments={"command": "sed -i.bak 's/a - b/a + b/' calc.py && rm calc.py.bak"}),
            finish("Fixed calc.py"),
        ],
    }
    judge_patch = (
        patch.object(run, "judge_assignments", side_effect=RuntimeError("judge down"))
        if failure_stage == "judge"
        else patch.object(run, "judge_assignments", return_value=[1.0])
    )
    feedback_patch = (
        patch.object(ModelRouter, "feedback", side_effect=OSError("disk full"))
        if failure_stage == "feedback"
        else patch.object(ModelRouter, "feedback", wraps=ModelRouter.feedback, autospec=True)
    )

    with (
        patch.object(run, "load_config", return_value=config),
        patch.object(agents, "OpenAI", side_effect=scripted_openai(replies)),
        judge_patch,
        feedback_patch,
        patch.object(run, "post_event", return_value=True) as send,
        pytest.raises(RuntimeError if failure_stage == "judge" else OSError),
    ):
        run.main(sandbox=sandbox)

    assert [c.args[0] for c in send.call_args_list] == ["agent_output", "reward"]
    expected_reward = 1.0 - 0.35 * 480 / 120_480
    assert send.call_args_list[1].args[1]["value"] == pytest.approx(expected_reward)
    assert send.call_args_list[1].args[1]["resolved"] is True
    saved = json.loads(rollout_result.read_text())
    assert saved["reward"] == pytest.approx(expected_reward)
    assert saved["resolved"] is True
    assert saved["reward_computed"] is True
    assert saved["reward_published"] is True


@pytest.mark.parametrize(
    ("api_key_env", "expected_key"),
    [("OPENROUTER_API_KEY", "router"), ("POLZA_API_KEY", "polza"), ("CUSTOM_LLM_API_KEY", "custom")],
)
def test_env_config_keeps_worker_credentials_separate_and_uses_explicit_mode(api_key_env, expected_key):
    agent_cfg = base_agent_settings_dict()
    agent_cfg["subagent"]["base_url"] = "https://api.example.invalid/v1"
    agent_cfg["subagent"]["api_key_env"] = api_key_env
    agent_cfg["subagent"]["reasoning"] = {"effort": "low"}
    agent_cfg["oracle"]["models"] = ["test/small", "test/large"]
    agent_cfg["oracle"]["learn"] = False
    with patch.dict(
        "os.environ",
        {
            "ARBAS_AGENT_CONFIG": AgentSettings.model_validate(agent_cfg).model_dump_json(),
            "AGL_ROLLOUT_MODE": "val",
            "AGL_OPENAI_BASE_URL": "https://gateway.invalid/v1",
            "AGL_KEY": "gateway",
            "OPENROUTER_API_KEY": "router",
            "POLZA_API_KEY": "polza",
            "CUSTOM_LLM_API_KEY": "custom",
        },
        clear=True,
    ):
        config = load_config()
    assert config.orchestrator_api_key == "gateway"
    assert config.subagent_api_key == expected_key
    assert config.subagent.reasoning == {"effort": "low"}
    assert config.orchestrator.reasoning is None
    assert config.oracle.models == ["test/small", "test/large"]
    assert config.oracle.learn is False
    assert config.mode == "val"


def test_configured_subagent_key_env_and_agl_key_are_required():
    agent_cfg = base_agent_settings_dict()
    encoded = AgentSettings.model_validate(agent_cfg).model_dump_json()
    with (
        patch.dict(
            "os.environ",
            {
                "ARBAS_AGENT_CONFIG": encoded,
                "AGL_OPENAI_BASE_URL": "https://gateway.invalid/v1",
                "AGL_KEY": "gateway",
                "POLZA_API_KEY": "legacy-ignored",
            },
            clear=True,
        ),
        pytest.raises(ValueError, match="Set OPENROUTER_API_KEY"),
    ):
        load_config()

    with (
        patch.dict(
            "os.environ",
            {
                "ARBAS_AGENT_CONFIG": encoded,
                "AGL_OPENAI_BASE_URL": "https://gateway.invalid/v1",
                "OPENAI_API_KEY": "legacy-ignored",
                "OPENROUTER_API_KEY": "router",
            },
            clear=True,
        ),
        pytest.raises(ValueError, match="Set AGL_KEY"),
    ):
        load_config()

    shared_env = {
        "ARBAS_AGENT_CONFIG": encoded,
        "AGL_OPENAI_BASE_URL": "https://gateway.invalid/v1",
        "AGL_KEY": "gateway",
        "OPENROUTER_API_KEY": "router-subagent",
    }
    with patch.dict("os.environ", shared_env, clear=True):
        shared_cfg = load_config()
    assert shared_cfg.subagent.base_url == OPENROUTER_VPS_URL
    assert run.judge_connection(shared_cfg) == (OPENROUTER_VPS_URL, "router-subagent")

    separate_judge = base_agent_settings_dict()
    separate_judge["oracle"]["models"] = ["test/worker"]
    separate_judge["judge"]["base_url"] = "https://separate-judge.invalid/v1"
    separate_encoded = AgentSettings.model_validate(separate_judge).model_dump_json()
    separate_env = {**shared_env, "ARBAS_AGENT_CONFIG": separate_encoded}
    with (
        patch.dict("os.environ", separate_env, clear=True),
        pytest.raises(ValueError, match=r"Set JUDGE_API_KEY for the separate judge\.base_url"),
    ):
        load_config()
    with patch.dict("os.environ", {**separate_env, "JUDGE_API_KEY": "judge-key"}, clear=True):
        separate_cfg = load_config()
    assert run.judge_connection(separate_cfg) == ("https://separate-judge.invalid/v1", "judge-key")

    legacy_host_cfg = base_agent_settings_dict()
    legacy_host_cfg["subagent"].pop("api_key_env", None)
    legacy_host_cfg["subagent"]["base_url"] = "https://openrouter.ai/api/v1"
    with (
        patch.dict(
            "os.environ",
            {
                "ARBAS_AGENT_CONFIG": AgentSettings.model_validate(legacy_host_cfg).model_dump_json(),
                "AGL_OPENAI_BASE_URL": "https://gateway.invalid/v1",
                "AGL_KEY": "gateway",
                "OPENROUTER_API_KEY": "router-fallback",
            },
            clear=True,
        ),
        pytest.raises(ValueError, match="Set SUBAGENT_API_KEY"),
    ):
        load_config()


def test_build_agent_config_resolves_interpolations_and_overrides():
    encoded = build_agent_config(
        TRAINING_YAML,
        config_overrides=[
            "actor_rollout_ref.rollout.temperature=0.42",
            "agents.orchestrator.max_turns=10",
        ],
    )
    parsed = AgentSettings.model_validate_json(encoded)
    assert parsed.orchestrator.temperature == 0.42
    assert parsed.orchestrator.max_turns == 10
    assert parsed.orchestrator.preserve_token_history
    assert parsed.oracle.checkpoint is None
    assert parsed.subagent.api_key_env == "OPENROUTER_API_KEY"

    with pytest.raises(ValidationError, match="file path or null"):
        build_agent_config(TRAINING_YAML, config_overrides=["agents.oracle.checkpoint=auto"])


@pytest.mark.parametrize(
    ("section", "field"),
    [
        ("subagent", "max_steps"),
        ("subagent", "model"),
        ("subagent", "max_tokens"),
        ("oracle", "models"),
        ("sandbox", "max_workers"),
        ("sandbox", "cpus"),
        ("sandbox", "memory"),
        ("sandbox", "f2p_only"),
        ("orchestrator", "max_turns"),
    ],
)
def test_missing_agent_setting_fails_without_fallback(section, field):
    agent_cfg = base_agent_settings_dict()
    del agent_cfg[section][field]
    with pytest.raises(ValidationError, match=field):
        AgentSettings.model_validate(agent_cfg)


def test_sandbox_resource_limits_validate_and_normalize():
    agent_cfg = base_agent_settings_dict()
    agent_cfg["sandbox"]["memory"] = " 6G "
    parsed = AgentSettings.model_validate(agent_cfg)
    assert parsed.sandbox.memory == "6g"

    for bad_sandbox in (
        {"max_workers": 0},
        {"cpus": 0},
        {"memory": "0g"},
        {"memory": "6Gi"},
        {"memory": "invalid"},
    ):
        broken = base_agent_settings_dict()
        broken["sandbox"].update(bad_sandbox)
        with pytest.raises(ValidationError):
            AgentSettings.model_validate(broken)


def test_extra_agent_setting_is_rejected_fail_fast(tmp_path):
    agent_cfg = base_agent_settings_dict()
    agent_cfg["oracle"]["typo_field"] = 123
    with pytest.raises(ValidationError, match="extra_forbidden"):
        AgentSettings.model_validate(agent_cfg)

    cfg = OmegaConf.to_container(load_experiment_config(TRAINING_YAML))
    cfg["agents"]["subagent"]["typo_field"] = True
    bad_yaml = tmp_path / "bad.yaml"
    bad_yaml.write_text(OmegaConf.to_yaml(cfg))
    with pytest.raises(ValidationError, match="extra_forbidden"):
        build_agent_config(bad_yaml)


def test_training_reward_uses_yaml_penalty_settings(config):
    config.mode = "train"
    result = AgentRunResult(
        agent_name="orchestrator",
        model="model",
        steps_taken=4,
        usage=TokenUsage(total_tokens=20_000, max_prompt_tokens=8_000),
    )
    solved = Evaluation(resolved=True, reason="", timed_out=False)
    unsolved = Evaluation(resolved=False, reason="", timed_out=False)
    assert run.training_reward(solved, result, config) == pytest.approx(1 - 0.35 * 20_000 / 140_000)
    assert run.training_reward(solved, result, config, subagent_tokens=100_000) == pytest.approx(0.825)
    assert run.training_reward(solved, result, config, subagent_tokens=220_000) == pytest.approx(1 - 0.35 * 2 / 3)
    assert run.training_reward(unsolved, result, config, subagent_tokens=80_000) == 0.0
    config.mode = "val"
    assert run.training_reward(solved, result, config) == 1.0

    bad_reward = base_agent_settings_dict()
    bad_reward["reward"]["token_ref"] = 0
    with pytest.raises(ValidationError, match="token_ref"):
        AgentSettings.model_validate(bad_reward)


def test_legacy_reward_is_preserved_for_a_resumed_run(config):
    settings = config.model_dump()
    settings["reward"] = {
        "len_pen_t0": 80,
        "len_pen_lambda": 0.1,
        "prompt_pen_soft_start": 50_000,
        "prompt_pen_hard_cap": 64_000,
        "prompt_pen_max": 0.1,
        "subagent_token_ref": 80_000,
        "subagent_pen_max": 0.1,
    }
    legacy_config = type(config).model_validate(settings)
    result = AgentRunResult(
        agent_name="orchestrator", model="model", steps_taken=90, usage=TokenUsage(max_prompt_tokens=57_000)
    )
    solved = Evaluation(resolved=True, reason="", timed_out=False)
    assert run.training_reward(solved, result, legacy_config, subagent_tokens=40_000) == pytest.approx(0.85)


def test_oracle_routes_each_assignment_then_learns_from_delayed_score(config, tmp_path, sandbox):
    config.oracle.models = ["test/small", "test/large"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    config.subagent.reasoning = {"effort": "low"}
    sandbox._init_baseline()
    router = ModelRouter(config)
    config.openrouter_prices = dict.fromkeys(config.oracle.models, (0.1, 0.2))
    root = Client(
        [
            reply(tool="unknown_tool"),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Find bug"}),
            reply(
                tool="assign_task", arguments={"profile": "fix", "prompt": "Fix bug in helper.py", "context_from": [1]}
            ),
            submit("Done"),
        ]
    )
    worker = Client(
        [
            reply(tool="bash", arguments={"command": "touch calc.py"}),
            reply(finish="content_filter"),
            finish("Fixed"),
        ]
    )
    swarm = Orchestrator(config, root, worker, sandbox, router).run("An issue in calc.py " * 800)
    report = router.report()
    decisions = report["decisions"]
    assert len(decisions) == 2
    assert len({d["program_id"] for d in decisions}) == 2
    assert [d["agent_name"] for d in decisions] == ["fix_1", "fix_2"]
    assert [d["model"] for d in decisions] == [r.model for r in swarm.assignments]
    assert all(r["extra_body"] == {"reasoning": {"effort": "low"}} for r in worker.requests)
    first, second = [
        dict(zip(report["selector"]["feature_names"], decision["features"], strict=True)) for decision in decisions
    ]
    assert first == pytest.approx(
        {
            "profile_research": 0,
            "profile_fix": 1,
            "profile_verify": 0,
            "turn_progress": 2 / 100,
            "same_role_attempts": 0,
            "previous_failed": 0,
            "previous_no_change": 0,
            "previous_tool_error": 0,
            "previous_tokens": 0,
            "previous_model:test/small": 0,
            "previous_model:test/large": 0,
            "has_workspace_changes": 0,
            "workspace_file_count": 0,
            "issue_length": 1,
            "assignment_prompt_length": len("Find bug") / 1024,
            "starts_with_edit_verb": 0,
            "mentions_call_syntax": 0,
            "prior_results_length": 0,
            "has_source_locations": 0,
            "has_error_marker": 0,
            "python_file_count": 1 / 8,
            "bias": 1,
        }
    )
    prior = json.loads(worker.requests[2]["messages"][1]["content"])["prior_results"]
    assert prior[0]["summary"] == "Stopped: Incomplete response: content_filter."
    assert second == pytest.approx(
        first
        | {
            "turn_progress": 3 / 100,
            "same_role_attempts": 1 / 100,
            "previous_failed": 1,
            "previous_tokens": 240 / 25240,
            f"previous_model:{decisions[0]['model']}": 1,
            "has_workspace_changes": 1,
            "workspace_file_count": 1 / 8,
            "assignment_prompt_length": len("Fix bug in helper.py") / 1024,
            "starts_with_edit_verb": 1,
            "prior_results_length": len(json.dumps(prior, ensure_ascii=False)) / 4000,
            "has_error_marker": 1,
            "python_file_count": 2 / 8,
        }
    )
    assert router.selector.n_update == 0
    assert len(LinUCB.load(config.oracle.checkpoint).reservations) == 2
    assert {d["model"] for d in decisions} == set(config.oracle.models)

    swarm.assignments[1].usage.cost_usd = 0.001
    router.feedback([1, 0], swarm.assignments, resolved=True)
    assert LinUCB.load(config.oracle.checkpoint).n_update == 2
    assert [d["score"] for d in router.report()["decisions"]] == [1, 0]
    assert router.report()["decisions"][0]["reward"] > 0
    assert router.report()["decisions"][1]["reward"] < 0
    resumed = ModelRouter(config)
    assert resumed.selector.n_select == 2
    assert resumed.selector.n_update == 2
    np.testing.assert_array_equal(resumed.selector.A, router.selector.A)
    np.testing.assert_array_equal(resumed.selector.b, router.selector.b)
    expected_b = np.zeros_like(resumed.selector.b)
    for x, d in router.choices:
        expected_b[resumed.selector.index[d["model"]]] += d["reward"] * x
    np.testing.assert_allclose(resumed.selector.b, expected_b)
    state = resumed.selector.state()
    assert state["feature_names"] == list(first)
    for index, model in enumerate(resumed.selector.models):
        np.testing.assert_allclose(state["theta"][model], np.linalg.solve(resumed.selector.A[index], expected_b[index]))


def route_initial_fix(router, defaults):
    spec = AgentSpec(name="fix_1", profile="fix", system_prompt="Fix")
    return router.select(
        "Issue",
        spec,
        TaskAssignment(agent_name=spec.name, prompt="Fix"),
        defaults,
        turn=1,
        previous_assignments=(),
        workspace_files=(),
    )


@pytest.mark.parametrize("validation_mode", [False, True])
def test_oracle_frozen_evaluation_does_not_change_checkpoint(config, tmp_path, validation_mode):
    config.oracle.models = ["test/small", "test/large"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    ModelRouter(config).selector.save(config.oracle.checkpoint)
    before = Path(config.oracle.checkpoint).read_bytes()
    if validation_mode:
        config.mode = "val"
    else:
        config.oracle.learn = False
    router = ModelRouter(config)
    settings = route_initial_fix(router, config.subagent)
    router.feedback([1], [AssignmentResult(agent_name="fix_1", model=settings.model)], resolved=True)
    assert router.selector.n_update == 0
    assert router.report()["decisions"][0]["learned"] is False
    assert Path(config.oracle.checkpoint).read_bytes() == before
    assert not Path(config.oracle.checkpoint).with_suffix(".lock").exists()


@pytest.mark.parametrize(
    ("learn", "alpha", "expected"),
    [(False, 0.3, "test/known"), (True, 0.3, "test/unseen"), (True, 0.05, "test/known")],
)
def test_oracle_exploration_uses_config_only_during_learning(config, tmp_path, learn, alpha, expected):
    config.oracle.models = ["test/known", "test/unseen"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    config.oracle.learn = False
    router = ModelRouter(config)
    route_initial_fix(router, config.subagent)
    selector = router.selector
    x = router.choices[0][0]
    selector.update(x, "test/known", 0.2)
    selector.updates[:] = config.oracle.warmup_assignments
    selector.save(config.oracle.checkpoint)

    config.oracle.learn = learn
    config.oracle.alpha_ucb = alpha
    router = ModelRouter(config)
    try:
        assert route_initial_fix(router, config.subagent).model == expected
        assert router.selector.state()["alpha_ucb"] == alpha
    finally:
        router.release()


@pytest.mark.parametrize("patch_text", ["", "+corrected"])
def test_oracle_last_turn_distinguishes_patch_from_limit(config, tmp_path, patch_text):
    config.oracle.models = ["small", "large"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    config.oracle.learn = False
    config.orchestrator.max_turns = 3
    router = ModelRouter(config)
    router.select(
        "Issue",
        AgentSpec(name="fix_3", profile="fix", system_prompt="Fix"),
        TaskAssignment(agent_name="fix_3", prompt="  FIX parse_date() in parser.py:13"),
        config.subagent,
        turn=3,
        previous_assignments=[
            AssignmentResult(
                agent_name="fix_1", profile="fix", model="small", status="step_limit", step_patch=patch_text
            ),
            AssignmentResult(agent_name="verify_2", profile="verify", model="large", status="failed"),
        ],
        workspace_files=["parser.py"] if patch_text else [],
    )
    features = dict(zip(router.feature_names, router.choices[0][0], strict=True))
    assert features["turn_progress"] == 1
    assert features["previous_failed"] == 0
    assert features["previous_no_change"] == (not patch_text)
    assert features["previous_model:small"] == 1
    assert features["previous_model:large"] == 0
    assert features["has_source_locations"] == 1
    assert features["starts_with_edit_verb"] == 1
    assert features["mentions_call_syntax"] == 1


def test_oracle_warmup_counts_valid_updates_and_pending_contexts(config, tmp_path):
    config.oracle.models = ["small", "medium", "large"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    routers = [ModelRouter(config) for _ in range(6)]
    models = [route_initial_fix(router, config.subagent).model for router in routers]
    assert all(models.count(model) == 2 for model in config.oracle.models)

    for router, model in zip(routers, models, strict=True):
        if model != "large":
            result = AssignmentResult(agent_name="fix_1", model=model)
            router.feedback([None if model == "small" else 0.0], [result], resolved=False)

    saved = LinUCB.load(config.oracle.checkpoint)
    assert saved.pulls.tolist() == [2, 2, 0]
    assert saved.updates.tolist() == [0, 2, 0]
    assert len(saved.reservations) == 2
    for _ in range(2):
        assert route_initial_fix(ModelRouter(config), config.subagent).model == "small"


def test_oracle_pending_context_only_reduces_exploration_until_release(config, tmp_path):
    config.oracle.models = ["small", "large"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    config.oracle.warmup_assignments = 1
    for _ in range(2):
        router = ModelRouter(config)
        model = route_initial_fix(router, config.subagent).model
        router.feedback([0.5], [AssignmentResult(agent_name="fix_1", model=model)], resolved=False)

    router = ModelRouter(config)
    selected = route_initial_fix(router, config.subagent).model
    features = router.choices[0][0]
    saved = LinUCB.load(config.oracle.checkpoint)
    means = saved.scores(features, explore=False)
    assert means["small"] == pytest.approx(means["large"])
    design = np.eye(saved.d) + 2 * np.outer(features, features)
    bonus = config.oracle.alpha_ucb * np.sqrt(features @ np.linalg.solve(design, features))
    assert saved.scores(features)[selected] == pytest.approx(means[selected] + bonus)
    other = ModelRouter(config)
    assert route_initial_fix(other, config.subagent).model != selected
    other.release()
    router.release()
    restored = LinUCB.load(config.oracle.checkpoint)
    assert restored.scores(features, explore=False) == means
    assert restored.scores(features)[selected] > saved.scores(features)[selected]
    assert restored.n_update == 2
    np.testing.assert_array_equal(restored.A, saved.A)


def test_oracle_skips_partial_cost_but_accepts_explicit_zero(config, tmp_path):
    config.oracle.models = ["small"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    for cost in [None, 0.0]:
        router = ModelRouter(config)
        model = route_initial_fix(router, config.subagent).model
        result = AssignmentResult(agent_name="fix_1", model=model)
        for price in [0.001, cost]:
            usage = reply().usage
            usage.cost = price
            result.usage.add(usage)
            call = ModelCall(finish_reason="stop", usage=TokenUsage())
            call.usage.add(usage)
            result.model_calls.append(call)
        router.feedback([1.0], [result], resolved=False)
        decision = router.report()["decisions"][0]
        assert decision["cost"] == (None if cost is None else 0.001)
        assert decision["learned"] == (cost is not None)
    assert LinUCB.load(config.oracle.checkpoint).updates.tolist() == [1]


def test_oracle_shared_checkpoint_keeps_updates_from_other_episodes(config, tmp_path):
    config.oracle.models = ["test/small", "test/large"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    routers = [ModelRouter(config) for _ in range(4)]

    def episode(router):
        settings = route_initial_fix(router, config.subagent)
        result = AssignmentResult(agent_name="fix_1", model=settings.model, usage=TokenUsage(cost_usd=0.0001))
        router.feedback([1], [result], resolved=True)

    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(episode, routers))
    learned = LinUCB.load(config.oracle.checkpoint)
    assert learned.n_select == 4
    assert learned.n_update == 4
    assert learned.pulls.tolist() == [2, 2]
    x = routers[0].choices[0][0]
    np.testing.assert_allclose(learned.A.sum(axis=0), 2 * np.eye(learned.d) + 4 * np.outer(x, x))
    np.testing.assert_allclose(learned.b.sum(axis=0), 4 * (0.8 - 0.1 * 0.0001 / 0.0031) * x)


def test_oracle_failed_checkpoint_write_does_not_count_as_learning(config, tmp_path):
    checkpoint = tmp_path / "router.pkl"
    config.oracle.models = ["small"]
    config.oracle.checkpoint = str(checkpoint)
    router = ModelRouter(config)
    model = route_initial_fix(router, config.subagent).model
    result = AssignmentResult(agent_name="fix_1", model=model)
    reserved = checkpoint.read_bytes()

    with patch("os.replace", side_effect=OSError("disk full")), pytest.raises(OSError, match="disk full"):
        router.feedback([1.0], [result], resolved=True)

    assert checkpoint.read_bytes() == reserved
    assert not list(tmp_path.glob("*.tmp"))
    assert router.selector.n_update == 0
    assert not router.report()["decisions"][0]["learned"]
    router.release()
    saved = LinUCB.load(checkpoint)
    assert not saved.reservations
    assert saved.n_select == saved.n_update == 0
    assert not router.report()["decisions"][0]["learned"]


def test_load_pre_migration_checkpoint_with_pending_assignment(tmp_path):
    selector = LinUCB(["a", "b"], feature_names=["bias"], alpha_ucb=1.0)
    features = np.array([1.0])
    selector.update(features, "a", 0.5)
    selector.reservations["pending"] = _Reservation("b", 123.0, features)
    # Protocol 0 stores class references as newline-delimited module and class names.
    payload = pickle.dumps(selector, protocol=0)
    module = b"carbas.routing.linucb\n"
    assert payload.count(module) == 2
    checkpoint = tmp_path / "linucb.pkl"
    checkpoint.write_bytes(payload.replace(module, b"cexamples.swe_smith.hierarchical.oracle\n"))

    restored = LinUCB.load(checkpoint)
    assert restored.reservations["pending"].model == "b"
    assert restored.scores(features) == selector.scores(features)
    assert restored.select(features) == selector.select(features)


def test_oracle_rejects_checkpoint_from_another_model_pool(config, tmp_path):
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    config.oracle.models = ["old/model"]
    ModelRouter(config).selector.save(config.oracle.checkpoint)
    config.oracle.models = ["test/small", "test/large"]
    with pytest.raises(ValueError, match="checkpoint pool"):
        ModelRouter(config)


def test_oracle_keeps_old_weights_for_evaluation_but_does_not_mix_training_rewards(config, tmp_path):
    config.oracle.models = ["test/small", "test/large"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    token_ref = config.oracle.token_ref
    config.oracle.token_ref = None
    ModelRouter(config).selector.save(config.oracle.checkpoint)

    config.oracle.token_ref = token_ref
    with pytest.raises(ValueError, match="different reward"):
        ModelRouter(config)

    config.oracle.learn = False
    assert ModelRouter(config).selector.models == config.oracle.models


def test_oracle_rejects_hashing_checkpoint(config, tmp_path):
    config.oracle.models = ["test/small"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    selector = LinUCB(config.oracle.models, feature_names=[f"legacy_{i}" for i in range(64)], alpha_ucb=1.0)
    del selector.feature_names
    selector.save(config.oracle.checkpoint)
    with pytest.raises(ValueError, match="incompatible feature schema"):
        ModelRouter(config)


def test_oracle_resumes_from_saved_checkpoint(config, tmp_path):
    checkpoint = tmp_path / "linucb.pkl"
    config.oracle.models = ["test/small", "test/large"]
    config.oracle.checkpoint = str(checkpoint)
    selector = ModelRouter(config).selector
    selector.update(np.ones(selector.d) / np.sqrt(selector.d), "test/small", 0.5)
    selector.save(checkpoint)
    router = ModelRouter(config)
    settings = route_initial_fix(router, config.subagent)
    router.feedback(
        [1.0], [AssignmentResult(agent_name="fix_1", model=settings.model, usage=TokenUsage())], resolved=True
    )
    report = json.loads(json.dumps(router.report()))
    assert report["selector"]["n_select"] == 1
    assert report["selector"]["n_update"] == 2
    assert LinUCB.load(checkpoint).n_update == 2


@pytest.fixture
def assignment_result():
    return AssignmentResult(
        agent_name="worker_identity",
        model="worker_model_identity",
        profile="research",
        assignment=TaskAssignment(
            agent_name="worker_identity", prompt="Find the arithmetic bug", context="Look at calc"
        ),
        summary="Found subtraction instead of addition",
        status="completed",
        messages=[{"role": "tool", "content": "Command: cat calc.py\ndef add(a,b): return a-b"}],
        step_patch="diff --git a/calc.py b/calc.py\n-    return a - b\n+    return a + b\n",
        step_diff_stat="calc.py | 2 +-",
        observations=[WorkspaceObservation(tool="search_code", turn=1, exit_code=0, output="calc.py:2: return a - b")],
    )


def test_semantic_judge_gets_evidence_without_worker_model_or_identity(config, assignment_result):
    client = Client([reply('{"score":0.8,"reason":"The shown function contains the arithmetic error"}')])
    judgment = run.evaluate_assignment(client, "Fix addition", assignment_result, config)
    assert judgment.score == 0.8
    assert judgment.error is None
    request = client.requests[0]
    assert "tools" not in request
    assert request["temperature"] == 0
    assert request["response_format"] == {"type": "json_object"}
    evidence = json.loads(request["messages"][1]["content"])
    assert evidence["assignment"] == "Find the arithmetic bug"
    assert evidence["profile"] == "research"
    assert "worker_instructions" not in evidence
    assert evidence["source_evidence"] == ["calc.py:2: return a - b"]
    assert evidence["bash_results"] == []
    assert evidence["workspace_changed"] is True
    assert "patch_before" not in evidence
    assert "patch_after" not in evidence
    assert "worker_identity" not in request["messages"][1]["content"]
    assert "worker_model_identity" not in request["messages"][1]["content"]
    assert assignment_result.messages == [{"role": "tool", "content": "Command: cat calc.py\ndef add(a,b): return a-b"}]

    assignment_result.step_patch = None
    client_missing = Client([reply('{"score":0.5,"reason":"Patch capture unavailable"}')])
    run.evaluate_assignment(client_missing, "Fix addition", assignment_result, config)
    missing_evidence = json.loads(client_missing.requests[0]["messages"][1]["content"])
    assert missing_evidence["workspace_changed"] is None


@pytest.mark.parametrize("base_url", [OPENROUTER_URL, OPENROUTER_VPS_URL])
def test_openrouter_subagent_and_judge_use_routing_without_configured_prices(
    config, assignment_result, sandbox, base_url
):
    config.openrouter_prices.clear()
    config.subagent.base_url = base_url
    config.subagent.reasoning = {"effort": "low"}
    worker_client = Client([reply(tool="bash", arguments={"command": "true"}), finish("Done")], base_url)
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), worker_client, config, sandbox)
    assignment = TaskAssignment(agent_name="fix_1", prompt="Fix")
    assert worker.execute("Issue", assignment, config.subagent).status == "completed"
    assert "tools" in worker_client.requests[0]
    for request in worker_client.requests:
        assert "parallel_tool_calls" not in request
        assert request["extra_body"] == {
            "provider": {**OPENROUTER_PROVIDER, "max_price": {"completion": 0.4}},
            "reasoning": {"effort": "low"},
        }

    config.judge.reasoning = {"enabled": False}
    judge_client = Client([reply('{"score":1,"reason":"Checked"}')], base_url)
    assert run.evaluate_assignment(judge_client, "Issue", assignment_result, config).score == 1.0
    assert judge_client.requests[0]["response_format"] == {"type": "json_object"}
    assert judge_client.requests[0]["extra_body"] == {
        "provider": OPENROUTER_PROVIDER,
        "reasoning": {"enabled": False},
    }


@pytest.mark.parametrize(
    "config_path",
    [
        "configs/training.yaml",
        "configs/training_pilot.yaml",
        "experiments/pilot_qwen_fixed.yaml",
        "experiments/pilot_qwen_oracle.yaml",
    ],
)
def test_openrouter_preflight_sends_runtime_parameters(monkeypatch, config_path):
    path = TRAINING_YAML.parents[1] / config_path
    config_name = path.name
    settings = AgentSettings.model_validate_json(build_agent_config(path))
    requests = []

    def respond(request):
        assert str(request.url) == f"{OPENROUTER_VPS_URL}/chat/completions"
        assert request.headers["Authorization"] == "Bearer vps-key"
        body = json.loads(request.content)
        requests.append(body)
        response = reply('{"score":1,"reason":"Checked"}') if "response_format" in body else reply(tool="check")
        return httpx.Response(200, json=response.model_dump(mode="json"))

    def make_client(**kwargs):
        return OpenAI(**kwargs, http_client=httpx.Client(transport=httpx.MockTransport(respond)))

    monkeypatch.setattr("openai.OpenAI", make_client)
    monkeypatch.delenv("SUBAGENT_API_KEY", raising=False)
    monkeypatch.delenv("JUDGE_API_KEY", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "vps-key")
    validate_openrouter(settings)

    provider = OPENROUTER_PROVIDER
    if config_name == "pilot_qwen_fixed.yaml":
        assert settings.subagent.model == "qwen/qwen4-35b-a3b"
        assert settings.openrouter_prices[settings.subagent.model] == (0.030, 0.180)
        provider = {**OPENROUTER_PROVIDER, "quantizations": ["fp8"]}
        max_price = {"prompt": 0.030, "completion": 0.180}
    elif config_name == "pilot_qwen_oracle.yaml":
        assert settings.subagent.model == "qwen/qwen3.5-9b"
        max_price = {"prompt": 0.195, "completion": 1.56}
    else:
        assert settings.subagent.model == "deepseek/deepseek-v4.1-flash-1017"
        max_price = {"completion": 0.40}
    if config_name == "pilot_qwen_oracle.yaml":
        assert settings.oracle.learn and settings.oracle.feedback == "semantic"
        assert settings.oracle.models == ["qwen/qwen3.5-9b", "qwen/qwen3.5-27b", "qwen/qwen3.5-35b-a3b"]
        judge = requests.pop()
        assert judge["model"] == "google/gemma-4-26b-a4b-it"
        assert judge["response_format"] == {"type": "json_object"}
        assert judge["reasoning"] == {"enabled": False}
    else:
        assert not settings.oracle.models and not settings.oracle.learn
    for request, model in zip(requests, settings.oracle.models or [settings.subagent.model], strict=True):
        assert request["model"] == model
        assert model in settings.openrouter_prices
        assert request["max_tokens"] == 8192
        assert request["temperature"] == settings.subagent.temperature
        assert request["reasoning"] == {"effort": "low"}
        assert request["provider"] == {**provider, "max_price": max_price}
        assert "parallel_tool_calls" not in request
        assert "response_format" not in request


@pytest.mark.parametrize(
    "response",
    [
        reply("not JSON"),
        reply('{"score":2,"reason":"out of range"}'),
        reply('{"score":"NaN","reason":"not finite"}'),
        reply('{"score":0.8}'),
        reply('{"score":0.8,"reason":"cut off"}', finish="length"),
        APIError("judge offline", httpx.Request("POST", "https://judge.invalid"), body=None),
    ],
)
def test_invalid_judge_result_is_missing_feedback_not_zero(config, assignment_result, response):
    judgment = run.evaluate_assignment(Client([response]), "Fix addition", assignment_result, config)
    assert judgment.score is None
    assert judgment.error


def test_judge_truncates_diff_and_uses_executed_checks_without_mutating_episode(config, assignment_result, sandbox):
    command = "bash -c 'printf START; exit 7' && printf NEVER"
    worker_client = Client([reply(tool="bash", arguments={"command": command}), finish("I claim the test passed")])
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), worker_client, config, sandbox)
    result = worker.execute("Fix addition", assignment_result.assignment, config.subagent)
    saved_messages = json.loads(json.dumps(result.messages))
    saved_patch = "DIFF_START\n" + "+added_line\n" * 1000 + "DIFF_END"
    result.step_patch = saved_patch
    client = Client([reply('{"score":0.3,"reason":"Evidence received"}')])
    run.evaluate_assignment(client, "Fix addition", result, config)
    evidence = json.loads(client.requests[0]["messages"][1]["content"])

    assert evidence["report"] == "I claim the test passed"
    assert evidence["bash_results"] == [{"turn": 1, "command": command, "exit_code": 7, "output": "START"}]
    assert "command_observations" not in evidence
    assert evidence["step_patch"].startswith("DIFF_START\n")
    assert evidence["step_patch"].endswith("DIFF_END")
    assert "[step_patch truncated:" in evidence["step_patch"]
    assert len(evidence["step_patch"]) <= 3000
    result.profile = "verify"
    verify_client = Client([reply('{"score":0.3,"reason":"Evidence received"}')])
    run.evaluate_assignment(verify_client, "Fix addition", result, config)
    verify = json.loads(verify_client.requests[0]["messages"][1]["content"])
    assert verify["bash_results"] == evidence["bash_results"]
    assert "step_patch" not in verify
    assert verify["workspace_changed"] is True
    assert result.messages == saved_messages
    assert result.step_patch == saved_patch


def test_judge_skips_rejected_bash_but_keeps_executed_command(config, sandbox):
    worker_client = Client(
        [
            reply(calls=[("bash", {}), ("bash", {"command": "printf checked"})]),
            finish("Printed checked"),
        ]
    )
    worker = SubAgent(
        AgentSpec(name="verify_1", profile="verify", system_prompt="Verify"), worker_client, config, sandbox
    )
    result = worker.execute(
        "Check output", TaskAssignment(agent_name="verify_1", prompt="Print checked"), config.subagent
    )
    assert result.tool_errors == {"invalid_arguments": 1}
    judge = Client([reply('{"score":1,"reason":"Output matches"}')])
    assert run.evaluate_assignment(judge, "Check output", result, config).score == 1
    evidence = json.loads(judge.requests[0]["messages"][1]["content"])
    assert evidence["bash_results"] == [{"turn": 1, "command": "printf checked", "exit_code": 0, "output": "checked"}]


def test_research_judge_sees_source_and_failed_reproduction(task, config, sandbox):
    sandbox.setup(task["instance_id"], task["FAIL_TO_PASS"])
    command = f"{shlex.quote(sandbox.python)} -c 'from calc import add; assert add(2, 3) == 5'"
    worker_client = Client(
        [
            reply(tool="read_file", arguments={"path": "calc.py"}),
            reply(tool="bash", arguments={"command": command}),
            finish("calc.py:2 subtracts."),
        ]
    )
    worker = SubAgent(
        AgentSpec(name="research_1", profile="research", system_prompt="Research"), worker_client, config, sandbox
    )
    result = worker.execute(
        "Fix addition", TaskAssignment(agent_name="research_1", prompt="Locate and reproduce"), config.subagent
    )
    judge = Client([reply('{"score":1,"reason":"Bug reproduced"}')])
    run.evaluate_assignment(judge, "Fix addition", result, config)
    evidence = json.loads(judge.requests[0]["messages"][1]["content"])
    (source,) = evidence["source_evidence"]
    assert "calc.py: lines 1-2" in source and "2 |     return a - b" in source
    (reproduction,) = evidence["bash_results"]
    assert reproduction["command"] == command and reproduction["exit_code"] == 1
    assert "AssertionError" in reproduction["output"]


def test_worker_observations_are_compact_and_share_judge_budget(config, sandbox):
    config.subagent.max_steps = 6
    (Path(sandbox.root) / "calc.py").write_text(("value = " + "1" * 100 + "\n") * 32)
    commands = [f"printf '%s' 'START_{i}" + "x" * 8000 + f"END_{i}'" for i in range(4)]
    worker_client = Client(
        [
            reply(
                calls=[
                    ("read_file", {"path": "calc.py", "start_line": 1, "end_line": 10}),
                    ("read_file", {"path": "calc.py", "start_line": 11, "end_line": 20}),
                ]
            ),
            *(reply(tool="bash", arguments={"command": command}) for command in commands),
            finish("Done"),
        ]
    )
    worker = SubAgent(
        AgentSpec(name="research_1", profile="research", system_prompt="Research"), worker_client, config, sandbox
    )
    result = worker.execute("Issue", TaskAssignment(agent_name="research_1", prompt="Investigate"), config.subagent)
    observations = [item for item in result.observations if item.tool == "bash"]
    assert len(observations) == len(commands)
    for i, item in enumerate(observations):
        assert item.command == commands[i] and item.exit_code == 0
        assert len(item.output) <= config.sandbox.obs_char_cap
        assert item.output.startswith(f"START_{i}") and item.output.endswith(f"END_{i}")

    judge = Client([reply('{"score":0.5,"reason":"Evidence received"}')])
    run.evaluate_assignment(judge, "Issue", result, config)
    evidence = json.loads(judge.requests[0]["messages"][1]["content"])
    assert len(evidence["source_evidence"]) == 2
    assert len(evidence["bash_results"]) == len(commands)
    total_chars = sum(len(source) for source in evidence["source_evidence"])
    for i, check in enumerate(evidence["bash_results"]):
        total_chars += len(check["command"]) + len(check["output"])
        assert check["exit_code"] == 0 and check["output"].endswith(f"END_{i}")
    assert total_chars <= 3000


def test_oracle_skips_failed_judgments_but_updates_for_valid_zero(config, tmp_path):
    config.oracle.models = ["test/small"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    router = ModelRouter(config)
    spec = AgentSpec(name="fix_1", profile="fix", system_prompt="Fix")
    results = []
    for prompt in ["First", "Second", "Third"]:
        assignment = TaskAssignment(agent_name=spec.name, prompt=prompt)
        settings = router.select(
            "Issue",
            spec,
            assignment,
            config.subagent,
            turn=len(results) + 1,
            previous_assignments=results,
            workspace_files=(),
        )
        results.append(AssignmentResult(agent_name=spec.name, model=settings.model, assignment=assignment))
    assert router.selector.n_update == 0
    router.feedback([1, None, 0], results, resolved=True)
    assert router.selector.n_update == 2
    assert LinUCB.load(config.oracle.checkpoint).n_update == 2
    assert [d["learned"] for d in router.report()["decisions"]] == [True, False, True]
    assert [d["reward"] for d in router.report()["decisions"]] == [0.8, None, 0]
    assert router.report()["score_source"] == "semantic_judge"


def test_assignment_patches_are_captured_incrementally_across_all_roles(task, config, tmp_path, sandbox):
    config.oracle.models = ["test/small"]
    config.oracle.checkpoint = str(tmp_path / "router.pkl")
    sandbox.setup(task["instance_id"], task["FAIL_TO_PASS"])
    grep = "grep -n '^def add' calc.py"
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "First change"}),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Correct the change"}),
            reply(tool="assign_task", arguments={"profile": "research", "prompt": "Write note via bash"}),
            reply(tool="assign_task", arguments={"profile": "verify", "prompt": "Read calc without edits"}),
            submit("Done"),
        ]
    )
    worker = Client(
        [
            reply(
                tool="edit_file",
                arguments={"path": "calc.py", "old_str": "return a - b", "new_str": "return a * b"},
            ),
            reply(tool="bash", arguments={"command": grep}),
            finish("First change"),
            reply(
                tool="edit_file",
                arguments={"path": "calc.py", "old_str": "return a * b", "new_str": "return a + b"},
            ),
            reply(tool="bash", arguments={"command": "printf previous > previous.py"}),
            finish("Corrected"),
            reply(tool="bash", arguments={"command": "rm calc.py && rm previous.py && printf note > notes.txt"}),
            finish("Wrote note"),
            reply(tool="read_file", arguments={"path": "calc.py", "start_line": 1, "end_line": 10}),
            finish("Verified"),
        ]
    )
    swarm = Orchestrator(config, root, worker, sandbox, ModelRouter(config)).run("Fix addition")
    results = swarm.assignments

    assert "-    return a - b" in results[0].step_patch
    assert "+    return a * b" in results[0].step_patch
    assert "+    return a + b" not in results[0].step_patch
    assert "calc.py" in results[0].step_diff_stat

    assert "-    return a * b" in results[1].step_patch
    assert "+    return a + b" in results[1].step_patch
    assert "return a - b" not in results[1].step_patch

    assert results[2].step_patch == ""
    assert results[2].status == "failed"
    assert "Source changes were reverted" in results[2].error
    assert "Source changes were reverted" in root.requests[3]["messages"][-1]["content"]
    assert (Path(sandbox.root) / "previous.py").read_text() == "previous"
    assert not (Path(sandbox.root) / "notes.txt").exists()

    assert results[3].step_patch == ""
    assert results[3].step_diff_stat == ""

    first_worker_payload = json.loads(worker.requests[0]["messages"][1]["content"])
    second_worker_payload = json.loads(worker.requests[3]["messages"][1]["content"])
    assert first_worker_payload["workspace_files"] == []
    assert "workspace_diff_stat" not in first_worker_payload
    assert second_worker_payload["workspace_files"] == ["M\tcalc.py"]
    assert "calc.py" in second_worker_payload["workspace_diff_stat"]
    assert "1 insertion(+), 1 deletion(-)" in second_worker_payload["workspace_diff_stat"]
    assert "prior_progress" not in second_worker_payload
    assert "current_patch" not in second_worker_payload

    first_root_tool_reply = json.loads(root.requests[1]["messages"][-1]["content"])
    assert "calc.py" in first_root_tool_reply["changes"]
    assert "diff_excerpt" not in first_root_tool_reply and "return a * b" not in str(first_root_tool_reply)
    assert first_root_tool_reply["commands"][-1] == {
        "command": grep,
        "exit_code": 0,
        "output": "1:def add(a, b):\n",
    }

    final_patch = sandbox.capture_patch()
    assert "-    return a - b" in final_patch
    assert "+    return a + b" in final_patch
    assert "+++ b/previous.py" in final_patch
    assert "notes.txt" not in final_patch


def test_subagent_executes_mixed_batches_sequentially_and_rejects_oversized_batches(task, config, sandbox):
    sandbox.setup(task["instance_id"], task["FAIL_TO_PASS"])
    workdir = Path(sandbox.root)
    for idx in range(1, 10):
        (workdir / f"f{idx}.py").write_text(f"VAL_{idx} = {idx}\n")

    (workdir / "long.py").write_text("long_output = " + repr("x" * 9000) + "\n")
    client = Client(
        [
            reply(
                calls=[
                    ("find_files", {"pattern": "f1.py"}),
                    ("read_file", {"path": "long.py"}),
                    ("search_code", {"query": "VAL_2", "file_glob": "f2.py"}),
                    ("read_file", {"path": "calc.py"}),
                    ("edit_file", {"path": "calc.py", "old_str": "return a - b", "new_str": "return a + b"}),
                    ("bash", {"command": "python3 -c 'import calc; assert calc.add(2, 3) == 5; print(\"OK\")'"}),
                ]
            ),
            reply(calls=[("read_file", {"path": f"f{idx}.py"}) for idx in range(1, 10)]),
            finish("Fixed calc.py and verified in one mixed batch"),
        ]
    )
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)

    assert result.status == "completed"
    assert result.steps_taken == 3
    assert result.tool_errors == {"multiple_calls": 1}
    assert "return a + b" in (workdir / "calc.py").read_text()

    tool_msgs = [m for m in result.messages if m["role"] == "tool"]
    assert len(tool_msgs) == 6 + 9
    assert len(result.observations) == 6
    assert [m["tool_call_id"] for m in tool_msgs[:6]] == [f"call-{i}" for i in range(1, 7)]
    assert tool_msgs[0]["content"] == "f1.py"
    assert "long_output" in tool_msgs[1]["content"]
    assert "VAL_2" in tool_msgs[2]["content"]
    assert "return a - b" in tool_msgs[3]["content"]
    assert "Updated calc.py" in tool_msgs[4]["content"]
    assert "<returncode>0</returncode>" in tool_msgs[5]["content"] and "OK" in tool_msgs[5]["content"]
    assert sum(len(msg["content"]) for msg in tool_msgs[:6]) <= 4500
    assert tool_msgs[:6] == client.requests[1]["messages"][-6:]
    assert all("At most 8 tool calls" in m["content"] for m in tool_msgs[6:])


def test_profile_max_steps_and_validation_error_field_names(config, sandbox):
    config.orchestrator.max_turns = 1
    config.subagent.max_steps = {"fix": 11, "research": 7, "verify": 7}
    assert config.subagent.max_steps_for("fix") == 11
    assert config.subagent.max_steps_for("research") == 7
    assert config.subagent.max_steps_for("verify") == 7

    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix"}),
        ]
    )
    swarm = Orchestrator(config, root, Client([]), sandbox).run("Issue")
    assert swarm.orchestrator.tool_errors == {"invalid_arguments": 1}
    tool_reply = next(m["content"] for m in swarm.orchestrator.messages if m["role"] == "tool")
    assert "prompt:" in tool_reply and "Field required" in tool_reply


def test_readonly_profiles_reject_edit_file_and_orchestrator_rejects_parallel_assign_task(config, sandbox):
    config.orchestrator.max_turns = 1
    workdir = Path(sandbox.root)
    (workdir / "calc.py").write_text("x = 1\n")
    for profile in ("research", "verify"):
        client = Client(
            [
                reply(tool="edit_file", arguments={"path": "calc.py", "old_str": "x = 1", "new_str": "x = 2"}),
                finish("Checked"),
            ]
        )
        worker = SubAgent(
            AgentSpec(name=f"{profile}_1", profile=profile, system_prompt="Role"), client, config, sandbox
        )
        res = worker.execute("Issue", TaskAssignment(agent_name=f"{profile}_1", prompt="Check"), config.subagent)
        assert res.tool_errors == {"unknown_tool": 1}
        assert (workdir / "calc.py").read_text() == "x = 1\n"

    root = Client(
        [
            reply(
                calls=[
                    ("assign_task", {"profile": "research", "prompt": "First"}),
                    ("assign_task", {"profile": "verify", "prompt": "Second"}),
                ]
            ),
        ]
    )
    swarm = Orchestrator(config, root, Client([]), sandbox).run("Issue")
    assert swarm.assignments == []
    assert swarm.orchestrator.tool_errors == {"multiple_calls": 1}
    tool_replies = [m for m in swarm.orchestrator.messages if m["role"] == "tool"]
    assert [m["tool_call_id"] for m in tool_replies] == ["call-1", "call-2"]


def test_snapshot_failure_stops_episode_as_infrastructure_error(task, config, sandbox):
    sandbox.setup(task["instance_id"], task["FAIL_TO_PASS"])
    real_snapshot = sandbox.snapshot_tree
    calls = 0

    def flaky_snapshot():
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("transient git failure")
        return real_snapshot()

    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Step 1"}),
            reply(tool="assign_task", arguments={"profile": "research", "prompt": "Step 2"}),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Step 3"}),
            submit("Done"),
        ]
    )
    worker = Client(
        [
            reply(
                tool="edit_file", arguments={"path": "calc.py", "old_str": "return a - b", "new_str": "return a * b"}
            ),
            finish("Edited 1"),
            finish("Read only"),
            reply(
                tool="edit_file", arguments={"path": "calc.py", "old_str": "return a * b", "new_str": "return a + b"}
            ),
            finish("Edited 3"),
        ]
    )
    with patch.object(sandbox, "snapshot_tree", side_effect=flaky_snapshot):
        swarm = Orchestrator(config, root, worker, sandbox).run("Fix")

    (result,) = swarm.assignments
    assert result.step_patch is None
    assert result.infrastructure_error and swarm.orchestrator.infrastructure_error
    assert "transient git failure" in result.error
    assert len(root.requests) == 1


def test_training_parser_follows_effective_model(tmp_path):
    pytest.importorskip("verl")
    from arbas.training.train_smith_agent import build_config

    (tmp_path / "config.json").write_text('{"model_type": "qwen3_5"}')
    override = "actor_rollout_ref.model.path="
    local = build_config(config_overrides=[override + str(tmp_path)])
    other = build_config(config_overrides=[override + "Qwen/Qwen3-8B"])

    assert local.actor_rollout_ref.rollout.engine_kwargs.vllm.tool_call_parser == "qwen3_coder"
    assert Path(local.actor_rollout_ref.rollout.engine_kwargs.vllm.chat_template).name == "qwen35_chat_template.jinja"
    assert other.actor_rollout_ref.rollout.engine_kwargs.vllm.tool_call_parser == "hermes"


def test_usage_handles_none():
    usage = TokenUsage()
    usage.add(SimpleNamespace(prompt_tokens=None, completion_tokens=7, total_tokens=None))
    assert (usage.prompt_tokens, usage.completion_tokens, usage.total_tokens, usage.max_prompt_tokens) == (0, 7, 7, 0)


def test_orchestrator_rejects_blank_prompt_even_with_context(config, sandbox):
    config.orchestrator.max_turns = 1
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "   \n", "context_from": []}),
        ]
    )
    worker = Client([])
    result = Orchestrator(config, root, worker, sandbox).run("Issue")

    assert result.assignments == []
    assert result.orchestrator.tool_errors == {"invalid_arguments": 1}
    assert "non-empty task instruction" in result.orchestrator.messages[-1]["content"]
    assert worker.requests == []


def test_training_config_settings(tmp_path):
    pytest.importorskip("verl")

    from arbas.training.train_smith_agent import DEFAULT_CONFIG, build_config

    settings = load_experiment_config(DEFAULT_CONFIG)
    config_path = tmp_path / "experiment.yaml"
    OmegaConf.save(settings, config_path)
    config = build_config(config_path=config_path)

    assert config.actor_rollout_ref.model.path == settings.actor_rollout_ref.model.path
    assert config.actor_rollout_ref.model.lora_rank == settings.actor_rollout_ref.model.lora_rank == 0
    assert config.actor_rollout_ref.rollout.quantization == settings.actor_rollout_ref.rollout.quantization == "fp8"
    assert config.actor_rollout_ref.rollout.n == settings.actor_rollout_ref.rollout.n
    assert config.actor_rollout_ref.rollout.engine_kwargs.vllm.gdn_prefill_backend == "triton"
    assert (
        config.actor_rollout_ref.rollout.gpu_memory_utilization
        == settings.actor_rollout_ref.rollout.gpu_memory_utilization
    )
    assert config.ray_kwargs.ray_init.address == "local"
    assert config.trainer.logger == settings.trainer.logger
    assert config.data.train_files == settings.data.train_files
    assert config.agentlightning.trace_aggregator.trajectory_max_response_length == config.data.max_response_length
    assert "agents" not in config
    assert "experiment" not in config
    assert config.trainer.experiment_name == settings.experiment.name

    overridden = build_config(
        run_name="arbas-pilot-4tasks",
        config_overrides=[
            "actor_rollout_ref.actor.strategy=fsdp2",
            "ray_kwargs.ray_init.runtime_env.env_vars.MAX_JOBS=8",
        ],
    )
    assert overridden.trainer.experiment_name == "arbas-pilot-4tasks"
    assert overridden.actor_rollout_ref.actor.strategy == "fsdp2"
    assert overridden.ray_kwargs.ray_init.runtime_env.env_vars.MAX_JOBS == "8"


def test_prepare_ray_preserves_worker_defaults(monkeypatch):
    pytest.importorskip("verl")
    from arbas.training.train_smith_agent import build_config, prepare_ray

    defaults = {"VLLM_DISABLE_COMPILE_CACHE": "1", "VLLM_ALLOW_RUNTIME_LORA_UPDATING": "true"}
    monkeypatch.setattr("verl.trainer.constants_ppo.get_ppo_ray_runtime_env", lambda: {"env_vars": defaults})
    config = build_config(
        config_overrides=[
            "ray_kwargs.ray_init.runtime_env.env_vars.MAX_JOBS=1",
            "ray_kwargs.ray_init.runtime_env.env_vars.TEST_VAR=present",
        ]
    )
    monkeypatch.setenv("VERL_WEIGHT_TRANSFER_IPC_DIR", "/tmp/agl-ipc-test")
    monkeypatch.delenv("CPATH", raising=False)
    prepare_ray(config)
    assert dict(config.ray_kwargs.ray_init.runtime_env.env_vars) == {
        **defaults,
        "MAX_JOBS": "1",
        "TEST_VAR": "present",
        "VERL_WEIGHT_TRANSFER_IPC_DIR": "/tmp/agl-ipc-test",
    }

    monkeypatch.setenv("CPATH", "/custom/include")
    prepare_ray(config)
    assert config.ray_kwargs.ray_init.runtime_env.env_vars["CPATH"] == "/custom/include"


def test_extra_assignment_arguments_are_rejected_and_early_report_is_corrected_once(config, sandbox):
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix", "prompt_2": "Lost instruction"}),
            reply("Done"),
            reply("Still done"),
        ]
    )
    worker = Client([])
    result = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert result.assignments == []
    assert "prompt_2: Extra inputs are not permitted" in root.requests[1]["messages"][-1]["content"]
    assert root.requests[2]["messages"][-1]["content"] == "Use the tool interface to call assign_task or submit."
    assert result.orchestrator.tool_errors == {"invalid_arguments": 1, "missing_tool": 2}
    assert result.orchestrator.error == "Expected assign_task or submit"
    assert not worker.requests


def test_finish_on_last_turn_without_extra_request(config, sandbox):
    config.subagent.max_steps = 2
    client = Client(
        [reply(tool="bash", arguments={"command": "printf evidence"}), finish("Found evidence; no fix yet")]
    )
    worker = SubAgent(
        AgentSpec(name="research_1", profile="research", system_prompt="Research"), client, config, sandbox
    )
    result = worker.execute("Issue", TaskAssignment(agent_name="research_1", prompt="Find bug"), config.subagent)
    assert result.status == "completed"
    assert result.summary == "Found evidence; no fix yet"
    assert result.steps_taken == 2
    assert "Available turns" not in client.requests[0]["messages"][0]["content"]
    assert "tool_choice" not in client.requests[-1]
    assert "evidence" in json.dumps(client.requests[-1]["messages"])


def test_orchestrator_submits_on_last_turn_and_keeps_token_prefix(config, sandbox):
    config.orchestrator.max_turns = 2
    config.orchestrator.preserve_token_history = True
    delegation = reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix"})
    delegation.prompt_token_ids = [1, 2]
    delegation.choices[0].token_ids = [3, 4]
    final = submit("Finished")
    final.prompt_token_ids = [1, 2, 3, 4, 5]
    final.choices[0].token_ids = [6]
    root = Client([delegation, final])
    failed_check = "touch fixed.py && bash -c 'printf FAILED; exit 7' | tail -n 1"
    worker = Client(
        [
            reply(tool="bash", arguments={"command": failed_check}),
            reply(tool="bash", arguments={"command": "printf inspected"}),
            finish("Inspection complete"),
        ]
    )

    result = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert len(result.assignments) == 1
    assert result.orchestrator.status == "completed"
    assert "Available turns" not in root.requests[0]["messages"][0]["content"]
    request = root.requests[-1]
    assert "tool_choice" not in request
    assert request["extra_body"]["prompt_prefix_token_ids"] == [1, 2, 3, 4]
    (observation,) = request["messages"]
    handoff = json.loads(observation["content"])
    assert "delegations_remaining" not in handoff
    assert handoff["commands"][-1] == {
        "command": "printf inspected",
        "exit_code": 0,
        "output": "inspected",
    }
    assert handoff["commands"][0] == {"command": failed_check, "exit_code": 7, "output": "FAILED"}


def test_empty_last_worker_reply_does_not_finish(config, sandbox):
    config.subagent.max_steps = 2
    client = Client([reply(tool="bash", arguments={"command": "printf evidence"}), reply("")])
    worker = SubAgent(
        AgentSpec(name="research_1", profile="research", system_prompt="Research"), client, config, sandbox
    )
    result = worker.execute("Issue", TaskAssignment(agent_name="research_1", prompt="Find bug"), config.subagent)
    assert result.status == "step_limit"
    assert result.tool_errors == {"empty_response": 1}
    assert result.steps_taken == 2


def test_last_turn_executes_a_returned_tool_call(config, sandbox):
    config.subagent.max_steps = 2
    client = Client(
        [
            reply(tool="bash", arguments={"command": "printf first"}),
            reply(tool="bash", arguments={"command": "touch unexpected"}),
        ]
    )
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)
    assert result.status == "step_limit"
    assert not result.tool_errors
    assert result.steps_taken == 2
    assert (Path(sandbox.root) / "unexpected").exists()


@pytest.mark.parametrize("overflows", [False, True])
def test_policy_receives_compact_report_and_preserves_prefix_on_overflow(config, sandbox, overflows):
    config.orchestrator.preserve_token_history = True
    config.orchestrator.trajectory_max_response_length = 24576
    config.orchestrator.trajectory_max_total_length = 32768
    config.orchestrator.max_turns = 3
    workers_report = (
        "Findings: found calc.py with the reported behavior. "
        + "details " * (800 if overflows else 1)
        + "\nChanges: none\nChecks: claim passed\nRemaining: reproduce before fixing."
    )
    call = reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Reproduce"})
    call.prompt_token_ids, call.choices[0].token_ids = [1, 2], [3, 4]
    final = submit("The check failed.")
    final.prompt_token_ids, final.choices[0].token_ids = [1, 2, 3, 4, 5], [6]
    request = httpx.Request("POST", "http://gateway.invalid")
    limit = UnprocessableEntityError(
        "Context limit",
        response=httpx.Response(422, request=request),
        body={"detail": {"code": "continuation_context_limit"}},
    )
    root = Client([call, *([limit] if overflows else []), final])
    worker = Client(
        [reply(tool="bash", arguments={"command": "touch fixed.py; printf failed; exit 7"}), finish(workers_report)]
    )

    swarm = Orchestrator(config, root, worker, sandbox).run("Issue")

    assert swarm.orchestrator.status == "completed"
    assert swarm.orchestrator.steps_taken == 2
    assert len(root.requests) == (3 if overflows else 2)
    reply_sent = json.loads(root.requests[1]["messages"][0]["content"])
    assert len(reply_sent["summary"]) <= 1200
    assert reply_sent["summary"].endswith("Remaining: reproduce before fixing.")
    if not overflows:
        assert reply_sent["summary"] == workers_report
    assert reply_sent["commands"][-1] == {
        "command": "touch fixed.py; printf failed; exit 7",
        "exit_code": 7,
        "output": "failed",
    }
    assert swarm.assignments[0].summary == workers_report
    if overflows:
        original, compact = root.requests[1:]
        assert original["extra_body"] == compact["extra_body"]
        assert compact["extra_body"]["prompt_prefix_token_ids"] == [1, 2, 3, 4]
        assert compact["extra_body"]["continuation_token_limit"] == 24578
        output = json.loads(compact["messages"][0]["content"])
        assert output["report_truncated"] and len(output["summary"]) <= 1200
        assert "Remaining: reproduce before fixing." in output["summary"]
        assert output["commands"] == reply_sent["commands"]


def test_gateway_rejects_compact_report_without_replaying_assignment(config, sandbox):
    config.orchestrator.preserve_token_history = True
    config.orchestrator.trajectory_max_response_length = 24576
    config.orchestrator.trajectory_max_total_length = 16384
    assignment = reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Inspect"})
    assignment.prompt_token_ids = [1, 2]
    assignment.choices[0].token_ids = [3]
    requests = []

    def gateway(request):
        requests.append(json.loads(request.content))
        if len(requests) == 1:
            return httpx.Response(200, json=assignment.model_dump(mode="json"))
        return httpx.Response(422, json={"detail": {"code": "continuation_context_limit"}})

    worker = Client([finish("evidence " * 100)])
    with OpenAI(
        base_url=config.orchestrator_base_url,
        api_key=config.orchestrator_api_key,
        http_client=httpx.Client(transport=httpx.MockTransport(gateway)),
    ) as client:
        swarm = Orchestrator(config, client, worker, sandbox).run("Issue")

    first, original, compact = requests
    assert "prompt_prefix_token_ids" not in first and "continuation_token_limit" not in first
    for continuation in (original, compact):
        assert continuation["prompt_prefix_token_ids"] == [1, 2, 3]
        assert continuation["continuation_token_limit"] == 16384
        assert [m["role"] for m in continuation["messages"]] == ["tool"]
    assert "report_truncated" not in json.loads(original["messages"][0]["content"])
    assert json.loads(compact["messages"][0]["content"])["report_truncated"]
    assert len(worker.requests) == 1
    assert swarm.orchestrator.steps_taken == 1
    assert swarm.orchestrator.status == "failed"
    assert not swarm.orchestrator.infrastructure_error


def test_worker_usage_separates_missing_cost_estimates_and_explicit_zero(config, sandbox):
    config.openrouter_prices[config.subagent.model] = (1.0, 2.0)
    action = reply(tool="bash", arguments={"command": "printf evidence"})
    payload = action.model_dump()
    payload["provider"] = "Test upstream"
    payload["usage"].update(cost=0.0, prompt_tokens_details={"cached_tokens": 0})
    action = ChatCompletion.model_validate(payload)
    client = Client([action, finish("Findings: evidence")])
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)
    first, second = result.model_calls
    assert first.provider == "Test upstream" and first.finish_reason == "tool_calls"
    assert first.usage.actual_cost_usd == 0.0 and first.usage.cached_tokens == 0
    assert first.usage.estimated_cost_usd is None
    assert second.provider is None and second.finish_reason == "tool_calls"
    assert second.usage.actual_cost_usd is None and second.usage.cached_tokens is None
    assert second.usage.estimated_cost_usd == pytest.approx(0.00014)
    assert result.usage.actual_cost_usd == 0.0 and result.usage.estimated_cost_usd == pytest.approx(0.00014)


@pytest.mark.parametrize("defect", ["branch", "python"])
def test_defective_task_is_rejected_before_model_requests(defect, task, rollout_result, sandbox, config, monkeypatch):
    if defect == "branch":
        original = run._load_rollout_input

        def missing_branch():
            row = original()
            meta = json.loads(row["eval_meta"])
            meta["instance_id"] = "missing-task-branch"
            return {**row, "eval_meta": json.dumps(meta)}

        monkeypatch.setattr(run, "_load_rollout_input", missing_branch)
    else:
        venv = Path(sandbox.root) / ".venv"
        venv.mkdir()
    with (
        patch.object(run, "load_config", return_value=config),
        patch.object(agents, "OpenAI") as api,
        pytest.raises(run.TaskSetupError, match=r"branch .* is missing|Cannot import pytest"),
    ):
        run.main(sandbox=sandbox)
    api.assert_not_called()
    (trace,) = rollout_result.parent.glob("*.json")
    saved = json.loads(trace.read_text())
    assert saved["task_setup_failed"] and not saved["reward_published"]


@pytest.mark.parametrize("profile", ["training.yaml", "training_pilot.yaml"])
def test_hierarchical_profiles_use_tool_completion(profile, config, sandbox):
    settings = json.loads(build_agent_config(TRAINING_YAML.with_name(profile)))
    config = type(config).model_validate({**config.model_dump(), **settings})
    delegation = reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Implement"})
    delegation.prompt_token_ids, delegation.choices[0].token_ids = [1], [2]
    final = submit("Changed calc.py")
    final.prompt_token_ids, final.choices[0].token_ids = [1, 2, 3], [4]
    root = Client([delegation, final])
    worker = Client(
        [
            reply(tool="edit_file", arguments={"path": "calc.py", "old_str": "", "new_str": "x = 1"}),
            finish("Changed calc.py"),
        ]
    )
    result = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert result.orchestrator.status == "completed"
    assert result.orchestrator.submission.summary == "Changed calc.py"
    assert result.assignments[0].status == "completed"
    tools = {t["function"]["name"]: t["function"] for t in root.requests[0]["tools"]}
    assert set(tools) == {"assign_task", "submit"}
    assert set(tools["assign_task"]["parameters"]["properties"]) == {"profile", "prompt", "context_from"}
    assert set(tools["submit"]["parameters"]["properties"]) == {"summary"}
    worker_tools = {t["function"]["name"]: t["function"] for t in worker.requests[0]["tools"]}
    assert set(worker_tools["bash"]["parameters"]["properties"]) == {"command"}
    assert set(worker_tools["finish"]["parameters"]["properties"]) == {"summary"}
    for client, terminal in [(root, "submit"), (worker, "finish")]:
        prompt = client.requests[0]["messages"][0]["content"]
        assert terminal in prompt
        assert "Available turns" not in prompt


def test_hierarchical_handoff_last_turn_and_submission(config, sandbox):
    config.orchestrator.max_turns = 4
    config.orchestrator.preserve_token_history = True
    config.subagent.max_steps = 2
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "research", "prompt": "Locate", "context_from": [1]}),
            reply(tool="assign_task", arguments={"profile": "research", "prompt": "Locate"}),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Repair", "context_from": [1]}),
            submit("No local tests"),
        ]
    )
    prefix = [1]
    for i, response in enumerate(root.replies):
        response.prompt_token_ids = [*prefix, 10 + i]
        response.choices[0].token_ids = [20 + i]
        prefix = [*response.prompt_token_ids, 20 + i]
    worker = Client(
        [
            reply(tool="bash", arguments={"command": "printf evidence"}),
            reply(tool="finish", arguments={"summary": "Located bug"}),
            reply(
                calls=[
                    ("edit_file", {"path": "answer.py", "old_str": "", "new_str": "answer = 42"}),
                    ("bash", {"command": "test -s answer.py"}),
                ]
            ),
            reply(tool="finish", arguments={"summary": "Fixed"}),
        ]
    )
    swarm = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert swarm.orchestrator.submission.summary == "No local tests"
    assert swarm.orchestrator.tool_errors == {"invalid_arguments": 1}
    assert len(swarm.assignments) == 2
    assert all(a.status == "completed" for a in swarm.assignments)
    assert root.requests[-1]["extra_body"]["prompt_prefix_token_ids"] == prefix[:-2]
    assert len(root.requests[-1]["messages"]) == 1
    report = json.loads(root.requests[-1]["messages"][0]["content"])
    assert report["commands"][0]["exit_code"] == 0
    assert "answer = 42" not in str(report)
    handoff = json.loads(worker.requests[2]["messages"][1]["content"])["prior_results"]
    assert handoff[0]["summary"] == "Located bug"
    assert handoff[0]["commands"][0]["output"] == "evidence"
    assert swarm.assignments[0].observations[0].output == "evidence"
    for request in root.requests + worker.requests:
        assert "tool_choice" not in request
        for hint in ("Available turns", "turns remaining", "delegations_remaining", "budget is exhausted"):
            assert hint not in str(request)


def test_hierarchical_limit_preserves_patch_and_command_history(config, sandbox):
    config.orchestrator.max_turns = 1
    config.subagent.max_steps = 2
    root = Client([reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Implement"})])
    worker = Client(
        [
            reply(tool="bash", arguments={"command": "true"}),
            reply(tool="edit_file", arguments={"path": "calc.py", "old_str": "", "new_str": "x = 1"}),
        ]
    )
    swarm = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert swarm.orchestrator.status == swarm.assignments[0].status == "step_limit"
    assert swarm.orchestrator.submission is None
    assert "x = 1" in sandbox.capture_patch()
    assert json.loads(swarm.orchestrator.messages[-1]["content"])["commands"][0]["command"] == "true"


@pytest.mark.parametrize("profile", ["research", "verify"])
def test_read_only_worker_exception_restores_previous_fix(config, sandbox, profile):
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Implement"}),
            reply(tool="assign_task", arguments={"profile": profile, "prompt": "Check"}),
        ]
    )
    worker = Client(
        [
            reply(tool="edit_file", arguments={"path": "a.py", "old_str": "", "new_str": "x = 1"}),
            finish("Edited"),
            reply(tool="bash", arguments={"command": "echo bad > a.py && cat a.py"}),
            RuntimeError("worker interrupted"),
        ]
    )

    with pytest.raises(RuntimeError, match="worker interrupted"):
        Orchestrator(config, root, worker, sandbox).run("Issue")

    observation = worker.requests[-1]["messages"][-1]
    assert observation["role"] == "tool" and "bad" in observation["content"]
    assert (Path(sandbox.root) / "a.py").read_text() == "x = 1"


def test_hierarchical_selected_facts_and_read_only_rollback(config, sandbox):
    config.orchestrator.max_turns = 3
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": profile, "prompt": "Work", "context_from": ids})
            for profile, ids in [("fix", []), ("research", []), ("verify", [1, 2])]
        ]
    )
    worker = Client(
        [
            reply(tool="edit_file", arguments={"path": "a.py", "old_str": "", "new_str": "x = 1"}),
            reply(tool="finish", arguments={"summary": "Edited"}),
            reply(tool="bash", arguments={"command": "echo bad > a.py; exit 2"}),
            reply(tool="finish", arguments={"summary": "Checked"}),
            reply(tool="finish", arguments={"summary": "Done"}),
        ]
    )
    swarm = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert [a.status for a in swarm.assignments] == ["completed", "failed", "completed"]
    assert (Path(sandbox.root) / "a.py").read_text() == "x = 1"
    payload = json.loads(worker.requests[-1]["messages"][1]["content"])
    assert [r["id"] for r in payload["prior_results"]] == [1, 2]
    assert payload["prior_results"][1]["commands"][0]["exit_code"] == 2
    assert "prior_results" not in worker.requests[2]["messages"][1]["content"]


def test_hierarchical_finish_batch_is_atomic_and_empty_submit_is_rejected(config, sandbox):
    config.orchestrator.max_turns = 2
    config.subagent.max_steps = 2
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix"}),
            submit("No changes"),
        ]
    )
    worker = Client(
        [
            reply(calls=[("bash", {"command": "touch unintended"}), ("finish", {"summary": "Done"})]),
            reply(tool="finish", arguments={"summary": "Blocked"}),
        ]
    )
    swarm = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert not (Path(sandbox.root) / "unintended").exists()
    assert swarm.assignments[0].summary == "Blocked"
    assert swarm.assignments[0].tool_errors == {"multiple_calls": 1}
    assert swarm.orchestrator.submission is None
    assert swarm.orchestrator.tool_errors == {"empty_patch": 1}


def test_missing_gateway_tokens_stop_before_delegation(config, sandbox):
    config.orchestrator.preserve_token_history = True
    request = reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix"})
    worker = Client([])

    swarm = Orchestrator(config, Client([request]), worker, sandbox).run("Issue")

    assert swarm.orchestrator.infrastructure_error
    assert swarm.orchestrator.status == "failed"
    assert not worker.requests


def test_token_history_is_local_to_one_episode(config, sandbox):
    config.orchestrator.preserve_token_history = True
    config.orchestrator.max_turns = 1
    responses = [submit("First"), submit("Second")]
    for index, response in enumerate(responses):
        response.prompt_token_ids = [index]
        response.choices[0].token_ids = [10]
    client = Client(responses)
    agent = Orchestrator(config, client, Client([]), sandbox)

    agent.run("First issue")
    second = agent.run("Second issue")

    assert not second.orchestrator.infrastructure_error
    request = client.requests[1]
    assert "prompt_prefix_token_ids" not in request.get("extra_body", {})
    assert [m["role"] for m in request["messages"]] == ["system", "user"]
    assert request["messages"][1]["content"] == "Second issue"


def test_hierarchical_prefix_mismatch_stops_before_delegation(config, sandbox):
    config.orchestrator.preserve_token_history = True
    first = reply("I need a worker")
    first.prompt_token_ids = [1]
    first.choices[0].token_ids = [2]
    second = reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix"})
    second.prompt_token_ids = [1, 3, 4]
    second.choices[0].token_ids = [5]
    worker = Client([])
    swarm = Orchestrator(config, Client([first, second]), worker, sandbox).run("Issue")
    assert swarm.orchestrator.infrastructure_error
    assert "prefix" in swarm.orchestrator.error
    assert not worker.requests


def test_limit_handoff_keeps_search_ranges_and_failed_command(config, sandbox):
    (Path(sandbox.root) / "parser.py").write_text("private_value = 1\n" * 90)
    config.orchestrator.max_turns = 2
    config.subagent.max_steps = 2
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "research", "prompt": "Locate"}),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Repair", "context_from": [1]}),
        ]
    )
    worker = Client(
        [
            reply(
                calls=[
                    ("find_files", {"pattern": "parser.py"}),
                    ("search_code", {"query": "private_value"}),
                    ("read_file", {"path": "parser.py", "around_line": 75}),
                ]
            ),
            reply(
                calls=[
                    ("bash", {"command": "echo failed; exit 7"}),
                    ("bash", {"command": "echo unrelated"}),
                    ("bash", {"command": "test -s parser.py"}),
                    ("bash", {"command": "true"}),
                    ("bash", {"command": "pwd"}),
                ]
            ),
            finish("Blocked"),
        ]
    )
    swarm = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert swarm.assignments[0].status == "step_limit"
    facts = json.loads(worker.requests[2]["messages"][1]["content"])["prior_results"][0]
    assert "private_value" not in json.dumps(facts)
    assert "parser.py" in facts["files"] and "parser.py:1" in facts["files"]
    window = swarm.assignments[0].observations[2]
    assert swarm.assignments[0].observations[1].output.count("parser.py") == 1
    assert "75 | private_value" in window.output
    assert window.locations[0] in facts["files"]
    assert any(item["exit_code"] == 7 for item in facts["commands"])
    assert [item["command"] for item in facts["commands"]] == [
        "echo failed; exit 7",
        "test -s parser.py",
        "true",
        "pwd",
    ]


@pytest.mark.parametrize("case", ["no_check", "failure", "stale", "failed_edit", "passed"])
def test_submit_accepts_summary_and_preserves_command_evidence(config, sandbox, case):
    config.orchestrator.max_turns = 2
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Implement"}),
            submit("Done"),
        ]
    )
    calls = [("edit_file", {"path": "calc.py", "old_str": "", "new_str": "x = 1"})]
    if case == "failed_edit":
        calls.append(("edit_file", {"path": "calc.py", "old_str": "missing", "new_str": "x = 2"}))
    if case != "no_check":
        cmd = "exit 1" if case == "failure" else "grep -q 'x = 1' calc.py"
        calls.append(("bash", {"command": cmd}))
    if case == "stale":
        calls.append(("edit_file", {"path": "calc.py", "old_str": "1", "new_str": "2"}))
    worker = Client([reply(calls=calls), finish("Done")])
    result = Orchestrator(config, root, worker, sandbox).run("Issue")
    if case == "failed_edit":
        assert "old_str not found" in json.loads(root.requests[1]["messages"][-1]["content"])["edit_error"]
    assert result.orchestrator.submission.summary == "Done"
    assert not result.orchestrator.tool_errors
    commands = json.loads(root.requests[1]["messages"][-1]["content"])["commands"]
    if case == "no_check":
        assert commands == []
    else:
        assert len(commands) == 1
        assert "stale" not in commands[0]
        if case == "stale":
            assert "x = 2" in sandbox.capture_patch()
        assert commands[0]["exit_code"] == (1 if case == "failure" else 0)
    assert "calc.py" in sandbox.capture_patch()


def test_worker_stops_batch_when_workspace_disappears(config, tmp_path):
    sandbox = LocalTestSandbox(tmp_path / "missing")
    client = Client(
        [
            reply(
                calls=[
                    ("read_file", {}),
                    ("bash", {"command": "pwd"}),
                    ("find_files", {"pattern": "*.py"}),
                ]
            )
        ]
    )
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Inspect"), config.subagent)

    assert result.status == "failed" and result.infrastructure_error
    assert result.tool_errors == {"invalid_arguments": 1, "spawn_failed": 1}
    replies = [message for message in result.messages if message["role"] == "tool"]
    assert [message["tool_call_id"] for message in replies] == ["call-1", "call-2"]
    assert replies[1]["content"] == f"Workspace unavailable: {result.error}"
    assert [item.tool for item in result.observations] == ["read_file", "bash"]


def test_mixed_batch_reuses_space_without_repeating_actions(config, sandbox):
    (Path(sandbox.root) / "large.py").write_text("value = 1234567890\n" * 150)
    client = Client(
        [
            reply(
                calls=[
                    ("read_file", {"path": "large.py"}),
                    ("bash", {"command": "echo once >> count"}),
                    ("bash", {"command": "echo problem; exit 2"}),
                    ("find_files", {"pattern": "large.py"}),
                ]
            ),
            finish("Checked"),
        ]
    )
    agent = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = agent.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Inspect"), config.subagent)
    outputs = [m["content"] for m in result.messages if m["role"] == "tool"]
    assert 2400 < len(outputs[0]) <= 3000
    assert sum(map(len, outputs)) <= 4500
    assert "problem" in outputs[2] and "<returncode>2" in outputs[2]
    assert (Path(sandbox.root) / "count").read_text() == "once\n"


@pytest.mark.parametrize(("expected", "status"), [(1, "passed"), (2, "failed")])
def test_orchestrator_receives_verify_command_and_submits_summary(config, sandbox, expected, status):
    config.orchestrator.max_turns = 3
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Implement"}),
            reply(tool="assign_task", arguments={"profile": "verify", "prompt": "Check value", "context_from": [1]}),
            submit(f"Check {status}"),
        ]
    )
    worker = Client(
        [
            reply(tool="edit_file", arguments={"path": "calc.py", "old_str": "", "new_str": "x = 1"}),
            finish("Changed calc"),
            reply(
                tool="bash",
                arguments={"command": f"python3 -B -c 'from calc import x; assert x == {expected}'"},
            ),
            finish("Checked value"),
        ]
    )
    result = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert result.assignments[-1].observations[0].exit_code == (0 if expected == 1 else 1)
    assert result.orchestrator.submission.summary == f"Check {status}"
    assert json.loads(root.requests[2]["messages"][-1]["content"])["commands"][0]["exit_code"] == (
        0 if expected == 1 else 1
    )


def test_centered_read_preserves_wide_target_and_rejects_range(config, sandbox):
    (Path(sandbox.root) / "wide.py").write_text("x = 1\n" * 180 + "# target" + "a" * 800 + "\n")
    config.sandbox.obs_char_cap = 500
    client = Client(
        [
            reply(
                calls=[
                    ("read_file", {"path": "wide.py", "around_line": 181, "start_line": 1}),
                    ("read_file", {"path": "wide.py", "around_line": 181}),
                ]
            ),
            finish("Found"),
        ]
    )
    agent = SubAgent(AgentSpec(name="research_1", profile="research", system_prompt="Locate"), client, config, sandbox)
    result = agent.execute("Issue", TaskAssignment(agent_name="research_1", prompt="Inspect"), config.subagent)
    invalid, window = result.observations
    assert invalid.exit_code and "around_line alone" in invalid.output
    assert "181 | # target" in window.output and "truncated" in window.output
    assert len(window.output) <= 500 and window.locations == ["wide.py:181-181"]


def test_worker_search_returns_context_but_only_references_matches(config, sandbox):
    (Path(sandbox.root) / "parser.py").write_text("before\ntarget\nafter\n" + "target\n" * 40)
    client = Client(
        [
            reply(
                calls=[
                    ("search_code", {"query": "target", "context": 1}),
                    ("search_code", {"query": "target", "output_mode": "count"}),
                    ("search_code", {"query": "target", "output_mode": "files_with_matches"}),
                ]
            ),
            finish("Located"),
        ]
    )
    agent = SubAgent(AgentSpec(name="research_1", profile="research", system_prompt="Find"), client, config, sandbox)
    result = agent.execute("Issue", TaskAssignment(agent_name="research_1", prompt="Locate"), config.subagent)
    content, counts, files = result.observations
    assert "parser.py:1- before" in content.output and "2: target" in content.output
    assert "offset=30" in content.output
    assert content.locations[:2] == ["parser.py:2", "parser.py:4"]
    assert counts.output == "parser.py: 41" and files.output == "parser.py"
