import json
import shlex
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

from examples.swe_smith.hierarchical import run
from examples.swe_smith.hierarchical.agents import Orchestrator, SubAgent, _unparsed_call
from examples.swe_smith.hierarchical.config import AgentSettings, load_config
from examples.swe_smith.hierarchical.oracle import LinUCB, ModelRouter
from examples.swe_smith.hierarchical.sandbox import Evaluation
from examples.swe_smith.hierarchical.types import (
    AgentRunResult,
    AgentSpec,
    AssignmentResult,
    ModelSettings,
    TaskAssignment,
    TokenUsage,
    WorkspaceObservation,
)
from examples.swe_smith.preflight import validate_openrouter
from examples.swe_smith.train_smith_agent import build_agent_config, load_experiment_config
from tests.examples.conftest import LocalTestSandbox

TRAINING_YAML = Path(__file__).resolve().parents[2] / "examples/swe_smith/training.yaml"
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
            http_client=httpx.MockTransport(respond) if False else httpx.Client(transport=httpx.MockTransport(respond)),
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
            reply("Created module.py"),
            reply(tool="bash", arguments={"command": "cat module.py"}),
            reply("Verified shared"),
            reply("Fresh follow-up fix"),
        ]
    )
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Create file", "context": "FIRST"}),
            reply(tool="assign_task", arguments={"profile": "verify", "prompt": "Verify", "context": "SECOND"}),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Follow-up", "context": "THIRD"}),
            reply("Done"),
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
    assert handoff["last_command"] == {"command": command, "exit_code": 0, "output": "PRIVATE"}
    assert "shared" in result.assignments[1].messages[-2]["content"]
    assert {t["function"]["name"] for t in root.requests[0]["tools"]} == {"assign_task"}
    assert root.requests[0]["parallel_tool_calls"] is False
    assert "extra_body" not in root.requests[0]
    assert worker.requests[0]["parallel_tool_calls"] is True
    assert {t["function"]["name"] for t in worker.requests[0]["tools"]} == {
        "find_files",
        "search_code",
        "read_file",
        "edit_file",
        "bash",
    }
    assert {t["function"]["name"] for t in worker.requests[2]["tools"]} == {
        "find_files",
        "search_code",
        "read_file",
        "bash",
    }


def test_invalid_tools_and_arguments_are_feedback_not_execution(config, sandbox):
    client = Client(
        [
            reply(tool="bash", arguments={"command": "touch unexpected"}),
            reply(tool="create_subagent", arguments={"name": "fix"}),
            reply(tool="assign_task", arguments={"profile": "unknown", "prompt": "Fix"}),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": ""}),
            reply("Cannot delegate"),
            reply("Cannot delegate"),
        ]
    )
    result = Orchestrator(config, client, Client([]), sandbox).run("Issue")
    assert not (Path(sandbox.root) / "unexpected").exists()
    assert result.assignments == []
    assert "Only assign_task is available" in client.requests[1]["messages"][-1]["content"]
    assert "Only assign_task is available" in client.requests[2]["messages"][-1]["content"]
    assert "Invalid assign_task arguments" in client.requests[3]["messages"][-1]["content"]
    assert "Invalid assign_task arguments" in client.requests[4]["messages"][-1]["content"]
    assert result.orchestrator.tool_errors == {"unknown_tool": 2, "invalid_arguments": 2}


def test_orchestrator_recovers_from_tool_call_returned_as_text(config, sandbox):
    root = Client(
        [
            reply('<think>Delegate</think>\n<tool_call>\n{"name": "assign_task",'),
            reply(tool="assign_task", arguments={"profile": "research", "prompt": "Inspect"}),
            reply("Done"),
        ]
    )
    worker = Client([reply("Inspected")])

    result = Orchestrator(config, root, worker, sandbox).run("Issue")

    assert len(root.requests) == 3
    assert "tool call in plain text" in root.requests[1]["messages"][-1]["content"]
    assert len(result.assignments) == 1
    assert len(worker.requests) == 1
    assert result.orchestrator.status == "completed"
    assert result.orchestrator.tool_errors == {"unrecognized_call": 1}


def test_orchestrator_preserves_tokens_after_successful_and_rejected_calls(config, sandbox):
    config.orchestrator.preserve_token_history = True
    accepted = reply(tool="assign_task", arguments={"profile": "research", "prompt": "Inspect"})
    rejected = reply(tool="assign_task", arguments={"profile": "fix"})
    final = reply("Done")
    for response, prompt, completion in (
        (accepted, [1], [271, 2665]),
        (rejected, [1, 271, 2665, 2], [13, 87020, 5495, 15115]),
        (final, [1, 271, 2665, 2, 13, 87020, 5495, 15115, 3], [9]),
    ):
        response.prompt_token_ids = prompt
        response.choices[0].token_ids = completion
    root = Client([accepted, rejected, final])
    worker = Client([reply("Inspected")])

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
    client = Client([invalid, reply("Done")])
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)

    assert len(client.requests) == result.steps_taken == 2
    assert "nonempty final report" in client.requests[1]["messages"][-1]["content"]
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
    client = Client([reply(tool="bash", arguments={"command": "touch unexpected"}, finish="length")])
    if actor == "orchestrator":
        result = Orchestrator(config, client, Client([]), sandbox).run("Issue").orchestrator
    else:
        config.subagent.max_steps = 2
        worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
        result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)
    assert result.status == "failed"
    assert result.usage.total_tokens == 120
    assert not (Path(sandbox.root) / "unexpected").exists()


@pytest.mark.parametrize("second_cutoff", [False, True])
def test_worker_recovers_from_one_length_cutoff(config, sandbox, second_cutoff):
    cutoff = reply(tool="bash", arguments={"command": "touch unexpected"}, finish="length")
    recovery = reply(tool="bash", arguments={"command": "touch recovered"})
    client = Client([cutoff, cutoff] if second_cutoff else [cutoff, recovery, reply("Done")])
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    config.subagent.max_steps = 4

    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)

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


def test_gateway_pause_waits_without_consuming_a_step(config, sandbox):
    config.agent_mode = "single"
    request = httpx.Request("POST", "https://gateway.invalid")
    paused = RateLimitError(
        "rate limited",
        response=httpx.Response(429, headers={"X-Agl-Paused": "true", "Retry-After": "2"}, request=request),
        body=None,
    )
    client = Client([paused, reply("Done", reasoning_content="provider reasoning")])
    with patch("examples.swe_smith.hierarchical.agents.time.sleep") as sleep:
        result = Orchestrator(config, client, Client([]), sandbox).run("Issue").orchestrator
    sleep.assert_called_once_with(2.0)
    assert result.steps_taken == 1
    assert result.usage.total_tokens == 120
    assert result.messages[-1]["reasoning_content"] == "provider reasoning"

    unpaused_429 = RateLimitError("upstream 429", response=httpx.Response(429, request=request), body=None)
    failed = Orchestrator(config, Client([unpaused_429]), Client([]), sandbox).run("Issue").orchestrator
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
        reply("Fixed calc.py" if fixes_bug else "Found subtraction in calc.py; no fix requested"),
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
            reply("Fixed"),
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
        patch.object(run, "OpenAI", side_effect=make_client),
        patch.object(ModelRouter, "select", autospec=True, wraps=ModelRouter.select) as choose,
        patch.object(run, "post_event", side_effect=publish) as send,
    ):
        run.main(sandbox=sandbox)
    if router_enabled:
        assert choose.call_count == 1
        assert choose.call_args.args[1] == "Fix addition"
    saved_text = rollout_result.read_text()
    saved = json.loads(saved_text)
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
    assert send.call_args_list[1].args[1]["value"] == pytest.approx(expected_reward)
    if router_enabled:
        decision = saved["oracle"]["decisions"][0]
        worker_requests = [json.loads(r.content) for r in requests if r.url.host == "workers.invalid"]
        assert {r["model"] for r in worker_requests} == {decision["model"]}
        expected_score = (score if judge_valid else None) if semantic else int(fixes_bug)
        assert decision["score"] == expected_score
        assert decision["cost"] == pytest.approx(0.001)
        assert decision["tokens"] == 240
        if expected_score is None:
            assert decision["reward"] is None
            assert saved["assignments"][0]["judgment"]["error"]
        else:
            quality = expected_score if fixes_bug else 0.25 * expected_score
            weight = config.oracle.cost_weight
            resource_penalty = (0.001 / 0.004 + 240 / 25_240) / 2
            assert decision["reward"] == pytest.approx((1 - weight) * quality - weight * resource_penalty)
        assert decision["learned"] == learned
        assert not LinUCB.load(config.oracle.checkpoint).reservations
        assert checkpoint_updates(config.oracle.checkpoint) == int(learned)
    else:
        assert "oracle" not in saved


def test_episode_does_not_publish_reward_when_patch_capture_fails(sandbox, config, rollout_result):
    replies = {
        "gateway.invalid": [
            reply(tool="assign_task", arguments={"profile": "research", "prompt": "Inspect"}),
            reply("Done"),
        ],
        "workers.invalid": [reply("No edits needed")],
    }
    with (
        patch.object(run, "load_config", return_value=config),
        patch.object(run, "OpenAI", side_effect=scripted_openai(replies)),
        patch.object(sandbox, "capture_patch", side_effect=RuntimeError("git index corrupted")),
        patch.object(run, "post_event") as send,
        pytest.raises(RuntimeError, match="git index corrupted"),
    ):
        run.main(sandbox=sandbox)

    saved = json.loads(rollout_result.read_text())
    assert saved["patch"] is None
    assert "git index corrupted" in saved["patch_error"]
    assert saved["reward_computed"] is False
    assert saved["reward_published"] is False
    send.assert_not_called()


def test_main_resolves_default_checkpoint_under_run_dir_without_mutating_config(
    sandbox, config, tmp_path, rollout_result
):
    config.oracle.models = ["test/small", "test/large"]
    config.oracle.checkpoint = None
    config.oracle.feedback = "episode"
    replies = {
        "gateway.invalid": [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix addition"}),
            reply("Fixed"),
        ],
        "workers.invalid": [
            reply(tool="bash", arguments={"command": "sed -i.bak 's/a - b/a + b/' calc.py && rm calc.py.bak"}),
            reply("Fixed calc.py"),
        ],
    }
    with (
        patch.object(run, "load_config", return_value=config),
        patch.object(run, "OpenAI", side_effect=scripted_openai(replies)),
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
        patch.object(run, "OpenAI") as openai,
        patch.object(run, "post_event", return_value=True) as send,
    ):
        openai.return_value.__enter__.return_value = client
        run.main(sandbox=sandbox)

    fetch.assert_called_once()
    assert fetch.call_args.args == (rollout_url,)
    assert fetch.call_args.kwargs["headers"]["Authorization"] == f"Bearer {config.orchestrator_api_key}"
    openai.assert_called_once()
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
    assert saved["assignments"] == []
    assert "oracle" not in saved
    assert "+    return a + b" in saved["patch"]
    assert [call.args[0] for call in send.call_args_list] == ["agent_output", "reward", "episode_metrics"]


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
            reply("Fixed"),
        ],
        "workers.invalid": [
            reply(tool="bash", arguments={"command": "sed -i.bak 's/a - b/a + b/' calc.py && rm calc.py.bak"}),
            reply("Fixed calc.py"),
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
        patch.object(run, "OpenAI", side_effect=scripted_openai(replies)),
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
    context = "TypeError in helper.py"
    root = Client(
        [
            reply(tool="unknown_tool"),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Find bug", "context": "First"}),
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix bug", "context": context}),
            reply("Done"),
        ]
    )
    worker = Client(
        [
            reply(tool="bash", arguments={"command": "touch calc.py"}),
            reply(finish="content_filter"),
            reply("Fixed"),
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
            "assignment_progress": 1 / 99,
            "is_repeat_profile": 0,
            "prev_failed_or_limit": 0,
            "has_workspace_changes": 0,
            "workspace_file_count": 0,
            "issue_length": 1,
            "assignment_prompt_length": len("Find bug") / 1024,
            "context_length": len("First") / 2000,
            "has_error_marker": 0,
            "mentions_multiple_python_files": 0,
            "bias": 1,
        }
    )
    assert second == pytest.approx(
        first
        | {
            "turn_progress": 3 / 100,
            "assignment_progress": 2 / 99,
            "is_repeat_profile": 1,
            "prev_failed_or_limit": 1,
            "has_workspace_changes": 1,
            "workspace_file_count": 1 / 8,
            "assignment_prompt_length": len("Fix bug") / 1024,
            "context_length": len(context) / 2000,
            "has_error_marker": 1,
            "mentions_multiple_python_files": 1,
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
    selector.pulls[:] = config.oracle.warmup_assignments
    selector.save(config.oracle.checkpoint)

    config.oracle.learn = learn
    config.oracle.alpha_ucb = alpha
    router = ModelRouter(config)
    try:
        assert route_initial_fix(router, config.subagent).model == expected
        assert router.selector.state()["alpha_ucb"] == alpha
    finally:
        router.release()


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
    worker_client = Client([reply(tool="bash", arguments={"command": "true"}), reply("Done")], base_url)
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


@pytest.mark.parametrize("config_name", ["training.yaml", "training_pilot.yaml"])
def test_openrouter_preflight_sends_runtime_parameters(monkeypatch, config_name):
    settings = AgentSettings.model_validate_json(build_agent_config(TRAINING_YAML.with_name(config_name)))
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

    assert not settings.oracle.models and not settings.oracle.learn
    (request,) = requests
    assert request["model"] == settings.subagent.model == "deepseek/deepseek-v4.1-flash-1017"
    assert request["max_tokens"] == 8192
    assert request["temperature"] == settings.subagent.temperature
    assert request["reasoning"] == {"effort": "low"}
    assert request["provider"] == {**OPENROUTER_PROVIDER, "max_price": {"completion": 0.40}}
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
    worker_client = Client([reply(tool="bash", arguments={"command": command}), reply("I claim the test passed")])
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


def test_research_judge_sees_source_and_failed_reproduction(task, config, sandbox):
    sandbox.setup(task["instance_id"], task["FAIL_TO_PASS"])
    command = f"{shlex.quote(sandbox.python)} -c 'from calc import add; assert add(2, 3) == 5'"
    worker_client = Client(
        [
            reply(tool="read_file", arguments={"path": "calc.py"}),
            reply(tool="bash", arguments={"command": command}),
            reply("calc.py:2 subtracts."),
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
            reply("Done"),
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
            reply("Done"),
        ]
    )
    worker = Client(
        [
            reply(
                tool="edit_file",
                arguments={"path": "calc.py", "old_str": "return a - b", "new_str": "return a * b"},
            ),
            reply(tool="bash", arguments={"command": grep}),
            reply("First change"),
            reply(
                tool="edit_file",
                arguments={"path": "calc.py", "old_str": "return a * b", "new_str": "return a + b"},
            ),
            reply(tool="bash", arguments={"command": "printf previous > previous.py"}),
            reply("Corrected"),
            reply(tool="bash", arguments={"command": "rm calc.py && rm previous.py && printf note > notes.txt"}),
            reply("Wrote note"),
            reply(tool="read_file", arguments={"path": "calc.py", "start_line": 1, "end_line": 10}),
            reply("Verified"),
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
    assert "calc.py" in first_root_tool_reply["step_diff_stat"]
    assert "return a * b" in first_root_tool_reply["diff_excerpt"]
    assert first_root_tool_reply["last_command"] == {"command": grep, "exit_code": 0, "output": "1:def add(a, b):\n"}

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
            reply("Fixed calc.py and verified in one mixed batch"),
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
    config.subagent.max_steps = {"fix": 11, "research": 7, "verify": 7}
    assert config.subagent.max_steps_for("fix") == 11
    assert config.subagent.max_steps_for("research") == 7
    assert config.subagent.max_steps_for("verify") == 7

    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix"}),
            reply("Done"),
            reply("Done"),
        ]
    )
    swarm = Orchestrator(config, root, Client([]), sandbox).run("Issue")
    assert swarm.orchestrator.tool_errors == {"invalid_arguments": 1}
    tool_reply = next(m["content"] for m in swarm.orchestrator.messages if m["role"] == "tool")
    assert "prompt:" in tool_reply and "Field required" in tool_reply


def test_readonly_profiles_reject_edit_file_and_orchestrator_rejects_parallel_assign_task(config, sandbox):
    workdir = Path(sandbox.root)
    (workdir / "calc.py").write_text("x = 1\n")
    for profile in ("research", "verify"):
        client = Client(
            [
                reply(tool="edit_file", arguments={"path": "calc.py", "old_str": "x = 1", "new_str": "x = 2"}),
                reply("Checked"),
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
            reply("Done"),
            reply("Done"),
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
            reply("Done"),
        ]
    )
    worker = Client(
        [
            reply(
                tool="edit_file", arguments={"path": "calc.py", "old_str": "return a - b", "new_str": "return a * b"}
            ),
            reply("Edited 1"),
            reply("Read only"),
            reply(
                tool="edit_file", arguments={"path": "calc.py", "old_str": "return a * b", "new_str": "return a + b"}
            ),
            reply("Edited 3"),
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
    from examples.swe_smith.train_smith_agent import build_config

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
    root = Client(
        [
            reply(tool="assign_task", arguments={"profile": "fix", "prompt": "   \n", "context": "Final summary"}),
            reply("Done"),
            reply("Done"),
        ]
    )
    worker = Client([])
    result = Orchestrator(config, root, worker, sandbox).run("Issue")

    assert result.assignments == []
    assert result.orchestrator.tool_errors == {"invalid_arguments": 1}
    assert "non-empty task instruction" in root.requests[1]["messages"][-1]["content"]
    assert worker.requests == []


def test_training_config_settings(tmp_path):
    pytest.importorskip("verl")

    from examples.swe_smith.train_smith_agent import DEFAULT_CONFIG, build_config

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
    from examples.swe_smith.train_smith_agent import build_config, prepare_ray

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
    assert root.requests[2]["messages"][-1]["content"] == "Delegate one concrete task before reporting."
    assert result.orchestrator.tool_errors == {"invalid_arguments": 1}
    assert result.orchestrator.error == "Final report before any delegation"
    assert not worker.requests


def test_budget_reserves_report_without_extra_request(config, sandbox):
    config.subagent.max_steps = 2
    client = Client([reply(tool="bash", arguments={"command": "printf evidence"}), reply("Found evidence; no fix yet")])
    worker = SubAgent(
        AgentSpec(name="research_1", profile="research", system_prompt="Research"), client, config, sandbox
    )
    result = worker.execute("Issue", TaskAssignment(agent_name="research_1", prompt="Find bug"), config.subagent)
    assert result.status == "completed"
    assert result.summary == "Found evidence; no fix yet"
    assert result.steps_taken == 2
    assert "Available turns including the final report: 2." in client.requests[0]["messages"][0]["content"]
    assert client.requests[-1]["tool_choice"] == "none"
    assert "evidence" in json.dumps(client.requests[-1]["messages"])


def test_orchestrator_reserves_report_and_keeps_token_prefix(config, sandbox):
    config.orchestrator.max_turns = 2
    config.orchestrator.preserve_token_history = True
    delegation = reply(tool="assign_task", arguments={"profile": "fix", "prompt": "Fix"})
    delegation.prompt_token_ids = [1, 2]
    delegation.choices[0].token_ids = [3, 4]
    final = reply("Finished")
    final.prompt_token_ids = [1, 2, 3, 4, 5]
    final.choices[0].token_ids = [6]
    root = Client([delegation, final])
    failed_check = "bash -c 'printf FAILED; exit 7' | tail -n 1"
    worker = Client(
        [
            reply(tool="bash", arguments={"command": failed_check}),
            reply(tool="bash", arguments={"command": "printf inspected"}),
            reply("Inspection complete"),
        ]
    )

    result = Orchestrator(config, root, worker, sandbox).run("Issue")
    assert len(result.assignments) == 1
    assert result.orchestrator.status == "completed"
    assert "Available turns including the final report: 2." in root.requests[0]["messages"][0]["content"]
    request = root.requests[-1]
    assert request["tool_choice"] == "none"
    assert request["extra_body"]["prompt_prefix_token_ids"] == [1, 2, 3, 4]
    observation, reminder = request["messages"]
    handoff = json.loads(observation["content"])
    assert handoff["delegations_remaining"] == 0
    assert handoff["last_command"] == {"command": "printf inspected", "exit_code": 0, "output": "inspected"}
    assert handoff["earlier_failed_command"] == {"command": failed_check, "exit_code": 7, "output": "FAILED"}
    assert "final report" in reminder["content"]


def test_budget_reserves_report_empty_summary_fails(config, sandbox):
    config.subagent.max_steps = 2
    client = Client([reply(tool="bash", arguments={"command": "printf evidence"}), reply("")])
    worker = SubAgent(
        AgentSpec(name="research_1", profile="research", system_prompt="Research"), client, config, sandbox
    )
    result = worker.execute("Issue", TaskAssignment(agent_name="research_1", prompt="Find bug"), config.subagent)
    assert result.status == "failed"
    assert result.error == "Empty worker response"
    assert result.steps_taken == 2


def test_final_report_does_not_execute_a_returned_tool_call(config, sandbox):
    config.subagent.max_steps = 2
    client = Client(
        [
            reply(tool="bash", arguments={"command": "printf first"}),
            reply(tool="bash", arguments={"command": "touch unexpected"}),
        ]
    )
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)
    assert result.status == "failed"
    assert result.tool_errors == {"unexpected_call": 1}
    assert "Tool call returned during final report" in result.summary
    assert not (Path(sandbox.root) / "unexpected").exists()


@pytest.mark.parametrize("overflows", [False, True])
def test_policy_receives_full_report_unless_new_result_exceeds_window(config, sandbox, overflows):
    config.orchestrator.preserve_token_history = True
    config.orchestrator.trajectory_max_response_length = 24576
    config.orchestrator.trajectory_max_total_length = 32768
    config.orchestrator.max_turns = 3
    workers_report = (
        "Findings: found calc.py with the reported behavior. "
        + "details " * (800 if overflows else 1)
        + "\nChanges: none\nChecks: claim passed\nRemaining: reproduce before fixing."
    )
    call = reply(tool="assign_task", arguments={"profile": "research", "prompt": "Reproduce"})
    call.prompt_token_ids, call.choices[0].token_ids = [1, 2], [3, 4]
    final = reply("The check failed.")
    final.prompt_token_ids, final.choices[0].token_ids = [1, 2, 3, 4, 5], [6]
    request = httpx.Request("POST", "http://gateway.invalid")
    limit = UnprocessableEntityError(
        "Context limit",
        response=httpx.Response(422, request=request),
        body={"detail": {"code": "continuation_context_limit"}},
    )
    root = Client([call, *([limit] if overflows else []), final])
    worker = Client([reply(tool="bash", arguments={"command": "printf failed; exit 7"}), reply(workers_report)])

    swarm = Orchestrator(config, root, worker, sandbox).run("Issue")

    assert swarm.orchestrator.status == "completed"
    assert swarm.orchestrator.steps_taken == 2
    assert len(root.requests) == (3 if overflows else 2)
    reply_sent = json.loads(root.requests[1]["messages"][0]["content"])
    assert reply_sent["summary"] == workers_report
    assert reply_sent["last_command"] == {"command": "printf failed; exit 7", "exit_code": 7, "output": "failed"}
    assert swarm.assignments[0].summary == workers_report
    if overflows:
        original, compact = root.requests[1:]
        assert original["extra_body"] == compact["extra_body"]
        assert compact["extra_body"]["prompt_prefix_token_ids"] == [1, 2, 3, 4]
        assert compact["extra_body"]["continuation_token_limit"] == 24578
        output = json.loads(compact["messages"][0]["content"])
        assert output["report_truncated"] and len(output["summary"]) <= 1200
        assert "Remaining: reproduce before fixing." in output["summary"]
        assert output["last_command"] == reply_sent["last_command"]


def test_worker_usage_separates_missing_cost_estimates_and_explicit_zero(config, sandbox):
    config.openrouter_prices[config.subagent.model] = (1.0, 2.0)
    action = reply(tool="bash", arguments={"command": "printf evidence"})
    payload = action.model_dump()
    payload["provider"] = "Test upstream"
    payload["usage"].update(cost=0.0, prompt_tokens_details={"cached_tokens": 0})
    action = ChatCompletion.model_validate(payload)
    client = Client([action, reply("Findings: evidence")])
    worker = SubAgent(AgentSpec(name="fix_1", profile="fix", system_prompt="Fix"), client, config, sandbox)
    result = worker.execute("Issue", TaskAssignment(agent_name="fix_1", prompt="Fix"), config.subagent)
    first, second = result.model_calls
    assert first.provider == "Test upstream" and first.finish_reason == "tool_calls"
    assert first.usage.actual_cost_usd == 0.0 and first.usage.cached_tokens == 0
    assert first.usage.estimated_cost_usd is None
    assert second.provider is None and second.finish_reason == "stop"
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
        patch.object(run, "OpenAI") as api,
        pytest.raises(run.TaskSetupError, match=r"branch .* is missing|Cannot import pytest"),
    ):
        run.main(sandbox=sandbox)
    api.assert_not_called()
    (trace,) = rollout_result.parent.glob("*.json")
    saved = json.loads(trace.read_text())
    assert saved["task_setup_failed"] and not saved["reward_published"]
