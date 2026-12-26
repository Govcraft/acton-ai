"""The adapter, against a container that only writes down what it is asked.

What acton-ai itself writes is covered by the Rust suite. The trajectory at
the end of this file is one a real `run-job --trajectory` produced, so the
check that Harbor accepts the format runs against Harbor's own models.
"""

import json
import subprocess
import tomllib
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
from harbor.agents.installed.base import (
    ApiRateLimitError,
    NonZeroAgentExitCodeError,
    UnknownApiError,
)
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory

from acton_ai_harbor import ActonAI

FIXTURES = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def model_sizes(monkeypatch):
    """Stands in for LiteLLM's table, which it fetches and which changes."""
    sizes = {"anthropic/claude-opus-5-6": 200_000, "openai/gpt-4o-mini": 100_000}

    def get_model_info(model):
        if model == "openai/listed-without-a-size":
            return {"max_input_tokens": None}
        if model not in sizes:
            raise Exception("This model isn't mapped yet.")
        replies = {"openai/gpt-4o-mini": 16_384}
        return {
            "max_input_tokens": sizes[model],
            "max_output_tokens": replies.get(model, 64_000),
        }

    monkeypatch.setattr("litellm.get_model_info", get_model_info)


class Container:
    """Stands in for Harbor's environment."""

    default_user = None

    def __init__(self):
        self.commands: list[SimpleNamespace] = []
        self.uploads: dict[str, str | bytes] = {}

    async def exec(self, command, cwd=None, env=None, timeout_sec=None, user=None):
        self.commands.append(SimpleNamespace(command=command, env=env or {}, user=user))
        return SimpleNamespace(return_code=0, stdout="acton-ai 0.43.0\n", stderr="")

    async def upload_file(self, source_path, target_path):
        self.uploads[target_path] = Path(source_path).read_bytes()


def agent(tmp_path, model="anthropic/claude-opus-5-6", **options) -> ActonAI:
    return ActonAI(logs_dir=tmp_path, model_name=model, **options)


def test_the_config_names_the_key_and_never_holds_it(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    config = agent(tmp_path).render_config()

    parsed = tomllib.loads(config)
    assert parsed["providers"]["harbor"] == {
        "type": "anthropic",
        "model": "claude-opus-5-6",
        "api_key_env": "ANTHROPIC_API_KEY",
        "max_tokens": 32_000,
        "timeout_secs": 1800,
        "context_window_tokens": 200_000,
    }
    assert parsed["sandbox"] == {"enabled": False}
    assert parsed["jobs"]["harbor"]["message_template"] == "{{input}}"
    assert parsed["jobs"]["harbor"]["max_tool_rounds"] == 1000
    assert "sk-secret" not in config


def test_any_openai_compatible_endpoint_works_with_a_base_url(tmp_path):
    config = agent(
        tmp_path,
        model="together/some/model",
        api_base="https://example.test/v1",
        api_key_env="TOGETHER_API_KEY",
    ).render_config()

    assert tomllib.loads(config)["providers"]["harbor"] == {
        "type": "openai-compatible",
        "model": "some/model",
        "api_key_env": "TOGETHER_API_KEY",
        "base_url": "https://example.test/v1",
        "max_tokens": 32_000,
        "timeout_secs": 1800,
    }


def test_an_unknown_provider_says_how_to_reach_it(tmp_path):
    with pytest.raises(ValueError, match="api_base"):
        agent(tmp_path, model="together/some-model").render_config()


def test_a_system_prompt_with_quotes_and_newlines_survives(tmp_path):
    prompt = 'Say "done".\nThen stop. C:\\path'
    config = agent(tmp_path, system_prompt=prompt).render_config()
    assert tomllib.loads(config)["jobs"]["harbor"]["system_prompt"] == prompt


@pytest.mark.parametrize(
    "prompt",
    [
        "Ship it \U0001f680 and say \u2705 when done.",
        "A stray control \x7f and \x01 character, a tab\t and a \\ backslash.",
        "CJK \u65e5\u672c\u8a9e and an astral letter \U00010348.",
    ],
)
def test_a_system_prompt_with_any_character_survives(tmp_path, prompt):
    config = agent(tmp_path, system_prompt=prompt).render_config()
    assert tomllib.loads(config)["jobs"]["harbor"]["system_prompt"] == prompt


def test_prices_reach_the_config_so_the_run_has_a_cost(tmp_path):
    config = agent(
        tmp_path, input_price="4", output_price=20.0, cache_read_price="0.2"
    ).render_config()

    assert tomllib.loads(config)["providers"]["harbor"]["pricing"] == {
        "input_per_mtok": 4.0,
        "output_per_mtok": 20.0,
        "cache_read_per_mtok": 0.2,
    }
    # Without prices there is no table, and so no cost: never a made-up one.
    assert "pricing" not in tomllib.loads(agent(tmp_path).render_config())["providers"]["harbor"]


@pytest.mark.parametrize(
    "prices",
    [
        {"input_price": "4"},
        {"output_price": "20"},
        {"cache_read_price": "0.2"},
        {"input_price": "cheap", "output_price": "20"},
        {"input_price": "-1", "output_price": "20"},
        {"input_price": "nan", "output_price": "20"},
    ],
)
def test_half_a_price_or_a_wrong_one_is_refused(tmp_path, prices):
    with pytest.raises(ValueError, match="price"):
        agent(tmp_path, **prices)


def test_a_cost_in_the_trajectory_reaches_harbor(tmp_path):
    trajectory = json.loads((FIXTURES / "trajectory.json").read_text(encoding="utf-8"))
    trajectory["final_metrics"]["total_cost_usd"] = 0.0125
    (tmp_path / "trajectory.json").write_text(json.dumps(trajectory), encoding="utf-8")

    context = AgentContext()
    agent(tmp_path).populate_context_post_run(context)
    assert context.cost_usd == 0.0125


def fake_acton_ai(directory: Path, body: str) -> Path:
    """A program that stands where acton-ai would in the container."""
    program = directory / "acton-ai"
    program.write_text(f"#!/bin/sh\n{body}\n", encoding="utf-8")
    program.chmod(0o755)
    return program


def in_a_shell(command: str, shell: str, env: dict[str, str] | None = None):
    """Runs a command the way Harbor's environments do."""
    harbor_prefix = "(set -o pipefail) 2>/dev/null && set -o pipefail; "
    return subprocess.run(
        [shell, "-c", harbor_prefix + command],
        capture_output=True,
        text=True,
        env={"PATH": "/usr/bin:/bin", **(env or {})},
        timeout=30,
        check=False,
    )


@pytest.mark.parametrize("shell", ["sh", "bash"])
@pytest.mark.parametrize("status", [0, 1, 5, 6])
async def test_the_run_ends_with_the_status_acton_ai_ended_with(
    tmp_path, monkeypatch, shell, status
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    logs = tmp_path / "logs"
    logs.mkdir()
    program = fake_acton_ai(
        tmp_path, f'cat > "{logs}/stdin.txt"; echo answer; echo trouble >&2; exit {status}'
    )
    monkeypatch.setattr(ActonAI, "BINARY", str(program))
    monkeypatch.setattr(ActonAI, "INSTRUCTION", str(tmp_path / "instruction.txt"))
    container = Container()
    await agent(tmp_path).run("the task", container, AgentContext())
    # What Harbor uploaded is put where the command reads it.
    (tmp_path / "instruction.txt").write_bytes(container.uploads[ActonAI.INSTRUCTION])
    command = container.commands[-1].command.replace("/logs/agent", str(logs))

    ran = in_a_shell(command, shell)

    assert ran.returncode == status, ran
    # Harbor still gets everything the run printed, and so does the log.
    assert "answer" in ran.stdout and "trouble" in ran.stdout
    assert "trouble" in (logs / "acton-ai.txt").read_text(encoding="utf-8")
    assert (logs / "stdin.txt").read_text(encoding="utf-8") == "the task"


def test_a_provider_failure_is_one_harbor_tries_again(tmp_path):
    adapter = agent(tmp_path)

    def failed(code: int, stderr: str):
        result = SimpleNamespace(return_code=code, stdout="", stderr=stderr)
        return adapter._classify_exec_error("acton-ai run-job harbor", result)

    # By its exit code, whatever the provider's words were.
    assert type(failed(5, "the gateway said no")) is UnknownApiError
    # Harbor's own reading of the output still wins where it has one.
    assert type(failed(5, "429: rate limit reached")) is ApiRateLimitError
    # Any other failure is the agent's, and is scored.
    assert type(failed(6, "stopped after 100 tool rounds")) is NonZeroAgentExitCodeError
    assert type(failed(1, "something else")) is NonZeroAgentExitCodeError


@pytest.mark.parametrize("shell", ["sh", "bash"])
def test_a_binary_that_cannot_start_says_why(tmp_path, monkeypatch, shell):
    loader = "/lib/x86_64-linux-gnu/libc.so.6: version GLIBC_2.39 not found"
    program = fake_acton_ai(tmp_path, f"echo 'acton-ai: {loader}' >&2; exit 1")
    monkeypatch.setattr(ActonAI, "BINARY", str(program))

    ran = in_a_shell(agent(tmp_path)._probe_command(), shell)

    assert ran.returncode == 1
    assert "does not start in this image" in ran.stderr
    assert "GLIBC_2.39" in ran.stderr, "the loader's own words are shown"
    assert "binary_path" in ran.stderr
    assert "cannot write a trajectory" not in ran.stderr, "an old release is not blamed"


@pytest.mark.parametrize("shell", ["sh", "bash"])
def test_an_old_release_is_told_apart_from_one_that_cannot_start(tmp_path, monkeypatch, shell):
    old = fake_acton_ai(
        tmp_path, 'case "$1" in --version) echo "acton-ai 0.42.0";; *) echo "--record";; esac'
    )
    monkeypatch.setattr(ActonAI, "BINARY", str(old))
    ran = in_a_shell(agent(tmp_path)._probe_command(), shell)
    assert ran.returncode == 1
    assert "acton-ai 0.42.0 cannot write a trajectory" in ran.stderr

    new = fake_acton_ai(
        tmp_path,
        'case "$1" in --version) echo "acton-ai 0.43.0";; *) echo "--trajectory";; esac',
    )
    monkeypatch.setattr(ActonAI, "BINARY", str(new))
    assert in_a_shell(agent(tmp_path)._probe_command(), shell).returncode == 0


async def test_a_release_is_downloaded_for_the_machine_it_runs_on(tmp_path):
    container = Container()
    await agent(tmp_path, version="0.43.0").install(container)

    download = next(c for c in container.commands if "curl" in c.command and "tar" in c.command)
    assert download.user == "root"
    assert "version=0.43.0" in download.command
    assert "releases/download/v${version}/${name}.tar.gz" in download.command
    assert "unknown-linux-musl" in download.command, "the build that starts in any image"
    # And the install is checked for the flag the trajectory depends on.
    assert "--trajectory" in container.commands[-1].command


@pytest.mark.parametrize("shell", ["sh", "bash"])
def test_a_release_without_a_static_build_says_so(tmp_path, monkeypatch, shell):
    monkeypatch.setattr("acton_ai_harbor.agent.RELEASES", f"file://{tmp_path}/none")

    ran = in_a_shell(agent(tmp_path, version="0.42.0")._download_command(), shell)

    assert ran.returncode == 1
    assert "could not download acton-ai-0.42.0-" in ran.stderr
    assert "binary_path" in ran.stderr


async def test_a_local_build_is_uploaded_instead_of_downloaded(tmp_path):
    binary = tmp_path / "acton-ai"
    binary.write_bytes(b"\x7fELF")
    container = Container()
    await agent(tmp_path, binary_path=binary).install(container)

    assert b"\x7fELF" in container.uploads.values()
    assert not any("curl" in c.command for c in container.commands)
    assert any("install -m 0755" in c.command for c in container.commands)


async def test_the_task_reaches_the_job_on_stdin_and_never_as_shell(tmp_path, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    container = Container()
    instruction = "Fix it; then run `rm -rf $HOME` \"carefully\"\n"
    await agent(tmp_path, max_tool_rounds="40").run(instruction, container, AgentContext())

    run = container.commands[-1]
    assert instruction not in run.command
    assert "rm -rf" not in run.command
    assert container.uploads[ActonAI.INSTRUCTION] == instruction.encode()
    assert f"< {ActonAI.INSTRUCTION} " in run.command
    # Not in the environment either, where its length would be limited.
    assert instruction not in run.env.values()
    assert run.env["ANTHROPIC_API_KEY"] == "sk-secret"
    assert "--approval auto" in run.command
    assert "run-job harbor" in run.command
    logs = PurePosixPath("/logs/agent")
    assert f"--trajectory {logs / 'trajectory.json'}" in run.command
    assert f"--record {logs / 'run.json'}" in run.command
    # Both files are made readable for Harbor, which collects them from outside.
    assert f"chmod a+r {logs / 'run.json'} {logs / 'trajectory.json'}" in run.command
    # And nothing after the run replaces its status.
    assert run.command.endswith('exit "$status"')


@pytest.mark.parametrize("shell", ["sh", "bash"])
async def test_an_instruction_too_long_for_the_environment_still_arrives(
    tmp_path, monkeypatch, shell
):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-secret")
    logs = tmp_path / "logs"
    logs.mkdir()
    program = fake_acton_ai(tmp_path, f'cat > "{logs}/stdin.txt"')
    monkeypatch.setattr(ActonAI, "BINARY", str(program))
    monkeypatch.setattr(ActonAI, "INSTRUCTION", str(tmp_path / "instruction.txt"))
    # Linux refuses to start a program given one argument or variable of
    # 128 KiB or more. This is four times that, with text a shell would act on.
    instruction = "Read `the spec` and $HOME; then: " + "é" * 300_000 + "\nthe end\n"
    container = Container()
    await agent(tmp_path).run(instruction, container, AgentContext())
    (tmp_path / "instruction.txt").write_bytes(container.uploads[ActonAI.INSTRUCTION])
    command = container.commands[-1].command.replace("/logs/agent", str(logs))

    ran = in_a_shell(command, shell)

    assert ran.returncode == 0, ran.stderr[:500]
    assert (logs / "stdin.txt").read_text(encoding="utf-8") == instruction


@pytest.mark.parametrize(
    ("model", "options", "expected"),
    [
        ("anthropic/claude-opus-5-6", {}, 32_000),
        # Never more than the model can write: its provider would refuse it.
        ("openai/gpt-4o-mini", {}, 16_384),
        ("openai/listed-without-a-size", {}, 32_000),
        ("local/my-model", {"api_base": "http://127.0.0.1:8080/v1"}, 32_000),
        # The option wins, also over what is listed.
        ("openai/gpt-4o-mini", {"max_tokens": "20000"}, 20_000),
    ],
)
def test_a_reply_may_be_long_but_not_longer_than_the_model_can(tmp_path, model, options, expected):
    config = tomllib.loads(agent(tmp_path, model=model, **options).render_config())
    assert config["providers"]["harbor"]["max_tokens"] == expected


def test_effort_and_the_time_for_a_reply_reach_the_provider_settings(tmp_path):
    provider = tomllib.loads(
        agent(tmp_path, reasoning_effort="max", reply_timeout="600").render_config()
    )["providers"]["harbor"]
    # As written: which levels there are is acton-ai's to say.
    assert provider["reasoning_effort"] == "max"
    assert provider["timeout_secs"] == 600
    # Without the option the model's own effort applies.
    unset = tomllib.loads(agent(tmp_path).render_config())["providers"]["harbor"]
    assert "reasoning_effort" not in unset


@pytest.mark.parametrize("option", ["max_tool_rounds", "max_tokens", "reply_timeout"])
def test_a_limit_of_nothing_is_refused(tmp_path, option):
    with pytest.raises(ValueError, match=f"{option} must be at least 1"):
        agent(tmp_path, **{option: "0"})


@pytest.mark.parametrize(
    ("model", "options", "expected"),
    [
        ("openai/gpt-4o-mini", {}, 100_000),
        # Listed without a size: large enough to work in, never acton-ai's 8192.
        ("openai/listed-without-a-size", {}, 128_000),
        # A server of your own is asked by acton-ai what the model is loaded
        # with. A size written here would win over its answer.
        ("local/my-model", {"api_base": "http://127.0.0.1:8080/v1"}, None),
        ("openai/gpt-4o-mini", {"api_base": "https://example.test/v1"}, None),
        ("ollama/my-model", {}, None),
        # The option wins everywhere.
        ("ollama/my-model", {"context_window": "32768"}, 32_768),
        ("openai/gpt-4o-mini", {"context_window": 64_000}, 64_000),
    ],
)
def test_the_run_is_told_how_much_context_the_model_has(tmp_path, model, options, expected):
    config = tomllib.loads(agent(tmp_path, model=model, **options).render_config())
    assert config["providers"]["harbor"].get("context_window_tokens") == expected


def test_a_context_window_must_hold_something(tmp_path):
    with pytest.raises(ValueError, match="context_window must be at least 1"):
        agent(tmp_path, context_window="0")


async def test_a_missing_key_is_reported_before_anything_runs(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    container = Container()
    with pytest.raises(ValueError, match="ANTHROPIC_API_KEY is not set"):
        await agent(tmp_path).run("task", container, AgentContext())
    assert container.commands == []


def test_harbor_accepts_the_trajectory_and_gets_its_totals(tmp_path):
    text = (FIXTURES / "trajectory.json").read_text(encoding="utf-8")
    # Harbor's own model of the format. It refuses any field it does not know.
    trajectory = Trajectory.model_validate(json.loads(text))
    assert trajectory.schema_version == "ATIF-v1.8"
    assert [step.source for step in trajectory.steps] == ["system", "user", "agent", "agent"]

    (tmp_path / "trajectory.json").write_text(text, encoding="utf-8")
    context = AgentContext()
    agent(tmp_path).populate_context_post_run(context)
    assert context.n_input_tokens == trajectory.final_metrics.total_prompt_tokens
    assert context.n_output_tokens == trajectory.final_metrics.total_completion_tokens
    assert context.n_cache_tokens == trajectory.final_metrics.total_cached_tokens


def test_a_run_that_left_no_trajectory_leaves_the_totals_alone(tmp_path):
    context = AgentContext()
    agent(tmp_path).populate_context_post_run(context)
    assert context.n_input_tokens is None
