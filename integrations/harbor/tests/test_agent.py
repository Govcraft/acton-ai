"""The adapter, against a container that only writes down what it is asked.

What acton-ai itself writes is covered by the Rust suite. The trajectory at
the end of this file is one a real `run-job --trajectory` produced, so the
check that Harbor accepts the format runs against Harbor's own models.
"""

import json
import tomllib
from pathlib import Path, PurePosixPath
from types import SimpleNamespace

import pytest
from harbor.models.agent.context import AgentContext
from harbor.models.trajectories import Trajectory

from acton_ai_harbor import ActonAI

FIXTURES = Path(__file__).parent / "fixtures"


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
    }
    assert parsed["sandbox"] == {"enabled": False}
    assert parsed["jobs"]["harbor"]["message_template"] == "{{input}}"
    assert parsed["jobs"]["harbor"]["max_tool_rounds"] == 100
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
    }


def test_an_unknown_provider_says_how_to_reach_it(tmp_path):
    with pytest.raises(ValueError, match="api_base"):
        agent(tmp_path, model="together/some-model").render_config()


def test_a_system_prompt_with_quotes_and_newlines_survives(tmp_path):
    prompt = 'Say "done".\nThen stop. C:\\path'
    config = agent(tmp_path, system_prompt=prompt).render_config()
    assert tomllib.loads(config)["jobs"]["harbor"]["system_prompt"] == prompt


async def test_a_release_is_downloaded_for_the_machine_it_runs_on(tmp_path):
    container = Container()
    await agent(tmp_path, version="0.43.0").install(container)

    download = next(c for c in container.commands if "curl" in c.command and "tar" in c.command)
    assert download.user == "root"
    assert "version=0.43.0" in download.command
    assert "releases/download/v${version}/${name}.tar.gz" in download.command
    assert "unknown-linux-gnu" in download.command
    # And the install is checked for the flag the trajectory depends on.
    assert "--trajectory" in container.commands[-1].command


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
    assert run.env["ACTON_HARBOR_INSTRUCTION"] == instruction
    assert run.env["ANTHROPIC_API_KEY"] == "sk-secret"
    assert "--approval auto" in run.command
    assert "run-job harbor" in run.command
    logs = PurePosixPath("/logs/agent")
    assert f"--trajectory {logs / 'trajectory.json'}" in run.command
    assert f"--record {logs / 'run.json'}" in run.command
    # Both files are made readable for Harbor, which collects them from outside.
    assert f"chmod a+r {logs / 'run.json'} {logs / 'trajectory.json'}" in run.command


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
