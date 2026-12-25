"""The Harbor agent for acton-ai.

Harbor starts a task's container, then asks this class to install the agent
in it and run it on the task's instruction. The agent here is the `acton-ai`
command-line program: one `run-job` invocation per task. That run writes two
files into the directory Harbor collects:

- `trajectory.json`, the run as an ATIF trajectory, which Harbor reads for
  tokens and cost and shows in its viewer.
- `run.json`, acton-ai's own run record: the same run with the exact
  requests and the configuration in force, enough to run it again.
"""

from __future__ import annotations

import json
import os
import shlex
from pathlib import Path
from typing import Any, ClassVar, override

from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import BaseInstalledAgent, with_prompt_template
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

RELEASES = "https://github.com/Govcraft/acton-ai/releases"

DEFAULT_SYSTEM_PROMPT = (
    "You are an autonomous agent working in a Linux container. Complete the "
    "task you are given with the tools you have. Work in the current "
    "directory unless the task says otherwise. Nobody can answer questions, "
    "so make reasonable assumptions and carry on. Check your work before you "
    "finish, then say briefly what you did."
)

# How each Harbor provider prefix is written in an acton-ai config:
# the provider type, and the variable its API key is read from.
PROVIDERS: dict[str, tuple[str, str | None]] = {
    "anthropic": ("anthropic", "ANTHROPIC_API_KEY"),
    "openai": ("openai", "OPENAI_API_KEY"),
    "ollama": ("ollama", None),
}


class ActonAI(BaseInstalledAgent):
    """Installs acton-ai in the task container and runs the task as one job.

    Options, each given to Harbor as ``--ak name=value``:

    - ``binary_path``: a local Linux ``acton-ai`` binary to upload instead of
      downloading a release. For a build that is not released yet.
    - ``api_base``: the model endpoint, for a provider other than Anthropic,
      OpenAI or a local Ollama. The provider is then treated as
      OpenAI-compatible.
    - ``api_key_env``: the variable that holds the API key, when it is not
      the provider's usual one.
    - ``max_tool_rounds``: how many times the model may ask for tools before
      the run stops. Default 100.
    - ``system_prompt``: replaces the default system prompt.
    - ``workspace``: the directory the file tools are confined to. Default:
      the task's working directory. Shell commands are not confined.

    The release to install is Harbor's own agent version option; without
    one, the latest release is used.
    """

    capabilities = AgentCapabilities(atif=True)

    BINARY: ClassVar[str] = "/usr/local/bin/acton-ai"
    """Where the program is installed in the container."""
    CONFIG: ClassVar[str] = "/installed-agent/acton-ai.toml"
    """Where the run's config is written in the container."""

    def __init__(
        self,
        logs_dir: Path,
        *args: Any,
        binary_path: str | Path | None = None,
        api_base: str | None = None,
        api_key_env: str | None = None,
        max_tool_rounds: int | str = 100,
        system_prompt: str | None = None,
        workspace: str | None = None,
        **kwargs: Any,
    ):
        super().__init__(logs_dir, *args, **kwargs)
        self._binary_path = Path(binary_path).expanduser() if binary_path else None
        if self._binary_path is not None and not self._binary_path.is_file():
            raise FileNotFoundError(f"acton-ai binary not found: {self._binary_path}")
        self._api_base = api_base
        self._api_key_env = api_key_env
        self._max_tool_rounds = int(max_tool_rounds)
        if self._max_tool_rounds < 1:
            raise ValueError("max_tool_rounds must be at least 1")
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self._workspace = workspace

    @staticmethod
    @override
    def name() -> str:
        return "acton-ai"

    @override
    def get_version_command(self) -> str | None:
        return f"{self.BINARY} --version"

    @override
    def parse_version(self, stdout: str) -> str:
        # "acton-ai 0.43.0"
        return stdout.strip().removeprefix("acton-ai").strip()

    @override
    async def install(self, environment: BaseEnvironment) -> None:
        if self._binary_path is not None:
            staged = f"{self.CONFIG}.binary"
            await environment.upload_file(self._binary_path, staged)
            await self.exec_as_root(
                environment,
                command=f"install -m 0755 {staged} {self.BINARY} && rm -f {staged}",
            )
        else:
            await self.ensure_system_dependencies(environment, ("curl", "tar"))
            await self.exec_as_root(environment, command=self._download_command())
        # The trajectory is what Harbor reads. Fail here, with a reason, when
        # the installed release is too old to write one.
        await self.exec_as_agent(
            environment,
            command=(
                f"{self.BINARY} run-job --help | grep -q -- --trajectory || "
                "{ echo 'this acton-ai cannot write a trajectory; install a newer "
                "release, or pass a newer build with --ak binary_path=...' >&2; exit 1; }"
            ),
        )

    def _download_command(self) -> str:
        """Fetches the release for this machine and puts its binary on PATH."""
        if self._version:
            version = shlex.quote(self._version.removeprefix("v"))
            resolve = f"version={version}; "
        else:
            # The latest release's page redirects to .../tag/v<version>.
            resolve = (
                f"latest=$(curl -fsSLI -o /dev/null -w '%{{url_effective}}' {RELEASES}/latest); "
                'version="${latest##*/v}"; '
            )
        return (
            "set -eu; "
            'case "$(uname -m)" in '
            "x86_64|amd64) arch=x86_64 ;; "
            "aarch64|arm64) arch=aarch64 ;; "
            "*) echo \"acton-ai has no release for $(uname -m)\" >&2; exit 1 ;; "
            "esac; "
            f"{resolve}"
            'name="acton-ai-${version}-${arch}-unknown-linux-gnu"; '
            'work="$(mktemp -d)"; '
            f'curl -fsSL "{RELEASES}/download/v${{version}}/${{name}}.tar.gz" | tar -xz -C "$work"; '
            f'install -m 0755 "$work/$name/acton-ai" {self.BINARY}; '
            'rm -rf "$work"'
        )

    @override
    async def configure(self, environment: BaseEnvironment) -> None:
        await self._upload_config_text(
            environment,
            content=self.render_config(),
            remote_path=self.CONFIG,
            filename="acton-ai.toml",
        )

    def _provider(self) -> tuple[str, str, str | None]:
        """The provider type, the model, and the variable holding its key."""
        if not self.model_name:
            raise ValueError("acton-ai needs a model: pass -m provider/model")
        prefix, slash, model = self.model_name.partition("/")
        if not slash:
            raise ValueError(
                f"model '{self.model_name}' must be written provider/model, "
                "for example anthropic/claude-opus-5-6"
            )
        if self._api_base and prefix not in PROVIDERS:
            return "openai-compatible", model, self._api_key_env
        if prefix not in PROVIDERS:
            known = ", ".join(sorted(PROVIDERS))
            raise ValueError(
                f"acton-ai has no built-in '{prefix}' provider (it has {known}). "
                "For any OpenAI-compatible endpoint pass --ak api_base=URL, and "
                "--ak api_key_env=NAME for its key."
            )
        kind, key_env = PROVIDERS[prefix]
        return kind, model, self._api_key_env or key_env

    def render_config(self) -> str:
        """The acton-ai config for this run. Holds no secrets: the API key is
        named by its variable and read from the environment."""
        kind, model, key_env = self._provider()
        lines = [
            "# Written by acton_ai_harbor for one Harbor trial.",
            'default_provider = "harbor"',
            "",
            "[providers.harbor]",
            f"type = {json.dumps(kind)}",
            f"model = {json.dumps(model)}",
        ]
        if key_env:
            lines.append(f"api_key_env = {json.dumps(key_env)}")
        if self._api_base:
            lines.append(f"base_url = {json.dumps(self._api_base)}")
        lines += [
            "",
            "# The task container is the sandbox.",
            "[sandbox]",
            "enabled = false",
            "",
            "[jobs.harbor]",
            f"system_prompt = {json.dumps(self._system_prompt)}",
            'message_template = "{{input}}"',
            f"max_tool_rounds = {self._max_tool_rounds}",
            "",
        ]
        return "\n".join(lines)

    def _model_env(self) -> dict[str, str]:
        """The API key, from the trial's agent environment or the host's."""
        _, _, key_env = self._provider()
        if key_env is None:
            return {}
        value = self._extra_env.get(key_env) or os.environ.get(key_env)
        if not value:
            raise ValueError(
                f"{key_env} is not set. Export it, or pass it with --ae {key_env}=..."
            )
        return {key_env: value}

    @override
    @with_prompt_template
    async def run(
        self,
        instruction: str,
        environment: BaseEnvironment,
        context: AgentContext,
    ) -> None:
        logs = self.environment_logs_dir
        workspace = shlex.quote(self._workspace) if self._workspace else '"$PWD"'
        # The instruction travels in the environment and reaches the job on
        # stdin, so nothing in it is ever read as shell.
        env = {**self._model_env(), "ACTON_HARBOR_INSTRUCTION": instruction}
        record, trajectory = logs / "run.json", logs / "trajectory.json"
        await self.exec_as_agent(
            environment,
            command=(
                'printf %s "$ACTON_HARBOR_INSTRUCTION" | '
                f"{self.BINARY} --config {self.CONFIG} --approval auto "
                f"--workspace {workspace} "
                "run-job harbor "
                f"--record {record} "
                f"--trajectory {trajectory} "
                f"2>&1 | tee {logs / 'acton-ai.txt'}; "
                # acton-ai writes both files for their owner only. Harbor
                # collects them as whoever runs it outside the container.
                f"chmod a+r {record} {trajectory} 2>/dev/null || true"
            ),
            env=env,
        )

    @override
    def populate_context_post_run(self, context: AgentContext) -> None:
        """Fills in tokens and cost from the trajectory the run wrote."""
        path = self.logs_dir / "trajectory.json"
        try:
            totals = json.loads(path.read_text(encoding="utf-8")).get("final_metrics")
        except (OSError, ValueError):
            self.logger.debug(f"no readable trajectory at {path}")
            return
        if not isinstance(totals, dict):
            return
        context.n_input_tokens = totals.get("total_prompt_tokens")
        context.n_cache_tokens = totals.get("total_cached_tokens")
        context.n_output_tokens = totals.get("total_completion_tokens")
        context.cost_usd = totals.get("total_cost_usd")
