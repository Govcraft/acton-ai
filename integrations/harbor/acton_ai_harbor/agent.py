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

import litellm
from harbor.agents.capabilities import AgentCapabilities
from harbor.agents.installed.base import (
    BaseInstalledAgent,
    NonZeroAgentExitCodeError,
    UnknownApiError,
    with_prompt_template,
)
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

# The context window assumed for a model LiteLLM does not know, at a vendor's
# own endpoint. acton-ai's own default is 8192, which is spent after a few tool calls: from then on tool
# output is dropped and the model works blind, which only shows as a low
# score. A guess that is too large is refused by the provider and is seen.
UNKNOWN_MODEL_CONTEXT = 128_000

# How often the model may ask for tools before the run stops. High, because
# a task's own time limit is what should end a run: tasks may take hours, and
# a run cut off at a round count scores as one that gave up. A model that
# only repeats itself is stopped by acton-ai long before this.
DEFAULT_TOOL_ROUNDS = 1000

# The longest reply asked for, unless LiteLLM lists less for the model.
# Reasoning counts toward it with most providers, so acton-ai's own 4096 can
# be spent before the model has written a line of the file it is working on.
DEFAULT_REPLY_TOKENS = 32_000

# How long one reply may take, in seconds. The limit covers the whole reply,
# not the wait for its first token, and acton-ai's own two to five minutes
# are too short for a reply of the length above.
DEFAULT_REPLY_TIMEOUT = 1800

# The exit code acton-ai gives a run its provider failed.
PROVIDER_FAILED = 5

# The prices a run's cost is worked out from, as options and as the names
# they have in an acton-ai config. Dollars per million tokens.
PRICES: dict[str, str] = {
    "input_price": "input_per_mtok",
    "output_price": "output_per_mtok",
    "cache_read_price": "cache_read_per_mtok",
    "cache_write_price": "cache_creation_per_mtok",
}


def known_limit(model_name: str, limit: str) -> int | None:
    """One of the model's limits in tokens, if LiteLLM lists it."""
    try:
        tokens = litellm.get_model_info(model_name).get(limit)
    except Exception:  # LiteLLM raises a plain one for a model it does not know.
        return None
    return tokens or None


def whole_number(option: str, value: int | str | None) -> int | None:
    """An option that counts something, or None when it was not given."""
    if value in (None, ""):
        return None
    number = int(value)
    if number < 1:
        raise ValueError(f"{option} must be at least 1")
    return number


def toml_string(text: str) -> str:
    """Writes `text` as a TOML basic string.

    Not `json.dumps`: JSON writes a character outside the basic plane, an
    emoji for one, as a pair of surrogate escapes, which TOML refuses, and
    leaves DEL as it is, which TOML also refuses.
    """
    short = {"\\": "\\\\", '"': '\\"', "\n": "\\n", "\t": "\\t", "\r": "\\r"}
    written = []
    for char in text:
        if char in short:
            written.append(short[char])
        elif ord(char) < 0x20 or ord(char) == 0x7F:
            written.append(f"\\u{ord(char):04X}")
        else:
            written.append(char)
    return '"' + "".join(written) + '"'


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
      the run stops. Default 1000, so that a task's time limit ends a run
      and not a count.
    - ``max_tokens``: the most tokens the model may write in one reply, its
      reasoning included with most providers. Default: 32000, or the model's
      own limit in LiteLLM's table when that is lower.
    - ``reasoning_effort``: how much the model reasons before it answers,
      such as ``low`` or ``high``. It is handed to acton-ai as written, which
      refuses a level it does not know. Default: the model's own.
    - ``reply_timeout``: how many seconds one reply may take, from the
      request to its last token. Default 1800.
    - ``context_window``: how many tokens the model's context holds. Older
      messages and tool output are dropped to stay under it. Default: the
      model's size in LiteLLM's table, or 128000 for a model it does not
      list. With ``api_base`` nothing is set, and acton-ai asks the server
      what the model is loaded with. A server that does not say leaves the
      run with 8192, so set this for one. With ``ollama/...`` nothing is set
      either, and acton-ai has Ollama load the model with 16384 tokens, or
      fewer if that does not fit in memory. A size set here is the size
      Ollama loads the model with, and the run fails at its start if the
      model cannot have it.
    - ``system_prompt``: replaces the default system prompt.
    - ``workspace``: the directory the file tools are confined to. Default:
      the task's working directory. Shell commands are not confined.
    - ``input_price`` and ``output_price``: what the model costs, in dollars
      per million tokens. With both, the run's cost is reported to Harbor.
      ``cache_read_price`` and ``cache_write_price`` are optional beside them.

    The release to install is Harbor's own agent version option; without
    one, the latest release is used.
    """

    capabilities = AgentCapabilities(atif=True)

    BINARY: ClassVar[str] = "/usr/local/bin/acton-ai"
    """Where the program is installed in the container."""
    CONFIG: ClassVar[str] = "/installed-agent/acton-ai.toml"
    """Where the run's config is written in the container."""
    INSTRUCTION: ClassVar[str] = "/installed-agent/instruction.txt"
    """Where the task's instruction is written in the container."""

    def __init__(
        self,
        logs_dir: Path,
        *args: Any,
        binary_path: str | Path | None = None,
        api_base: str | None = None,
        api_key_env: str | None = None,
        max_tool_rounds: int | str | None = None,
        max_tokens: int | str | None = None,
        reasoning_effort: str | None = None,
        reply_timeout: int | str | None = None,
        context_window: int | str | None = None,
        system_prompt: str | None = None,
        workspace: str | None = None,
        input_price: float | str | None = None,
        output_price: float | str | None = None,
        cache_read_price: float | str | None = None,
        cache_write_price: float | str | None = None,
        **kwargs: Any,
    ):
        super().__init__(logs_dir, *args, **kwargs)
        self._binary_path = Path(binary_path).expanduser() if binary_path else None
        if self._binary_path is not None and not self._binary_path.is_file():
            raise FileNotFoundError(f"acton-ai binary not found: {self._binary_path}")
        self._api_base = api_base
        self._api_key_env = api_key_env
        self._max_tool_rounds = (
            whole_number("max_tool_rounds", max_tool_rounds) or DEFAULT_TOOL_ROUNDS
        )
        self._max_tokens = whole_number("max_tokens", max_tokens)
        self._reasoning_effort = reasoning_effort or None
        self._reply_timeout = (
            whole_number("reply_timeout", reply_timeout) or DEFAULT_REPLY_TIMEOUT
        )
        self._context_window = whole_number("context_window", context_window)
        self._system_prompt = system_prompt or DEFAULT_SYSTEM_PROMPT
        self._workspace = workspace
        self._prices = self._read_prices(
            input_price=input_price,
            output_price=output_price,
            cache_read_price=cache_read_price,
            cache_write_price=cache_write_price,
        )

    @staticmethod
    def _read_prices(**given: float | str | None) -> dict[str, float]:
        """The prices that were given, by their names in an acton-ai config."""
        prices: dict[str, float] = {}
        for option, value in given.items():
            if value is None or value == "":
                continue
            try:
                price = float(value)
            except ValueError:
                raise ValueError(f"{option} must be a number, not '{value}'") from None
            # Also refuses NaN, which compares false to everything.
            if not 0 <= price < float("inf"):
                raise ValueError(f"{option} must be zero or more, not '{value}'")
            prices[PRICES[option]] = price
        if prices and not {"input_per_mtok", "output_per_mtok"} <= prices.keys():
            raise ValueError(
                "a cost needs both input_price and output_price, "
                "in dollars per million tokens"
            )
        return prices

    @staticmethod
    @override
    def name() -> str:
        return "acton-ai"

    @override
    def get_version_command(self) -> str | None:
        return f"{self.BINARY} --version"

    @override
    def parse_version(self, stdout: str) -> str:
        # "acton-ai 0.44.0"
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
        await self.exec_as_agent(environment, command=self._probe_command())

    def _probe_command(self) -> str:
        """Checks that the installed program starts and can do what is asked.

        A downloaded release is static and starts in any image. A build
        passed as ``binary_path`` may be linked against the C library of the
        machine it was made on. In an image with an older one it does not
        start at all, and the loader's message is the only thing that says
        why, so it is shown, with what to do about it. Only a program that
        starts is then asked whether it can write a trajectory, which is
        what Harbor reads.
        """
        return (
            f"started=$({self.BINARY} --version 2>&1) || {{ "
            'echo "acton-ai does not start in this image: $started" >&2; '
            "echo 'A build passed as binary_path must be made for this image. One for "
            "x86_64-unknown-linux-musl or aarch64-unknown-linux-musl starts in any "
            "image of that architecture.' >&2; "
            "exit 1; }; "
            f"{self.BINARY} run-job --help | grep -q -- --trajectory || "
            '{ echo "$started cannot write a trajectory; install a newer '
            "release, or pass a newer build with --ak binary_path=...\" >&2; exit 1; }"
        )

    def _download_command(self) -> str:
        """Fetches the release for this machine and puts its binary on PATH.

        The static build is the one that starts in every image, whatever C
        library the image has.
        """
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
            'name="acton-ai-${version}-${arch}-unknown-linux-musl"; '
            'work="$(mktemp -d)"; '
            f'curl -fsSL -o "$work/release.tar.gz" "{RELEASES}/download/v${{version}}/${{name}}.tar.gz" '
            '|| { echo "could not download $name. The first release with a static Linux '
            'build is 0.44.0; before it, pass a build with --ak binary_path=..." >&2; exit 1; }; '
            'tar -xzf "$work/release.tar.gz" -C "$work"; '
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

    def _context_window_tokens(self, kind: str) -> int | None:
        """The context size to configure, or None to let acton-ai find it."""
        if self._context_window is not None:
            return self._context_window
        # acton-ai asks a server of your own what the model is loaded with,
        # and has Ollama load its model with a size that fits the machine.
        # A size written here would win over both.
        if kind == "ollama" or self._api_base:
            return None
        listed = known_limit(self.model_name or "", "max_input_tokens")
        return listed or UNKNOWN_MODEL_CONTEXT

    def _reply_tokens(self) -> int:
        """The longest reply to ask for.

        A model with a small context window needs no smaller number here:
        acton-ai asks for no more than the conversation leaves of the window.
        """
        if self._max_tokens is not None:
            return self._max_tokens
        listed = known_limit(self.model_name or "", "max_output_tokens")
        return min(listed or DEFAULT_REPLY_TOKENS, DEFAULT_REPLY_TOKENS)

    def render_config(self) -> str:
        """The acton-ai config for this run. Holds no secrets: the API key is
        named by its variable and read from the environment."""
        kind, model, key_env = self._provider()
        lines = [
            "# Written by acton_ai_harbor for one Harbor trial.",
            'default_provider = "harbor"',
            "",
            "[providers.harbor]",
            f"type = {toml_string(kind)}",
            f"model = {toml_string(model)}",
        ]
        if key_env:
            lines.append(f"api_key_env = {toml_string(key_env)}")
        if self._api_base:
            lines.append(f"base_url = {toml_string(self._api_base)}")
        lines += [
            f"max_tokens = {self._reply_tokens()}",
            f"timeout_secs = {self._reply_timeout}",
        ]
        if self._reasoning_effort:
            lines.append(f"reasoning_effort = {toml_string(self._reasoning_effort)}")
        context_window = self._context_window_tokens(kind)
        if context_window is not None:
            lines.append(f"context_window_tokens = {context_window}")
        if self._prices:
            lines += ["", "[providers.harbor.pricing]"]
            lines += [f"{name} = {price!r}" for name, price in self._prices.items()]
        lines += [
            "",
            "# The task container is the sandbox.",
            "[sandbox]",
            "enabled = false",
            "",
            "[jobs.harbor]",
            f"system_prompt = {toml_string(self._system_prompt)}",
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
        env = self._model_env()
        # The instruction travels as a file and reaches the job on stdin, so
        # nothing in it is ever read as shell, and its length is not held to
        # what one environment variable or command line may carry.
        await self._upload_config_text(
            environment,
            content=instruction,
            remote_path=self.INSTRUCTION,
            filename="instruction.txt",
        )
        record, trajectory = logs / "run.json", logs / "trajectory.json"
        output = logs / "acton-ai.txt"
        await self.exec_as_agent(
            environment,
            command=(
                f"{self.BINARY} --config {self.CONFIG} --approval auto "
                f"--workspace {workspace} "
                "run-job harbor "
                f"--record {record} "
                f"--trajectory {trajectory} "
                # Kept before anything else runs: it is the run's own status
                # that this command ends with, so Harbor sees a run that
                # failed as one that failed.
                f"< {self.INSTRUCTION} > {output} 2>&1; status=$?; "
                f"cat {output}; "
                # acton-ai writes both files for their owner only. Harbor
                # collects them as whoever runs it outside the container.
                f"chmod a+r {record} {trajectory} 2>/dev/null; "
                'exit "$status"'
            ),
            env=env,
        )

    @override
    def _classify_exec_error(self, command: str, result: Any) -> NonZeroAgentExitCodeError:
        """Says what kind of failure a failed command was.

        Harbor reads the command's output for the provider errors it knows.
        acton-ai also says, by its exit code, when a run failed because its
        provider did, whatever the provider's words for it were. Harbor then
        treats the trial as one to try again, not as a score for the model.
        """
        error = super()._classify_exec_error(command, result)
        if type(error) is NonZeroAgentExitCodeError and result.return_code == PROVIDER_FAILED:
            return UnknownApiError(str(error))
        return error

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
