"""Agent spec: agents/<name>/agent.yaml plus a prompt file."""

from __future__ import annotations

import re
from datetime import datetime, tzinfo
from pathlib import Path
from typing import Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

AGENTS_DIR = "agents"
NAME_RE = re.compile(r"^[a-z0-9][a-z0-9-]{0,62}$")


def check_zone(name: object) -> str:
    """An IANA time zone name, or ValueError. Catches every way a bad name fails."""
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"unknown time zone {name!r}")
    try:
        ZoneInfo(name)
    except (ZoneInfoNotFoundError, ValueError, OSError) as e:  # "America" is a directory
        raise ValueError(f"unknown time zone {name!r}") from e
    return name


class SpecError(Exception):
    """An agent spec that cannot be loaded or does not validate."""


def _check_provider(name: str, kind: str) -> str:
    from callctl.providers import names

    allowed = names(kind)  # type: ignore[arg-type]
    if name not in allowed:
        raise ValueError(f"unknown {kind} provider {name!r}; use one of: {', '.join(allowed)}")
    return name


class RealtimeSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = "gemini-live"
    model: str | None = None
    voice: str | None = None
    language: str | None = None

    @field_validator("provider")
    @classmethod
    def _p(cls, v: str) -> str:
        return _check_provider(v, "realtime")


class SttSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = "deepgram"
    model: str | None = None

    @field_validator("provider")
    @classmethod
    def _p(cls, v: str) -> str:
        return _check_provider(v, "stt")


class LlmSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = "openai"
    model: str | None = None
    base_url: str | None = None

    @field_validator("provider")
    @classmethod
    def _p(cls, v: str) -> str:
        return _check_provider(v, "llm")


class TtsSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    provider: str = "cartesia"
    voice: str | None = None
    model: str | None = None

    @field_validator("provider")
    @classmethod
    def _p(cls, v: str) -> str:
        return _check_provider(v, "tts")


class CascadedSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    stt: SttSpec = Field(default_factory=SttSpec)
    llm: LlmSpec = Field(default_factory=LlmSpec)
    tts: TtsSpec = Field(default_factory=TtsSpec)


class EndCallSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    max_duration_secs: int = Field(600, ge=30, le=3600)
    tool: bool = True  # let the agent hang up with the built-in end_call tool


TOOL_NAME_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
BUILTIN_TOOLS = {"end_call", "transfer_call"}
E164_RE = re.compile(r"^\+[1-9][0-9]{6,14}$")


class ParamSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["string", "number", "integer", "boolean"] = "string"
    description: str = ""
    enum: list[str] | None = None
    # Voice models swap rare spellings for common ones ("Mendes" -> "Mendez") even after
    # hearing them spelled. A spelled param is filled letter by letter ("M-E-N-D-E-S")
    # and callctl joins the letters before your webhook sees the value.
    spelled: bool = False


class WebhookToolSpec(BaseModel):
    """A tool the agent can call: callctl POSTs the arguments to your URL."""

    model_config = ConfigDict(extra="forbid")

    name: str
    description: str
    url: str  # may contain ${ENV_VAR}
    headers: dict[str, str] = Field(default_factory=dict)  # values may contain ${ENV_VAR}
    secret_env: str | None = None  # env var holding an HMAC secret; signs each request
    parameters: dict[str, ParamSpec] = Field(default_factory=dict)
    required: list[str] = Field(default_factory=list)
    timeout_secs: float = Field(10, ge=1, le=30)

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not TOOL_NAME_RE.match(v):
            raise ValueError("use lowercase letters, digits and underscores")
        if v in BUILTIN_TOOLS:
            raise ValueError(f"{v} is a built-in tool name")
        return v

    @field_validator("required")
    @classmethod
    def _required(cls, v: list[str], info) -> list[str]:
        missing = set(v) - set(info.data.get("parameters", {}))
        if missing:
            raise ValueError(f"required names not in parameters: {sorted(missing)}")
        return v


class McpServerSpec(BaseModel):
    """An MCP server whose tools the agent can call: a URL or a local command."""

    model_config = ConfigDict(extra="forbid")

    url: str | None = None  # streamable HTTP; may contain ${ENV_VAR}
    headers: dict[str, str] = Field(default_factory=dict)
    command: str | None = None  # stdio
    args: list[str] = Field(default_factory=list)
    env: dict[str, str] = Field(default_factory=dict)
    tools: list[str] | None = None  # only these tools; default all

    @model_validator(mode="after")
    def _one_of(self) -> McpServerSpec:
        if (self.url is None) == (self.command is None):
            raise ValueError("set exactly one of url or command")
        return self


class TransferSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    number: str  # E.164, e.g. +13135550100
    when: str = "the caller asks for a person or the request is outside what you handle"

    @field_validator("number")
    @classmethod
    def _e164(cls, v: str) -> str:
        if not E164_RE.match(v):
            raise ValueError("use E.164 format, e.g. +13135550100")
        return v


class PrivacySpec(BaseModel):
    """Card numbers and SSNs are never stored. These settings add to that."""

    model_config = ConfigDict(extra="forbid")

    redact: list[Literal["phone", "email"]] = Field(default_factory=list)
    # `callctl calls purge` deletes this agent's calls once they are this old.
    retain_days: int | None = Field(None, ge=1)


class OutcomeSpec(BaseModel):
    """The result the agent exists to produce, counted for cost per outcome."""

    model_config = ConfigDict(extra="forbid")

    tool: str  # a successful call of this tool is one outcome
    name: str = "outcome"  # shown in reports, e.g. "booked estimate"
    # Before hanging up without the outcome, the agent is asked once to check it is not
    # dropping a caller who already said yes. A second end_call goes through.
    guard_end_call: bool = True


class AgentSpec(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    description: str = ""
    greeting: str
    prompt: str = "prompt.md"
    mode: Literal["realtime", "cascaded"] = "realtime"
    realtime: RealtimeSpec = Field(default_factory=RealtimeSpec)
    cascaded: CascadedSpec = Field(default_factory=CascadedSpec)
    end_call: EndCallSpec = Field(default_factory=EndCallSpec)
    tools: list[WebhookToolSpec] = Field(default_factory=list)
    mcp: list[McpServerSpec] = Field(default_factory=list)
    transfer: TransferSpec | None = None
    outcome: OutcomeSpec | None = None
    privacy: PrivacySpec = Field(default_factory=PrivacySpec)
    # The business's time zone (IANA, e.g. America/Detroit). The agent is told today's
    # date and local time in it on every call. Default: business.yaml's, else this machine's.
    timezone: str | None = None

    @field_validator("timezone")
    @classmethod
    def _tz(cls, v: str | None) -> str | None:
        return None if v is None else check_zone(v)

    @model_validator(mode="after")
    def _outcome_tool_exists(self):
        if self.outcome and self.outcome.tool not in {t.name for t in self.tools}:
            raise ValueError(f"outcome.tool '{self.outcome.tool}' is not one of the agent's tools")
        return self

    @field_validator("tools")
    @classmethod
    def _unique_tools(cls, v: list[WebhookToolSpec]) -> list[WebhookToolSpec]:
        names = [t.name for t in v]
        dupes = {n for n in names if names.count(n) > 1}
        if dupes:
            raise ValueError(f"duplicate tool names: {sorted(dupes)}")
        return v

    @field_validator("name")
    @classmethod
    def _name(cls, v: str) -> str:
        if not NAME_RE.match(v):
            raise ValueError("use lowercase letters, digits and dashes")
        return v

    @field_validator("greeting")
    @classmethod
    def _greeting(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("greeting is empty")
        return v.strip()


class Agent(BaseModel):
    """A loaded agent: the spec, its folder and its prompt text."""

    spec: AgentSpec
    path: Path
    prompt_text: str
    # business.yaml's time zone, read and checked once by load_agent.
    business_timezone: str | None = None

    def tz(self) -> tzinfo:
        """Where the business is: agent.yaml's timezone, else business.yaml's, else local."""
        name = self.spec.timezone or self.business_timezone
        if name:
            return ZoneInfo(name)
        local = datetime.now().astimezone().tzinfo
        assert local is not None
        return local

    @property
    def timezone_set(self) -> bool:
        """False when the agent falls back to this machine's zone (UTC on most servers)."""
        return bool(self.spec.timezone or self.business_timezone)

    def system_instruction(
        self, with_greeting: bool = True, caller: str | None = None, now: datetime | None = None
    ) -> str:
        # Models have no clock. Without this, "tomorrow" is a guess, often a day off.
        local = (now or datetime.now(tz=self.tz())).astimezone(self.tz())
        hour = local.strftime("%I:%M %p").lstrip("0")
        text = (
            f"{self.prompt_text.strip()}\n\n"
            f"Right now it is {local.strftime('%A, %B')} {local.day}, {local.year},"
            f" {hour} where the business is ({local.tzname()}). Work out any day the caller"
            " names (today, tomorrow, Tuesday) from this date, and say the date back when you"
            " confirm. "
            "This is a live voice call. Keep replies short and spoken, one or two sentences. "
            "No lists, no markdown, no emojis. "
            "If you did not clearly hear or understand something, ask the caller to repeat it;"
            " never guess or fill in details they did not say. "
            "If a name sounds unusual or unclear, ask them to spell it. "
            "When the caller spells something, save it exactly as spelled,"
            " letter for letter, even if a more common spelling exists, and spell it back."
        )
        if with_greeting:
            text += f' Open the call by saying exactly: "{self.spec.greeting}"'
        else:
            text += f' You already greeted the caller with: "{self.spec.greeting}"'
        if caller:
            text += (
                f" Caller ID shows the caller's number is {caller}. Do not ask for their number;"
                " if they want a different callback number, take that one."
            )
        if self.spec.tools or self.spec.mcp:
            text += (
                " Before calling a tool that saves or sends what the caller told you, read the"
                " details back, then stop and wait for the caller to say yes. Never call it in"
                " the same reply as the read-back."
            )
        if self.spec.end_call.tool:
            text += (
                " When the conversation is finished, say a short goodbye first,"
                " then call end_call to hang up. Do not say that the call has ended."
            )
        if self.spec.transfer:
            text += f" Call transfer_call when {self.spec.transfer.when}."
        return text

    def providers(self) -> list[tuple[str, str]]:
        """(kind, provider name) pairs this agent uses in its current mode."""
        if self.spec.mode == "realtime":
            return [("realtime", self.spec.realtime.provider)]
        c = self.spec.cascaded
        return [("stt", c.stt.provider), ("llm", c.llm.provider), ("tts", c.tts.provider)]


def agents_root(root: Path | None = None) -> Path:
    return (root or Path.cwd()) / AGENTS_DIR


def load_agent(name_or_path: str, root: Path | None = None) -> Agent:
    path = Path(name_or_path)
    if not (path / "agent.yaml").exists():
        path = agents_root(root) / name_or_path
    spec_file = path / "agent.yaml"
    if not spec_file.exists():
        raise SpecError(f"no agent.yaml at {path}")
    try:
        raw = yaml.safe_load(spec_file.read_text()) or {}
    except yaml.YAMLError as e:
        raise SpecError(f"{spec_file}: invalid YAML: {e}") from e
    try:
        spec = AgentSpec.model_validate(raw)
    except ValidationError as e:
        lines = [f"{'.'.join(str(p) for p in err['loc'])}: {err['msg']}" for err in e.errors()]
        raise SpecError(f"{spec_file}:\n  " + "\n  ".join(lines)) from e
    prompt_file = path / spec.prompt
    if not prompt_file.exists():
        raise SpecError(f"prompt file not found: {prompt_file}")
    prompt_text = prompt_file.read_text()
    if not prompt_text.strip():
        raise SpecError(f"prompt file is empty: {prompt_file}")
    business_tz = None
    business = path / "business.yaml"
    if spec.timezone is None and business.exists():
        try:
            data = yaml.safe_load(business.read_text()) or {}
        except yaml.YAMLError as e:
            raise SpecError(f"{business}: invalid YAML: {e}") from e
        if not isinstance(data, dict):
            raise SpecError(f"{business}: expected a mapping of settings")
        if data.get("timezone") is not None:
            try:
                business_tz = check_zone(data["timezone"])
            except ValueError as e:
                raise SpecError(f"{business}: timezone: {e}") from e
    return Agent(spec=spec, path=path, prompt_text=prompt_text, business_timezone=business_tz)


def list_agents(root: Path | None = None) -> list[Path]:
    base = agents_root(root)
    if not base.exists():
        return []
    return sorted(p for p in base.iterdir() if (p / "agent.yaml").exists())
