"""The run config: one TOML file picks the mailbox and each role's model.

```toml
[mail]
provider = "fixture"
path = "tests/fixtures/mailboxes/contract"   # relative to this file

[models.agent]
provider = "claude"
model = "claude-opus-5-5"
```

Unknown keys are errors at every level, so a typo can't be silently ignored. Secrets
never go here: the API key comes only from the environment. The factories turn each
section into the object it describes; callers see only the interfaces, so switching
providers is a config change. See `examples/config.toml`.
"""

import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from email_agent.mail.fixture_provider import FixtureProvider
from email_agent.mail.mail_provider import MailProvider

if TYPE_CHECKING:
    from email_agent.model.claude_client import ClaudeClient


class ConfigError(Exception):
    """The config file is missing, isn't valid TOML, or has bad settings.

    The message starts with the file's path and names each bad field, but never
    repeats a value, so a key pasted into the file can't end up in a traceback.
    """


class _Strict(BaseModel):
    """A config section where unknown keys are errors.

    Each nested model follows only its own settings, so every section inherits this.
    """

    model_config = ConfigDict(extra='forbid')


class MailConfig(_Strict):
    """The `[mail]` section: where the mailbox is."""

    provider: Literal['fixture']
    path: Path  # resolved against the config file's folder by load_config


class LLMConfig(_Strict):
    """One role's model: a `[models.<role>]` section."""

    provider: Literal['claude']
    model: str = Field(min_length=1)


class Roles(_Strict):
    """The `[models]` section: one field per role, so a misspelled role is an error."""

    agent: LLMConfig  # runs the triage loop


class Config(_Strict):
    """A whole run config, as `load_config` returns it."""

    mail: MailConfig
    models: Roles


def open_mailbox(config: MailConfig) -> MailProvider:
    """Open the configured mailbox. Callers get the interface, whichever provider it is."""
    return FixtureProvider(config.path)


def make_model_client(config: LLMConfig) -> 'ClaudeClient':
    """Make the configured model's client. The only place that picks a model provider.

    The SDK takes seconds to import, so it is imported here, when a client is made,
    rather than with this module. Raises ModelAuthError if ANTHROPIC_API_KEY is unset.
    """
    from email_agent.model.claude_client import ClaudeClient

    return ClaudeClient(config.model)


def load_config(path: Path) -> Config:
    """Read and check the config file at `path`.

    A relative `mail.path` is resolved against the config file's folder, so the
    config works from any working directory. Raises ConfigError, naming the file and
    every problem at once.
    """
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise ConfigError(f'{path}: no such config file') from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f'{path}: not valid TOML: {e}') from None  # e names the line

    try:
        config = Config.model_validate(data)
    except ValidationError as e:
        problems = '\n'.join(
            f'  {".".join(str(part) for part in error["loc"])}: {error["msg"]}'
            for error in e.errors()
        )
        # from None: the ValidationError's own text shows each bad value, a pasted key included.
        raise ConfigError(f'{path} has problems:\n{problems}') from None

    mailbox = path.parent / config.mail.path  # an absolute path stays as it is
    if not mailbox.is_dir():
        raise ConfigError(f'{path}: mail.path: no mailbox folder at {mailbox}')
    config.mail.path = mailbox
    return config
