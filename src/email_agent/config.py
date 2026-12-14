"""The run config: one TOML file picks the mailbox, each role's model, and the memory.

```toml
[mail]
provider = "fixture"
path = "tests/fixtures/mailboxes/contract"   # relative to this file

[models.agent]
provider = "claude"
model = "claude-haiku-5-5"

[memory]
path = "memory_db/memory.db"                 # relative to this file
search_limit = 5                             # optional; 5 if left out
```

Unknown keys are errors at every level, so a typo can't be silently ignored. Secrets
never go here: the API key comes only from the environment. The factories turn each
section into the object it describes, so code that uses the mailbox sees only the
MailProvider interface, and switching mail providers is a config change. See
`examples/config.toml`.
"""

import tomllib
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from email_agent.mail.fixture_provider import FixtureProvider
from email_agent.mail.mail_provider import MailProvider

if TYPE_CHECKING:
    from email_agent.model.claude_client import ClaudeClient


class ConfigError(Exception):
    """The config file can't be read, isn't valid TOML, or has bad settings.

    The message starts with the file's path and names each bad field. It repeats no
    setting's value except a mailbox or memory path it can't use, so a key pasted into
    the file doesn't end up in a traceback.
    """


class _Strict(BaseModel):
    """A config section where unknown keys are errors.

    Each nested model follows only its own settings, so every section inherits this.
    """

    model_config = ConfigDict(extra='forbid')


class MailConfig(_Strict):
    """The `[mail]` section: where the mailbox is."""

    provider: Literal['fixture']
    path: Path  # made absolute by load_config: relative to the config file's folder


class LLMConfig(_Strict):
    """One role's model: a `[models.<role>]` section."""

    provider: Literal['claude']
    model: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]


class Roles(_Strict):
    """The `[models]` section: one field per role, so a misspelled role is an error."""

    agent: LLMConfig  # runs the triage loop
    memory_writer: LLMConfig = LLMConfig(provider='claude', model='claude-haiku-5-5')


class MemoryConfig(_Strict):
    """The `[memory]` section: where the memory store is, and how much one search returns."""

    path: Path  # made absolute by load_config, like mail.path; the file need not exist yet
    search_limit: int = Field(default=5, ge=1)  # the most records one search_memory returns


class Config(_Strict):
    """A whole run config, as `load_config` returns it."""

    mail: MailConfig
    models: Roles
    memory: MemoryConfig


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

    `mail.path` and `memory.path` may start with `~`. A relative one is resolved against
    the folder `path` is in (for a symlinked config, the link's folder), and the result
    is absolute, so the config works from any working directory. Raises ConfigError,
    naming the file: every field problem at once, then the mailbox, then the memory
    path, once the fields are valid.
    """
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise ConfigError(f'{path}: no such config file') from None
    except OSError as e:  # a folder, or not readable
        raise ConfigError(f'{path}: cannot read it: {e.strerror}') from None
    except UnicodeDecodeError:
        raise ConfigError(f'{path}: not UTF-8 text') from None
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

    # An absolute path stays as it is; a blank one would be the config's own folder.
    mailbox = path.parent / config.mail.path
    try:
        mailbox = (path.parent / config.mail.path.expanduser()).resolve()
        found = (mailbox / 'messages.json').is_file()
    except (OSError, RuntimeError, ValueError):  # ~nosuchuser, a symlink loop, a NUL, no access
        found = False
    if not found:
        raise ConfigError(f'{path}: mail.path: no fixture mailbox (messages.json) at {mailbox}')
    config.mail.path = mailbox

    memory = path.parent / config.memory.path
    try:
        memory = (path.parent / config.memory.path.expanduser()).resolve()
        is_folder = memory.is_dir()
    except (OSError, RuntimeError, ValueError):  # ~nosuchuser, a symlink loop, a NUL, no access
        raise ConfigError(f'{path}: memory.path: cannot use {memory}') from None
    if is_folder:  # a blank path is the config's own folder
        raise ConfigError(f'{path}: memory.path: {memory} is a folder, not a file')
    config.memory.path = memory
    return config
