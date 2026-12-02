from pydantic import BaseModel, ConfigDict, Field, ValidationError
from typing import Literal
from pathlib import Path
from email_agent.mail.mail_provider import MailProvider
from email_agent.mail.fixture_provider import FixtureProvider
import tomllib

class ConfigError(Exception): ...

class _Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')

class MailConfig(_Strict):
    provider: Literal['fixture']
    path: Path

class LLMConfig(_Strict):
    provider: Literal['claude']
    model: str = Field(min_length=1)

class Roles(_Strict):
    agent: LLMConfig

class Config(_Strict):
    mail: MailConfig
    models: Roles

def open_mailbox(config: MailConfig) -> MailProvider:
    return FixtureProvider(config.path)

def make_model_client(config: LLMConfig):
    from email_agent.model.claude_client import ClaudeClient
    return ClaudeClient(config.model)

def load_config(path: Path) -> Config:
    """TODO"""
    try:
        data = tomllib.loads(path.read_text(encoding='utf-8'))
    except FileNotFoundError:
        raise ConfigError(f'{path}: no such config file') from None
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f'{path}: not valid TOML: {e}') from None

    try:
        config = Config.model_validate(data)
    except ValidationError as e:
        problems = '\n'.join(
                    f'  {".".join(str(part) for part in error["loc"])}: {error["msg"]}'
                    for error in e.errors()
                )
        raise ConfigError(f'{path} has problems:\n{problems}') from None

    mailbox = path.parent / config.mail.path
    if not mailbox.is_dir():
        raise ConfigError(f'{path}: mail.path: no mailbox folder at {mailbox}')
    config.mail.path = mailbox
    return config
