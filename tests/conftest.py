"""Shared pytest fixtures."""

from pathlib import Path

import pytest
from typer.testing import CliRunner

from email_agent.cli import app

FIXTURES = Path(__file__).parent / 'fixtures'


@pytest.fixture
def contract_mailbox() -> Path:
    """The Gmail-shaped fixture mailbox that every mail provider is tested against.

    Layout: `messages.json` holds Gmail message metadata (id, threadId, labelIds,
    internalDate, snippet); each message's raw RFC 2822 source is in `<id>.eml`.
    As in Gmail, a snippet is the first ~200 characters of the body text with
    whitespace collapsed, and `labelIds` is absent when a message has no labels.
    Unlike Gmail's API, snippets are stored as plain text, not HTML-escaped, and user
    labels in `labelIds` are listed by name, not by ID like `Label_123` (system label
    IDs such as INBOX already equal their names).
    """
    return FIXTURES / 'mailboxes' / 'contract'


@pytest.fixture
def config_file(contract_mailbox, tmp_path) -> Path:
    """A run config for the contract mailbox, Claude Haiku 5.5, and a memory in tmp_path."""
    path = tmp_path / 'config.toml'
    path.write_text(
        f"[mail]\nprovider = 'fixture'\npath = '{contract_mailbox}'\n\n"
        "[models.agent]\nprovider = 'claude'\nmodel = 'claude-haiku-5-5'\n\n"
        "[memory]\npath = 'memory/memory.db'\n",
        encoding='utf-8',
    )
    return path


@pytest.fixture
def triage(config_file, tmp_path, monkeypatch):
    """Run `email-agent triage` in-process, with `model` standing in for Claude.

    `model` stands in for every role's model, or is a dict that picks one by the model
    name each role is configured with. `stdin` is what the user types. Unless `terminal`
    is set, stdin isn't a terminal, as under cron or a pipe, so no one is there to
    answer the agent's questions.
    """

    def run(model, *args: str, terminal: bool = False, stdin: str = ''):
        if isinstance(model, dict):
            monkeypatch.setattr('email_agent.cli.make_model_client', lambda c: model[c.model])
        else:
            monkeypatch.setattr('email_agent.cli.make_model_client', lambda config: model)
        if terminal:
            monkeypatch.setattr('email_agent.cli._stdin_is_terminal', lambda: True)
        trace_dir = str(tmp_path / 'traces')
        return CliRunner().invoke(
            app,
            ['triage', '--config', str(config_file), '--trace-dir', trace_dir, *args],
            input=stdin,
        )

    return run
