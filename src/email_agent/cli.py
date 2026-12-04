"""Command-line entry point for email-agent."""

import json
import textwrap
import unicodedata
from importlib import metadata
from pathlib import Path
from typing import Annotated

import typer

from email_agent.config import ConfigError, load_config, make_model_client, open_mailbox
from email_agent.mail import FixtureProvider, MailProvider, MessageNotFoundError
from email_agent.model import ModelError
from email_agent.router import ModelRouter, RoutingError
from email_agent.trace import RunNotFoundError, read_trace, start_run
from email_agent.triage import run_triage

app = typer.Typer(no_args_is_help=True, add_completion=False)

# Bidi embedding, override and isolate controls (U+202A to U+202E, U+2066 to U+2069):
# they can make text display in a different order from what it says (Trojan Source).
_BIDI_CONTROLS = frozenset(map(chr, [*range(0x202A, 0x202F), *range(0x2066, 0x206A)]))
# Controls, line and paragraph separators (which would start a line), lone surrogates.
_ESCAPED_CATEGORIES = ('Cc', 'Zl', 'Zp', 'Cs')


def _printable(text: str) -> str:
    """Escape the characters in `text` that could control the terminal, or crash the output.

    Mail, and what the model writes from it, is untrusted: an ESC sequence could erase or
    rewrite lines already on screen. Control characters other than newline and tab, line
    and paragraph separators, bidi controls, and lone surrogates become `\\uXXXX` escapes,
    the form JSON uses, so a trace payload stays valid JSON. Everything else is left alone.
    """
    return ''.join(
        f'\\u{ord(c):04x}'
        if (c not in '\n\t' and unicodedata.category(c) in _ESCAPED_CATEGORIES)
        or c in _BIDI_CONTROLS
        else c
        for c in text
    )


def _echo(text: str = '', indent: str = '') -> None:
    """Print command output to stdout, escaped (see `_printable`), each line indented.

    Indenting after escaping means only a newline can start a line.
    """
    typer.echo(textwrap.indent(_printable(text), indent))


def _print_version(value: bool) -> None:
    if value:
        typer.echo(f'email-agent {metadata.version("email-agent")}')
        raise typer.Exit()


# A callback (rather than a single command) makes the app a command group,
# so later subcommands (`inbox`, `show`, `trace`, ...) slot in without changes here.
@app.callback()
def main(
    show_version: Annotated[
        bool,
        typer.Option(
            '--version',
            callback=_print_version,
            is_eager=True,
            help='Show the version and exit.',
        ),
    ] = False,
) -> None:
    """Triage an inbox with an AI agent."""


def _open_mailbox(path: Path) -> MailProvider:
    """Open the fixture mailbox at `path`, for commands that take `--mailbox`, not a config."""
    return FixtureProvider(path)


@app.command()
def inbox(
    mailbox: Annotated[
        Path,
        typer.Option(
            '--mailbox', exists=True, file_okay=False, help='Open the mailbox at this path.'
        ),
    ],
) -> None:
    """List unread inbox messages, newest first."""
    provider = _open_mailbox(mailbox)
    summaries = provider.list_unread()
    if not summaries:
        _echo('No unread messages.')
    for summary in summaries:
        _echo(f'{summary.id}  {summary.sender}  {summary.subject}  {summary.snippet}')


@app.command()
def show(
    message_id: Annotated[str, typer.Argument(help='ID of the message to show.')],
    mailbox: Annotated[
        Path,
        typer.Option(
            '--mailbox', exists=True, file_okay=False, help='Open the mailbox at this path.'
        ),
    ],
) -> None:
    """Show one message: its headers, then the body as readable text."""
    provider = _open_mailbox(mailbox)
    try:
        message = provider.get_message(message_id)
    except MessageNotFoundError:
        typer.echo(f'Message {message_id} not found.', err=True)
        raise typer.Exit(code=1) from None
    else:
        _echo(
            f'From: {message.sender}\n'
            f'To: {message.to}\n'
            f'Date: {message.date}\n'
            f'Subject: {message.subject}\n'
            '\n'
            f'{message.body}'
        )


@app.command()
def trace(
    run_id: Annotated[str, typer.Argument(help='ID of the run to show.')],
    trace_dir: Annotated[
        Path,
        typer.Option('--trace-dir', help='Read runs from this directory.'),
    ] = Path('traces'),
) -> None:
    """Print a run's trace, one event per line: seq, time, type, then the payload."""
    try:
        events = read_trace(trace_dir, run_id)
    except RunNotFoundError:
        typer.echo(f'Run {run_id} not found in {trace_dir}.', err=True)
        raise typer.Exit(code=1) from None
    else:
        for event in events:
            payload = json.dumps(event.payload, ensure_ascii=False)
            _echo(f'{event.seq}  {event.timestamp}  {event.type}  {payload}')


@app.command()
def triage(
    config_path: Annotated[
        Path,
        typer.Option('--config', help='The run config: which mailbox, and which model.'),
    ],
    trace_dir: Annotated[
        Path,
        typer.Option('--trace-dir', help='Write the run to this directory.'),
    ] = Path('traces'),
) -> None:
    """Triage the unread mail: the model reads each message and acts on it."""
    try:
        config = load_config(config_path)
        mailbox = open_mailbox(config.mail)
        client = make_model_client(config.models.agent)
    except (ConfigError, ModelError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None

    trace = start_run(trace_dir)
    try:
        run = run_triage(mailbox, ModelRouter({client.destination: client}), trace)
    except RoutingError as e:  # e.g. real email with only a cloud model
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None
    except ModelError as e:  # failed mid-run: the trace shows how far it got
        typer.echo(str(e), err=True)
        typer.echo(f'Run ID: {trace.run_id}', err=True)
        raise typer.Exit(code=1) from None

    if run.result.text:
        # Indented, so the model's words can't pose as a change or the run ID below.
        _echo(run.result.text, indent='    ')
        _echo()
    if not run.changes:
        _echo('No changes.')
    for change in run.changes:
        subject = mailbox.get_message(change.message_id).subject or '(no subject)'
        labels = [f'+{name}' for name in change.added] + [f'-{name}' for name in change.removed]
        _echo(f'{change.message_id}  {subject}  {" ".join(labels)}')
        for draft in change.drafts:
            _echo(f'draft: {draft.body}', indent='    ')
    _echo(f'Run ID: {trace.run_id}')

    if run.result.status != 'end_turn':
        typer.echo(f'The run stopped early: {run.result.status}', err=True)
        raise typer.Exit(code=1)
