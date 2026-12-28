"""Command-line entry point for email-agent."""

import json
import re
import shlex
import sys
import textwrap
import unicodedata
from collections.abc import Callable
from datetime import UTC, datetime, timedelta
from importlib import metadata
from pathlib import Path
from typing import Annotated

import typer

from email_agent.config import ConfigError, load_config, make_model_client, open_mailbox
from email_agent.mail import FixtureProvider, MailProvider, MessageNotFoundError
from email_agent.memory import (
    MemoryChange,
    MemoryStore,
    NotAMemoryStoreError,
    RecordNotFoundError,
)
from email_agent.memory_writer import has_answers, learn_rules, writer_credit
from email_agent.model import ModelError
from email_agent.router import ModelRouter, RoutingError
from email_agent.trace import (
    RunNotFoundError,
    Trace,
    TraceEvent,
    prune_runs,
    read_trace,
    run_started_at,
    start_run,
)
from email_agent.triage import run_triage
from email_agent.user import Question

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


def _echo(text: str = '', indent: str = '', err: bool = False) -> None:
    """Print command output, escaped (see `_printable`), each line indented.

    Indenting after escaping means only a newline can start a line. Prints to stdout,
    or to stderr with `err`.
    """
    typer.echo(textwrap.indent(_printable(text), indent), err=err)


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


trace_app = typer.Typer(no_args_is_help=True, help='Show or prune run traces.')
app.add_typer(trace_app, name='trace')


def _now() -> datetime:
    """The current time in UTC. Tests replace it, so they never depend on the real clock."""
    return datetime.now(UTC)


def _parse_age(text: str) -> timedelta:
    """Read an age such as '30d' or '12h': a whole number from 1 to 999999999, then d or h.

    Nine digits keep every age within what a timedelta can hold.
    """
    match = re.fullmatch(r'([0-9]{1,9})([dh])', text)
    if match is None or int(match[1]) < 1:
        raise typer.BadParameter('use a whole number of days or hours, such as 30d or 12h.')
    number, unit = int(match[1]), match[2]
    return timedelta(days=number) if unit == 'd' else timedelta(hours=number)


@trace_app.command('show')
def trace_show(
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


@trace_app.command('prune')
def trace_prune(
    older_than: Annotated[
        timedelta,
        typer.Option(
            '--older-than',
            parser=_parse_age,
            metavar='AGE',
            help='Delete runs that started longer ago than this, such as 30d or 12h.',
        ),
    ],
    dry_run: Annotated[
        bool,
        typer.Option('--dry-run', help='List the runs that would be deleted; delete nothing.'),
    ] = False,
    trace_dir: Annotated[
        Path,
        typer.Option('--trace-dir', help='Prune runs in this directory.'),
    ] = Path('traces'),
) -> None:
    """Delete whole runs that started longer ago than --older-than."""
    runs = prune_runs(trace_dir, older_than, now=_now(), dry_run=dry_run)
    noun = 'run' if len(runs) == 1 else 'runs'
    if dry_run:
        for run_id in runs:
            _echo(run_id)
        _echo(f'Would delete {len(runs)} {noun}.')
    else:
        _echo(f'Deleted {len(runs)} {noun}.')


memory_app = typer.Typer(
    no_args_is_help=True,
    help='Add, list, edit or delete what the agent remembers, and show its change log.',
)
app.add_typer(memory_app, name='memory')


def _open_memory(config_path: Path) -> MemoryStore:
    """Open the memory store the run config names, or exit with the config's error."""
    try:
        return MemoryStore(load_config(config_path).memory.path)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None


@memory_app.command('add')
def memory_add(
    text: Annotated[str, typer.Argument(help='The rule, in your own words.')],
    config_path: Annotated[
        Path,
        typer.Option('--config', help='The run config: where memory is kept.'),
    ],
) -> None:
    """Add a rule for the agent to follow, and print its ID."""
    if not text.strip():
        raise typer.BadParameter('a rule needs some text.', param_hint="'TEXT'")
    store = _open_memory(config_path)
    try:
        record = store.add(
            type='rule',
            text=text.strip(),
            source='user_direct',
            origin='public',  # typed by you, from no mailbox: it never restricts routing
            why='Added with memory add.',
            by='memory add',
        )
    except NotAMemoryStoreError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None
    _echo(f'Added rule {record.id}.')


@memory_app.command('list')
def memory_list(
    config_path: Annotated[
        Path,
        typer.Option('--config', help='The run config: where memory is kept.'),
    ],
) -> None:
    """List every record, oldest first: its ID, type, source, then its text."""
    store = _open_memory(config_path)
    try:
        records = store.records()
    except NotAMemoryStoreError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None
    if not records:
        _echo('No records.')
    for record in records:
        first, _, rest = record.text.partition('\n')
        _echo(f'{record.id}  {record.type}  {record.source}  {first}')
        if rest:
            # Indented, so a record's text can't pose as another record.
            _echo(rest, indent='    ')


def _echo_field(label: str, text: str) -> None:
    """Print `label: text` under a heading. A text's later lines go deeper, so none can
    pose as another field or heading."""
    first, _, rest = text.partition('\n')
    _echo(f'{label}: {first}', indent='    ')
    if rest:
        _echo(rest, indent='        ')


def _change_record(record_id: int, change: Callable[[], MemoryChange]) -> MemoryChange:
    """Make one change to a record, or exit with a short error."""
    try:
        return change()
    except NotAMemoryStoreError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None
    except RecordNotFoundError:
        typer.echo(f'No record {record_id}.', err=True)
        raise typer.Exit(code=1) from None


@memory_app.command('edit')
def memory_edit(
    record_id: Annotated[int, typer.Argument(help="The record's ID, as memory list shows it.")],
    text: Annotated[str, typer.Argument(help='Its new text.')],
    config_path: Annotated[
        Path,
        typer.Option('--config', help='The run config: where memory is kept.'),
    ],
) -> None:
    """Replace a record's text, and print it before and after."""
    if not text.strip():
        raise typer.BadParameter('a record needs some text.', param_hint="'TEXT'")
    store = _open_memory(config_path)
    change = _change_record(
        record_id,
        lambda: store.update(
            record_id, text=text.strip(), why='Edited with memory edit.', by='memory edit'
        ),
    )
    assert change.before is not None and change.after is not None
    _echo(f'Edited {change.before.type} {record_id}.')
    _echo_field('before', change.before.text)
    _echo_field('after', change.after.text)


@memory_app.command('delete')
def memory_delete(
    record_id: Annotated[int, typer.Argument(help="The record's ID, as memory list shows it.")],
    config_path: Annotated[
        Path,
        typer.Option('--config', help='The run config: where memory is kept.'),
    ],
) -> None:
    """Delete a record, and print what it said."""
    store = _open_memory(config_path)
    change = _change_record(
        record_id,
        lambda: store.delete(record_id, why='Deleted with memory delete.', by='memory delete'),
    )
    assert change.before is not None
    _echo(f'Deleted {change.before.type} {record_id}.')
    _echo_field('before', change.before.text)


@memory_app.command('log')
def memory_log(
    config_path: Annotated[
        Path,
        typer.Option('--config', help='The run config: where memory is kept.'),
    ],
) -> None:
    """Show every change to memory, newest first: when, what, by whom, why, and the
    record's text before and after."""
    store = _open_memory(config_path)
    try:
        changes = store.changes()
    except NotAMemoryStoreError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None
    if not changes:
        _echo('No changes.')
    for change in reversed(changes):
        record = change.after or change.before
        assert record is not None  # a change has a record before it, after it, or both
        _echo(f'{change.at}  {change.action} {record.type} {change.record_id}  by {change.by}')
        _echo_field('why', change.why)
        if change.before is not None:
            _echo_field('before', change.before.text)
        if change.after is not None:
            _echo_field('after', change.after.text)


def _stdin_is_terminal() -> bool:
    """Whether stdin is a terminal, so someone may be there to answer. Tests replace it."""
    return sys.stdin.isatty()


class TerminalUser:
    """The user at the terminal, who answers the agent's questions by typing a line.

    Questions go to stderr, like any prompt: they're seen even when the report on
    stdout goes to a file, and stdout stays the report. With no terminal (cron, a
    pipe), no one is there: each question gets no answer, and nothing is printed or
    read, so the run never waits, and piped text is never taken for an answer.
    """

    def answer(self, question: Question) -> str | None:
        """Show the question under its message's sender and subject, then read one line.

        Returns the line with surrounding whitespace removed, or None at end of input.
        """
        if not _stdin_is_terminal():
            return None
        _echo(f'The agent has a question about a message from {question.sender}', err=True)
        _echo(f'Subject: {question.subject or "(no subject)"}', err=True)
        # Indented, so the model's words can't pose as a change or the run ID.
        _echo(question.text, indent='    ', err=True)
        typer.echo('Your answer: ', nl=False, err=True)
        line = sys.stdin.readline()
        if not line:  # end of input, such as Ctrl-D
            typer.echo(err=True)
            return None
        return line.strip()


@app.command()
def triage(
    config_path: Annotated[
        Path,
        typer.Option('--config', help='The run config: which mailbox, model, and memory.'),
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
        memory = MemoryStore(config.memory.path)
        memory.records()  # a file that isn't a memory store stops the run before any request
        client = make_model_client(config.models.agent)
        writer = make_model_client(config.models.memory_writer)
    except (ConfigError, ModelError, NotAMemoryStoreError) as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None

    trace = start_run(trace_dir)
    try:
        run = run_triage(
            mailbox,
            ModelRouter({client.destination: client}),
            trace,
            TerminalUser(),
            memory,
            search_limit=config.memory.search_limit,
        )
    except (RoutingError, ModelError) as e:
        # Either can stop a run part-way, so the run ID leads to how far it got. Routing
        # refuses data from real email, in the mailbox or found in memory, with only a
        # cloud model.
        typer.echo(str(e), err=True)
        typer.echo(f'Run ID: {trace.run_id}', err=True)
        # The writer doesn't run after a failed run, so its answers wait for memory learn.
        if has_answers(read_trace(trace_dir, trace.run_id)):
            command = _learn_command(trace.run_id, config_path, trace_dir)
            typer.echo(f'Learn from your answers later with: {command}', err=True)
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

    # Your answers become rules, even if the run stopped early: they're yours either way.
    learned, learning_error = _learn(
        read_trace(trace_dir, trace.run_id),
        trace.run_id,
        ModelRouter({writer.destination: writer}),
        memory,
        trace,
        config.memory.search_limit,
    )
    _echo_learned(learned)
    if learning_error is None:
        _echo_dropped(trace_dir, trace.run_id, config_path)
    _echo(f'Run ID: {trace.run_id}')

    if run.result.status != 'end_turn':
        typer.echo(f'The run stopped early: {run.result.status}', err=True)
    if learning_error is not None:
        _echo_learning_error(learning_error, learned, trace.run_id, config_path, trace_dir)
    if run.result.status != 'end_turn' or learning_error is not None:
        raise typer.Exit(code=1)


@memory_app.command('learn')
def memory_learn(
    run_id: Annotated[str, typer.Argument(help='ID of the run to learn from.')],
    config_path: Annotated[
        Path,
        typer.Option('--config', help='The run config: which model and memory.'),
    ],
    trace_dir: Annotated[
        Path,
        typer.Option('--trace-dir', help='Read the run from, and write this one to, here.'),
    ] = Path('traces'),
) -> None:
    """Learn rules from a past run's answers, such as a run that stopped before it could.

    A run already learned from changes nothing. The writer's requests go into a new
    run's trace, which names the run it learned from.
    """
    try:
        config = load_config(config_path)
    except ConfigError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None
    memory = MemoryStore(config.memory.path)
    try:
        # Exactly as start_run makes IDs: on a disk that ignores case, another case
        # would open the same trace, but not match the ID memory marked.
        if run_started_at(run_id) is None:
            raise RunNotFoundError(run_id)
        events = read_trace(trace_dir, run_id)
    except RunNotFoundError:
        typer.echo(f'Run {run_id} not found in {trace_dir}.', err=True)
        raise typer.Exit(code=1) from None
    try:
        learned_before = memory.has_learned_from(run_id)
    except NotAMemoryStoreError as e:  # stops it before any request
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None
    # Neither of these needs a model, so neither needs an API key, or makes a run.
    if learned_before:
        _echo(f'Already learned from run {run_id}: nothing changed.')
        return
    if not has_answers(events):
        _echo(f'Run {run_id} has no answers to learn from.')
        return
    try:
        writer = make_model_client(config.models.memory_writer)
    except ModelError as e:
        typer.echo(str(e), err=True)
        raise typer.Exit(code=1) from None

    trace = start_run(trace_dir)
    trace.append('memory_learn', {'run_id': run_id})
    router = ModelRouter({writer.destination: writer})
    learned, error = _learn(events, run_id, router, memory, trace, config.memory.search_limit)
    _echo_learned(learned)
    if error is None:
        _echo_dropped(trace_dir, trace.run_id, config_path)
    if not learned and error is None:
        # It finished, but nothing came of the answers: no lasting preference, every
        # rule rejected, or memory already said it.
        _echo('No rules were learned.')
    _echo(f'Run ID: {trace.run_id}')
    if error is not None:
        _echo_learning_error(error, learned, run_id, config_path, trace_dir)
        raise typer.Exit(code=1)


def _learn(
    events: list[TraceEvent],
    run_id: str,
    router: ModelRouter,
    memory: MemoryStore,
    trace: Trace,
    search_limit: int,
) -> tuple[list[MemoryChange], RoutingError | ModelError | None]:
    """Run the memory writer on run `run_id`'s events: the changes it made, and its error."""
    logged = len(memory.changes())
    try:
        learned = learn_rules(
            events,
            run_id=run_id,
            router=router,
            memory=memory,
            trace=trace,
            search_limit=search_limit,
        )
    except (RoutingError, ModelError) as e:
        # If the writer's second call fails, the rules it added before that call are
        # stored but not returned, so they come from the change log: only those credited
        # to this run, as memory edit, or a writer this one waited for, may have changed
        # memory meanwhile (#55).
        mine = writer_credit(run_id)
        return [c for c in memory.changes()[logged:] if c.by == mine], e
    return learned, None


def _echo_learned(learned: list[MemoryChange]) -> None:
    """Print each change the memory writer made, one line per rule."""
    for change in learned:
        # An added or updated rule is shown as it is now, a deleted one as it was.
        record = change.before if change.after is None else change.after
        assert record is not None  # a change has a record before it, after it, or both
        first, _, rest = record.text.partition('\n')
        verb = {'add': 'Learned', 'update': 'Updated', 'delete': 'Deleted'}[change.action]
        _echo(f'{verb} rule {change.record_id}: {first}')
        if rest:
            # Indented, so a rule's text can't pose as a change or the run ID.
            _echo(rest, indent='    ')


def _echo_dropped(trace_dir: Path, run_id: str, config_path: Path) -> None:
    """Print each rule the memory writer dropped, and why, from run `run_id`'s trace.

    Only once the writer has finished: the run then counts as learned from, so memory
    learn won't bring them back, and a rule you want, you add yourself. A writer that
    failed leaves the run to try again, which may keep them.
    """
    # A rejection without a rule lost none: a second operation for a candidate, or a
    # reply the writer couldn't use, which the error reports.
    dropped = [
        e.payload
        for e in read_trace(trace_dir, run_id)
        if e.type == 'memory_rejected' and 'rule' in e.payload
    ]
    for rejection in dropped:
        first, _, rest = rejection['rule']['rule'].partition('\n')
        _echo(f'Rule not saved: {first}')
        if rest:
            # Indented, so the model's words can't pose as another line.
            _echo(rest, indent='    ')
        _echo(f'Why: {rejection["reason"]}', indent='    ')
    if dropped:
        command = f"email-agent memory add '<rule>' --config {shlex.quote(str(config_path))}"
        _echo(f'To keep one, add it with: {command}')


def _echo_learning_error(
    error: Exception,
    learned: list[MemoryChange],
    run_id: str,
    config_path: Path,
    trace_dir: Path,
) -> None:
    """Say the writer failed, and how to try again: the run isn't marked learned from."""
    # Escaped: a reply the writer couldn't use is quoted in the error.
    if learned:
        _echo(f'Not every rule from your answers was learned: {error}', err=True)
    else:
        _echo(f'No rules were learned from your answers: {error}', err=True)
    _echo(f'To try again later: {_learn_command(run_id, config_path, trace_dir)}', err=True)


def _learn_command(run_id: str, config_path: Path, trace_dir: Path) -> str:
    """The memory learn command for this run, quoted so it can be pasted into a shell."""
    args = [run_id, '--config', str(config_path), '--trace-dir', str(trace_dir)]
    return 'email-agent memory learn ' + shlex.join(args)
