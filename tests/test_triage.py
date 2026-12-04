"""`email-agent triage`: a real triage of the fixture mailbox with the configured model (#15).

Seam 1 runs the command in-process, with the model factory swapped for a scripted model.
Errors that need no model run the installed command as a subprocess.
"""

import os
import re
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

import pytest
from typer.testing import CliRunner

from email_agent.cli import app
from email_agent.mail import Draft, FixtureProvider
from email_agent.model import (
    AssistantMessage,
    ModelRateLimitError,
    ModelReply,
    ModelRequest,
    ScriptedModelClient,
    ScriptExhaustedError,
    StopReason,
    ToolCall,
    Usage,
    UserMessage,
)
from email_agent.prompts import TRIAGE_SYSTEM_PROMPT, TRIAGE_TASK
from email_agent.router import Destination, ModelRouter
from email_agent.tools import MAIL_TOOLS
from email_agent.trace import read_trace, start_run
from email_agent.triage import MessageChange, mailbox_changes, run_triage

LUNCH = '19a8f3c2b1d04e01'  # unread messages in the contract mailbox, with their subjects
BUILD = '19a80b17c3f25b02'
INVOICE = '19a84d6b9e1c7a03'
SAM = '19a83c5d7e9f1a07'
SUBJECTS = {
    LUNCH: 'Re: Lunch on Thursday?',
    BUILD: 'Build failed on main',
    INVOICE: 'Invoice 1042 for November',
}
HOLDING_REPLY = "Thanks Bob, I'll look at the invoice and get back to you."
SUMMARY = 'Re: Lunch on Thursday? | starred, marked read | Alice is waiting on an answer'
REPO = Path(__file__).parent.parent
EXAMPLE = REPO / 'examples' / 'config.toml'
SECRET = 'sk-ant-api03-pasted-by-mistake'


class CloudScript(ScriptedModelClient):
    """A scripted model that says it is a cloud model, as the Claude client does."""

    destination: Destination = 'cloud'


class RateLimitedAfter(CloudScript):
    """A cloud model that replies as scripted, then fails as Claude does when rate-limited."""

    def complete(self, request: ModelRequest) -> ModelReply:
        try:
            return super().complete(request)
        except ScriptExhaustedError:
            raise ModelRateLimitError(
                'Claude API error 429: slow down (request ID req_429)'
            ) from None


def call(id: str, name: str, **arguments) -> ToolCall:
    return ToolCall(id=id, name=name, arguments={'reason': 'Triage.', **arguments})


def wants(*calls: ToolCall) -> ModelReply:
    return ModelReply(
        AssistantMessage(text='', tool_calls=calls), StopReason.TOOL_USE, Usage(100, 20)
    )


def says(text: str, stop_reason: StopReason = StopReason.END_TURN) -> ModelReply:
    return ModelReply(AssistantMessage(text=text), stop_reason, Usage(100, 20))


TRIAGE_SCRIPT = (
    wants(call('c1', 'fetch_unread_emails')),
    wants(
        call('c2', 'star_email', message_id=LUNCH),
        call('c3', 'mark_as_read', message_id=LUNCH),
    ),
    wants(call('c4', 'archive_email', message_id=BUILD)),
    wants(
        call('c5', 'apply_label', message_id=INVOICE, label_name='Finance'),
        call('c6', 'draft_reply', message_id=INVOICE, body=HOLDING_REPLY),
    ),
    says(SUMMARY),
)


@pytest.fixture
def config_file(contract_mailbox, tmp_path) -> Path:
    path = tmp_path / 'config.toml'
    path.write_text(
        f"[mail]\nprovider = 'fixture'\npath = '{contract_mailbox}'\n\n"
        "[models.agent]\nprovider = 'claude'\nmodel = 'claude-haiku-5-5'\n",
        encoding='utf-8',
    )
    return path


@pytest.fixture
def triage(config_file, tmp_path, monkeypatch):
    """Run `email-agent triage` in-process, with `model` standing in for Claude."""

    def run(model, *args: str):
        monkeypatch.setattr('email_agent.cli.make_model_client', lambda config: model)
        trace_dir = str(tmp_path / 'traces')
        return CliRunner().invoke(
            app, ['triage', '--config', str(config_file), '--trace-dir', trace_dir, *args]
        )

    return run


def printed_run_id(output: str) -> str:
    # Anchored: a summary or draft that mentions "Run ID: x" mid-line isn't the run ID.
    found = re.search(r'^Run ID: (\S+)$', output, re.MULTILINE)
    assert found, f'no run ID in:\n{output}'
    return found.group(1)


def line_with(text: str, output: str) -> str:
    lines = [line for line in output.splitlines() if text in line]
    assert len(lines) == 1, f'expected one line with {text!r} in:\n{output}'
    return lines[0]


# --- Seam 1: the command, end to end, with a scripted model ---


def test_triage_prints_the_summary_the_changes_and_the_run_id(triage, tmp_path):
    model = CloudScript(TRIAGE_SCRIPT)

    result = triage(model)

    assert result.exit_code == 0, result.output
    out = result.stdout
    assert SUMMARY in out  # the model's own summary, one line per message
    lunch = line_with(LUNCH, out)
    assert SUBJECTS[LUNCH] in lunch and '+STARRED' in lunch and '-UNREAD' in lunch
    build = line_with(BUILD, out)
    assert SUBJECTS[BUILD] in build and '-INBOX' in build
    invoice = line_with(INVOICE, out)
    assert SUBJECTS[INVOICE] in invoice and '+Finance' in invoice
    draft = line_with(HOLDING_REPLY, out)
    assert 'draft' in draft.lower()
    lines = out.splitlines()
    assert lines[lines.index(invoice) + 1] == draft  # right under its message
    assert SAM not in out  # unchanged messages aren't listed
    assert 'No changes' not in out
    run_id = printed_run_id(out)
    assert out.index(SUMMARY) < out.index(lunch) < out.index(f'Run ID: {run_id}')


def test_the_printed_run_id_opens_the_runs_trace(triage, tmp_path):
    result = triage(CloudScript(TRIAGE_SCRIPT))
    run_id = printed_run_id(result.stdout)

    shown = CliRunner().invoke(app, ['trace', run_id, '--trace-dir', str(tmp_path / 'traces')])

    assert shown.exit_code == 0, shown.output
    assert 'run_finished' in shown.stdout


def test_the_run_uses_the_triage_prompt_and_is_routed_as_synthetic(triage, tmp_path):
    model = CloudScript(TRIAGE_SCRIPT)

    result = triage(model)

    first = model.requests[0]
    assert first.system == TRIAGE_SYSTEM_PROMPT
    assert first.messages[0] == UserMessage(TRIAGE_TASK)
    events = read_trace(tmp_path / 'traces', printed_run_id(result.stdout))
    tags = {e.payload['tag'] for e in events if e.type == 'model_request'}
    assert tags == {'synthetic'}  # fixture mail may go to the cloud model


def test_a_multi_line_draft_is_shown_whole_under_its_message(triage):
    body = 'Hi Bob,\n\nThanks for the invoice.\nI will follow up.'
    model = CloudScript(
        [wants(call('c1', 'draft_reply', message_id=INVOICE, body=body)), says('Done.')]
    )

    result = triage(model)

    assert result.exit_code == 0, result.output
    out = result.stdout
    invoice = line_with(INVOICE, out)  # a draft is a change, even with no label change
    assert 'draft' in line_with('Hi Bob,', out).lower()
    for text in ('Thanks for the invoice.', 'I will follow up.'):
        line = line_with(text, out)
        assert line.startswith(' ')  # indented, so it reads as part of the draft
        assert out.index(invoice) < out.index(line) < out.index('Run ID:')


def test_a_message_with_no_subject_says_so(triage):
    model = CloudScript([wants(call('c1', 'star_email', message_id=SAM)), says('Done.')])

    result = triage(model)

    assert result.exit_code == 0, result.output
    assert '(no subject)' in line_with(SAM, result.stdout)


def test_a_run_that_changes_nothing_says_so(triage):
    result = triage(CloudScript([says('Nothing needed doing.')]))

    assert result.exit_code == 0, result.output
    assert 'No changes' in result.stdout
    printed_run_id(result.stdout)


def test_a_run_that_stops_early_says_why_and_fails(triage):
    model = CloudScript(
        [
            wants(call('c1', 'star_email', message_id=LUNCH)),
            says('Lunch: starred | and then', StopReason.MAX_TOKENS),
        ]
    )

    result = triage(model)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert 'max_tokens' in result.output
    assert '+STARRED' in line_with(LUNCH, result.stdout)  # what it did is still shown
    printed_run_id(result.stdout)


def test_real_email_with_only_a_cloud_model_is_refused_before_any_request(
    triage, contract_mailbox, monkeypatch
):
    mailbox = FixtureProvider(contract_mailbox)
    mailbox.data_origin = 'email_content'  # as a real mailbox's data is
    before = mailbox.snapshot()
    monkeypatch.setattr('email_agent.cli.open_mailbox', lambda config: mailbox)
    model = CloudScript(TRIAGE_SCRIPT)

    result = triage(model)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert 'email_content' in result.stderr
    assert model.requests == []
    assert mailbox.snapshot() == before and mailbox.list_drafts() == []


def test_a_model_failure_mid_run_says_what_happened_and_keeps_the_trace(triage, tmp_path):
    model = RateLimitedAfter([wants(call('c1', 'star_email', message_id=LUNCH))])

    result = triage(model)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert 'slow down' in result.stderr and 'req_429' in result.stderr
    events = read_trace(tmp_path / 'traces', printed_run_id(result.output))
    assert [e.type for e in events] == [  # what was done before the failure is kept
        'model_request',
        'model_reply',
        'tool_call',
        'tool_output',
        'model_request',
    ]


def test_the_prompt_names_exactly_the_mail_tools():
    # A renamed, added or removed tool must not drift out of step with the prompt. Whole
    # snake_case words, since read_email is also part of fetch_unread_emails.
    named = set(re.findall(r'\b[a-z]+(?:_[a-z]+)+\b', TRIAGE_SYSTEM_PROMPT))
    assert named == {t.name for t in MAIL_TOOLS}


# --- errors before any model is involved: the installed command ---


def script() -> str:
    found = shutil.which('email-agent', path=sysconfig.get_path('scripts'))
    assert found, 'console script `email-agent` is not installed in this environment'
    return found


def run_cli(*args: str) -> subprocess.CompletedProcess[str]:
    """Run the installed command, with no API key in its environment: never a real call.

    Also without the variables that make typer color its output even into a pipe (CI sets
    GITHUB_ACTIONS), so its usage errors read as plain text.
    """
    dropped = {'GITHUB_ACTIONS', 'FORCE_COLOR', 'PY_COLORS'}
    env = {
        k: v for k, v in os.environ.items() if not k.startswith('ANTHROPIC_') and k not in dropped
    }
    return subprocess.run([script(), *args], capture_output=True, text=True, timeout=60, env=env)


def test_triage_needs_a_config():
    result = run_cli('triage')

    assert result.returncode == 2
    assert '--config' in result.stderr


def test_a_missing_config_is_a_short_error(tmp_path):
    path = tmp_path / 'nowhere.toml'

    result = run_cli('triage', '--config', str(path))

    assert result.returncode == 1
    assert str(path) in result.stderr
    assert 'Traceback' not in result.stderr


def test_a_key_pasted_into_the_config_is_never_printed(config_file):
    config_file.write_text(
        config_file.read_text().replace("model = '", f"api_key = '{SECRET}'\nmodel = '"),
        encoding='utf-8',
    )

    result = run_cli('triage', '--config', str(config_file))

    assert result.returncode == 1
    assert 'models.agent.api_key' in result.stderr
    assert SECRET not in result.stdout + result.stderr
    assert 'Traceback' not in result.stderr


def test_a_missing_api_key_is_a_short_error_and_starts_no_run(tmp_path, monkeypatch):
    # In-process, with the real model factory: a subprocess would spend seconds importing the SDK.
    monkeypatch.delenv('ANTHROPIC_API_KEY', raising=False)
    trace_dir = tmp_path / 'traces'

    result = CliRunner().invoke(
        app, ['triage', '--config', str(EXAMPLE), '--trace-dir', str(trace_dir)]
    )

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert 'ANTHROPIC_API_KEY' in result.stderr
    assert not trace_dir.exists()


def test_the_cli_starts_without_loading_the_sdk():
    # The SDK takes seconds to import; inbox, show and trace never need it.
    code = 'import sys, email_agent.cli; print("anthropic" in sys.modules)'
    result = subprocess.run([sys.executable, '-c', code], capture_output=True, text=True)

    assert (result.returncode, result.stdout.strip()) == (0, 'False'), result.stderr


# --- the pieces #16's eval will reuse ---


def test_run_triage_reports_only_what_this_run_changed(contract_mailbox, tmp_path):
    mailbox = FixtureProvider(contract_mailbox)
    mailbox.star(SAM)  # before the run: not this run's doing
    mailbox.create_draft(SAM, 'An older draft.')
    model = CloudScript([wants(call('c1', 'star_email', message_id=LUNCH)), says('Done.')])

    run = run_triage(mailbox, ModelRouter({'cloud': model}), start_run(tmp_path))

    assert (run.result.status, run.result.text) == ('end_turn', 'Done.')
    assert run.changes == [MessageChange(LUNCH, added=('STARRED',), removed=(), drafts=())]
    assert model.requests[0].system == TRIAGE_SYSTEM_PROMPT


def test_changes_list_each_changed_message_once_in_mailbox_order():
    before = {
        'a': frozenset({'INBOX', 'UNREAD'}),
        'b': frozenset({'INBOX'}),
        'c': frozenset({'INBOX'}),
    }
    after = {
        'a': frozenset({'INBOX', 'STARRED', 'Finance'}),
        'b': frozenset({'INBOX'}),
        'c': frozenset({'INBOX'}),
    }
    first = Draft(id='d1', thread_id='t3', in_reply_to='c', body='Thanks.')
    second = Draft(id='d2', thread_id='t3', in_reply_to='c', body='Also: got it.')

    changes = mailbox_changes(before, after, [first, second])

    assert changes == [
        MessageChange('a', added=('Finance', 'STARRED'), removed=('UNREAD',), drafts=()),
        MessageChange('c', added=(), removed=(), drafts=(first, second)),
    ]


def test_no_changes_is_an_empty_list():
    labels = {'a': frozenset({'INBOX'})}

    assert mailbox_changes(labels, dict(labels), []) == []
