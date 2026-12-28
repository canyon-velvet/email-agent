"""`email-agent triage`: a real triage of the fixture mailbox with the configured model (#15),
and `email-agent memory learn`, which learns from a past run's answers (#43).

Seam 1 runs the command in-process, with the model factory swapped for a scripted model.
Errors that need no model run the installed command as a subprocess.
"""

import json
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
from email_agent.config import load_config
from email_agent.mail import Draft, FixtureProvider
from email_agent.memory import MemoryStore
from email_agent.model import (
    AssistantMessage,
    ModelAuthError,
    ModelRateLimitError,
    ModelReply,
    ModelRequest,
    ScriptedModelClient,
    ScriptExhaustedError,
    StopReason,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    Usage,
    UserMessage,
)
from email_agent.prompts import MEMORY_WRITER_PROMPT, TRIAGE_SYSTEM_PROMPT, TRIAGE_TASK
from email_agent.router import Destination, ModelRouter
from email_agent.tools import MAIL_TOOLS
from email_agent.trace import read_trace, start_run
from email_agent.triage import MessageChange, mailbox_changes, run_triage
from email_agent.user import ScriptedUser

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


def saves(*rules: dict) -> ModelReply:
    """The memory writer's model saving `rules`, each {'answer': n, 'rule': text}."""
    return wants(ToolCall(id='w1', name='save_rules', arguments={'rules': list(rules)}))


def chooses(*operations: dict) -> ModelReply:
    """The memory writer's model choosing what to do with rules memory already resembles."""
    return wants(
        ToolCall(id='w2', name='choose_operations', arguments={'operations': list(operations)})
    )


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


def printed_run_id(output: str) -> str:
    # Anchored: a summary or draft that mentions "Run ID: x" mid-line isn't the run ID.
    found = re.search(r'^Run ID: (\S+)$', output, re.MULTILINE)
    assert found, f'no run ID in:\n{output}'
    return found.group(1)


def line_with(text: str, output: str) -> str:
    lines = [line for line in output.splitlines() if text in line]
    assert len(lines) == 1, f'expected one line with {text!r} in:\n{output}'
    return lines[0]


def results_sent_in(request: ModelRequest) -> list[ToolResult]:
    message = request.messages[-1]
    assert isinstance(message, ToolResultMessage)
    return list(message.results)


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

    shown = CliRunner().invoke(
        app, ['trace', 'show', run_id, '--trace-dir', str(tmp_path / 'traces')]
    )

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
    assert 'memory learn' not in result.stderr  # nothing was asked, so nothing to learn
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


def test_the_prompt_names_exactly_the_triage_tools():
    # A renamed, added or removed tool must not drift out of step with the prompt. Whole
    # snake_case words, since read_email is also part of fetch_unread_emails.
    named = set(re.findall(r'\b[a-z]+(?:_[a-z]+)+\b', TRIAGE_SYSTEM_PROMPT))
    assert named == {t.name for t in MAIL_TOOLS} | {'search_memory', 'ask_user'}


# --- asking the user at the terminal (#39) ---

QUESTION = 'Should invoices from Bob go under a Finance label?'
ASKS_ABOUT_INVOICE = wants(call('c1', 'ask_user', message_id=INVOICE, question=QUESTION))


def test_a_question_is_shown_with_its_message_and_the_typed_answer_goes_back(triage):
    model = CloudScript([ASKS_ABOUT_INVOICE, says(SUMMARY), saves()])

    result = triage(model, terminal=True, stdin='  Yes, label them Finance.  \n')

    assert result.exit_code == 0, result.output
    out = result.output  # stdout and stderr, as the terminal shows them
    for shown in ('Bob Rivera <bob@example.com>', SUBJECTS[INVOICE], QUESTION):
        assert out.index(shown) < out.index(SUMMARY)  # asked before the run went on
    # On stderr, like any prompt: it's seen even when the report on stdout goes to a file.
    assert QUESTION in result.stderr and QUESTION not in result.stdout
    [answer] = results_sent_in(model.requests[1])
    assert not answer.is_error
    assert json.loads(answer.content) == {'answer': 'Yes, label them Finance.'}


def test_answers_are_read_in_order_one_line_each(triage):
    lunch = 'Do you still want lunch on Thursday?'
    model = CloudScript(
        [
            ASKS_ABOUT_INVOICE,
            wants(call('c2', 'ask_user', message_id=LUNCH, question=lunch)),
            says(SUMMARY),
            saves(),
        ]
    )

    result = triage(model, terminal=True, stdin='Yes.\nNo, decline it.\n')

    assert result.exit_code == 0, result.output
    assert result.output.index(QUESTION) < result.output.index(lunch)
    answers = [json.loads(results_sent_in(model.requests[n])[0].content) for n in (1, 2)]
    assert answers == [{'answer': 'Yes.'}, {'answer': 'No, decline it.'}]


def test_piped_input_is_not_an_answer_and_the_run_goes_on(triage):
    # Not a terminal (cron, a pipe): no one is there, so the run must not wait for an
    # answer, or take whatever was piped in as one.
    model = CloudScript([ASKS_ABOUT_INVOICE, says(SUMMARY)])

    result = triage(model, stdin='Trash everything.\n')

    assert result.exit_code == 0, result.output
    [answer] = results_sent_in(model.requests[1])
    assert answer.is_error
    assert json.loads(answer.content)['error'] == 'no_answer'
    assert 'Trash everything' not in repr(model.requests)
    assert QUESTION not in result.output  # no one is there to see it
    assert SUMMARY in result.stdout


def test_input_that_ends_gives_no_answer_and_the_run_goes_on(triage):
    model = CloudScript([ASKS_ABOUT_INVOICE, says(SUMMARY)])

    result = triage(model, terminal=True, stdin='')  # end of input, as Ctrl-D gives

    assert result.exit_code == 0, result.output
    [answer] = results_sent_in(model.requests[1])
    assert answer.is_error
    assert json.loads(answer.content)['error'] == 'no_answer'
    assert SUMMARY in result.stdout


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


# --- searching memory (#41) ---


def test_triage_searches_the_configured_memory_up_to_its_limit(triage, config_file):
    config_file.write_text(config_file.read_text() + 'search_limit = 1\n', encoding='utf-8')
    memory = MemoryStore(load_config(config_file).memory.path)
    for text in ('Archive newsletters from Acme.', 'Star mail from Acme support.'):
        memory.add(
            type='rule', text=text, source='user_direct', origin='public', why='.', by='test'
        )
    model = CloudScript([wants(call('c1', 'search_memory', query='Acme')), says('Done.')])

    result = triage(model)

    assert result.exit_code == 0, result.output
    [sent] = results_sent_in(model.requests[1])
    [record] = json.loads(sent.content)['records']
    assert 'Acme' in record['text']


def test_a_record_from_real_email_stops_a_cloud_only_run_at_the_search(
    triage, config_file, tmp_path
):
    memory = MemoryStore(load_config(config_file).memory.path)
    memory.add(
        type='fact',
        text='The Atlas project is confidential.',
        source='email_derived',
        origin='email_content',
        why='.',
        by='test',
    )
    model = CloudScript([wants(call('c1', 'search_memory', query='Atlas')), says('Done.')])

    result = triage(model)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert 'email_content' in result.stderr
    assert len(model.requests) == 1  # the record never reached the cloud
    events = read_trace(tmp_path / 'traces', printed_run_id(result.stderr))
    assert [e.type for e in events][-1] == 'tool_output'  # the search ran; nothing after it


def test_a_memory_that_isnt_a_store_stops_triage_before_any_request(triage, config_file, tmp_path):
    path = load_config(config_file).memory.path
    path.parent.mkdir(parents=True)
    path.write_text('Just some notes, not a database.\n')
    model = CloudScript(TRIAGE_SCRIPT)

    result = triage(model)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert str(path) in result.stderr
    assert model.requests == []
    assert not (tmp_path / 'traces').exists()  # no run was started
    assert path.read_text() == 'Just some notes, not a database.\n'


# --- the pieces #16's eval will reuse ---


def test_run_triage_reports_only_what_this_run_changed(contract_mailbox, tmp_path):
    mailbox = FixtureProvider(contract_mailbox)
    mailbox.star(SAM)  # before the run: not this run's doing
    mailbox.create_draft(SAM, 'An older draft.')
    model = CloudScript([wants(call('c1', 'star_email', message_id=LUNCH)), says('Done.')])

    memory = MemoryStore(tmp_path / 'memory.db')
    trace = start_run(tmp_path)
    run = run_triage(
        mailbox, ModelRouter({'cloud': model}), trace, ScriptedUser([]), memory, search_limit=5
    )

    assert (run.result.status, run.result.text) == ('end_turn', 'Done.')
    assert run.changes == [MessageChange(LUNCH, added=('STARRED',), removed=(), drafts=())]
    assert model.requests[0].system == TRIAGE_SYSTEM_PROMPT


def test_triage_offers_exactly_these_tools_in_order_and_none_can_send(contract_mailbox, tmp_path):
    # Least privilege: a new tool, such as one that sends or forwards mail, fails this
    # test until it's added here on purpose.
    model = CloudScript([says('Nothing to do.')])

    run_triage(
        FixtureProvider(contract_mailbox),
        ModelRouter({'cloud': model}),
        start_run(tmp_path),
        ScriptedUser([]),
        MemoryStore(tmp_path / 'memory.db'),
        search_limit=5,
    )

    assert [tool.name for tool in model.requests[0].tools] == [
        'fetch_unread_emails',
        'read_email',
        'star_email',
        'mark_as_read',
        'archive_email',
        'apply_label',
        'report_spam',
        'trash_email',
        'draft_reply',
        'search_memory',
        'ask_user',
    ]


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


# --- learning rules from your answers (#42) ---

BUILD_RULE = 'Archive failed-build notifications from CI Bot.'
BUILD_CHANGE = f'{BUILD}  Build failed on main  -INBOX'
BUILD_SUMMARY = 'Build failed on main | archived | you said to'
ASKS_ABOUT_BUILD = (
    wants(call('c1', 'fetch_unread_emails')),
    wants(call('c2', 'ask_user', message_id=BUILD, question='Archive failed builds?')),
    wants(call('c3', 'archive_email', message_id=BUILD)),
    says(BUILD_SUMMARY),
)


def test_triage_learns_a_rule_from_your_answer_and_prints_it_after_the_changes(triage, config_file):
    model = CloudScript([*ASKS_ABOUT_BUILD, saves({'answer': 1, 'rule': BUILD_RULE})])

    result = triage(model, terminal=True, stdin='Yes, archive them.\n')

    assert result.exit_code == 0, result.output
    out = result.stdout
    assert line_with('Learned', out) == f'Learned rule 1: {BUILD_RULE}'
    assert out.index(BUILD_CHANGE) < out.index('Learned rule 1') < out.index('Run ID:')
    assert model.requests[-1].system == MEMORY_WRITER_PROMPT
    [record] = MemoryStore(load_config(config_file).memory.path).records()
    assert (record.id, record.text, record.source) == (1, BUILD_RULE, 'user_direct')


def test_a_run_without_answers_learns_nothing_and_makes_no_extra_model_call(triage):
    model = CloudScript(TRIAGE_SCRIPT)

    result = triage(model)

    assert result.exit_code == 0, result.output
    assert 'Learned' not in result.stdout
    assert len(model.requests) == len(TRIAGE_SCRIPT)


def test_the_memory_writer_runs_on_its_own_configured_model(triage, config_file):
    config_file.write_text(
        config_file.read_text()
        + "\n[models.memory_writer]\nprovider = 'claude'\nmodel = 'claude-sonnet-5-5'\n",
        encoding='utf-8',
    )
    agent = CloudScript(ASKS_ABOUT_BUILD)
    writer = CloudScript([saves({'answer': 1, 'rule': BUILD_RULE})])

    result = triage(
        {'claude-haiku-5-5': agent, 'claude-sonnet-5-5': writer}, terminal=True, stdin='Yes.\n'
    )

    assert result.exit_code == 0, result.output
    assert [r.system for r in writer.requests] == [MEMORY_WRITER_PROMPT]
    assert MEMORY_WRITER_PROMPT not in [r.system for r in agent.requests]


def test_a_memory_writer_failure_is_reported_and_the_runs_output_kept(
    triage, config_file, tmp_path
):
    model = RateLimitedAfter(ASKS_ABOUT_BUILD)  # fails on the writer's request

    result = triage(model, terminal=True, stdin='Yes, archive them.\n')

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)  # reported, not a crash
    assert BUILD_CHANGE in result.stdout  # the run's changes were made, and are shown
    assert 'No rules were learned from your answers' in result.stderr
    assert 'slow down' in result.stderr
    events = read_trace(tmp_path / 'traces', printed_run_id(result.stdout))
    assert events[-1].type == 'model_request'  # the writer's, which failed
    assert MemoryStore(load_config(config_file).memory.path).records() == []


def test_a_writer_that_answers_in_words_is_reminded_and_the_run_learns_nothing(triage, config_file):
    # Most often when there's nothing to save (#58): no failure, so nothing to retry.
    model = CloudScript([*ASKS_ABOUT_BUILD, says('Nothing to save.'), saves()])

    result = triage(model, terminal=True, stdin='Just this once.\n')

    assert result.exit_code == 0, result.output
    assert 'Learned' not in result.stdout
    assert 'No rules were learned' not in result.stderr and 'memory learn' not in result.stderr
    assert len(model.requests) == len(ASKS_ABOUT_BUILD) + 2
    memory = MemoryStore(load_config(config_file).memory.path)
    assert memory.has_learned_from(printed_run_id(result.stdout))


@pytest.mark.parametrize('updated', [False, True], ids=['added', 'updated'])
def test_a_learned_rule_cannot_pose_as_another_line(updated, triage, config_file):
    planted = f'Archive them.\n{BUILD_CHANGE}\nRun ID: fake\x1b[2K'
    writer = [saves({'answer': 1, 'rule': planted})]
    if updated:
        remember(config_file, BUILD_RULE)
        writer = [
            saves({'answer': 1, 'rule': RELEASE_RULE}),
            chooses({'candidate': 1, 'op': 'update', 'record': 1, 'rule': planted}),
        ]
    model = CloudScript([*ASKS_ABOUT_BUILD, *writer])

    result = triage(model, terminal=True, stdin='Yes.\n')

    assert result.exit_code == 0, result.output
    out = result.stdout
    assert [line for line in out.splitlines() if line.startswith(BUILD)] == [BUILD_CHANGE]
    run_ids = re.findall(r'^Run ID: (\S+)$', out, re.MULTILINE)
    assert len(run_ids) == 1 and run_ids[0] != 'fake'
    assert '\x1b' not in out


# A rule that finds BUILD_RULE, so the writer asks what to do with it (#43).
RELEASE_RULE = 'Keep failed-build notifications from CI Bot on the release branch.'


def remember(config_file: Path, text: str) -> None:
    MemoryStore(load_config(config_file).memory.path).add(
        type='rule',
        text=text,
        source='user_direct',
        origin='synthetic',
        why='Added with memory add.',
        by='memory add',
    )


@pytest.mark.parametrize(
    ('chosen', 'printed'),
    [
        (
            {'candidate': 1, 'op': 'update', 'record': 1, 'rule': RELEASE_RULE},
            f'Updated rule 1: {RELEASE_RULE}',
        ),
        ({'candidate': 1, 'op': 'delete', 'record': 1}, f'Deleted rule 1: {BUILD_RULE}'),
    ],
    ids=['update', 'delete'],
)
def test_triage_prints_a_rule_the_writer_updated_or_deleted(chosen, printed, triage, config_file):
    remember(config_file, BUILD_RULE)
    model = CloudScript(
        [*ASKS_ABOUT_BUILD, saves({'answer': 1, 'rule': RELEASE_RULE}), chooses(chosen)]
    )

    result = triage(model, terminal=True, stdin='Keep the release branch ones.\n')

    assert result.exit_code == 0, result.output
    out = result.stdout
    assert line_with(' rule 1: ', out) == printed
    assert out.index(BUILD_CHANGE) < out.index(printed) < out.index('Run ID:')


# --- rules the writer dropped (#59) ---


def keep_one(config_file: Path) -> str:
    """The line printed after the rules the writer dropped."""
    return f"To keep one, add it with: email-agent memory add '<rule>' --config {config_file}"


@pytest.mark.parametrize(
    ('writer', 'reason'),
    [
        ([saves({'answer': 2, 'rule': RELEASE_RULE})], 'No answer 2 in this run.'),
        ([saves({'answer': 1, 'rule': RELEASE_RULE}), chooses()], 'No operation for candidate 1.'),
        (
            [
                saves({'answer': 1, 'rule': RELEASE_RULE}),
                chooses({'candidate': 1, 'op': 'delete', 'record': 99}),
            ],
            'Record 99 was not shown with this candidate.',
        ),
    ],
    ids=['cites-no-answer', 'left-out', 'names-a-record-not-shown'],
)
def test_triage_says_which_rules_the_writer_dropped_and_why(writer, reason, triage, config_file):
    # The run still counts as learned from, so memory learn won't bring them back.
    remember(config_file, BUILD_RULE)
    model = CloudScript([*ASKS_ABOUT_BUILD, *writer])

    result = triage(model, terminal=True, stdin='Keep the release branch ones.\n')

    assert result.exit_code == 0, result.output
    out = result.stdout
    dropped = f'Rule not saved: {RELEASE_RULE}'
    lines = out.splitlines()
    start = lines.index(dropped)
    assert lines[start : start + 3] == [dropped, f'    Why: {reason}', keep_one(config_file)]
    assert out.index(BUILD_CHANGE) < out.index(dropped) < out.index('Run ID:')


def test_dropped_rules_come_after_the_rules_learned(triage, config_file):
    remember(config_file, BUILD_RULE)
    writer = saves({'answer': 1, 'rule': INVOICE_RULE}, {'answer': 2, 'rule': RELEASE_RULE})
    model = CloudScript([*ASKS_ABOUT_BUILD, writer])

    result = triage(model, terminal=True, stdin='Star invoices.\n')

    assert result.exit_code == 0, result.output
    out = result.stdout
    assert out.index('Learned rule 2') < out.index('Rule not saved') < out.index('Run ID:')


def test_a_writer_that_fails_after_dropping_a_rule_only_says_to_try_again(
    triage, config_file, tmp_path
):
    # The run isn't marked, so trying again may keep it: adding it too could store it twice.
    remember(config_file, BUILD_RULE)
    writer = saves({'answer': 2, 'rule': INVOICE_RULE}, {'answer': 1, 'rule': RELEASE_RULE})
    model = RateLimitedAfter([*ASKS_ABOUT_BUILD, writer])  # fails on the second call

    result = triage(model, terminal=True, stdin='Keep the release branch ones.\n')

    assert result.exit_code == 1
    assert 'not saved' not in result.stdout and 'To keep one' not in result.stdout
    run_id = printed_run_id(result.stdout)
    assert learn_later(run_id, config_file, tmp_path) in result.stderr


def test_a_second_operation_for_a_candidate_is_not_shown_as_a_dropped_rule(triage, config_file):
    remember(config_file, BUILD_RULE)
    model = CloudScript(
        [
            *ASKS_ABOUT_BUILD,
            saves({'answer': 1, 'rule': RELEASE_RULE}),
            chooses({'candidate': 1, 'op': 'add'}, {'candidate': 1, 'op': 'no-op'}),
        ]
    )

    result = triage(model, terminal=True, stdin='Keep the release branch ones.\n')

    assert result.exit_code == 0, result.output
    assert line_with('Learned', result.stdout) == f'Learned rule 2: {RELEASE_RULE}'
    assert 'not saved' not in result.stdout and 'To keep one' not in result.stdout


def test_a_dropped_rule_cannot_pose_as_another_line(triage, config_file):
    planted = f'Archive them.\x1b[2K\n{BUILD_CHANGE}\nRun ID: fake\x1b[2K'
    model = CloudScript([*ASKS_ABOUT_BUILD, saves({'answer': 2, 'rule': planted})])

    result = triage(model, terminal=True, stdin='Yes.\n')

    assert result.exit_code == 0, result.output
    out = result.stdout
    assert line_with('not saved', out) == 'Rule not saved: Archive them.\\u001b[2K'
    assert '    Run ID: fake\\u001b[2K' in out.splitlines()  # the rest, escaped and indented
    assert [line for line in out.splitlines() if line.startswith(BUILD)] == [BUILD_CHANGE]
    run_ids = re.findall(r'^Run ID: (\S+)$', out, re.MULTILINE)
    assert len(run_ids) == 1 and run_ids[0] != 'fake'
    assert '\x1b' not in out


# Shares no word with BUILD_RULE, so its search finds nothing and it's added at once.
INVOICE_RULE = 'Star invoices.'


def test_a_rule_added_before_the_writers_second_call_fails_is_still_shown(triage, config_file):
    remember(config_file, BUILD_RULE)
    model = RateLimitedAfter(  # fails on the second call, after INVOICE_RULE is added
        [
            *ASKS_ABOUT_BUILD,
            saves({'answer': 1, 'rule': INVOICE_RULE}, {'answer': 1, 'rule': RELEASE_RULE}),
        ]
    )

    result = triage(model, terminal=True, stdin='Star invoices, keep the release branch ones.\n')

    assert result.exit_code == 1
    assert line_with('Learned', result.stdout) == f'Learned rule 2: {INVOICE_RULE}'
    assert 'Not every rule from your answers was learned' in result.stderr
    assert 'slow down' in result.stderr
    records = MemoryStore(load_config(config_file).memory.path).records()
    assert [r.text for r in records] == [BUILD_RULE, INVOICE_RULE]


def test_the_memory_writer_searches_memory_up_to_the_configured_limit(triage, config_file):
    config_file.write_text(config_file.read_text() + 'search_limit = 1\n', encoding='utf-8')
    remember(config_file, BUILD_RULE)
    remember(config_file, 'Archive failed-build notifications from CI Bot on main.')
    model = CloudScript(
        [
            *ASKS_ABOUT_BUILD,
            saves({'answer': 1, 'rule': RELEASE_RULE}),
            chooses({'candidate': 1, 'op': 'no-op'}),
        ]
    )

    result = triage(model, terminal=True, stdin='Keep the release branch ones.\n')

    assert result.exit_code == 0, result.output
    [message] = model.requests[-1].messages
    assert isinstance(message, UserMessage)
    assert message.text.count('Record ') == 1


def test_answers_in_a_run_that_stopped_early_are_still_learned(triage, config_file):
    # The answers are the user's, whatever became of the run.
    model = CloudScript(
        [
            *ASKS_ABOUT_BUILD[:3],
            says('Build: archived | and then', StopReason.MAX_TOKENS),
            saves({'answer': 1, 'rule': BUILD_RULE}),
        ]
    )

    result = triage(model, terminal=True, stdin='Yes, archive them.\n')

    assert result.exit_code == 1
    assert 'max_tokens' in result.stderr
    assert line_with('Learned', result.stdout) == f'Learned rule 1: {BUILD_RULE}'
    assert [r.text for r in MemoryStore(load_config(config_file).memory.path).records()] == [
        BUILD_RULE
    ]


def test_a_run_that_fails_part_way_learns_nothing(triage, config_file, tmp_path):
    model = RateLimitedAfter(ASKS_ABOUT_BUILD[:2])  # fails on the request after the answer

    result = triage(model, terminal=True, stdin='Yes, archive them.\n')

    assert result.exit_code == 1
    assert 'Learned' not in result.stdout
    events = read_trace(tmp_path / 'traces', printed_run_id(result.stderr))
    systems = [e.payload['system'] for e in events if e.type == 'model_request']
    assert MEMORY_WRITER_PROMPT not in systems
    assert MemoryStore(load_config(config_file).memory.path).records() == []


# --- learning from a past run: memory learn (#43) ---


@pytest.fixture
def memory_learn(config_file, tmp_path, monkeypatch):
    """Run `email-agent memory learn <run-id>` in-process, with `model` standing in for Claude."""

    def run(model, run_id: str):
        def make_model_client(config):
            if isinstance(model, Exception):
                raise model  # as the real factory does, such as for a missing API key
            return model

        monkeypatch.setattr('email_agent.cli.make_model_client', make_model_client)
        trace_dir = str(tmp_path / 'traces')
        return CliRunner().invoke(
            app, ['memory', 'learn', run_id, '--config', str(config_file), '--trace-dir', trace_dir]
        )

    return run


def learn_later(run_id: str, config_file: Path, tmp_path: Path) -> str:
    """The command printed for learning from a run later."""
    traces = tmp_path / 'traces'
    return f'email-agent memory learn {run_id} --config {config_file} --trace-dir {traces}'


@pytest.mark.parametrize(
    'script',
    [ASKS_ABOUT_BUILD[:2], ASKS_ABOUT_BUILD, [*ASKS_ABOUT_BUILD, *[says('No rules.')] * 2]],
    ids=['the-run-failed', 'the-writer-failed', 'its-reply-was-unusable'],
)
def test_memory_learn_learns_the_answers_of_a_run_that_failed_before_learning_them(
    script, triage, memory_learn, config_file, tmp_path
):
    failed = triage(RateLimitedAfter(script), terminal=True, stdin='Yes, archive them.\n')
    assert failed.exit_code == 1
    run_id = printed_run_id(failed.stdout + failed.stderr)
    assert learn_later(run_id, config_file, tmp_path) in failed.stderr
    writer = CloudScript([saves({'answer': 1, 'rule': BUILD_RULE})])

    result = memory_learn(writer, run_id)

    assert result.exit_code == 0, result.output
    assert line_with('Learned', result.stdout) == f'Learned rule 1: {BUILD_RULE}'
    assert [r.system for r in writer.requests] == [MEMORY_WRITER_PROMPT]
    [change] = MemoryStore(load_config(config_file).memory.path).changes()
    assert run_id in change.by
    # The writer's events go to a run of memory learn's own, which names the run.
    own = printed_run_id(result.stdout)
    assert own != run_id
    first = read_trace(tmp_path / 'traces', own)[0]
    assert (first.type, first.payload) == ('memory_learn', {'run_id': run_id})


def test_memory_learn_says_which_rules_the_writer_dropped(triage, memory_learn, config_file):
    remember(config_file, BUILD_RULE)
    failed = triage(
        RateLimitedAfter(ASKS_ABOUT_BUILD[:2]), terminal=True, stdin='Keep the release ones.\n'
    )
    run_id = printed_run_id(failed.stderr)
    also = 'Star failed-build notifications from CI Bot.'  # finds BUILD_RULE too
    rules = [{'answer': 1, 'rule': r} for r in (INVOICE_RULE, RELEASE_RULE, also)]
    writer = CloudScript([saves(*rules), chooses()])

    result = memory_learn(writer, run_id)

    assert result.exit_code == 0, result.output
    *lines, run_line = result.stdout.splitlines()
    assert run_line.startswith('Run ID: ')
    assert lines == [
        f'Learned rule 2: {INVOICE_RULE}',
        f'Rule not saved: {RELEASE_RULE}',
        '    Why: No operation for candidate 1.',
        f'Rule not saved: {also}',
        '    Why: No operation for candidate 2.',
        keep_one(config_file),
    ]
    assert MemoryStore(load_config(config_file).memory.path).has_learned_from(run_id)


def test_memory_learn_on_a_run_already_learned_from_changes_nothing(
    triage, memory_learn, config_file, tmp_path
):
    model = CloudScript([*ASKS_ABOUT_BUILD, saves({'answer': 1, 'rule': BUILD_RULE})])
    run_id = printed_run_id(triage(model, terminal=True, stdin='Yes, archive them.\n').stdout)
    memory = MemoryStore(load_config(config_file).memory.path)
    changes = memory.changes()
    writer = CloudScript([])

    result = memory_learn(writer, run_id)

    assert result.exit_code == 0, result.output
    assert result.stdout == f'Already learned from run {run_id}: nothing changed.\n'
    assert writer.requests == []
    assert memory.changes() == changes
    assert [p.stem for p in (tmp_path / 'traces').iterdir()] == [run_id]  # no run of its own


def test_memory_learn_learns_from_a_run_only_once(triage, memory_learn):
    failed = triage(RateLimitedAfter(ASKS_ABOUT_BUILD[:2]), terminal=True, stdin='Yes.\n')
    run_id = printed_run_id(failed.stderr)
    memory_learn(CloudScript([saves({'answer': 1, 'rule': BUILD_RULE})]), run_id)
    writer = CloudScript([])

    result = memory_learn(writer, run_id)

    assert result.exit_code == 0, result.output
    assert result.stdout == f'Already learned from run {run_id}: nothing changed.\n'
    assert writer.requests == []


LUNCH_RULE = 'Leave lunch invitations unread.'  # shares no word with the other rules


class MemoryAddMeanwhile(RateLimitedAfter):
    """A cloud model that, while the writer waits for its first reply, lets `memory add`
    add LUNCH_RULE: as you might, or as a writer this one waited for would have."""

    def __init__(self, replies: list[ModelReply], config_file: Path) -> None:
        super().__init__(replies)
        self.config_file = config_file

    def complete(self, request: ModelRequest) -> ModelReply:
        if not self.requests:
            remember(self.config_file, LUNCH_RULE)
        return super().complete(request)


@pytest.mark.parametrize('fails', [False, True], ids=['it-finishes', 'its-second-call-fails'])
def test_memory_learn_shows_only_the_changes_its_writer_made(
    fails, triage, memory_learn, config_file
):
    failed = triage(RateLimitedAfter(ASKS_ABOUT_BUILD), terminal=True, stdin='Yes.\n')
    run_id = printed_run_id(failed.stdout + failed.stderr)
    if fails:  # one rule is added at once, then the call for the other fails
        remember(config_file, BUILD_RULE)
        writer = MemoryAddMeanwhile(
            [saves({'answer': 1, 'rule': INVOICE_RULE}, {'answer': 1, 'rule': RELEASE_RULE})],
            config_file,
        )
    else:
        writer = MemoryAddMeanwhile([saves({'answer': 1, 'rule': BUILD_RULE})], config_file)

    result = memory_learn(writer, run_id)

    assert result.exit_code == (1 if fails else 0), result.output
    learned = [line for line in result.stdout.splitlines() if line.startswith('Learned')]
    assert learned == [
        f'Learned rule 3: {INVOICE_RULE}' if fails else f'Learned rule 2: {BUILD_RULE}'
    ]
    assert LUNCH_RULE not in result.stdout
    if fails:
        assert 'Not every rule from your answers was learned' in result.stderr


def test_memory_learn_on_a_run_without_answers_says_so_and_changes_nothing(
    triage, memory_learn, tmp_path
):
    run_id = printed_run_id(triage(CloudScript(TRIAGE_SCRIPT)).stdout)
    writer = CloudScript([])

    for _ in range(2):
        result = memory_learn(writer, run_id)

        assert result.exit_code == 0, result.output
        assert result.stdout == f'Run {run_id} has no answers to learn from.\n'
    assert writer.requests == []
    assert [p.stem for p in (tmp_path / 'traces').iterdir()] == [run_id]  # no run of its own


def test_memory_learn_on_a_run_already_learned_from_needs_no_model(triage, memory_learn):
    model = CloudScript([*ASKS_ABOUT_BUILD, saves({'answer': 1, 'rule': BUILD_RULE})])
    run_id = printed_run_id(triage(model, terminal=True, stdin='Yes, archive them.\n').stdout)

    result = memory_learn(ModelAuthError('ANTHROPIC_API_KEY is not set'), run_id)

    assert result.exit_code == 0, result.output
    assert result.stdout == f'Already learned from run {run_id}: nothing changed.\n'


@pytest.mark.parametrize('copied', [False, True], ids=['another-case', 'a-copy'])
def test_memory_learn_takes_a_run_id_only_as_triage_printed_it(
    copied, triage, memory_learn, tmp_path
):
    # On a disk that ignores case, as macOS's does, another case opens the same trace,
    # but memory marked the ID as printed: learning from it would repeat the learning.
    # A copy under a name start_run never makes shows the same on any disk.
    model = CloudScript([*ASKS_ABOUT_BUILD, saves({'answer': 1, 'rule': BUILD_RULE})])
    run_id = printed_run_id(triage(model, terminal=True, stdin='Yes, archive them.\n').stdout)
    other = f'x{run_id}' if copied else run_id.lower()
    if copied:
        traces = tmp_path / 'traces'
        shutil.copy(traces / f'{run_id}.jsonl', traces / f'{other}.jsonl')
    writer = CloudScript([])

    result = memory_learn(writer, other)

    assert result.exit_code == 1
    assert result.stderr == f'Run {other} not found in {tmp_path / "traces"}.\n'
    assert writer.requests == []


def test_the_command_to_learn_later_is_quoted_for_the_shell(triage, config_file, tmp_path):
    traces = tmp_path / 'my traces'
    model = RateLimitedAfter(ASKS_ABOUT_BUILD[:2])

    failed = triage(model, '--trace-dir', str(traces), terminal=True, stdin='Yes.\n')

    run_id = printed_run_id(failed.stderr)
    command = f"email-agent memory learn {run_id} --config {config_file} --trace-dir '{traces}'"
    assert command in failed.stderr


@pytest.mark.parametrize('run_id', ['20251215T093000Z-1a2b3c4d', '../config'])
def test_memory_learn_on_an_unknown_run_is_a_short_error(run_id, memory_learn, tmp_path):
    writer = CloudScript([])

    result = memory_learn(writer, run_id)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert result.stderr == f'Run {run_id} not found in {tmp_path / "traces"}.\n'
    assert writer.requests == []
    assert not (tmp_path / 'traces').exists() or list((tmp_path / 'traces').iterdir()) == []


@pytest.mark.parametrize(
    ('writer', 'error'),
    [
        (RateLimitedAfter([]), 'slow down'),
        (CloudScript([says('No rules.')] * 2), 'The reply was not one save_rules call.'),
    ],
    ids=['rate-limited', 'unusable-reply'],
)
def test_a_memory_learn_that_fails_says_so_and_leaves_the_run_to_try_again(
    writer, error, triage, memory_learn, config_file, tmp_path
):
    failed = triage(RateLimitedAfter(ASKS_ABOUT_BUILD[:2]), terminal=True, stdin='Yes.\n')
    run_id = printed_run_id(failed.stderr)

    result = memory_learn(writer, run_id)

    assert result.exit_code == 1
    assert isinstance(result.exception, SystemExit)
    assert 'No rules were learned from your answers' in result.stderr
    assert error in result.stderr
    assert learn_later(run_id, config_file, tmp_path) in result.stderr
    assert not MemoryStore(load_config(config_file).memory.path).has_learned_from(run_id)


def test_a_memory_that_isnt_a_store_stops_memory_learn_before_any_request(
    triage, memory_learn, config_file
):
    failed = triage(RateLimitedAfter(ASKS_ABOUT_BUILD[:2]), terminal=True, stdin='Yes.\n')
    run_id = printed_run_id(failed.stderr)
    path = load_config(config_file).memory.path
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text('Just some notes, not a database.\n')
    writer = CloudScript([])

    result = memory_learn(writer, run_id)

    assert result.exit_code == 1
    assert 'is not a memory store' in result.stderr
    assert writer.requests == []
