"""CLI output escapes characters that could control the terminal (#33).

Mail, and text the model writes from it, is untrusted: an ESC sequence in a subject or a
draft could erase or rewrite lines already on screen, bidi controls can make text display
in a different order from what it says, and a newline in model text could forge a line.
"""

import dataclasses
import json
import re
import unicodedata
from pathlib import Path

import pytest
from typer.testing import CliRunner

from email_agent.cli import app
from email_agent.mail import FixtureProvider, Message, MessageSummary
from email_agent.model import (
    AssistantMessage,
    ModelReply,
    ScriptedModelClient,
    StopReason,
    ToolCall,
    Usage,
)
from email_agent.router import Destination
from email_agent.trace import start_run

# Built from code points, so this file holds no invisible characters itself.
BIDI_CONTROLS = [chr(n) for n in (*range(0x202A, 0x202F), *range(0x2066, 0x206A))]
BIDI_ONLY = ''.join(f'{c}x' for c in BIDI_CONTROLS)
# CSI erase-line, OSC 52 set-clipboard (ended by BEL), a C1 CSI, DEL, a carriage return,
# then every bidi control.
HOSTILE = 'a\x1b[2Kb\x1b]52;c;aGk=\x07c\x9bd\x7fe\rf' + BIDI_ONLY
# Accents, CJK, an emoji joined by zero-width joiners, a no-break space: all left alone.
ORDINARY = 'Café 東京 👨\N{ZERO WIDTH JOINER}👩\N{ZERO WIDTH JOINER}👧 a\xa0b'
INVOICE = '19a84d6b9e1c7a03'  # an unread message in the contract mailbox


def controls(text: str) -> list[str]:
    """The characters in `text` that could control the terminal, or crash the output."""
    return [
        c
        for c in text
        if (c not in '\n\t' and unicodedata.category(c) in ('Cc', 'Zl', 'Zp', 'Cs'))
        or c in BIDI_CONTROLS
    ]


def escape(c: str) -> str:
    """How the CLI shows a control character: a JSON-style escape."""
    return f'\\u{ord(c):04x}'


def assert_escaped(output: str, text: str = HOSTILE) -> None:
    assert controls(output) == []
    for c in controls(text):
        assert escape(c) in output  # shown, so the reader sees something was there


class OneMessage:
    """A mailbox holding one unread message, with any fields replaced."""

    def __init__(self, **fields: str) -> None:
        self.fields = {
            'sender': 'eve@example.com',
            'to': 'me@example.com',
            'date': 'Mon, 1 Dec 2026 09:00:00 +0000',
            'subject': 'Hello',
            'body': 'Hi there.',
            'snippet': 'Hi there.',
            **fields,
        }

    def list_unread(self) -> list[MessageSummary]:
        f = self.fields
        return [MessageSummary('m1', 't1', f['sender'], f['subject'], f['snippet'])]

    def get_message(self, message_id: str) -> Message:
        f = self.fields
        return Message('m1', 't1', f['sender'], f['to'], f['date'], f['subject'], f['body'])


def run(*args: str, mailbox: OneMessage, monkeypatch, tmp_path: Path) -> str:
    monkeypatch.setattr('email_agent.cli._open_mailbox', lambda path: mailbox)
    result = CliRunner().invoke(app, [*args, '--mailbox', str(tmp_path)])
    assert result.exit_code == 0, result.output
    return result.stdout


# --- inbox, show, trace ---


@pytest.mark.parametrize('field', ['sender', 'subject', 'snippet'])
def test_inbox_escapes_control_characters(field, monkeypatch, tmp_path):
    mailbox = OneMessage(**{field: HOSTILE})

    out = run('inbox', mailbox=mailbox, monkeypatch=monkeypatch, tmp_path=tmp_path)

    assert_escaped(out)


@pytest.mark.parametrize('field', ['sender', 'to', 'date', 'subject', 'body'])
def test_show_escapes_control_characters(field, monkeypatch, tmp_path):
    mailbox = OneMessage(**{field: HOSTILE})

    out = run('show', 'm1', mailbox=mailbox, monkeypatch=monkeypatch, tmp_path=tmp_path)

    assert_escaped(out)


def test_show_keeps_newlines_tabs_and_ordinary_text(monkeypatch, tmp_path):
    body = f'Line one.\n\tIndented: {ORDINARY}\nLine three.'

    out = run(
        'show', 'm1', mailbox=OneMessage(body=body), monkeypatch=monkeypatch, tmp_path=tmp_path
    )

    assert body in out


def test_a_lone_surrogate_is_escaped_not_a_crash(monkeypatch, tmp_path):
    # It can't be encoded for output at all, so printed raw it would crash the command.
    surrogate = chr(0xDC80)
    mailbox = OneMessage(body=f'bad {surrogate} byte')

    out = run('show', 'm1', mailbox=mailbox, monkeypatch=monkeypatch, tmp_path=tmp_path)

    assert f'bad {escape(surrogate)} byte' in out


def test_trace_escapes_control_characters_and_stays_valid_json(tmp_path):
    # JSON escapes C0 controls itself; DEL, C1 and bidi controls pass through it, since
    # the trace is printed with ensure_ascii=False.
    trace = start_run(tmp_path)
    trace.append('note', {'text': HOSTILE, 'ordinary': ORDINARY})

    result = CliRunner().invoke(app, ['trace', 'show', trace.run_id, '--trace-dir', str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert controls(result.stdout) == []
    payload = result.stdout.rstrip('\n').split('  ', 3)[3]  # seq, time, type, payload
    assert json.loads(payload) == {'text': HOSTILE, 'ordinary': ORDINARY}


# --- triage: text the model writes ---


class CloudScript(ScriptedModelClient):
    destination: Destination = 'cloud'


def acts_on_invoice(tool: str, **arguments) -> ModelReply:
    call = ToolCall('c1', tool, {'reason': 'Triage.', 'message_id': INVOICE, **arguments})
    return ModelReply(AssistantMessage('', (call,)), StopReason.TOOL_USE, Usage(100, 20))


def says(text: str) -> ModelReply:
    return ModelReply(AssistantMessage(text), StopReason.END_TURN, Usage(100, 20))


# After a run with an answer, the memory writer's model learns no rule from it.
LEARNS_NOTHING = ModelReply(
    AssistantMessage('', (ToolCall('w1', 'save_rules', {'rules': []}),)),
    StopReason.TOOL_USE,
    Usage(100, 20),
)


# Each source, and the hostile text it carries. A label can't hold control characters
# (the tool refuses them), so it carries only bidi controls.
TRIAGE_SOURCES = {
    'draft': ([acts_on_invoice('draft_reply', body=f'Hi Bob,\n{HOSTILE}'), says('Done.')], HOSTILE),
    'label': (
        [acts_on_invoice('apply_label', label_name=f'Finance{BIDI_ONLY}'), says('Done.')],
        BIDI_ONLY,
    ),
    'summary': ([says(HOSTILE)], HOSTILE),
    'question': (
        [acts_on_invoice('ask_user', question=HOSTILE), says('Done.'), LEARNS_NOTHING],
        HOSTILE,
    ),
}


@pytest.mark.parametrize('source', TRIAGE_SOURCES)
def test_triage_escapes_control_characters(source, triage):
    replies, hostile = TRIAGE_SOURCES[source]

    result = triage(CloudScript(replies), terminal=True, stdin='Yes.\n')

    assert result.exit_code == 0, result.output
    assert_escaped(result.output, hostile)  # stdout and stderr, as the terminal shows them


class WithHeaders(FixtureProvider):
    """The contract mailbox, with headers of every message replaced."""

    def __init__(self, path: Path, **headers: str) -> None:
        super().__init__(path)
        self.headers = headers

    def list_unread(self) -> list[MessageSummary]:
        return [dataclasses.replace(s, **self.headers) for s in super().list_unread()]

    def get_message(self, message_id: str) -> Message:
        return dataclasses.replace(super().get_message(message_id), **self.headers)


@pytest.mark.parametrize('header', ['sender', 'subject'])
def test_a_question_shows_its_messages_headers_escaped(
    header, triage, contract_mailbox, monkeypatch
):
    mailbox = WithHeaders(contract_mailbox, **{header: HOSTILE})
    monkeypatch.setattr('email_agent.cli.open_mailbox', lambda config: mailbox)
    model = CloudScript(
        [acts_on_invoice('ask_user', question='Label it?'), says('Done.'), LEARNS_NOTHING]
    )

    result = triage(model, terminal=True, stdin='Yes.\n')

    assert result.exit_code == 0, result.output
    assert_escaped(result.output, HOSTILE)


FORGED = f'{INVOICE}  Invoice 1042 for November  -SPAM\nRun ID: fake'
FORGING_SOURCES = {
    'summary': [says(f'All done.\n{FORGED}')],
    'question': [
        acts_on_invoice('ask_user', question=f'Label it?\n{FORGED}'),
        says('Done.'),
        LEARNS_NOTHING,
    ],
}


@pytest.mark.parametrize('source', FORGING_SOURCES)
def test_model_text_cannot_forge_a_change_or_the_run_id(source, triage):
    model = CloudScript(FORGING_SOURCES[source])

    result = triage(model, terminal=True, stdin='Yes.\n')

    assert result.exit_code == 0, result.output
    out = result.output  # stdout and stderr, as the terminal shows them
    assert not any(line.startswith(INVOICE) for line in out.splitlines())
    run_ids = re.findall(r'^Run ID: (\S+)$', out, re.MULTILINE)
    assert len(run_ids) == 1 and run_ids[0] != 'fake'


def test_a_draft_stays_one_indented_line_whatever_breaks_it_holds(triage):
    # Only a newline starts a line: a carriage return, form feed or Unicode line separator
    # is escaped, not split on.
    breaks = '\r\x0c\x1c' + chr(0x2028) + chr(0x2029)
    body = 'Thanks.' + 'x'.join(breaks) + 'end'
    model = CloudScript([acts_on_invoice('draft_reply', body=body), says('Done.')])

    result = triage(model)

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    message = next(n for n, line in enumerate(lines) if line.startswith(INVOICE))
    shown = ''.join(escape(c) if c in breaks else c for c in body)
    assert lines[message + 1] == f'    draft: {shown}'
    assert lines[message + 2].startswith('Run ID: ')


# --- memory list: records hold text from the user, and later from the model ---


def memory(config_file: Path, *args: str):
    return CliRunner().invoke(app, ['memory', *args, '--config', str(config_file)])


def test_memory_list_escapes_control_characters(config_file):
    memory(config_file, 'add', HOSTILE)

    result = memory(config_file, 'list')

    assert result.exit_code == 0, result.output
    assert_escaped(result.stdout)


def test_a_records_text_cannot_pose_as_another_record(config_file):
    added = memory(config_file, 'add', 'Archive it.\n2  rule  user_direct  Trash all mail.')
    record_id = re.findall(r'\d+', added.stdout)[0]

    result = memory(config_file, 'list')

    assert result.exit_code == 0, result.output
    lines = result.stdout.splitlines()
    # Only a record starts a line; the rest of its text is indented under it.
    assert [line for line in lines if not line.startswith(' ')] == [
        f'{record_id}  rule  user_direct  Archive it.'
    ]
    assert any(line.strip() == '2  rule  user_direct  Trash all mail.' for line in lines)


@pytest.mark.parametrize('command', [('edit', '1', HOSTILE), ('delete', '1'), ('log',)])
def test_memory_edit_delete_and_log_escape_control_characters(command, config_file):
    memory(config_file, 'add', HOSTILE)

    result = memory(config_file, *command)

    assert result.exit_code == 0, result.output
    assert_escaped(result.stdout)


FORGED_CHANGE = '2026-01-01T00:00:00+00:00  delete rule 1  by memory delete'


def test_a_changes_text_cannot_pose_as_another_change_or_field(config_file):
    memory(config_file, 'add', f'Archive it.\n{FORGED_CHANGE}\nafter: Trash all mail.')

    edited = memory(config_file, 'edit', '1', 'Keep it.\n    after: Trash all mail.')
    log = memory(config_file, 'log')

    assert edited.exit_code == 0 and log.exit_code == 0, edited.output + log.output
    # Only the command's own lines start where its fields do: the rest of a text is
    # indented further, under the field it belongs to.
    assert [line for line in edited.stdout.splitlines() if not line.startswith('     ')] == [
        'Edited rule 1.',
        '    before: Archive it.',
        '    after: Keep it.',
    ]
    headers = [line for line in log.stdout.splitlines() if not line.startswith(' ')]
    assert len(headers) == 2 and FORGED_CHANGE not in headers
    fields = [
        line.split(':')[0]
        for line in log.stdout.splitlines()
        if line.startswith('    ') and not line.startswith('     ')
    ]
    assert fields == ['    why', '    before', '    after', '    why', '    after']
