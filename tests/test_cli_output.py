"""CLI output escapes characters that could control the terminal (#33).

Mail, and text the model writes from it, is untrusted: an ESC sequence in a subject or a
draft could erase or rewrite lines already on screen, and bidi controls can make text
display in a different order from what it says.
"""

import unicodedata
from pathlib import Path

import pytest
from typer.testing import CliRunner

from email_agent.cli import app
from email_agent.mail import Message, MessageSummary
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

# One of each kind: CSI erase-line, OSC 52 set-clipboard (ended by BEL), a C1 CSI, DEL,
# a carriage return, a right-to-left override, and a bidi isolate.
HOSTILE = 'a\x1b[2Kb\x1b]52;c;aGk=\x07c\x9bd\x7fe\rf‮g⁦h'
ESCAPES = ('\\x1b', '\\x07', '\\x9b', '\\x7f', '\\r', '\\u202e', '\\u2066')
BIDI_CONTROLS = set('‪‫‬‭‮⁦⁧⁨⁩')
# Letters, CJK, an emoji joined by zero-width joiners, and a no-break space: all left alone.
ORDINARY = 'Café 東京 👨‍👩‍👧 a b'
INVOICE = '19a84d6b9e1c7a03'  # an unread message in the contract mailbox


def raw_controls(text: str) -> set[str]:
    """The characters in `text` that could control a terminal."""
    return {
        c
        for c in text
        if (unicodedata.category(c) == 'Cc' and c not in '\n\t') or c in BIDI_CONTROLS
    }


def assert_escaped(output: str) -> None:
    assert raw_controls(output) == set()
    for escape in ESCAPES:
        assert escape in output  # shown, so the reader sees something was there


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


def run(*args: str, mailbox: OneMessage, monkeypatch, tmp_path: Path):
    monkeypatch.setattr('email_agent.cli._open_mailbox', lambda path: mailbox)
    result = CliRunner().invoke(app, [*args, '--mailbox', str(tmp_path)])
    assert result.exit_code == 0, result.output
    return result.stdout


@pytest.mark.parametrize('field', ['sender', 'subject', 'snippet'])
def test_inbox_escapes_control_characters(field, monkeypatch, tmp_path):
    out = run(
        'inbox', mailbox=OneMessage(**{field: HOSTILE}), monkeypatch=monkeypatch, tmp_path=tmp_path
    )

    assert_escaped(out)


@pytest.mark.parametrize('field', ['sender', 'to', 'date', 'subject', 'body'])
def test_show_escapes_control_characters(field, monkeypatch, tmp_path):
    out = run(
        'show',
        'm1',
        mailbox=OneMessage(**{field: HOSTILE}),
        monkeypatch=monkeypatch,
        tmp_path=tmp_path,
    )

    assert_escaped(out)


def test_show_keeps_newlines_tabs_and_ordinary_text(monkeypatch, tmp_path):
    body = f'Line one.\n\tIndented: {ORDINARY}\nLine three.'

    out = run(
        'show', 'm1', mailbox=OneMessage(body=body), monkeypatch=monkeypatch, tmp_path=tmp_path
    )

    assert body in out


def test_trace_escapes_control_characters_json_leaves_raw(tmp_path):
    # JSON already escapes C0 controls such as ESC; DEL, C1 controls and bidi controls
    # pass through it, since the trace is printed with ensure_ascii=False.
    trace = start_run(tmp_path)
    trace.append('note', {'text': HOSTILE, 'ordinary': ORDINARY})

    result = CliRunner().invoke(app, ['trace', trace.run_id, '--trace-dir', str(tmp_path)])

    assert result.exit_code == 0, result.output
    assert raw_controls(result.stdout) == set()
    for escape in ('\\x7f', '\\x9b', '\\u202e', '\\u2066'):
        assert escape in result.stdout
    assert ORDINARY in result.stdout


class CloudScript(ScriptedModelClient):
    destination: Destination = 'cloud'


def wants(name: str, **arguments) -> ModelReply:
    call = ToolCall('c1', name, {'reason': 'Triage.', 'message_id': INVOICE, **arguments})
    return ModelReply(AssistantMessage('', (call,)), StopReason.TOOL_USE, Usage(100, 20))


def says(text: str) -> ModelReply:
    return ModelReply(AssistantMessage(text), StopReason.END_TURN, Usage(100, 20))


TRIAGE_SCRIPTS = {
    'draft': [wants('draft_reply', body=f'Hi Bob,\n{HOSTILE}'), says('Done.')],
    'label': [wants('apply_label', label_name=HOSTILE), says('Done.')],
    'summary': [says(HOSTILE)],
}


@pytest.mark.parametrize('source', TRIAGE_SCRIPTS)
def test_triage_escapes_control_characters(source, contract_mailbox, tmp_path, monkeypatch):
    config = tmp_path / 'config.toml'
    config.write_text(
        f"[mail]\nprovider = 'fixture'\npath = '{contract_mailbox}'\n\n"
        "[models.agent]\nprovider = 'claude'\nmodel = 'claude-haiku-5-5'\n",
        encoding='utf-8',
    )
    model = CloudScript(TRIAGE_SCRIPTS[source])
    monkeypatch.setattr('email_agent.cli.make_model_client', lambda config: model)

    result = CliRunner().invoke(
        app, ['triage', '--config', str(config), '--trace-dir', str(tmp_path / 'traces')]
    )

    assert result.exit_code == 0, result.output
    assert_escaped(result.stdout)
