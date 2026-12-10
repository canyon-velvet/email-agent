"""ask_user: the agent asks the user one question, and the answer is the tool result (#39).

Seam 1: a triage run with a scripted model and a scripted user, the human-side
counterpart of the scripted model. The terminal side is tested through the command, in
test_triage.py.
"""

import json

import pytest

from email_agent.mail import FixtureProvider
from email_agent.memory import MemoryStore
from email_agent.model import (
    AssistantMessage,
    ModelReply,
    ScriptedModelClient,
    ScriptExhaustedError,
    StopReason,
    ToolCall,
    ToolResult,
    ToolResultMessage,
    Usage,
)
from email_agent.router import Destination, ModelRouter
from email_agent.trace import TraceEvent, read_trace, start_run
from email_agent.triage import TriageRun, run_triage
from email_agent.user import Question, ScriptedUser

INVOICE = '19a84d6b9e1c7a03'  # unread messages in the contract mailbox
LUNCH = '19a8f3c2b1d04e01'
QUESTION = 'Should invoices from Bob go under a Finance label?'
ANSWER = 'Yes, label them Finance, and leave them unread.'
ABOUT_INVOICE = Question(
    message_id=INVOICE,
    sender='Bob Rivera <bob@example.com>',
    subject='Invoice 1042 for November',
    text=QUESTION,
)


class CloudScript(ScriptedModelClient):
    destination: Destination = 'cloud'


class LocalScript(ScriptedModelClient):
    destination: Destination = 'local'


def call(id: str, name: str, **arguments) -> ToolCall:
    return ToolCall(id=id, name=name, arguments={'reason': 'Triage.', **arguments})


def asks(message_id: str = INVOICE, question: str = QUESTION) -> ToolCall:
    return call('c1', 'ask_user', message_id=message_id, question=question)


def wants(*calls: ToolCall) -> ModelReply:
    return ModelReply(
        AssistantMessage(text='', tool_calls=calls), StopReason.TOOL_USE, Usage(100, 20)
    )


def says(text: str) -> ModelReply:
    return ModelReply(AssistantMessage(text=text), StopReason.END_TURN, Usage(100, 20))


def triage_with(
    mailbox: FixtureProvider, model: CloudScript | LocalScript, user: ScriptedUser, tmp_path
) -> tuple[TriageRun, list[TraceEvent]]:
    trace = start_run(tmp_path)
    memory = MemoryStore(tmp_path / 'memory.db')
    run = run_triage(
        mailbox, ModelRouter({model.destination: model}), trace, user, memory, search_limit=5
    )
    return run, read_trace(tmp_path, trace.run_id)


def results_sent_in(model: ScriptedModelClient, request: int) -> list[ToolResult]:
    message = model.requests[request - 1].messages[-1]
    assert isinstance(message, ToolResultMessage)
    return list(message.results)


# --- the scripted user ---


def test_a_scripted_user_gives_its_answers_in_order_and_records_every_question():
    other = Question(
        message_id=LUNCH,
        sender='Alice Chen <alice@example.com>',
        subject='Re: Lunch on Thursday?',
        text='Do you still want lunch on Thursday?',
    )
    user = ScriptedUser([ANSWER, None])  # None: no one answered

    assert user.answer(ABOUT_INVOICE) == ANSWER
    assert user.answer(other) is None
    assert user.questions == [ABOUT_INVOICE, other]


def test_a_scripted_user_asked_once_too_often_fails_loudly():
    user = ScriptedUser([])

    with pytest.raises(ScriptExhaustedError):
        user.answer(ABOUT_INVOICE)
    assert user.questions == [ABOUT_INVOICE]  # the question that ran out is recorded too


# --- Seam 1: a triage run that asks ---


def test_the_agent_asks_about_a_message_and_the_answer_is_the_tool_result(
    contract_mailbox, tmp_path
):
    model = CloudScript([wants(asks()), says('Done.')])
    user = ScriptedUser([ANSWER])

    run, _ = triage_with(FixtureProvider(contract_mailbox), model, user, tmp_path)

    assert run.result.status == 'end_turn'
    assert user.questions == [ABOUT_INVOICE]  # with the message's sender and subject
    [result] = results_sent_in(model, 2)
    assert not result.is_error
    assert json.loads(result.content) == {'answer': ANSWER}


def test_the_question_and_answer_are_in_the_trace_before_the_run_goes_on(
    contract_mailbox, tmp_path
):
    # The model fails on the request after the answer, as a crash would.
    model = CloudScript([wants(asks())])
    trace = start_run(tmp_path)

    with pytest.raises(ScriptExhaustedError):
        run_triage(
            FixtureProvider(contract_mailbox),
            ModelRouter({'cloud': model}),
            trace,
            ScriptedUser([ANSWER]),
            MemoryStore(tmp_path / 'memory.db'),
            search_limit=5,
        )

    events = read_trace(tmp_path, trace.run_id)
    assert [e.type for e in events] == [
        'model_request',
        'model_reply',
        'tool_call',
        'tool_output',
        'model_request',
    ]
    assert events[2].payload['arguments']['question'] == QUESTION
    assert events[3].payload['output'] == {'answer': ANSWER}


def test_when_no_one_can_answer_the_model_is_told_and_the_run_goes_on(contract_mailbox, tmp_path):
    model = CloudScript(
        [wants(asks()), wants(call('c2', 'star_email', message_id=INVOICE)), says('Done.')]
    )

    run, _ = triage_with(FixtureProvider(contract_mailbox), model, ScriptedUser([None]), tmp_path)

    [result] = results_sent_in(model, 2)
    assert result.is_error
    assert json.loads(result.content)['error'] == 'no_answer'
    assert run.result.status == 'end_turn'
    assert [change.message_id for change in run.changes] == [INVOICE]  # it carried on


@pytest.mark.parametrize(
    ('arguments', 'error'),
    [
        ({'message_id': 'no-such-id', 'question': QUESTION}, 'not_found'),
        ({'message_id': INVOICE, 'question': ''}, 'invalid_arguments'),
        ({'message_id': INVOICE}, 'invalid_arguments'),
        ({'question': QUESTION}, 'invalid_arguments'),
    ],
)
def test_a_bad_question_is_an_error_and_the_user_is_not_asked(
    arguments, error, contract_mailbox, tmp_path
):
    model = CloudScript([wants(call('c1', 'ask_user', **arguments)), says('Done.')])
    user = ScriptedUser([])  # asking would fail the test loudly

    triage_with(FixtureProvider(contract_mailbox), model, user, tmp_path)

    [result] = results_sent_in(model, 2)
    assert result.is_error
    assert json.loads(result.content)['error'] == error
    assert user.questions == []


@pytest.mark.parametrize('answer', [ANSWER, None])
@pytest.mark.parametrize('origin', ['synthetic', 'email_content'])  # fixture, real mailbox
def test_an_answer_has_its_mailboxs_origin(origin, answer, contract_mailbox, tmp_path):
    # The answer is about the mailbox's mail, so it may go only where that mail may.
    mailbox = FixtureProvider(contract_mailbox)
    mailbox.data_origin = origin
    model = LocalScript([wants(asks()), says('Done.')])

    _, events = triage_with(mailbox, model, ScriptedUser([answer]), tmp_path)

    [output] = [e.payload for e in events if e.type == 'tool_output']
    assert output['origin'] == origin
