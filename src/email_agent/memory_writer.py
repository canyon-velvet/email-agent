"""The memory writer: after a triage run, the user's answers become rules.

    learn_rules(the run's trace events) -> the rules added
      find each answered question, and its message's sender and subject
      no answers: no model call
      ask a model to word each lasting preference as a rule, routed by the most
        sensitive origin the run read
      a reply that doesn't fit the schema stores nothing
      add each rule that cites one of the run's answers; reject and log the rest

Only the user's answers make rules, and code enforces it, not the prompt: a rule that
cites no answer of this run is never stored. The model is sent the answers, the
questions, and each message's sender and subject, not the messages. But the agent wrote
the questions after reading them, and anything else the run read, so the request is
routed, and its rules tagged, by the most sensitive origin in the whole run.
"""

from collections.abc import Sequence
from dataclasses import asdict
from typing import Annotated, Any

from pydantic import BaseModel, ConfigDict, Field, AfterValidator, ValidationError

from email_agent.agent import as_json
from email_agent.memory import MemoryRecord, MemoryStore
from email_agent.model import ModelRequest, StopReason, ToolSchema, UserMessage
from email_agent.prompts import MEMORY_WRITER_ANSWER, MEMORY_WRITER_PROMPT
from email_agent.router import ModelRouter
from email_agent.trace import Trace, TraceEvent


def _has_text(text: str) -> str:
    # str.strip, as MemoryStore.add uses: it also strips control characters pydantic keeps.
    text = text.strip()
    if not text:
        raise ValueError('a rule needs text')
    return text


class ProposedRule(BaseModel):
    """One rule, and the answer it comes from."""

    model_config = ConfigDict(extra='forbid')

    answer: int = Field(
        description='The number of the answer the rule comes from, as in "Answer 2".'
    )
    rule: Annotated[str, AfterValidator(_has_text)] = Field(
        min_length=1,
        description=(
            'The rule, in one or two plain sentences: what it applies to, what to do, '
            'and any exceptions the user gave.'
        )
    )


class RuleProposals(BaseModel):
    """The rules learned from the user's answers."""

    # Both docstrings here go into save_rules's schema: the model reads them.

    model_config = ConfigDict(extra='forbid')

    rules: list[ProposedRule] = Field(
        description='Every rule from the answers. Empty if no answer states a lasting preference.'
    )


SAVE_RULES = ToolSchema(
    'save_rules',
    "Save the standing rules learned from the user's answers. Call it once, with every rule.",
    RuleProposals.model_json_schema(),
)


def learn_rules(
    events: Sequence[TraceEvent], *, router: ModelRouter, memory: MemoryStore, trace: Trace
) -> list[MemoryRecord]:
    """Turn the answers in a run's trace into rules, and return the rules added.

    `trace` is that run's trace: it gets the writer's request and reply, then a
    `memory_op` event for each rule added and a `memory_rejected` event for each
    rejected. Raises RoutingError, before sending anything, if no model in `router`
    may see the answers, and ModelError if the model call fails.
    """
    calls: dict[str, dict[str, Any]] = {}  # call ID -> the tool_call event's payload
    fetched_emails: dict[str, dict[str, Any]] = {}  # message ID -> sender, subject, origin
    answers: dict[int, dict[str, Any]] = {}  # numbered from 1, as the model cites them
    number = 1
    for event in events:
        if event.type == 'tool_call':
            calls[event.payload['id']] = event.payload
        elif event.type == 'tool_output' and not event.payload['is_error']:
            call = calls[event.payload['call_id']]
            if call['name'] == 'fetch_unread_emails':
                for email in event.payload['output']['emails']:
                    fetched_emails[email['id']] = {
                        'sender': email['sender'],
                        'subject': email['subject'],
                    }
            elif call['name'] == 'ask_user':
                if not event.payload['output']['answer'].strip():
                    continue  # Enter alone: no answer, so it can make no rule
                answers[number] = {
                    'question': call['arguments']['question'],
                    'message_id': call['arguments']['message_id'],
                    'answer': event.payload['output']['answer'],
                }
                number += 1

    if not answers:
        return []

    texts: list[str] = []
    for number, ans in answers.items():
        # None for a message no fetch in this run listed, such as one already read.
        email = fetched_emails.get(ans['message_id'])
        texts.append(
            MEMORY_WRITER_ANSWER.format(
                number=number,
                sender=email['sender'] if email else '(unknown)',
                subject=email['subject'] if email else '(unknown)',
                question=ans['question'],
                answer=ans['answer'],
            )
        )
    message = UserMessage('\n\n'.join(texts))
    model_request = ModelRequest(
        system=MEMORY_WRITER_PROMPT, messages=(message,), tools=(SAVE_RULES,)
    )
    # The agent wrote each question after reading whatever it had read so far, so the
    # request is as sensitive as anything in the run.
    origins = [e.payload['origin'] for e in events if e.type == 'tool_output']
    client, decision = router.route(origins)
    trace.append(
        'model_request',
        {
            **asdict(decision),
            'system': MEMORY_WRITER_PROMPT,
            'tools': [SAVE_RULES.name],
            'messages': [as_json(m) for m in model_request.messages],
        },
    )
    reply = client.complete(model_request)
    trace.append(
        'model_reply',
        {
            **asdict(reply.message),
            'stop_reason': reply.stop_reason,
            'usage': asdict(reply.usage),
        },
    )
    tool_calls = reply.message.tool_calls
    if (
        reply.stop_reason != StopReason.TOOL_USE
        or len(tool_calls) != 1
        or tool_calls[0].name != SAVE_RULES.name
    ):
        trace.append('memory_rejected', {'reason': 'The reply was not one save_rules call.'})
        return []
    try:
        proposals = RuleProposals.model_validate(tool_calls[0].arguments)
    except ValidationError as e:
        trace.append('memory_rejected', {'reason': f'The rules broke the schema: {e}'})
        return []

    learned: list[MemoryRecord] = []
    for proposal in proposals.rules:
        ans = answers.get(proposal.answer)
        if ans is None:  # cites no answer of this run, so it isn't the user's
            trace.append(
                'memory_rejected',
                {
                    'reason': f'No answer {proposal.answer} in this run.',
                    'rule': proposal.model_dump(),
                },
            )
            continue
        record = memory.add(
            type='rule',
            text=proposal.rule,
            source='user_direct',
            origin=decision.tag,
            why=f'You answered "{ans["answer"]}" to "{ans["question"]}"',
            by=f'memory writer, run {trace.run_id}',
        )
        trace.append(
            'memory_op',
            {
                'op': 'add',
                'record': asdict(record),
                'answer': {
                    'number': proposal.answer,
                    'question': ans['question'],
                    'text': ans['answer'],
                },
            },
        )
        learned.append(record)
    return learned
