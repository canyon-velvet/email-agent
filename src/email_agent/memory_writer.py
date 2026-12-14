from collections.abc import Sequence
from dataclasses import asdict
from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, ValidationError

from email_agent.agent import as_json
from email_agent.memory import MemoryRecord, MemoryStore
from email_agent.model import ModelRequest, StopReason, ToolSchema, UserMessage
from email_agent.prompts import MEMORY_WRITER_ANSWER, MEMORY_WRITER_PROMPT
from email_agent.router import ModelRouter
from email_agent.trace import Trace, TraceEvent

class ProposedRule(BaseModel):
    """One rule, and the answer it comes from."""

    model_config = ConfigDict(extra='forbid')

    answer: int = Field(description='The number of the answer the rule comes from, as in "Answer 2".')
    rule: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)] = Field(
        description=(
            'The rule, in one or two plain sentences: what it applies to, what to do, '
            'and any exceptions the user gave.'
        )
    )

class RuleProposals(BaseModel):
    model_config = ConfigDict(extra='forbid')

    rules: list[ProposedRule] = Field(
        description='Every rule from the answers. Empty if no answer states a lasting preference.'
    )


SAVE_RULES = ToolSchema(
    'save_rules',
    "Save the standing rules learned from the user's answers. Call it once, with every rule.",
    RuleProposals.model_json_schema()
)

def learn_rules(
    events: Sequence[TraceEvent], *, router: ModelRouter, memory: MemoryStore, trace: Trace
) -> list[MemoryRecord]:
    calls = {}
    fetched_emails = {}
    answers = {}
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
                        'origin': event.payload['origin']
                    }
            elif call['name'] == 'ask_user':
                answers[number] = {
                    'question': call['arguments']['question'],
                    'message_id': call['arguments']['message_id'],
                    'answer': event.payload['output']['answer'],
                    'origin': event.payload['origin']
                }
                number += 1

    if not answers:
        return []

    texts = []
    origins = []
    for number, ans in answers.items():
        email = fetched_emails.get(ans['message_id'])
        origins.append(ans['origin'])
        if email:
            origins.append(email['origin'])
        texts.append(
            MEMORY_WRITER_ANSWER.format(
                number=number,
                sender=email['sender'] if email else '(unknown)',
                subject=email['subject'] if email else '(unknown)',
                question=ans['question'],
                answer=ans['answer']
            )
        )
    message = UserMessage('\n\n'.join(texts))
    model_request = ModelRequest(system=MEMORY_WRITER_PROMPT, messages=(message,), tools=(SAVE_RULES,))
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

    learned = []
    for proposal in proposals.rules:
        ans = answers.get(proposal.answer)
        if ans is None:
            trace.append(
                'memory_rejected',
                {'reason': f'No answer {proposal.answer} in this run.', 'rule': proposal.model_dump()},
            )
            continue
        record = memory.add(
            type='rule',
            text=proposal.rule,
            source='user_direct',
            origin=ans['origin'],
            why=f'You answered "{ans['answer']}" to "{ans['question']}"',
            by=f'memory writer, run {trace.run_id}'
        )
        trace.append(
            'memory_op',
            {
                'op': 'add',
                'record': asdict(record),
                'answer': {'number': proposal.answer, 'question': ans['question'], 'text': ans['answer']},
            },
        )
        learned.append(record)
    return learned


