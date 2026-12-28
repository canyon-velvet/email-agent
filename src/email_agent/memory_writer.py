"""The memory writer: after a triage run, the user's answers become rules.

    learn_rules(the run's trace events) -> every change it made to memory
      find each answered question, and its message's sender and subject
      no answers, or memory has already learned from this run: no model call
      one writer at a time: another waits, and on the same run then finds it learned from
      call 1: ask a model to word each lasting preference as a rule
      keep each rule that cites one of the run's answers; reject and log the rest
      search memory's rules for each rule (never facts); add at once each that finds none
      call 2: show each other rule, a candidate, with the rules its search found;
        the model picks add, update or delete one of those records, or no-op
      apply the first operation for each candidate if the code allows it; reject and log
        the rest, and each candidate left out
      a reply in words, to either call, gets one reminder to call the tool, in the same
        conversation
      a reply that doesn't fit its schema raises ModelError; nothing more changes
      once the writer finishes, memory marks the run learned from

Only the user's answers make rules, and code enforces it, not the prompt: a rule that
cites no answer of this run is never stored, and an update or delete may only name a
record shown with its candidate. The model is sent the answers, the questions, and each
message's sender and subject, not the messages. But the agent wrote the questions after
reading them, and anything else the run read, so call 1 is routed by the most sensitive
origin in the whole run, and call 2 by that and the records it shows. Each rule the
writer writes is tagged like the most recent call: call 1's tag for a rule added at
once, call 2's for anything written after it.

The run is marked only after the writer finishes, so a run whose learning raised,
for a reply it can't use too, can be learned from again. A crash between the last
change and the mark repeats the work next time. Mostly that's harmless: a rule already
added is found by its own search and shown to the model as stored. But a withdrawal
isn't: its rule was deleted, so its search finds nothing, and the withdrawal itself
(such as "Stop archiving...") is added as a rule.
"""

from collections.abc import Sequence
from dataclasses import asdict, replace
from typing import Annotated, Any, Literal

from pydantic import AfterValidator, BaseModel, ConfigDict, Field, ValidationError

from email_agent.agent import as_json
from email_agent.mail.mail_provider import DataOrigin
from email_agent.memory import (
    MemoryChange,
    MemoryRecord,
    MemoryStore,
    RecordChangedError,
    RecordNotFoundError,
)
from email_agent.model import (
    ModelClient,
    ModelError,
    ModelReply,
    ModelRequest,
    StopReason,
    ToolSchema,
    UserMessage,
)
from email_agent.prompts import (
    MEMORY_RECONCILE_CANDIDATE,
    MEMORY_RECONCILE_PROMPT,
    MEMORY_RECONCILE_RECORD,
    MEMORY_TOOL_REMINDER,
    MEMORY_WRITER_ANSWER,
    MEMORY_WRITER_PROMPT,
)
from email_agent.router import ModelRouter, RoutingDecision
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
        ),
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


class Operation(BaseModel):
    """What to do with one candidate rule."""

    model_config = ConfigDict(extra='forbid')

    candidate: int = Field(description='The number of the candidate, as in "Candidate 2".')
    op: Literal['add', 'update', 'delete', 'no-op']
    record: int | None = Field(
        default=None,
        description='For update and delete: the number of the record, as in "Record 3".',
    )
    rule: Annotated[str, AfterValidator(_has_text)] | None = Field(
        default=None, description="For update: the record's new text."
    )


class Operations(BaseModel):
    """The operation chosen for each candidate rule."""

    model_config = ConfigDict(extra='forbid')

    operations: list[Operation] = Field(description='An operation for every candidate.')


CHOOSE_OPERATIONS = ToolSchema(
    'choose_operations',
    'Save the operation chosen for each candidate rule. Call it once, with every operation.',
    Operations.model_json_schema(),
)


def writer_credit(run_id: str) -> str:
    """Who the change log credits with each change learned from the run `run_id`."""
    return f'memory writer, run {run_id}'


def learn_rules(
    events: Sequence[TraceEvent],
    *,
    router: ModelRouter,
    memory: MemoryStore,
    trace: Trace,
    search_limit: int,
    run_id: str,
) -> list[MemoryChange]:
    """Turn the answers in a run's trace into rules, and return every change it made.

    `events` are the run `run_id`'s, and the change log credits each change to it. A run
    without answers sends nothing; so does one memory has already learned from, and
    nothing changes. One writer at a time learns into a store: another waits, then
    checks. Otherwise, once the writer finishes, the run is marked learned
    from. `trace` gets each model request and reply, then a `memory_op` event for each
    operation, and a `memory_rejected` event for each one rejected and each candidate
    the second reply leaves out: it's the run's own trace after triage, a new run's for
    memory learn. A rejection names a `rule` exactly when that rule goes unsaved.

    Raises RoutingError, before sending a request, if no model in `router` may see what
    it holds, and ModelError if a model call fails or replies with something the writer
    can't use; either leaves the run unmarked. If the second call raises, the rules
    added before it stay in memory and its change log, but aren't returned.
    """
    answers, emails = _read_run(events)
    if not answers:
        return []
    # Two writers on one run, such as memory learn while triage still learns from it,
    # would both apply its answers: the second waits, then finds it learned from (#55).
    with memory.learning_lock():
        if memory.has_learned_from(run_id):
            return []
        return _learn(answers, emails, events, router, memory, trace, search_limit, run_id)


def _learn(
    answers: dict[int, dict[str, Any]],
    emails: dict[str, dict[str, Any]],
    events: Sequence[TraceEvent],
    router: ModelRouter,
    memory: MemoryStore,
    trace: Trace,
    search_limit: int,
    run_id: str,
) -> list[MemoryChange]:
    """learn_rules, once it holds the learning lock and the run is yet to be learned from."""
    # The agent wrote each question after reading whatever it had read so far, so the
    # request is as sensitive as anything in the run.
    origins = [e.payload['origin'] for e in events if e.type == 'tool_output']
    request = _rules_request(answers, emails)
    proposals, decision = _ask(router, origins, request, RuleProposals, trace)

    by = writer_credit(run_id)
    learned: list[MemoryChange] = []
    pending: list[tuple[ProposedRule, list[MemoryRecord], dict[str, Any]]] = []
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
        # Only the user's rules are the writer's to change, never facts read in email.
        # Not a use, so not counted: the agent didn't follow these rules (#55).
        found = memory.search(proposal.rule, limit=search_limit, count=False)
        found = [r for r in found if r.type == 'rule']
        if found:
            pending.append((proposal, found, ans))
            continue
        # Nothing similar is stored, so there is nothing to reconcile.
        change = _add(memory, proposal.rule, decision.tag, why=_why(ans), by=by)
        _log(trace, 'add', proposal, ans, change)
        learned.append(change)
    if not pending:
        memory.mark_learned(run_id)
        return learned

    # The records shown may hold real email, so they count toward the route too.
    shown = [r.origin for _, found, _ in pending for r in found]
    chosen, decision = _ask(router, origins + shown, _reconcile_request(pending), Operations, trace)
    handled: set[int] = set()  # one operation per candidate: its first, even if rejected
    for operation in chosen.operations:
        rejected: dict[str, Any] = {'operation': operation.model_dump()}
        try:
            # Check before indexing: pending[0 - 1] and pending[-1 - 1] are valid Python.
            if not 1 <= operation.candidate <= len(pending):
                raise _Rejected(f'No candidate {operation.candidate}.')
            if operation.candidate in handled:
                raise _Rejected(f'Candidate {operation.candidate} already has an operation.')
            handled.add(operation.candidate)
            proposal, found, ans = pending[operation.candidate - 1]
            # From here, a rejection uses up the candidate's turn: its rule goes unsaved.
            rejected['rule'] = proposal.model_dump()
            change = _apply(
                memory, operation, proposal.rule, found, decision.tag, why=_why(ans), by=by
            )
        except _Rejected as e:
            trace.append('memory_rejected', {'reason': str(e), **rejected})
            continue
        _log(trace, operation.op, proposal, ans, change)
        if change is not None:
            learned.append(change)
    for number, (proposal, _, _) in enumerate(pending, start=1):
        if number not in handled:
            trace.append(
                'memory_rejected',
                {'reason': f'No operation for candidate {number}.', 'rule': proposal.model_dump()},
            )
    memory.mark_learned(run_id)
    return learned


def has_answers(events: Sequence[TraceEvent]) -> bool:
    """Whether a run's trace holds an answer, so there is something to learn from."""
    answers, _ = _read_run(events)
    return bool(answers)


def _read_run(
    events: Sequence[TraceEvent],
) -> tuple[dict[int, dict[str, Any]], dict[str, dict[str, Any]]]:
    """The run's answers, numbered from 1 as the model cites them, and the emails it fetched."""
    calls: dict[str, dict[str, Any]] = {}  # call ID -> the tool_call event's payload
    fetched_emails: dict[str, dict[str, Any]] = {}  # message ID -> sender, subject
    answers: dict[int, dict[str, Any]] = {}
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
    return answers, fetched_emails


def _rules_request(
    answers: dict[int, dict[str, Any]], emails: dict[str, dict[str, Any]]
) -> ModelRequest:
    """Call 1: each answer, with its question and its message's sender and subject."""
    texts: list[str] = []
    for number, ans in answers.items():
        # None for a message no fetch in this run listed, such as one already read.
        email = emails.get(ans['message_id'])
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
    return ModelRequest(system=MEMORY_WRITER_PROMPT, messages=(message,), tools=(SAVE_RULES,))


def _reconcile_request(
    pending: list[tuple[ProposedRule, list[MemoryRecord], dict[str, Any]]],
) -> ModelRequest:
    """Call 2: each candidate, numbered from 1, with the records its search found."""
    text = '\n\n'.join(
        MEMORY_RECONCILE_CANDIDATE.format(
            number=n,
            rule=proposal.rule,
            records='\n'.join(MEMORY_RECONCILE_RECORD.format(id=r.id, text=r.text) for r in found),
        )
        for n, (proposal, found, _) in enumerate(pending, start=1)
    )
    return ModelRequest(
        system=MEMORY_RECONCILE_PROMPT, messages=(UserMessage(text),), tools=(CHOOSE_OPERATIONS,)
    )


def _ask[M: BaseModel](
    router: ModelRouter,
    origins: list[DataOrigin],
    request: ModelRequest,
    schema: type[M],
    trace: Trace,
) -> tuple[M, RoutingDecision]:
    """Route and send `request`, trace both sides, and read its one tool call as `schema`.

    A reply in words, with no tool call, gets one reminder to call the tool: the model
    may say there is nothing to save, and not every model can be made to call a tool
    (#58). The reminder continues the conversation with the same model, so it adds
    nothing to route.

    Raises ModelError, after a `memory_rejected` event, if the last reply isn't exactly
    one call to the request's tool, or the call breaks the schema: a reply the writer
    can't use is a failed call, so the run isn't marked learned from.
    """
    client, decision = router.route(origins)
    reply = _send(client, decision, request, trace)
    tool = request.tools[0].name
    # Not after a refusal, which asking again won't change, or a reply that ran out of
    # room. A reply with tool calls would need their results first, so it gets none either.
    if reply.stop_reason == StopReason.END_TURN and not reply.message.tool_calls:
        reminder = UserMessage(MEMORY_TOOL_REMINDER.format(tool=tool))
        request = replace(request, messages=(*request.messages, reply.message, reminder))
        reply = _send(client, decision, request, trace)
    calls = reply.message.tool_calls
    if reply.stop_reason != StopReason.TOOL_USE or len(calls) != 1 or calls[0].name != tool:
        reason = f'The reply was not one {tool} call.'
        trace.append('memory_rejected', {'reason': reason})
        raise ModelError(reason)
    try:
        return schema.model_validate(calls[0].arguments), decision
    except ValidationError as e:
        reason = f'The {tool} call broke the schema: {e}'
        trace.append('memory_rejected', {'reason': reason})
        raise ModelError(reason) from None


def _send(
    client: ModelClient, decision: RoutingDecision, request: ModelRequest, trace: Trace
) -> ModelReply:
    """Send `request` to `client`, and trace the request and the reply."""
    trace.append(
        'model_request',
        {
            **asdict(decision),
            'system': request.system,
            'tools': [t.name for t in request.tools],
            'messages': [as_json(m) for m in request.messages],
        },
    )
    reply = client.complete(request)
    trace.append(
        'model_reply',
        {
            **asdict(reply.message),
            'stop_reason': reply.stop_reason,
            'usage': asdict(reply.usage),
        },
    )
    return reply


class _Rejected(Exception):
    """An operation the code doesn't allow. The message says why."""


def _apply(
    memory: MemoryStore,
    operation: Operation,
    rule: str,
    found: list[MemoryRecord],
    origin: DataOrigin,
    *,
    why: str,
    by: str,
) -> MemoryChange | None:
    """Apply `operation` to the candidate `rule`, and return the change: None for a no-op.

    Raises _Rejected unless an update or delete names a record in `found`, the records
    shown with this candidate, and that record still exists as it was shown: changed
    since, by you or an earlier operation, it would be overwritten. An update also
    needs text.
    """
    if operation.op == 'no-op':
        return None
    if operation.op == 'add':
        return _add(memory, rule, origin, why=why, by=by)
    shown = next((r for r in found if r.id == operation.record), None)
    if shown is None:
        raise _Rejected(f'Record {operation.record} was not shown with this candidate.')
    try:
        if operation.op == 'delete':
            return memory.delete(shown.id, why=why, by=by, expected=shown)
        if operation.rule is None:
            raise _Rejected('An update needs the new text.')
        return memory.update(
            shown.id, text=operation.rule, origin=origin, why=why, by=by, expected=shown
        )
    except RecordNotFoundError:  # deleted since: by an earlier operation, or by you
        raise _Rejected(f'Record {shown.id} no longer exists.') from None
    except RecordChangedError:
        raise _Rejected(f'Record {shown.id} changed after it was shown.') from None


def _add(memory: MemoryStore, rule: str, origin: DataOrigin, *, why: str, by: str) -> MemoryChange:
    """Add `rule`, and return the change the store logged for it."""
    record = memory.add(type='rule', text=rule, source='user_direct', origin=origin, why=why, by=by)
    return MemoryChange(
        at=record.created_at,
        record_id=record.id,
        action='add',
        before=None,
        after=record,
        why=why,
        by=by,
    )


def _why(ans: dict[str, Any]) -> str:
    return f'You answered "{ans["answer"]}" to "{ans["question"]}"'


def _log(
    trace: Trace,
    op: str,
    proposal: ProposedRule,
    ans: dict[str, Any],
    change: MemoryChange | None,
) -> None:
    """Log one operation with the record before and after it: both None for a no-op."""
    trace.append(
        'memory_op',
        {
            'op': op,
            'rule': proposal.rule,
            'before': asdict(change.before) if change and change.before else None,
            'after': asdict(change.after) if change and change.after else None,
            'answer': {
                'number': proposal.answer,
                'question': ans['question'],
                'text': ans['answer'],
            },
        },
    )
