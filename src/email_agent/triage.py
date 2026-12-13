"""Triage: one agent run on the unread mail, and what it changed in the mailbox.

The agent loop is general: the triage task, system prompt and tools are what make a
run a triage. What changed is worked out by code, from mailbox snapshots taken before and
after the run, not from what the model says it did, so the CLI can show it and evals
can score it.
"""

from dataclasses import dataclass

from email_agent.agent import RunResult, run_agent
from email_agent.mail import Draft, MailProvider
from email_agent.memory import MemoryStore
from email_agent.prompts import TRIAGE_SYSTEM_PROMPT, TRIAGE_TASK
from email_agent.router import ModelRouter
from email_agent.tools import MAIL_TOOLS, AskUser, SearchMemory, Tool
from email_agent.trace import Trace
from email_agent.user import User


@dataclass(frozen=True)
class MessageChange:
    """What a run did to one message: the labels it added and removed, and its drafts.

    Labels are sorted by name, so the same change always prints the same way.
    """

    message_id: str
    added: tuple[str, ...]
    removed: tuple[str, ...]
    drafts: tuple[Draft, ...]


@dataclass(frozen=True)
class TriageRun:
    """How a triage run ended, and each message it changed, in mailbox order."""

    result: RunResult
    changes: list[MessageChange]


def mailbox_changes(
    before: dict[str, frozenset[str]],
    after: dict[str, frozenset[str]],
    drafts: list[Draft],
) -> list[MessageChange]:
    """Compare two snapshots, plus the drafts created between them, message by message.

    Returns only the messages that changed, in `before`'s order. Only messages in
    `before` are compared: with a provider where mail can arrive mid-run (Gmail, later),
    a new message is left out, along with any draft the run made for it.
    """
    message_changes = []
    for msg_id in before.keys():
        added = tuple(sorted(after[msg_id] - before[msg_id]))
        removed = tuple(sorted(before[msg_id] - after[msg_id]))
        replies = tuple(d for d in drafts if d.in_reply_to == msg_id)
        if added or removed or replies:
            message_changes.append(
                MessageChange(message_id=msg_id, added=added, removed=removed, drafts=replies)
            )
    return message_changes


def run_triage(
    mailbox: MailProvider,
    router: ModelRouter,
    trace: Trace,
    user: User,
    memory: MemoryStore,
    *,
    search_limit: int,
) -> TriageRun:
    """Run the agent on the unread mail with the triage prompt, and diff the mailbox.

    The agent gets the mail tools, search_memory over `memory` (at most `search_limit`
    records a search), and ask_user, whose questions `user` answers. Takes a started
    trace rather than a folder, so the caller still has the run ID if the run raises:
    RoutingError before any request, or ModelError from the model.
    """
    before = mailbox.snapshot()
    before_drafts_count = len(mailbox.list_drafts())
    tools: list[Tool] = [cls(mailbox) for cls in MAIL_TOOLS]
    tools += [SearchMemory(memory, search_limit), AskUser(mailbox, user)]

    result = run_agent(
        TRIAGE_TASK,
        tools=tools,
        mailbox=mailbox,
        router=router,
        trace=trace,
        system=TRIAGE_SYSTEM_PROMPT,
    )
    after = mailbox.snapshot()
    drafts = mailbox.list_drafts()[before_drafts_count:]  # drafts are listed oldest first
    return TriageRun(result, mailbox_changes(before, after, drafts))
