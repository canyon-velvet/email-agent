from dataclasses import dataclass

from email_agent.agent import RunResult, run_agent
from email_agent.mail import Draft, MailProvider
from email_agent.prompts import TRIAGE_SYSTEM_PROMPT, TRIAGE_TASK
from email_agent.router import ModelRouter
from email_agent.trace import Trace

@dataclass(frozen=True)
class MessageChange:
    message_id: str
    added: tuple[str, ...]
    removed: tuple[str, ...]
    drafts: tuple[Draft, ...]

@dataclass(frozen=True)
class TriageRun:
    result: RunResult
    changes: list[MessageChange]

def mailbox_changes(before, after, drafts):
    message_changes = []
    for msg_id in before.keys():
        added = tuple(sorted(after[msg_id] - before[msg_id]))
        removed = tuple(sorted(before[msg_id] - after[msg_id]))
        replies = tuple(d for d in drafts if d.in_reply_to == msg_id)
        if added or removed or replies:
            message_changes.append(
                MessageChange(
                    message_id=msg_id,
                    added=added,
                    removed=removed,
                    drafts=replies
                )
            )
    return message_changes

def run_triage(mailbox, router, trace):
    before = mailbox.snapshot()
    before_drafts_count = len(mailbox.list_drafts())

    result = run_agent(
        TRIAGE_TASK,
        mailbox=mailbox,
        router=router,
        trace=trace,
        system=TRIAGE_SYSTEM_PROMPT
    )
    after = mailbox.snapshot()
    drafts = mailbox.list_drafts()[before_drafts_count:]
    return  TriageRun(result, mailbox_changes(before, after, drafts))


