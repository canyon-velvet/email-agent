"""Agent tools: the tool protocol, and the tools built on it."""

from email_agent.tools.action_tools import (
    ApplyLabel,
    ArchiveEmail,
    DraftReply,
    MarkAsRead,
    ReportSpam,
    StarEmail,
    TrashEmail,
)
from email_agent.tools.ask_user import AskUser
from email_agent.tools.inbox_tools import FetchUnreadEmails, ReadEmail
from email_agent.tools.search_memory import SearchMemory
from email_agent.tools.tool import MailTool, Tool, ToolError, ToolInput, ToolOutcome

# The mail tools triage offers, in the order the model sees them: the inbox tools, then
# the triage actions. All are eager until the tool registry (M3). A tool added here is
# a new power for the agent, so test_triage pins this exact list. SearchMemory and AskUser
# aren't here: they need a memory store or a user, so triage adds them after these.
MAIL_TOOLS: tuple[type[MailTool], ...] = (
    FetchUnreadEmails,
    ReadEmail,
    StarEmail,
    MarkAsRead,
    ArchiveEmail,
    ApplyLabel,
    ReportSpam,
    TrashEmail,
    DraftReply,
)

__all__ = [
    'MAIL_TOOLS',
    'Tool',
    'MailTool',
    'ToolInput',
    'ToolError',
    'ToolOutcome',
    'FetchUnreadEmails',
    'ReadEmail',
    'StarEmail',
    'MarkAsRead',
    'ArchiveEmail',
    'ApplyLabel',
    'ReportSpam',
    'TrashEmail',
    'DraftReply',
    'AskUser',
    'SearchMemory',
]
