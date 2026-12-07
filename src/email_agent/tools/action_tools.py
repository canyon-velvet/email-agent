"""The triage action tools: every change the agent can make to the mailbox.

Each label action reports the change it made as a LabelChange, so the trace shows
every mailbox change next to the tool call that caused it. There is no tool that
sends or forwards mail: draft_reply only saves a draft for the user to review.
"""

import unicodedata

from pydantic import BaseModel, Field, field_validator

from email_agent.mail.mail_provider import SYSTEM_LABELS
from email_agent.tools.tool import Tool, ToolInput, MailTool


class LabelChange(BaseModel):
    """The labels a label action added to and removed from one message, by name.

    It reports what the action applied, not a before/after diff: starring a message
    that is already starred still reports STARRED as added.
    """

    message_id: str
    added: list[str] = []
    removed: list[str] = []


class DraftCreated(BaseModel):
    """A new draft reply: its ID, and the message and thread it answers."""

    draft_id: str
    thread_id: str
    in_reply_to: str


class MessageInput(ToolInput):
    """The input of an action on one message."""

    message_id: str = Field(
        description='The ID of the message, exactly as fetch_unread_emails gave it.'
    )


class ApplyLabelInput(MessageInput):
    label_name: str = Field(
        description=(
            'The name of a user label, such as "Finance" or "Travel". It is created '
            'if it does not exist yet. System labels such as INBOX, STARRED or SPAM are '
            'not allowed: use the tool for that action instead.'
        )
    )

    @field_validator('label_name')
    @classmethod
    def check_label_name(cls, value: str) -> str:
        """Refuse a blank or system label name, here as bad arguments the model can fix,
        and drop surrounding spaces so ' Finance ' and 'Finance' are the same label.

        A control character is refused too: a newline in a label could forge a line in the
        changes `email-agent triage` prints.
        """
        name = value.strip()
        if not name or name.upper() in SYSTEM_LABELS:
            raise ValueError(
                'must be a user label name, not blank or a system label such as INBOX; '
                'to star, mark as read, archive, report spam or trash a message, use '
                'that tool instead'
            )
        if any(unicodedata.category(c) == 'Cc' for c in name):
            raise ValueError('must not contain control characters such as a newline')
        return name


class DraftReplyInput(MessageInput):
    body: str = Field(
        min_length=1,
        description=(
            'The reply, as plain text, ready for the user to review and send. State only '
            'facts you have from the email or from the user; if you do not have them, '
            'write a short holding reply instead.'
        ),
    )


class StarEmail(MailTool):
    name = 'star_email'
    description = (
        'Star a message. It stays in the inbox, and its read state is unchanged. Returns '
        'the labels added.'
    )
    input_model = MessageInput

    def run(self, args: MessageInput) -> LabelChange:
        self._mailbox.star(args.message_id)
        return LabelChange(message_id=args.message_id, added=['STARRED'])


class MarkAsRead(MailTool):
    name = 'mark_as_read'
    description = (
        'Mark a message as read. It stays in the inbox unless you also archive it. '
        'Returns the labels removed.'
    )
    input_model = MessageInput

    def run(self, args: MessageInput) -> LabelChange:
        self._mailbox.mark_read(args.message_id)
        return LabelChange(message_id=args.message_id, removed=['UNREAD'])


class ArchiveEmail(MailTool):
    name = 'archive_email'
    description = (
        'Archive a message: remove it from the inbox. It keeps its other labels and is '
        'not deleted, and archiving does not mark it as read. Returns the labels removed.'
    )
    input_model = MessageInput

    def run(self, args: MessageInput) -> LabelChange:
        self._mailbox.archive(args.message_id)
        return LabelChange(message_id=args.message_id, removed=['INBOX'])


class ReportSpam(MailTool):
    name = 'report_spam'
    description = (
        'Report a message as spam: move it out of the inbox into spam. Use it for scams, '
        'phishing and unsolicited bulk mail, not for mail that is merely unwanted; archive '
        'that instead. Returns the labels added and removed.'
    )
    input_model = MessageInput

    def run(self, args: MessageInput) -> LabelChange:
        self._mailbox.report_spam(args.message_id)
        return LabelChange(message_id=args.message_id, added=['SPAM'], removed=['INBOX'])


class TrashEmail(MailTool):
    name = 'trash_email'
    description = (
        'Move a message to the trash. It leaves the inbox listing, and keeps its other '
        'labels so a restore puts it back where it was; there is no need to archive it '
        'too. Trashed mail is deleted for good after a while, so use this only for mail '
        'with nothing worth keeping, and prefer archive_email when in doubt. Returns the '
        'label added.'
    )
    input_model = MessageInput

    def run(self, args: MessageInput) -> LabelChange:
        self._mailbox.trash(args.message_id)
        return LabelChange(message_id=args.message_id, added=['TRASH'])


class ApplyLabel(MailTool):
    name = 'apply_label'
    description = (
        'Add a user label to a message, such as "Finance" or "Travel", creating the label '
        'if needed. A message can have several labels, and labelling it does not remove '
        'it from the inbox. Returns the label added.'
    )
    input_model = ApplyLabelInput

    def run(self, args: ApplyLabelInput) -> LabelChange:
        self._mailbox.apply_label(args.message_id, args.label_name)
        return LabelChange(message_id=args.message_id, added=[args.label_name])


class DraftReply(MailTool):
    name = 'draft_reply'
    description = (
        'Write a reply to a message and save it as a draft on its thread, for the user '
        'to review and send. This never sends email; nothing you can do sends email. '
        "Each call creates a new draft, so draft each reply once. Returns the draft's ID."
    )
    input_model = DraftReplyInput

    def run(self, args: DraftReplyInput) -> DraftCreated:
        draft = self._mailbox.create_draft(args.message_id, args.body)
        return DraftCreated(
            draft_id=draft.id, thread_id=draft.thread_id, in_reply_to=draft.in_reply_to
        )
