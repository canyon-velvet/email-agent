"""ask_user: the agent asks the user one question about a message, and waits for the answer."""

from pydantic import BaseModel, Field

from email_agent.mail.mail_provider import MailProvider
from email_agent.tools.tool import MailTool, ToolError, ToolInput
from email_agent.user import Question, User

NO_ANSWER = (
    'No one is there to answer. Decide from the message alone, leave it unchanged if '
    "that isn't enough, and don't ask again in this run."
)


class AskUserInput(ToolInput):
    message_id: str = Field(
        description=(
            'The ID of the message the question is about, exactly as fetch_unread_emails gave it.'
        )
    )
    question: str = Field(
        min_length=1,
        description=(
            'One specific question the user can answer in a few words, such as "Keep '
            'newsletters from Acme in the inbox, or archive them?"'
        ),
    )


class UserAnswer(BaseModel):
    answer: str


class AskUser(MailTool):
    """Ask the user about a message, shown with its sender and subject.

    The answer has the mailbox's origin: it's about the mailbox's mail, so it may go
    only where that mail may.
    """

    name = 'ask_user'
    description = (
        'Ask the user one question about a message, and wait for their answer. Use it only '
        "when the right action is the user's choice and the message doesn't make it clear. "
        "The user sees the message's sender and subject with your question. Returns their "
        'answer, or an error if no one is there to answer.'
    )
    input_model = AskUserInput

    def __init__(self, mailbox: MailProvider, user: User) -> None:
        super().__init__(mailbox)
        self._user = user

    def run(self, args: AskUserInput) -> BaseModel:
        # Look the message up first: a question about an unknown ID is never asked.
        message = self._mailbox.get_message(args.message_id)
        answer = self._user.answer(
            Question(message.id, message.sender, message.subject, args.question)
        )
        if answer is None:
            return ToolError(error='no_answer', message=NO_ANSWER)
        return UserAnswer(answer=answer)
