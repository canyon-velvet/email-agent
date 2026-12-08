from email_agent.tools.tool import MailTool, ToolInput, ToolError
from pydantic import BaseModel, Field
from email_agent.user import Question
from email_agent.mail.mail_provider import MailProvider
from email_agent.user import User

NO_ANSWER = (
    'No one is there to answer. Decide from the message alone, or leave it '
    "unchanged, and don't ask again in this run."
)

class AskUserInput(ToolInput):
    message_id: str = Field(
        description='The ID of the message the question is about, exactly as fetch_unread_emails gave it.'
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
    name = 'ask_user'
    description = (
        'Ask the user one question about a message, and wait for their answer. Use it only '
        "when the right action is the user's choice and the message doesn't make it clear. "
        "The user sees the message's sender and subject with your question. Returns their "
        'answer, or an error if no one is there to answer.'
    )
    input_model = AskUserInput

    def __init__(self, mailbox: MailProvider, user: User):
        super().__init__(mailbox)
        self._user = user

    def run(self, args: AskUserInput) -> BaseModel:
        message = self._mailbox.get_message(args.message_id)
        answer = self._user.answer(
            Question(message.id, message.sender, message.subject, args.question)
        )
        if answer is None:
            return ToolError(error='no_answer', message=NO_ANSWER)
        return UserAnswer(answer=answer)
        

    