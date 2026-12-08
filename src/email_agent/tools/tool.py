"""The tool protocol: how every agent tool declares its inputs and outputs, and fails.

The loop calls a tool with the arguments the model wrote, as a plain dict:

    tool.call(arguments) -> ToolOutcome(output, origin)
      validate the arguments against the tool's input model
      run the tool's own work
      turn the expected failures (bad arguments, an unknown ID) into a ToolError
      tag the outcome, errors included, with the tool's origin_of(output)

A tool gets what it works on from whoever builds it: a mail tool its mailbox, and so
on. The caller chooses the tool set and hands it to the loop.

Inputs, outputs and errors are pydantic models, because they cross the boundary with
the model: arguments arrive as JSON it wrote, and outputs go back as JSON it reads.
The origin stays outside them, so the model never sees what decides routing.
"""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from email_agent.mail.mail_provider import DataOrigin, MailProvider, MessageNotFoundError
from email_agent.model.model_client import ToolSchema


class ToolInput(BaseModel):
    """The base of every tool's input: a required, non-empty `reason`.

    Unknown arguments are refused, so a misspelled one is an error rather than
    silently ignored. Subclasses inherit that, and it puts
    `"additionalProperties": false` in the schema, as strict tool use requires.
    """

    model_config = ConfigDict(extra='forbid')
    reason: str = Field(
        min_length=1,
        description=(
            'One sentence on why you are making this call, for example "Check whether '
            'this invoice needs a reply." It is recorded so your actions can be reviewed.'
        ),
    )


class ToolError(BaseModel):
    """A failure the model can act on: what went wrong, and what to do next."""

    error: Literal['invalid_arguments', 'not_found', 'unknown_tool', 'no_answer']
    message: str


@dataclass(frozen=True)
class ToolOutcome:
    """What a call produced (the tool's output, or a ToolError) and its data origin."""

    output: BaseModel
    origin: DataOrigin


class Tool(ABC):
    """An agent tool.

    Each subclass sets `name`, `description` (a prompt: what the tool does, when to
    use it, what it returns) and `input_model`, and writes `run` and `origin_of`.
    Everything else, validation, errors and origin tagging, comes from `call`.
    """

    name: ClassVar[str]
    description: ClassVar[str]
    input_model: ClassVar[type[ToolInput]]

    @classmethod
    def schema(cls) -> ToolSchema:
        """Describe this tool for a model request, with its input model's JSON schema."""
        return ToolSchema(cls.name, cls.description, cls.input_model.model_json_schema())

    def call(self, arguments: dict[str, Any]) -> ToolOutcome:
        """Run the tool on the arguments the model wrote.

        Bad arguments or an unknown message ID come back as a ToolError, never an
        exception. Any other exception is a bug, and is raised.
        """
        try:
            args = self.input_model.model_validate(arguments)
        except ValidationError as e:
            # e.g. "message_id: Field required; id: Extra inputs are not permitted"
            problems = '; '.join(
                f'{".".join(str(part) for part in error["loc"])}: {error["msg"]}'
                for error in e.errors()
            )
            message = f'Invalid arguments ({problems}). Fix them and call {self.name} again.'
            error = ToolError(error='invalid_arguments', message=message)
            return ToolOutcome(error, self.origin_of(error))

        try:
            output = self.run(args)
        except MessageNotFoundError as e:
            message = f"No message with ID '{e}'. Use an ID from fetch_unread_emails."
            error = ToolError(error='not_found', message=message)
            return ToolOutcome(error, self.origin_of(error))
        return ToolOutcome(output, self.origin_of(output))

    @abstractmethod
    def run(self, args: Any) -> BaseModel:
        """Do the tool's work. `args` is already valid: an instance of `input_model`.

        Raise MessageNotFoundError for an unknown ID; `call` reports it to the model.
        Any other expected failure, such as ask_user getting no answer, is returned as
        a ToolError, which goes back to the model like any output.
        """
        ...

    @abstractmethod
    def origin_of(self, output: BaseModel) -> DataOrigin:
        """Where the data in `output` came from (a ToolError included), for the router.

        There is no default: a tool that didn't say could pass real email off as safe
        for the cloud, so a subclass without it can't be created.
        """
        ...


class MailTool(Tool):
    """A tool that works on a mailbox: everything it returns has the mailbox's origin."""

    def __init__(self, mailbox: MailProvider) -> None:
        self._mailbox = mailbox

    def origin_of(self, output: BaseModel) -> DataOrigin:
        return self._mailbox.data_origin
