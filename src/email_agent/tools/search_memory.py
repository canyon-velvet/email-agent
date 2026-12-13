"""search_memory: the agent looks up what the user told it before, by keyword."""

from pydantic import BaseModel, Field

from email_agent.mail.mail_provider import DataOrigin
from email_agent.memory import MemoryStore, RecordType, Source
from email_agent.router import SENSITIVITY
from email_agent.tools.tool import Tool, ToolError, ToolInput


class SearchMemoryInput(ToolInput):
    query: str = Field(
        min_length=1,
        description=(
            'A few words that would appear in a rule about the message, such as "Acme '
            'newsletter" or "Bob invoice": the sender\'s name, key words from the subject, '
            'the kind of message. Records that match more of the words, and rarer ones, '
            'come first.'
        ),
    )


class FoundRecord(BaseModel):
    id: int
    type: RecordType
    source: Source
    text: str
    origin: DataOrigin = Field(exclude=True)  # for routing only: never shown to the model


class SearchResult(BaseModel):
    records: list[FoundRecord]


class SearchMemory(Tool):
    """Search memory for records about a message, best match first, up to `limit`.

    Not a MailTool: what it returns came from memory, not the mailbox. Its origin is the
    most sensitive among the records returned, so a record that came from real email
    keeps the rest of the run on the local model. The model sees no origins.
    """

    name = 'search_memory'
    description = (
        'Search memory for what the user has told you before: rules for handling kinds of '
        'mail, and facts learned from email. Returns the best matches first, up to a limit, '
        'each with its ID, type (rule or fact), source (user_direct: the user said it; '
        'email_derived: read in mail) and text. Search matches words, not meanings, so no '
        'records means no record uses those words.'
    )
    input_model = SearchMemoryInput

    def __init__(self, memory: MemoryStore, limit: int) -> None:
        self._memory = memory
        self._limit = limit

    def run(self, args: SearchMemoryInput) -> SearchResult:
        records = self._memory.search(args.query, self._limit)
        return SearchResult(
            records=[
                FoundRecord(id=r.id, type=r.type, source=r.source, text=r.text, origin=r.origin)
                for r in records
            ]
        )

    def origin_of(self, output: BaseModel) -> DataOrigin:
        if isinstance(output, ToolError):
            return 'public'  # bad arguments: nothing from memory
        if not isinstance(output, SearchResult):  # no default: it could hide real email
            raise TypeError(f'search_memory returned a {type(output).__name__}')
        origins: list[DataOrigin] = [record.origin for record in output.records]
        return max(origins, key=SENSITIVITY.index) if origins else 'public'
