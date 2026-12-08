"""The user the agent can ask: one question at a time, about one message.

The CLI's user types answers at the terminal; tests use a scripted user, the
human-side counterpart of the scripted model.
"""

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Protocol

from email_agent.model import ScriptExhaustedError


@dataclass(frozen=True)
class Question:
    """What the agent asks about a message, with the headers the user sees beside it."""

    message_id: str
    sender: str
    subject: str
    text: str


class User(Protocol):
    """Someone who can answer the agent's questions."""

    def answer(self, question: Question) -> str | None:
        """Return the answer, or None if no one can answer."""
        ...


class ScriptedUser:
    """A user who gives pre-written answers, in order, and records each question.

    A spy, like ScriptedModelClient: tests script the user's side, then check exactly
    what the agent asked in `questions`. An answer of None means no one answered.
    Running out of answers raises ScriptExhaustedError, so an agent that asks too often
    fails the test loudly.
    """

    def __init__(self, answers: Iterable[str | None]) -> None:
        self._answers = list(answers)
        self.questions: list[Question] = []

    def answer(self, question: Question) -> str | None:
        """Record the question, then return the next scripted answer."""
        self.questions.append(question)  # first, so the question that runs out is kept
        number = len(self.questions)
        if number > len(self._answers):
            raise ScriptExhaustedError(
                f'no scripted answer for question {number}; only {len(self._answers)} were scripted'
            )
        return self._answers[number - 1]
