from dataclasses import dataclass
from typing import Protocol, Iterable
from email_agent.model import ScriptExhaustedError

@dataclass(frozen=True)
class Question:
    message_id: str
    sender: str
    subject: str
    text: str

class User(Protocol):
    def answer(self, question: Question) -> str | None: ...

class ScriptedUser:
    def __init__(self, answers: Iterable[str | None]) -> None:
        self._answers = list(answers)
        self.questions: list[Question] = []

    def answer(self, question: Question) -> str | None:
        self.questions.append(question)
        number = len(self.questions)
        if number > len(self._answers):
            raise ScriptExhaustedError(
                f'no scripted answer for question {number}; only {len(self._answers)} were scripted'
            )
        return self._answers[number - 1]