from dataclasses import dataclass, field
from typing import Literal


@dataclass
class Option:
    id: str
    text: str
    value: float | None = None  # Score 的等级数值


@dataclass
class Question:
    kind: Literal["choice", "noul", "score"]
    text: str
    options: list[Option] = field(default_factory=list)


@dataclass
class DecisionRequest:
    state: str
    questions: dict[str, Question]