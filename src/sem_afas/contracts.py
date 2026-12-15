from dataclasses import dataclass
from enum import Enum
from typing import Protocol

Offset = tuple[int, int, int]  # Z, X, Y


class Action(Enum):
    STOP = (0, 0, 0)
    Z_MINUS_2 = (-2, 0, 0)
    Z_MINUS_1 = (-1, 0, 0)
    Z_PLUS_1 = (1, 0, 0)
    Z_PLUS_2 = (2, 0, 0)
    X_MINUS_2 = (0, -2, 0)
    X_MINUS_1 = (0, -1, 0)
    X_PLUS_1 = (0, 1, 0)
    X_PLUS_2 = (0, 2, 0)
    Y_MINUS_2 = (0, 0, -2)
    Y_MINUS_1 = (0, 0, -1)
    Y_PLUS_1 = (0, 0, 1)
    Y_PLUS_2 = (0, 0, 2)


@dataclass(frozen=True)
class Observation:
    image: memoryview  # Read-only 2D uint8 buffer.
    relative_position: Offset
    last_action: Action | None
    moves_remaining: int


@dataclass(frozen=True)
class Result:
    outcome: str
    final_distance: int


class Controller(Protocol):
    def choose(self, history: tuple[Observation, ...]) -> Action: ...


class Episode(Protocol):
    def first(self) -> Observation: ...
    def move(self, action: Action, remaining: int) -> Observation | None: ...
    def finish(self) -> Result: ...
