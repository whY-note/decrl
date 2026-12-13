import json
import random
from collections import deque
from dataclasses import asdict, dataclass
from itertools import groupby
from typing import Literal

from decrl.envs.maze import DIRECTION_OFFSETS
from decrl.model.decision_schema import Option


Position = tuple[int, int]
Direction = Literal["north", "east", "south", "west"]
Outcome = Literal["in_progress", "success", "budget_exhausted"]
Difficulty = Literal["easy", "normal", "hard"]

DEFAULT_SEED = 42
DEFAULT_DIFFICULTY: Difficulty = "normal"
DIFFICULTY_STEPS: dict[Difficulty, tuple[int, int]] = {
    "easy": (6, 9),
    "normal": (12, 17),
    "hard": (20, 26),
}
DIFFICULTY_BUDGETS: dict[Difficulty, int] = {
    "easy": 20,
    "normal": 32,
    "hard": 48,
}
MAZE_SIZE = 8
DIRECTION_BITS: dict[Direction, int] = {"north": 1, "east": 2, "south": 4, "west": 8}
OPPOSITE = {"north": "south", "east": "west", "south": "north", "west": "east"}


def _move(position: Position, action_id: str, distance: int = 1) -> Position:
    row, col = position
    dr, dc = DIRECTION_OFFSETS[action_id]
    return row + dr * distance, col + dc * distance


def _room_path(
    position: Position, rooms: set[Position], edges: int, rng: random.Random,
) -> list[Position] | None:
    if not edges:
        return [position]

    remaining = rooms - {position}
    neighbors = [_move(position, direction, 2) for direction in DIRECTION_BITS]
    rng.shuffle(neighbors)
    for neighbor in neighbors:
        if neighbor in remaining:
            path = _room_path(neighbor, remaining, edges - 1, rng)
            if path:
                return [position, *path]
    return None


def _choose_endpoints(
    open_cells: set[Position], difficulty: Difficulty, rng: random.Random,
) -> tuple[Position, Position]:
    min_steps, max_steps = DIFFICULTY_STEPS[difficulty]
    starts = sorted(open_cells)
    rng.shuffle(starts)
    for start in starts:
        distances = {start: 0}
        queue = deque([start])
        while queue:
            position = queue.popleft()
            if distances[position] == max_steps:
                continue
            for direction in DIRECTION_BITS:
                neighbor = _move(position, direction)
                if neighbor in open_cells and neighbor not in distances:
                    distances[neighbor] = distances[position] + 1
                    queue.append(neighbor)
        goals = [position for position, steps in distances.items() if steps >= min_steps]
        if goals:
            return start, rng.choice(goals)
    raise RuntimeError(f"No endpoint pair for maze difficulty {difficulty!r}.")


def _generate_layout(seed: int, difficulty: Difficulty) -> tuple[tuple[str, ...], Position, Position]:
    rng = random.Random(f"{seed}:{difficulty}")
    rows = range(rng.randrange(2), MAZE_SIZE, 2)
    cols = range(rng.randrange(2), MAZE_SIZE, 2)
    rooms = {(row, col) for row in rows for col in cols}
    first = rng.choice(sorted(rooms))
    # Reserve enough room-to-room edges to reach the minimum route length.
    stack = _room_path(first, rooms, DIFFICULTY_STEPS[difficulty][0] // 2, rng)
    if stack is None:
        raise RuntimeError("Could not carve a long route through the maze rooms.")
    open_cells = set(stack)
    unvisited = rooms - open_cells
    for (row, col), (next_row, next_col) in zip(stack, stack[1:]):
        open_cells.add(((row + next_row) // 2, (col + next_col) // 2))

    # Carve a spanning tree, opening the intervening cell for each edge.
    while stack:
        position = stack[-1]
        choices = [
            direction for direction in DIRECTION_BITS
            if _move(position, direction, 2) in unvisited
        ]
        if choices:
            direction = rng.choice(choices)
            next_position = _move(position, direction, 2)
            open_cells.update((_move(position, direction), next_position))
            unvisited.remove(next_position)
            stack.append(next_position)
        else:
            stack.pop()

    # Spread extra dead ends along both outer strips without introducing cycles.
    outer_row = 0 if rows.start else MAZE_SIZE - 1
    outer_col = 0 if cols.start else MAZE_SIZE - 1
    row_openings, col_openings = {"easy": (3, 3), "normal": (3, 4), "hard": (4, 4)}[difficulty]
    open_cells.update((outer_row, col) for col in rng.sample(cols, row_openings))
    open_cells.update((row, outer_col) for row in rng.sample(rows, col_openings))
    start, goal = _choose_endpoints(open_cells, difficulty, rng)
    grid = tuple(
        "".join("." if (row, col) in open_cells else "#" for col in range(MAZE_SIZE))
        for row in range(MAZE_SIZE)
    )
    return grid, start, goal


@dataclass(frozen=True)
class MazeEvent:
    step: int
    actor: Literal["manual", "model", "verified_edge_reposition"]
    action: str
    position: Position
    next_position: Position
    collision: bool
    collision_reason: Literal["wall", "outside"] | None
    terminated: bool
    success: bool
    reward: float


@dataclass(frozen=True)
class MazeObservation:
    position: Position
    goal: Position
    local_map: tuple[str, ...]
    max_steps: int
    used_steps: int
    remaining_steps: int
    outcome: Outcome
    direction_memory: dict[str, str]
    edge_memory: tuple[str, ...]
    recent_events: tuple[MazeEvent, ...]
    candidates: tuple[Option, ...]
    forced_action: Direction | None


def serialize_observation(observation: MazeObservation) -> str:
    """Format the online state with the public fields used by NanoJev."""
    row, col = observation.position
    goal_row, goal_col = observation.goal
    recent = []
    for event in observation.recent_events:
        record = asdict(event)
        del record["reward"]
        # NanoJev calls any non-reposition action a model decision.
        if record["actor"] == "manual":
            record["actor"] = "model"
        recent.append(record)

    return "\n".join((
        f"Maze task: reach goal [{goal_row},{goal_col}] within {observation.max_steps} physical attempts. "
        f"Used: {observation.used_steps}. Remaining: {observation.remaining_steps}. "
        f"Outcome: {observation.outcome}.",
        f"Agent coordinate: ({row},{col}); zero-based row and column. Rows increase south; "
        "columns increase east. The local window is centered on A. '#': wall; '.': open; "
        "'A': agent; 'X': outside.",
        "Local map:",
        *observation.local_map,
        f"Current direction memory: {json.dumps(observation.direction_memory, separators=(',', ':'))}.",
        "Only untried directions are offered, including possible collisions. When none remain, "
        "code repositions to the nearest known frontier using only previously traversed edges; "
        "every such move consumes one attempt.",
        "Complete observed edge memory, rows indexed from zero: each two-hex-digit code is "
        "tried-mask then open-mask. Bits: north=1, east=2, south=4, west=8. A code followed by xN "
        "repeats N columns. 00 means no edge evidence, not a wall. Reverse edges of successful "
        "moves are also confirmed.",
        *observation.edge_memory,
        f"Recent physical events: {json.dumps(recent, separators=(',', ':'))}.",
    ))


class MazeEnv:
    """A seeded, partially observed Maze with one physical attempt per step."""

    def __init__(self, *, max_steps: int | None = None):
        if max_steps is not None and (type(max_steps) is not int or max_steps < 1):
            raise ValueError("The step budget must be a positive integer.")
        self._max_steps_override = max_steps
        self.reset(DEFAULT_SEED)

    def reset(self, seed: int = DEFAULT_SEED, *, difficulty: Difficulty = DEFAULT_DIFFICULTY) -> MazeObservation:
        """Start a maze reproducible from the seed and difficulty."""
        if type(seed) is not int:
            raise ValueError("The maze seed must be an integer.")
        if not isinstance(difficulty, str) or difficulty not in DIFFICULTY_STEPS:
            raise ValueError("Maze difficulty must be easy, normal, or hard.")
        self.grid, self.start, self.goal = _generate_layout(seed, difficulty)
        self.seed = seed
        self.difficulty = difficulty
        self.max_steps = self._max_steps_override or DIFFICULTY_BUDGETS[difficulty]
        self.position = self.start
        self.collisions = 0
        self.total_reward = 0.0
        self.outcome: Outcome = "in_progress"
        self._events: list[MazeEvent] = []
        self._tried: dict[Position, int] = {}
        self._open: dict[Position, int] = {}
        return self.observe()

    @property
    def events(self) -> tuple[MazeEvent, ...]:
        return tuple(self._events)

    def _tile(self, position: Position) -> str:
        row, col = position
        if 0 <= row < len(self.grid) and 0 <= col < len(self.grid[row]):
            return self.grid[row][col]
        return "X"

    def _untried(self, position: Position) -> list[Direction]:
        tried = self._tried.get(position, 0)
        return [direction for direction, bit in DIRECTION_BITS.items() if not tried & bit]

    def _reposition_direction(self) -> Direction:
        queue = deque([(self.position, None)])
        seen = {self.position}
        while queue:
            position, first_direction = queue.popleft()
            if first_direction is not None and self._untried(position):
                return first_direction
            open_mask = self._open.get(position, 0)
            for direction, bit in DIRECTION_BITS.items():
                neighbor = _move(position, direction)
                if open_mask & bit and neighbor not in seen:
                    seen.add(neighbor)
                    queue.append((neighbor, first_direction or direction))
        raise RuntimeError("No reachable exploration frontier in an unfinished maze.")

    def _actions(self) -> tuple[tuple[Option, ...], Direction | None]:
        if self.outcome != "in_progress":
            return (), None
        untried = self._untried(self.position)
        if not untried:
            return (), self._reposition_direction()
        candidates = []
        for direction in untried:
            row, col = _move(self.position, direction)
            candidates.append(Option(
                direction, f"Attempt one cell {direction} to [{row},{col}]; "
                "this direction has not been tried here.",
            ))
        return tuple(candidates), None

    def _encode_edge_row(self, row: int) -> str:
        codes = (
            f"{self._tried.get((row, col), 0):x}{self._open.get((row, col), 0):x}"
            for col in range(len(self.grid[row]))
        )
        runs = []
        for code, group in groupby(codes):
            count = sum(1 for _ in group)
            runs.append(f"{code}x{count}" if count > 1 else code)
        return f"{row}:" + ",".join(runs)

    def observe(self) -> MazeObservation:
        row, col = self.position
        local_map = tuple(
            "".join("A" if (r, c) == self.position else self._tile((r, c)) for c in range(col - 2, col + 3))
            for r in range(row - 2, row + 3)
        )
        tried, open_mask = self._tried.get(self.position, 0), self._open.get(self.position, 0)
        memory = {}
        for direction, bit in DIRECTION_BITS.items():
            memory[direction] = "open" if open_mask & bit else "blocked" if tried & bit else "untried"
        candidates, forced_action = self._actions()
        return MazeObservation(
            position=self.position, goal=self.goal, local_map=local_map,
            max_steps=self.max_steps, used_steps=len(self._events),
            remaining_steps=self.max_steps - len(self._events), outcome=self.outcome,
            direction_memory=memory, edge_memory=tuple(self._encode_edge_row(r) for r in range(len(self.grid))),
            recent_events=tuple(self._events[-8:]), candidates=candidates, forced_action=forced_action,
        )

    def step(
        self, action_id: str, *, actor: Literal["manual", "model"] = "model",
    ) -> tuple[MazeObservation, float, bool, dict]:
        if self.outcome != "in_progress":
            raise ValueError("The episode has ended. Reset the maze before stepping again.")
        if actor not in ("manual", "model"):
            raise ValueError("The action source must be manual or model.")
        candidates, forced_action = self._actions()
        available = (forced_action,) if forced_action else tuple(option.id for option in candidates)
        if action_id not in available:
            raise ValueError(f"Action {action_id!r} is unavailable.")

        previous = self.position
        target = _move(previous, action_id)
        bit = DIRECTION_BITS[action_id]
        reverse_bit = DIRECTION_BITS[OPPOSITE[action_id]]
        self._tried[previous] = self._tried.get(previous, 0) | bit
        tile = self._tile(target)
        collision_reason = None
        if tile in ("#", "X"):
            collision_reason = "wall" if tile == "#" else "outside"
            self.collisions += 1
        else:
            self.position = target
            self._open[previous] = self._open.get(previous, 0) | bit
            self._open[target] = self._open.get(target, 0) | reverse_bit
            self._tried[target] = self._tried.get(target, 0) | reverse_bit

        step_number = len(self._events) + 1
        success = self.position == self.goal
        if success:
            self.outcome = "success"
        elif step_number == self.max_steps:
            self.outcome = "budget_exhausted"
        terminated = self.outcome != "in_progress"
        reward = round(-0.01 - (0.05 if collision_reason else 0) + (1.0 if success else 0), 2)
        self.total_reward = round(self.total_reward + reward, 2)
        event = MazeEvent(
            step=step_number, actor="verified_edge_reposition" if forced_action else actor,
            action=action_id, position=previous, next_position=self.position,
            collision=collision_reason is not None, collision_reason=collision_reason,
            terminated=terminated, success=success, reward=reward,
        )
        self._events.append(event)
        return self.observe(), reward, terminated, {
            "success": success, "collision": event.collision, "collision_reason": collision_reason,
            "collisions": self.collisions, "outcome": self.outcome, "event": event,
        }
