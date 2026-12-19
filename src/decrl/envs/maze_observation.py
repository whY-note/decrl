"""Model-facing views of the public NanoJev Maze state."""

import json
import re
from collections.abc import Iterable
from itertools import groupby


def parse_map(state: str) -> tuple[tuple[int, int], tuple[int, int], list[str]]:
    goal = re.search(r"reach goal \[(\d+),\s*(\d+)\]", state)
    agent = re.search(r"Agent coordinate: \((\d+),\s*(\d+)\)", state)
    lines = state.splitlines()
    start = lines.index("Local map:") + 1
    grid = lines[start:start + 5]
    if goal is None or agent is None or len(grid) != 5 or any(len(line) != 5 for line in grid) or grid[2][2] != "A":
        raise ValueError("Expected goal, agent coordinates, and a 5x5 map centered on A.")
    return (int(agent[1]), int(agent[2])), (int(goal[1]), int(goal[2])), grid


def encode_edge_row(row: int, codes: Iterable[str]) -> str:
    runs = []
    for code, group in groupby(codes):
        count = sum(1 for _ in group)
        runs.append(f"{code}x{count}" if count > 1 else code)
    return f"{row}:" + ",".join(runs)


def _decode_edge_row(line: str, size: int) -> list[str]:
    codes = []
    for run in line.split(","):
        code, _, count = run.partition("x")
        repeat = int(count or 1)
        if not 1 <= repeat <= size - len(codes):
            raise ValueError(f"Invalid edge run {run!r} in row {line!r}.")
        codes.extend([code] * repeat)
    if len(codes) != size:
        raise ValueError(f"Expected {size} columns in edge row {line!r}.")
    return codes


def _event_summary(event: dict) -> str:
    if event["actor"] == "verified_edge_reposition":
        outcome = "back"
    else:
        outcome = event["collision_reason"] or "move"
    return f"{event['action'][0].upper()}-{outcome}"


def compact_state(state: str, tokenizer, max_length: int) -> str:
    """Keep recent actions and fit complete edge rows or a centered window."""
    (row, col), (goal_row, goal_col), grid = parse_map(state)
    budget = re.search(r"within (\d+) physical attempts.*Remaining: (\d+)", state)
    if budget is None:
        raise ValueError("Missing Maze step budget.")
    memory = json.loads(state.split("Current direction memory: ", 1)[1].splitlines()[0].removesuffix("."))
    events = json.loads(state.split("Recent physical events: ", 1)[1].strip().removesuffix("."))
    directions = " ".join(f"{d[0].upper()}={memory[d]}" for d in ("north", "east", "south", "west"))
    recent = " ".join(_event_summary(event) for event in events[-8:]) or "-"
    rows = re.findall(r"^(\d+):(.+)$", state, re.MULTILINE)
    size = len(rows)
    if not (row < size and col < size) or any(int(index) != i for i, (index, _) in enumerate(rows)):
        raise ValueError("Expected consecutive edge rows covering the agent position.")

    prefix = "\n".join((
        f"pos=({row},{col}) goal=({goal_row},{goal_col}) delta=({goal_row-row},{goal_col-col}) "
        f"left={budget[2]}/{budget[1]} size={size}",
        "map A=agent #=wall .=open X=outside",
        *grid,
        f"here {directions}",
        f"recent(old->new) {recent}",
        "edges tried/open hex N1 E2 S4 W8 00=unknown x=repeat",
    ))
    full = "\n".join([prefix, "full", *(f"{i}:{line}" for i, line in rows)])
    if len(tokenizer.encode(full, truncation=False)) <= max_length:
        return full

    # Slice decoded cells, since a single run can straddle either window boundary.
    nearby = {
        i: _decode_edge_row(rows[i][1], size)
        for i in range(max(0, row - 4), min(size, row + 5))
    }
    for radius in range(4, -1, -1):
        left, right = max(0, col - radius), min(size, col + radius + 1)
        lines = [prefix, f"partial cols={left}..{right - 1}"]
        for i, codes in nearby.items():
            if abs(i - row) <= radius:
                lines.append(encode_edge_row(i, codes[left:right]))
        partial = "\n".join(lines)
        length = len(tokenizer.encode(partial, truncation=False))
        if length <= max_length:
            return partial
    raise ValueError(f"{prefix.splitlines()[0]} needs {length} tokens at radius 0, max_length={max_length}.")
