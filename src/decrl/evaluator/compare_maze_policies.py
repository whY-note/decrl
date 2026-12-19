"""Pair Maze rollout JSONs on the same seeds. The first file is the reference."""

import argparse
import csv
import hashlib
import json
import sys
from collections import deque
from pathlib import Path

from decrl.envs.maze import DIRECTION_OFFSETS
from decrl.envs.maze_env import MazeEnv


def distances(grid, start):
    """Full-map distances for post-hoc analysis only."""
    dist = {start: 0}
    queue = deque([start])
    while queue:
        row, col = queue.popleft()
        for dr, dc in DIRECTION_OFFSETS.values():
            r, c = row + dr, col + dc
            if 0 <= r < len(grid) and 0 <= c < len(grid[r]) and grid[r][c] == "." and (r, c) not in dist:
                dist[r, c] = dist[row, col] + 1
                queue.append((r, c))
    return dist


def replay(result):
    env = MazeEnv()
    wins, forks, layouts = set(), {}, []
    for seed, actions in enumerate(result["trajectories"]):
        obs = env.reset(seed)
        layouts.append((env.grid, env.start, env.goal))
        to_goal = distances(env.grid, env.goal)
        to_start = distances(env.grid, env.start)
        for action in actions:
            pos = obs.position
            moves = 0
            for candidate in obs.candidates:
                dr, dc = DIRECTION_OFFSETS[candidate.id]
                moves += obs.local_map[2 + dr][2 + dc] == "."
            obs, _, _, info = env.step(action)
            if moves > 1 and not info["collision"] and to_goal[pos] + to_start[pos] == to_goal[env.start]:
                forks.setdefault((seed, pos), to_goal[obs.position] < to_goal[pos])
        if obs.outcome == "in_progress":
            raise ValueError(f"Incomplete trajectory for seed {seed}")
        if obs.outcome == "success":
            wins.add(seed)
    if len(wins) != result["counts"].get("wins", 0) or len(layouts) != result["episodes"]:
        raise ValueError("Trajectory counts disagree with the recorded results.")
    if hashlib.sha256(repr(layouts).encode()).hexdigest() != result["maps"]:
        raise ValueError("The replay environment generated different maps.")
    return wins, forks


def compare(results):
    if len({r["maps"] for r in results}) != 1:
        raise ValueError("All results must use the same maps.")
    runs = [replay(r) for r in results]
    common = set.intersection(*(set(forks) for _, forks in runs))
    reference = runs[0][0]
    for result, (wins, forks) in zip(results, runs, strict=True):
        yield {
            "checkpoint": result["checkpoint"],
            "encoder": result["encoder"],
            "lora_rank": (result["lora"] or {}).get("rank", 0),
            "episodes": result["episodes"],
            "wins": len(wins),
            "added_wins": len(wins - reference),
            "lost_wins": len(reference - wins),
            "forks_correct": sum(forks[k] for k in common),
            "forks_total": len(common),
            **result["online"],
            **result["offline"],
            **result["diagnostics"],
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path, nargs="+")
    args = parser.parse_args()
    rows = list(compare([json.loads(path.read_text()) for path in args.results]))
    writer = csv.DictWriter(sys.stdout, fieldnames=rows[0].keys())
    writer.writeheader()
    writer.writerows(rows)


if __name__ == "__main__":
    main()
