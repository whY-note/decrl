"""Compare offline supervision, greedy Maze play and first-move sensitivity."""

import argparse
import hashlib
import json
from collections import Counter
from dataclasses import replace
from functools import partial
from itertools import combinations
from pathlib import Path
from statistics import mean

import torch
from torch.utils.data import DataLoader

from decrl.demo.maze import MazePolicy
from decrl.envs.maze import DIRECTION_OFFSETS, MazeTask
from decrl.envs.maze_env import MazeEnv, serialize_observation
from decrl.evaluator.eval_decision_sft import evaluate
from decrl.utils import positive_int


def choice_probs(policy, observations, batch_size):
    """Only the move question is needed. The decision heads have no cross-question attention."""
    result = []
    for start in range(0, len(observations), batch_size):
        requests = []
        for obs in observations[start : start + batch_size]:
            request = policy.task.build_request(serialize_observation(obs), obs.candidates)
            requests.append(replace(request, questions={"move": request.questions["move"]}))
        batch, meta = policy.task.prepare_batch(requests, policy.tokenizer, max_length=policy.max_length)
        out = policy.model(**{k: v.to(policy.device) if torch.is_tensor(v) else v for k, v in batch.items()})
        probs = out["choice"]["logits"].softmax(-1)
        if not torch.isfinite(probs).all():
            raise ValueError("Non-finite action probabilities.")
        for row, info in zip(probs.tolist(), meta, strict=True):
            ids = info["option_ids"]
            result.append(dict(zip(ids, row[: len(ids)], strict=True)))
    return result


def open_moves(obs):
    return tuple(c.id for c in obs.candidates if tile(obs, c.id) == ".")


def tile(obs, action):
    dr, dc = DIRECTION_OFFSETS[action]
    return obs.local_map[2 + dr][2 + dc]


def diagnose(policy, initial, original, batch_size, envs):
    # Perturb public observations only. These synthetic states are never used for play.
    walls, targets, goals = [], [], []
    for i, obs in enumerate(initial):
        for action in open_moves(obs):
            dr, dc = DIRECTION_OFFSETS[action]
            row, col = 2 + dr, 2 + dc
            grid = list(obs.local_map)
            grid[row] = grid[row][:col] + "#" + grid[row][col + 1 :]
            walls.append(replace(obs, local_map=tuple(grid)))
            targets.append((i, action))
        # Pick another open, non-start goal outside the visible window.
        candidates = [
            (r, c)
            for r, line in enumerate(envs[i].grid)
            for c, cell in enumerate(line)
            if cell == "." and (r, c) != obs.goal and max(abs(r - obs.position[0]), abs(c - obs.position[1])) > 2
        ]
        goals.append(
            replace(obs, goal=max(candidates, key=lambda p: sum(abs(a - b) for a, b in zip(p, obs.goal))))
        )
    altered = choice_probs(policy, walls, batch_size)
    drops = [original[i][a] - p[a] for (i, a), p in zip(targets, altered, strict=True)]
    new_probs = choice_probs(policy, goals, batch_size)
    distances = [sum(abs(p[a] - q[a]) for a in p) / 2 for p, q in zip(original, new_probs, strict=True)]
    pairs = [
        (i, j)
        for i, j in combinations(range(len(initial)), 2)
        if initial[i].position == initial[j].position and open_moves(initial[i]) != open_moves(initial[j])
    ]
    actions = [max(p, key=p.get) for p in original]
    return dict(
        pairs=len(pairs),
        changed=sum(actions[i] != actions[j] for i, j in pairs),
        walls=len(drops),
        wall_drop_mean=mean(drops),
        wall_drop_fraction=mean(d > 0 for d in drops),
        goal_tv_mean=mean(distances),
    )


def rollout(policy, episodes, batch_size):
    envs = [MazeEnv() for _ in range(episodes)]
    initial = [env.reset(seed) for seed, env in enumerate(envs)]
    obs = initial.copy()
    stats = Counter()
    for tick in range(initial[0].max_steps):
        pending = [i for i, o in enumerate(obs) if o.candidates]
        if not pending and all(o.outcome != "in_progress" for o in obs):
            break
        probs = choice_probs(policy, [obs[i] for i in pending], batch_size)
        if tick == 0:
            first = probs
            request = policy.task.build_request(serialize_observation(obs[0]), obs[0].candidates)
            demo = policy.predict(request)["choice"]
            if max(demo, key=demo.get) != max(first[0], key=first[0].get):
                raise ValueError("Batched and demo first moves differ.")
        actions = {i: max(p, key=p.get) for i, p in zip(pending, probs, strict=True)}
        for i, o in enumerate(obs):
            if o.outcome != "in_progress":
                continue
            action = o.forced_action or actions[i]
            obs[i], _, _, info = envs[i].step(action)
            if open_moves(o):
                stats["open_decisions"] += 1
                stats["avoidable_collisions"] += info["collision"]
            stats["collisions"] += info["collision"]
            stats["first_collisions"] += tick == 0 and info["collision"]
            stats["steps"] += 1
            if info["success"]:
                stats["wins"] += 1
                stats["win_steps"] += obs[i].used_steps
        if (tick + 1) % 8 == 0:
            print(f"Finished step {tick + 1}", flush=True)
    online = dict(
        avoidable_rate=stats["avoidable_collisions"] / stats["open_decisions"],
        success=stats["wins"] / episodes,
        per100=100 * stats["collisions"] / stats["steps"],
        success_length=stats["win_steps"] / stats["wins"] if stats["wins"] else None,
    )
    layouts = [(e.grid, e.start, e.goal) for e in envs]
    return dict(
        episodes=episodes,
        maps=hashlib.sha256(repr(layouts).encode()).hexdigest(),
        counts=stats,
        online=online,
        diagnostics=diagnose(policy, initial, first, batch_size, envs),
        trajectories=[[ev.action for ev in env.events] for env in envs],
    )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--episodes", type=positive_int, default=512)
    parser.add_argument("--batch-size", type=positive_int, default=64)
    parser.add_argument("--observation-format", choices=("raw", "compact"))
    args = parser.parse_args()
    task = MazeTask(observation_format=args.observation_format) if args.observation_format else None
    policy = MazePolicy(args.checkpoint, args.device, task=task)
    examples = policy.task.load_split(None, "test")
    collate = partial(policy.task.collate_batch, tokenizer=policy.tokenizer, max_length=policy.max_length)
    offline = evaluate(
        policy.model, DataLoader(examples, batch_size=32, collate_fn=collate), policy.device, policy.task
    )
    print("Test", offline, flush=True)
    result = rollout(policy, args.episodes, args.batch_size)
    result.update(
        checkpoint=str(args.checkpoint),
        encoder=policy.model.encoder,
        lora=policy.model.lora,
        observation_format=policy.task.observation_format,
        max_length=policy.max_length,
        offline=offline,
    )
    print(result["online"], result["diagnostics"], flush=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
