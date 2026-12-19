from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING

from decrl.envs.maze_observation import compact_state, parse_map
from decrl.model.decision_schema import DecisionRequest, Option, Question

if TYPE_CHECKING:
    import torch


DIRECTION_OFFSETS = {
    "north": (-1, 0),
    "south": (1, 0),
    "west": (0, -1),
    "east": (0, 1),
}
MOVE_INSTRUCTIONS = (
    "Choose the next action that maximizes the probability of completing the stated task "
    "successfully before its deadline. Use the visible state, action descriptions, "
    "remaining time, and recorded history."
)


@dataclass
class MazeExample:
    request: DecisionRequest
    choice_probs: dict[str, float]
    success: bool
    risk_levels: dict[str, int]  # Class indices within each score question's options.


@dataclass(frozen=True)
class MazeTask:
    """Maze configuration and the data and metric logic that uses it."""

    name: str = "Maze"
    default_data_dir: Path = Path("data/NanoJev-Data/unified/hard")
    eval_splits: tuple[str, ...] = ("dev", "test", "ood")
    default_eval_splits: tuple[str, ...] = ("test", "ood")
    checkpoint_metric: str = "choice"
    direction_offsets: dict[str, tuple[int, int]] = field(
        default_factory=DIRECTION_OFFSETS.copy
    )
    risk_options: tuple[Option, ...] = field(
        default_factory=lambda: (
            Option("closer", "Safe and closer to the goal", 0.0),
            Option("not_closer", "Safe and no closer to the goal", 1.0),
            Option("collision", "Hits a wall or goes outside the maze", 2.0),
        )
    )
    choice_mix_alpha: float = 0.5
    observation_format: str = "raw"

    def __post_init__(self):
        if self.observation_format not in ("raw", "compact"):
            raise ValueError("Maze observation format must be raw or compact.")
        if not 0.0 <= self.choice_mix_alpha <= 1.0:
            raise ValueError("Choice mix alpha must be between 0 and 1.")
        if not set(self.default_eval_splits).issubset(self.eval_splits):
            raise ValueError("Default Maze evaluation splits must be listed in eval_splits.")
        if self.checkpoint_metric not in {"choice", "noul", "score"}:
            raise ValueError("Use choice, noul, or score to select the best Maze checkpoint.")
        options = tuple(replace(option) for option in self.risk_options)
        option_ids = {option.id for option in options}
        if len(option_ids) != len(options) or not {"closer", "not_closer", "collision"} <= option_ids:
            raise ValueError("Maze risk options need unique IDs for closer, not_closer, and collision.")
        if any(option.value is None for option in options):
            raise ValueError("Maze risk options need numeric values.")
        object.__setattr__(self, "risk_options", options)
        object.__setattr__(self, "direction_offsets", dict(self.direction_offsets))

    @property
    def collision_index(self) -> int:
        return next(i for i, option in enumerate(self.risk_options) if option.id == "collision")

    def build_request(
        self, state: str, candidates: Iterable[Option], *, move_instructions: str = MOVE_INSTRUCTIONS,
    ) -> DecisionRequest:
        actions = list(candidates)
        questions = {
            "move": Question("choice", move_instructions, actions),
            "success": Question("noul", "Will the agent reach the goal before running out of attempts?"),
        }
        for action in actions:
            questions[f"risk/{action.id}"] = Question(
                "score",
                f"What is the risk level of trying to move {action.id}?",
                [replace(option) for option in self.risk_options],
            )
        return DecisionRequest(state, questions)

    def maze_risk_levels(self, state: str, action_ids) -> dict[str, int]:
        """Return risk class indices using the local map and Manhattan distance to the goal."""
        (row, col), (goal_row, goal_col), grid = parse_map(state)
        old_distance = abs(row - goal_row) + abs(col - goal_col)
        risk_indices = {option.id: index for index, option in enumerate(self.risk_options)}
        levels = {}
        for action_id in action_ids:
            dr, dc = self.direction_offsets[action_id]
            if not (-2 <= dr <= 2 and -2 <= dc <= 2):
                raise ValueError(f"Direction offset for {action_id!r} falls outside the local map.")
            tile = grid[2 + dr][2 + dc]
            if tile in ("#", "X"):
                levels[action_id] = risk_indices["collision"]
            elif tile == ".":
                new_distance = abs(row + dr - goal_row) + abs(col + dc - goal_col)
                risk_id = "closer" if new_distance < old_distance else "not_closer"
                levels[action_id] = risk_indices[risk_id]
            else:
                raise ValueError(f"Unexpected map tile {tile!r} for {action_id!r}.")
        return levels

    def mix_choice_probs(
        self, teacher_probs: dict[str, float], risk_levels: dict[str, int],
    ) -> dict[str, float]:
        """Mix normalized teacher targets with their distribution over open moves."""
        alpha = self.choice_mix_alpha
        collision = self.collision_index
        open_actions = [
            action for action in teacher_probs if risk_levels[f"risk/{action}"] != collision
        ]
        if alpha == 0 or not open_actions or len(open_actions) == len(teacher_probs):
            return teacher_probs

        open_mass = sum(teacher_probs[action] for action in open_actions)
        mixed = {action: (1 - alpha) * prob for action, prob in teacher_probs.items()}
        for action in open_actions:
            clean_prob = teacher_probs[action] / open_mass if open_mass > 0 else 1 / len(open_actions)
            mixed[action] += alpha * clean_prob
        return mixed

    def load_split(self, data_dir: Path | None, split: str) -> list[MazeExample]:
        """Read Maze rows, mixing Choice targets only for the training split."""
        if data_dir is None:
            data_dir = self.default_data_dir
        path = data_dir / f"{split}.jsonl"
        examples = []
        with path.open(encoding="utf-8") as stream:
            for line_number, line in enumerate(stream, start=1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                    if row.get("family_id") != "unified_maze":
                        continue

                    state = row["state"]
                    action_question = row["questions"]["action"]
                    criteria = action_question["criteria"]
                    teacher_probs = row["teacher"]["native_probs"]["action"]
                    success = row["metadata"]["episode_success"]
                    if not isinstance(success, bool):
                        raise ValueError("Expected a boolean episode_success label.")
                    if not criteria or criteria.keys() != teacher_probs.keys():
                        raise ValueError("Choice candidates and teacher probability IDs must match.")
                    if any(not math.isfinite(p) or p < 0 for p in teacher_probs.values()):
                        raise ValueError("Teacher probabilities must be finite and nonnegative.")
                    mass = sum(teacher_probs.values())
                    if mass <= 0:
                        raise ValueError("Teacher probability mass must be positive.")

                    request = self.build_request(
                        state,
                        (Option(action_id, description) for action_id, description in criteria.items()),
                        move_instructions=action_question["instructions"],
                    )
                    risk_levels = {
                        f"risk/{action_id}": level
                        for action_id, level in self.maze_risk_levels(state, criteria).items()
                    }
                    choice_probs = {action_id: teacher_probs[action_id] / mass for action_id in criteria}
                    if split == "train":
                        choice_probs = self.mix_choice_probs(choice_probs, risk_levels)
                    examples.append(MazeExample(request, choice_probs, success, risk_levels))
                except (KeyError, TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_number}: {exc}") from exc
        if not examples:
            raise ValueError(f"No unified_maze samples in {path}.")
        return examples

    def prepare_batch(self, requests: list[DecisionRequest], tokenizer, *, max_length: int):
        """Apply the same observation format to supervised and online requests."""
        from decrl.model.decision_batch import prepare_decision_batch

        if self.observation_format == "compact":
            requests = [
                replace(req, state=compact_state(req.state, tokenizer, max_length))
                for req in requests
            ]
        return prepare_decision_batch(requests, tokenizer, max_length=max_length)

    def collate_batch(self, examples: list[MazeExample], tokenizer, *, max_length: int):
        import torch

        inputs, metadata = self.prepare_batch(
            [example.request for example in examples], tokenizer, max_length=max_length,
        )
        num_questions, num_options = inputs["option_valid_mask"].shape
        # Target rows follow the original question order. Each head selects its own rows.
        targets = {
            "choice": torch.zeros(num_questions, num_options, dtype=torch.float32),
            "noul": torch.zeros(num_questions, dtype=torch.float32),
            "score": torch.zeros(num_questions, dtype=torch.long),
        }
        for index, (kind, info) in enumerate(zip(inputs["question_kinds"], metadata)):
            request_index, question_name = info["key"]
            example = examples[request_index]
            if kind == "choice":
                probs = [example.choice_probs[action_id] for action_id in info["option_ids"]]
                targets[kind][index, :len(probs)] = torch.tensor(probs, dtype=torch.float32)
            elif kind == "noul":
                targets[kind][index] = float(example.success)
            elif kind == "score":
                targets[kind][index] = example.risk_levels[question_name]
            else:
                raise ValueError(f"Unknown question kind: {kind!r}.")
        return inputs, targets

    def update_score_metrics(self, totals: Counter, prediction: torch.Tensor, target: torch.Tensor):
        collision_index = self.collision_index
        collision = target == collision_index
        totals["true_collision"] += collision.sum().item()
        totals["collision_correct"] += ((prediction == collision_index) & collision).sum().item()

    @staticmethod
    def summarize_score_metrics(totals: Counter):
        collision_count = totals["true_collision"]
        return {
            "score_collision_recall": totals["collision_correct"] / collision_count if collision_count else None,
            "score_collision_questions": collision_count,
        }
