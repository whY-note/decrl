import argparse
import json
import math
import re
from dataclasses import dataclass
from functools import partial
from pathlib import Path

import torch
import torch.nn.functional as F
from minimind.model import model_minimind
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from decrl.model.decision_schema import DecisionRequest, Option, Question
from decrl.model.model_decision import DecisionModel


PROJECT_DIR = Path(__file__).resolve().parents[3]
TOKENIZER_DIR = Path(model_minimind.__file__).resolve().parent
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "NanoJev-Data" / "unified" / "hard"
DEFAULT_BACKBONE = PROJECT_DIR / "checkpoints" / "full_sft_768.pth"
DEFAULT_OUTPUT = PROJECT_DIR / "outputs" / "decision_sft_768.pth"
LOSS_WEIGHTS = {"choice": 1.0, "noul": 0.25, "score": 0.25}
DIRECTION_OFFSETS = {"north": (-1, 0), "south": (1, 0), "west": (0, -1), "east": (0, 1)}
RISK_OPTIONS = (
    Option("closer", "Safe and closer to the goal", 0.0),
    Option("not_closer", "Safe and no closer to the goal", 1.0),
    Option("collision", "Hits a wall or goes outside the maze", 2.0),
)


@dataclass
class MazeExample:
    request: DecisionRequest
    choice_probs: dict[str, float]
    success: bool
    risk_levels: dict[str, int]


def init_decision_model(checkpoint_path: str | Path | None = None) -> DecisionModel:
    """Initialize a new decision model for supervised training."""
    model = DecisionModel()
    if checkpoint_path is None:
        checkpoint_path = DEFAULT_BACKBONE

    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    backbone_weights = {
        key.removeprefix("model."): value
        for key, value in weights.items()
        if key.startswith("model.")
    }
    model.backbone.load_state_dict(backbone_weights, strict=True)
    model.backbone.requires_grad_(False)
    model.backbone.eval()
    return model


def prepare_decision_batch(requests: list[DecisionRequest], tokenizer, *, max_length: int | None = None):
    """Tokenize requests and keep question and option identifiers for the caller.

    Options are padded to [num_questions, max_options, option_seq_len].
    The boolean option_valid_mask marks real candidates in [num_questions, max_options].
    The three option fields are omitted when the batch contains only Noul questions.
    """
    question_texts = []
    option_texts = []
    question_to_state = []
    question_kinds = []
    option_counts = []
    metadata = []
    for request_index, request in enumerate(requests):
        for name, question in request.questions.items():
            option_ids = [option.id for option in question.options]
            if question.kind == "noul":
                if option_ids:
                    raise ValueError(f"Noul question {name!r} cannot have options.")
            elif question.kind in ("choice", "score"):
                if not option_ids:
                    raise ValueError(f"{question.kind} question {name!r} needs at least one option.")
            else:
                raise ValueError(f"Unknown question kind: {question.kind!r}.")

            if len(set(option_ids)) != len(option_ids):
                raise ValueError(f"Duplicate option IDs in question {name!r}.")

            question_texts.append(question.text)
            option_texts.extend(option.text for option in question.options)
            question_to_state.append(request_index)
            question_kinds.append(question.kind)
            option_counts.append(len(question.options))
            question_info = {"key": (request_index, name), "option_ids": option_ids}
            if question.kind == "score":
                values = [option.value for option in question.options]
                if any(value is None for value in values):
                    raise ValueError(f"Score options in question {name!r} need numeric values.")
                question_info["option_values"] = values
            metadata.append(question_info)

    if not question_texts:
        raise ValueError("The batch must contain at least one question.")

    def tokenize(texts):
        if any(not text.strip() for text in texts):
            raise ValueError("State, question, and option texts must be nonempty.")
        return tokenizer(
            texts,
            padding=True,
            padding_side="right",
            truncation=max_length is not None,
            max_length=max_length,
            return_tensors="pt",
        )

    states = tokenize([request.state for request in requests])
    questions = tokenize(question_texts)
    inputs = {
        "state_ids": states["input_ids"],
        "state_attention_mask": states["attention_mask"],
        "question_ids": questions["input_ids"],
        "question_attention_mask": questions["attention_mask"],
        "question_to_state": torch.tensor(question_to_state, dtype=torch.long),
        "question_kinds": question_kinds,
    }
    if option_texts:
        options = tokenize(option_texts)
        flat_ids = options["input_ids"]
        flat_attention_mask = options["attention_mask"]
        max_options = max(option_counts)
        columns = torch.arange(max_options, device=flat_ids.device)
        counts = flat_ids.new_tensor(option_counts)
        option_valid_mask = columns[None, :] < counts[:, None]

        option_shape = (len(question_texts), max_options, flat_ids.size(1))
        option_ids = flat_ids.new_full(option_shape, tokenizer.pad_token_id)
        option_attention_mask = flat_attention_mask.new_zeros(option_shape)
        # Boolean indexing visits real slots in the same question order as option_texts.
        option_ids[option_valid_mask] = flat_ids
        option_attention_mask[option_valid_mask] = flat_attention_mask
        inputs.update(
            option_ids=option_ids,
            option_attention_mask=option_attention_mask,
            option_valid_mask=option_valid_mask,
        )
    return inputs, metadata


def maze_risk_levels(state: str, action_ids) -> dict[str, int]:
    """Label each action using the local map and Manhattan distance to the goal."""
    goal = re.search(r"reach goal \[(\d+),\s*(\d+)\]", state)
    agent = re.search(r"Agent coordinate: \((\d+),\s*(\d+)\)", state)
    lines = state.splitlines()
    map_start = lines.index("Local map:") + 1
    grid = lines[map_start:map_start + 5]
    if goal is None or agent is None or len(grid) != 5 or any(len(line) != 5 for line in grid) or grid[2][2] != "A":
        raise ValueError("Expected goal, agent coordinates, and a 5x5 map centered on A.")

    goal_row, goal_col = map(int, goal.groups())
    row, col = map(int, agent.groups())
    old_distance = abs(row - goal_row) + abs(col - goal_col)
    levels = {}
    for action_id in action_ids:
        dr, dc = DIRECTION_OFFSETS[action_id]
        tile = grid[2 + dr][2 + dc]
        if tile in ("#", "X"):
            levels[action_id] = 2
        elif tile == ".":
            new_distance = abs(row + dr - goal_row) + abs(col + dc - goal_col)
            levels[action_id] = 0 if new_distance < old_distance else 1
        else:
            raise ValueError(f"Unexpected map tile {tile!r} for {action_id!r}.")
    return levels


def load_nanojev_split(path: Path) -> list[MazeExample]:
    """Read Maze rows and keep supervision separate from the model request."""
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

                questions = {
                    "move": Question(
                        "choice", action_question["instructions"],
                        [Option(action_id, description) for action_id, description in criteria.items()],
                    ),
                    "success": Question("noul", "Will the agent reach the goal before running out of attempts?"),
                }
                risk_levels = {}
                for action_id, level in maze_risk_levels(state, criteria).items():
                    name = f"risk/{action_id}"
                    questions[name] = Question(
                        "score", f"What is the risk level of trying to move {action_id}?", list(RISK_OPTIONS),
                    )
                    risk_levels[name] = level
                examples.append(MazeExample(
                    DecisionRequest(state, questions),
                    {action_id: teacher_probs[action_id] / mass for action_id in criteria},
                    success,
                    risk_levels,
                ))
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path}:{line_number}: {exc}") from exc
    if not examples:
        raise ValueError(f"No unified_maze samples in {path}.")
    return examples


def collate_decision_batch(examples: list[MazeExample], tokenizer, *, max_length: int):
    inputs, metadata = prepare_decision_batch(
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
            targets[kind][index] = info["option_values"].index(example.risk_levels[question_name])
        else:
            raise ValueError(f"Unknown question kind: {kind!r}.")
    return inputs, targets


def compute_sft_loss(outputs, targets):
    losses = {}
    for kind, output in outputs.items():
        logits = output["logits"]
        target = targets[kind][output["question_indices"]]
        if kind == "choice":
            log_probs = logits.log_softmax(dim=-1).masked_fill(~output["mask"], 0.0)
            losses[kind] = -(target * log_probs).sum(dim=-1).mean()
        elif kind == "noul":
            losses[kind] = F.binary_cross_entropy_with_logits(logits, target)
        elif kind == "score": 
            losses[kind] = F.cross_entropy(logits, target)
        else:
            raise ValueError(f"Unknown question kind: {kind!r}.")
    return losses


def train_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    sums = dict.fromkeys(LOSS_WEIGHTS, 0.0)
    counts = dict.fromkeys(LOSS_WEIGHTS, 0)
    with torch.set_grad_enabled(training):
        for inputs, targets in loader:
            inputs = {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}
            targets = {kind: target.to(device) for kind, target in targets.items()}
            outputs = model(**inputs)
            losses = compute_sft_loss(outputs, targets)
            loss = sum(LOSS_WEIGHTS[kind] * value for kind, value in losses.items())
            if not torch.isfinite(loss):
                raise RuntimeError("Encountered a non-finite supervised loss.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
            for kind, value in losses.items():
                count = len(outputs[kind]["question_indices"])
                sums[kind] += value.detach().item() * count
                counts[kind] += count
    return {kind: sums[kind] / count for kind, count in counts.items() if count}


def train_sft(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_examples = load_nanojev_split(args.data_dir / "train.jsonl")[:args.limit_train]
    dev_examples = load_nanojev_split(args.data_dir / "dev.jsonl")[:args.limit_dev]
    print(f"Maze samples: train={len(train_examples)}, dev={len(dev_examples)}; device={device}", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    collate = partial(collate_decision_batch, tokenizer=tokenizer, max_length=args.max_length)
    train_loader = DataLoader(train_examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_examples, batch_size=args.batch_size, collate_fn=collate)
    model = init_decision_model(args.backbone).to(device)
    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=args.lr)

    best_dev_choice = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, device, optimizer)
        dev_metrics = train_epoch(model, dev_loader, device)
        for split, metrics in (("train", train_metrics), ("dev", dev_metrics)):
            formatted = " ".join(f"{kind}={value:.4f}" for kind, value in metrics.items())
            print(f"epoch {epoch}/{args.epochs} {split}: {formatted}", flush=True)
        if dev_metrics["choice"] < best_dev_choice:
            best_dev_choice = dev_metrics["choice"]
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.output)
            print(f"Saved best model to {args.output}", flush=True)


def positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be a positive integer")
    return number


def main():
    parser = argparse.ArgumentParser(description="Train the MiniMind decision heads on NanoJev Maze.")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--backbone", type=Path, default=DEFAULT_BACKBONE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", help="PyTorch device, e.g. cuda:0 or cpu. Default: auto.")
    parser.add_argument("--epochs", type=positive_int, default=8)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-length", type=positive_int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=positive_int, help="Use only the first N training examples.")
    parser.add_argument("--limit-dev", type=positive_int, help="Use only the first N validation examples.")
    args = parser.parse_args()
    if args.output.resolve() == args.backbone.resolve():
        parser.error("--output must differ from --backbone")
    train_sft(args)


if __name__ == "__main__":
    main()
