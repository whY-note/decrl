import argparse
from collections import Counter
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from decrl.envs.maze import MazeTask
from decrl.model.model_decision import DecisionModel
from decrl.sft import compute_sft_loss
from decrl.utils import load_tokenizer, positive_int


@torch.inference_mode()
def evaluate(model, loader, device, task=None):
    if task is None:
        task = MazeTask()
    model.eval()
    loss_sums = Counter()
    question_counts = Counter()
    totals = Counter()

    for inputs, targets in loader:
        inputs = {key: value.to(device) if torch.is_tensor(value) else value for key, value in inputs.items()}
        targets = {kind: target.to(device) for kind, target in targets.items()}
        outputs = model(**inputs)
        for kind, loss in compute_sft_loss(outputs, targets).items():
            count = len(outputs[kind]["question_indices"])
            loss_sums[kind] += loss.item() * count
            question_counts[kind] += count

        choice = outputs["choice"]
        teacher = targets["choice"][choice["question_indices"]]
        num_candidates = choice["mask"].sum(dim=-1)
        multiple = num_candidates > 1
        chosen = choice["logits"].argmax(dim=-1, keepdim=True)
        # Any action tied for the highest teacher probability counts as a match.
        matches = teacher.gather(1, chosen).squeeze(1) == teacher.max(dim=-1).values
        totals["multi_choice_correct"] += (matches & multiple).sum().item()
        totals["multi_choice_count"] += multiple.sum().item()
        totals["uniform_choice_ce"] += num_candidates.float().log().sum().item()

        noul = outputs["noul"]
        success = targets["noul"][noul["question_indices"]]
        success_prob = noul["logits"].sigmoid()
        totals["noul_squared_error"] += (success_prob - success).square().sum().item()
        totals["noul_correct"] += ((success_prob >= 0.5) == success.bool()).sum().item()

        score = outputs["score"]
        score_target = targets["score"][score["question_indices"]]
        score_prediction = score["logits"].argmax(dim=-1)
        totals["score_correct"] += (score_prediction == score_target).sum().item()
        task.update_score_metrics(totals, score_prediction, score_target)

    return {
        "choice_ce": loss_sums["choice"] / question_counts["choice"],
        "choice_uniform_ce": totals["uniform_choice_ce"] / question_counts["choice"],
        "choice_top1_multi": (
            totals["multi_choice_correct"] / totals["multi_choice_count"] if totals["multi_choice_count"] else None
        ),
        "choice_multi_questions": totals["multi_choice_count"],
        "noul_bce": loss_sums["noul"] / question_counts["noul"],
        "noul_accuracy": totals["noul_correct"] / question_counts["noul"],
        "noul_brier": totals["noul_squared_error"] / question_counts["noul"],
        "score_ce": loss_sums["score"] / question_counts["score"],
        "score_accuracy": totals["score_correct"] / question_counts["score"],
        **task.summarize_score_metrics(totals),
    }


def main(task=None):
    if task is None:
        task = MazeTask()
    parser = argparse.ArgumentParser(description=f"Evaluate a trained MiniMind decision model on {task.name}.")
    parser.add_argument("--checkpoint", type=Path, default=Path("checkpoints/decision_sft_768.pth"))
    parser.add_argument("--data-dir", type=Path, default=task.default_data_dir)
    parser.add_argument("--split", nargs="+", choices=task.eval_splits, default=task.default_eval_splits)
    parser.add_argument("--device", help="PyTorch device, e.g. cuda:0 or cpu. Default: auto.")
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--max-length", type=positive_int)
    if hasattr(task, "observation_format"):
        parser.add_argument("--observation-format", choices=("raw", "compact"))
    args = parser.parse_args()
    model, saved = DecisionModel.from_checkpoint(args.checkpoint)
    args.max_length = args.max_length or saved.get("max_length", 512)
    if hasattr(args, "observation_format"):
        fmt = args.observation_format or saved.get("observation_format") or task.observation_format
        task = replace(task, observation_format=fmt)
        print(f"Observation format: {fmt}", flush=True)

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = load_tokenizer()
    collate = partial(task.collate_batch, tokenizer=tokenizer, max_length=args.max_length)
    model.to(device)

    print(f"Checkpoint: {args.checkpoint}; device={device}", flush=True)
    for split in args.split:
        examples = task.load_split(args.data_dir, split)
        loader = DataLoader(examples, batch_size=args.batch_size, collate_fn=collate)
        print(f"{split}: {len(examples)} {task.name} samples", flush=True)
        for name, value in evaluate(model, loader, device, task).items():
            formatted = f"{value:.4f}" if isinstance(value, float) else ("n/a" if value is None else value)
            print(f"  {name}: {formatted}", flush=True)


if __name__ == "__main__":
    main()
