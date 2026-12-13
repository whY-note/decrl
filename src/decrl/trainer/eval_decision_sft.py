import argparse
from collections import Counter
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer

from decrl.model.model_decision import DecisionModel
from decrl.trainer.train_decision_sft import (
    DEFAULT_DATA_DIR,
    DEFAULT_OUTPUT,
    RISK_OPTIONS,
    TOKENIZER_DIR,
    collate_decision_batch,
    compute_sft_loss,
    load_nanojev_split,
    positive_int,
)


@torch.inference_mode()
def evaluate(model, loader, device):
    model.eval()
    loss_sums = Counter()
    question_counts = Counter()
    totals = Counter()
    collision_index = next(i for i, option in enumerate(RISK_OPTIONS) if option.id == "collision")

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
        risk = targets["score"][score["question_indices"]]
        predicted_risk = score["logits"].argmax(dim=-1)
        collision = risk == collision_index
        totals["score_correct"] += (predicted_risk == risk).sum().item()
        totals["true_collision"] += collision.sum().item()
        totals["collision_correct"] += ((predicted_risk == collision_index) & collision).sum().item()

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
        "score_collision_recall": (
            totals["collision_correct"] / totals["true_collision"] if totals["true_collision"] else None
        ),
        "score_collision_questions": totals["true_collision"],
    }


def main():
    parser = argparse.ArgumentParser(description="Evaluate a trained MiniMind decision model on NanoJev Maze.")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--split", nargs="+", choices=("dev", "test", "ood"), default=["test", "ood"])
    parser.add_argument("--device", help="PyTorch device, e.g. cuda:0 or cpu. Default: auto.")
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--max-length", type=positive_int, default=512)
    args = parser.parse_args()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_DIR, local_files_only=True)
    collate = partial(collate_decision_batch, tokenizer=tokenizer, max_length=args.max_length)
    model = DecisionModel()
    model.load_state_dict(torch.load(args.checkpoint, map_location="cpu", weights_only=True), strict=True)
    model.to(device)

    print(f"Checkpoint: {args.checkpoint}; device={device}", flush=True)
    for split in args.split:
        examples = load_nanojev_split(args.data_dir / f"{split}.jsonl")
        loader = DataLoader(examples, batch_size=args.batch_size, collate_fn=collate)
        print(f"{split}: {len(examples)} Maze samples", flush=True)
        for name, value in evaluate(model, loader, device).items():
            formatted = f"{value:.4f}" if isinstance(value, float) else ("n/a" if value is None else value)
            print(f"  {name}: {formatted}", flush=True)


if __name__ == "__main__":
    main()
