import argparse
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from decrl.envs.maze import MazeTask
from decrl.model.model_decision import DecisionModel
from decrl.sft import compute_sft_loss
from decrl.utils import load_tokenizer, positive_int


LOSS_WEIGHTS = {"choice": 1.0, "noul": 0.25, "score": 0.25}


def init_decision_model(checkpoint_path: str | Path) -> DecisionModel:
    """Initialize a new decision model for supervised training."""
    model = DecisionModel()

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


def train_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    model.backbone.eval()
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


def train_sft(args, task=None):
    if task is None:
        task = MazeTask()
    torch.manual_seed(args.seed)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    train_examples = task.load_split(args.data_dir, "train")[:args.limit_train]
    dev_examples = task.load_split(args.data_dir, "dev")[:args.limit_dev]
    print(f"{task.name} samples: train={len(train_examples)}, dev={len(dev_examples)}; device={device}", flush=True)

    tokenizer = load_tokenizer()
    collate = partial(task.collate_batch, tokenizer=tokenizer, max_length=args.max_length)
    train_loader = DataLoader(train_examples, batch_size=args.batch_size, shuffle=True, collate_fn=collate)
    dev_loader = DataLoader(dev_examples, batch_size=args.batch_size, collate_fn=collate)
    model = init_decision_model(args.backbone).to(device)
    optimizer = torch.optim.AdamW((param for param in model.parameters() if param.requires_grad), lr=args.lr)

    best_dev_loss = float("inf")
    for epoch in range(1, args.epochs + 1):
        train_metrics = train_epoch(model, train_loader, device, optimizer)
        dev_metrics = train_epoch(model, dev_loader, device)
        for split, metrics in (("train", train_metrics), ("dev", dev_metrics)):
            formatted = " ".join(f"{kind}={value:.4f}" for kind, value in metrics.items())
            print(f"epoch {epoch}/{args.epochs} {split}: {formatted}", flush=True)
        dev_loss = dev_metrics[task.checkpoint_metric]
        if dev_loss < best_dev_loss:
            best_dev_loss = dev_loss
            args.output.parent.mkdir(parents=True, exist_ok=True)
            torch.save(model.state_dict(), args.output)
            print(f"Saved best model to {args.output}", flush=True)


def main(task=None):
    if task is None:
        task = MazeTask()
    parser = argparse.ArgumentParser(description=f"Train the MiniMind decision heads on {task.name}.")
    parser.add_argument("--data-dir", type=Path, default=task.default_data_dir)
    parser.add_argument("--backbone", type=Path, default=Path("checkpoints/full_sft_768.pth"))
    parser.add_argument("--output-dir", type=Path, default=Path("checkpoints"))
    parser.add_argument("--device", help="PyTorch device, e.g. cuda:0 or cpu. Default: auto.")
    parser.add_argument("--epochs", type=positive_int, default=8)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--max-length", type=positive_int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=positive_int, help="Use only the first N training examples.")
    parser.add_argument("--limit-dev", type=positive_int, help="Use only the first N validation examples.")
    args = parser.parse_args()
    backbone_name = args.backbone.stem.removeprefix("full_sft_")
    args.output = args.output_dir / f"decision_sft_{backbone_name}.pth"
    if args.output.resolve() == args.backbone.resolve():
        parser.error("the output checkpoint must differ from --backbone")
    train_sft(args, task)


if __name__ == "__main__":
    main()
