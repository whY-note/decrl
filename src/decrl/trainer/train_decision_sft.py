import argparse
from dataclasses import replace
from functools import partial
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from decrl.envs.maze import MazeTask
from decrl.model.model_decision import ENCODERS, DecisionModel
from decrl.sft import compute_sft_loss
from decrl.utils import load_tokenizer, positive_int


LOSS_WEIGHTS = {"choice": 1.0, "noul": 0.25, "score": 0.25}


def init_decision_model(checkpoint_path: str | Path, *, encoder="last", lora_rank=0,
                        lora_alpha=16.0, lora_dropout=0.05) -> DecisionModel:
    """Initialize a new decision model for supervised training."""
    model = DecisionModel(encoder=encoder)

    weights = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    backbone_weights = {
        key.removeprefix("model."): value
        for key, value in weights.items()
        if key.startswith("model.")
    }
    model.backbone.load_state_dict(backbone_weights, strict=True)
    if lora_rank:
        with torch.random.fork_rng(devices=[]):
            model.enable_lora(lora_rank, lora_alpha, lora_dropout)
    return model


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
    model = init_decision_model(
        args.backbone, encoder=args.encoder, lora_rank=args.lora_rank,
        lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout,
    ).to(device)
    groups = [{"params": [p for name, p in model.named_parameters()
                          if p.requires_grad and not name.startswith("backbone.")]}]
    if model.lora:
        groups.append({"params": [p for p in model.backbone.parameters() if p.requires_grad], "lr": args.lora_lr})
    optimizer = torch.optim.AdamW(groups, lr=args.lr)
    print(f"Encoder: {model.encoder}, LoRA: {model.lora}, device={device}, seed={args.seed}", flush=True)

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
            checkpoint = model.state_dict()
            if model.encoder != "last" or model.lora:
                checkpoint = model.checkpoint(observation_format=getattr(task, "observation_format", None),
                                              max_length=args.max_length)
            torch.save(checkpoint, args.output)
            print(f"Saved best model to {args.output}", flush=True)


def main(task=None):
    if task is None:
        task = MazeTask()
    parser = argparse.ArgumentParser(description=f"Train the MiniMind decision heads on {task.name}.")
    parser.add_argument("--data-dir", type=Path, default=task.default_data_dir)
    parser.add_argument("--backbone", type=Path, default=Path("checkpoints/full_sft_768.pth"))
    parser.add_argument("--output-dir", type=Path, help="Default: checkpoints (checkpoints/obs_compact for compact input).")
    parser.add_argument("--device", help="PyTorch device, e.g. cuda:0 or cpu. Default: auto.")
    parser.add_argument("--epochs", type=positive_int, default=8)
    parser.add_argument("--batch-size", type=positive_int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--encoder", choices=ENCODERS, default="last")
    parser.add_argument("--lora-rank", type=positive_int, default=0, help="Enable Q/V LoRA with this rank.")
    parser.add_argument("--lora-alpha", type=float, default=16.0)
    parser.add_argument("--lora-dropout", type=float, default=0.05)
    parser.add_argument("--lora-lr", type=float, default=5e-5)
    parser.add_argument("--max-length", type=positive_int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--limit-train", type=positive_int, help="Use only the first N training examples.")
    parser.add_argument("--limit-dev", type=positive_int, help="Use only the first N validation examples.")
    if hasattr(task, "observation_format"):
        parser.add_argument("--observation-format", choices=("raw", "compact"), default=task.observation_format)
    if hasattr(task, "choice_mix_alpha"):
        parser.add_argument(
            "--choice-mix-alpha", type=float, default=task.choice_mix_alpha,
            help="Weight of cleaned Choice targets in training, from 0 (original) to 1 (cleaned). Default: %(default)s.",
        )
    args = parser.parse_args()
    if hasattr(args, "observation_format"):
        task = replace(task, observation_format=args.observation_format)
        print(f"Observation format: {task.observation_format}", flush=True)
    if args.output_dir is None:
        compact = getattr(task, "observation_format", None) == "compact"
        args.output_dir = Path("checkpoints/obs_compact" if compact else "checkpoints")
    backbone_name = args.backbone.stem.removeprefix("full_sft_")
    suffix = ""
    if hasattr(args, "choice_mix_alpha"):
        try:
            task = replace(task, choice_mix_alpha=args.choice_mix_alpha)
        except ValueError as exc:
            parser.error(f"--choice-mix-alpha: {exc}")
        if task.choice_mix_alpha > 0:
            suffix = f"_mix_{task.choice_mix_alpha}"
        print(f"Choice mix alpha: {task.choice_mix_alpha}", flush=True)
    if args.encoder != "last":
        suffix += f"_{args.encoder}"
    if args.lora_rank:
        suffix += f"_lora{args.lora_rank}"
    args.output = args.output_dir / f"decision_sft_{backbone_name}{suffix}.pth"
    if args.output.resolve() == args.backbone.resolve():
        parser.error("the output checkpoint must differ from --backbone")
    print(f"Output checkpoint: {args.output}", flush=True)
    train_sft(args, task)


if __name__ == "__main__":
    main()
