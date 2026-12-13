import torch.nn.functional as F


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
