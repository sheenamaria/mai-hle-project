import torch
import torch.nn.functional as F


def focal_loss_with_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
    alpha: float = 0.75,
    gamma: float = 2.0,
) -> torch.Tensor:
    """
    logits: (N,)
    targets: (N,) soft labels in [0, 1]
    """
    bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")

    probs = torch.sigmoid(logits)
    pt = targets * probs + (1 - targets) * (1 - probs)

    loss = (1 - pt).pow(gamma) * bce

    if alpha is not None:
        alpha_t = targets * alpha + (1 - targets) * (1 - alpha)
        loss = alpha_t * loss

    return loss.mean()
