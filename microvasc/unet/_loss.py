"""
Tversky index and Focal Tversky loss.

A. Abraham and N.M. Khan, "A Novel Focal Tversky Loss Function with Improved Attention U-Net for
Lesion Segmentation", ISBI 2019, pp. 683-687.
"""
import torch
from torch import nn


def _check_weights(alpha: float, beta: float, smooth: float) -> None:
    """Raise ValueError if a weight is negative or NaN."""
    for name, value in (("alpha", alpha), ("beta", beta), ("smooth", smooth)):
        if not value >= 0:
            raise ValueError(f"{name} must be 0 or greater, got {value}")


def tversky_index(prob: torch.Tensor, target: torch.Tensor, alpha: float = 0.5, beta: float = 0.5,
                  smooth: float = 1.0) -> torch.Tensor:
    """
    Tversky index of each sample in a batch.

    TI = (TP + smooth) / (TP + alpha * FP + beta * FN + smooth), with soft counts
    TP = sum(p * t), FP = sum(p * (1 - t)) and FN = sum((1 - p) * t) over all dimensions except
    the first. alpha = beta = 0.5 gives the Dice coefficient.
    Half precision inputs are computed in float32.

    Args:
        prob: Predicted probabilities in [0, 1], shape (N, ...).
        target: Labels in [0, 1], same shape as `prob`.
        alpha: Weight of false positives.
        beta: Weight of false negatives.
        smooth: Added to the numerator and denominator, so empty samples give 1.

    Returns:
        Tensor of shape (N,).

    Raises:
        ValueError: If the shapes differ, `prob` has fewer than 2 dimensions, or `alpha`, `beta`
            or `smooth` is negative.

    Examples:
        >>> import torch
        >>> from microvasc.unet._loss import tversky_index
        >>> prob = torch.tensor([[1.0, 1.0, 0.0, 0.0, 0.0]])
        >>> target = torch.tensor([[1.0, 0.0, 1.0, 1.0, 0.0]])   # TP = 1, FP = 1, FN = 2
        >>> tversky_index(prob, target, smooth=0.0)               # Dice
        tensor([0.4000])
        >>> tversky_index(prob, target, alpha=0.3, beta=0.7, smooth=0.0)
        tensor([0.3704])
        >>> tversky_index(prob, target, alpha=0.7, beta=0.3, smooth=0.0)
        tensor([0.4348])
    """
    _check_weights(alpha, beta, smooth)
    if prob.shape != target.shape:
        raise ValueError(f"prob and target must have the same shape, got {tuple(prob.shape)} "
                         f"and {tuple(target.shape)}")
    if prob.ndim < 2:
        raise ValueError(f"prob must have shape (N, ...) with at least 2 dimensions, got {tuple(prob.shape)}")
    dtype = torch.promote_types(prob.dtype, torch.float32)
    p = prob.to(dtype).flatten(1)
    t = target.to(dtype).flatten(1)
    tp = (p * t).sum(1)
    fp = (p * (1 - t)).sum(1)
    fn = ((1 - p) * t).sum(1)
    return (tp + smooth) / (tp + alpha * fp + beta * fn + smooth)


class FocalTverskyLoss(nn.Module):
    """
    Focal Tversky loss on logits: (1 - mean(TI)) ** gamma.

    The sigmoid of the logits gives the probabilities, the Tversky index is taken per sample (see
    `tversky_index`) and averaged over the batch before the power. gamma = 1 gives the Tversky
    loss. With the defaults it is the Dice loss.

    Args:
        alpha: Weight of false positives.
        beta: Weight of false negatives.
        gamma: Focal exponent, greater than 0.
        smooth: Added to the numerator and denominator of the Tversky index.

    Raises:
        ValueError: If `alpha`, `beta` or `smooth` is negative, or `gamma` is not greater than 0.

    Examples:
        >>> import torch
        >>> from microvasc.unet._loss import FocalTverskyLoss
        >>> loss = FocalTverskyLoss()
        >>> target = torch.tensor([[1.0, 0.0]])
        >>> loss(torch.tensor([[20.0, -20.0]]), target)
        tensor(0.)
    """

    def __init__(self, alpha: float = 0.5, beta: float = 0.5, gamma: float = 1.0, smooth: float = 1.0):
        _check_weights(alpha, beta, smooth)
        if not gamma > 0:
            raise ValueError(f"gamma must be greater than 0, got {gamma}")
        super().__init__()
        self.alpha = alpha
        self.beta = beta
        self.gamma = gamma
        self.smooth = smooth

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute the loss.

        Args:
            logits: Network output, shape (N, ...).
            target: Labels in [0, 1], same shape as `logits`.

        Returns:
            Scalar tensor.

        Examples:
            >>> import torch
            >>> from microvasc.unet._loss import FocalTverskyLoss
            >>> logits = torch.tensor([[4.0, 2.0, -1.0, -3.0]])   # sigmoid: 0.98, 0.88, 0.27, 0.05
            >>> target = torch.tensor([[1.0, 0.0, 1.0, 0.0]])
            >>> FocalTverskyLoss()(logits, target)                 # Dice loss
            tensor(0.2714)
            >>> FocalTverskyLoss(alpha=0.3, beta=0.7)(logits, target)
            tensor(0.2629)
            >>> FocalTverskyLoss(alpha=0.3, beta=0.7, gamma=0.75)(logits, target)
            tensor(0.3671)
        """
        prob = torch.sigmoid(logits.to(torch.promote_types(logits.dtype, torch.float32)))
        ti = tversky_index(prob, target, self.alpha, self.beta, self.smooth)
        # rounding can make the mean slightly greater than 1
        return (1 - ti.mean()).clamp_min(0) ** self.gamma
