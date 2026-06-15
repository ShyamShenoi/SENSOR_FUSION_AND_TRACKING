"""
PyTorch utility helpers for the SFA3D detection pipeline.

These are thin wrappers used during post-processing of FPN-ResNet outputs.
"""

import torch


def _sigmoid(x):
    """
    Numerically stable sigmoid — clamps output to (0, 1) exclusive to avoid
    log(0) in cross-entropy losses.

    Args:
        x (torch.Tensor): Any tensor.

    Returns:
        torch.Tensor: Element-wise sigmoid, clamped to [1e-4, 1 - 1e-4].
    """
    y = torch.clamp(x.sigmoid(), min=1e-4, max=1 - 1e-4)
    return y
