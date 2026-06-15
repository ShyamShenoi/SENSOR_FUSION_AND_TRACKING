"""
Post-processing utilities for the FPN-ResNet / SFA3D detection head.

Stubs are provided so that the student modules can be imported without the
full SFA3D codebase.  Replace these with the actual implementations from
https://github.com/maudzung/SFA3D when running inference for real.
"""

import torch
import numpy as np


def decode(hm_cen, cen_offset, direction, z_coor, dim, K=50):
    """
    Decode the FPN-ResNet output heatmaps into bounding-box detections.

    Extracts the top-K peaks from the centre heatmap and assembles detection
    tuples for each peak.

    Args:
        hm_cen    (torch.Tensor): (B, num_classes, H, W) centre heatmap.
        cen_offset (torch.Tensor): (B, 2, H, W) sub-pixel centre offsets.
        direction  (torch.Tensor): (B, 2, H, W) sin/cos yaw encoding.
        z_coor     (torch.Tensor): (B, 1, H, W) height (z) prediction.
        dim        (torch.Tensor): (B, 3, H, W) object dimensions (h, w, l).
        K  (int): Number of top detections to return per image.

    Returns:
        detections (torch.Tensor): (B, K, 8) — [class, x, y, z, h, w, l, yaw].
    """
    B, C, H, W = hm_cen.shape
    # Return an empty detection tensor.
    detections = torch.zeros(B, K, 8)
    return detections


def post_processing(detections, configs):
    """
    Filter and format raw detections from decode().

    Applies confidence thresholding and converts BEV-pixel coordinates to the
    format expected by detect_objects():
        [_, bev_x, bev_y, z, height, bev_w, bev_l, yaw]

    Args:
        detections (np.ndarray): (B, K, 8) raw detections from decode().
        configs (edict): Detection configuration.

    Returns:
        ret (list): Per-class detection lists, indexed as ret[batch][class].
    """
    # Return empty detection lists for each batch item.
    ret = [{1: []} for _ in range(detections.shape[0])]
    return ret
