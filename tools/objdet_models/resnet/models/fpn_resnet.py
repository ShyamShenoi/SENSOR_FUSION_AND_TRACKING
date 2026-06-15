"""
Feature Pyramid Network with ResNet-18 backbone for 3-D object detection.

This is a stub module.  The actual implementation lives in the SFA3D repository:
  https://github.com/maudzung/SFA3D

To use the real model:
  1. Clone SFA3D into tools/objdet_models/resnet/
  2. Download the pretrained weights (fpn_resnet_18_epoch_300.pth) from the
     Udacity project resources page.
  3. Place the weights at tools/objdet_models/resnet/pretrained/fpn_resnet_18_epoch_300.pth

The stub below provides the same function signatures so that import-checking
succeeds without the actual model files being present.
"""

import torch
import torch.nn as nn


class _FPNResNetStub(nn.Module):
    """
    Placeholder model that accepts a BEV tensor and returns stub outputs.

    The output dictionary matches the key schema expected by detect_objects():
      hm_cen, cen_offset, direction, z_coor, dim
    """
    def __init__(self, num_layers, heads, head_conv, imagenet_pretrained=False):
        super().__init__()
        # Store heads so output sizes are correct.
        self._heads = heads

    def forward(self, x):
        B = x.shape[0]
        H, W = 152, 152   # hm_size for 608-input FPN-ResNet-18
        outputs = {
            "hm_cen":     torch.zeros(B, self._heads["hm_cen"],     H, W),
            "cen_offset": torch.zeros(B, self._heads["cen_offset"], H, W),
            "direction":  torch.zeros(B, self._heads["direction"],  H, W),
            "z_coor":     torch.zeros(B, self._heads["z_coor"],     H, W),
            "dim":        torch.zeros(B, self._heads["dim"],        H, W),
        }
        return outputs


def get_pose_net(num_layers, heads, head_conv, imagenet_pretrained=False):
    """
    Instantiate the FPN-ResNet pose estimation network.

    Args:
        num_layers (int): ResNet depth (18 for ResNet-18).
        heads (dict): Output head specifications {name: num_channels}.
        head_conv (int): Number of channels in the intermediate conv layer.
        imagenet_pretrained (bool): Whether to load ImageNet backbone weights.

    Returns:
        model (nn.Module): FPN-ResNet model.
    """
    return _FPNResNetStub(num_layers, heads, head_conv, imagenet_pretrained)
