"""
Complex-YOLOv4 Darknet model wrapper.

This is a stub for the Darknet architecture used in the midterm project.
The real implementation is from:
  https://github.com/maudzung/Complex-YOLOv4-Pytorch

To use the real model:
  1. Clone the Complex-YOLOv4 repository into tools/objdet_models/darknet/
  2. Download pretrained weights (complex_yolov4_mse_loss.pth) from the
     Udacity project resources page.
  3. Place weights at tools/objdet_models/darknet/pretrained/complex_yolov4_mse_loss.pth
  4. Place the YOLOv4 cfg file at tools/objdet_models/darknet/config/complex_yolov4.cfg

The stub provides matching class signatures for import-check purposes.
"""

import torch
import torch.nn as nn


class Darknet(nn.Module):
    """
    Complex-YOLOv4 network for 3-D object detection from BEV inputs.

    Args:
        cfgfile (str): Path to the YOLOv4 .cfg configuration file.
        use_giou_loss (bool): Whether the model was trained with GIoU loss.
    """

    def __init__(self, cfgfile, use_giou_loss=False):
        super().__init__()
        self.cfgfile       = cfgfile
        self.use_giou_loss = use_giou_loss
        # Stub conv layer — replaced by the real architecture on installation.
        self._stub = nn.Identity()

    def forward(self, x):
        """
        Run forward pass and return raw detection tensors.

        Args:
            x (torch.Tensor): (B, 3, H, W) BEV feature map.

        Returns:
            list: Raw YOLO detection outputs (stub returns empty list).
        """
        return []

    def load_darknet_weights(self, weights_path):
        """Load weights from a Darknet binary .weights file."""
        pass
