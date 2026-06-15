"""
3-D object detection from a Bird's-Eye View LiDAR map.

Two backbone architectures are supported:
  1. darknet  — Complex-YOLOv4 (Euler-angle YOLOv4 for 3-D boxes)
  2. fpn_resnet — Feature-Pyramid Network with ResNet-18 backbone (SFA3D)

Both networks operate on the same (1, 3, 608, 608) BEV input tensor and
produce detections in the format:
    [class_id, x, y, z, height, width, length, yaw]
where x, y, z are in the vehicle coordinate frame (metres) and yaw is in
radians.

Usage
-----
    configs = load_configs(model_name='fpn_resnet')
    model   = create_model(configs)
    objects = detect_objects(lidar_bev, model, configs)
"""

import numpy as np
import torch
from easydict import EasyDict as edict

import os
import sys

PACKAGE_PARENT = ".."
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

# ── Model imports ──────────────────────────────────────────────────────────────
from tools.objdet_models.resnet.models import fpn_resnet
from tools.objdet_models.resnet.utils.evaluation_utils import decode, post_processing
from tools.objdet_models.resnet.utils.torch_utils import _sigmoid

from tools.objdet_models.darknet.models.darknet2pytorch import Darknet as darknet
from tools.objdet_models.darknet.utils.evaluation_utils import post_processing_v2


# ── Configuration ──────────────────────────────────────────────────────────────

def load_configs_model(model_name="darknet", configs=None):
    """
    Populate model-specific hyper-parameters into the configs edict.

    Each architecture has its own set of parameters (network dimensions,
    confidence thresholds, weight-file paths, etc.).  This function handles
    both 'darknet' and 'fpn_resnet' in one place so the rest of the code
    can stay architecture-agnostic.

    Args:
        model_name (str): 'darknet' or 'fpn_resnet'.
        configs (edict or None): Existing config dict to extend.  A new one
                                  is created if None is passed.

    Returns:
        configs (edict): Config dict with all model-specific fields set.
    """
    if configs is None:
        configs = edict()

    curr_path   = os.path.dirname(os.path.realpath(__file__))
    parent_path = os.path.abspath(os.path.join(curr_path, os.pardir))

    if model_name == "darknet":
        configs.model_path         = os.path.join(parent_path, "tools", "objdet_models", "darknet")
        configs.pretrained_filename = os.path.join(configs.model_path, "pretrained", "complex_yolov4_mse_loss.pth")
        configs.arch               = "darknet"
        configs.batch_size         = 4
        configs.cfgfile            = os.path.join(configs.model_path, "config", "complex_yolov4.cfg")
        configs.conf_thresh        = 0.5
        configs.distributed        = False
        configs.img_size           = 608
        configs.nms_thresh         = 0.4
        configs.num_samples        = None
        configs.num_workers        = 4
        configs.pin_memory         = True
        configs.use_giou_loss      = False

    elif model_name == "fpn_resnet":
        configs.model_path          = os.path.join(parent_path, "tools", "objdet_models", "resnet")
        configs.pretrained_filename = os.path.join(configs.model_path, "pretrained", "fpn_resnet_18_epoch_300.pth")
        configs.pretrained_path     = configs.pretrained_filename
        configs.arch                = "fpn_resnet"
        configs.batch_size          = 4
        configs.conf_thresh         = 0.5
        configs.distributed         = False
        configs.num_samples         = None
        configs.num_workers         = 1
        configs.pin_memory          = True

        # ResNet-18 backbone depth.
        configs.num_layers          = 18

        configs.saved_fn            = "fpn_resnet"
        configs.k                   = 50     # top-K peaks to decode per heatmap
        configs.peak_thresh         = 0.2
        configs.save_test_output    = False
        configs.output_format       = "image"
        configs.output_video_fn     = "out_fpn_resnet"
        configs.output_width        = 608
        configs.input_size          = (608, 608)
        configs.hm_size             = (152, 152)
        configs.down_ratio          = 4
        configs.max_objects         = 50
        configs.imagenet_pretrained = False
        configs.head_conv           = 64
        configs.num_classes         = 3
        configs.num_center_offset   = 2
        configs.num_z               = 1
        configs.num_dim             = 3
        configs.num_direction       = 2   # encoded as (sin, cos)
        configs.heads = {
            "hm_cen":     configs.num_classes,
            "cen_offset": configs.num_center_offset,
            "direction":  configs.num_direction,
            "z_coor":     configs.num_z,
            "dim":        configs.num_dim,
        }
        configs.num_input_features  = 4

    else:
        raise ValueError(f"Unknown model name: '{model_name}'.  Choose 'darknet' or 'fpn_resnet'.")

    configs.min_iou = 0.5   # minimum IoU to count as a true positive in evaluation

    # Device selection: CPU-only by default (no GPU assumed in CI/development).
    configs.no_cuda = True
    configs.gpu_idx = 0
    configs.device  = torch.device("cpu" if configs.no_cuda else f"cuda:{configs.gpu_idx}")

    return configs


def load_configs(model_name="fpn_resnet", configs=None):
    """
    Load the full set of detection parameters (BEV geometry + model config).

    The BEV geometry parameters define the detection volume in metres and the
    pixel resolution of the BEV image.  They are shared by both architectures.

    Args:
        model_name (str): 'darknet' or 'fpn_resnet'.
        configs (edict or None): Existing config dict to extend.

    Returns:
        configs (edict): Complete configuration ready for create_model() and
                          detect_objects().
    """
    if configs is None:
        configs = edict()

    # ── BEV geometry ──────────────────────────────────────────────────────────
    configs.lim_x   = [0, 50]       # forward range (metres): 0 → 50 m
    configs.lim_y   = [-25, 25]     # lateral range (metres): ±25 m
    configs.lim_z   = [-1, 3]       # height range  (metres): -1 → 3 m
    configs.lim_r   = [0, 1.0]      # reflected intensity range
    configs.bev_width  = 608        # BEV image width  (pixels)
    configs.bev_height = 608        # BEV image height (pixels)

    # Merge model-specific parameters.
    configs = load_configs_model(model_name, configs)

    # Visualisation.
    configs.output_width = 608
    configs.obj_colors   = [[0, 255, 255], [0, 0, 255], [255, 0, 0]]

    return configs


# ── Model construction ─────────────────────────────────────────────────────────

def create_model(configs):
    """
    Instantiate the detection model, load pretrained weights, and set eval mode.

    Args:
        configs (edict): Config from load_configs(), must include
                          pretrained_filename and arch fields.

    Returns:
        model (nn.Module): PyTorch model in evaluation mode on configs.device.

    Raises:
        AssertionError: If the pretrained weight file does not exist.
    """
    assert os.path.isfile(configs.pretrained_filename), \
        f"Pretrained weights not found at: {configs.pretrained_filename}"

    if configs.arch == "darknet" and configs.cfgfile is not None:
        print("Using darknet (Complex-YOLOv4) backbone")
        model = darknet(cfgfile=configs.cfgfile, use_giou_loss=configs.use_giou_loss)

    elif "fpn_resnet" in configs.arch:
        print("Using FPN-ResNet backbone")
        model = fpn_resnet.get_pose_net(
            num_layers=configs.num_layers,
            heads=configs.heads,
            head_conv=configs.head_conv,
            imagenet_pretrained=configs.imagenet_pretrained,
        )

    else:
        raise AssertionError(f"Undefined model backbone: {configs.arch}")

    # Load pretrained weights (map to CPU to avoid GPU dependency).
    model.load_state_dict(torch.load(configs.pretrained_filename, map_location="cpu"))
    print(f"Loaded weights from: {configs.pretrained_filename}")

    model = model.to(device=configs.device)
    model.eval()   # disable batch-norm / dropout during inference

    return model


# ── Inference ─────────────────────────────────────────────────────────────────

def detect_objects(input_bev_maps, model, configs):
    """
    Run the detection model and convert BEV-space predictions to vehicle space.

    The network outputs bounding-box centres and dimensions in BEV pixel
    coordinates.  This function converts them to metric vehicle-frame
    coordinates using the known BEV resolution and limits.

    Args:
        input_bev_maps (torch.Tensor): (1, 3, H, W) BEV feature map.
        model (nn.Module): Detection model (darknet or fpn_resnet).
        configs (edict): Detection configuration.

    Returns:
        objects (list): Each entry is
                        [class_id, x, y, z, height, width, length, yaw].
                        x, y, z are in metres (vehicle frame), yaw in radians.
    """
    with torch.no_grad():   # disable gradient tracking for memory efficiency
        outputs = model(input_bev_maps)

        if "darknet" in configs.arch:
            # Complex-YOLO post-processing decodes (x, y, w, l, im, re) where
            # im and re encode the yaw as sin/cos components.
            output_post = post_processing_v2(
                outputs,
                conf_thresh=configs.conf_thresh,
                nms_thresh=configs.nms_thresh,
            )
            detections = []
            for sample_i in range(len(output_post)):
                if output_post[sample_i] is None:
                    continue
                for obj in output_post[sample_i]:
                    x, y, w, l, im, re, _, _, _ = obj
                    yaw = np.arctan2(im, re)   # recover yaw from Euler encoding
                    detections.append([1, x, y, 0.0, 1.50, w, l, yaw])

        elif "fpn_resnet" in configs.arch:
            # SFA3D head outputs a heatmap (hm_cen) plus regression offsets.
            # Apply sigmoid to squash logits to [0, 1] before decoding.
            outputs["hm_cen"]     = _sigmoid(outputs["hm_cen"])
            outputs["cen_offset"] = _sigmoid(outputs["cen_offset"])

            # decode() extracts top-K peaks from the heatmap and assembles
            # (class, bev_x, bev_y, z, h, w, l, yaw) tuples.
            detections = decode(
                outputs["hm_cen"],
                outputs["cen_offset"],
                outputs["direction"],
                outputs["z_coor"],
                outputs["dim"],
                K=configs.k,
            )
            detections = detections.cpu().numpy().astype(np.float32)
            detections = post_processing(detections, configs)
            detections = detections[0][1]   # class 1 = vehicle

    # ── Convert from BEV pixel space to vehicle metric space ──────────────────
    objects = []

    if len(detections) > 0:
        for obj in detections:
            _, bev_x, bev_y, z, h, bev_w, bev_l, yaw = obj

            # Scale BEV pixel coordinates back to metres.
            # BEV pixel (0, 0) corresponds to the minimum x, y corner of the
            # detection volume.
            x = bev_y / configs.bev_height * (configs.lim_x[1] - configs.lim_x[0])
            y = (bev_x / configs.bev_width * (configs.lim_y[1] - configs.lim_y[0])
                 - (configs.lim_y[1] - configs.lim_y[0]) / 2.0)

            # Scale width and length from pixels to metres.
            w = bev_w / configs.bev_width  * (configs.lim_y[1] - configs.lim_y[0])
            l = bev_l / configs.bev_height * (configs.lim_x[1] - configs.lim_x[0])

            # Only keep detections that fall inside the configured detection volume.
            if (configs.lim_x[0] <= x <= configs.lim_x[1]
                    and configs.lim_y[0] <= y <= configs.lim_y[1]
                    and configs.lim_z[0] <= z <= configs.lim_z[1]):
                objects.append([1, x, y, z, h, w, l, yaw])

    return objects
