"""
Object-detection performance evaluation.

Two functions are provided:

  measure_detection_performance()
    Compares model detections against ground-truth labels for a *single* frame.
    Returns per-detection IOU values and counts of true/false positives and
    false negatives.

  compute_performance_stats()
    Aggregates the per-frame results across a full sequence and computes:
      - Precision  = TP / (TP + FP)
      - Recall     = TP / (TP + FN)
    Also plots histograms of IOU and position error distributions.

IoU (Intersection over Union) measures the overlap between two bounding boxes.
For 3-D rotated boxes we compute the 2-D footprint IoU (bird's-eye view only),
which is the industry-standard metric for autonomous driving evaluation.

Evaluation format
-----------------
Each detection/label is a list:
    [class_id, x, y, z, height, width, length, yaw]
where x, y, z are in the vehicle frame (metres) and yaw is in radians.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # non-interactive backend; safe for headless environments
import matplotlib.pyplot as plt

from shapely.geometry import Polygon
import torch

import os
import sys

PACKAGE_PARENT = ".."
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

import utils.objdet_tools as tools


# ── Per-frame evaluation ───────────────────────────────────────────────────────

def measure_detection_performance(detections, labels, labels_valid, min_iou=0.5):
    """
    Compare detections against valid ground-truth labels for one frame.

    Algorithm
    ---------
    1. For every valid label, find the detection with the highest IoU.
    2. If best IoU ≥ min_iou  → True Positive (TP); record the IoU and the
       3-D centre error (dx, dy, dz).
    3. If best IoU < min_iou  → False Negative (FN); the label was missed.
    4. Detections not matched to any label → False Positive (FP).

    Args:
        detections (list): Model detections; each is [id, x, y, z, h, w, l, yaw].
        labels (list): Ground-truth label protos from the Waymo dataset.
        labels_valid (np.ndarray[bool]): Validity flag per label.
        min_iou (float): Minimum IoU for a detection to count as TP.

    Returns:
        det_performance (list): Contains three items:
            [0] ious       (list[float]) — IoU per TP detection
            [1] center_devs (list[list]) — [dx, dy, dz] per TP detection
            [2] pos_neg_ratio (list[int]) — [TP, FP, FN] counts
    """
    ious       = []
    center_devs = []

    true_positives  = 0
    false_positives = 0
    false_negatives = 0

    # Track which detections have been claimed (each detection can only match one label).
    det_matched = [False] * len(detections)

    for label, valid in zip(labels, labels_valid):
        # Skip invalid labels (outside detection area, occluded, non-vehicle, etc.).
        if not valid:
            continue

        # Extract ground-truth box geometry.
        gt_id  = label.type
        gt_x   = label.box.center_x
        gt_y   = label.box.center_y
        gt_z   = label.box.center_z
        gt_h   = label.box.height
        gt_w   = label.box.width
        gt_l   = label.box.length
        gt_yaw = label.box.heading

        # Compute IoU between this label and every detection.
        best_iou   = 0.0
        best_det_i = -1

        for i, det in enumerate(detections):
            _, det_x, det_y, det_z, det_h, det_w, det_l, det_yaw = det

            # Compute 2-D footprint corners for both boxes.
            gt_corners  = tools.compute_box_corners(gt_x, gt_y, gt_w, gt_l, gt_yaw)
            det_corners = tools.compute_box_corners(det_x, det_y, det_w, det_l, det_yaw)

            # Build Shapely polygons from the corners.
            gt_poly  = Polygon(gt_corners)
            det_poly = Polygon(det_corners)

            # Intersection over Union (2-D footprint).
            if not gt_poly.is_valid or not det_poly.is_valid:
                continue

            intersection = gt_poly.intersection(det_poly).area
            union        = gt_poly.union(det_poly).area
            iou          = intersection / (union + 1e-10)

            if iou > best_iou:
                best_iou   = iou
                best_det_i = i

        # Decide: TP or FN based on the best available IoU.
        if best_iou >= min_iou and not det_matched[best_det_i]:
            true_positives += 1
            det_matched[best_det_i] = True

            ious.append(best_iou)

            # 3-D centre error between matched detection and label.
            det = detections[best_det_i]
            dx  = det[1] - gt_x
            dy  = det[2] - gt_y
            dz  = det[3] - gt_z
            center_devs.append([dx, dy, dz])
        else:
            false_negatives += 1

    # Any unmatched detections are false positives.
    false_positives = len(detections) - true_positives

    pos_neg_ratio = [true_positives, false_positives, false_negatives]
    det_performance = [ious, center_devs, pos_neg_ratio]

    return det_performance


# ── Sequence-level statistics ─────────────────────────────────────────────────

def compute_performance_stats(det_performance_all, configs):
    """
    Aggregate per-frame detection metrics and print + plot summary statistics.

    Computes precision and recall over the full sequence and generates 2×3
    histogram subplots showing:
      Row 0: IoU distribution, x-error, y-error
      Row 1: z-error (placeholder style for layout), z-error full

    Args:
        det_performance_all (list): List of per-frame det_performance from
                                     measure_detection_performance().
        configs (edict): Detection config (used for title/context).
    """
    # Flatten per-frame lists into sequence-level arrays.
    all_ious        = []
    all_center_devs = []
    TP_total = 0
    FP_total = 0
    FN_total = 0

    for det_perf in det_performance_all:
        ious, center_devs, pnr = det_perf
        all_ious.extend(ious)
        all_center_devs.extend(center_devs)
        TP_total += pnr[0]
        FP_total += pnr[1]
        FN_total += pnr[2]

    # ── Precision and Recall ──────────────────────────────────────────────────
    precision = TP_total / (TP_total + FP_total + 1e-10)
    recall    = TP_total / (TP_total + FN_total + 1e-10)

    print(f"\n=== Detection Performance ===")
    print(f"  TP={TP_total}, FP={FP_total}, FN={FN_total}")
    print(f"  Precision : {precision:.4f}")
    print(f"  Recall    : {recall:.4f}")

    if len(all_ious) == 0:
        print("  No true positives — cannot compute IoU or position error stats.")
        return

    # ── Statistics ────────────────────────────────────────────────────────────
    all_ious_arr = np.array(all_ious)
    all_devs_arr = np.array(all_center_devs)   # shape (N, 3)

    dx = all_devs_arr[:, 0]
    dy = all_devs_arr[:, 1]
    dz = all_devs_arr[:, 2]

    print(f"\n  IoU  — mean: {np.mean(all_ious_arr):.3f}  std: {np.std(all_ious_arr):.3f}")
    print(f"  dx   — mean: {np.mean(dx):.3f}  std: {np.std(dx):.3f}")
    print(f"  dy   — mean: {np.mean(dy):.3f}  std: {np.std(dy):.3f}")
    print(f"  dz   — mean: {np.mean(dz):.3f}  std: {np.std(dz):.3f}")

    # ── Histograms ────────────────────────────────────────────────────────────
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    fig.suptitle(
        f"Detection Performance  |  arch={configs.arch}  thresh={configs.conf_thresh}\n"
        f"P={precision:.3f}   R={recall:.3f}   TP={TP_total}   FP={FP_total}   FN={FN_total}",
        fontsize=12,
    )

    def _hist(ax, data, title, xlabel):
        ax.hist(data, bins=30, color="steelblue", edgecolor="white", linewidth=0.5)
        ax.set_title(title)
        ax.set_xlabel(xlabel)
        ax.set_ylabel("count")
        ax.text(
            0.97, 0.95,
            f"μ={np.mean(data):.3f}\nσ={np.std(data):.3f}",
            transform=ax.transAxes,
            ha="right", va="top",
            bbox=dict(boxstyle="round", facecolor="white", alpha=0.7),
        )

    _hist(axes[0, 0], all_ious_arr, "IoU distribution",  "IoU")
    _hist(axes[0, 1], dx,           "x error",           "dx [m]")
    _hist(axes[0, 2], dy,           "y error",           "dy [m]")
    _hist(axes[1, 0], dz,           "z error",           "dz [m]")

    # Leave remaining subplot slots clean.
    axes[1, 1].axis("off")
    axes[1, 2].axis("off")

    plt.tight_layout()
    plt.savefig("detection_performance.png", dpi=100, bbox_inches="tight")
    print("  Performance plot saved to detection_performance.png")
    plt.close(fig)
