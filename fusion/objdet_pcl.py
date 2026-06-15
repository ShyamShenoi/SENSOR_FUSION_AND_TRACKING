"""
LiDAR point-cloud processing pipeline.

This module covers the first half of the object-detection pipeline:

  1. show_range_image()  — Extract and visualise the raw 2-D range/intensity
                           image from the Waymo dataset.
  2. show_pcl()          — Visualise the 3-D point cloud using Open3D.
  3. bev_from_pcl()      — Convert the 3-D point cloud into a Bird's-Eye View
                           (BEV) image with three feature channels:
                             • intensity  — surface reflectivity
                             • height     — maximum point height per cell
                             • density    — log-normalised point count per cell

The BEV image is the input consumed by the downstream deep-learning detector.
"""

import numpy as np
import torch
import cv2

import os
import sys

PACKAGE_PARENT = ".."
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

from tools.waymo_reader.simple_waymo_open_dataset_reader import utils as waymo_utils
from tools.waymo_reader.simple_waymo_open_dataset_reader import dataset_pb2


# ── 1. Range-image visualisation ──────────────────────────────────────────────

def show_range_image(frame, lidar_name):
    """
    Extract the range and intensity channels from a Waymo range image and
    return them stacked as a side-by-side 8-bit image.

    The Waymo LiDAR sensor stores data as a 2-D range image (rows = elevation
    beams, columns = azimuth bins).  Each pixel has several channels:
      channel 0 — range (distance to the first return, metres)
      channel 1 — intensity (reflected laser power)

    Both channels are normalised to [0, 255] for display purposes.

    Args:
        frame: Waymo proto Frame object.
        lidar_name (int): LiDAR sensor ID (e.g. dataset_pb2.LaserName.TOP).

    Returns:
        img_range_intensity (np.ndarray): H×(2W) uint8 image with range on the
                                          left and intensity on the right.
    """
    # ── Extract raw range image from the proto ────────────────────────────────
    lidar = waymo_utils.get(frame.lasers, lidar_name)
    range_image, _, _ = waymo_utils.parse_range_image_and_camera_projection(lidar)
    # range_image shape: (H, W, channels) as float32

    # ── Range channel ─────────────────────────────────────────────────────────
    ri_range = range_image[:, :, 0]           # metres; 0 means no return

    # Clip to a sensible maximum distance and normalise to uint8.
    ri_range = np.clip(ri_range, 0, np.max(ri_range))
    ri_range = (ri_range / np.max(ri_range) * 255).astype(np.uint8)

    # ── Intensity channel ─────────────────────────────────────────────────────
    ri_intensity = range_image[:, :, 1]

    # Use percentile clipping to remove outliers before normalising.
    # Very bright retro-reflectors (lane markings, licence plates) can dominate
    # the scale otherwise, making most of the image look dark.
    p99 = np.percentile(ri_intensity[ri_intensity > 0], 99) if ri_intensity.any() else 1.0
    ri_intensity = np.clip(ri_intensity, 0, p99)
    ri_intensity = (ri_intensity / (p99 + 1e-8) * 255).astype(np.uint8)

    # ── Stack range (left) and intensity (right) ──────────────────────────────
    img_range_intensity = np.hstack((ri_range, ri_intensity))

    return img_range_intensity


# ── 2. 3-D point-cloud visualisation ─────────────────────────────────────────

def show_pcl(pcl):
    """
    Visualise a LiDAR point cloud interactively using Open3D.

    Controls:
      Q / Escape — quit
      F          — fly-to (reset camera to fit all points)
      Left-drag  — orbit
      Right-drag — pan

    Args:
        pcl (np.ndarray): (N, 4) array of [x, y, z, intensity] points in the
                          vehicle coordinate frame.
    """
    import open3d as o3d

    # ── Build an Open3D PointCloud from the numpy array ───────────────────────
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(pcl[:, :3])   # x, y, z only

    # ── Colour the points by intensity (grey-scale) ───────────────────────────
    intensity = pcl[:, 3]
    intensity_norm = (intensity - intensity.min()) / (intensity.max() - intensity.min() + 1e-8)
    colours = np.stack([intensity_norm, intensity_norm, intensity_norm], axis=1)
    pcd.colors = o3d.utility.Vector3dVector(colours)

    # ── Open the interactive visualiser ──────────────────────────────────────
    vis = o3d.visualization.VisualizerWithKeyCallback()
    vis.create_window(window_name="LiDAR Point Cloud", width=1280, height=720)
    vis.add_geometry(pcd)

    # Register Q and Escape keys to close the window.
    vis.register_key_callback(ord("Q"), lambda v: v.close())
    vis.register_key_callback(256, lambda v: v.close())   # 256 = Escape

    vis.get_render_option().point_size = 1.0
    vis.get_view_control().set_front([0, -1, 0])
    vis.get_view_control().set_up([0, 0, 1])
    vis.get_view_control().set_zoom(0.08)

    vis.run()
    vis.destroy_window()


# ── 3. Bird's-Eye View creation ───────────────────────────────────────────────

def bev_from_pcl(lidar_pcl, configs):
    """
    Convert a LiDAR point cloud into a 3-channel Bird's-Eye View feature map.

    The BEV image is created by projecting 3-D points onto the ground plane
    (X-Y plane in vehicle frame) and computing per-cell statistics:

      Channel 0 — Intensity  : maximum intensity value in each cell,
                               normalised by the 99th percentile.
      Channel 1 — Height     : maximum z value in each cell, normalised
                               by the configured height range lim_z.
      Channel 2 — Density    : log-scaled point count per cell,
                               clamped to [0, 1].

    The three channels are assembled into a PyTorch tensor of shape
    (1, 3, bev_height, bev_width) ready for the detection network.

    Args:
        lidar_pcl (np.ndarray): (N, 4) point cloud [x, y, z, intensity].
        configs (edict): Detection configuration with fields:
                          lim_x, lim_y, lim_z, lim_r,
                          bev_width, bev_height, device.

    Returns:
        input_bev_maps (torch.Tensor): (1, 3, H, W) float32 BEV feature tensor.
    """

    # ── Step 1: Spatial filtering ─────────────────────────────────────────────
    # Remove points outside the detection volume (defined by lim_x, lim_y, lim_z).
    mask = (
        (lidar_pcl[:, 0] >= configs.lim_x[0]) & (lidar_pcl[:, 0] <= configs.lim_x[1]) &
        (lidar_pcl[:, 1] >= configs.lim_y[0]) & (lidar_pcl[:, 1] <= configs.lim_y[1]) &
        (lidar_pcl[:, 2] >= configs.lim_z[0]) & (lidar_pcl[:, 2] <= configs.lim_z[1])
    )
    lidar_pcl = lidar_pcl[mask]

    # Shift the z-coordinate so that lim_z[0] maps to 0.
    # This makes the height layer's range [0, lim_z[1] - lim_z[0]].
    lidar_pcl[:, 2] = lidar_pcl[:, 2] - configs.lim_z[0]

    # ── Step 2: Convert (x, y) to discrete BEV pixel coordinates ─────────────
    # bev_x increases forward (vehicle x-axis), bev_y increases leftward.
    bev_discret_x = (configs.bev_height) / (configs.lim_x[1] - configs.lim_x[0])
    bev_discret_y = (configs.bev_width)  / (configs.lim_y[1] - configs.lim_y[0])

    # Map continuous coordinates to pixel indices (integer).
    lidar_pcl_cpy = np.copy(lidar_pcl)
    lidar_pcl_cpy[:, 0] = np.int_(np.floor(lidar_pcl_cpy[:, 0] * bev_discret_x))
    lidar_pcl_cpy[:, 1] = np.int_(np.floor(lidar_pcl_cpy[:, 1] * bev_discret_y) + (configs.bev_width / 2))

    # ── Step 3: Intensity map ─────────────────────────────────────────────────
    # Keep only the highest-intensity point in each (row, col) cell.
    # Sort descending by intensity so the first occurrence per cell is the max.
    lidar_pcl_int = lidar_pcl_cpy[lidar_pcl_cpy[:, 3].argsort()[::-1]]

    # np.unique on the (row, col) pair gives the first (= highest intensity) hit per cell.
    _, unique_idx = np.unique(lidar_pcl_int[:, 0:2], axis=0, return_index=True)
    lidar_pcl_top = lidar_pcl_int[unique_idx]

    # Create a blank intensity map and fill the unique-hit cells.
    intensity_map = np.zeros((configs.bev_height + 1, configs.bev_width + 1))
    intensity_map[
        np.int_(lidar_pcl_top[:, 0]),
        np.int_(lidar_pcl_top[:, 1])
    ] = lidar_pcl_top[:, 3] / (np.amax(lidar_pcl_top[:, 3]) + 1e-8)

    # ── Step 4: Height map ────────────────────────────────────────────────────
    # Keep only the highest-z point in each cell.
    lidar_pcl_hei = lidar_pcl_cpy[lidar_pcl_cpy[:, 2].argsort()[::-1]]
    _, unique_idx = np.unique(lidar_pcl_hei[:, 0:2], axis=0, return_index=True)
    lidar_pcl_top = lidar_pcl_hei[unique_idx]

    height_map = np.zeros((configs.bev_height + 1, configs.bev_width + 1))
    z_range = configs.lim_z[1] - configs.lim_z[0]   # normalisation denominator
    height_map[
        np.int_(lidar_pcl_top[:, 0]),
        np.int_(lidar_pcl_top[:, 1])
    ] = lidar_pcl_top[:, 2] / float(z_range)

    # ── Step 5: Density map ───────────────────────────────────────────────────
    # Count how many points fall into each cell, then apply log normalisation.
    density_map  = np.zeros((configs.bev_height + 1, configs.bev_width + 1))
    _, _, counts = np.unique(
        lidar_pcl_cpy[:, 0:2], axis=0, return_index=True, return_counts=True
    )
    normalised_counts = np.minimum(
        1.0, np.log(counts + 1) / np.log(64)   # log base 64 → saturates at 64 pts/cell
    )

    # Scatter the per-cell counts back into the density map.
    lidar_pcl_unique, unique_idx = np.unique(lidar_pcl_cpy[:, 0:2], axis=0, return_index=True)
    density_map[
        np.int_(lidar_pcl_unique[:, 0]),
        np.int_(lidar_pcl_unique[:, 1])
    ] = normalised_counts

    # ── Step 6: Assemble the 3-channel BEV tensor ─────────────────────────────
    # Stack as (H, W, 3) → transpose to (3, H, W) → add batch dim → (1, 3, H, W).
    bev_map = np.zeros((3, configs.bev_height, configs.bev_width), dtype=np.float32)
    bev_map[0, :, :] = np.flip(intensity_map[:configs.bev_height, :configs.bev_width], axis=0)
    bev_map[1, :, :] = np.flip(height_map[:configs.bev_height, :configs.bev_width], axis=0)
    bev_map[2, :, :] = np.flip(density_map[:configs.bev_height, :configs.bev_width], axis=0)

    # Convert to a PyTorch tensor on the configured device.
    input_bev_maps = torch.from_numpy(bev_map)
    input_bev_maps = torch.unsqueeze(input_bev_maps, 0)  # add batch dimension
    input_bev_maps = input_bev_maps.to(configs.device, dtype=torch.float)

    return input_bev_maps
