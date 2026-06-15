"""
Object-detection helper utilities shared by multiple modules.

Provides:
  - LiDAR range-image → point cloud conversion helpers.
  - Label validation (filters out occluded, out-of-range, non-vehicle labels).
  - Ground-truth label → detection object conversion.
  - BEV projection and visualisation.
  - Camera image utilities.
  - compute_box_corners() — used by objdet_eval.py for IoU computation.
"""

import cv2
import numpy as np
import math
from shapely.geometry import Polygon

import os
import sys

PACKAGE_PARENT = ".."
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

from tools.waymo_reader.simple_waymo_open_dataset_reader import utils as waymo_utils
from tools.waymo_reader.simple_waymo_open_dataset_reader import WaymoDataFileReader, dataset_pb2, label_pb2


# ── LiDAR helpers ─────────────────────────────────────────────────────────────

def compute_beam_inclinations(calibration, height):
    """
    Return the inclination angle (elevation, in radians) for each laser beam.

    Some Waymo calibrations supply explicit per-beam inclinations; others only
    give min/max so we interpolate linearly.

    Args:
        calibration: Waymo LaserCalibration proto.
        height (int): Number of rows in the range image (= number of beams).

    Returns:
        np.ndarray: (height,) array of inclination angles in radians.
    """
    if len(calibration.beam_inclinations) > 0:
        return np.array(calibration.beam_inclinations)
    return np.linspace(calibration.beam_inclination_min, calibration.beam_inclination_max, height)


def compute_range_image_polar(range_image, extrinsic, inclination):
    """
    Convert a range image to polar (azimuth, elevation, range) coordinates.

    Args:
        range_image (np.ndarray): (H, W) float array of range values.
        extrinsic (np.ndarray): 4×4 sensor-to-vehicle transform.
        inclination (np.ndarray): (H,) beam elevation angles.

    Returns:
        np.ndarray: (3, H, W) array [azimuth, elevation, range].
    """
    H, W = range_image.shape[:2]
    az_correction = math.atan2(extrinsic[1, 0], extrinsic[0, 0])
    azimuth = np.linspace(np.pi, -np.pi, W) - az_correction

    azimuth_tiled    = np.broadcast_to(azimuth[np.newaxis, :], (H, W))
    inclination_tiled = np.broadcast_to(inclination[:, np.newaxis], (H, W))

    return np.stack((azimuth_tiled, inclination_tiled, range_image))


def compute_range_image_cartesian(range_image_polar, extrinsic, pixel_pose, frame_pose):
    """
    Convert polar LiDAR coordinates to Cartesian vehicle coordinates.

    Args:
        range_image_polar (np.ndarray): (3, H, W) [azimuth, elevation, range].
        extrinsic (np.ndarray): 4×4 sensor-to-vehicle transform.
        pixel_pose: Not used (reserved for per-pixel pose correction).
        frame_pose: Not used.

    Returns:
        np.ndarray: (4, H, W) homogeneous Cartesian points in vehicle frame.
    """
    az    = range_image_polar[0]
    incl  = range_image_polar[1]
    rng   = range_image_polar[2]

    cos_az   = np.cos(az)
    sin_az   = np.sin(az)
    cos_incl = np.cos(incl)
    sin_incl = np.sin(incl)

    x = cos_az * cos_incl * rng
    y = sin_az * cos_incl * rng
    z = sin_incl * rng

    pts = np.stack([x, y, z, np.ones_like(z)])
    pts = np.einsum("ij,jkl->ikl", extrinsic, pts)

    return pts


def get_rotation_matrix(roll, pitch, yaw):
    """
    Convert per-pixel roll/pitch/yaw arrays to (H, W, 4, 4) rotation matrices.
    Used only for per-pixel pose correction (commented out in the reference).
    """
    cos_r, sin_r = np.cos(roll),  np.sin(roll)
    cos_p, sin_p = np.cos(pitch), np.sin(pitch)
    cos_y, sin_y = np.cos(yaw),   np.sin(yaw)

    ones  = np.ones_like(yaw)
    zeros = np.zeros_like(yaw)

    r_roll  = np.stack([[ones, zeros, zeros], [zeros, cos_r, -sin_r], [zeros, sin_r, cos_r]])
    r_pitch = np.stack([[cos_p, zeros, sin_p], [zeros, ones, zeros], [-sin_p, zeros, cos_p]])
    r_yaw   = np.stack([[cos_y, -sin_y, zeros], [sin_y, cos_y, zeros], [zeros, zeros, ones]])

    pose = np.einsum("ijhw,jkhw,klhw->ilhw", r_yaw, r_pitch, r_roll)
    return pose.transpose(2, 3, 0, 1)


def project_to_pointcloud(frame, ri, camera_projection, range_image_pose, calibration):
    """
    Convert a Waymo range image into a 3-D point cloud in vehicle space.

    Args:
        frame: Waymo Frame proto.
        ri (np.ndarray): (H, W, C) range image tensor.
        camera_projection, range_image_pose: Waymo proto fields (partially used).
        calibration: Waymo LaserCalibration proto.

    Returns:
        pcl (np.ndarray): (N, 3) xyz point cloud.
        pcl_attr (np.ndarray): (N, C) attributes (intensity etc.).
    """
    beam_inclinations = compute_beam_inclinations(calibration, ri.shape[0])
    beam_inclinations = np.flip(beam_inclinations)

    extrinsic  = np.array(calibration.extrinsic.transform).reshape(4, 4)
    frame_pose = np.array(frame.pose.transform).reshape(4, 4)

    ri_polar     = compute_range_image_polar(ri[:, :, 0], extrinsic, beam_inclinations)
    ri_cartesian = compute_range_image_cartesian(ri_polar, extrinsic, None, frame_pose)
    ri_cartesian = ri_cartesian.transpose(1, 2, 0)

    mask = ri[:, :, 0] > 0   # keep only valid range pixels

    return ri_cartesian[mask, :3], ri[mask]


def pcl_from_range_image(frame, lidar_name):
    """
    Extract the LiDAR point cloud from a Waymo frame.

    Args:
        frame: Waymo Frame proto.
        lidar_name (int): LiDAR ID (e.g. dataset_pb2.LaserName.TOP).

    Returns:
        points_all (np.ndarray): (N, 4) [x, y, z, intensity].
    """
    lidar = waymo_utils.get(frame.lasers, lidar_name)
    range_image, camera_projection, range_image_pose = \
        waymo_utils.parse_range_image_and_camera_projection(lidar)

    lidar_calib = waymo_utils.get(frame.context.laser_calibrations, lidar_name)
    pcl, pcl_attr = project_to_pointcloud(frame, range_image, camera_projection,
                                          range_image_pose, lidar_calib)

    # Combine xyz coordinates with the intensity channel (index 1 of pcl_attr).
    points_all = np.column_stack((pcl, pcl_attr[:, 1]))

    return points_all


# ── BEV helpers ───────────────────────────────────────────────────────────────

def compute_box_corners(x, y, w, l, yaw):
    """
    Compute the four 2-D corners of a rotated bounding box.

    The corners are ordered: front-left, rear-left, rear-right, front-right.

    Args:
        x, y (float): Box centre in metres.
        w, l (float): Width and length in metres.
        yaw  (float): Heading angle in radians.

    Returns:
        list of 4 (x, y) tuples.
    """
    cos_yaw = np.cos(yaw)
    sin_yaw = np.sin(yaw)

    fl = (x - w/2*cos_yaw - l/2*sin_yaw,  y - w/2*sin_yaw + l/2*cos_yaw)
    rl = (x - w/2*cos_yaw + l/2*sin_yaw,  y - w/2*sin_yaw - l/2*cos_yaw)
    rr = (x + w/2*cos_yaw + l/2*sin_yaw,  y + w/2*sin_yaw - l/2*cos_yaw)
    fr = (x + w/2*cos_yaw - l/2*sin_yaw,  y + w/2*sin_yaw + l/2*cos_yaw)

    return [fl, rl, rr, fr]


def is_label_inside_detection_area(label, configs, min_overlap=0.5):
    """
    Return True if the label's footprint sufficiently overlaps the detection area.

    Args:
        label (list): [class_id, x, y, z, h, w, l, yaw].
        configs (edict): Detection config with lim_x, lim_y.
        min_overlap (float): Minimum required fractional overlap.

    Returns:
        bool
    """
    _, x, y, _, _, w, l, yaw = label
    label_corners = compute_box_corners(x, y, w, l, yaw)
    label_poly    = Polygon(label_corners)

    da_w = configs.lim_x[1] - configs.lim_x[0]
    da_l = configs.lim_y[1] - configs.lim_y[0]
    da_x = configs.lim_x[0] + da_w / 2
    da_y = configs.lim_y[0] + da_l / 2
    da_corners = compute_box_corners(da_x, da_y, da_w, da_l, 0)
    da_poly     = Polygon(da_corners)

    if label_poly.area < 1e-10:
        return False

    overlap = da_poly.intersection(label_poly).area / label_poly.area

    return overlap > min_overlap


def validate_object_labels(object_labels, pcl, configs, min_num_points):
    """
    Return a boolean array indicating which labels are valid for evaluation.

    A label is invalid if it:
      - Contains fewer than min_num_points LiDAR returns.
      - Falls outside the detection area.
      - Has difficulty > 0 or is not a vehicle.

    Args:
        object_labels (list): Waymo laser_labels.
        pcl (np.ndarray): (N, 4) point cloud.
        configs (edict): Detection config.
        min_num_points (int): Minimum LiDAR returns inside a label box.

    Returns:
        valid_flags (np.ndarray[bool]): (len(object_labels),) validity mask.
    """
    valid_flags = np.ones(len(object_labels), dtype=bool)

    vehicle_to_labels = [
        np.linalg.inv(waymo_utils.get_box_transformation_matrix(label.box))
        for label in object_labels
    ]
    vehicle_to_labels = np.stack(vehicle_to_labels)

    pcl_no_int = pcl[:, :3]
    pcl1 = np.concatenate((pcl_no_int, np.ones_like(pcl_no_int[:, 0:1])), axis=1)
    proj_pcl = np.einsum("lij,bj->lbi", vehicle_to_labels, pcl1)

    mask   = np.logical_and.reduce(np.logical_and(proj_pcl >= -1, proj_pcl <= 1), axis=2)
    counts = mask.sum(1)
    valid_flags = counts >= min_num_points

    for index, label in enumerate(object_labels):
        label_obj = [label.type, label.box.center_x, label.box.center_y, label.box.center_z,
                     label.box.height, label.box.width, label.box.length, label.box.heading]
        valid_flags[index] = valid_flags[index] and is_label_inside_detection_area(label_obj, configs)
        if label.detection_difficulty_level > 0 or label.type != label_pb2.Label.Type.TYPE_VEHICLE:
            valid_flags[index] = False

    return valid_flags


def convert_labels_into_objects(object_labels, configs):
    """
    Convert Waymo label protos into detection-format lists.

    Args:
        object_labels (list): Waymo laser_labels.
        configs (edict): Detection config.

    Returns:
        detections (list): Each entry [class_id, x, y, z, h, w, l, yaw].
    """
    detections = []
    for label in object_labels:
        if label.type == 1:   # TYPE_VEHICLE = 1
            candidate = [
                label.type,
                label.box.center_x, label.box.center_y, label.box.center_z,
                label.box.height,   label.box.width,    label.box.length,
                label.box.heading,
            ]
            if is_label_inside_detection_area(candidate, configs):
                detections.append(candidate)
    return detections


def project_detections_into_bev(bev_map, detections, configs, color=None):
    """
    Draw 2-D bounding boxes onto a BEV image.

    Args:
        bev_map (np.ndarray): H×W×3 uint8 BEV image (modified in-place).
        detections (list): List of [id, x, y, z, h, w, l, yaw] detections.
        configs (edict): BEV geometry config.
        color (list or None): [B, G, R] override; uses configs.obj_colors if None.
    """
    for row in detections:
        _id, _x, _y, _z, _h, _w, _l, _yaw = row

        # Convert metric coordinates to BEV pixel coordinates.
        x = (_y - configs.lim_y[0]) / (configs.lim_y[1] - configs.lim_y[0]) * configs.bev_width
        y = (_x - configs.lim_x[0]) / (configs.lim_x[1] - configs.lim_x[0]) * configs.bev_height
        w = _w / (configs.lim_y[1] - configs.lim_y[0]) * configs.bev_width
        l = _l / (configs.lim_x[1] - configs.lim_x[0]) * configs.bev_height
        yaw = -_yaw

        draw_color = color if color else configs.obj_colors[int(_id) % len(configs.obj_colors)]

        cos_yaw, sin_yaw = np.cos(yaw), np.sin(yaw)
        bev_corners = np.zeros((4, 2), dtype=np.float32)
        bev_corners[0] = [x - w/2*cos_yaw - l/2*sin_yaw, y - w/2*sin_yaw + l/2*cos_yaw]
        bev_corners[1] = [x - w/2*cos_yaw + l/2*sin_yaw, y - w/2*sin_yaw - l/2*cos_yaw]
        bev_corners[2] = [x + w/2*cos_yaw + l/2*sin_yaw, y + w/2*sin_yaw - l/2*cos_yaw]
        bev_corners[3] = [x + w/2*cos_yaw - l/2*sin_yaw, y + w/2*sin_yaw + l/2*cos_yaw]

        corners_int = bev_corners.reshape(-1, 1, 2).astype(int)
        cv2.polylines(bev_map, [corners_int], True, draw_color, 2)

        # Mark the front edge in yellow for orientation reference.
        corners_int_flat = bev_corners.reshape(-1, 2).astype(int)
        cv2.line(
            bev_map,
            tuple(corners_int_flat[0]),
            tuple(corners_int_flat[3]),
            (255, 255, 0), 2,
        )


# ── Camera helpers ────────────────────────────────────────────────────────────

def extract_front_camera_image(frame):
    """
    Return the front camera RGB image from a Waymo frame.

    Args:
        frame: Waymo Frame proto.

    Returns:
        image (np.ndarray): H×W×3 uint8 RGB image.
    """
    camera_name = dataset_pb2.CameraName.FRONT
    camera = waymo_utils.get(frame.images, camera_name)
    image  = waymo_utils.decode_image(camera)
    image  = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    return image


def show_bev(bev_maps, configs):
    """
    Display a BEV tensor in an OpenCV window.

    Args:
        bev_maps (torch.Tensor): (1, 3, H, W) BEV tensor.
        configs (edict): Detection config.
    """
    bev_map = (bev_maps.squeeze().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    bev_map = cv2.resize(bev_map, (configs.bev_width, configs.bev_height))
    bev_map = cv2.rotate(bev_map, cv2.ROTATE_180)
    cv2.imshow("BEV map", bev_map)


def show_objects_labels_in_bev(detections, object_labels, bev_maps, configs):
    """
    Overlay detections (red) and labels (green) onto the BEV image.

    Args:
        detections (list): Model detections.
        object_labels (list): Ground-truth label protos.
        bev_maps (torch.Tensor): (1, 3, H, W) BEV tensor.
        configs (edict): Detection config.
    """
    bev_map = (bev_maps.squeeze().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    bev_map = cv2.resize(bev_map, (configs.bev_width, configs.bev_height))
    label_dets = convert_labels_into_objects(object_labels, configs)
    project_detections_into_bev(bev_map, label_dets, configs, [0, 255, 0])
    project_detections_into_bev(bev_map, detections,  configs, [0, 0, 255])
    bev_map = cv2.rotate(bev_map, cv2.ROTATE_180)
    cv2.imshow("labels (green) vs. detected objects (red)", bev_map)


def show_objects_in_bev_labels_in_camera(
    detections, bev_maps, image, object_labels, labels_valid, camera_calibration, configs
):
    """
    Display detections in BEV (bottom) and ground-truth labels in camera image (top).

    Args:
        detections (list): Model detections.
        bev_maps (torch.Tensor): BEV tensor.
        image (np.ndarray): Front-camera RGB image.
        object_labels (list): Waymo label protos.
        labels_valid (np.ndarray): Validity flags.
        camera_calibration: Waymo camera calibration proto.
        configs (edict): Detection config.
    """
    bev_map = (bev_maps.squeeze().permute(1, 2, 0).numpy() * 255).astype(np.uint8)
    bev_map = cv2.resize(bev_map, (configs.bev_width, configs.bev_height))
    project_detections_into_bev(bev_map, detections, configs)
    bev_map = cv2.rotate(bev_map, cv2.ROTATE_180)

    img_rgb = project_labels_into_camera(camera_calibration, image, object_labels, labels_valid)

    img_h, img_w = img_rgb.shape[:2]
    ratio  = configs.output_width / img_w
    out_h  = int(ratio * img_h)
    bev_h  = int(configs.output_width / configs.bev_width * configs.bev_height)

    ret_img = cv2.resize(img_rgb, (configs.output_width, out_h))
    ret_bev = cv2.resize(bev_map, (configs.output_width, bev_h))

    out_img = np.zeros((out_h + bev_h, configs.output_width, 3), dtype=np.uint8)
    out_img[:out_h, ...]  = ret_img
    out_img[out_h:, ...]  = ret_bev

    cv2.imshow("labels vs. detected objects", out_img)


def project_labels_into_camera(camera_calibration, image, labels, labels_valid, img_resize_factor=1.0):
    """
    Draw 3-D bounding boxes projected onto the camera image.

    Args:
        camera_calibration: Waymo camera calibration proto.
        image (np.ndarray): Camera image to draw onto.
        labels (list): Ground-truth label protos.
        labels_valid (np.ndarray): Validity flags.
        img_resize_factor (float): Resize the output image.

    Returns:
        np.ndarray: Image with projected labels drawn.
    """
    vehicle_to_image = waymo_utils.get_image_transform(camera_calibration)

    for label, vis in zip(labels, labels_valid):
        colour = (0, 255, 0) if vis else (255, 0, 0)
        if label.type == label_pb2.Label.Type.TYPE_VEHICLE:
            waymo_utils.draw_3d_box(image, vehicle_to_image, label, colour=colour)

    if img_resize_factor < 1.0:
        w = int(image.shape[1] * img_resize_factor)
        h = int(image.shape[0] * img_resize_factor)
        return cv2.resize(image, (w, h), interpolation=cv2.INTER_AREA)

    return image
