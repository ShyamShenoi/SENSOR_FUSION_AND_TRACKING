"""
Main driver script — Loop over all frames in a Waymo Open Dataset sequence,
perform 3-D object detection and multi-object tracking, then visualise results.

Workflow
--------
For each frame the script:
  1. Loads / computes the LiDAR point cloud.
  2. Converts the point cloud to a Bird's-Eye View (BEV) image.
  3. Runs the deep-learning detector (darknet or fpn_resnet) on the BEV.
  4. Validates ground-truth labels against the point cloud.
  5. Evaluates detection performance (IoU, precision, recall).
  6. Runs the EKF predict-associate-update loop.
  7. Visualises whatever is requested in exec_visualization.

Selective execution
-------------------
Set the exec_detection, exec_tracking, and exec_visualization lists to
control which steps are executed live vs. loaded from cached result files.
An empty list means "load everything from file" — useful when you have
pre-computed results and only want to tune downstream stages.

Dataset
-------
Download the three Waymo training sequences listed below from
  https://waymo.com/open/  (registration required)
and place the .tfrecord files in the dataset/ folder.
"""

import os
import sys
import numpy as np
import copy
import math
import cv2
import matplotlib.pyplot as plt

sys.path.append(os.getcwd())

# ── Waymo reader ──────────────────────────────────────────────────────────────
from tools.waymo_reader.simple_waymo_open_dataset_reader import utils as waymo_utils
from tools.waymo_reader.simple_waymo_open_dataset_reader import (
    WaymoDataFileReader,
    dataset_pb2,
    label_pb2,
)

# ── Detection modules ─────────────────────────────────────────────────────────
import fusion.objdet_pcl    as pcl
import fusion.objdet_detect as det
import fusion.objdet_eval   as eval_mod

import utils.objdet_tools as tools
from utils.helpers import save_object_to_file, load_object_from_file, make_exec_list

# ── Tracking modules ──────────────────────────────────────────────────────────
from fusion.filter          import Filter
from fusion.trackmanagement import Trackmanagement
from fusion.association     import Association
from fusion.measurements    import Sensor, Measurement
from utils.evaluation       import plot_tracks, plot_rmse, make_movie
import utils.params as params


# ─────────────────────────────────────────────────────────────────────────────
# CONFIGURATION — edit these variables to switch between sequences and tasks
# ─────────────────────────────────────────────────────────────────────────────

## Waymo sequence selection (place .tfrecord files in dataset/)
data_filename = "training_segment-1005081002024129653_5313_150_5333_150_with_camera_labels.tfrecord"  # Seq 1
# data_filename = "training_segment-10072231702153043603_5725_000_5745_000_with_camera_labels.tfrecord"  # Seq 2
# data_filename = "training_segment-10963653239323173269_1924_000_1944_000_with_camera_labels.tfrecord"  # Seq 3

## Process only the frames in this range (inclusive).  Use [0, 200] for all frames.
show_only_frames = [0, 200]

## Select which tasks to execute live (others are loaded from cached files).
## Detection tasks:
exec_detection = [
    "bev_from_pcl",
    "detect_objects",
    "validate_object_labels",
    "measure_detection_performance",
]
## Tracking tasks:
exec_tracking = []  # add "perform_tracking" to run the EKF tracker
## Visualisation tasks:
exec_visualization = []  # options: "show_range_image", "show_bev", "show_pcl",
                         #          "show_labels_in_image", "show_objects_and_labels_in_bev",
                         #          "show_objects_in_bev_labels_in_camera",
                         #          "show_tracks", "show_detection_performance",
                         #          "make_tracking_movie"

## Pause between frames: 0 = wait for key press; >0 = auto-advance in ms.
vis_pause_time = 0

## Uncomment to restrict lateral detection range for the final project:
# configs_det.lim_y = [-25, 25]


# ─────────────────────────────────────────────────────────────────────────────
# INITIALISATION
# ─────────────────────────────────────────────────────────────────────────────

data_fullpath    = os.path.join(os.path.dirname(os.path.realpath(__file__)), "dataset", data_filename)
results_fullpath = os.path.join(os.path.dirname(os.path.realpath(__file__)), "results")

datafile      = WaymoDataFileReader(data_fullpath)
datafile_iter = iter(datafile)

## Object detection configuration and model.
configs_det = det.load_configs(model_name="fpn_resnet")   # or "darknet"
model_det   = det.create_model(configs_det)

configs_det.use_labels_as_objects = False   # True → use GT labels as detections (debug mode)

## Kalman filter, association, and track manager.
KF          = Filter()
association = Association()
manager     = Trackmanagement()
lidar       = None
camera      = None

np.random.seed(10)   # reproducible noise for camera measurements

## Build the merged execution list (adds implied prerequisites).
exec_list = make_exec_list(exec_detection, exec_tracking, exec_visualization)

if "show_tracks" in exec_list:
    fig, (ax2, ax) = plt.subplots(1, 2)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN LOOP
# ─────────────────────────────────────────────────────────────────────────────

cnt_frame         = 0
all_labels        = []
det_performance_all = []
np.random.seed(0)

while True:
    try:
        frame = next(datafile_iter)

        # Skip frames before the start of the selected range.
        if cnt_frame < show_only_frames[0]:
            cnt_frame += 1
            continue
        # Stop after the end of the selected range.
        elif cnt_frame > show_only_frames[1]:
            print("Reached end of selected frames.")
            break

        print("------------------------------")
        print(f"Processing frame #{cnt_frame}")

        # ── Calibration ───────────────────────────────────────────────────────
        lidar_name         = dataset_pb2.LaserName.TOP
        camera_name        = dataset_pb2.CameraName.FRONT
        lidar_calibration  = waymo_utils.get(frame.context.laser_calibrations, lidar_name)
        camera_calibration = waymo_utils.get(frame.context.camera_calibrations, camera_name)

        if "load_image" in exec_list:
            image = tools.extract_front_camera_image(frame)

        # ── Point cloud ───────────────────────────────────────────────────────
        if "pcl_from_rangeimage" in exec_list:
            print("Computing point cloud from LiDAR range image …")
            lidar_pcl = tools.pcl_from_range_image(frame, lidar_name)
        else:
            print("Loading LiDAR point cloud from result file …")
            lidar_pcl = load_object_from_file(results_fullpath, data_filename, "lidar_pcl", cnt_frame)

        # ── BEV ───────────────────────────────────────────────────────────────
        if "bev_from_pcl" in exec_list:
            print("Computing BEV from point cloud …")
            lidar_bev = pcl.bev_from_pcl(lidar_pcl, configs_det)
        else:
            print("Loading BEV from result file …")
            lidar_bev = load_object_from_file(results_fullpath, data_filename, "lidar_bev", cnt_frame)

        # ── Detection ─────────────────────────────────────────────────────────
        if configs_det.use_labels_as_objects:
            print("Using ground-truth labels as detections …")
            detections = tools.convert_labels_into_objects(frame.laser_labels, configs_det)
        else:
            if "detect_objects" in exec_list:
                print("Detecting objects …")
                detections = det.detect_objects(lidar_bev, model_det, configs_det)
            else:
                print("Loading detections from result file …")
                if "perform_tracking" in exec_list:
                    detections = load_object_from_file(results_fullpath, data_filename, "detections", cnt_frame)
                else:
                    detections = load_object_from_file(
                        results_fullpath, data_filename,
                        f"detections_{configs_det.arch}_{configs_det.conf_thresh}", cnt_frame,
                    )

        # ── Label validation ──────────────────────────────────────────────────
        if "validate_object_labels" in exec_list:
            print("Validating object labels …")
            valid_label_flags = tools.validate_object_labels(
                frame.laser_labels, lidar_pcl, configs_det,
                0 if configs_det.use_labels_as_objects else 10,
            )
        else:
            print("Loading label validation from result file …")
            valid_label_flags = load_object_from_file(
                results_fullpath, data_filename, "valid_labels", cnt_frame
            )

        # ── Detection evaluation ──────────────────────────────────────────────
        if "measure_detection_performance" in exec_list:
            print("Measuring detection performance …")
            det_performance = eval_mod.measure_detection_performance(
                detections, frame.laser_labels, valid_label_flags, configs_det.min_iou
            )
        else:
            print("Loading detection performance from result file …")
            if "perform_tracking" in exec_list:
                det_performance = load_object_from_file(
                    results_fullpath, data_filename, "det_performance", cnt_frame
                )
            else:
                det_performance = load_object_from_file(
                    results_fullpath, data_filename,
                    f"det_performance_{configs_det.arch}_{configs_det.conf_thresh}", cnt_frame,
                )

        det_performance_all.append(det_performance)

        # ── Visualisation (detection) ─────────────────────────────────────────
        if "show_range_image" in exec_list:
            img_range = pcl.show_range_image(frame, lidar_name).astype(np.uint8)
            cv2.imshow("range_image", img_range)
            cv2.waitKey(vis_pause_time)

        if "show_pcl" in exec_list:
            pcl.show_pcl(lidar_pcl)

        if "show_bev" in exec_list:
            tools.show_bev(lidar_bev, configs_det)
            cv2.waitKey(vis_pause_time)

        if "show_labels_in_image" in exec_list:
            img_labels = tools.project_labels_into_camera(
                camera_calibration, image, frame.laser_labels, valid_label_flags, 0.5
            )
            cv2.imshow("img_labels", img_labels)
            cv2.waitKey(vis_pause_time)

        if "show_objects_and_labels_in_bev" in exec_list:
            tools.show_objects_labels_in_bev(detections, frame.laser_labels, lidar_bev, configs_det)
            cv2.waitKey(vis_pause_time)

        if "show_objects_in_bev_labels_in_camera" in exec_list:
            tools.show_objects_in_bev_labels_in_camera(
                detections, lidar_bev, image, frame.laser_labels,
                valid_label_flags, camera_calibration, configs_det,
            )
            cv2.waitKey(vis_pause_time)

        # ── Tracking ──────────────────────────────────────────────────────────
        if "perform_tracking" in exec_list:

            # Initialise sensor objects on the first tracking frame.
            if lidar is None:
                lidar  = Sensor("lidar",  lidar_calibration)
            if camera is None:
                camera = Sensor("camera", camera_calibration)

            # Generate LiDAR measurements from detections.
            meas_list_lidar = []
            for detection in detections:
                if (configs_det.lim_x[0] < detection[1] < configs_det.lim_x[1]
                        and configs_det.lim_y[0] < detection[2] < configs_det.lim_y[1]):
                    meas_list_lidar = lidar.generate_measurement(
                        cnt_frame, detection[1:], meas_list_lidar
                    )

            # Generate camera measurements from GT labels (with added noise).
            meas_list_cam = []
            for label in frame.camera_labels[0].labels:
                if label.type == label_pb2.Label.Type.TYPE_VEHICLE:
                    box = label.box
                    z = [
                        box.center_x + np.random.normal(0, params.sigma_cam_i),
                        box.center_y + np.random.normal(0, params.sigma_cam_j),
                        box.width,
                        box.length,
                    ]
                    meas_list_cam = camera.generate_measurement(cnt_frame, z, meas_list_cam)

            # EKF predict step for all live tracks.
            for track in manager.track_list:
                print("Predicting track", track.id)
                KF.predict(track)
                track.set_t((cnt_frame - 1) * params.dt)

            # Associate and update with LiDAR measurements.
            association.associate_and_update(manager, meas_list_lidar, KF)

            # Associate and update with camera measurements.
            association.associate_and_update(manager, meas_list_cam, KF)

            # Snapshot for RMSE evaluation.
            result_dict = {track.id: track for track in manager.track_list}
            manager.result_list.append(copy.deepcopy(result_dict))
            all_labels.append([frame.laser_labels, valid_label_flags])

            # Visualise tracks.
            if "show_tracks" in exec_list:
                fig, ax, ax2 = plot_tracks(
                    fig, ax, ax2, manager.track_list, meas_list_lidar,
                    frame.laser_labels, valid_label_flags, image, camera, configs_det,
                )
                if "make_tracking_movie" in exec_list:
                    fname = os.path.join(results_fullpath, f"tracking{cnt_frame:03d}.png")
                    print(f"Saving frame {fname}")
                    fig.savefig(fname)

        cnt_frame += 1

    except StopIteration:
        print("StopIteration — end of dataset reached.\n")
        break


# ─────────────────────────────────────────────────────────────────────────────
# POST-PROCESSING
# ─────────────────────────────────────────────────────────────────────────────

if "show_detection_performance" in exec_list:
    eval_mod.compute_performance_stats(det_performance_all, configs_det)

if "show_tracks" in exec_list:
    plot_rmse(manager, all_labels, configs_det)

if "make_tracking_movie" in exec_list:
    make_movie(results_fullpath)
