"""
Helper utilities for loop_over_dataset.py.

Provides serialisation helpers (pickle-based) and a convenience function
for building the execution list that drives selective processing.
"""

import os
import pickle


def save_object_to_file(object, file_path, base_filename, object_name, frame_id=1):
    """
    Serialise *object* to a uniquely named pickle file so intermediate results
    can be cached and reloaded without re-running expensive computation.

    Args:
        object: Any picklable Python object.
        file_path (str): Directory in which to write the file.
        base_filename (str): Name of the source .tfrecord (used in the filename).
        object_name (str): Short label for the stored object (e.g. 'lidar_bev').
        frame_id (int): Frame index, embedded in the filename for uniqueness.
    """
    object_filename = os.path.join(
        file_path,
        os.path.splitext(base_filename)[0]
        + "__frame-" + str(frame_id)
        + "__" + object_name + ".pkl",
    )
    with open(object_filename, "wb") as f:
        pickle.dump(object, f)


def load_object_from_file(file_path, base_filename, object_name, frame_id=1):
    """
    Deserialise an object that was previously saved by *save_object_to_file*.

    Args:
        file_path (str): Directory containing the pickle file.
        base_filename (str): Name of the source .tfrecord.
        object_name (str): Short label for the stored object.
        frame_id (int): Frame index.

    Returns:
        The deserialised Python object.
    """
    object_filename = os.path.join(
        file_path,
        os.path.splitext(base_filename)[0]
        + "__frame-" + str(frame_id)
        + "__" + object_name + ".pkl",
    )
    with open(object_filename, "rb") as f:
        return pickle.load(f)


def make_exec_list(exec_detection, exec_tracking, exec_visualization):
    """
    Merge the three task lists and add any implied prerequisite tasks.

    For example: if 'bev_from_pcl' is requested, the raw point-cloud must
    be computed first ('pcl_from_rangeimage'), so that task is added
    automatically.

    Args:
        exec_detection (list[str]): Detection tasks to run.
        exec_tracking (list[str]): Tracking tasks to run.
        exec_visualization (list[str]): Visualisation tasks to run.

    Returns:
        exec_list (list[str]): Combined and dependency-expanded task list.
    """
    exec_list = exec_detection + exec_tracking + exec_visualization

    # Point-cloud is needed for BEV conversion and label validation.
    if any(i in exec_list for i in ("validate_object_labels", "bev_from_pcl")):
        exec_list.append("pcl_from_rangeimage")

    # Front-camera image is needed by several visualisation tasks.
    if any(
        i in exec_list
        for i in ("show_tracks", "show_labels_in_image", "show_objects_in_bev_labels_in_camera")
    ):
        exec_list.append("load_image")

    # A movie can only be assembled if we already have per-frame track plots.
    if "make_tracking_movie" in exec_list:
        exec_list.append("show_tracks")

    return exec_list
