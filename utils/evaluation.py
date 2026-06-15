"""
Track visualisation and RMSE evaluation utilities.

Functions
---------
plot_tracks()  — Draw the current track set in a top-view BEV plot and in
                 a projected camera image.  Called every frame when
                 'show_tracks' is in exec_list.

plot_rmse()    — After all frames have been processed, compute and plot the
                 per-track Root Mean Square Error against the nearest valid
                 ground-truth label at each time step.

make_movie()   — Stitch the per-frame tracking PNG files into a video.
"""

import numpy as np
import matplotlib
matplotlib.use("Agg")   # safe for headless environments
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.path import Path
from matplotlib.transforms import Affine2D
import matplotlib.ticker as ticker
import os
import cv2

import sys

PACKAGE_PARENT = ".."
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

from tools.waymo_reader.simple_waymo_open_dataset_reader import label_pb2


# ── Per-frame track plot ───────────────────────────────────────────────────────

def plot_tracks(fig, ax, ax2, track_list, meas_list, lidar_labels, lidar_labels_valid,
                image, camera, configs_det, state=None):
    """
    Update the two-panel figure with current tracks, measurements and labels.

    Left panel  (ax)  : Top-view BEV with track boxes and measurement points.
    Right panel (ax2) : Front-camera image with projected 3-D track boxes.

    Args:
        fig, ax, ax2: Existing matplotlib figure and axes.
        track_list (list[Track]): All active tracks.
        meas_list (list[Measurement]): LiDAR measurements this frame.
        lidar_labels (list): Waymo ground-truth label protos.
        lidar_labels_valid (np.ndarray): Validity flags for each label.
        image (np.ndarray): Front-camera RGB image.
        camera (Sensor): Camera sensor object (for projection).
        configs_det (edict): Detection config (for axis limits).
        state (str or None): If set, only display tracks in this state.

    Returns:
        fig, ax, ax2: Updated figure and axes.
    """
    ax.cla()
    ax2.cla()
    ax2.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))

    for track in track_list:
        if state is not None and track.state != state:
            continue

        # Colour encodes the track lifecycle state.
        col = {"confirmed": "green", "tentative": "orange"}.get(track.state, "red")

        w, h, l = track.width, track.height, track.length
        x, y, z = float(track.x[0]), float(track.x[1]), float(track.x[2])
        yaw = track.yaw

        # ── BEV rectangle ────────────────────────────────────────────────────
        point_of_rotation = np.array([w / 2, l / 2])
        rec = plt.Rectangle(
            -point_of_rotation, width=w, height=l,
            color=col, alpha=0.2,
            transform=Affine2D().rotate_around(*(0, 0), -yaw)
                      + Affine2D().translate(-y, x) + ax.transData,
        )
        ax.add_patch(rec)
        ax.text(float(-track.x[1]), float(track.x[0]) + 1, str(track.id))
        ax.scatter(-y, x, color=col, s=80, marker="x",
                   label=f"{track.state} track")

        # ── Camera projection ─────────────────────────────────────────────────
        pos_veh = np.ones((4, 1))
        pos_veh[0:3] = track.x[0:3]
        pos_sens = camera.veh_to_sens * pos_veh

        px, py, pz = float(pos_sens[0]), float(pos_sens[1]), float(pos_sens[2])

        R = np.matrix([
            [ np.cos(yaw), np.sin(yaw), 0],
            [-np.sin(yaw), np.cos(yaw), 0],
            [0,            0,           1],
        ])

        x_c = [-l/2, l/2,  l/2,  l/2,  l/2, -l/2, -l/2, -l/2]
        y_c = [-w/2, -w/2, -w/2,  w/2,  w/2,  w/2,  w/2, -w/2]
        z_c = [-h/2, -h/2,  h/2,  h/2, -h/2, -h/2,  h/2,  h/2]

        corners_3D = R * np.array([x_c, y_c, z_c])
        corners_3D += np.array([px, py, pz]).reshape((3, 1))

        if np.any(corners_3D[0, :] <= 0):
            continue

        corners_2D = np.zeros((2, 8))
        for k in range(8):
            corners_2D[0, k] = camera.c_i - camera.f_i * corners_3D[1, k] / corners_3D[0, k]
            corners_2D[1, k] = camera.c_j - camera.f_j * corners_3D[2, k] / corners_3D[0, k]

        draw_line_indices = [0, 1, 2, 3, 4, 5, 6, 7, 0, 5, 4, 1, 2, 7, 6, 3]
        paths_2D = np.transpose(corners_2D[:, draw_line_indices])
        codes = [Path.LINETO] * len(paths_2D)
        codes[0] = Path.MOVETO
        path = Path(paths_2D, codes)
        ax2.add_patch(patches.PathPatch(path, fill=False, color=col, linewidth=3))

    # Ground-truth labels.
    for label, valid in zip(lidar_labels, lidar_labels_valid):
        if valid:
            ax.scatter(-label.box.center_y, label.box.center_x,
                       color="gray", s=80, marker="+", label="ground truth")

    # Measurements.
    for meas in meas_list:
        ax.scatter(float(-meas.z[1]), float(meas.z[0]),
                   color="blue", marker=".", label="measurement")

    # Axis formatting.
    ax.set_xlabel("y [m]")
    ax.set_ylabel("x [m]")
    ax.set_aspect("equal")
    ax.set_ylim(configs_det.lim_x[0], configs_det.lim_x[1])
    ax.set_xlim(-configs_det.lim_y[1], -configs_det.lim_y[0])

    ticks_x = ticker.FuncFormatter(
        lambda x, pos: "{:g}".format(-x) if x != 0 else "{:g}".format(x)
    )
    ax.xaxis.set_major_formatter(ticks_x)

    handles, labels = ax.get_legend_handles_labels()
    seen = {}
    uniq_handles, uniq_labels = [], []
    for handle, label in zip(handles, labels):
        if label not in seen:
            seen[label] = True
            uniq_handles.append(handle)
            uniq_labels.append(label)
    ax.legend(uniq_handles, uniq_labels, loc="center left", shadow=True,
              fontsize="x-large", bbox_to_anchor=(0.8, 0.5))

    plt.pause(0.01)

    return fig, ax, ax2


# ── Post-sequence RMSE ─────────────────────────────────────────────────────────

def plot_rmse(manager, all_labels, configs_det):
    """
    Compute and plot per-track RMSE against the nearest valid ground-truth.

    For each confirmed track at each time step we find the closest valid label
    (by 3-D Euclidean distance) and record the error.  The mean RMSE over all
    frames is shown in the legend.

    Args:
        manager (Trackmanagement): Track manager holding the result history.
        all_labels (list): Per-frame [laser_labels, valid_flags] pairs.
        configs_det (edict): Detection config (for detection-area filtering).
    """
    fig, ax = plt.subplots()
    plot_empty = True

    for track_id in range(manager.last_id + 1):
        rmse_vals = []
        times     = []

        for i, result_dict in enumerate(manager.result_list):
            if track_id not in result_dict:
                continue

            track = result_dict[track_id]
            if track.state != "confirmed":
                continue

            label_list = all_labels[i]
            min_error  = np.inf

            for label, valid in zip(label_list[0], label_list[1]):
                if not valid:
                    continue
                # Only consider labels inside the detection area.
                if not (configs_det.lim_x[0] < label.box.center_x < configs_det.lim_x[1]
                        and configs_det.lim_y[0] < label.box.center_y < configs_det.lim_y[1]):
                    continue
                err = (
                    (label.box.center_x - float(track.x[0])) ** 2
                    + (label.box.center_y - float(track.x[1])) ** 2
                    + (label.box.center_z - float(track.x[2])) ** 2
                )
                if err < min_error:
                    min_error = err

            if min_error < np.inf:
                rmse_vals.append(np.sqrt(min_error))
                times.append(track.t)

        if len(rmse_vals) > 0:
            plot_empty = False
            mean_rmse  = np.mean(rmse_vals)
            ax.plot(times, rmse_vals, marker="x",
                    label=f"RMSE track {track_id}\n(mean: {mean_rmse:.2f})")

    ax.set_ylim(0, 1)
    ax.set_xlabel("time [s]")
    ax.set_ylabel("RMSE [m]")

    if plot_empty:
        print("No confirmed tracks found to plot RMSE!")
    else:
        ax.legend(loc="center left", shadow=True, fontsize="x-large",
                  bbox_to_anchor=(0.9, 0.5))
        plt.savefig("tracking_rmse.png", dpi=100, bbox_inches="tight")
        print("RMSE plot saved to tracking_rmse.png")

    plt.close(fig)


# ── Video assembly ─────────────────────────────────────────────────────────────

def make_movie(path):
    """
    Assemble per-frame tracking PNG files into an AVI video at 10 fps.

    Args:
        path (str): Directory containing the PNG frames (tracking000.png etc.).
    """
    images = sorted(img for img in os.listdir(path) if img.endswith(".png"))
    if not images:
        print("No PNG frames found in", path)
        return

    first_frame = cv2.imread(os.path.join(path, images[0]))
    height, width = first_frame.shape[:2]

    video_path = os.path.join(path, "my_tracking_results.avi")
    video = cv2.VideoWriter(video_path, 0, 10, (width, height))

    for img_name in images:
        fpath = os.path.join(path, img_name)
        video.write(cv2.imread(fpath))
        os.remove(fpath)   # clean up individual frames after writing

    cv2.destroyAllWindows()
    video.release()
    print(f"Movie saved to {video_path}")
