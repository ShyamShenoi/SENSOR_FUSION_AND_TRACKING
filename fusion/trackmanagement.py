"""
Track and Track Management classes.

A *Track* represents one detected vehicle over time.  It holds:
  - x : 6-D state estimate (position + velocity in vehicle frame)
  - P : 6×6 estimation error covariance
  - score : a number in [0, 1] reflecting recent observation frequency
  - state : one of 'initialized', 'tentative', 'confirmed'

The *Trackmanagement* class orchestrates the full track lifecycle:
  1. Initialise a new track from an unmatched measurement.
  2. Increase the score of tracks that were matched this frame.
  3. Decrease the score of tracks that were NOT matched (tentative deletion).
  4. Delete tracks whose score or position-covariance exceed thresholds.
"""

import numpy as np

import os
import sys

PACKAGE_PARENT = ".."
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

import utils.params as params


class Track:
    """
    Single object track with state, covariance, ID, score, and dimensions.

    At birth the track is seeded from the first LiDAR measurement.  Position
    uncertainty is taken directly from the LiDAR noise model; velocity is
    completely unknown so it gets a large initial covariance.

    Args:
        meas (Measurement): The unassigned measurement that seeds this track.
        id   (int): Unique integer ID assigned by Trackmanagement.
    """

    def __init__(self, meas, id):
        print("creating track no.", id)

        # ── Rotation matrix from sensor frame to vehicle frame ────────────────
        # Only the top-left 3×3 block is needed — it rotates direction vectors
        # (no translation required for pure rotation).
        M_rot = meas.sensor.sens_to_veh[0:3, 0:3]

        # ── Initialise state vector x ─────────────────────────────────────────
        # Transform the measurement position from sensor → vehicle coordinates
        # by appending a homogeneous '1' and multiplying by sens_to_veh.
        pos_sens = np.ones((4, 1))          # homogeneous sensor-frame position
        pos_sens[0:3] = meas.z[0:3]         # fill in measured x, y, z
        pos_veh = meas.sensor.sens_to_veh * pos_sens  # rotate + translate to vehicle frame

        self.x = np.zeros((params.dim_state, 1))
        self.x[0:3] = pos_veh[0:3]         # position from measurement
        # Velocities start at zero — we have no velocity observation yet.
        self.x[3:6] = 0.0

        # ── Initialise covariance P ───────────────────────────────────────────
        # For position: use the LiDAR measurement noise (small).
        # For velocity: use large values because velocity is unobserved.
        sig_x = params.sigma_lidar_x
        sig_y = params.sigma_lidar_y
        sig_z = params.sigma_lidar_z

        # Rotate position uncertainty into vehicle frame.
        # For LiDAR, sens_to_veh is identity so R is identity — no effect.
        # For generality we transform the diagonal noise covariance through M_rot.
        P_pos_sens = np.matrix([
            [sig_x ** 2, 0,          0         ],
            [0,          sig_y ** 2, 0         ],
            [0,          0,          sig_z ** 2],
        ])
        P_pos_veh = M_rot * P_pos_sens * M_rot.T  # transform to vehicle frame

        self.P = np.matrix(np.zeros((params.dim_state, params.dim_state)))
        self.P[0:3, 0:3] = P_pos_veh                    # position uncertainty
        self.P[3, 3] = params.sigma_p44 ** 2             # vx uncertainty
        self.P[4, 4] = params.sigma_p55 ** 2             # vy uncertainty
        self.P[5, 5] = params.sigma_p66 ** 2             # vz uncertainty

        # ── Track lifecycle ───────────────────────────────────────────────────
        # New tracks start as 'initialized' with a low score; they must
        # accumulate enough evidence before being promoted.
        self.state = "initialized"
        self.score = 1.0 / params.window    # one hit out of 'window' frames

        # ── Other attributes ──────────────────────────────────────────────────
        self.id     = id
        self.width  = meas.width
        self.length = meas.length
        self.height = meas.height
        # Rotate the yaw angle from sensor frame to vehicle frame.
        self.yaw = np.arccos(
            M_rot[0, 0] * np.cos(meas.yaw) + M_rot[0, 1] * np.sin(meas.yaw)
        )
        self.t = meas.t   # timestamp of birth

    # ── Setters ───────────────────────────────────────────────────────────────

    def set_x(self, x):
        """Replace the state vector."""
        self.x = x

    def set_P(self, P):
        """Replace the covariance matrix."""
        self.P = P

    def set_t(self, t):
        """Update the timestamp."""
        self.t = t

    def update_attributes(self, meas):
        """
        Smooth dimension and orientation estimates using an exponential
        sliding average so that single noisy detections do not dominate.

        Only LiDAR measurements carry reliable dimension information.

        Args:
            meas (Measurement): The measurement used for the latest update.
        """
        if meas.sensor.name == "lidar":
            c = params.weight_dim              # sliding-average weight
            self.width  = c * meas.width  + (1 - c) * self.width
            self.length = c * meas.length + (1 - c) * self.length
            self.height = c * meas.height + (1 - c) * self.height
            M_rot = meas.sensor.sens_to_veh
            self.yaw = np.arccos(
                M_rot[0, 0] * np.cos(meas.yaw) + M_rot[0, 1] * np.sin(meas.yaw)
            )


# ──────────────────────────────────────────────────────────────────────────────

class Trackmanagement:
    """
    Manages the full lifecycle of multiple simultaneous tracks.

    The manager is the single entry point called by the main loop each frame:
      - Call manage_tracks() to handle unmatched tracks/measurements.
      - Call handle_updated_track() after each successful Kalman update.

    State machine transitions:
        initialized ──(score ≥ confirmed_threshold)──► confirmed
        confirmed   ──(score < delete_threshold)   ──► deleted
        any state   ──(P too large)                ──► deleted
    """

    def __init__(self):
        self.N           = 0     # current number of live tracks
        self.track_list  = []    # list of Track objects
        self.last_id     = -1    # highest ID assigned so far
        self.result_list = []    # per-frame snapshot for RMSE evaluation

    # ── Per-frame management ──────────────────────────────────────────────────

    def manage_tracks(self, unassigned_tracks, unassigned_meas, meas_list):
        """
        Handle unmatched tracks and unmatched measurements after association.

        For unmatched tracks:
          - Decrease the score if the track is inside the sensor FOV
            (the sensor "should" have seen it but didn't).
          - Delete if score drops too low or position covariance explodes.

        For unmatched measurements:
          - Spawn a new track (LiDAR only; camera initialisation is unreliable
            because it lacks range information).

        Args:
            unassigned_tracks (list[int]): Indices into self.track_list.
            unassigned_meas   (list[int]): Indices into meas_list.
            meas_list (list[Measurement]): Full measurement list for this frame.
        """
        # ── Penalise unmatched tracks ─────────────────────────────────────────
        for i in unassigned_tracks:
            track = self.track_list[i]

            # Only penalise if the sensor could theoretically have seen this track.
            # A track behind the sensor should not lose score just because no
            # measurement was generated.
            if meas_list:
                if meas_list[0].sensor.in_fov(track.x):
                    # One miss: subtract 1/window from the score.
                    track.score -= 1.0 / params.window

        # ── Delete stale or diverging tracks ─────────────────────────────────
        del_list = []
        for track in self.track_list:
            # Delete confirmed tracks whose score has dropped below the threshold.
            if track.state == "confirmed" and track.score < params.delete_threshold:
                del_list.append(track)
            # Delete any track whose position covariance has exploded — the
            # filter has lost confidence in where the object is.
            elif track.P[0, 0] > params.max_P or track.P[1, 1] > params.max_P:
                del_list.append(track)
            # Delete initialized/tentative tracks with low score.
            elif track.state in ("initialized", "tentative") and track.score < 0.1:
                del_list.append(track)

        for track in del_list:
            self.delete_track(track)

        # ── Initialise tracks from unmatched LiDAR measurements ──────────────
        for j in unassigned_meas:
            if meas_list[j].sensor.name == "lidar":
                self.init_track(meas_list[j])

    def handle_updated_track(self, track):
        """
        Reward a track that was successfully matched and updated this frame.

        Increase its score and update its lifecycle state:
          - If score ≥ confirmed_threshold → promote to 'confirmed'.
          - If below threshold but above delete level → stay 'tentative'.

        Args:
            track (Track): The track that was just updated by the EKF.
        """
        # Reward: add one matched frame to the sliding window.
        track.score = min(track.score + 1.0 / params.window, 1.0)

        # Lifecycle transitions based on current score.
        if track.score >= params.confirmed_threshold:
            track.state = "confirmed"
        elif track.score >= 1.0 / params.window:
            # At least one hit — move past 'initialized' if not already.
            if track.state == "initialized":
                track.state = "tentative"

    # ── List helpers ──────────────────────────────────────────────────────────

    def addTrackToList(self, track):
        """Append a track to the live list and update the counter."""
        self.track_list.append(track)
        self.N += 1
        self.last_id = track.id

    def init_track(self, meas):
        """
        Seed a brand-new Track from an unmatched measurement.

        Args:
            meas (Measurement): Unmatched measurement (must be LiDAR).
        """
        track = Track(meas, self.last_id + 1)
        self.addTrackToList(track)

    def delete_track(self, track):
        """
        Remove a track from the live list.

        Args:
            track (Track): Track to remove.
        """
        print("deleting track no.", track.id)
        self.track_list.remove(track)
