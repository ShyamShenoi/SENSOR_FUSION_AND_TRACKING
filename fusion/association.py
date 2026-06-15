"""
Nearest-Neighbour Data Association with Mahalanobis distance gating.

The association problem: given N tracks and M measurements, decide which
measurement (if any) belongs to which track.

Algorithm (Single Nearest Neighbour):
  1. Build an N×M matrix where entry [i, j] = Mahalanobis distance(track_i, meas_j)
     if meas_j passes the chi-squared gate, else ∞.
  2. Repeatedly extract the global minimum from the matrix:
       - If minimum is ∞, stop (all remaining pairs are too far apart).
       - Otherwise assign the corresponding (track, measurement) pair,
         delete the row and column, and continue.
  3. All tracks/measurements without a partner remain 'unassigned'.

Mahalanobis distance accounts for the shape of the covariance ellipsoid,
unlike plain Euclidean distance.  The chi-squared gate rejects measurements
that are statistically too far from the predicted position.
"""

import math
import numpy as np
from scipy.stats.distributions import chi2

import os
import sys

PACKAGE_PARENT = ".."
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

import utils.params as params


class Association:
    """
    Single nearest-neighbour data associator with chi-squared gating.

    The association matrix is rebuilt from scratch every frame because both
    the track set and the measurement set change.

    Attributes:
        association_matrix (np.matrix): N×M distance matrix (∞ for gated pairs).
        unassigned_tracks  (list[int]): Track indices that found no partner.
        unassigned_meas    (list[int]): Measurement indices that found no partner.
    """

    def __init__(self):
        self.association_matrix = np.matrix([])
        self.unassigned_tracks  = []
        self.unassigned_meas    = []

    # ── Build association matrix ──────────────────────────────────────────────

    def associate(self, track_list, meas_list, KF):
        """
        Populate the association matrix for the current frame.

        Entry [i, j] is the Mahalanobis distance between track i and
        measurement j if the measurement passes the gate, or ∞ otherwise.
        After this call, unassigned_tracks and unassigned_meas are set to
        the full indices (all tracks/measurements start as unassigned).

        Args:
            track_list (list[Track]): All active tracks.
            meas_list  (list[Measurement]): All measurements this frame.
            KF (Filter): Kalman filter used to compute residual covariance S.
        """
        # Reset state for this frame.
        self.association_matrix = np.matrix([])
        self.unassigned_tracks  = []
        self.unassigned_meas    = []

        # Mark all tracks and measurements as unassigned initially.
        if len(meas_list) > 0:
            self.unassigned_meas   = list(range(len(meas_list)))
        if len(track_list) > 0:
            self.unassigned_tracks = list(range(len(track_list)))

        # Only build the matrix if there is at least one track AND one measurement.
        if len(meas_list) == 0 or len(track_list) == 0:
            return

        # Build the N×M distance matrix row by row (one row per track).
        rows = []
        for track in track_list:
            row = []
            for meas in meas_list:
                dist = self.MHD(track, meas, KF)
                # Replace out-of-gate distances with ∞ to prevent false matches.
                if not self.gating(dist, meas.sensor):
                    dist = np.inf
                row.append(dist)
            rows.append(row)

        self.association_matrix = np.matrix(rows)

    # ── Extract the best match ─────────────────────────────────────────────────

    def get_closest_track_and_meas(self):
        """
        Find the globally closest (track, measurement) pair in the matrix.

        Removes the corresponding row and column from the matrix and the
        indices from the unassigned lists so the same pairing cannot be
        selected again.

        Returns:
            update_track (int or np.nan): Global track index, or nan if no
                                          valid pair exists.
            update_meas  (int or np.nan): Global measurement index, or nan.
        """
        # If the best available distance is ∞, no valid pair remains.
        if np.min(self.association_matrix) == np.inf:
            return np.nan, np.nan

        # np.unravel_index returns (row_idx, col_idx) of the minimum element.
        ind_track, ind_meas = np.unravel_index(
            self.association_matrix.argmin(), self.association_matrix.shape
        )

        # Convert local matrix indices to global track/measurement indices.
        update_track = self.unassigned_tracks[ind_track]
        update_meas  = self.unassigned_meas[ind_meas]

        # Remove this pair from the unassigned lists.
        self.unassigned_tracks.remove(update_track)
        self.unassigned_meas.remove(update_meas)

        # Delete the corresponding row and column so this pair is not re-selected.
        self.association_matrix = np.delete(self.association_matrix, ind_track, axis=0)
        self.association_matrix = np.delete(self.association_matrix, ind_meas,  axis=1)

        return update_track, update_meas

    # ── Gating ────────────────────────────────────────────────────────────────

    def gating(self, MHD, sensor):
        """
        Accept a measurement if its Mahalanobis distance is below the
        chi-squared threshold at the configured probability level.

        The chi-squared distribution with (dim_meas - 1) degrees of freedom
        gives the expected distribution of the squared Mahalanobis distance
        for a correct measurement.

        Args:
            MHD    (float): Mahalanobis distance between track and measurement.
            sensor (Sensor): The sensor that produced the measurement.

        Returns:
            bool: True if the measurement passes the gate.
        """
        df = sensor.dim_meas - 1   # degrees of freedom
        threshold = chi2.ppf(params.gating_threshold, df=df)
        return MHD < threshold

    # ── Mahalanobis distance ──────────────────────────────────────────────────

    def MHD(self, track, meas, KF):
        """
        Compute the Mahalanobis distance between a track prediction and a
        measurement.

        MHD = sqrt( γ^T * S^{-1} * γ )

        where γ is the innovation (residual) and S is the innovation
        covariance computed by the Kalman filter.

        Args:
            track (Track): Track whose predicted state is used.
            meas  (Measurement): Candidate measurement.
            KF    (Filter): Kalman filter used to compute γ and S.

        Returns:
            float: Scalar Mahalanobis distance.
        """
        gamma = KF.gamma(track, meas)                      # residual vector
        H     = meas.sensor.get_H(track.x)                 # Jacobian
        S     = KF.S(track, meas, H)                       # innovation covariance

        # Quadratic form: γ^T * S^{-1} * γ gives the squared MHD.
        return float(np.sqrt(gamma.T * S.I * gamma))

    # ── Main entry point called by the loop ──────────────────────────────────

    def associate_and_update(self, manager, meas_list, KF):
        """
        Associate all measurements to tracks, then run EKF updates.

        After association the unassigned lists are passed to Trackmanagement
        so that dead tracks can be pruned and new ones initialised.

        Args:
            manager  (Trackmanagement): Manages the track list.
            meas_list (list[Measurement]): Measurements for this frame.
            KF (Filter): Kalman filter for prediction/update.
        """
        self.associate(manager.track_list, meas_list, KF)

        # Greedily pull the best (track, measurement) pairs.
        while (
            self.association_matrix.shape[0] > 0
            and self.association_matrix.shape[1] > 0
        ):
            ind_track, ind_meas = self.get_closest_track_and_meas()

            if np.isnan(ind_track):
                print("---no more associations---")
                break

            track = manager.track_list[ind_track]

            # Skip updates for tracks that are outside the sensor's FOV —
            # the sensor cannot confirm them.
            if not meas_list[0].sensor.in_fov(track.x):
                continue

            print(
                "update track", track.id,
                "with", meas_list[ind_meas].sensor.name,
                "measurement", ind_meas,
            )
            KF.update(track, meas_list[ind_meas])

            # Reward the track for being matched.
            manager.handle_updated_track(track)
            manager.track_list[ind_track] = track

        # Handle everything that was not matched.
        manager.manage_tracks(self.unassigned_tracks, self.unassigned_meas, meas_list)

        for track in manager.track_list:
            print("track", track.id, "score =", track.score)
