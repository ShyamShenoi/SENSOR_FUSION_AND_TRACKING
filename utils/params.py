"""
Parameter file for the Sensor Fusion and Tracking project.

All tunable constants live here so they can be found and changed in one place.
No magic numbers should appear in the fusion or utils modules — always import
from this file instead.
"""

# ── State-space ────────────────────────────────────────────────────────────────
# The EKF state vector is [x, y, z, vx, vy, vz] — 6 degrees of freedom.
dim_state = 6

# ── Kalman Filter ──────────────────────────────────────────────────────────────
dt = 0.1        # Time step between successive Waymo frames (seconds)
q  = 3          # Process noise intensity; higher → trust measurements more

# ── Track Management ───────────────────────────────────────────────────────────
# A track's *score* is the fraction of recent frames in which it was matched to
# a measurement.  It lives in [0, 1].
confirmed_threshold = 0.8   # Score above which a track is promoted to 'confirmed'
delete_threshold    = 0.6   # Score below which a confirmed track is deleted
window              = 6     # Sliding window (frames) used to compute the score

# Maximum tolerable position uncertainty before a track is deleted.
max_P = 3 ** 2              # Delete if P[0,0] or P[1,1] exceed this value (m²)

# Initial diagonal entries of P for the *velocity* states (large → high
# initial uncertainty because we do not observe velocity directly).
sigma_p44 = 50   # vx variance at track birth
sigma_p55 = 50   # vy variance at track birth
sigma_p66 = 5    # vz variance at track birth (vehicles mostly move on a plane)

# Exponential sliding-average weight for dimension/orientation updates.
weight_dim = 0.1

# ── Data Association ───────────────────────────────────────────────────────────
# Gate size as a chi-squared CDF probability.  0.995 means 99.5 % of true
# detections fall inside the gate; only 0.5 % are incorrectly rejected.
gating_threshold = 0.995

# ── Measurement Noise ─────────────────────────────────────────────────────────
# LiDAR measurement standard deviations in the vehicle coordinate frame (metres).
sigma_lidar_x = 0.1
sigma_lidar_y = 0.1
sigma_lidar_z = 0.1

# Camera measurement standard deviations in image-pixel coordinates.
sigma_cam_i = 5   # horizontal pixel uncertainty
sigma_cam_j = 5   # vertical pixel uncertainty
