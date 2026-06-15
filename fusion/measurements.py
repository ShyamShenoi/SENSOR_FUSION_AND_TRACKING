"""
Sensor and Measurement classes for LiDAR and Camera.

A *Sensor* object knows:
  - Its measurement space dimensionality (dim_meas).
  - Its field-of-view (FOV) as an angular range.
  - How to transform coordinates between vehicle frame and sensor frame.
  - How to compute the measurement expectation h(x) given a state estimate.
  - How to compute the Jacobian H = ∂h/∂x evaluated at x.
  - How to generate a Measurement object from raw data.

A *Measurement* object stores:
  - The raw measurement vector z (in sensor image/space coordinates).
  - The measurement noise covariance R.
  - The timestamp t and the sensor that produced it.
  - Geometric attributes (height, width, length, yaw) where available.
"""

import math
import numpy as np

import os
import sys

PACKAGE_PARENT = ".."
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

import utils.params as params


class Sensor:
    """
    Sensor model for LiDAR or camera.

    LiDAR detections are already expressed in the vehicle coordinate frame, so
    sens_to_veh is the identity and get_hx() is a simple linear projection.

    Camera measurements are pixel coordinates obtained by projecting the 3-D
    position through the perspective camera model:
        u = c_i - f_i * (Y_c / X_c)
        v = c_j - f_j * (Z_c / X_c)
    where (X_c, Y_c, Z_c) is the position in camera frame.

    Args:
        name  (str): 'lidar' or 'camera'.
        calib: Waymo calibration proto containing intrinsics and extrinsics.
    """

    def __init__(self, name, calib):
        self.name = name

        if name == "lidar":
            self.dim_meas = 3   # LiDAR measures x, y, z in vehicle frame
            # LiDAR detections are already in vehicle frame → identity transform.
            self.sens_to_veh = np.matrix(np.identity(4))
            # Horizontal FOV: ±90° covers the full front hemisphere.
            self.fov = [-np.pi / 2, np.pi / 2]

        elif name == "camera":
            self.dim_meas = 2   # Camera measures pixel coordinates (u, v)
            # Extrinsic: 4×4 rigid-body transform from camera to vehicle frame.
            self.sens_to_veh = np.matrix(calib.extrinsic.transform).reshape(4, 4)
            # Intrinsic parameters.
            self.f_i = calib.intrinsic[0]   # focal length (pixels), x-direction
            self.f_j = calib.intrinsic[1]   # focal length (pixels), y-direction
            self.c_i = calib.intrinsic[2]   # principal point (pixels), x
            self.c_j = calib.intrinsic[3]   # principal point (pixels), y
            # Front camera horizontal FOV (radians). A slightly conservative
            # boundary avoids projections at the distorted image edges.
            self.fov = [-0.35, 0.35]

        # Pre-compute the inverse transform (vehicle → sensor) once at creation.
        self.veh_to_sens = np.linalg.inv(self.sens_to_veh)

    # ── FOV check ─────────────────────────────────────────────────────────────

    def in_fov(self, x):
        """
        Determine whether a 3-D state estimate lies inside the sensor's FOV.

        The FOV is specified as a range of azimuth angles measured in the
        sensor frame.  We transform the position to sensor frame and compute
        the azimuth with atan2.

        Args:
            x (np.matrix): 6×1 or 3×1 state vector (only position is used).

        Returns:
            bool: True if the object is within the field of view.
        """
        pos_veh = np.ones((4, 1))           # homogeneous vehicle-frame position
        pos_veh[0:3] = x[0:3]
        pos_sens = self.veh_to_sens * pos_veh   # transform to sensor frame

        # Azimuth in the sensor's horizontal plane.
        angle = math.atan2(float(pos_sens[1]), float(pos_sens[0]))

        return self.fov[0] <= angle <= self.fov[1]

    # ── Measurement expectation ───────────────────────────────────────────────

    def get_hx(self, x):
        """
        Compute the expected measurement h(x) given a state estimate.

        For LiDAR: h(x) = first 3 coordinates of x rotated into sensor frame.
        For camera: h(x) = (u, v) pixel coordinates via perspective projection.

        Args:
            x (np.matrix): 6×1 state vector [px, py, pz, vx, vy, vz].

        Returns:
            h_x (np.matrix): (dim_meas × 1) expected measurement.

        Raises:
            ValueError: If the camera point is at or behind the image plane
                        (X_c ≤ 0), which would cause division by zero.
        """
        if self.name == "lidar":
            pos_veh = np.ones((4, 1))
            pos_veh[0:3] = x[0:3]
            pos_sens = self.veh_to_sens * pos_veh   # rotate into LiDAR frame
            return pos_sens[0:3]                    # 3-D position only

        elif self.name == "camera":
            pos_veh = np.ones((4, 1))
            pos_veh[0:3] = x[0:3]
            # Transform vehicle-frame position to camera-frame position.
            pos_sens = self.veh_to_sens * pos_veh

            X_c = float(pos_sens[0])   # depth along camera optical axis
            Y_c = float(pos_sens[1])   # horizontal in camera frame
            Z_c = float(pos_sens[2])   # vertical in camera frame

            if X_c == 0:
                raise ValueError("Camera projection undefined: X_c == 0")

            h_x = np.zeros((2, 1))
            # Perspective projection equations (standard pinhole model).
            h_x[0, 0] = self.c_i - self.f_i * (Y_c / X_c)
            h_x[1, 0] = self.c_j - self.f_j * (Z_c / X_c)
            return h_x

    # ── Jacobian H ────────────────────────────────────────────────────────────

    def get_H(self, x):
        """
        Compute the (dim_meas × dim_state) measurement Jacobian H = ∂h/∂x
        evaluated at the current state estimate x.

        For LiDAR (linear): H = [R | 0], where R is the rotation from vehicle
        to sensor frame (sub-block of veh_to_sens).

        For camera (nonlinear): the partial derivatives are computed
        analytically from the perspective projection formula:
            u = c_i - f_i * (R₁·p + T₁) / (R₀·p + T₀)
        where p = [px, py, pz] and R, T come from veh_to_sens.

        Args:
            x (np.matrix): 6×1 state vector.

        Returns:
            H (np.matrix): (dim_meas × dim_state) Jacobian.

        Raises:
            NameError: If the denominator in the camera Jacobian is zero.
        """
        H = np.matrix(np.zeros((self.dim_meas, params.dim_state)))
        R = self.veh_to_sens[0:3, 0:3]   # rotation part of veh_to_sens
        T = self.veh_to_sens[0:3, 3]     # translation part of veh_to_sens

        if self.name == "lidar":
            # Linear measurement: H is the 3×3 rotation block, velocity columns = 0.
            H[0:3, 0:3] = R

        elif self.name == "camera":
            # Denominator = X_c (depth in camera frame)
            denom = float(R[0, 0] * x[0] + R[0, 1] * x[1] + R[0, 2] * x[2] + T[0])
            if denom == 0:
                raise NameError("Jacobian not defined for this x!")

            denom2 = denom ** 2

            # ∂u/∂px, ∂u/∂py, ∂u/∂pz
            H[0, 0] = self.f_i * (
                -R[1, 0] / denom
                + R[0, 0] * (R[1, 0]*x[0] + R[1, 1]*x[1] + R[1, 2]*x[2] + T[1]) / denom2
            )
            H[0, 1] = self.f_i * (
                -R[1, 1] / denom
                + R[0, 1] * (R[1, 0]*x[0] + R[1, 1]*x[1] + R[1, 2]*x[2] + T[1]) / denom2
            )
            H[0, 2] = self.f_i * (
                -R[1, 2] / denom
                + R[0, 2] * (R[1, 0]*x[0] + R[1, 1]*x[1] + R[1, 2]*x[2] + T[1]) / denom2
            )

            # ∂v/∂px, ∂v/∂py, ∂v/∂pz
            H[1, 0] = self.f_j * (
                -R[2, 0] / denom
                + R[0, 0] * (R[2, 0]*x[0] + R[2, 1]*x[1] + R[2, 2]*x[2] + T[2]) / denom2
            )
            H[1, 1] = self.f_j * (
                -R[2, 1] / denom
                + R[0, 1] * (R[2, 0]*x[0] + R[2, 1]*x[1] + R[2, 2]*x[2] + T[2]) / denom2
            )
            H[1, 2] = self.f_j * (
                -R[2, 2] / denom
                + R[0, 2] * (R[2, 0]*x[0] + R[2, 1]*x[1] + R[2, 2]*x[2] + T[2]) / denom2
            )
            # Velocity columns (indices 3, 4, 5) remain zero — neither sensor
            # measures velocity directly.

        return H

    # ── Measurement factory ───────────────────────────────────────────────────

    def generate_measurement(self, num_frame, z, meas_list):
        """
        Wrap raw detection data in a Measurement object and append it.

        Both LiDAR and camera measurements are accepted (the sensor type is
        encoded in `self`).

        Args:
            num_frame (int): Current frame index (used to derive timestamp).
            z (array-like): Raw measurement data from the detection pipeline.
            meas_list (list[Measurement]): Measurement list to append to.

        Returns:
            meas_list (list[Measurement]): Updated list including the new measurement.
        """
        meas = Measurement(num_frame, z, self)
        meas_list.append(meas)
        return meas_list


# ──────────────────────────────────────────────────────────────────────────────

class Measurement:
    """
    Sensor measurement at a single time step.

    Stores the measurement vector z, the noise covariance R, the generating
    sensor, and geometric attributes (dimensions, yaw) where available.

    Args:
        num_frame (int): Frame index.  Timestamp = (num_frame - 1) * dt.
        z (array-like): Raw measurement values (format depends on sensor type).
        sensor (Sensor): The sensor that produced this measurement.
    """

    def __init__(self, num_frame, z, sensor):
        self.t      = (num_frame - 1) * params.dt   # absolute timestamp (s)
        self.sensor = sensor

        if sensor.name == "lidar":
            # z format: [x, y, z, height, width, length, yaw]
            sigma_x = params.sigma_lidar_x
            sigma_y = params.sigma_lidar_y
            sigma_z = params.sigma_lidar_z

            self.z = np.zeros((sensor.dim_meas, 1))
            self.z[0] = z[0]   # x position (metres)
            self.z[1] = z[1]   # y position (metres)
            self.z[2] = z[2]   # z position (metres)

            # Diagonal noise covariance — LiDAR x, y, z are independent.
            self.R = np.matrix([
                [sigma_x**2, 0,          0         ],
                [0,          sigma_y**2, 0         ],
                [0,          0,          sigma_z**2],
            ])

            # Geometric attributes used by Trackmanagement.update_attributes().
            self.height = z[3]
            self.width  = z[4]
            self.length = z[5]
            self.yaw    = z[6]

        elif sensor.name == "camera":
            # z format: [center_x_px, center_y_px, width_px, length_px]
            sigma_i = params.sigma_cam_i
            sigma_j = params.sigma_cam_j

            self.z = np.zeros((sensor.dim_meas, 1))
            self.z[0] = z[0]   # horizontal pixel coordinate
            self.z[1] = z[1]   # vertical pixel coordinate

            # Independent pixel noise in horizontal and vertical directions.
            self.R = np.matrix([
                [sigma_i**2, 0         ],
                [0,          sigma_j**2],
            ])

            # Camera bounding-box dimensions in pixels.
            self.width  = z[2]
            self.length = z[3]
