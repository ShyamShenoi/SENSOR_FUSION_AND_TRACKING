"""
Extended Kalman Filter (EKF) for 3-D multi-object tracking.

State vector  x = [x, y, z, vx, vy, vz]^T  (6 DOF, constant-velocity model)
Covariance    P  (6×6 symmetric positive-definite matrix)

The filter performs two operations each frame:
  1. predict() — propagate x and P forward in time using the motion model.
  2. update()  — correct x and P using a new measurement from a sensor.

For linear sensors (LiDAR) H is a constant matrix; for nonlinear sensors
(camera) we linearise h(x) about the current state estimate and use the
resulting Jacobian H as an approximation — hence "Extended" KF.
"""

import numpy as np
import os
import sys

# ── Path setup so we can do relative imports when this file is run directly ──
PACKAGE_PARENT = ".."
SCRIPT_DIR = os.path.dirname(os.path.realpath(os.path.join(os.getcwd(), os.path.expanduser(__file__))))
sys.path.append(os.path.normpath(os.path.join(SCRIPT_DIR, PACKAGE_PARENT)))

import utils.params as params


class Filter:
    """
    Extended Kalman Filter for constant-velocity 3-D object tracking.

    The class is stateless: all state is stored *inside* Track objects so that
    one Filter instance can manage arbitrarily many tracks simultaneously.
    """

    # ── System matrices ────────────────────────────────────────────────────────

    def F(self):
        """
        Return the 6×6 state-transition matrix F for a constant-velocity model.

        Under constant velocity, position updates as:
            x_new = x + vx * dt

        This is encoded as a block matrix:
            F = [ I_3   dt*I_3 ]
                [ 0_3    I_3   ]

        where I_3 is the 3×3 identity and 0_3 is the 3×3 zero matrix.

        Returns:
            F (np.matrix): 6×6 state-transition matrix.
        """
        dt = params.dt

        # Start from the identity (position and velocity terms on diagonal).
        F = np.matrix(np.identity(params.dim_state))

        # Off-diagonal block: vx → x, vy → y, vz → z over one time step.
        F[0, 3] = dt   # x += vx * dt
        F[1, 4] = dt   # y += vy * dt
        F[2, 5] = dt   # z += vz * dt

        return F

    def Q(self):
        """
        Return the 6×6 process noise covariance matrix Q.

        Q models the uncertainty introduced by assuming a *perfect* constant-
        velocity model.  Real vehicles accelerate, brake, and turn, so we add
        noise proportional to the process noise intensity *q* and the time step.

        The continuous-time spectral density q is discretised over dt:
            Q = integral_0^dt [ F(τ) * Q_c * F(τ)^T ] dτ

        For the constant-velocity model this yields the standard kinematic Q:
            Q = q * [ dt^5/20   0        0        dt^4/8   0        0      ]
                    [ 0         dt^5/20  0        0        dt^4/8   0      ]
                    [ 0         0        dt^5/20  0        0        dt^4/8 ]
                    [ dt^4/8    0        0        dt^3/3   0        0      ]
                    [ 0         dt^4/8   0        0        dt^3/3   0      ]
                    [ 0         0        dt^4/8   0        0        dt^3/3 ]

        Returns:
            Q (np.matrix): 6×6 process noise covariance.
        """
        dt = params.dt
        q  = params.q

        # Pre-compute powers of dt that appear in the kinematic Q formula.
        dt3_3 = (dt ** 3) / 3
        dt4_8 = (dt ** 4) / 8   # note: some formulations use /4; /8 is correct
        dt5_20 = (dt ** 5) / 20  # position–position block (second order)

        # Build the upper-left 3×3 (position–position) block.
        # Build the lower-right 3×3 (velocity–velocity) block.
        # Build the upper-right / lower-left 3×3 cross blocks.
        Q = np.matrix([
            [dt5_20, 0,      0,      dt4_8, 0,      0     ],
            [0,      dt5_20, 0,      0,     dt4_8,  0     ],
            [0,      0,      dt5_20, 0,     0,      dt4_8 ],
            [dt4_8,  0,      0,      dt3_3, 0,      0     ],
            [0,      dt4_8,  0,      0,     dt3_3,  0     ],
            [0,      0,      dt4_8,  0,     0,      dt3_3 ],
        ]) * q

        return Q

    # ── Prediction step ────────────────────────────────────────────────────────

    def predict(self, track):
        """
        Propagate the track state one time step into the future.

        Equations:
            x_pred = F * x
            P_pred = F * P * F^T + Q

        The predicted values overwrite track.x and track.P in-place.

        Args:
            track (Track): Track object whose x and P will be updated.
        """
        F = self.F()
        Q = self.Q()

        # Predicted state: apply the motion model.
        x = F * track.x

        # Predicted covariance: propagate uncertainty through F and add process noise.
        P = F * track.P * F.T + Q

        track.set_x(x)
        track.set_P(P)

    # ── Update step ───────────────────────────────────────────────────────────

    def update(self, track, meas):
        """
        Correct the predicted state with a new sensor measurement.

        Uses the (Extended) Kalman update equations:
            γ = z − h(x)                   (residual / innovation)
            S = H * P * H^T + R            (residual covariance)
            K = P * H^T * S^{-1}           (Kalman gain)
            x = x + K * γ                  (state correction)
            P = (I − K*H) * P              (covariance correction)

        Args:
            track (Track): Track to update.
            meas (Measurement): Sensor measurement to incorporate.
        """
        H = meas.sensor.get_H(track.x)   # Jacobian (linear or nonlinear)
        S = self.S(track, meas, H)         # Residual covariance

        # Kalman gain: how much do we trust the measurement vs. the prediction?
        K = track.P * H.T * S.I

        # Compute residual (innovation) between measurement and predicted obs.
        gamma = self.gamma(track, meas)

        # Corrected state estimate.
        x = track.x + K * gamma

        # Joseph form of the covariance update is numerically stable.
        I = np.matrix(np.identity(params.dim_state))
        P = (I - K * H) * track.P

        track.set_x(x)
        track.set_P(P)

        # Inform the track about its latest update time.
        track.update_attributes(meas)

    # ── Residual helpers ──────────────────────────────────────────────────────

    def gamma(self, track, meas):
        """
        Compute the measurement residual (innovation) γ = z − h(x).

        For a linear sensor h(x) = H*x; for a nonlinear sensor (camera) h(x)
        is the full projection equation and h(x) ≠ H*x in general.

        Args:
            track (Track): Current track (carries predicted state x).
            meas  (Measurement): Sensor measurement z.

        Returns:
            gamma (np.matrix): (dim_meas × 1) residual vector.
        """
        # get_hx handles both linear (LiDAR) and nonlinear (camera) cases.
        return meas.z - meas.sensor.get_hx(track.x)

    def S(self, track, meas, H):
        """
        Compute the covariance of the residual S = H * P * H^T + R.

        S tells us how uncertain the *predicted measurement* is, combining
        state-prediction uncertainty (H*P*H^T) with sensor noise (R).

        Args:
            track (Track): Current track (carries predicted covariance P).
            meas  (Measurement): Sensor measurement (carries noise matrix R).
            H     (np.matrix): Measurement Jacobian evaluated at track.x.

        Returns:
            S (np.matrix): (dim_meas × dim_meas) residual covariance.
        """
        return H * track.P * H.T + meas.R
