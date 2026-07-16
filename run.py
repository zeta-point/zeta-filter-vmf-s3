#!/usr/bin/env python3
"""
Zeta filter — simulation and baseline comparison harness.

The Zeta filter is an attitude estimator whose state is the natural parameter
zeta = kappa * mu in R^4 of the von Mises-Fisher distribution on S^3. This
script runs it against three baselines on a common synthetic IMU trajectory:

    - Mahony nonlinear complementary filter on SO(3)
    - Madgwick gradient-descent filter
    - Multiplicative extended Kalman filter (MEKF) with 6x6 covariance

For each test condition (anisotropic / isotropic noise, optional gyro bias)
all filter tuning parameters are re-optimised by a logarithmic grid search,
the four filters are run on identical sensor data, and the resulting time
series and RMSE statistics are cached to .npz files for downstream replotting
by the plot_*_split.py scripts.

CLI:
    python run.py                 # anisotropic + isotropic + Bessel validation
    python run.py anisotropic     # only the anisotropic-noise sweeps
    python run.py isotropic       # only the isotropic-noise sweep
    python run.py bessel          # only the Bessel-ratio validation figure
    python run.py all             # same as no argument

Outputs (cache + raw figures) are written into the current working directory.
"""

import numpy as np
from numpy.linalg import norm
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# Global font settings — figures are displayed at ~0.5x in two-column LaTeX,
# so we double the default font sizes to maintain readability.
plt.rcParams.update({
    'font.size': 18,
    'axes.titlesize': 20,
    'axes.labelsize': 18,
    'xtick.labelsize': 14,
    'ytick.labelsize': 14,
    'legend.fontsize': 14,
    'figure.titlesize': 22,
    'lines.linewidth': 1.0,
})

# ============================================================================
# Quaternion utilities (Hamilton convention, scalar-first [w, x, y, z])
# ============================================================================

def quat_mult(q, p):
    """Hamilton quaternion product q ⊗ p, scalar-first."""
    w1, x1, y1, z1 = q
    w2, x2, y2, z2 = p
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ])

def quat_conj(q):
    """Quaternion conjugate."""
    return np.array([q[0], -q[1], -q[2], -q[3]])

def quat_rotate(q, v):
    """Rotate 3-vector v by unit quaternion q: q ⊗ [0,v] ⊗ q*."""
    v_quat = np.array([0.0, v[0], v[1], v[2]])
    return quat_mult(quat_mult(q, v_quat), quat_conj(q))[1:]

def quat_from_axis_angle(axis, angle):
    """Quaternion from axis-angle."""
    axis = axis / norm(axis)
    return np.array([
        np.cos(angle / 2),
        axis[0] * np.sin(angle / 2),
        axis[1] * np.sin(angle / 2),
        axis[2] * np.sin(angle / 2),
    ])

def quat_normalize(q):
    """Normalize quaternion to unit length."""
    n = norm(q)
    if n < 1e-15:
        return np.array([1.0, 0.0, 0.0, 0.0])
    return q / n

def quat_error_angle(q_true, q_est):
    """Angular error (radians) between two unit quaternions."""
    q_err = quat_mult(quat_conj(q_true), q_est)
    # Ensure scalar part is positive (antipodal equivalence)
    if q_err[0] < 0:
        q_err = -q_err
    # Angle = 2 * arccos(|w|), clamp for numerical safety
    w = np.clip(q_err[0], -1.0, 1.0)
    return 2.0 * np.arccos(abs(w))

def omega_matrix(w):
    """4x4 right-multiplication matrix for quaternion kinematics.
    dot{q} = 0.5 * Omega(w) * q for body-frame angular velocity w."""
    wx, wy, wz = w
    return np.array([
        [0,   -wx, -wy, -wz],
        [wx,   0,   wz, -wy],
        [wy,  -wz,  0,   wx],
        [wz,   wy, -wx,  0 ],
    ])

# ============================================================================
# Ground truth trajectory
# ============================================================================

def generate_trajectory(duration, dt):
    """Generate a smooth rotation trajectory with sinusoidal angular velocities.

    The trajectory is fully deterministic — no randomness; calling this
    function twice with the same arguments returns identical arrays. The
    body-frame angular velocity components are
    omega_x = 0.5 sin(2 pi 0.10 t),
    omega_y = 0.3 sin(2 pi 0.15 t),
    omega_z = 0.4 sin(2 pi 0.08 t) rad/s,
    integrated exact-step into a unit-quaternion sequence starting at identity.

    Args:
        duration: total duration in seconds.
        dt: time step in seconds. N = int(duration / dt) + 1 samples produced.

    Returns:
        t: (N,) time array (s).
        q_true: (N, 4) true quaternions (scalar-first, unit norm).
        omega_true: (N, 3) true body-frame angular velocities (rad/s).
    """
    N = int(duration / dt) + 1
    t = np.linspace(0, duration, N)

    # Sinusoidal angular velocity in body frame
    omega_true = np.zeros((N, 3))
    omega_true[:, 0] = 0.5 * np.sin(2 * np.pi * 0.1 * t)   # roll:  0.5 rad/s peak, 0.1 Hz
    omega_true[:, 1] = 0.3 * np.sin(2 * np.pi * 0.15 * t)  # pitch: 0.3 rad/s peak, 0.15 Hz
    omega_true[:, 2] = 0.4 * np.sin(2 * np.pi * 0.08 * t)  # yaw:   0.4 rad/s peak, 0.08 Hz

    # Integrate true quaternion
    q_true = np.zeros((N, 4))
    q_true[0] = np.array([1.0, 0.0, 0.0, 0.0])  # identity

    for i in range(N - 1):
        w = omega_true[i]
        # Exact integration for constant omega over dt
        angle = norm(w) * dt
        if angle > 1e-12:
            axis = w / norm(w)
            dq = quat_from_axis_angle(axis, angle)
            q_true[i+1] = quat_normalize(quat_mult(q_true[i], dq))
        else:
            q_true[i+1] = q_true[i]

    return t, q_true, omega_true

# ============================================================================
# Sensor simulation
# ============================================================================

def simulate_sensors(t, q_true, omega_true, gyro_noise_intensity, accel_noise_std, mag_noise_std,
                     gyro_bias=None):
    """Simulate noisy IMU and magnetometer readings from a ground-truth trajectory.

    Adds white Gaussian noise to the gyroscope (with the variance scaled to
    match the continuous-time intensity over the chosen dt), and adds white
    Gaussian noise to body-frame accelerometer and magnetometer projections
    of fixed world-frame reference vectors. The world-frame gravity is
    [0, 0, -1] and the world-frame magnetic field is a typical inclination
    direction normalised to unit length.

    Args:
        t: (N,) time array (used only to derive N and dt).
        q_true: (N, 4) ground-truth unit quaternions, scalar-first.
        omega_true: (N, 3) true body-frame angular velocities (rad/s).
        gyro_noise_intensity: continuous-time gyroscope noise intensity
            sigma_g^2 (rad^2/s). Discrete-time gyro noise std is
            sqrt(sigma_g^2 / dt).
        accel_noise_std: accelerometer noise standard deviation (g).
        mag_noise_std: magnetometer noise standard deviation (normalised to
            Earth's field magnitude).
        gyro_bias: optional (3,) constant gyroscope bias (rad/s) added to
            every measurement; None disables bias.

    Returns:
        omega_meas: (N, 3) gyroscope measurements.
        accel_meas: (N, 3) accelerometer measurements (body frame).
        mag_meas: (N, 3) magnetometer measurements (body frame).
        gravity_world: (3,) gravity reference vector (world frame).
        mag_world: (3,) magnetic-field reference vector (world frame).
    """
    N = len(t)
    dt = t[1] - t[0]

    # Gyro: true omega + bias + white noise
    gyro_noise_std = np.sqrt(gyro_noise_intensity / dt)
    omega_meas = omega_true + gyro_noise_std * np.random.randn(N, 3)
    if gyro_bias is not None:
        omega_meas += gyro_bias

    # World-frame reference vectors
    gravity_world = np.array([0.0, 0.0, -1.0])  # normalized
    mag_world = np.array([0.2, 0.0, -0.4])       # typical inclination
    mag_world = mag_world / norm(mag_world)

    accel_meas = np.zeros((N, 3))
    mag_meas = np.zeros((N, 3))

    for i in range(N):
        q_inv = quat_conj(q_true[i])
        # True body-frame vectors + noise
        accel_meas[i] = quat_rotate(q_inv, gravity_world) + accel_noise_std * np.random.randn(3)
        mag_meas[i] = quat_rotate(q_inv, mag_world) + mag_noise_std * np.random.randn(3)

    return omega_meas, accel_meas, mag_meas, gravity_world, mag_world

# ============================================================================
# QUEST algorithm
# ============================================================================

def quest(b_list, r_list, weights):
    """Attitude determination via Davenport's q-method (eigenvalue approach).

    Solves Wahba's problem by finding the maximum eigenvector of the 4x4
    Davenport K matrix.

    Args:
        b_list: list of body-frame vectors (each (3,)).
        r_list: list of reference-frame unit vectors (each (3,)).
        weights: list of scalar weights a_i = 1 / sigma_i^2.

    Returns:
        q_opt: optimal quaternion (scalar-first, scalar part >= 0).
    """
    # Normalize body measurements to unit vectors
    b_list = [b / norm(b) if norm(b) > 1e-10 else b for b in b_list]

    # Construct B matrix
    B = np.zeros((3, 3))
    for b, r, a in zip(b_list, r_list, weights):
        B += a * np.outer(b, r)

    S = B + B.T
    sigma = np.trace(B)
    Z = np.array([B[1,2] - B[2,1], B[2,0] - B[0,2], B[0,1] - B[1,0]])

    # Davenport K matrix (4x4, symmetric)
    K = np.zeros((4, 4))
    K[0, 0] = sigma
    K[0, 1:] = Z
    K[1:, 0] = Z
    K[1:, 1:] = S - sigma * np.eye(3)

    # Maximum eigenvector = optimal quaternion
    eigenvalues, eigenvectors = np.linalg.eigh(K)
    q = eigenvectors[:, -1]  # eigenvector of largest eigenvalue

    # Ensure scalar-first and positive scalar part
    if q[0] < 0:
        q = -q

    return q


def kappa_obs_fisher(b_list, weights):
    """Measurement concentration from the QUEST Fisher information.

    The vector-measurement log-likelihood has Hessian (Fisher information)
    F = sum_i a_i (I - b_i b_i^T) at the optimum, expressed in rotation-vector
    coordinates. The vMF factor carries isotropic information (kappa/4) I_3,
    and the scalar reduction adopted is the conservative (minimax)
    projection -- the largest isotropic information dominated by F on every
    axis:

        kappa_obs = 4 * lambda_min(F)

    Matching the weakest axis avoids overclaiming information on it (the
    axis that dominates the attitude error), unlike mean-based projections
    such as KL moment matching (kappa = 12/tr(F^-1), the harmonic mean of
    the eigenvalues), which overweight the weak axis by ~3x when one axis
    dominates. As the two reference vectors approach collinearity the
    smallest eigenvalue -> 0 and kappa_obs -> 0, so observability degeneracy
    is handled with no special case.

    Args:
        b_list: list of body-frame vectors (each (3,)); normalised internally.
        weights: list of scalar weights a_i = 1/sigma_i^2.

    Returns:
        kappa_obs >= 0; exactly 0 for degenerate (collinear) geometry.
    """
    F = np.zeros((3, 3))
    for b, a in zip(b_list, weights):
        n = norm(b)
        if n < 1e-12:
            continue
        bu = b / n
        F += a * (np.eye(3) - np.outer(bu, bu))
    lam = np.linalg.eigvalsh(F)
    if lam[0] <= 1e-9 * max(lam[-1], 1.0):
        return 0.0  # unobservable geometry: no rotational information
    return 4.0 * lam[0]


# ============================================================================
# Zeta filter (Natural Parameter Attitude Filter)
# ============================================================================

class ZetaFilter:
    """Natural parameter attitude filter on S^3.

    State: zeta = kappa * mu in R^4
    Update: zeta+ = zeta- + zeta_obs (with antipodal switching)
    Prediction: direction rotated, magnitude decayed by rational decay
    """

    def __init__(self, sigma_g_sq, alpha=2.0/3.0):
        """
        Args:
            sigma_g_sq: gyroscope continuous-time noise intensity (rad^2/s)
            alpha: dimension-dependent factor, 2/(p-1) = 2/3 for S^3
        """
        self.sigma_g_sq = sigma_g_sq
        self.alpha = alpha
        self.zeta = np.zeros(4)  # start from zero = total uncertainty

    def predict(self, omega, dt):
        """Predict step: rotate direction by gyroscope, decay magnitude.

        Args:
            omega: (3,) body-frame angular velocity (rad/s).
            dt: time step (s).
        """
        if norm(self.zeta) < 1e-15:
            return  # nothing to predict from zero state

        # Direction and magnitude
        kappa = norm(self.zeta)
        mu = self.zeta / kappa

        # Rotate direction using quaternion kinematics
        angle = norm(omega) * dt
        if angle > 1e-12:
            axis = omega / norm(omega)
            dq = quat_from_axis_angle(axis, angle)
            mu_new = quat_normalize(quat_mult(mu, dq))
        else:
            mu_new = mu

        # Exact rational decay for magnitude
        kappa_new = kappa / (1.0 + self.alpha * self.sigma_g_sq * kappa * dt)

        self.zeta = kappa_new * mu_new

    def update(self, zeta_obs):
        """Measurement update zeta+ = zeta- + zeta_obs (antipodal switching).

        Flips the sign of zeta_obs if it disagrees with the prior in the
        double-cover sense (dot product with zeta- negative).

        Args:
            zeta_obs: (4,) measurement natural parameter kappa_obs * q_obs.
        """
        # Antipodal selection: ensure dot product >= 0
        if np.dot(self.zeta, zeta_obs) < 0:
            zeta_obs = -zeta_obs

        self.zeta = self.zeta + zeta_obs

    def get_quaternion(self):
        """Return the current attitude estimate as a unit quaternion.

        Returns:
            (4,) unit quaternion zeta / ||zeta||, or identity [1,0,0,0] if
            the state is exactly zero (uniform-prior case).
        """
        n = norm(self.zeta)
        if n < 1e-15:
            return np.array([1.0, 0.0, 0.0, 0.0])
        return self.zeta / n

    def get_concentration(self):
        """Return the current concentration kappa = ||zeta||."""
        return norm(self.zeta)

# ============================================================================
# Mahony filter
# ============================================================================

class MahonyFilter:
    """Mahony explicit complementary filter on SO(3).

    Reference: Mahony, Hamel & Pflimlin (2008), IEEE TAC.
    Uses accelerometer + magnetometer for correction via cross-product error.
    """

    def __init__(self, kp=1.0, ki=0.0, w_mag=0.5):
        """
        Args:
            kp: proportional gain
            ki: integral gain (0 = no bias estimation)
            w_mag: magnetometer weight in the convex-combination error
                e = 2 [(1 - w_mag) e_accel + w_mag e_mag]; w_mag = 0.5
                reproduces the classical unweighted form e_accel + e_mag.
        """
        self.kp = kp
        self.ki = ki
        self.w_mag = w_mag
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.bias = np.zeros(3)

    def update(self, omega, accel, mag, gravity_ref, mag_ref, dt):
        """Combined predict + correction step (Mahony PI correction).

        Args:
            omega: (3,) measured angular velocity (body frame, rad/s).
            accel: (3,) accelerometer reading (body frame).
            mag: (3,) magnetometer reading (body frame).
            gravity_ref: (3,) gravity reference (world frame).
            mag_ref: (3,) magnetic-field reference (world frame).
            dt: time step (s).
        """
        q = self.q

        # Normalize measurements
        an = norm(accel)
        mn = norm(mag)
        if an < 1e-10 or mn < 1e-10:
            omega_quat = np.array([0.0, omega[0], omega[1], omega[2]])
            q_dot = 0.5 * quat_mult(q, omega_quat)
            self.q = quat_normalize(q + q_dot * dt)
            return

        a_body = accel / an
        m_body = mag / mn

        # Predicted body-frame reference vectors
        v_pred = quat_rotate(quat_conj(q), gravity_ref)
        w_pred = quat_rotate(quat_conj(q), mag_ref)

        # Error via cross products (convex-weighted; w_mag=0.5 -> classical sum)
        e_accel = np.cross(a_body, v_pred)
        e_mag = np.cross(m_body, w_pred)
        e = 2.0 * ((1.0 - self.w_mag) * e_accel + self.w_mag * e_mag)

        # PI correction
        self.bias += self.ki * e * dt
        omega_corrected = omega + self.kp * e + self.bias

        # Quaternion kinematics
        omega_quat = np.array([0.0, omega_corrected[0], omega_corrected[1], omega_corrected[2]])
        q_dot = 0.5 * quat_mult(q, omega_quat)
        self.q = quat_normalize(q + q_dot * dt)

    def get_quaternion(self):
        """Return the current attitude estimate as a unit quaternion."""
        return self.q.copy()

# ============================================================================
# Madgwick AHRS filter
# ============================================================================

class MadgwickFilter:
    """Madgwick-style gradient-descent AHRS filter.

    Reference: Madgwick, Harrison & Vaidyanathan (2011), ICORR.
    Generalized to arbitrary reference frame (not hardcoded NED).
    Uses numerical Jacobian-free gradient via finite differences on
    the Wahba cost function, avoiding convention-dependent Jacobian bugs.
    """

    def __init__(self, beta=0.1, w_mag=0.5):
        """
        Args:
            beta: gradient descent step size (rad/s).
            w_mag: magnetometer weight in the Wahba cost
                2 (1 - w_mag) ||g_err||^2 + 2 w_mag ||m_err||^2; w_mag = 0.5
                reproduces the unweighted cost (the gradient is normalised,
                so only the accel:mag ratio matters).
        """
        self.beta = beta
        self.w_mag = w_mag
        self.q = np.array([1.0, 0.0, 0.0, 0.0])

    def _cost(self, q, accel, mag, gravity_ref, mag_ref):
        """Wahba-like cost: weighted sum of squared vector errors."""
        q = q / norm(q)
        q_inv = quat_conj(q)
        g_pred = quat_rotate(q_inv, gravity_ref)
        m_pred = quat_rotate(q_inv, mag_ref)
        a = accel / norm(accel)
        m = mag / norm(mag)
        return (2.0 * (1.0 - self.w_mag) * norm(g_pred - a)**2
                + 2.0 * self.w_mag * norm(m_pred - m)**2)

    def update(self, omega, accel, mag, gravity_ref, mag_ref, dt):
        """Combined predict + correction step (gradient descent on Wahba cost).

        Args:
            omega: (3,) measured angular velocity (body frame, rad/s).
            accel: (3,) accelerometer reading (body frame).
            mag: (3,) magnetometer reading (body frame).
            gravity_ref: (3,) gravity reference (world frame).
            mag_ref: (3,) magnetic-field reference (world frame).
            dt: time step (s).
        """
        an = norm(accel)
        mn = norm(mag)
        if an < 1e-10 or mn < 1e-10:
            omega_quat = np.array([0.0, omega[0], omega[1], omega[2]])
            q_dot = 0.5 * quat_mult(self.q, omega_quat)
            self.q = quat_normalize(self.q + q_dot * dt)
            return

        # Compute gradient of cost w.r.t. quaternion via finite differences
        eps = 1e-6
        grad = np.zeros(4)
        c0 = self._cost(self.q, accel, mag, gravity_ref, mag_ref)
        for j in range(4):
            q_p = self.q.copy()
            q_p[j] += eps
            grad[j] = (self._cost(q_p, accel, mag, gravity_ref, mag_ref) - c0) / eps

        gn = norm(grad)
        if gn > 1e-10:
            grad = grad / gn

        # Gyroscope quaternion rate
        omega_quat = np.array([0.0, omega[0], omega[1], omega[2]])
        q_dot = 0.5 * quat_mult(self.q, omega_quat) - self.beta * grad

        # Integrate and normalize
        self.q = quat_normalize(self.q + q_dot * dt)

    def get_quaternion(self):
        """Return the current attitude estimate as a unit quaternion."""
        return self.q.copy()

# ============================================================================
# MEKF (Multiplicative Extended Kalman Filter)
# ============================================================================

class MEKFFilter:
    """Multiplicative Extended Kalman Filter for attitude estimation.

    Uses a 3-vector error state (Gibbs vector / MRP) with 6x6 covariance
    (3 attitude error + 3 gyro bias). Standard aerospace MEKF formulation.

    Reference: Markley & Crassidis, "Fundamentals of Spacecraft Attitude
    Determination and Control" (2014).
    """

    def __init__(self, sigma_g_sq, sigma_a, sigma_m, sigma_bg_sq=0.0):
        """
        Args:
            sigma_g_sq: gyroscope continuous-time noise intensity (rad^2/s)
            sigma_a: accelerometer noise std
            sigma_m: magnetometer noise std
            sigma_bg_sq: gyro bias random walk intensity (rad^2/s^3)
        """
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.bias = np.zeros(3)

        # 6x6 covariance: [attitude_error(3), bias(3)]
        self.P = np.eye(6) * 1.0
        self.P[3:, 3:] = np.eye(3) * 0.01

        # Continuous-time process noise spectral density
        self.Qc = np.zeros((6, 6))
        self.Qc[:3, :3] = np.eye(3) * sigma_g_sq
        self.Qc[3:, 3:] = np.eye(3) * sigma_bg_sq

        # Measurement noise
        self.R_accel = np.eye(3) * sigma_a**2
        self.R_mag = np.eye(3) * sigma_m**2

    def _skew(self, v):
        """Skew-symmetric matrix [v]_x."""
        return np.array([
            [0, -v[2], v[1]],
            [v[2], 0, -v[0]],
            [-v[1], v[0], 0]
        ])

    def predict(self, omega, dt):
        """Propagate quaternion and 6x6 error-state covariance.

        Subtracts the current bias estimate from the gyroscope reading before
        integration. Uses a first-order discretisation Phi = I + F*dt for
        covariance propagation.

        Args:
            omega: (3,) gyroscope reading (rad/s); bias is subtracted inside.
            dt: time step (s).
        """
        # Corrected angular velocity
        w = omega - self.bias

        # Propagate quaternion
        angle = norm(w) * dt
        if angle > 1e-12:
            axis = w / norm(w)
            dq = quat_from_axis_angle(axis, angle)
            self.q = quat_normalize(quat_mult(self.q, dq))
        # else: q unchanged

        # State transition matrix (linearized)
        F = np.zeros((6, 6))
        F[:3, :3] = -self._skew(w)
        F[:3, 3:] = -np.eye(3)
        # F[3:, 3:] = 0 (bias is random walk)

        # Discrete-time transition
        Phi = np.eye(6) + F * dt

        # Propagate covariance (Qd = Qc * dt for first-order discretization)
        self.P = Phi @ self.P @ Phi.T + self.Qc * dt

    def update_vector(self, b_meas, r_ref, R_noise):
        """Update with a single vector measurement.

        Args:
            b_meas: measured body-frame vector (3,)
            r_ref: reference world-frame vector (3,)
            R_noise: 3x3 measurement noise covariance
        """
        bn = norm(b_meas)
        if bn < 1e-10:
            return

        b = b_meas / bn

        # Predicted body-frame vector
        b_pred = quat_rotate(quat_conj(self.q), r_ref)

        # Innovation
        z = b - b_pred

        # Measurement Jacobian: H = d(b_pred)/d(delta_theta)
        # b_pred(q ⊗ δq) ≈ b_pred + [b_pred]_x δθ, so H = [b_pred]_x
        H = np.zeros((3, 6))
        H[:3, :3] = self._skew(b_pred)
        # H[:3, 3:] = 0 (measurement doesn't depend on bias directly)

        # Kalman gain
        S = H @ self.P @ H.T + R_noise
        K = self.P @ H.T @ np.linalg.inv(S)

        # State update
        dx = K @ z
        delta_theta = dx[:3]
        delta_bias = dx[3:]

        # Apply attitude correction
        angle = norm(delta_theta)
        if angle > 1e-12:
            axis = delta_theta / angle
            dq = quat_from_axis_angle(axis, angle)
            self.q = quat_normalize(quat_mult(self.q, dq))

        # Apply bias correction
        self.bias += delta_bias

        # Update covariance (Joseph form for stability)
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R_noise @ K.T

    def update_joint(self, accel, mag, gravity_ref, mag_ref):
        """Joint update with both vector measurements simultaneously.

        Stacks both measurements into a single 6-observation update,
        avoiding the linearization-point shift of sequential updates.
        R is scaled by 1/||v||^2 to account for normalization of noisy vectors.
        """
        an = norm(accel)
        mn = norm(mag)
        if an < 1e-10 or mn < 1e-10:
            return

        a_body = accel / an
        m_body = mag / mn

        q_inv = quat_conj(self.q)
        a_pred = quat_rotate(q_inv, gravity_ref)
        m_pred = quat_rotate(q_inv, mag_ref)

        # Stacked innovation (6,)
        z = np.concatenate([a_body - a_pred, m_body - m_pred])

        # Stacked Jacobian (6, 6)
        H = np.zeros((6, 6))
        H[:3, :3] = self._skew(a_pred)
        H[3:, :3] = self._skew(m_pred)

        # Stacked measurement noise (6, 6)
        # Scale by 1/||v||^2 to account for normalization of noisy vectors
        R = np.zeros((6, 6))
        R[:3, :3] = self.R_accel / (an**2)
        R[3:, 3:] = self.R_mag / (mn**2)

        # Kalman gain
        S = H @ self.P @ H.T + R
        K = self.P @ H.T @ np.linalg.inv(S)

        # State update
        dx = K @ z
        delta_theta = dx[:3]
        delta_bias = dx[3:]

        angle = norm(delta_theta)
        if angle > 1e-12:
            axis = delta_theta / angle
            dq = quat_from_axis_angle(axis, angle)
            self.q = quat_normalize(quat_mult(self.q, dq))

        self.bias += delta_bias

        # Joseph form covariance update
        I_KH = np.eye(6) - K @ H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

    def update(self, omega, accel, mag, gravity_ref, mag_ref, dt):
        """Full predict + joint vector-measurement update.

        Convenience wrapper that calls :meth:`predict` followed by
        :meth:`update_joint`.

        Args:
            omega: (3,) gyroscope reading (rad/s).
            accel: (3,) accelerometer reading (body frame).
            mag: (3,) magnetometer reading (body frame).
            gravity_ref: (3,) gravity reference (world frame).
            mag_ref: (3,) magnetic-field reference (world frame).
            dt: time step (s).
        """
        self.predict(omega, dt)
        self.update_joint(accel, mag, gravity_ref, mag_ref)

    def get_quaternion(self):
        """Return the current attitude estimate as a unit quaternion."""
        return self.q.copy()

# ============================================================================
# Run simulation
# ============================================================================

def run_filter(t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
               filter_type, params, accel_noise_std, mag_noise_std, gyro_noise_intensity):
    """Run a single filter end-to-end and return the angular error series.

    Args:
        t: (N,) time array (s).
        q_true: (N, 4) ground-truth unit quaternions, scalar-first.
        omega_meas: (N, 3) measured body-frame angular velocity (rad/s).
        accel_meas: (N, 3) accelerometer readings (body frame, normalised to g).
        mag_meas: (N, 3) magnetometer readings (body frame, normalised).
        gravity_world: (3,) gravity reference direction in the world frame.
        mag_world: (3,) magnetic-field reference direction in the world frame.
        filter_type: one of 'zeta', 'mahony', 'madgwick', 'mekf'.
        params: dict of filter-specific parameters. Recognised keys:
            'kappa_scale' for 'zeta';
            'kp', 'ki', 'w_mag' for 'mahony';
            'beta', 'w_mag' for 'madgwick';
            'r_scale' for 'mekf' (scales measurement noise covariance).
        accel_noise_std: accelerometer noise standard deviation (g).
        mag_noise_std: magnetometer noise standard deviation (normalised).
        gyro_noise_intensity: continuous-time gyroscope noise intensity
            sigma_g^2 (rad^2/s).

    Returns:
        errors: (N,) angular error between estimate and ground truth (deg).
        concentration: (N,) instantaneous ||zeta|| for the Zeta filter; zeros
            for the other filters (which do not maintain a concentration).
    """
    N = len(t)
    dt = t[1] - t[0]
    w_accel = 1.0 / accel_noise_std**2
    w_mag = 1.0 / mag_noise_std**2
    kappa_scale = params.get('kappa_scale', 1.0)

    errors = np.zeros(N)
    concentration = np.zeros(N)

    if filter_type == 'zeta':
        filt = ZetaFilter(sigma_g_sq=gyro_noise_intensity)
        for i in range(N):
            if i > 0:
                filt.predict(omega_meas[i], dt)
            q_quest = quest(
                [accel_meas[i], mag_meas[i]],
                [gravity_world, mag_world],
                [w_accel, w_mag]
            )
            # Fisher-information (curvature) matched measurement concentration,
            # computed per update from the current body-vector geometry.
            kappa_obs_i = kappa_scale * kappa_obs_fisher(
                [accel_meas[i], mag_meas[i]], [w_accel, w_mag])
            filt.update(kappa_obs_i * q_quest)
            errors[i] = np.degrees(quat_error_angle(q_true[i], filt.get_quaternion()))
            concentration[i] = filt.get_concentration()
    elif filter_type == 'mahony':
        filt = MahonyFilter(kp=params.get('kp', 1.0), ki=params.get('ki', 0.0),
                            w_mag=params.get('w_mag', 0.5))
        for i in range(N):
            filt.update(omega_meas[i], accel_meas[i], mag_meas[i],
                        gravity_world, mag_world, dt)
            errors[i] = np.degrees(quat_error_angle(q_true[i], filt.get_quaternion()))
    elif filter_type == 'madgwick':
        filt = MadgwickFilter(beta=params.get('beta', 0.041),
                              w_mag=params.get('w_mag', 0.5))
        for i in range(N):
            filt.update(omega_meas[i], accel_meas[i], mag_meas[i],
                        gravity_world, mag_world, dt)
            errors[i] = np.degrees(quat_error_angle(q_true[i], filt.get_quaternion()))
    elif filter_type == 'mekf':
        r_scale = params.get('r_scale', 1.0)
        filt = MEKFFilter(sigma_g_sq=gyro_noise_intensity,
                          sigma_a=accel_noise_std * np.sqrt(r_scale),
                          sigma_m=mag_noise_std * np.sqrt(r_scale))
        for i in range(N):
            filt.update(omega_meas[i], accel_meas[i], mag_meas[i],
                        gravity_world, mag_world, dt)
            errors[i] = np.degrees(quat_error_angle(q_true[i], filt.get_quaternion()))

    return errors, concentration


def tune_filters(t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
                 accel_noise_std, mag_noise_std, gyro_noise_intensity, tune_bias=False):
    """Optimise each filter's parameter(s) by minimising steady-state RMSE.

    Uses Brent's bounded scalar minimisation in log-space for each filter.
    The two complementary filters additionally receive a magnetometer weight
    w_mag (convex accel/mag weighting; 0.5 = classical unweighted form):
    Mahony is tuned by a grid over (ki, w_mag) with Brent on kp for each
    combination (the ki grid collapses to {0} unless `tune_bias=True`), and
    Madgwick by a grid over w_mag with Brent on beta. Zeta and MEKF tuning
    are unchanged single-parameter Brent searches.

    Args:
        t: (N,) time array (s).
        q_true: (N, 4) ground-truth unit quaternions.
        omega_meas: (N, 3) measured gyroscope readings (rad/s).
        accel_meas: (N, 3) accelerometer readings (body frame).
        mag_meas: (N, 3) magnetometer readings (body frame).
        gravity_world: (3,) gravity reference (world frame).
        mag_world: (3,) magnetic-field reference (world frame).
        accel_noise_std: accelerometer noise standard deviation.
        mag_noise_std: magnetometer noise standard deviation.
        gyro_noise_intensity: gyroscope continuous-time noise intensity
            sigma_g^2 (rad^2/s).
        tune_bias: if True, jointly tune Mahony's integral gain ki and use a
            15 s transient cutoff (suited for scenarios with a constant gyro
            bias); otherwise a 1 s transient is used.

    Returns:
        dict with the optimal parameters:
            'kappa_scale': Zeta filter measurement-concentration scale.
            'kp': Mahony proportional gain.
            'ki': Mahony integral gain (0.0 when tune_bias=False).
            'w_mag_mahony': Mahony magnetometer weight.
            'beta': Madgwick gradient step size.
            'w_mag_madgwick': Madgwick magnetometer weight.
            'r_scale': MEKF measurement-noise scaling factor.
    """
    from scipy.optimize import minimize_scalar

    # Use longer transient for bias scenarios so tuning targets steady-state
    transient = 1500 if tune_bias else 100  # 15s for bias, 1s otherwise

    eval_count = [0]

    def make_objective(filter_type, param_name, extra_params=None):
        """Create objective function for a single filter parameter (log-space)."""
        def objective(log_param):
            eval_count[0] += 1
            params = dict(extra_params) if extra_params else {}
            params[param_name] = 10**log_param
            errs, _ = run_filter(t, q_true, omega_meas, accel_meas, mag_meas,
                                 gravity_world, mag_world, filter_type,
                                 params, accel_noise_std, mag_noise_std,
                                 gyro_noise_intensity)
            rmse = np.sqrt(np.mean(errs[transient:]**2))
            print(f"    [{filter_type}] eval {eval_count[0]}: {param_name}={10**log_param:.4f} -> RMSE={rmse:.3f}", flush=True)
            return rmse
        return objective

    # Magnetometer-weight grid for the 2-DOF complementary filters
    # (convex weight w in e = 2[(1-w) e_accel + w e_mag]; 0.5 = classical).
    # Log-spaced toward small w because anisotropic noise (sigma_m >> sigma_a)
    # pushes the optimum low; w cannot usefully reach 0 (yaw needs the mag).
    w_grid = [0.003, 0.01, 0.03, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8]

    # Tune zeta filter: kappa_scale in [0.01, 10]
    res = minimize_scalar(make_objective('zeta', 'kappa_scale'),
                          bounds=(-2, 1), method='bounded')
    best_kappa_scale = 10**res.x
    best_zeta_rmse = res.fun

    # Tune Mahony filter: 2-DOF (kp, w_mag), plus ki grid in bias scenarios.
    # Grid over (ki, w_mag) with Brent on kp for each combination.
    best_mahony_rmse = np.inf
    best_kp = 1.0
    best_ki = 0.0
    best_wm_mahony = 0.5
    ki_values = [0.0] if not tune_bias else [0.0] + list(np.logspace(-3, 1, 8))
    for ki in ki_values:
        for wm in w_grid:
            res = minimize_scalar(make_objective('mahony', 'kp',
                                                 {'ki': ki, 'w_mag': wm}),
                                  bounds=(-2, 2), method='bounded')
            if res.fun < best_mahony_rmse:
                best_mahony_rmse = res.fun
                best_kp = 10**res.x
                best_ki = ki
                best_wm_mahony = wm

    # Tune Madgwick filter: 2-DOF (beta, w_mag)
    best_madgwick_rmse = np.inf
    best_beta = 0.1
    best_wm_madgwick = 0.5
    for wm in w_grid:
        res = minimize_scalar(make_objective('madgwick', 'beta',
                                             {'w_mag': wm}),
                              bounds=(-3, 0), method='bounded')
        if res.fun < best_madgwick_rmse:
            best_madgwick_rmse = res.fun
            best_beta = 10**res.x
            best_wm_madgwick = wm

    # Tune MEKF: r_scale in [0.01, 100] (it already receives the true
    # per-sensor sigmas, i.e. the full anisotropy knowledge)
    res = minimize_scalar(make_objective('mekf', 'r_scale'),
                          bounds=(-2, 2), method='bounded')
    best_r_scale = 10**res.x
    best_mekf_rmse = res.fun

    print(f"  Zeta     optimal: kappa_scale={best_kappa_scale:.4f}, RMSE={best_zeta_rmse:.3f} deg")
    print(f"  Mahony   optimal: kp={best_kp:.4f}, ki={best_ki:.4f}, w_mag={best_wm_mahony:.3f}, RMSE={best_mahony_rmse:.3f} deg")
    print(f"  Madgwick optimal: beta={best_beta:.4f}, w_mag={best_wm_madgwick:.3f}, RMSE={best_madgwick_rmse:.3f} deg")
    print(f"  MEKF     optimal: r_scale={best_r_scale:.4f}, RMSE={best_mekf_rmse:.3f} deg")

    return {'kappa_scale': best_kappa_scale,
            'kp': best_kp, 'ki': best_ki, 'w_mag_mahony': best_wm_mahony,
            'beta': best_beta, 'w_mag_madgwick': best_wm_madgwick,
            'r_scale': best_r_scale}


def run_simulation(duration=30.0, dt=0.01, gyro_noise_intensity=1e-4,
                   accel_noise_std=0.002, mag_noise_std=0.03, seed=42):
    """Run the full anisotropic-noise simulation suite.

    Generates a synthetic IMU trajectory, simulates noisy sensor data, tunes
    every filter (Zeta, Mahony, Madgwick, MEKF) to its optimal parameters,
    then runs the tracking, wrong-initial-condition convergence, noise sweep,
    and bias sweep experiments. Writes the original 2-panel figures and
    `cache_anisotropic.npz` for downstream replotting.

    Args:
        duration: simulation duration in seconds.
        dt: time step in seconds (sample period = 1/dt).
        gyro_noise_intensity: continuous-time gyroscope noise intensity
            sigma_g^2 (rad^2/s).
        accel_noise_std: accelerometer noise standard deviation (g).
        mag_noise_std: magnetometer noise standard deviation (normalised
            to Earth's field magnitude).
        seed: NumPy RNG seed for sensor noise and bias realisations.
    """
    np.random.seed(seed)

    print(f"Simulation: {duration}s at {1/dt:.0f} Hz", flush=True)
    print(f"Gyro noise intensity: {gyro_noise_intensity} rad^2/s")
    print(f"Accel noise std: {accel_noise_std}")
    print(f"Mag noise std: {mag_noise_std}")

    # Generate trajectory and sensors
    t, q_true, omega_true = generate_trajectory(duration, dt)
    omega_meas, accel_meas, mag_meas, gravity_world, mag_world = simulate_sensors(
        t, q_true, omega_true, gyro_noise_intensity, accel_noise_std, mag_noise_std
    )

    N = len(t)

    # Tune both filters
    print("\nTuning filters...")
    tuned = tune_filters(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )
    best_kappa_scale = tuned['kappa_scale']
    best_kp, best_ki = tuned['kp'], tuned['ki']
    best_wm_mah = tuned['w_mag_mahony']
    best_beta, best_wm_mad = tuned['beta'], tuned['w_mag_madgwick']
    best_r_scale = tuned['r_scale']

    w_accel = 1.0 / accel_noise_std**2
    w_mag = 1.0 / mag_noise_std**2
    # Nominal measurement concentration from the reference-vector geometry
    kappa_obs = best_kappa_scale * kappa_obs_fisher(
        [gravity_world, mag_world], [w_accel, w_mag])

    print(f"\nRunning with optimal parameters:")
    print(f"  Zeta:     kappa_obs = {kappa_obs:.1f} (scale={best_kappa_scale:.4f})")
    print(f"  Mahony:   kp = {best_kp:.4f}, ki = {best_ki:.4f}, w_mag = {best_wm_mah:.3f}")
    print(f"  Madgwick: beta = {best_beta:.4f}, w_mag = {best_wm_mad:.3f}")
    print(f"  MEKF:     r_scale = {best_r_scale:.4f}")

    # Run with optimal params
    err_zeta, concentration = run_filter(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        'zeta', {'kappa_scale': best_kappa_scale},
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )
    err_mahony, _ = run_filter(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        'mahony', {'kp': best_kp, 'ki': best_ki, 'w_mag': best_wm_mah},
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )
    err_madgwick, _ = run_filter(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        'madgwick', {'beta': best_beta, 'w_mag': best_wm_mad},
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )
    # MEKF uses true noise parameters — no tuning needed (it's optimal by design)
    err_mekf, _ = run_filter(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        'mekf', {'r_scale': best_r_scale},
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )

    # Print RMSE
    rmse_zeta = np.sqrt(np.mean(err_zeta[100:]**2))
    rmse_mahony = np.sqrt(np.mean(err_mahony[100:]**2))
    rmse_madgwick = np.sqrt(np.mean(err_madgwick[100:]**2))
    rmse_mekf = np.sqrt(np.mean(err_mekf[100:]**2))
    print(f"\nRMSE (after 1s transient):")
    print(f"  Zeta filter:    {rmse_zeta:.3f} deg")
    print(f"  Mahony filter:  {rmse_mahony:.3f} deg")
    print(f"  Madgwick filter: {rmse_madgwick:.3f} deg")
    print(f"  MEKF:           {rmse_mekf:.3f} deg")

    # ========================================================================
    # Plot 1: Angular error comparison
    # ========================================================================
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))

    ax = axes[0]
    ax.plot(t, err_zeta, 'b-', linewidth=1.5, alpha=0.7, label='Zeta filter')
    ax.plot(t, err_mahony, 'r-', linewidth=1.5, alpha=0.7, label='Mahony filter')
    ax.plot(t, err_madgwick, 'm-', linewidth=1.5, alpha=0.7, label='Madgwick filter')
    ax.plot(t, err_mekf, 'g-', linewidth=1.5, alpha=0.7, label='MEKF')
    ax.set_ylabel('Angular error (deg)')
    ax.set_xlabel('Time (s)')
    ax.set_title('Attitude Estimation Error')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    # Plot 2: Concentration (kappa) over time
    ax = axes[1]
    ax.plot(t, concentration, 'b-', linewidth=1.5)
    ax.set_ylabel(r'Concentration $\kappa = \|\zeta\|$')
    ax.set_xlabel('Time (s)')
    ax.set_title('Filter Concentration (Zeta Filter)')
    ax.set_xlim(0, 5)
    ax.grid(True, alpha=0.3)

    # Compute equilibrium and 95% settling
    alpha = 2.0 / 3.0
    kappa_eq = np.sqrt(kappa_obs / (alpha * gyro_noise_intensity * dt))
    threshold_95 = 0.95 * kappa_eq

    ax.axhline(y=kappa_eq, color='r', linestyle='--', linewidth=1.0, alpha=0.7,
               label=r'$\kappa_{\mathrm{eq}} \approx %.0f$' % kappa_eq)
    ax.axhline(y=threshold_95, color='k', linestyle=':', linewidth=1.0, alpha=0.5,
               label=r'$0.95\,\kappa_{\mathrm{eq}} \approx %.0f$' % threshold_95)

    settled_idx = np.where(concentration >= threshold_95)[0]
    if len(settled_idx) > 0:
        t_95 = t[settled_idx[0]]
        ax.plot(t_95, concentration[settled_idx[0]], 'ko', markersize=5)
        ax.axvline(x=t_95, color='k', linestyle=':', linewidth=1.0, alpha=0.5)
        ax.annotate(f'95% at $t = {t_95:.2f}$ s',
                    xy=(t_95, concentration[settled_idx[0]]),
                    xytext=(t_95 + 1.0, kappa_eq * 0.5),
                    arrowprops=dict(arrowstyle='->', color='black', alpha=0.7),
                    fontsize=14)
    ax.legend(loc='lower right', fontsize=14)

    # Plot 3: True angular velocity
    ax = axes[2]
    ax.plot(t, np.degrees(omega_true[:, 0]), 'r-', linewidth=1.5, label=r'$\omega_x$')
    ax.plot(t, np.degrees(omega_true[:, 1]), 'g-', linewidth=1.5, label=r'$\omega_y$')
    ax.plot(t, np.degrees(omega_true[:, 2]), 'b-', linewidth=1.5, label=r'$\omega_z$')
    ax.set_ylabel('Angular velocity (deg/s)')
    ax.set_xlabel('Time (s)')
    ax.set_title('True Angular Velocity (Body Frame)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_comparison.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_comparison.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_comparison.pdf")

    # ========================================================================
    # Plot 2: Convergence from wrong initial condition
    # ========================================================================
    np.random.seed(seed)
    _, q_true2, omega_true2 = generate_trajectory(duration, dt)
    omega_meas2, accel_meas2, mag_meas2, _, _ = simulate_sensors(
        t, q_true2, omega_true2, gyro_noise_intensity, accel_noise_std, mag_noise_std
    )

    # Start all filters from 180-degree wrong orientation.
    # Zeta and MEKF are initialized at 1% of their respective equilibrium
    # certainty metrics (kappa for Zeta, trace(P_att) for MEKF).
    # Mahony and Madgwick use fixed gains with no internal uncertainty state.
    q_wrong = quat_from_axis_angle(np.array([1, 1, 0]) / np.sqrt(2), np.pi)

    # Zeta: 1% of kappa_eq
    kappa_obs_conv = best_kappa_scale * kappa_obs_fisher(
        [gravity_world, mag_world], [w_accel, w_mag])
    kappa_eq_conv = np.sqrt(kappa_obs_conv / (alpha * gyro_noise_intensity * dt))
    kappa_init = 0.01 * kappa_eq_conv
    zeta_conv = ZetaFilter(sigma_g_sq=gyro_noise_intensity)
    zeta_conv.zeta = kappa_init * q_wrong

    # Mahony/Madgwick: just wrong quaternion (no uncertainty to set)
    mahony_conv = MahonyFilter(kp=best_kp, ki=best_ki, w_mag=best_wm_mah)
    mahony_conv.q = q_wrong.copy()

    madgwick_conv = MadgwickFilter(beta=best_beta, w_mag=best_wm_mad)
    madgwick_conv.q = q_wrong.copy()

    # MEKF: 1% of equilibrium — run briefly to find trace_eq, then scale P
    mekf_eq_probe = MEKFFilter(sigma_g_sq=gyro_noise_intensity,
                               sigma_a=accel_noise_std * np.sqrt(best_r_scale),
                               sigma_m=mag_noise_std * np.sqrt(best_r_scale))
    for i in range(N):
        mekf_eq_probe.update(omega_meas2[i], accel_meas2[i], mag_meas2[i],
                             gravity_world, mag_world, dt)
    trace_eq = np.trace(mekf_eq_probe.P[:3, :3])
    # 1% means starting at 100x larger trace (100x more uncertain)
    p_init_diag = (trace_eq / 0.01) / 3.0

    mekf_conv = MEKFFilter(sigma_g_sq=gyro_noise_intensity,
                           sigma_a=accel_noise_std * np.sqrt(best_r_scale),
                           sigma_m=mag_noise_std * np.sqrt(best_r_scale))
    mekf_conv.q = q_wrong.copy()
    mekf_conv.P[:3, :3] = np.eye(3) * p_init_diag

    print(f"  Convergence init: Zeta kappa_0={kappa_init:.1f} (1% of {kappa_eq_conv:.0f}), "
          f"MEKF trace_0={3*p_init_diag:.6f} (1% of {trace_eq:.6f})")

    err_zeta_conv = np.zeros(N)
    err_mahony_conv = np.zeros(N)
    err_madgwick_conv = np.zeros(N)
    err_mekf_conv = np.zeros(N)
    conc_conv = np.zeros(N)

    for i in range(N):
        if i > 0:
            zeta_conv.predict(omega_meas2[i], dt)

        q_quest = quest(
            [accel_meas2[i], mag_meas2[i]],
            [gravity_world, mag_world],
            [w_accel, w_mag]
        )
        kobs_i = best_kappa_scale * kappa_obs_fisher(
            [accel_meas2[i], mag_meas2[i]], [w_accel, w_mag])
        zeta_conv.update(kobs_i * q_quest)

        mahony_conv.update(omega_meas2[i], accel_meas2[i], mag_meas2[i], gravity_world, mag_world, dt)
        madgwick_conv.update(omega_meas2[i], accel_meas2[i], mag_meas2[i], gravity_world, mag_world, dt)
        mekf_conv.update(omega_meas2[i], accel_meas2[i], mag_meas2[i], gravity_world, mag_world, dt)

        err_zeta_conv[i] = np.degrees(quat_error_angle(q_true2[i], zeta_conv.get_quaternion()))
        err_mahony_conv[i] = np.degrees(quat_error_angle(q_true2[i], mahony_conv.get_quaternion()))
        err_madgwick_conv[i] = np.degrees(quat_error_angle(q_true2[i], madgwick_conv.get_quaternion()))
        err_mekf_conv[i] = np.degrees(quat_error_angle(q_true2[i], mekf_conv.get_quaternion()))
        conc_conv[i] = zeta_conv.get_concentration()

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))

    ax.plot(t, err_zeta_conv, 'b-', linewidth=1.5, label='Zeta filter')
    ax.plot(t, err_mahony_conv, 'r-', linewidth=1.5, label='Mahony filter')
    ax.plot(t, err_madgwick_conv, 'm-', linewidth=1.5, label='Madgwick filter')
    ax.plot(t, err_mekf_conv, 'g-', linewidth=1.5, label='MEKF')
    ax.set_ylabel('Angular error (deg)')
    ax.set_xlabel('Time (s)')
    ax.set_title('Convergence from 180° Wrong Initial Condition')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_convergence.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_convergence.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_convergence.pdf")

    # ========================================================================
    # Plot 3: Noise sweep — RMSE vs gyro noise
    # ========================================================================
    noise_levels = np.logspace(-5, -2, 8)
    rmse_zeta_sweep = []
    rmse_mahony_sweep = []
    rmse_madgwick_sweep = []
    rmse_mekf_sweep = []

    for sigma_g2 in noise_levels:
        np.random.seed(seed)
        _, q_t, omega_t = generate_trajectory(duration, dt)
        om_m, ac_m, mg_m, gw, mw = simulate_sensors(
            t, q_t, omega_t, sigma_g2, accel_noise_std, mag_noise_std
        )

        # Tune all filters at this noise level
        print(f"  Noise sweep: sigma_g2={sigma_g2:.1e} ({list(noise_levels).index(sigma_g2)+1}/{len(noise_levels)})", flush=True)
        tuned_s = tune_filters(
            t, q_t, om_m, ac_m, mg_m, gw, mw,
            accel_noise_std, mag_noise_std, sigma_g2
        )
        ks_opt = tuned_s['kappa_scale']
        kp_opt, ki_opt, wm_mah_opt = (tuned_s['kp'], tuned_s['ki'],
                                      tuned_s['w_mag_mahony'])
        beta_opt, wm_mad_opt = tuned_s['beta'], tuned_s['w_mag_madgwick']
        rs_opt = tuned_s['r_scale']

        ez, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'zeta', {'kappa_scale': ks_opt},
                           accel_noise_std, mag_noise_std, sigma_g2)
        em, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'mahony', {'kp': kp_opt, 'ki': ki_opt,
                                      'w_mag': wm_mah_opt},
                           accel_noise_std, mag_noise_std, sigma_g2)
        ed, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'madgwick', {'beta': beta_opt,
                                        'w_mag': wm_mad_opt},
                           accel_noise_std, mag_noise_std, sigma_g2)
        ek, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'mekf', {'r_scale': rs_opt},
                           accel_noise_std, mag_noise_std, sigma_g2)

        rmse_zeta_sweep.append(np.sqrt(np.mean(ez[100:]**2)))
        rmse_mahony_sweep.append(np.sqrt(np.mean(em[100:]**2)))
        rmse_madgwick_sweep.append(np.sqrt(np.mean(ed[100:]**2)))
        rmse_mekf_sweep.append(np.sqrt(np.mean(ek[100:]**2)))

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.loglog(noise_levels, rmse_zeta_sweep, 'b-o', label='Zeta filter')
    ax.loglog(noise_levels, rmse_mahony_sweep, 'r-s', label='Mahony filter')
    ax.loglog(noise_levels, rmse_madgwick_sweep, 'm-d', label='Madgwick filter')
    ax.loglog(noise_levels, rmse_mekf_sweep, 'g-^', label='MEKF')
    ax.set_xlabel(r'Gyroscope noise intensity $\sigma_g^2$ (rad$^2$/s)')
    ax.set_ylabel('RMSE (deg)')
    ax.set_title('Accuracy vs. Gyroscope Noise Level')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_noise_sweep.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_noise_sweep.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_noise_sweep.pdf")

    # ========================================================================
    # Plot 4: Bias robustness — same trajectory with constant gyro bias
    # ========================================================================
    print("\n--- Bias robustness test ---")
    gyro_bias = np.array([0.01, -0.005, 0.008])  # ~0.6, -0.3, 0.5 deg/s
    print(f"Gyro bias: {np.degrees(gyro_bias)} deg/s")

    np.random.seed(seed)
    _, q_true_b, omega_true_b = generate_trajectory(duration, dt)
    omega_meas_b, accel_meas_b, mag_meas_b, _, _ = simulate_sensors(
        t, q_true_b, omega_true_b, gyro_noise_intensity, accel_noise_std, mag_noise_std,
        gyro_bias=gyro_bias
    )

    # Tune all filters on biased data (each filter gets its best chance)
    print("Tuning filters for bias scenario...")
    tuned_b = tune_filters(
        t, q_true_b, omega_meas_b, accel_meas_b, mag_meas_b, gravity_world, mag_world,
        accel_noise_std, mag_noise_std, gyro_noise_intensity, tune_bias=True
    )
    ks_b = tuned_b['kappa_scale']
    kp_b, ki_b, wm_mah_b = (tuned_b['kp'], tuned_b['ki'],
                            tuned_b['w_mag_mahony'])
    beta_b, wm_mad_b = tuned_b['beta'], tuned_b['w_mag_madgwick']
    rs_b = tuned_b['r_scale']

    err_zeta_b, _ = run_filter(t, q_true_b, omega_meas_b, accel_meas_b, mag_meas_b,
                               gravity_world, mag_world, 'zeta', {'kappa_scale': ks_b},
                               accel_noise_std, mag_noise_std, gyro_noise_intensity)
    err_mahony_b, _ = run_filter(t, q_true_b, omega_meas_b, accel_meas_b, mag_meas_b,
                                 gravity_world, mag_world,
                                 'mahony', {'kp': kp_b, 'ki': ki_b, 'w_mag': wm_mah_b},
                                 accel_noise_std, mag_noise_std, gyro_noise_intensity)
    err_madgwick_b, _ = run_filter(t, q_true_b, omega_meas_b, accel_meas_b, mag_meas_b,
                                   gravity_world, mag_world,
                                   'madgwick', {'beta': beta_b, 'w_mag': wm_mad_b},
                                   accel_noise_std, mag_noise_std, gyro_noise_intensity)
    err_mekf_b, _ = run_filter(t, q_true_b, omega_meas_b, accel_meas_b, mag_meas_b,
                               gravity_world, mag_world, 'mekf', {'r_scale': rs_b},
                               accel_noise_std, mag_noise_std, gyro_noise_intensity)

    bias_transient = 1500  # 15s — allow bias estimator to converge
    rmse_zeta_b = np.sqrt(np.mean(err_zeta_b[bias_transient:]**2))
    rmse_mahony_b = np.sqrt(np.mean(err_mahony_b[bias_transient:]**2))
    rmse_madgwick_b = np.sqrt(np.mean(err_madgwick_b[bias_transient:]**2))
    rmse_mekf_b = np.sqrt(np.mean(err_mekf_b[bias_transient:]**2))

    print(f"\nRMSE with gyro bias (after 15s transient):")
    print(f"  Zeta filter:     {rmse_zeta_b:.3f} deg")
    print(f"  Mahony filter:   {rmse_mahony_b:.3f} deg (ki={ki_b:.4f})")
    print(f"  Madgwick filter: {rmse_madgwick_b:.3f} deg")
    print(f"  MEKF:            {rmse_mekf_b:.3f} deg")

    fig, ax = plt.subplots(1, 1, figsize=(10, 5))
    ax.plot(t, err_zeta_b, 'b-', linewidth=1.5, alpha=0.7, label=f'Zeta ({rmse_zeta_b:.2f}°)')
    ax.plot(t, err_mahony_b, 'r-', linewidth=1.5, alpha=0.7, label=f'Mahony ({rmse_mahony_b:.2f}°)')
    ax.plot(t, err_madgwick_b, 'm-', linewidth=1.5, alpha=0.7, label=f'Madgwick ({rmse_madgwick_b:.2f}°)')
    ax.plot(t, err_mekf_b, 'g-', linewidth=1.5, alpha=0.7, label=f'MEKF ({rmse_mekf_b:.2f}°)')
    ax.set_ylabel('Angular error (deg)')
    ax.set_xlabel('Time (s)')
    ax.set_title('Attitude Estimation Error with Gyroscope Bias')
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    plt.tight_layout()
    plt.savefig('fig_bias.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_bias.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_bias.pdf")

    # ========================================================================
    # Plot 5: Bias sweep — RMSE vs gyro bias magnitude
    # ========================================================================
    print("\n--- Bias sweep ---")
    bias_magnitudes = np.logspace(-4, -1, 8)  # 0.0001 to 0.1 rad/s (~0.006 to 5.7 deg/s)
    bias_dir = np.array([1.0, -0.5, 0.8])
    bias_dir = bias_dir / norm(bias_dir)

    rmse_zeta_bsweep = []
    rmse_mahony_bsweep = []
    rmse_madgwick_bsweep = []
    rmse_mekf_bsweep = []

    for b_mag in bias_magnitudes:
        bias_vec = b_mag * bias_dir
        np.random.seed(seed)
        _, q_t, omega_t = generate_trajectory(duration, dt)
        om_m, ac_m, mg_m, gw, mw = simulate_sensors(
            t, q_t, omega_t, gyro_noise_intensity, accel_noise_std, mag_noise_std,
            gyro_bias=bias_vec
        )

        # Tune all filters for this bias level
        print(f"  Bias sweep: |b|={np.degrees(b_mag):.3f} deg/s ({list(bias_magnitudes).index(b_mag)+1}/{len(bias_magnitudes)})", flush=True)
        tuned_s = tune_filters(
            t, q_t, om_m, ac_m, mg_m, gw, mw,
            accel_noise_std, mag_noise_std, gyro_noise_intensity, tune_bias=True
        )
        ks_opt = tuned_s['kappa_scale']
        kp_opt, ki_opt, wm_mah_opt = (tuned_s['kp'], tuned_s['ki'],
                                      tuned_s['w_mag_mahony'])
        beta_opt, wm_mad_opt = tuned_s['beta'], tuned_s['w_mag_madgwick']
        rs_opt = tuned_s['r_scale']

        ez, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'zeta', {'kappa_scale': ks_opt},
                           accel_noise_std, mag_noise_std, gyro_noise_intensity)
        em, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'mahony', {'kp': kp_opt, 'ki': ki_opt,
                                      'w_mag': wm_mah_opt},
                           accel_noise_std, mag_noise_std, gyro_noise_intensity)
        ed, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'madgwick', {'beta': beta_opt,
                                        'w_mag': wm_mad_opt},
                           accel_noise_std, mag_noise_std, gyro_noise_intensity)
        ek, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'mekf', {'r_scale': rs_opt},
                           accel_noise_std, mag_noise_std, gyro_noise_intensity)

        bias_transient = 1500  # 15s — match tuning transient
        rmse_zeta_bsweep.append(np.sqrt(np.mean(ez[bias_transient:]**2)))
        rmse_mahony_bsweep.append(np.sqrt(np.mean(em[bias_transient:]**2)))
        rmse_madgwick_bsweep.append(np.sqrt(np.mean(ed[bias_transient:]**2)))
        rmse_mekf_bsweep.append(np.sqrt(np.mean(ek[bias_transient:]**2)))

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.loglog(np.degrees(bias_magnitudes), rmse_zeta_bsweep, 'b-o', label='Zeta filter')
    ax.loglog(np.degrees(bias_magnitudes), rmse_mahony_bsweep, 'r-s', label='Mahony filter')
    ax.loglog(np.degrees(bias_magnitudes), rmse_madgwick_bsweep, 'm-d', label='Madgwick filter')
    ax.loglog(np.degrees(bias_magnitudes), rmse_mekf_bsweep, 'g-^', label='MEKF')
    ax.set_xlabel(r'Gyroscope bias magnitude (deg/s)')
    ax.set_ylabel('RMSE (deg)')
    ax.set_title(r'Accuracy vs. Gyroscope Bias ($\sigma_g^2 = 10^{-4}$ rad$^2$/s)')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_bias_sweep.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_bias_sweep.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_bias_sweep.pdf")

    # Cache all raw data for replotting
    np.savez('cache_anisotropic.npz',
             tuned_kappa_scale=best_kappa_scale, tuned_kp=best_kp,
             tuned_ki=best_ki, tuned_wm_mahony=best_wm_mah,
             tuned_beta=best_beta, tuned_wm_madgwick=best_wm_mad,
             tuned_rscale=best_r_scale,
             t=t, err_zeta=err_zeta, err_mahony=err_mahony, err_madgwick=err_madgwick,
             err_mekf=err_mekf, concentration=concentration, omega_true=omega_true,
             kappa_obs=kappa_obs, gyro_noise_intensity=gyro_noise_intensity, dt=dt,
             err_zeta_conv=err_zeta_conv, err_mahony_conv=err_mahony_conv,
             err_madgwick_conv=err_madgwick_conv, err_mekf_conv=err_mekf_conv,
             noise_levels=noise_levels,
             rmse_zeta_sweep=rmse_zeta_sweep, rmse_mahony_sweep=rmse_mahony_sweep,
             rmse_madgwick_sweep=rmse_madgwick_sweep, rmse_mekf_sweep=rmse_mekf_sweep,
             err_zeta_b=err_zeta_b, err_mahony_b=err_mahony_b,
             err_madgwick_b=err_madgwick_b, err_mekf_b=err_mekf_b,
             rmse_zeta_b=rmse_zeta_b, rmse_mahony_b=rmse_mahony_b,
             rmse_madgwick_b=rmse_madgwick_b, rmse_mekf_b=rmse_mekf_b,
             bias_magnitudes=bias_magnitudes,
             rmse_zeta_bsweep=rmse_zeta_bsweep, rmse_mahony_bsweep=rmse_mahony_bsweep,
             rmse_madgwick_bsweep=rmse_madgwick_bsweep, rmse_mekf_bsweep=rmse_mekf_bsweep)
    print("Cached: cache_anisotropic.npz")

    print("\nDone.")

def run_isotropic_simulation(duration=30.0, dt=0.01, gyro_noise_intensity=1e-4,
                             obs_noise_std=0.01, seed=42):
    """Run the simulation suite with isotropic observation noise.

    Sets sigma_a = sigma_m = obs_noise_std so the vMF measurement model holds
    exactly. Models scenarios like star-tracker corrections where the noise
    is uniform across reference vectors. Tunes all four filters, runs the
    tracking and noise-sweep experiments, writes the original figures and
    `cache_isotropic.npz` for downstream replotting.

    Args:
        duration: simulation duration in seconds.
        dt: time step in seconds.
        gyro_noise_intensity: continuous-time gyroscope noise intensity
            sigma_g^2 (rad^2/s).
        obs_noise_std: shared accelerometer and magnetometer noise std.
        seed: NumPy RNG seed.
    """
    accel_noise_std = obs_noise_std
    mag_noise_std = obs_noise_std

    np.random.seed(seed)

    print(f"\n{'='*60}")
    print(f"ISOTROPIC OBSERVATION NOISE SCENARIO")
    print(f"{'='*60}")
    print(f"Simulation: {duration}s at {1/dt:.0f} Hz")
    print(f"Gyro noise intensity: {gyro_noise_intensity} rad^2/s")
    print(f"Observation noise std (both): {obs_noise_std}")

    # Generate trajectory and sensors
    t, q_true, omega_true = generate_trajectory(duration, dt)
    omega_meas, accel_meas, mag_meas, gravity_world, mag_world = simulate_sensors(
        t, q_true, omega_true, gyro_noise_intensity, accel_noise_std, mag_noise_std
    )

    N = len(t)

    # Tune all filters
    print("\nTuning filters (isotropic noise)...")
    tuned = tune_filters(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )
    best_kappa_scale = tuned['kappa_scale']
    best_kp, best_ki = tuned['kp'], tuned['ki']
    best_wm_mah = tuned['w_mag_mahony']
    best_beta, best_wm_mad = tuned['beta'], tuned['w_mag_madgwick']
    best_r_scale = tuned['r_scale']

    w_accel = 1.0 / accel_noise_std**2
    w_mag = 1.0 / mag_noise_std**2
    # Nominal measurement concentration from the reference-vector geometry
    kappa_obs = best_kappa_scale * kappa_obs_fisher(
        [gravity_world, mag_world], [w_accel, w_mag])

    print(f"\nRunning with optimal parameters (isotropic):")
    print(f"  Zeta:     kappa_obs = {kappa_obs:.1f} (scale={best_kappa_scale:.4f})")
    print(f"  Mahony:   kp = {best_kp:.4f}, ki = {best_ki:.4f}, w_mag = {best_wm_mah:.3f}")
    print(f"  Madgwick: beta = {best_beta:.4f}, w_mag = {best_wm_mad:.3f}")
    print(f"  MEKF:     r_scale = {best_r_scale:.4f}")

    # Run with optimal params
    err_zeta, concentration = run_filter(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        'zeta', {'kappa_scale': best_kappa_scale},
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )
    err_mahony, _ = run_filter(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        'mahony', {'kp': best_kp, 'ki': best_ki, 'w_mag': best_wm_mah},
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )
    err_madgwick, _ = run_filter(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        'madgwick', {'beta': best_beta, 'w_mag': best_wm_mad},
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )
    err_mekf, _ = run_filter(
        t, q_true, omega_meas, accel_meas, mag_meas, gravity_world, mag_world,
        'mekf', {'r_scale': best_r_scale},
        accel_noise_std, mag_noise_std, gyro_noise_intensity
    )

    # Print RMSE
    rmse_zeta = np.sqrt(np.mean(err_zeta[100:]**2))
    rmse_mahony = np.sqrt(np.mean(err_mahony[100:]**2))
    rmse_madgwick = np.sqrt(np.mean(err_madgwick[100:]**2))
    rmse_mekf = np.sqrt(np.mean(err_mekf[100:]**2))
    print(f"\nRMSE (after 1s transient, isotropic noise):")
    print(f"  Zeta filter:    {rmse_zeta:.3f} deg")
    print(f"  Mahony filter:  {rmse_mahony:.3f} deg")
    print(f"  Madgwick filter: {rmse_madgwick:.3f} deg")
    print(f"  MEKF:           {rmse_mekf:.3f} deg")

    # ========================================================================
    # Plot 1: Tracking comparison (isotropic noise)
    # ========================================================================
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))

    ax = axes[0]
    ax.plot(t, err_zeta, 'b-', linewidth=1.5, alpha=0.7,
            label=f'Zeta filter ({rmse_zeta:.2f}°)')
    ax.plot(t, err_mahony, 'r-', linewidth=1.5, alpha=0.7,
            label=f'Mahony filter ({rmse_mahony:.2f}°)')
    ax.plot(t, err_madgwick, 'm-', linewidth=1.5, alpha=0.7,
            label=f'Madgwick filter ({rmse_madgwick:.2f}°)')
    ax.plot(t, err_mekf, 'g-', linewidth=1.5, alpha=0.7,
            label=f'MEKF ({rmse_mekf:.2f}°)')
    ax.set_ylabel('Angular error (deg)')
    ax.set_xlabel('Time (s)')
    ax.set_title(r'Attitude Estimation Error (Isotropic Noise, $\sigma_a = \sigma_m = %.2f$)' % obs_noise_std)
    ax.legend()
    ax.grid(True, alpha=0.3)
    ax.set_ylim(bottom=0)

    # Concentration
    ax = axes[1]
    ax.plot(t, concentration, 'b-', linewidth=1.5)
    ax.set_ylabel(r'Concentration $\kappa = \|\zeta\|$')
    ax.set_xlabel('Time (s)')
    ax.set_title('Filter Concentration (Zeta Filter)')
    ax.set_xlim(0, 5)
    ax.grid(True, alpha=0.3)

    alpha_dim = 2.0 / 3.0
    kappa_eq = np.sqrt(kappa_obs / (alpha_dim * gyro_noise_intensity * dt))
    threshold_95 = 0.95 * kappa_eq

    ax.axhline(y=kappa_eq, color='r', linestyle='--', linewidth=1.0, alpha=0.7,
               label=r'$\kappa_{\mathrm{eq}} \approx %.0f$' % kappa_eq)
    ax.axhline(y=threshold_95, color='k', linestyle=':', linewidth=1.0, alpha=0.5,
               label=r'$0.95\,\kappa_{\mathrm{eq}} \approx %.0f$' % threshold_95)
    ax.legend(loc='lower right', fontsize=14)

    # Angular velocity
    ax = axes[2]
    ax.plot(t, np.degrees(omega_true[:, 0]), 'r-', linewidth=1.5, label=r'$\omega_x$')
    ax.plot(t, np.degrees(omega_true[:, 1]), 'g-', linewidth=1.5, label=r'$\omega_y$')
    ax.plot(t, np.degrees(omega_true[:, 2]), 'b-', linewidth=1.5, label=r'$\omega_z$')
    ax.set_ylabel('Angular velocity (deg/s)')
    ax.set_xlabel('Time (s)')
    ax.set_title('True Angular Velocity (Body Frame)')
    ax.legend()
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig('fig_iso_comparison.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_iso_comparison.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_iso_comparison.pdf")

    # ========================================================================
    # Plot 2: Noise sweep (isotropic, equal accel+mag noise)
    # ========================================================================
    noise_levels = np.logspace(-5, -2, 8)
    rmse_zeta_sweep = []
    rmse_mahony_sweep = []
    rmse_madgwick_sweep = []
    rmse_mekf_sweep = []

    for sigma_g2 in noise_levels:
        np.random.seed(seed)
        _, q_t, omega_t = generate_trajectory(duration, dt)
        om_m, ac_m, mg_m, gw, mw = simulate_sensors(
            t, q_t, omega_t, sigma_g2, accel_noise_std, mag_noise_std
        )

        print(f"  Iso noise sweep: sigma_g2={sigma_g2:.1e} ({list(noise_levels).index(sigma_g2)+1}/{len(noise_levels)})", flush=True)
        tuned_s = tune_filters(
            t, q_t, om_m, ac_m, mg_m, gw, mw,
            accel_noise_std, mag_noise_std, sigma_g2
        )
        ks_opt = tuned_s['kappa_scale']
        kp_opt, ki_opt, wm_mah_opt = (tuned_s['kp'], tuned_s['ki'],
                                      tuned_s['w_mag_mahony'])
        beta_opt, wm_mad_opt = tuned_s['beta'], tuned_s['w_mag_madgwick']
        rs_opt = tuned_s['r_scale']

        ez, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'zeta', {'kappa_scale': ks_opt},
                           accel_noise_std, mag_noise_std, sigma_g2)
        em, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'mahony', {'kp': kp_opt, 'ki': ki_opt,
                                      'w_mag': wm_mah_opt},
                           accel_noise_std, mag_noise_std, sigma_g2)
        ed, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'madgwick', {'beta': beta_opt,
                                        'w_mag': wm_mad_opt},
                           accel_noise_std, mag_noise_std, sigma_g2)
        ek, _ = run_filter(t, q_t, om_m, ac_m, mg_m, gw, mw,
                           'mekf', {'r_scale': rs_opt},
                           accel_noise_std, mag_noise_std, sigma_g2)

        rmse_zeta_sweep.append(np.sqrt(np.mean(ez[100:]**2)))
        rmse_mahony_sweep.append(np.sqrt(np.mean(em[100:]**2)))
        rmse_madgwick_sweep.append(np.sqrt(np.mean(ed[100:]**2)))
        rmse_mekf_sweep.append(np.sqrt(np.mean(ek[100:]**2)))

    fig, ax = plt.subplots(1, 1, figsize=(8, 5))
    ax.loglog(noise_levels, rmse_zeta_sweep, 'b-o', label='Zeta filter')
    ax.loglog(noise_levels, rmse_mahony_sweep, 'r-s', label='Mahony filter')
    ax.loglog(noise_levels, rmse_madgwick_sweep, 'm-d', label='Madgwick filter')
    ax.loglog(noise_levels, rmse_mekf_sweep, 'g-^', label='MEKF')
    ax.set_xlabel(r'Gyroscope noise intensity $\sigma_g^2$ (rad$^2$/s)')
    ax.set_ylabel('RMSE (deg)')
    ax.set_title(r'Accuracy vs. Gyroscope Noise (Isotropic $\sigma_a = \sigma_m = %.2f$)' % obs_noise_std)
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_iso_noise_sweep.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_iso_noise_sweep.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_iso_noise_sweep.pdf")

    # Cache raw data
    np.savez('cache_isotropic.npz',
             t=t, err_zeta=err_zeta, err_mahony=err_mahony, err_madgwick=err_madgwick,
             err_mekf=err_mekf, concentration=concentration, omega_true=omega_true,
             kappa_obs=kappa_obs, gyro_noise_intensity=gyro_noise_intensity, dt=dt,
             obs_noise_std=obs_noise_std,
             noise_levels=noise_levels,
             rmse_zeta_sweep=rmse_zeta_sweep, rmse_mahony_sweep=rmse_mahony_sweep,
             rmse_madgwick_sweep=rmse_madgwick_sweep, rmse_mekf_sweep=rmse_mekf_sweep)
    print("Cached: cache_isotropic.npz")

    print("\nIsotropic simulation done.")


def run_flip_test(duration=30.0, dt=0.01, t_flip=15.0, gyro_noise_intensity=1e-4,
                  accel_noise_std=0.002, mag_noise_std=0.03, seed=42):
    """Settled-filter 180-degree flip test.

    Complements the wrong-initialization experiment: all four filters first
    track normally for t_flip seconds and settle at their certainty
    equilibria; then the TRUE attitude is flipped 180 degrees in the world
    frame (q_true -> q_flip x q_true) without any gyroscope transient -- the
    body rates remain valid for the flipped trajectory, so the gyro is blind
    to the jump while accelerometer and magnetometer report the new attitude.
    Every filter is thus confidently wrong by 180 degrees.

    Tuned parameters are read from cache_anisotropic.npz (run the
    'anisotropic' target first). Produces the two-panel fig_convergence
    (top: weak-prior recovery from cache, bottom: settled flip) and
    cache_flip.npz.
    """
    cache = np.load('cache_anisotropic.npz')
    # Baseline anisotropic 2-DOF winners (gain + magnetometer weight
    # protocol), as in check_convergence_multi.py; cache overrides if the
    # tuned keys are present
    best_kappa_scale = 1.0  # theory value; kappa_obs = 4*lambda_min(F)
    best_kp, best_ki, best_beta, best_r_scale = 30.08, 0.0, 0.180, 1.22
    best_wm_mah, best_wm_mad = 0.10, 0.03
    if 'tuned_kp' in cache:
        best_kappa_scale = float(cache['tuned_kappa_scale'])
        best_kp = float(cache['tuned_kp'])
        best_ki = float(cache['tuned_ki'])
        best_beta = float(cache['tuned_beta'])
        best_r_scale = float(cache['tuned_rscale'])
        best_wm_mah = float(cache['tuned_wm_mahony'])
        best_wm_mad = float(cache['tuned_wm_madgwick'])

    np.random.seed(seed + 1)  # fresh noise realization, same statistics
    t, q_true, omega_true = generate_trajectory(duration, dt)
    N = len(t)
    i_flip = int(round(t_flip / dt))

    # World-frame flip about the same axis as the wrong-initialization test
    q_flip = quat_from_axis_angle(np.array([1, 1, 0]) / np.sqrt(2), np.pi)
    q_comp = q_true.copy()
    for i in range(i_flip, N):
        q_comp[i] = quat_normalize(quat_mult(q_flip, q_true[i]))

    # Sensors from the composite truth: gyro sees the (unchanged) body rates,
    # accel/mag report the flipped attitude from t_flip on
    omega_meas, accel_meas, mag_meas, gravity_world, mag_world = simulate_sensors(
        t, q_comp, omega_true, gyro_noise_intensity, accel_noise_std, mag_noise_std
    )

    w_accel = 1.0 / accel_noise_std**2
    w_mag = 1.0 / mag_noise_std**2

    alpha = 2.0 / 3.0
    kappa_obs_nom = best_kappa_scale * kappa_obs_fisher(
        [gravity_world, mag_world], [w_accel, w_mag])
    kappa_eq = np.sqrt(kappa_obs_nom / (alpha * gyro_noise_intensity * dt))
    rho_eq = kappa_obs_nom / kappa_eq

    # Theory prediction: iterate the exact per-cycle maps from the cut locus
    # (90 deg in quaternion space) at equilibrium concentration until the
    # attitude error re-enters the 2-degree band (1 deg in quaternion space)
    theta = np.pi / 2
    kappa_pred = kappa_eq
    n_pred = 0
    band_q = np.radians(2.0) / 2  # 2 deg attitude = 1 deg quaternion
    while theta > band_q and n_pred < 100000:
        kappa_pred = kappa_pred / (1.0 + alpha * gyro_noise_intensity * kappa_pred * dt)
        rho = kappa_obs_nom / kappa_pred
        theta_new = np.arctan2(np.sin(theta), np.cos(theta) + rho)
        kappa_pred = np.sqrt(kappa_pred**2 + kappa_obs_nom**2
                             + 2 * kappa_pred * kappa_obs_nom * np.cos(theta_new))
        theta = theta_new
        n_pred += 1
    t_pred = n_pred * dt

    print(f"Flip test: flip at t={t_flip}s, axis (1,1,0)/sqrt(2), world frame")
    print(f"  kappa_obs={kappa_obs_nom:.1f}, kappa_eq={kappa_eq:.0f}, "
          f"rho_eq={rho_eq:.4f}")
    print(f"  Theory: {n_pred} updates = {t_pred:.2f}s to the 2-degree band")

    # Run all four filters, correctly initialized, through settle + flip
    zeta_f = ZetaFilter(sigma_g_sq=gyro_noise_intensity)
    mahony_f = MahonyFilter(kp=best_kp, ki=best_ki, w_mag=best_wm_mah)
    madgwick_f = MadgwickFilter(beta=best_beta, w_mag=best_wm_mad)
    mekf_f = MEKFFilter(sigma_g_sq=gyro_noise_intensity,
                        sigma_a=accel_noise_std * np.sqrt(best_r_scale),
                        sigma_m=mag_noise_std * np.sqrt(best_r_scale))

    err_zeta_f = np.zeros(N)
    err_mahony_f = np.zeros(N)
    err_madgwick_f = np.zeros(N)
    err_mekf_f = np.zeros(N)
    conc_f = np.zeros(N)

    for i in range(N):
        if i > 0:
            zeta_f.predict(omega_meas[i], dt)
        q_quest = quest(
            [accel_meas[i], mag_meas[i]],
            [gravity_world, mag_world],
            [w_accel, w_mag]
        )
        kobs_i = best_kappa_scale * kappa_obs_fisher(
            [accel_meas[i], mag_meas[i]], [w_accel, w_mag])
        zeta_f.update(kobs_i * q_quest)

        mahony_f.update(omega_meas[i], accel_meas[i], mag_meas[i],
                        gravity_world, mag_world, dt)
        madgwick_f.update(omega_meas[i], accel_meas[i], mag_meas[i],
                          gravity_world, mag_world, dt)
        mekf_f.update(omega_meas[i], accel_meas[i], mag_meas[i],
                      gravity_world, mag_world, dt)

        err_zeta_f[i] = np.degrees(quat_error_angle(q_comp[i], zeta_f.get_quaternion()))
        err_mahony_f[i] = np.degrees(quat_error_angle(q_comp[i], mahony_f.get_quaternion()))
        err_madgwick_f[i] = np.degrees(quat_error_angle(q_comp[i], madgwick_f.get_quaternion()))
        err_mekf_f[i] = np.degrees(quat_error_angle(q_comp[i], mekf_f.get_quaternion()))
        conc_f[i] = zeta_f.get_concentration()

    # Recovery time: last exit from the 2-degree band after the flip
    def recovery_time(err):
        above = np.where(err[i_flip:] >= 2.0)[0]
        if len(above) == 0:
            return 0.0
        if above[-1] == N - 1 - i_flip:
            return np.inf  # never recovered
        return t[i_flip + above[-1] + 1] - t_flip

    rec = {name: recovery_time(e) for name, e in
           [('Zeta', err_zeta_f), ('Mahony', err_mahony_f),
            ('Madgwick', err_madgwick_f), ('MEKF', err_mekf_f)]}
    print("  Measured recovery to the 2-degree band:")
    for name, r in rec.items():
        print(f"    {name:9s} {r:.2f} s")
    print(f"  Zeta concentration through the transient: "
          f"min={conc_f[i_flip:].min():.0f}, max={conc_f[i_flip:].max():.0f} "
          f"(kappa_eq={kappa_eq:.0f})")

    # Two-panel figure: weak-prior recovery (from cache) + settled flip
    err_zeta_conv = cache['err_zeta_conv']
    err_mahony_conv = cache['err_mahony_conv']
    err_madgwick_conv = cache['err_madgwick_conv']
    err_mekf_conv = cache['err_mekf_conv']
    t_conv = cache['t']

    fig, axes = plt.subplots(2, 1, figsize=(10, 8))

    ax = axes[0]
    ax.plot(t_conv, err_zeta_conv, 'b-', linewidth=1.5, label='Zeta filter')
    ax.plot(t_conv, err_mahony_conv, 'r-', linewidth=1.5, label='Mahony filter')
    ax.plot(t_conv, err_madgwick_conv, 'm-', linewidth=1.5, label='Madgwick filter')
    ax.plot(t_conv, err_mekf_conv, 'g-', linewidth=1.5, label='MEKF')
    ax.set_ylabel('Angular error (deg)')
    ax.set_title('(a) 180° wrong initialization at 1% equilibrium certainty')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    ax = axes[1]
    ax.plot(t, err_zeta_f, 'b-', linewidth=1.5, label='Zeta filter')
    ax.plot(t, err_mahony_f, 'r-', linewidth=1.5, label='Mahony filter')
    ax.plot(t, err_madgwick_f, 'm-', linewidth=1.5, label='Madgwick filter')
    ax.plot(t, err_mekf_f, 'g-', linewidth=1.5, label='MEKF')
    ax.axvline(x=t_flip, color='k', linestyle='--', linewidth=1.0, alpha=0.6)
    ax.text(t_flip + 0.2, 0.02, '180° flip', fontsize=10)
    ax.set_ylabel('Angular error (deg)')
    ax.set_xlabel('Time (s)')
    ax.set_title('(b) 180° flip of the true attitude at t = 15 s, filters settled')
    ax.set_yscale('log')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_convergence.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_convergence.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_convergence.pdf")

    np.savez('cache_flip.npz',
             t=t, t_flip=t_flip, err_zeta=err_zeta_f, err_mahony=err_mahony_f,
             err_madgwick=err_madgwick_f, err_mekf=err_mekf_f,
             concentration=conc_f, kappa_obs=kappa_obs_nom, kappa_eq=kappa_eq,
             rho_eq=rho_eq, n_pred=n_pred, t_pred=t_pred,
             rec_zeta=rec['Zeta'], rec_mahony=rec['Mahony'],
             rec_madgwick=rec['Madgwick'], rec_mekf=rec['MEKF'])
    print("Cached: cache_flip.npz")


def plot_bessel_validation():
    """Plot exact Bessel ratio vs asymptotic approximation for S^3."""
    from scipy.special import ive  # exponentially scaled to avoid overflow

    kappa_range = np.logspace(-1, 3, 500)
    p = 4  # S^3

    # Use ive (exponentially scaled): ive(v,z) = iv(v,z) * exp(-|z|)
    # Ratio ive(a,z)/ive(b,z) = iv(a,z)/iv(b,z) — scaling cancels
    A_exact = ive(p/2, kappa_range) / ive(p/2 - 1, kappa_range)

    # Analytical derivative using Bessel recurrence:
    # A_p = I_v / I_{v-1}  where v = p/2
    # A'_p = d/dk [I_v/I_{v-1}] = (I'_v * I_{v-1} - I_v * I'_{v-1}) / I_{v-1}^2
    # Using I'_v(k) = I_{v-1}(k) - (v/k)*I_v(k)
    v = p / 2
    Iv = ive(v, kappa_range)
    Ivm1 = ive(v - 1, kappa_range)
    Ivp1 = ive(v + 1, kappa_range)
    # I'_v = I_{v-1} - v/k * I_v  (but with ive scaling, need I_{v+1} recurrence)
    # Simpler: use I'_v(k) = 0.5*(I_{v-1}(k) + I_{v+1}(k)) for ive
    # Actually for ive: ive'_v isn't simple. Use central differences with larger dk.
    dk = kappa_range * 1e-5 + 1e-8  # relative step size
    A_plus = ive(v, kappa_range + dk) / ive(v - 1, kappa_range + dk)
    A_minus = ive(v, kappa_range - dk) / ive(v - 1, kappa_range - dk)
    A_prime_exact = (A_plus - A_minus) / (2 * dk)

    ratio_exact = A_exact / A_prime_exact

    alpha = 2.0 / (p - 1)  # = 2/3 for S^3
    ratio_asymptotic = alpha * kappa_range**2  # = (2/3) * kappa^2

    rel_error = np.abs(ratio_exact - ratio_asymptotic) / ratio_asymptotic

    fig, axes = plt.subplots(2, 1, figsize=(8, 7))

    ax = axes[0]
    ax.loglog(kappa_range, ratio_exact, 'b-', linewidth=1.5, label=r'Exact $A_p/A_p^\prime$')
    ax.loglog(kappa_range, ratio_asymptotic, 'r--', linewidth=1.5, label=r'Asymptotic $\frac{2}{p-1}\kappa^2 = \frac{2}{3}\kappa^2$')
    ax.set_xlabel(r'Concentration $\kappa$')
    ax.set_ylabel(r'$A_p(\kappa) / A_p^\prime(\kappa)$')
    ax.set_title(r'Bessel Ratio vs. Asymptotic Approximation ($S^3$, $p=4$)')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    ax = axes[1]
    ax.loglog(kappa_range, rel_error * 100, 'k-', linewidth=1.0)
    ax.axhline(y=1, color='r', linestyle='--', linewidth=1.5, alpha=0.7, label='1% error')
    # Search from kappa>=20 to skip the local dip near kappa~2
    start_idx = np.searchsorted(kappa_range, 20)
    below_1pct = np.where(rel_error[start_idx:] < 0.01)[0]
    if len(below_1pct) > 0:
        k_crossover = kappa_range[start_idx + below_1pct[0]]
        ax.axvline(x=k_crossover, color='gray', linestyle=':', linewidth=1.5)
        ax.annotate(f'$\\kappa = {k_crossover:.0f}$',
                    xy=(k_crossover, 1), xytext=(k_crossover * 3, 5),
                    arrowprops=dict(arrowstyle='->', color='black', alpha=0.7),
                    fontsize=14)
    ax.set_xlabel(r'Concentration $\kappa$')
    ax.set_ylabel('Relative error (%)')
    ax.set_title('Approximation Error')
    ax.legend()
    ax.grid(True, alpha=0.3, which='both')

    plt.tight_layout()
    plt.savefig('fig_bessel_approx.pdf', dpi=150, bbox_inches='tight')
    plt.savefig('fig_bessel_approx.png', dpi=150, bbox_inches='tight')
    print("Saved: fig_bessel_approx.pdf")


if __name__ == '__main__':
    import sys
    if len(sys.argv) > 1:
        target = sys.argv[1]
        if target == 'bessel':
            plot_bessel_validation()
        elif target == 'anisotropic':
            run_simulation()
        elif target == 'isotropic':
            run_isotropic_simulation()
        elif target == 'flip':
            run_flip_test()
        elif target == 'all':
            run_simulation()
            run_isotropic_simulation()
            plot_bessel_validation()
        else:
            print(f"Unknown target: {target}")
            print("Usage: run.py [all|anisotropic|isotropic|flip|bessel]")
    else:
        run_simulation()
        run_isotropic_simulation()
        plot_bessel_validation()
