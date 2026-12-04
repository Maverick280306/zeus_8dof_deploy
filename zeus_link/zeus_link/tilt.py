"""
Three independent answers to "how is the torso tilted?", so they can be
compared at a glance, and the measurement `zeus imu-level` takes.

    imu        the accelerometer alone: still, it measures gravity, and the
               direction of gravity in the robot's frame IS the tilt. The
               board has already turned the chip's axes into the robot's
               (imu_bno085.c to_body, with g_imu_mount_R) before the packet.
    estimator  the board's filter (gyro + accelerometer + legs). Settles to
               the IMU's answer when the robot is still.
    legs       the joints alone, assuming that foot's sole is flat on level
               ground. Hip pitch, knee and ankle pitch turn about parallel
               axes, so the torso's pitch is minus their sum (springs
               included); with no ankle roll, its roll is minus that leg's
               hip roll. Exact at small angles, close enough to read at a
               glance. Only as good as the ankle zero.

When the three agree, the robot really is tilted that much. When the IMU and
the legs disagree, either the ankle zero or the IMU zero is off - and only an
outside reference (a level on the torso) says which.

All angles in degrees: pitch positive nose DOWN, roll positive about the
robot's forward axis (the URDF base_link convention the board uses).
"""

from __future__ import annotations

import math
from typing import Dict, Optional, Sequence, Tuple

import numpy as np

STILL_GYRO_DEG_S = 3.0      # a robot turning faster than this is not still
STILL_ACCEL_STD = 0.15      # m/s^2: more spread than this is a hand pushing it
# Through ROS the Pi sees far fewer than the board's 1000 a second: the first
# real run (2026-11-28) got 351 in 3 s and was refused at 500. A still robot
# averaged over 150 readings is already good to a few hundredths of a degree.
MIN_SAMPLES = 150


def accel_tilt(accel: Sequence[float]) -> Tuple[float, float]:
    """(pitch, roll) of the torso from the gravity the accelerometer reads."""
    a = np.asarray(accel, dtype=np.float64)
    n = float(np.linalg.norm(a))
    if not n or not np.all(np.isfinite(a)):
        return float("nan"), float("nan")
    g = a / n
    return (math.degrees(math.atan2(-g[0], math.hypot(g[1], g[2]))),
            math.degrees(math.atan2(g[1], g[2])))


def quat_tilt(q: Sequence[float]) -> Tuple[float, float]:
    """(pitch, roll) of the estimator's orientation, q = (w, x, y, z)."""
    w, x, y, z = (float(v) for v in q)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x)))))
    roll = math.degrees(math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y)))
    return pitch, roll


def legs_tilt(joint_pos: Sequence[float],
              spring_angle: Optional[Sequence[float]] = None) -> Dict[str, Tuple[float, float]]:
    """(pitch, roll) of the torso if each foot in turn were flat on level
    ground. Joint order: the protocol's (left hp, hr, knee, ankle, right ...);
    springs: left hip, left knee, right hip, right knee."""
    j = [float(v) for v in joint_pos]
    s = [float(v) for v in spring_angle] if spring_angle is not None else [0.0] * 4
    out = {}
    for side, (hp, hr, kn, an), (shp, skn) in (("left", (0, 1, 2, 3), (0, 1)),
                                               ("right", (4, 5, 6, 7), (2, 3))):
        pitch = -(j[hp] + j[kn] + j[an] + s[shp] + s[skn])
        out[side] = (math.degrees(pitch), math.degrees(-j[hr]))
    return out


def level_measurement(accel_rows, gyro_rows) -> dict:
    """
    What `zeus imu-level` records with the robot held truly upright: the mean
    gravity in the robot's frame as the board reports it now, the tilt it
    reads (which a correct table would read as 0/0), and whether the robot
    was still enough for that to mean anything.
    """
    a = np.asarray(accel_rows, dtype=np.float64)
    g = np.asarray(gyro_rows, dtype=np.float64)
    ok = np.all(np.isfinite(a), axis=1)
    a, g = a[ok], g[ok[:len(g)]] if len(g) == len(ok) else g
    mean = a.mean(axis=0) if len(a) else np.full(3, np.nan)
    pitch, roll = accel_tilt(mean)
    gyro_max = float(np.degrees(np.abs(g)).max()) if len(g) else float("inf")
    spread = float(a.std(axis=0).max()) if len(a) else float("inf")
    why = []
    if len(a) < MIN_SAMPLES:
        why.append(f"only {len(a)} samples - is the stack running?")
    if gyro_max > STILL_GYRO_DEG_S:
        why.append(f"turning at up to {gyro_max:.1f} deg/s - hold it still")
    if spread > STILL_ACCEL_STD:
        why.append(f"accelerometer spread {spread:.2f} m/s^2 - something is pushing it")
    return dict(gravity_body=mean.tolist(), pitch_deg=pitch, roll_deg=roll,
                samples=int(len(a)), gyro_max_deg_s=gyro_max, accel_std=spread,
                magnitude=float(np.linalg.norm(mean)), still=not why, why_not=why)


# ---- the IMU's own tilt, for the stored gait --------------------------------
#
# 2026-12-05, the builder's call: the stored gait (GAIT HOLD / GAIT WALK) is
# stopped by the IMU's tilt ALONE - not the board's estimator, which needs a
# foot switch closed to correct anything and, with the robot hanging or a
# switch dead, integrates gyro bias into a tilt that grows 0.2-0.6 deg/s
# while the robot hangs straight (measured that night: accelerometer 1.7 deg,
# estimator past 7 and climbing). Foot switches and spring encoders play no
# part in it.
#
# A complementary filter on the board's own gyro and accelerometer, already
# in the robot's frame: the "up" direction in the body is turned by the gyro
# each sample and pulled toward the measured gravity with a 1 s time constant.
# The gyro carries it through a step's jolts; the accelerometer bounds the
# drift to (gyro bias x 1 s), about half a degree. A sample whose magnitude is
# more than 3 m/s^2 off 1 g is mostly not gravity and does not pull at all.

IMU_TILT_TAU_S = 1.0
IMU_G = 9.81
IMU_ACCEL_TRUST = 3.0       # m/s^2 from 1 g beyond which a sample is not gravity
IMU_DT_MAX_S = 0.05         # a longer gap is a hole in the stream: no gyro step


class ImuTilt:
    """Torso tilt from the IMU alone. Feed every NexusState with update();
    read deg (angle from vertical), pitch_roll(), or why_blind()."""

    def __init__(self, tau_s: float = IMU_TILT_TAU_S):
        self.tau = float(tau_s)
        self.reset()

    def reset(self) -> None:
        self.up: Optional[np.ndarray] = None    # unit "up" in the body frame
        self.last_us: Optional[int] = None
        self.last_good_us: Optional[int] = None

    def update(self, gyro: Sequence[float], accel: Sequence[float], t_us: int) -> None:
        a = np.asarray(accel, dtype=np.float64)
        w = np.asarray(gyro, dtype=np.float64)
        n = float(np.linalg.norm(a)) if np.all(np.isfinite(a)) else 0.0
        good = abs(n - IMU_G) < IMU_ACCEL_TRUST
        t_us = int(t_us)
        dt = None
        if self.last_us is not None:
            dt = ((t_us - self.last_us) & 0xFFFFFFFF) * 1e-6     # 32-bit us counter
        self.last_us = t_us

        if self.up is None:
            if good:
                self.up = a / n
                self.last_good_us = t_us
            return
        if dt is not None and 0.0 < dt <= IMU_DT_MAX_S and np.all(np.isfinite(w)):
            # A world-fixed vector seen from a body turning at w: du/dt = -w x u.
            self.up = self.up - dt * np.cross(w, self.up)
        if good:
            k = min(1.0, (dt if dt and dt <= IMU_DT_MAX_S else IMU_DT_MAX_S) / self.tau)
            self.up = self.up + k * (a / n - self.up)
            self.last_good_us = t_us
        self.up = self.up / float(np.linalg.norm(self.up))

    @property
    def deg(self) -> Optional[float]:
        if self.up is None:
            return None
        return math.degrees(math.acos(max(-1.0, min(1.0, float(self.up[2])))))

    def pitch_roll(self) -> Tuple[float, float]:
        if self.up is None:
            return float("nan"), float("nan")
        return accel_tilt(self.up)

    def why_blind(self, health: int, health_imu_bit: int) -> Optional[str]:
        """None if the tilt is live; otherwise why it cannot be trusted."""
        if health & health_imu_bit:
            return "IMU fault - no tilt"
        if self.up is None:
            return "no gravity reading from the IMU yet (accelerometer reads ~0)"
        if self.last_us is not None and self.last_good_us is not None and \
                ((self.last_us - self.last_good_us) & 0xFFFFFFFF) > 2_000_000:
            return "the accelerometer has not read gravity for 2 s"
        return None
