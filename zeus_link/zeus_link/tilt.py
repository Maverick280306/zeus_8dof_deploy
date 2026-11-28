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
