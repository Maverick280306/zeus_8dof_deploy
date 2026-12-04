"""
The three tilt readings the GUI puts side by side, and the measurement the
IMU levelling takes.

What a failure here would mean on the robot: the GUI says the IMU and the
legs agree while one of them is 5 deg out, and the policy starts every walk
leaning on a number nobody can check - or `zeus imu-level` records a level
from a robot that was being pushed.
"""

import math

import numpy as np
import pytest

from zeus_link import tilt


def test_accel_tilt_reads_gravity_as_the_board_reports_it():
    assert tilt.accel_tilt([0.0, 0.0, 9.81]) == pytest.approx((0.0, 0.0))
    # nose 10 deg down: world up leans toward the robot's back, so x is negative
    a = [-9.81 * math.sin(math.radians(10)), 0.0, 9.81 * math.cos(math.radians(10))]
    assert tilt.accel_tilt(a) == pytest.approx((10.0, 0.0))
    a = [0.0, 9.81 * math.sin(math.radians(4)), 9.81 * math.cos(math.radians(4))]
    assert tilt.accel_tilt(a) == pytest.approx((0.0, 4.0))


def test_estimator_tilt_matches_the_accelerometer_s_convention():
    # the same 10 deg nose-down, as a rotation about +Y
    h = math.radians(10) / 2
    assert tilt.quat_tilt([math.cos(h), 0.0, math.sin(h), 0.0]) == pytest.approx((10.0, 0.0))
    h = math.radians(4) / 2
    assert tilt.quat_tilt([math.cos(h), math.sin(h), 0.0, 0.0]) == pytest.approx((0.0, 4.0))


def test_legs_read_the_pose_held_on_2026_11_26():
    # Holding the start pose (joints in degrees, as the board reported them):
    # the URDF forward kinematics put the torso at pitch -0.7, roll 4.3 on the
    # left sole and pitch -0.7, roll 0.3 on the right. The planar sum must
    # land within a degree of that.
    deg = [21.7, -4.6, -12.3, -8.6, -21.3, -0.4, 25.7, -3.5]
    got = tilt.legs_tilt([math.radians(v) for v in deg])
    assert got["left"] == pytest.approx((-0.8, 4.6), abs=1.0)
    assert got["right"] == pytest.approx((-0.9, 0.4), abs=1.0)


def test_a_held_still_robot_is_measured_and_a_pushed_one_is_refused():
    rng = np.random.default_rng(1)
    g = np.array([-9.81 * math.sin(math.radians(5)), 0.0, 9.81 * math.cos(math.radians(5))])
    still = tilt.level_measurement(g + rng.normal(0, 0.03, (3000, 3)), rng.normal(0, 0.005, (3000, 3)))
    assert still["still"] and still["pitch_deg"] == pytest.approx(5.0, abs=0.1)
    pushed = tilt.level_measurement(g + rng.normal(0, 0.6, (3000, 3)), rng.normal(0, 0.2, (3000, 3)))
    assert not pushed["still"] and len(pushed["why_not"]) == 2
    short = tilt.level_measurement(g[None, :].repeat(100, 0), np.zeros((100, 3)))
    assert not short["still"]


# ---- ImuTilt: the stored gait's tilt stop, from the IMU alone (2026-12-05) ----

from zeus_link.tilt import ImuTilt  # noqa: E402

G = 9.81


def _feed(t, gyro, accel, seconds, rate=1000, t0=0):
    n = int(seconds * rate)
    for i in range(n):
        t.update(gyro, accel, t0 + i * (1_000_000 // rate))
    return t0 + n * (1_000_000 // rate)


def test_imu_tilt_hanging_straight_does_not_drift():
    # The night it was asked for: the robot hung 1.7 deg off vertical, the
    # estimator (no foot down) climbed past 7 deg on 0.01 rad/s of gyro bias.
    # The IMU tilt must sit at 1.7 deg for a minute with that bias - a drift
    # here is the robot stopped for a fall it is not having.
    a = [-G * math.sin(math.radians(1.7)), 0.0, G * math.cos(math.radians(1.7))]
    t = ImuTilt()
    _feed(t, [0.01, -0.006, 0.004], a, 60.0)
    assert abs(t.deg - 1.7) < 0.8
    assert t.why_blind(0, 1) is None


def test_imu_tilt_follows_a_real_fall_through_the_gyro():
    # A fall is a rotation the gyro sees at once: 30 deg in 0.5 s about the
    # pitch axis, with the accelerometer still reading 1 g up (falling bodies
    # read little else). The gyro alone must carry the tilt past 20 deg.
    t = ImuTilt()
    t0 = _feed(t, [0, 0, 0], [0, 0, G], 1.0)
    w = math.radians(30.0) / 0.5
    _feed(t, [0.0, w, 0.0], [0, 0, G], 0.5, t0=t0)
    assert t.deg > 20.0


def test_imu_tilt_settles_to_a_held_tilt():
    # Tipped and held at 30 deg: the accelerometer's answer, within 1 deg, in
    # a few time constants.
    th = math.radians(30.0)
    t = ImuTilt()
    _feed(t, [0, 0, 0], [-G * math.sin(th), 0.0, G * math.cos(th)], 5.0)
    assert abs(t.deg - 30.0) < 1.0


def test_imu_tilt_blind_without_gravity():
    # The first reading that night: an IMU sending all zeros. Zero is not
    # level, it is nothing - blind, so GAIT HOLD/WALK refuse.
    t = ImuTilt()
    _feed(t, [0, 0, 0], [0, 0, 0], 1.0)
    assert t.deg is None and "gravity" in t.why_blind(0, 1)
    t2 = ImuTilt()
    _feed(t2, [0, 0, 0], [0, 0, G], 0.1)
    assert "IMU fault" in t2.why_blind(1, 1)
