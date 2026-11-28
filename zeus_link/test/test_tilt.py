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
