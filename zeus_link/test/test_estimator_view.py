"""
What the GUI shows of the estimator (estimator_view.py).

What a failure here would mean on the robot: the page reads a height of
-294 km or a velocity of thousands of m/s off a robot with no foot down, and
the operator goes hunting for a broken estimator that is only idle - or the
height drifts away with the world frame while the robot stands still, and
reads as the legs sinking.
"""

import math
from types import SimpleNamespace

import pytest

from zeus_link import nexus_proto as P
from zeus_link.estimator_view import (estimator_panel, feet_above_lower,
                                      height_above_lower_foot, pitch_roll_1dp)


def _state(status, pelvis_z, foot_z, vel=(0.0, 0.0, 0.0), quat=(1.0, 0.0, 0.0, 0.0)):
    return SimpleNamespace(fused_valid=status, pelvis_z=pelvis_z, foot_z=list(foot_z),
                           vel_hdg=list(vel), quat=list(quat))


def test_height_is_the_imu_above_the_lower_foot():
    # foot_z is right, left. The IMU is 0.79 m over the left foot, which is
    # 5 cm lower than the right.
    p = estimator_panel(_state(P.FUSION_OK, 12.34, (11.60, 11.55)))
    assert p["height"] == pytest.approx(0.79)
    assert p["feet_above"] == pytest.approx([0.05, 0.0])


def test_the_world_frame_drifting_does_not_move_the_height():
    # The same robot after the estimator's world has drifted 100 m down: every
    # absolute number changed, and nothing the page shows may.
    still = estimator_panel(_state(P.FUSION_CONVERGING, 0.80, (0.02, 0.01)))
    drifted = estimator_panel(_state(P.FUSION_CONVERGING, -99.20, (-99.98, -99.99)))
    assert drifted["height"] == pytest.approx(still["height"]) == pytest.approx(0.79)
    assert drifted["feet_above"] == pytest.approx(still["feet_above"])


def test_invalid_shows_none_of_the_estimator_s_numbers():
    # 2026-12-06: 509 s with no switch closed, the filter integrating the IMU
    # alone. Every one of these was on the page.
    tipped = (math.cos(math.radians(42.5)), 0.0, math.sin(math.radians(42.5)), 0.0)   # 85 deg
    p = estimator_panel(_state(P.FUSION_INVALID, -294688.0, (-294688.8, -294688.7),
                               vel=(-3259.0, 12.0, 4.0), quat=tipped))
    assert p["shown"] is False and p["ok"] is False
    assert p["fused_valid"] == P.FUSION_INVALID
    assert p["height"] is None
    assert p["vel"] == [None, None, None]
    assert p["est_tilt"] is None
    assert p["feet_above"] == [None, None]


def test_converging_is_shown_but_not_ok():
    # Running with a foot down, not settled yet: worth seeing, not worth arming on.
    p = estimator_panel(_state(P.FUSION_CONVERGING, 0.80, (0.0, 0.01), vel=(0.01, -0.02, 0.0)))
    assert p["shown"] is True and p["ok"] is False
    assert p["height"] == pytest.approx(0.80)
    assert p["vel"] == pytest.approx([0.01, -0.02, 0.0])


def test_velocity_keeps_the_board_s_order_lateral_forward_up():
    p = estimator_panel(_state(P.FUSION_OK, 0.8, (0.0, 0.0), vel=(0.1, 0.5, -0.02)))
    assert p["vel"] == pytest.approx([0.1, 0.5, -0.02])


def test_the_estimator_tilt_is_its_quaternion_s_pitch_and_roll():
    # 10 deg nose down, a rotation about +Y: pitch +10, roll 0 (tilt.py).
    h = math.radians(10) / 2
    p = estimator_panel(_state(P.FUSION_OK, 0.8, (0.0, 0.0), quat=(math.cos(h), 0.0, math.sin(h), 0.0)))
    assert p["est_tilt"] == pytest.approx([10.0, 0.0])


def test_a_foot_the_board_could_not_compute():
    # A leg with unreadable joints reports NaN (fusion.c): measure from the
    # foot that is known, and show the other as unknown - never as 0.
    nan = float("nan")
    assert height_above_lower_foot(0.80, (nan, 0.02)) == pytest.approx(0.78)
    assert feet_above_lower((nan, 0.02)) == [None, 0.0]
    assert height_above_lower_foot(0.80, (nan, nan)) is None
    assert feet_above_lower((nan, nan)) == [None, None]
    assert estimator_panel(_state(P.FUSION_OK, 0.80, (nan, nan)))["height"] is None


def test_pitch_roll_rounds_and_hides_what_is_not_a_number():
    assert pitch_roll_1dp((1.234, -0.06)) == [1.2, -0.1]
    assert pitch_roll_1dp((float("nan"), 2.0)) == [None, 2.0]
