"""
What the live 3D view and the attitude indicator are told, and the model they draw.

What a failure would mean: the horizon on the GUI shows a lean the walk check
does not see (or hides one it does), so the operator and the robot disagree
about whether it may walk; or the 3D robot's legs do not move because a joint
name on the wire no longer matches the URDF.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from zeus_link import web_model
from zeus_link.nexus_proto import FUSION_INVALID, FUSION_OK, JOINT_NAMES, SPRING_NAMES
from zeus_link.pose_view import display_tilt, level_offset, pose_frame

LEVEL = {"est_pitch": 1.0, "est_roll": -12.0, "ref_pitch": 0.5, "ref_roll": 0.2,
         "correction_deg": 12.2}


def test_the_auto_level_correction_is_shown_as_the_check_sees_it():
    # 2026-12-19: the estimator said roll -12.7 on a robot standing straight;
    # the commander levelled it against the legs. The horizon must show the
    # levelled tilt (~0), the one the 3 deg check uses - not -12.7.
    p, r, src = display_tilt((1.0, -12.0), FUSION_OK, (9.0, 9.0), LEVEL)
    assert src == "levelled"
    assert p == pytest.approx(0.5) and r == pytest.approx(0.2)


def test_a_refused_correction_is_not_applied():
    # Past 15 deg the commander refuses (loose IMU?) and applies none.
    assert level_offset(dict(LEVEL, correction_deg=20.0)) is None
    p, r, src = display_tilt((1.0, -12.0), FUSION_OK, (0, 0), dict(LEVEL, correction_deg=20.0))
    assert (p, r, src) == (1.0, -12.0, "estimator")


def test_without_the_estimator_the_imu_tilt_is_shown():
    p, r, src = display_tilt((1.0, -12.0), FUSION_INVALID, (2.0, -3.0), LEVEL)
    assert (p, r, src) == (2.0, -3.0, "imu")


def test_with_no_tilt_at_all_it_says_so():
    nan = float("nan")
    assert display_tilt(None, FUSION_INVALID, (nan, nan), None) == (0.0, 0.0, "none")


def test_a_frame_has_every_joint_and_nan_becomes_null():
    nan = float("nan")
    s = SimpleNamespace(fused_valid=FUSION_OK, joint_pos=[0.1] * 8, act_target=[nan] * 8,
                        spring_angle=[0.0] * 4, contact=[1.0, 0.0], act_torque=[0.0] * 8, seq=1234)
    f = pose_frame(s, (0.0, 0.0), (0.0, 0.0), None)
    assert len(f["q"]) == len(JOINT_NAMES) and len(f["s"]) == len(SPRING_NAMES)
    assert f["t"] == [None] * 8            # idle: no ghost robot is drawn
    assert f["c"] == [True, False]


def test_every_joint_on_the_wire_moves_a_joint_in_the_model(monkeypatch):
    # nexus3d.js poses the URDF by name: joint_pos[i] -> JOINT_NAMES[i], and
    # spring_angle[i] -> SPRING_NAMES[i] + "_spring". A renamed joint would
    # leave that leg frozen in the view with no error anywhere.
    desc = web_model.find_description()
    if desc is None:
        pytest.skip("zeus_description not found")
    tri = np.array([[[0, 0, 0], [1, 0, 0], [0, 1, 0]]], dtype=float)
    monkeypatch.setattr(web_model, "read_stl", lambda path: tri)
    h = web_model.parse_header(web_model.build(desc))
    moving = {j["name"] for j in h["joints"] if j["type"] in ("revolute", "continuous")}
    for name in JOINT_NAMES:
        assert name in moving
    for name in SPRING_NAMES:
        assert name + "_spring" in moving
    # the view puts the lower foot switch on the floor
    links = set(h["links"])
    assert {"left_contact", "right_contact"} <= links


def test_simplify_keeps_a_small_mesh_exactly_and_shrinks_a_big_one():
    rng = np.random.default_rng(0)
    # a 1x1 mm square of 2 triangles: under budget, kept as is (4 corners welded)
    sq = np.array([[[0, 0, 0], [1, 0, 0], [1, 1, 0]], [[0, 0, 0], [1, 1, 0], [0, 1, 0]]], float)
    v, f = web_model.simplify(sq, budget=10)
    assert len(v) == 4 and len(f) == 2
    # a dense random sheet over 200 mm: shrunk under the budget
    pts = rng.uniform(0, 200, (6000, 3, 3)) * [1, 1, 0]
    v, f = web_model.simplify(pts, budget=1000)
    assert 0 < len(f) <= 1000
    assert f.max() < len(v)


def test_rpy_matches_urdf_convention():
    # URDF: R = Rz(y) Ry(p) Rx(r). A pure yaw of 90 deg takes x to y.
    R = web_model.rpy_matrix(0, 0, math.pi / 2)
    assert np.allclose(R @ [1, 0, 0], [0, 1, 0])
