"""
The board's picture -> the policy's observation, the command back, and the guards.

What a failure here would mean on the robot, case by case below. The worst ones are a joint
driven the wrong way (a sign), a floor that drifts out from under the policy (the height), and a
guard that lets a robot walk from a state the policy never started from.
"""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from zeus_control_interface import config as C
from zeus_control_interface import obs_adapter as OA
from zeus_control_interface.obs_adapter import Guards, ObsAdapter
from zeus_control_interface.policy_runtime import Policy, bundle_dir

DEG = math.pi / 180.0
STAND_BOARD = np.array([-0.2, 0.0, 0.4, -0.2, -0.2, 0.0, 0.4, -0.2])


@pytest.fixture()
def ad():
    return ObsAdapter(Policy(bundle_dir()))


def state(**kw):
    """A robot standing still at the policy's pose, level, on both feet, in policy mode."""
    s = dict(stream_flags=OA.STREAM_GAIT_LIVE | OA.STREAM_HOLD | OA.STREAM_POLICY, fused_valid=2,
             fk_valid=3, health=0, quat=[1.0, 0.0, 0.0, 0.0], gyro=[0.0, 0.0, 0.0],
             vel_hdg=[0.0, 0.0, 0.0], joint_pos=STAND_BOARD.copy(), joint_vel=np.zeros(8),
             contact=[1.0, 1.0], foot_z=[0.0, 0.0], pelvis_z=0.77, phase=0.0, spring_angle=np.zeros(4),
             imu_accel=[0.0, 0.0, 9.81],
             ref_angle=STAND_BOARD.copy())
    s.update(kw)
    return SimpleNamespace(**s)


def quat_about(axis, deg):
    h = math.radians(deg) / 2.0
    v = np.asarray(axis, dtype=float) * math.sin(h)
    return [math.cos(h), *v]


# ---- signs: the one that drives a leg the wrong way ---------------------------------------------

def test_every_joint_moves_the_way_the_policy_means():
    # The board's convention (zeus.urdf): hip pitch + = leg BACK, knee + = bent, ankle + = toes
    # DOWN, hip roll + = foot to the robot's LEFT. The policy's: hip pitch + = leg FORWARD, knee - =
    # bent, ankle + = toes UP, hip roll + = foot INWARD. So, per joint, policy = sign * board:
    want = {"L_hip_pitch": -1, "L_hip_roll": -1, "L_knee_pitch": -1, "L_ankle_pitch": -1,
            "R_hip_pitch": -1, "R_hip_roll": +1, "R_knee_pitch": -1, "R_ankle_pitch": -1}
    for n, s in want.items():
        assert C.BOARD_MAP[n][1] == s, (n, C.BOARD_MAP[n])
    # and the index is the board's own NEXUS_J_* slot for that joint
    assert [C.BOARD_MAP[n][0] for n in C.SIM_JOINTS] == list(range(8))


def test_the_policy_s_standing_pose_is_the_board_s(ad):
    # The board's g_policy_stand_turns (stm32_zeuss robot_config.c) holds hip pitch -0.2, knee
    # +0.4, ankle -0.2 rad: thigh forward, knee bent, toes up - the policy's stand_qpos exactly.
    assert ad.joints_to_board(ad.policy.stand) == pytest.approx(STAND_BOARD)
    assert C.BOARD_STAND_RAD == pytest.approx(STAND_BOARD)


def test_board_and_policy_joint_maps_round_trip(ad):
    rng = np.random.default_rng(0)
    for _ in range(20):
        q = rng.normal(0, 0.5, 8)
        assert ad.joints_to_sim(ad.joints_to_board(q)) == pytest.approx(q)


def test_the_constants_this_module_repeats_are_the_protocol_s():
    from zeus_link import nexus_proto as P
    assert OA.STREAM_GAIT_LIVE == P.STREAM_GAIT_LIVE
    assert OA.STREAM_HOLD == P.STREAM_HOLD
    assert OA.STREAM_POLICY == P.STREAM_POLICY
    assert OA.FUSION_OK == P.FUSION_OK
    assert [C.BOARD_NAMES[n] for n in C.SIM_JOINTS] == list(P.JOINT_NAMES)


# ---- the observation ----------------------------------------------------------------------------

def test_a_robot_standing_still_reads_as_training_s_start(ad):
    ad.arm([1.0, 0.0, 0.0, 0.0])
    o = ad.build(state())
    assert o[0:3] == pytest.approx([0.0, 0.0, -1.0])             # gravity straight down
    assert o[6:14] == pytest.approx(ad.policy.stand)             # joints, policy convention
    assert o[22:30] == pytest.approx(np.zeros(8))                # filter at rest
    assert o[30] == C.V_CMD
    assert o[31:33] == pytest.approx([0.0, 1.0])                 # phase 0
    assert o[33:35] == pytest.approx([1.0, 1.0])                 # both feet down
    # hip centre above the floor: the IMU 0.77 m up, 59.6 mm above the hip centre
    assert o[35] == pytest.approx(0.77 - C.IMU_IN_BASE[2])
    assert o[36:38] == pytest.approx([0.0, 0.0])


def test_the_estimator_s_drifting_world_does_not_move_the_floor(ad):
    # Absolute height is unobservable, so the estimator's world drifts step by step (7 cm low
    # after 6 s of the last policy's simulated walk). The lower foot is the floor: shifting the
    # whole world by 0.25 m must change nothing the policy sees. This policy's training spread on
    # height is 1.2 cm - a drift of centimetres would be several standard deviations.
    ad.arm([1.0, 0.0, 0.0, 0.0])
    a = ad.build(state(pelvis_z=0.77, foot_z=[0.0, 0.003]))
    ad.arm([1.0, 0.0, 0.0, 0.0])
    b = ad.build(state(pelvis_z=0.52, foot_z=[-0.25, -0.247]))
    assert a[35] == pytest.approx(b[35])
    assert a[35] == pytest.approx(0.77 - C.IMU_IN_BASE[2])      # measured from the LOWER foot


def test_a_foot_rocked_off_its_switch_is_still_down(ad):
    # The centre switch opens when a foot rocks onto its heel or toe; training's contact is "any
    # part of the sole touches". A foot within 8 mm of the lower one is down. foot_z is RIGHT,
    # LEFT; contact is LEFT, RIGHT - a swap here is the wrong foot reported.
    ad.arm([1.0, 0.0, 0.0, 0.0])
    o = ad.build(state(contact=[0.0, 0.0], foot_z=[0.004, 0.0]))
    assert o[33:35] == pytest.approx([1.0, 1.0])
    o = ad.build(state(contact=[0.0, 1.0], foot_z=[0.0, 0.06]))      # LEFT foot 6 cm up: swing
    assert o[33:35] == pytest.approx([0.0, 1.0])
    o = ad.build(state(contact=[1.0, 0.0], foot_z=[0.06, 0.0]))      # RIGHT foot 6 cm up
    assert o[33:35] == pytest.approx([1.0, 0.0])
    o = ad.build(state(contact=[1.0, 1.0], foot_z=[0.06, 0.0]))      # a closed switch is believed
    assert o[33:35] == pytest.approx([1.0, 1.0])


def test_forward_and_left_velocity_land_where_training_put_them(ad):
    # vel_hdg is (lateral, forward, up), lateral positive to the LEFT (fusion.c). Training's base
    # velocity is (x forward, y left) in the frame the robot faced at arming.
    ad.arm([1.0, 0.0, 0.0, 0.0])
    o = ad.build(state(vel_hdg=[0.05, 0.30, 0.0]))
    assert o[36:38] == pytest.approx([0.30, 0.05])
    # Turned 90 deg left since arming, walking ITS forward: that is the arming frame's +y.
    ad.arm([1.0, 0.0, 0.0, 0.0])
    o = ad.build(state(quat=quat_about([0, 0, 1], 90.0), vel_hdg=[0.0, 0.30, 0.0]))
    assert o[36:38] == pytest.approx([0.0, 0.30], abs=1e-9)


def test_the_hip_centre_is_not_the_imu(ad):
    # Pitching nose-down at 1 rad/s, the IMU 59.6 mm above the hips moves forward at 6 cm/s while
    # the hip centre stays put: subtract omega x r, as training measured at the hip centre.
    ad.arm([1.0, 0.0, 0.0, 0.0])
    o = ad.build(state(gyro=[0.0, 1.0, 0.0], vel_hdg=[0.0, C.IMU_IN_BASE[2], 0.0]))
    assert o[36] == pytest.approx(0.0, abs=2e-3)


def test_the_heading_at_arming_is_training_s_forward(ad):
    # Training always started facing +x. Wherever the robot faced at START, its yaw is removed.
    q = quat_about([0, 0, 1], 37.0)
    ad.arm(q)
    o = ad.build(state(quat=q))
    assert o[0:3] == pytest.approx([0.0, 0.0, -1.0])
    assert ad.tilt_deg(q) == pytest.approx(0.0, abs=1e-9)


def test_a_nose_down_torso_shows_in_gravity_the_way_training_saw_it(ad):
    # Nose down 10 deg (a rotation about +y): gravity in the body tips toward +x.
    ad.arm([1.0, 0.0, 0.0, 0.0])
    o = ad.build(state(quat=quat_about([0, 1, 0], 10.0)))
    assert o[0] == pytest.approx(math.sin(10 * DEG))
    assert o[2] == pytest.approx(-math.cos(10 * DEG))


def test_an_unreadable_leg_is_held_briefly_then_refused(ad):
    ad.arm([1.0, 0.0, 0.0, 0.0])
    assert ad.build(state()) is not None
    nan = float("nan")
    for _ in range(OA.MAX_HELD_FOOT_FRAMES):
        assert ad.build(state(foot_z=[nan, 0.0])) is not None
    assert ad.build(state(foot_z=[nan, 0.0])) is None


# ---- the command --------------------------------------------------------------------------------

def test_the_residual_makes_the_board_track_the_policy_s_target(ad):
    # In policy mode the board drives ref_angle + residual, ref_angle being the standing pose.
    rng = np.random.default_rng(1)
    for _ in range(20):
        q = rng.normal(0, 0.4, 8)
        r = ad.residual(q, STAND_BOARD)
        assert ad.joints_to_sim(STAND_BOARD + r) == pytest.approx(q)


def test_every_target_the_policy_can_send_is_a_residual_the_board_accepts(ad):
    # The policy's whole range (q_lo .. t_hi) against the standing pose, in the board's terms,
    # stays inside SAFETY_MAX_POLICY_RESIDUAL_TURNS - so the node never sends one to be refused.
    p = ad.policy
    for q in (p.q_lo, p.t_hi):
        r = ad.residual(q, STAND_BOARD)
        assert np.abs(r).max() < C.BOARD_POLICY_RESIDUAL_LIMIT_RAD


# ---- the guards ----------------------------------------------------------------------------------

def names(mask):
    return [f"fault {mask}"]


def test_a_healthy_robot_at_the_pose_may_start_and_walk(ad):
    g = Guards(ad)
    assert g.arm_blockers(state(), names) == []
    assert g.release_blockers(state()) == []


def test_start_needs_the_estimator_the_feet_and_an_upright_torso(ad):
    g = Guards(ad)
    assert any("estimator" in w for w in g.arm_blockers(state(fused_valid=0), names))
    assert any("foot height" in w for w in g.arm_blockers(state(fk_valid=1), names))
    assert any("health" in w for w in g.arm_blockers(state(health=4), names))
    assert any("tilted" in w for w in g.arm_blockers(state(quat=quat_about([1, 0, 0], 25)), names))


def test_walk_is_refused_unless_the_board_is_in_policy_mode(ad):
    # A v12 board, or one armed for the stored gait, would add the policy's targets to the
    # hard-coded gait. Nothing else may be checked first.
    g = Guards(ad)
    why = g.release_blockers(state(stream_flags=OA.STREAM_GAIT_LIVE | OA.STREAM_HOLD))
    assert len(why) == 1 and "policy mode" in why[0]


def test_walk_is_refused_on_a_board_whose_standing_pose_is_not_this_policy_s(ad):
    g = Guards(ad)
    ref = STAND_BOARD.copy()
    ref[2] += 3 * DEG
    assert any("standing pose is not" in w for w in g.release_blockers(state(ref_angle=ref)))


def test_walk_needs_both_switches_the_pose_and_upright(ad):
    g = Guards(ad)
    assert any("feet must be down" in w for w in g.release_blockers(state(contact=[1.0, 0.0])))
    pos = STAND_BOARD.copy()
    pos[0] += 6 * DEG                                     # hip 6 deg off: over the 5
    assert any("standing pose" in w for w in g.release_blockers(state(joint_pos=pos)))
    pos = STAND_BOARD.copy()
    pos[3] += 8 * DEG                                     # ankle 8 off: inside its 10
    assert g.release_blockers(state(joint_pos=pos)) == []
    assert any("leaning" in w for w in g.release_blockers(state(quat=quat_about([0, 1, 0], 16))))


def test_a_fall_is_caught_by_tilt_height_or_the_board_leaving_policy_mode(ad):
    g = Guards(ad)
    assert g.fallen(state()) is None
    assert "tilt" in g.fallen(state(quat=quat_about([0, 1, 0], 21)))
    assert "hip height" in g.fallen(state(pelvis_z=0.40))
    assert "policy mode" in g.fallen(state(stream_flags=OA.STREAM_GAIT_LIVE))


# ---- auto-level in the hold (2026-12-19) ---------------------------------------------------------
# The release refused "leaning > 3 deg" for weeks with the torso level: the legs read roll 0 in
# every hold, the IMU -7.6 .. +4. Reference: roll from the legs, pitch from the raw accelerometer. A failure here is either that again (a level robot refused) or
# the opposite and worse - a robot really leaning, made to look level, and released.

def level(ad, s, n=None):
    lv = OA.Leveler()
    why = None
    for _ in range(n or C.LEVEL_SAMPLES):
        why = lv.update(s)
    ad.R_level = lv.R_fix if lv.valid else np.eye(3)
    return lv, why


def test_a_level_robot_whose_imu_reads_12_7_deg_of_roll_is_levelled(ad):
    # 12-19: the IMU said roll -12.7, both legs 0. Verdict: corrected to 0, release allowed.
    s = state(quat=quat_about([1, 0, 0], -12.7))
    assert ad.tilt_deg(s.quat) == pytest.approx(12.7, abs=0.01)     # refused before
    lv, why = level(ad, s)
    assert why is None and lv.valid
    assert lv.info["est_roll"] == pytest.approx(-12.7, abs=0.01)
    assert ad.tilt_deg(s.quat) == pytest.approx(0.0, abs=1e-6)
    g = ad.base_rotation(s.quat).T @ np.array([0.0, 0.0, -1.0])
    assert g == pytest.approx([0.0, 0.0, -1.0], abs=1e-9)          # the policy's gravity, level
    assert Guards(ad).release_blockers(s) == []


def test_a_robot_really_leaning_is_still_refused(ad):
    # Gravity says 5 deg nose down and the estimator agrees. Verdict: no correction, and the 3 deg
    # release check still refuses - levelling must not hide a real lean.
    s = state(quat=quat_about([0, 1, 0], 5.0), imu_accel=9.81 * OA.up_from_tilt(5.0, 0.0))
    lv, why = level(ad, s)
    assert why is None and lv.info["correction_deg"] == pytest.approx(0.0, abs=0.01)
    assert lv.info["ref_pitch"] == pytest.approx(5.0, abs=0.01)
    assert ad.tilt_deg(s.quat) == pytest.approx(5.0, abs=0.01)
    assert any("leaning" in w for w in Guards(ad).release_blockers(s))


def test_the_legs_say_which_way_the_torso_rolls(ad):
    # Board hip roll + = foot to the LEFT. Both feet flat with both hip rolls at +4 deg: the torso
    # is rolled -4 about forward (left side down). An IMU agreeing needs no correction - so a wrong
    # sign here would double a real roll instead of cancelling a false one.
    j = STAND_BOARD.copy()
    j[[1, 5]] = 4.0 * DEG
    s = state(quat=quat_about([1, 0, 0], -4.0), joint_pos=j)
    lv, why = level(ad, s)
    assert why is None
    assert lv.info["ref_roll"] == pytest.approx(-4.0, abs=0.01)
    assert lv.info["correction_deg"] == pytest.approx(0.0, abs=0.01)


def test_levelling_adds_no_turn_about_vertical(ad):
    # Facing 30 deg off, IMU 6 deg rolled, legs level. Verdict: still facing 30 deg after - the
    # policy's heading frame is taken from this rotation at release.
    a, b = quat_about([0, 0, 1], 30.0), quat_about([1, 0, 0], -6.0)    # yaw, then roll in the body
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    s = state(quat=[w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                    w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2])
    level(ad, s)
    R = ad.base_rotation(s.quat)
    assert ad.tilt_deg(s.quat) == pytest.approx(0.0, abs=1e-6)
    assert math.degrees(OA.yaw_of(R)) == pytest.approx(30.0, abs=0.01)


def test_hip_rolls_that_disagree_are_not_a_reference(ad):
    # Left says roll 0, right -4: one sole is not flat. Verdict: no correction, and it says so.
    j = STAND_BOARD.copy()
    j[5] += 4.0 * DEG
    s = state(quat=quat_about([1, 0, 0], -6.0), joint_pos=j)
    lv, why = level(ad, s)
    assert not lv.valid and "hip rolls disagree" in why
    assert np.array_equal(ad.R_level, np.eye(3))


def test_an_imu_twenty_degrees_off_the_legs_is_a_loose_imu_not_a_correction(ad):
    s = state(quat=quat_about([1, 0, 0], -20.0))
    lv, why = level(ad, s)
    assert not lv.valid and "IMU loose" in why.replace("the IMU loose", "IMU loose")
    assert np.array_equal(lv.R_fix, np.eye(3))


def test_it_levels_only_when_still_and_on_both_feet(ad):
    lv, why = level(ad, state(quat=quat_about([1, 0, 0], -6.0), gyro=[0.3, 0.0, 0.0]))
    assert not lv.valid and "still" in why
    lv, why = level(ad, state(quat=quat_about([1, 0, 0], -6.0), contact=[1.0, 0.0]))
    assert not lv.valid and "both feet" in why
    lv = OA.Leveler()                                   # half a window: not yet
    for _ in range(C.LEVEL_SAMPLES // 2):
        why = lv.update(state(quat=quat_about([1, 0, 0], -6.0)))
    assert not lv.valid and "levelling" in why


def test_the_correction_survives_arming(ad):
    # arm() resets the adapter at release; the correction must carry into the walk.
    s = state(quat=quat_about([1, 0, 0], -8.0))
    level(ad, s)
    ad.arm(s.quat)
    assert ad.tilt_deg(s.quat) == pytest.approx(0.0, abs=1e-6)


def test_the_legs_formula_is_zeus_link_s():
    tilt = pytest.importorskip("zeus_link.tilt")
    rng = np.random.default_rng(3)
    for _ in range(20):
        j, sp = rng.normal(0, 0.3, 8), rng.normal(0, 0.05, 4)
        a, b = OA.legs_tilt(j, sp), tilt.legs_tilt(j, sp)
        for side in ("left", "right"):
            assert a[side] == pytest.approx(b[side], abs=1e-9)


def test_a_sway_or_a_switch_flicker_does_not_restart_it(ad):
    # The replay of 47 holds: restarting on every bad tick, almost none ever levelled. Verdict: a
    # bad tick is skipped, and a correction once found stands through later bad ticks.
    lv = OA.Leveler()
    good = state(quat=quat_about([1, 0, 0], -8.0))
    bad = state(quat=quat_about([1, 0, 0], -8.0), gyro=[0.5, 0.0, 0.0])
    for k in range(2 * C.LEVEL_SAMPLES):
        lv.update(bad if k % 3 == 0 else good)
    assert lv.valid
    for _ in range(50):
        assert lv.update(bad) is None
    ad.R_level = lv.R_fix
    assert ad.tilt_deg(good.quat) == pytest.approx(0.0, abs=1e-6)
