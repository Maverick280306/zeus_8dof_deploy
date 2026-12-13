"""
BACK TO STANDING is accepted from anywhere the board can drive the legs.
"""

from zeus_link import nexus_proto as P


def test_back_to_standing_from_anywhere_the_board_can_drive():
    # What a failure would mean: the robot stuck mid-stride, holding a bad
    # start pose, or crumpled after a fall, with STOP - every joint dropped -
    # as the only way out (the operator asked for this from anywhere,
    # 2026-11-24).
    from zeus_link.precheck import return_refusal
    A, I = P.SAFETY_ARMED, P.SAFETY_IDLE
    assert return_refusal(True, A, P.STREAM_GAIT_LIVE | P.STREAM_HOLD)[0]   # hold
    assert return_refusal(True, A, P.STREAM_GAIT_LIVE | P.STREAM_RAMP)[0]   # ramp
    assert return_refusal(True, A, P.STREAM_GAIT_LIVE)[0]                   # walking
    assert return_refusal(False, I, P.STREAM_GAIT_LIVE)[0]                  # stopped: arms into it
    assert return_refusal(True, A, P.STREAM_RETURN)[0]                      # already going


def test_back_to_standing_refused_only_without_a_board_to_drive():
    from zeus_link.precheck import return_refusal
    ok, why = return_refusal(True, None, 0)
    assert not ok and "no state" in why
    ok, why = return_refusal(True, P.SAFETY_FAULT, 0)
    assert not ok and "STOP" in why


def _jam_case(err_deg, vel_deg_s, seconds, joint="right_knee_pitch"):
    import math
    from zeus_link.precheck import JamWatch
    w = JamWatch(P.JOINT_NAMES)
    i = P.JOINT_INDEX[joint]
    tgt = [0.0] * P.NUM_JOINTS
    pos = [0.0] * P.NUM_JOINTS
    vel = [0.0] * P.NUM_JOINTS
    tgt[i] = math.radians(err_deg)
    vel[i] = math.radians(vel_deg_s)
    out = None
    t = 0.0
    while t <= seconds + 1e-9:
        out = w.update(tgt, pos, vel, t) or out
        t += 0.004
    return out


def test_jam_the_right_knee_on_2026_11_24_is_caught():
    # Commanded -23, stuck at 6.8 and not moving: 30 deg off, 0 deg/s.
    why = _jam_case(30.0, 0.5, 0.35)
    assert why and "right_knee_pitch jammed" in why


def test_jam_not_tripped_by_normal_walking_or_brief_stalls():
    assert _jam_case(18.0, 0.0, 2.0) is None        # worst normal knee error, even static
    assert _jam_case(25.0, 120.0, 2.0) is None      # far off but moving: catching up
    assert _jam_case(30.0, 0.0, 0.2) is None        # stalled for less than 0.3 s
    assert _jam_case(30.0, 0.0, 2.0, joint="left_ankle_pitch") is None   # ankles: body weight


def test_jam_ignores_an_idle_drive():
    import math
    from zeus_link.precheck import JamWatch
    w = JamWatch(P.JOINT_NAMES)
    tgt = [math.nan] * P.NUM_JOINTS          # nothing commanded
    pos = [0.5] * P.NUM_JOINTS
    assert all(w.update(tgt, pos, [0.0] * P.NUM_JOINTS, t * 0.01) is None for t in range(100))


# ---- stored gait only: the tilt stop ------------------------------------------

class _S:
    """The four fields the tilt stop reads, nothing else."""
    def __init__(self, quat=(1.0, 0.0, 0.0, 0.0), health=0, fused_valid=P.FUSION_OK):
        self.quat, self.health, self.fused_valid = list(quat), health, fused_valid


def _pitched(deg):
    import math
    h = math.radians(deg) / 2.0
    return (math.cos(h), 0.0, math.sin(h), 0.0)


def test_torso_tilt_reads_the_angle_from_vertical():
    # Expected, written down first: level 0; 30 deg about the pitch axis 30;
    # 25 deg about roll 25; and a pure yaw of 90 deg still 0 - turning on the
    # spot is not falling. Wrong here, and the stored gait walks on past 20
    # deg, or stops a robot that only turned.
    import math
    from zeus_link.precheck import torso_tilt_deg
    assert abs(torso_tilt_deg((1.0, 0.0, 0.0, 0.0))) < 1e-9
    assert abs(torso_tilt_deg(_pitched(30.0)) - 30.0) < 1e-6
    h = math.radians(25.0) / 2.0
    assert abs(torso_tilt_deg((math.cos(h), math.sin(h), 0.0, 0.0)) - 25.0) < 1e-6
    h = math.radians(90.0) / 2.0
    assert abs(torso_tilt_deg((math.cos(h), 0.0, 0.0, math.sin(h)))) < 1e-6
    # Not normalised (float32 off the wire): the same angle.
    q = [2.0 * v for v in _pitched(30.0)]
    assert abs(torso_tilt_deg(q) - 30.0) < 1e-6


def test_torso_tilt_is_none_for_what_is_not_a_rotation():
    # A NaN or zero quaternion read as level would be a stop that never fires.
    from zeus_link.precheck import torso_tilt_deg
    assert torso_tilt_deg((float("nan"), 0.0, 0.0, 0.0)) is None
    assert torso_tilt_deg((0.0, 0.0, 0.0, 0.0)) is None


def test_tilt_stop_refuses_only_when_it_cannot_see():
    # The stored gait's ONE condition: the stop must work. An IMU fault, or the
    # estimator not running (quaternion stuck at identity = "level" while the
    # robot falls), is blind. CONVERGING has a real attitude, and the feet,
    # pose and health of the drives are deliberately not this function's
    # business - the builder asked for no start conditions.
    from zeus_link.precheck import tilt_stop_blind
    assert tilt_stop_blind(_S()) is None
    assert tilt_stop_blind(_S(fused_valid=P.FUSION_CONVERGING)) is None
    assert tilt_stop_blind(_S(health=P.HEALTH_ENC | P.HEALTH_CAN1)) is None
    assert "IMU" in tilt_stop_blind(_S(health=P.HEALTH_IMU))
    assert "estimator" in tilt_stop_blind(_S(fused_valid=P.FUSION_INVALID))
    assert tilt_stop_blind(_S(quat=(float("nan"), 0.0, 0.0, 0.0))) is not None
    assert tilt_stop_blind(None) is not None


def test_return_with_drives_missing_names_the_ones_left_off():
    """BACK TO STANDING out of idle with drives off (2026-12-13): the board arms
    only the joints with a position, so the request is accepted and the message
    names the rest. With no joint reporting there is nothing to drive - refused.
    Accepting that case would leave the operator waiting on a ramp that never
    starts."""
    from zeus_link.precheck import return_refusal
    nan = float("nan")
    one_alive = [0.1] + [nan] * (P.NUM_JOINTS - 1)
    ok, why = return_refusal(False, P.SAFETY_IDLE, 0, one_alive)
    assert ok and "1 of 8" in why and "right_knee_pitch" in why and "left_hip_pitch" not in why

    ok, why = return_refusal(False, P.SAFETY_IDLE, 0, [nan] * P.NUM_JOINTS)
    assert not ok and "no joint reports a position" in why

    ok, why = return_refusal(False, P.SAFETY_IDLE, 0, [0.0] * P.NUM_JOINTS)
    assert ok and "every joint" in why

    # Armed, the board already holds what it holds: not second-guessed here.
    ok, _ = return_refusal(True, P.SAFETY_ARMED, P.STREAM_GAIT_LIVE, [nan] * P.NUM_JOINTS)
    assert ok
