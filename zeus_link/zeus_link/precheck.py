"""
Operator rules shared by everything that can arm the robot.

There used to be an ankle-zero pre-check here too: both ankles within 2 deg of
zero before the first arm. Removed 2026-11-23 - the robot is not always
upright with its feet flat, so it was a condition the builder often could not
meet, and it blocked runs for no safety gain. The ankles are zeroed when the
link node starts and whenever ZERO ANKLES is pressed while disarmed.
"""

from __future__ import annotations

import math
from typing import Optional

from .nexus_proto import (FUSION_INVALID, HEALTH_IMU, JOINT_NAMES, SAFETY_ARMED, SAFETY_FAULT,
                          STREAM_RETURN)


def return_refusal(enabled: bool, safety, flags: int, joint_pos=None):
    """(ok, message) for a BACK TO STANDING request. Since 2026-11-24 it is
    accepted from ANYWHERE the board can be driven: idle (it arms straight into
    the way back), the ramp, the hold, or the running gait. Refused only with
    no state from the board, or while the board is in a fault - which a STOP
    has to clear first. `enabled` is kept for the callers' signature.

    Since 2026-12-13 it also works with drives missing: out of idle the board
    arms only the joints that report a position, and lets go of any of those
    that cannot reach closed loop. `joint_pos` (the packet's, radians) says
    which those are, so the message can name the ones that will NOT move. With
    no joint reporting at all there is nothing to drive, and it is refused."""
    if safety is None:
        return False, "no state from the board - nothing to drive back with"
    if safety == SAFETY_FAULT:
        return False, "the board is in a fault - press STOP to clear it, then BACK TO STANDING"
    if flags & STREAM_RETURN:
        return True, "already going back to / at the standing pose"
    if joint_pos is not None and safety != SAFETY_ARMED:
        off = [n for n, q in zip(JOINT_NAMES, joint_pos) if not math.isfinite(q)]
        if len(off) == len(JOINT_NAMES):
            return False, ("no joint reports a position - nothing to drive back "
                           "(drives off, CAN down, or the ankles not zeroed)")
        if off:
            return True, (f"{len(JOINT_NAMES) - len(off)} of {len(JOINT_NAMES)} joints to zero over 3 s; "
                          f"no position, so left off: {', '.join(off)}. STOP to idle the drives")
    return True, "every joint to zero over 3 s, from where the legs are now; STOP to idle the drives"

# ---- jammed joint -------------------------------------------------------------
#
# 2026-11-24, 18:5x: 0.4 s into a walk the right knee stopped dead at 16 deg
# while commanded toward -7 under 75 Nm, slipped 9 deg, and stopped dead again
# at 7 deg - and every run after that pushed 36-55 Nm into it, because nothing
# looked for a joint that is far from its command and NOT MOVING. That is the
# signature: friction lags a moving command; a jam ignores it.
#
# Thresholds against the first ground walk (2026-11-23): worst normal error
# 12 deg on the hips, 18 on the knees, and only while the joint was moving.
# Ankles are left out - the robot's weight folds them 25-30 deg off target,
# which is real and not a jam.
JAM_ERR_DEG = 20.0
JAM_VEL_DEG_S = 5.0
JAM_SEC = 0.3


class JamWatch:
    """Feed it every armed state; it names a joint that has jammed."""

    def __init__(self, joint_names, skip=("left_ankle_pitch", "right_ankle_pitch")):
        self.names = list(joint_names)
        self.watch = [i for i, n in enumerate(self.names) if n not in skip]
        self.since = {}

    def reset(self) -> None:
        self.since = {}

    def update(self, target_rad, pos_rad, vel_rad_s, now: float):
        """None, or a sentence saying which joint jammed and how."""
        import math
        for i in self.watch:
            t, p, v = target_rad[i], pos_rad[i], vel_rad_s[i]
            if not (math.isfinite(t) and math.isfinite(p) and math.isfinite(v)):
                self.since.pop(i, None)
                continue
            err = math.degrees(t - p)
            if abs(err) > JAM_ERR_DEG and abs(math.degrees(v)) < JAM_VEL_DEG_S:
                t0 = self.since.setdefault(i, now)
                if now - t0 >= JAM_SEC:
                    return (f"{self.names[i]} jammed: commanded {math.degrees(t):.1f} deg, stuck at "
                            f"{math.degrees(p):.1f} deg for {now - t0:.1f} s - check it before "
                            "the next START")
            else:
                self.since.pop(i, None)
        return None


# ---- stored gait only: the tilt stop --------------------------------------------
#
# 2026-12-04, the builder's call: walk the STORED GAIT with no policy and none
# of the policy's start checks (feet down, start roll, pose, phase window,
# estimator OK, health) - start it whenever, from the hold or straight from
# idle - and keep exactly one stop of its own: the torso tilt, the same 20 deg
# training ends an episode at and the policy's fall guard stops at. The point
# is to see what the gait does on its own, which the guards made impossible.
#
# The tilt comes from the board's estimator quaternion, as the policy's fall
# guard does. A stop that cannot see is no stop, so the one thing still
# refused is running blind: an IMU fault, or the estimator not running at all
# (its quaternion then reads identity - level - whatever the robot does).
# CONVERGING is accepted: the attitude is real by then; only the position
# and foot geometry are not yet trusted, and the stop uses neither.


def torso_tilt_deg(quat) -> Optional[float]:
    """Angle between the torso's z axis and vertical, deg, from the board's
    (w, x, y, z) quaternion. Blind to yaw. None if it is not a rotation."""
    try:
        w, x, y, z = (float(v) for v in quat)
    except (TypeError, ValueError):
        return None
    n2 = w * w + x * x + y * y + z * z
    if not (math.isfinite(n2) and n2 > 1e-6):
        return None
    zz = 1.0 - 2.0 * (x * x + y * y) / n2
    return math.degrees(math.acos(max(-1.0, min(1.0, zz))))


def tilt_stop_blind(state) -> Optional[str]:
    """None if the tilt stop can see the torso; otherwise why it cannot."""
    if state is None:
        return "no state from the board"
    if state.health & HEALTH_IMU:
        return "IMU fault - the tilt stop cannot see the torso"
    if state.fused_valid == FUSION_INVALID:
        return "estimator not running - its tilt reads level whatever the robot does"
    if torso_tilt_deg(state.quat) is None:
        return "the estimator's orientation is not a number"
    return None
