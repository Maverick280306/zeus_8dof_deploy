"""
What the GUI's live 3D view and attitude indicator are sent, 25 times a second.

Kept small on purpose: the full snapshot (gui_node.snapshot) is ~4 kB and goes
out 10 times a second, too coarse for a moving model and too heavy to send
faster. This is the pose alone - ~400 bytes - and the browser smooths between
frames.

THE TILT the model leans by and the horizon shows is, in order of preference:

  1. the estimator's, while it is not INVALID - with the policy's auto-level
     correction added when the commander reports one (obs_adapter.Leveler,
     2026-12-19). That correction is what the 3 degree walk check uses, so
     the horizon then shows the same tilt the check does, not the raw IMU's
     drifted one that kept refusing a robot standing straight;
  2. otherwise the IMU's own (tilt.ImuTilt), so the model still leans on the
     bench with the estimator idle;
  3. otherwise upright, marked as such.

The correction is applied as an offset in (pitch, roll): the commander reports
the estimator's and the reference's average over its window (est_*, ref_*),
and at these few degrees the rotation it applies and the difference of the
angles agree to well under a tenth of a degree.

Kept free of ROS so that CI's job without ROS tests this too.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple

from .nexus_proto import FUSION_INVALID

# obs_adapter / config.LEVEL_MAX_DEG: past this the commander refuses the
# correction and applies none, so neither does the display.
LEVEL_MAX_DEG = 15.0


def _f(v) -> Optional[float]:
    v = float(v)
    return v if math.isfinite(v) else None


def _r(v, d: int = 4) -> Optional[float]:
    v = _f(v)
    return None if v is None else round(v, d)


def level_offset(level: Optional[dict]) -> Optional[Tuple[float, float]]:
    """(pitch, roll) deg the commander's auto-level adds, or None if it applies none."""
    if not level:
        return None
    try:
        if float(level["correction_deg"]) > LEVEL_MAX_DEG:
            return None
        return (float(level["ref_pitch"]) - float(level["est_pitch"]),
                float(level["ref_roll"]) - float(level["est_roll"]))
    except (KeyError, TypeError, ValueError):
        return None


def display_tilt(est_tilt: Optional[Sequence[float]], fused_valid: int,
                 imu_tilt: Sequence[float], level: Optional[dict]) -> Tuple[float, float, str]:
    """(pitch, roll, source) in degrees - see the module docstring for the order."""
    if fused_valid != FUSION_INVALID and est_tilt is not None and \
            all(_f(v) is not None for v in est_tilt):
        p, r = float(est_tilt[0]), float(est_tilt[1])
        off = level_offset(level)
        if off is not None:
            return p + off[0], r + off[1], "levelled"
        return p, r, "estimator"
    if all(_f(v) is not None for v in imu_tilt):
        return float(imu_tilt[0]), float(imu_tilt[1]), "imu"
    return 0.0, 0.0, "none"


def pose_frame(s, est_tilt, imu_tilt, level: Optional[dict]) -> dict:
    """One frame for /pose, from a NexusState (radians for joints, degrees for tilt)."""
    p, r, src = display_tilt(est_tilt, int(s.fused_valid), imu_tilt, level)
    return dict(
        q=[_r(v) for v in s.joint_pos],
        t=[_r(v) for v in s.act_target],
        s=[_r(v) for v in s.spring_angle],
        c=[bool(v > 0.5) for v in s.contact],
        tq=[_r(v, 2) for v in s.act_torque],
        tilt=[round(p, 2), round(r, 2)], src=src,
        tick=int(s.seq))
