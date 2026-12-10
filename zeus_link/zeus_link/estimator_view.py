"""
What the GUI shows of the board's estimator, and what it refuses to show.

Two things on the page misled (2026-12-10):

  * HEIGHT. pelvis_z is the IMU's height in the estimator's own world, whose
    zero is wherever the first foot touched down. Absolute height cannot be
    observed (fusion.c, CONV_VEL_VAR), so that zero drifts with every step,
    and with no foot down nothing holds it at all: after 509 s with neither
    switch closed, on 2026-12-06, it read -294 km. What the estimator does know
    is the IMU's height above the LOWER FOOT, pelvis_z - min(foot_z). The
    drift is in both terms and cancels, leaving the leg kinematics and the
    filter's tilt (fusion.c fusion_fill_state). It is what the policy reads
    (obs_adapter.py, 3. THE FLOOR), and about 0.79 m standing straight at the
    zero pose. The feet are shown the same way, each above the lower one.

  * INVALID. The board reports INVALID when the filter has no foot to anchor
    to - no switch closed on a leg whose joints read - or the IMU has stopped.
    It is then integrating the IMU alone, and its height, velocity and tilt
    run away without limit. The page printed them anyway, and they read as a
    broken estimator rather than an idle one. They are now blank while
    INVALID. CONVERGING still shows them: running, a foot down, not settled.

The IMU's own tilt and the legs' tilt (tilt.py) are not the estimator's and
stay on the page whatever it reports.

Kept free of ROS so that CI's job without ROS tests this too.
"""

from __future__ import annotations

import math
from typing import List, Optional, Sequence

from .nexus_proto import FUSION_INVALID, FUSION_OK
from .tilt import quat_tilt


def _r(v: float, digits: int) -> Optional[float]:
    v = float(v)
    return round(v, digits) if math.isfinite(v) else None


def pitch_roll_1dp(pair) -> List[Optional[float]]:
    """(pitch, roll) rounded for the page, or None where it is not a number."""
    return [_r(v, 1) for v in pair]


def height_above_lower_foot(pelvis_z: float, foot_z: Sequence[float]) -> Optional[float]:
    """The IMU's height above the lower foot, m. None if no foot could be computed.

    foot_z is NaN for a leg whose joints were unreadable that tick
    (fusion.c), so the lower of the feet that ARE known is used.
    """
    p = float(pelvis_z)
    feet = [float(z) for z in foot_z if math.isfinite(float(z))]
    if not feet or not math.isfinite(p):
        return None
    return p - min(feet)


def feet_above_lower(foot_z: Sequence[float]) -> List[Optional[float]]:
    """Each foot's height above the lower one, m, in foot_z's own order.

    That order is RIGHT, LEFT (training's, fusion.c) - not contact's left,
    right. The lower foot reads 0; one the board could not compute is None.
    """
    z = [float(v) for v in foot_z]
    known = [v for v in z if math.isfinite(v)]
    if not known:
        return [None] * len(z)
    lowest = min(known)
    return [_r(v - lowest, 3) if math.isfinite(v) else None for v in z]


def estimator_panel(s) -> dict:
    """The estimator's part of the GUI snapshot, from one NexusState."""
    status = int(s.fused_valid)
    shown = status != FUSION_INVALID
    if not shown:
        return dict(fused_valid=status, ok=False, shown=False, height=None,
                    vel=[None] * len(s.vel_hdg), est_tilt=None,
                    feet_above=[None] * len(s.foot_z))
    h = height_above_lower_foot(s.pelvis_z, s.foot_z)
    return dict(
        fused_valid=status, ok=status == FUSION_OK, shown=True,
        height=None if h is None else round(h, 3),
        vel=[_r(v, 3) for v in s.vel_hdg],          # lateral, forward, up - the board's order
        est_tilt=pitch_roll_1dp(quat_tilt(s.quat)),
        feet_above=feet_above_lower(s.foot_z))
