"""
obs_adapter.py -- board state <-> the policy's observation and command, and the guards.

The STM32 sends raw SI values (zeus_msgs/NexusState). The policy was trained on a 38-value
observation in its own frame and joint convention (policy/lower_ankle_v1/manifest.json):

    0-2   projected gravity      gravity direction (0, 0, -1) in the base frame
    3-5   base angular velocity  rad/s, base frame
    6-13  joint positions        rad, sim order and signs
    14-21 joint velocities       rad/s
    22-29 previous action        the policy's filter state a_f (Policy.prev)
    30    commanded speed        m/s
    31-32 sin, cos of the gait clock
    33-34 foot contacts L, R
    35    base height            m, HIP CENTRE above the floor
    36-37 base velocity x, y     m/s, hip centre, frame = heading at arming (x forward, y left)

What the adapter does to get there, and why:
  * Joint order/signs: config.BOARD_MAP (sim = sign * board) - measured, see config.py.
  * IMU -> hip centre: pelvis_z and vel_hdg are measured at the board's imu_link; the policy was
    trained on the hip centre. Height: subtract the IMU offset's vertical component. Velocity:
    subtract omega x r.
  * THE FLOOR. pelvis_z is the IMU's height in the estimator's world, whose zero drifts with every
    step: absolute height is unobservable (fusion.c). The lower foot is taken as the floor -
    pelvis_z - min(foot_z) - and the drift cancels out of both, leaving the leg kinematics and the
    filter's tilt. Fed raw, the old policy's stance foot read 7 cm below the floor after 6 s of a
    simulated walk; this policy's height has a training spread of 1.2 cm.
  * CONTACT. Training: any part of the sole touching the floor. The board: one switch at the centre
    of each sole, open whenever the foot rocks. A foot within CONTACT_HEIGHT_M of the lower one is
    down, whatever its switch says; a closed switch is always believed.
  * Starting yaw removed: training always starts facing +x, and its x/y velocity is in that frame.
  * Gait clock: policy phase = (board phase + PHASE_OFFSET) % 1, sent as sin/cos. In policy mode
    the board's clock IS the policy's (1.0 s).
  * Unused from the board: spring_angle (the policy observes motor-side angles, as joint_pos is).

The command: the policy outputs ABSOLUTE joint targets. In policy mode (protocol v13) the board's
reference is a fixed standing pose and the drives get ref_angle + residual, so the node sends
residual = target_board - ref_angle and the drives track the target exactly.
"""
import math
from typing import List, Optional

import numpy as np

from . import config as C

# NexusState.stream_flags / fused_valid values (zeus_link.nexus_proto). Repeated here so this module
# imports without ROS or zeus_link; test_obs_adapter.py checks they match.
STREAM_GAIT_LIVE = 1 << 0
STREAM_HOLD = 1 << 3
STREAM_POLICY = 1 << 7
FUSION_OK = 2

# Foot height is NaN when the leg's joints were unreadable that tick. Training never saw NaN, and a
# held value is close for a few ticks, not for long.
MAX_HELD_FOOT_FRAMES = 5

# foot_z is NOT in contact's order: [0] right, [1] left (fusion.c), against contact's left, right.
FOOT_Z_RIGHT, FOOT_Z_LEFT = 0, 1


def quat_to_mat(q):
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def yaw_of(R):
    return float(np.arctan2(R[1, 0], R[0, 0]))


def rot_z(a):
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _get(state, name):
    """A field from a NexusState message, a parsed packet, or a dict (the sim check's)."""
    v = state[name] if isinstance(state, dict) else getattr(state, name)
    return np.asarray(v, dtype=np.float64).reshape(-1)


class ObsAdapter:
    # vel_hdg's lateral component is positive to the robot's LEFT. CHECKED: fusion.c fills it as
    # -sin(yaw) vx + cos(yaw) vy, the heading frame's +y.
    LATERAL_SIGN = +1.0

    def __init__(self, policy):
        self.policy = policy
        self.idx = np.array([C.BOARD_MAP[n][0] for n in C.SIM_JOINTS])
        self.sign = np.array([C.BOARD_MAP[n][1] for n in C.SIM_JOINTS])
        self.R_bi = np.asarray(C.R_BASE_FROM_IMU, dtype=float)
        self.imu_in_base = np.asarray(C.IMU_IN_BASE, dtype=float)
        self.reset()

    def reset(self):
        self.yaw0 = None
        self._foot = None
        self._held = 0

    # ---- frames ----
    def base_rotation(self, quat):
        """World <- base rotation, with the arming yaw removed (once arm() has been called)."""
        q = np.asarray(quat, dtype=float)
        R_wi = quat_to_mat(q / max(float(np.linalg.norm(q)), 1e-9))
        R_wb = R_wi @ self.R_bi.T
        if self.yaw0 is not None:
            R_wb = rot_z(-self.yaw0) @ R_wb
        return R_wb

    def arm(self, quat):
        """Call once when the policy takes over: fixes the heading frame and resets the filter."""
        self.reset()
        self.yaw0 = yaw_of(self.base_rotation(quat))
        self.policy.reset()

    # ---- joints ----
    def joints_to_sim(self, board_vals):
        b = np.asarray(board_vals, dtype=float)
        return self.sign * b[self.idx]

    def joints_to_board(self, sim_vals, n_board=8):
        out = np.zeros(n_board)
        out[self.idx] = self.sign * np.asarray(sim_vals, dtype=float)
        return out

    # ---- the robot as training saw it ----
    def tilt_deg(self, quat):
        R = self.base_rotation(quat)
        return float(np.degrees(np.arccos(np.clip(R[2, 2], -1.0, 1.0))))

    def feet(self, state) -> Optional[np.ndarray]:
        """foot_z (right, left), a NaN held over for a few frames; None if there is none."""
        foot = _get(state, "foot_z")
        if np.isfinite(foot).all():
            self._foot, self._held = foot, 0
            return foot
        self._held += 1
        if self._foot is None or self._held > MAX_HELD_FOOT_FRAMES:
            return None
        return self._foot

    def hip_height(self, state, foot=None) -> float:
        """The hip centre above the floor, the floor being the lower foot (see THE FLOOR)."""
        if foot is None:
            foot = _get(state, "foot_z")
        R = self.base_rotation(_get(state, "quat"))
        floor = float(np.min(foot)) - C.FLOOR_OFFSET_M
        return float(_get(state, "pelvis_z")[0] - floor - (R @ self.imu_in_base)[2])

    def contacts(self, state, foot) -> List[float]:
        """[left, right]: the switch, or within CONTACT_HEIGHT_M of the lower foot."""
        switch = _get(state, "contact")
        above = foot - np.min(foot)
        out = []
        for c, z in ((0, FOOT_Z_LEFT), (1, FOOT_Z_RIGHT)):
            out.append(1.0 if (switch[c] > 0.5 or above[z] < C.CONTACT_HEIGHT_M) else 0.0)
        return out

    def build(self, state) -> Optional[np.ndarray]:
        """The 38-value raw observation, or None if the state cannot be trusted this tick."""
        foot = self.feet(state)
        if foot is None:
            return None
        quat = _get(state, "quat")
        if not np.isfinite(quat).all() or np.linalg.norm(quat) < 0.5:
            return None
        R = self.base_rotation(quat)
        g = R.T @ np.array([0.0, 0.0, -1.0])
        w_b = self.R_bi @ _get(state, "gyro")
        # velocity: heading frame (current yaw) -> arming frame, then IMU -> hip centre
        lat, fwd, vert = _get(state, "vel_hdg")
        v_imu = rot_z(yaw_of(R)) @ np.array([fwd, self.LATERAL_SIGN * lat, vert])
        v_hip = v_imu - np.cross(R @ w_b, R @ self.imu_in_base)
        q = self.joints_to_sim(_get(state, "joint_pos"))
        dq = self.joints_to_sim(_get(state, "joint_vel"))
        ph = (float(_get(state, "phase")[0]) + C.PHASE_OFFSET) % 1.0
        o = np.concatenate([g, w_b, q, dq, self.policy.prev, [C.V_CMD],
                            [np.sin(2 * np.pi * ph), np.cos(2 * np.pi * ph)],
                            self.contacts(state, foot), [self.hip_height(state, foot)], v_hip[:2]])
        assert o.shape == (self.policy.obs_dim,), o.shape
        return o if np.isfinite(o).all() else None

    # ---- command ----
    def residual(self, q_target_sim, ref_angle_board):
        """Residual the board adds to its reference so that it tracks q_target exactly (rad)."""
        ref = np.asarray(ref_angle_board, dtype=float)
        return self.joints_to_board(q_target_sim, len(ref)) - ref


class Guards:
    """
    Whether the board's picture is one this policy may act on.

    The board's own safety.c decides whether a command is well formed and inside the envelope. Only
    the Pi can know whether the robot is standing where this network starts, upright, on its feet,
    with an estimate it can trust - and whether the board really is in policy mode at all.
    """

    def __init__(self, adapter: ObsAdapter):
        self.ad = adapter
        self.stand_board = adapter.joints_to_board(adapter.policy.stand)
        self.pose_tol = np.zeros(len(self.stand_board))
        for n, (i, _sign) in C.BOARD_MAP.items():
            self.pose_tol[i] = math.radians(C.ARM_ANKLE_TOL_DEG if "ankle" in n else C.ARM_JOINT_TOL_DEG)

    def arm_blockers(self, state, health_names) -> list:
        """What stops START - arming into the hold, which moves the robot to the standing pose."""
        why = []
        if not int(state.stream_flags) & STREAM_GAIT_LIVE:
            why.append("the board's reference is not live (STREAM_GAIT_LIVE clear)")
        if int(state.fused_valid) != FUSION_OK:
            why.append(f"estimator not OK (fused_valid {int(state.fused_valid)}) - it needs a foot "
                       "switch closed, and the IMU")
        if int(state.fk_valid) != 3:
            why.append("foot height invalid: a leg's joints are not reading")
        if int(state.health):
            why.append("health faults: " + ", ".join(health_names(int(state.health))))
        tilt = self.ad.tilt_deg(state.quat)
        if not math.isfinite(tilt) or tilt > C.MAX_TILT_DEG:
            why.append(f"torso tilted {tilt:.1f} deg, past the {C.MAX_TILT_DEG:.0f} deg limit")
        return why

    def release_blockers(self, state) -> list:
        """What stops WALK from the hold: in policy mode, at the standing pose, upright, on both feet."""
        why = []
        if not int(state.stream_flags) & STREAM_POLICY:
            why.append("the board is not in policy mode (firmware older than protocol v13, or armed "
                       "for the stored gait) - STOP, then START")
            return why
        ref = np.asarray(state.ref_angle, dtype=np.float64)
        err = np.abs(ref - C.BOARD_STAND_RAD)
        if not np.isfinite(err).all() or err.max() > math.radians(C.STAND_REF_TOL_DEG):
            j = int(np.nanargmax(err)) if np.isfinite(err).any() else 0
            why.append(f"the board's standing pose is not this policy's: joint {j} off by "
                       f"{math.degrees(float(err[j])):.1f} deg - flash the firmware that matches")
        lean = self.ad.tilt_deg(state.quat)
        if not math.isfinite(lean) or lean > C.RELEASE_TILT_DEG:
            why.append(f"leaning {lean:.1f} deg - straighten the robot to under "
                       f"{C.RELEASE_TILT_DEG:.0f} deg to walk")
        # Both feet down, by their switches (2026-11-25): released on one foot the robot has nothing
        # under the other side. The height rule cannot stand in here - two feet hanging level in
        # the air are "within 8 mm" of each other.
        c = np.asarray(state.contact, dtype=np.float64)
        if not (c.shape[0] >= 2 and (c[:2] > 0.5).all()):
            down = [n for n, v in zip(("left", "right"), c[:2]) if v > 0.5]
            why.append("both feet must be down on their switches to walk (pressed: "
                       + (", ".join(down) if down else "none") + ")")
        off = np.abs(np.asarray(state.joint_pos, dtype=np.float64) - self.stand_board)
        if not np.isfinite(off).all() or (off > self.pose_tol).any():
            j = int(np.nanargmax(off / self.pose_tol)) if np.isfinite(off).any() else 0
            why.append(f"not at the standing pose: joint {j} off by {math.degrees(float(off[j])):.1f} deg")
        foot = _get(state, "foot_z")
        if np.isfinite(foot).all():
            z = self.ad.hip_height(state, foot)
            if z < C.MIN_BASE_Z:
                why.append(f"hip height {z:.2f} m, under {C.MIN_BASE_Z:.2f}")
        return why

    def fallen(self, state) -> Optional[str]:
        """Past these the policy knows nothing: stop, and latch."""
        if not int(state.stream_flags) & STREAM_POLICY:
            return "the board left policy mode"
        tilt = self.ad.tilt_deg(state.quat)
        if not math.isfinite(tilt) or tilt > C.MAX_TILT_DEG:
            return f"tilt {tilt:.1f} deg"
        foot = _get(state, "foot_z")
        if np.isfinite(foot).all():
            z = self.ad.hip_height(state, foot)
            if z < C.MIN_BASE_Z:
                return f"hip height {z:.2f} m"
        return None
