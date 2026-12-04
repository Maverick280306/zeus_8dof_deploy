"""
What the board reports -> what the network was trained on.

The policy block is close to the training observation, and "close" is the
dangerous part: the two differences below do not crash, they just hand the
network a robot it has never seen. Both were found by reading fusion.c against
zeus_env.py, and sim_check/closed_loop_check.py proves the correction against
MuJoCo.

  1. THE REFERENCE POINT. The estimator's body frame is imu_link
     (zeus_kinematics.h), so pelvis_z and vel_hdg are the IMU's. Training used
     base_link, at the hip centre, 240 mm lower on this robot. Uncorrected, the
     height reads 0.24 m high and every 1 rad/s of torso pitch rate adds 0.24 m/s
     of fake forward speed.

  2. HEADING. Yaw is unobservable to the filter and starts wherever it starts;
     training always began at yaw 0, and quat goes into the network whole. The
     yaw at engage is removed here, so the same robot gives the same observation
     whichever way it was facing when it powered up.

  3. THE FLOOR (2026-11-29). Training's foot_z is each sole's height above the
     floor; the board's is its height in the estimator's world, whose ground
     drifts with every step (absolute height is unobservable - fusion.c). Fed
     raw, the stance foot read 7 cm BELOW the floor after 6 s of a simulated
     walk, and the policy fell within 2.3 s even with perfect contact
     sensing. The lower foot is taken as the floor - as pelvis_z here always
     has been - so the drift cancels out of both, leaving leg kinematics and
     the filter's tilt, which are good to millimetres.

     And 5 mm above it (2026-11-30). Training's floor meets each sole at its
     lowest corner, and its foot_z is the sole's CENTRE: a foot is rarely
     flat, so the lower sole centre sat a median 4 mm up in training, where
     this read exactly 0. See FLOOR_OFFSET_M.

  4. CONTACT (2026-11-30). Training's flag is "any part of that sole touches
     the floor" (zeus_env.py _contacts). The board's is one switch at the
     centre of the sole, open whenever the foot rocks onto its heel or toe:
     both switches were open for 37-79% of every walk recorded 2026-11-23..27,
     although a walking robot always has a foot down. A foot within
     CONTACT_HEIGHT_M of the lower one is now down, whatever its switch says;
     a closed switch is still always believed.

Frame layout, training order (zeus_env.py _obs1), for NJ = 8:

    pelvis_z 1 | quat 4 | gyro 3 | vel_hdg 3 | joint_pos NJ | joint_vel NJ |
    spring_angle 4 | ref_angle NJ | contact 2 | foot_z 2 | phase 1 |
    prev_action NJ | vcmd 1

The first eleven fields are the packet's policy block in the packet's own order,
so nothing is permuted. Stacked three frames, oldest first, 50 Hz apart.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from zeus_link.nexus_proto import (CONTACT_LEFT, CONTACT_RIGHT, POLICY_INDEX, STREAM_HOLD,
                                   STREAM_RAMP)

from .policy_runtime import Policy

# Foot height is NaN when the leg's joints were unreadable that tick. Training
# never saw NaN, and a held value is close for a few ticks, not for long.
MAX_HELD_FOOT_FRAMES = 5

# foot_z is NOT in contact's order: [0] right, [1] left, as in training's own
# observation (zeus_env.py _obs1), against contact's left, right.
FOOT_Z_RIGHT, FOOT_Z_LEFT = 0, 1

# Where the lower foot reads (3. THE FLOOR). In the policy's own simulator, on
# the firmware estimator (96 paired starts, 10 s each, the robot's measured IMU
# noise), the lower foot at 0 walked 6.0 s on average; 3 mm 7.1; 5 mm 7.6;
# 10 mm 7.2; 20 mm 4.7. The exact version - the floor at the lower foot's
# lowest corner, from the foot's tilt - walked 8.0, but with the simulator's
# TRUE foot angles. On the robot those come from the leg zeros, which disagreed
# by up to 5 degrees in the recorded walks, and each degree moves a corner of
# this 210 x 104 mm sole by up to 1.8 mm: noise the size of the 4 mm being
# corrected. A constant cannot go wrong that way. Revisit once the leg zeros
# are measured.
FLOOR_OFFSET_M = 0.005

# A foot this close to the lower one is down (4. CONTACT), so the lower foot
# always is. Same simulator: the switch alone walked 6.0 s; switch or within
# 8 mm 8.5 s; that and FLOOR_OFFSET_M 8.9 s, 67 of 96 starts the full 10 s.
# Everything true: 9.7 s.
CONTACT_HEIGHT_M = 0.008


def rotate(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    """v by the rotation of wxyz quaternion q (body -> world)."""
    w, u = q[0], q[1:]
    return v + 2.0 * np.cross(u, np.cross(u, v) + w * v)


def quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def tilt_of(q: np.ndarray) -> float:
    """Angle between the torso's z axis and vertical, rad. Blind to yaw."""
    zz = 1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2])
    return math.acos(max(-1.0, min(1.0, float(zz))))


def without_yaw(q: np.ndarray, yaw0: float) -> np.ndarray:
    """q with a rotation of yaw0 about world z taken off the front."""
    c, s = math.cos(yaw0 / 2.0), math.sin(yaw0 / 2.0)       # conjugate of q_z(yaw0)
    w, x, y, z = q
    out = np.array([c * w + s * z, c * x + s * y, c * y - s * x, c * z - s * w])
    return -out if out[0] < 0.0 else out      # q and -q are one rotation; training saw w > 0


class ObsAdapter:

    def __init__(self, policy: Policy) -> None:
        self.p = policy
        self._yaw0: Optional[float] = None
        self._hist = None
        self._foot = None
        self._held = 0
        self.a_prev = np.zeros(policy.num_joints)

    def reset(self) -> None:
        """Call on every engage: history from before it is not this episode."""
        self._yaw0 = None
        self._hist = None
        self._foot = None
        self._held = 0
        self.a_prev = np.zeros(self.p.num_joints)

    def _field(self, state, name: str) -> np.ndarray:
        return np.atleast_1d(np.asarray(getattr(state, name), dtype=np.float64))

    def base_height(self, state, quat: np.ndarray) -> float:
        """base_link above the world datum, from the IMU's own height."""
        return float(state.pelvis_z) - float(rotate(quat, self.p.imu_in_base)[2])

    def frame(self, state) -> Optional[np.ndarray]:
        """One raw frame of policy.frame_size values, or None if the state cannot be trusted."""
        quat_raw = self._field(state, "quat")
        n = float(np.linalg.norm(quat_raw))
        if not math.isfinite(n) or n < 0.5:
            return None
        quat_raw = quat_raw / n
        if self._yaw0 is None:
            self._yaw0 = quat_yaw(quat_raw)
        quat = without_yaw(quat_raw, self._yaw0)

        foot = self._field(state, "foot_z")
        if np.isfinite(foot).all():
            self._foot, self._held = foot, 0
        else:
            self._held += 1
            if self._foot is None or self._held > MAX_HELD_FOOT_FRAMES:
                return None
            foot = self._foot

        pz = self.base_height(state, quat_raw) - float(foot.min())

        # v_base = v_imu - w x r, in the heading frame the board already used
        gyro = self._field(state, "gyro")
        lat, fwd, up = self._field(state, "vel_hdg")
        w_x_r = rotate(quat_raw, np.cross(gyro, self.p.imu_in_base))
        yaw = quat_yaw(quat_raw)
        c, s = math.cos(yaw), math.sin(yaw)
        fwd -= c * w_x_r[0] + s * w_x_r[1]
        lat -= -s * w_x_r[0] + c * w_x_r[1]
        up -= w_x_r[2]

        out = np.empty(self.p.frame_size, dtype=np.float64)
        out[POLICY_INDEX["pelvis_z"][0]] = pz
        o, k = POLICY_INDEX["quat"]
        out[o:o + k] = quat
        o, k = POLICY_INDEX["gyro"]
        out[o:o + k] = gyro
        o, k = POLICY_INDEX["vel_hdg"]
        out[o:o + k] = lat, fwd, up
        for name in ("joint_pos", "joint_vel", "spring_angle", "ref_angle"):
            o, k = POLICY_INDEX[name]
            out[o:o + k] = self._field(state, name)
        above = foot - foot.min()              # above the lower foot: see 3. THE FLOOR
        switch = self._field(state, "contact")
        o = POLICY_INDEX["contact"][0]         # see 4. CONTACT
        for c, z in ((CONTACT_LEFT, FOOT_Z_LEFT), (CONTACT_RIGHT, FOOT_Z_RIGHT)):
            out[o + c] = 1.0 if above[z] < CONTACT_HEIGHT_M else switch[c]
        o, k = POLICY_INDEX["foot_z"]
        out[o:o + k] = above + FLOOR_OFFSET_M
        out[POLICY_INDEX["phase"][0]] = float(state.phase)
        o = POLICY_INDEX["phase"][0] + 1
        out[o:o + self.p.num_joints] = self.a_prev
        out[-1] = self.p.gait.speed
        return out if np.isfinite(out).all() else None

    def stack(self, frame: np.ndarray) -> np.ndarray:
        """Training repeats the first frame to fill the history; so does this."""
        self._hist = [frame] * self.p.hist if self._hist is None else self._hist[1:] + [frame]
        return np.concatenate(self._hist)


class ResidualFilter:
    """
    The first-order low-pass that sits INSIDE the training environment, so the
    policy learned on the plant it will drive. Its cut-off is a continuous-time
    number; only alpha depends on the rate this runs at.
    """

    def __init__(self, policy: Policy, rate_hz: float) -> None:
        self.alpha = 1.0 - math.exp(-2.0 * math.pi * policy.act_fc / rate_hz)
        self.scale = policy.act_scale
        self.value = np.zeros(policy.num_joints)
        self.target = np.zeros(policy.num_joints)

    def reset(self) -> None:
        self.value[:] = 0.0
        self.target[:] = 0.0

    def command(self, action: np.ndarray) -> None:
        self.target = np.asarray(action, dtype=np.float64) * self.scale

    def tick(self) -> np.ndarray:
        self.value += self.alpha * (self.target - self.value)
        return self.value


class Guards:
    """
    Whether the board's picture matches the one the policy was trained for. The
    node sends enable true only when engage_blockers() is empty.

    The board's own safety.c decides whether a command is well formed. Only the
    Pi can know whether the STORED GAIT is the one this network was trained on,
    so that check lives here: a robot on the old table would arm happily.
    """

    REF_TOL_RAD = math.radians(1.0)
    PHASE_RATE_TOL = 0.02        # fractional error of the stride clock
    # Started from rest, the policy walked from these phases and fell from every
    # other one tested (sim_check/RESULTS.md). The stride is not symmetric to the
    # network even though the gait is: it was only ever evaluated from phase 0.
    START_WINDOW = (0.95, 0.30)
    # The board sends its phase as float32: its start phase 0.95f arrives as
    # 0.94999999, which a strict comparison put OUTSIDE the window - WALK was
    # refused at exactly the phase the board holds.
    PHASE_EPS = 1e-4
    # Arming sends ref + residual straight to the drives. A leg far from the
    # reference gets there as fast as the gains can take it.
    POSE_TOL_RAD = math.radians(5.0)
    # Ankles get 10 (2026-11-24). Their trained gains are soft (KP 30) and the
    # floor sets them: holding the start pose, the robot's weight pushed the
    # right ankle 8.4 deg off and WALK could never be released; turning it by
    # hand only tilted the robot about its feet into the tilt stop.
    ANKLE_POSE_TOL_RAD = math.radians(10.0)
    # TEMPORARILY 15 (2026-11-27, builder's call): 3 deg until the IMU board is
    # fixed. It is loose - its idea of level moved 3-5 deg within minutes on
    # a still robot - so at 3 WALK could not be released. Put it back to 3.0
    # once the mount is rigid and re-measured.
    RELEASE_TILT_DEG = 15.0
    # Which foot it stands on (2026-11-28). With no ankle roll joint, a robot
    # holding the start pose rests on ONE flat sole, the other on its edge -
    # and the gait's first move lifts the LEFT foot. The library starts with
    # the RIGHT sole flat, torso rolled -2.8 deg (gait_library.npz, v 0.30,
    # base_roll at phase 0.95), and training always started there, often
    # already moving that way. The robot, released from rest, settled on its
    # LEFT foot (+0.9..+4.4 deg in every hold 2026-11-26..28): the left foot
    # stayed loaded, dragged in the mat, the swing hip stalled at -9 of -21
    # deg, and with no foot landing in front it fell forward before the knee
    # lifted. Released within 3 deg of the plan, it starts where it learned.
    START_ROLL_DEG = -2.8
    START_ROLL_TOL_DEG = 3.0
    PHASE_MEASURE_TICKS = 500    # 1 kHz ticks to measure it over

    def __init__(self, policy: Policy) -> None:
        self.p = policy
        self._seq0 = None
        self._phase0 = 0.0
        self.phase_rate = None       # strides per second, once measured

    def watch_clock(self, state) -> None:
        # Measure only a clock that is free-running. Through a soft-start ramp
        # or hold the board freezes it at the start phase on purpose, and a
        # rate measured across that would read as a broken stride clock.
        flags = int(getattr(state, "stream_flags", 1))
        if (flags & 1) == 0 or flags & (STREAM_RAMP | STREAM_HOLD):
            self._seq0 = None
            return
        if self._seq0 is None:
            self._seq0, self._phase0 = state.seq, float(state.phase)
            return
        ticks = (state.seq - self._seq0) & 0xFFFFFFFF
        if ticks >= self.PHASE_MEASURE_TICKS:
            self.phase_rate = ((float(state.phase) - self._phase0) % 1.0) / (ticks * 0.001)
            self._seq0, self._phase0 = state.seq, float(state.phase)

    def engage_blockers(self, state, health_names) -> list:
        """Everything: arming and releasing. Empty means the policy may drive."""
        return self.arm_blockers(state, health_names) + self.release_blockers(state)

    def release_blockers(self, state) -> list:
        """
        What stops the policy taking over from a soft-start HOLD: the board
        must be standing at the start pose, at a phase this network was shown
        to walk from, with every joint within POSE_TOL of the reference.

        This is the half of the old single check that a standing robot could
        never pass. The board's ramp is what gets it there now.
        """
        why = []
        lo, hi = self.START_WINDOW
        phase = float(state.phase) % 1.0
        if hi + self.PHASE_EPS < phase < lo - self.PHASE_EPS:
            why.append(f"phase {float(state.phase):.2f} is outside the start window")

        # Upright (2026-11-25). Released leaning 7.6 deg onto the left foot, the
        # gait's first move asked that loaded foot to swing and the other leg
        # to push the body the opposite way: both hips stalled at the trained
        # PD's 60-70 Nm and the robot rolled over in 1 s. Released at 3 deg, it
        # walked 3 s. 2026-11-26: released at 5.6 deg (the leg kinematics agree
        # to 2 deg, so the lean was real) and it spun and fell in 1.15 s.
        # Below the fall limit is not the same as able to start.
        q = np.asarray(state.quat, dtype=np.float64)
        q = q / max(float(np.linalg.norm(q)), 1e-6)
        lean = math.degrees(tilt_of(q))
        if lean > self.RELEASE_TILT_DEG:
            why.append(f"leaning {lean:.1f} deg - straighten the robot to under "
                       f"{self.RELEASE_TILT_DEG:.0f} deg to walk")

        # On the right foot (2026-11-28): see START_ROLL_DEG.
        roll = math.degrees(math.atan2(2.0 * (q[0] * q[1] + q[2] * q[3]),
                                       1.0 - 2.0 * (q[1] * q[1] + q[2] * q[2])))
        off = roll - self.START_ROLL_DEG
        if abs(off) > self.START_ROLL_TOL_DEG:
            side = "RIGHT side, onto the right foot" if off > 0 else "LEFT side"
            why.append(f"standing on the wrong foot: roll {roll:+.1f} deg, the gait starts "
                       f"at {self.START_ROLL_DEG:+.1f} - tip it {abs(off):.1f} deg toward its "
                       f"{side}")

        # Both feet down (2026-11-25). The gait's first move out of the start
        # phase lifts the LEFT foot; released standing on the left foot alone
        # (right switch open the whole hold), the robot had nothing under it
        # and rolled from 8 to 16 deg in 0.9 s. The estimator is OK on one
        # foot, so its check alone let that release through.
        c = np.asarray(state.contact, dtype=np.float64)
        if not (c.shape[0] >= 2 and (c[:2] > 0.5).all()):
            down = [n for n, v in zip(("left", "right"), c[:2]) if v > 0.5]
            why.append("both feet must be down to walk (pressed: "
                       + (", ".join(down) if down else "none") + ")")

        off = np.abs(np.asarray(state.joint_pos, dtype=np.float64)
                     - np.asarray(state.ref_angle, dtype=np.float64))
        tol = np.array([self.ANKLE_POSE_TOL_RAD if "ankle" in n else self.POSE_TOL_RAD
                        for n in self.p.joint_names])
        if not np.isfinite(off).all() or (off > tol).any():
            j = int(np.nanargmax(off / tol)) if np.isfinite(off).any() else 0
            why.append(f"robot is not at the reference pose: {self.p.joint_names[j]} off by "
                       f"{math.degrees(float(off[j])):.1f} deg")
        return why

    def arm_blockers(self, state, health_names) -> list:
        """
        What stops arming at all - into the hold, which moves the robot to the
        start pose. Everything except where the robot is standing.
        """
        why = []
        if not state.stream_flags & 1:          # NexusState.STREAM_GAIT_LIVE
            why.append("gait is not live (STREAM_GAIT_LIVE clear)")
        if state.fused_valid != 2:              # FUSION_OK
            why.append(f"estimator not OK (fused_valid {state.fused_valid}; "
                       "needs ROBOT_CONFIG_CALIBRATED)")
        if state.fk_valid != 3:
            why.append("foot height invalid")
        if state.health:
            why.append("health faults: " + ", ".join(health_names(state.health)))

        err = np.abs(np.asarray(state.ref_angle, dtype=np.float64) - self.p.gait.ref(state.phase))
        if not np.isfinite(err).all() or err.max() > self.REF_TOL_RAD:
            j = int(np.nanargmax(err)) if np.isfinite(err).any() else 0
            # Since 2026-12-04 the board's DEFAULT table is the mechanical
            # lead's hard-coded gait (stm32_zeuss NEXUS_GAIT=hardcoded), so
            # this is the expected answer on a board built that way - say
            # what to do instead, not only what is wrong.
            why.append(f"stored gait is not the training gait: {self.p.joint_names[j]} off by "
                       f"{math.degrees(float(err[j])):.1f} deg - a board built with the "
                       "hard-coded gait walks it with GAIT HOLD / GAIT WALK; the policy "
                       "needs firmware built with NEXUS_GAIT=rl")

        want = 1.0 / self.p.gait.period
        if self.phase_rate is None:
            why.append("still measuring the stride clock")
        elif abs(self.phase_rate - want) > self.PHASE_RATE_TOL * want:
            why.append(f"stride clock {self.phase_rate:.4f} Hz, training {want:.4f} Hz")

        q = np.asarray(state.quat, dtype=np.float64)
        if tilt_of(q / max(float(np.linalg.norm(q)), 1e-6)) > self.p.tilt_stop:
            why.append("torso past the tilt limit")
        return why

    def fallen(self, state, adapter: ObsAdapter) -> Optional[str]:
        """Training's own end-of-episode test. Past it the policy knows nothing."""
        q = np.asarray(state.quat, dtype=np.float64)
        q = q / max(float(np.linalg.norm(q)), 1e-6)
        tilt = tilt_of(q)
        if tilt > self.p.tilt_stop:
            return f"tilt {math.degrees(tilt):.1f} deg"
        z = adapter.base_height(state, q) - np.nanmin(np.asarray(state.foot_z, dtype=np.float64))
        if z < self.p.z_stop:
            return f"base height {z:.2f} m"
        return None
