"""
The pure-RL policy lower_ankle_v1 on the robot, and the board's hard-coded gait.

    ros2 launch zeus_bringup walk.launch.py policy:=rl                        # watch: never arms
    ros2 launch zeus_bringup walk.launch.py policy:=rl enable:=true           # arms, ZERO residual
    ros2 launch zeus_bringup walk.launch.py policy:=rl enable:=true dry_run:=false   # the policy

TWO WAYS TO WALK, from the GUI:
  START / WALK            the policy, lower_ankle_v1 (policy/lower_ankle_v1, trained 2026-12-07
                          on the Lower_4Dec model). It outputs ABSOLUTE joint targets.
  GAIT HOLD / GAIT WALK   the board's stored, hard-coded gait, no policy.

POLICY MODE (protocol v13). The policy arms the board with NexusCommand.policy set. The board's
reference is then the policy's standing pose, fixed, on the policy's own 1.0 s clock, with no
feed-forward, the policy's trained gains and its whole trained joint range (stm32_zeuss
robot_config.h). So the residual this node sends is the policy's target minus that pose, and the
drives track the target exactly. The stored gait plays no part.

Two rates, both from training. The command stream runs at 250 Hz, because the board interpolates
over it and faults if it stops. The network runs at 50 Hz on every fifth tick, and its target is
held between. The policy's own action filter (a_f = 0.5 a_f + 0.5 a) is inside the runtime.

Enable is withheld until every Guards check passes, and a fall stands the board down and LATCHES:
a fallen robot is not one to re-arm automatically. STOP acknowledges it. dry_run runs everything
but sends zero: in policy mode zero is the standing pose, so a released dry run STANDS, with the
policy computing what it would do.

STARTING FROM A STANDING ROBOT (the soft start). START arms into the HOLD: the board ramps every
joint over 3 s from where it stands to the policy's standing pose (knees 23 deg bent, hips 11.5
forward, toes 11.5 up) and holds it, the clock frozen at 0. WALK releases it once the release
guards pass (policy mode, at the pose, upright, both foot switches pressed): the clock starts
and the policy takes over from its standing pose, exactly as training started.

release:=false stops after the hold: armed, standing at the pose, nothing walking. That is the
first thing to run on the robot.

OPERATOR CONTROL (the GUI, or `ros2 service call`). Three std_srvs/Trigger
services, and a status topic:

    zeus/commander/start   enable: arm into the HOLD (not walking)
    zeus/commander/walk    release the hold to the policy - accepted only when
                           the node reports "ready" (holding, every guard clear)
    zeus/commander/stop    enable off: the board idles every axis. Also the
                           acknowledgement that clears a fall latch.
    zeus/commander/gait_hold  STORED GAIT ONLY: arm into the hold with none of
                           the guards below - no feet, roll, pose, phase,
                           estimator or health check
    zeus/commander/gait_walk  STORED GAIT ONLY: play the gait with zero
                           residual - from GAIT HOLD's hold, or straight from
                           idle (the board ramps into the running stride). Not
                           from the policy's hold: the board is in policy mode
                           until it disarms
    zeus/commander_status  std_msgs/String, JSON, 10 Hz: mode, blockers, ...

STORED GAIT ONLY (2026-12-04, the builder's call): the hard-coded gait. No
network, no start condition: the board's stored gait, open loop, NOT policy
mode. Its stops are the jammed-joint watch, the board going quiet, and a torso
tilt stop that is OFF by default since 2026-12-05 (-p gait_tilt_stop_deg:=20.0
puts it back; it reads the IMU ALONE - zeus_link/tilt.py ImuTilt - and the
estimator, foot switches and spring encoders play no part). With the stop on,
the one refusal left is a stop that cannot see: an IMU fault, or no gravity
reading from it.

Any stop - a fall, a fault during the ramp, the stop service - leaves enable
OFF. Nothing re-arms on its own; START has to be pressed again.
"""

from __future__ import annotations

import json
import os
import time

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from zeus_link.precheck import JamWatch, return_refusal
from zeus_link.tilt import ImuTilt
from zeus_link.nexus_proto import (HEALTH_IMU, HEALTH_NAMES, JOINT_NAMES, NUM_JOINTS, SAFETY_ARMED,
                                   SAFETY_FAULT, SAFETY_IDLE, STREAM_ARM_BLOCKED, STREAM_HOLD,
                                   STREAM_POLICY, STREAM_RAMP, STREAM_RETURN)
from zeus_link.qos import COMMAND_QOS, STATE_QOS
from std_msgs.msg import String
from std_srvs.srv import Trigger
from zeus_msgs.msg import NexusCommand, NexusState

from . import config as C
from .obs_adapter import Guards, Leveler, ObsAdapter
from .policy_runtime import Policy

RATE_HZ = float(C.LOOP_HZ)
HANDSHAKE_TICKS = 50        # board must read IDLE/ARMED this long before enabling
STALE_SEC = 0.02            # no new state for 20 ms -> hold the last command
HALT_STALE_SEC = 0.1        # none for 100 ms -> stop, and stay stopped
TIMING_FIELDS = "state_seq,state_rx_ns,act_start_ns,act_end_ns,publish_ns"


class TimingLog:
    """
    One row per policy action, so `latency_report` can time every stage from
    the board measuring a state to the board applying what the policy made of
    it (2026-11-27: training allowed 0-20 ms of extra delay; nobody had
    measured ours). time.monotonic_ns, the clock the flight recorder stamps
    with, so the two line up without guessing.

    Rows only while the policy acts (50 a second). A file that cannot be
    written turns the log off - it must never be the thing that stops a walk.
    """

    def __init__(self, directory: str):
        self.dir = os.path.expanduser(directory) if directory else ""
        self.f = None

    def row(self, *values):
        if not self.dir:
            return
        try:
            if self.f is None:
                os.makedirs(self.dir, exist_ok=True)
                name = time.strftime("policy_timing_%Y%m%d_%H%M%S.csv")
                self.f = open(os.path.join(self.dir, name), "w", buffering=1)
                self.f.write(TIMING_FIELDS + "\n")
            self.f.write(",".join(str(int(v)) for v in values) + "\n")
        except OSError:
            self.dir = ""


def health_names(mask: int) -> list:
    return [n for bit, n in HEALTH_NAMES.items() if mask & bit]


class RLPolicyNode(Node):

    def __init__(self):
        super().__init__('rl_policy')
        self.enable = bool(self.declare_parameter('enable', False).value)
        self.dry_run = bool(self.declare_parameter('dry_run', True).value)
        self.release = bool(self.declare_parameter('release', True).value)
        self.timing = TimingLog(str(self.declare_parameter('timing_dir', '~/zeus_logs').value))
        self.timing_row = None      # this tick's action, completed when it is published
        self.state_rx_ns = 0        # when the newest state reached this node

        self.policy = Policy()
        # The board joint each of the policy's joints is: a mismatch here is a target sent to the
        # wrong joint, so it is a refusal to start, not a warning.
        if list(self.policy.joints) != list(C.SIM_JOINTS):
            raise RuntimeError(f"policy joints {self.policy.joints} are not config.SIM_JOINTS")
        for n, (i, _sign) in C.BOARD_MAP.items():
            if JOINT_NAMES[i] != C.BOARD_NAMES[n]:
                raise RuntimeError(f"config.BOARD_MAP sends {n} to board joint {i}, which is "
                                   f"{JOINT_NAMES[i]}, not {C.BOARD_NAMES[n]}")
        self.adapter = ObsAdapter(self.policy)
        # Where the board's IMU reference point is in the policy's base frame (config.IMU_IN_BASE).
        self.adapter.imu_in_base = np.array(self.declare_parameter(
            'imu_in_base', C.IMU_IN_BASE.tolist()).value, dtype=np.float64)
        self.gate = Guards(self.adapter)
        self.decim = int(round(RATE_HZ / self.policy.policy_hz))
        self.q_target = self.gate.stand_board.copy()    # board rad, held between policy steps
        self.session_policy = False     # the arm in progress is the policy's (policy mode)
        # STORED GAIT ONLY: no policy, no guards, this tilt as the stop - the
        # IMU's own (zeus_link/tilt.py ImuTilt), not the estimator's: since
        # 2026-12-05 the estimator, foot switches and spring encoders play no
        # part in the stored gait.
        self.gait_only = False
        self.imu_tilt = ImuTilt()
        self.leveler = Leveler()            # auto-level in the hold (config.py LEVEL_*)
        # 0 = NO tilt stop at all (the builder's call, 2026-12-05: "just run
        # it"): nothing about tilt or the IMU stops or refuses the stored gait.
        # -p gait_tilt_stop_deg:=20.0 puts the stop back.
        self.gait_tilt_stop_deg = float(self.declare_parameter(
            'gait_tilt_stop_deg', 0.0).value)

        self.state = None
        self.state_time = 0.0       # when seq last advanced
        self.confirmed = 0
        self.handshake_done = False
        self.engaged = False
        self.staged = False         # armed into the soft-start hold, not released
        self.tick = 0
        self.fall = None
        self.last_tick = None
        self.peak_rad = 0.0

        self.mode = "handshake"
        self.blockers = []
        self.stop_reason = None
        self.last_cmd = None        # what went out last, repeated through a short gap

        self.create_subscription(NexusState, 'zeus/state', self.on_state, STATE_QOS)
        self.pub = self.create_publisher(NexusCommand, 'zeus/command', COMMAND_QOS)
        self.status_pub = self.create_publisher(String, 'zeus/commander_status', 10)
        self.create_service(Trigger, 'zeus/commander/start', self.on_start)
        self.create_service(Trigger, 'zeus/commander/walk', self.on_walk)
        self.create_service(Trigger, 'zeus/commander/stop', self.on_stop)
        self.create_service(Trigger, 'zeus/commander/return', self.on_return)
        self.create_service(Trigger, 'zeus/commander/gait_hold', self.on_gait_hold)
        self.create_service(Trigger, 'zeus/commander/gait_walk', self.on_gait_walk)
        self.returning = False      # BACK TO STANDING asked for, until the next START/stop
        self.jam = JamWatch(JOINT_NAMES)
        self.create_timer(1.0 / RATE_HZ, self.step)
        self.create_timer(0.1, self.publish_status)

        m = self.policy.manifest
        self.get_logger().info(
            f"{m['name']}: obs {self.policy.obs_dim}, {self.policy.nj} absolute joint targets at "
            f"{self.policy.policy_hz:.0f} Hz, {C.V_CMD:.2f} m/s, clock {C.GAIT_PERIOD_S:.1f} s. "
            f"enable {str(self.enable).lower()}, dry_run {str(self.dry_run).lower()}")
        if self.enable and not self.dry_run:
            self.get_logger().warn("LIVE: the policy will command the robot once every guard passes")

    def on_state(self, msg):
        if self.state is None or msg.seq != self.state.seq:
            self.state_time = time.monotonic()
            self.state_rx_ns = time.monotonic_ns()
        self.state = msg
        self.imu_tilt.update(msg.imu_gyro, msg.imu_accel, msg.timestamp_us)

    def disengage(self):
        self.engaged = False
        self.staged = False
        self.adapter.reset()
        self.policy.reset()
        self.q_target = self.gate.stand_board.copy()

    def halt(self, reason: str):
        """Every stop ends here: enable off, and it stays off until START."""
        self.disengage()
        self.enable = False
        self.release = False
        self.returning = False
        self.gait_only = False
        self.stop_reason = reason
        self.leveler.clear()                # the next hold levels afresh
        self.adapter.R_level = np.eye(3)

    # ---- operator ------------------------------------------------------------

    def on_start(self, _req, resp):
        if self.fall is not None:
            resp.success, resp.message = False, (f"latched after a fall ({self.fall}) - "
                                                 "press STOP to acknowledge, then START")
            return resp
        if self.enable and self.gait_only:
            resp.success, resp.message = False, ("running the stored gait only - STOP first, "
                                                 "then START for the policy")
            return resp
        self.enable = True
        self.release = False
        self.returning = False
        self.stop_reason = None
        self.get_logger().warn("START: arming into the HOLD, policy mode")
        resp.success, resp.message = True, ("arming into the hold - the robot ramps to the "
                                            "policy's standing pose")
        return resp

    def on_walk(self, _req, resp):
        if self.gait_only:
            resp.success, resp.message = False, ("this hold is the stored gait's - GAIT WALK "
                                                 "plays it; STOP, then START, for the policy")
            return resp
        if self.mode != "ready":
            resp.success = False
            resp.message = f"not ready to walk (mode {self.mode})" + (
                ": " + "; ".join(self.blockers) if self.blockers else "")
            return resp
        self.release = True
        self.get_logger().warn("WALK: releasing the hold to the policy"
                               + (" - DRY RUN, it stands at the pose" if self.dry_run else ""))
        resp.success, resp.message = True, "released to the policy"
        return resp

    def on_return(self, _req, resp):
        s = self.state
        ok, msg = return_refusal(self.enable,
                                 None if s is None else s.safety_state,
                                 0 if s is None else s.stream_flags,
                                 None if s is None else s.joint_pos)
        if ok:
            # From anywhere (2026-11-24): walking, holding, stopped, even
            # latched after a fall - pressing this IS the operator's
            # acknowledgement. The way back goes through stage(), which sends
            # enable + hold + return; out of idle the board arms straight into
            # it, out of the gait it starts from the measured pose.
            if self.fall is not None:
                self.get_logger().warn(f"BACK TO STANDING clears the fall latch ({self.fall})")
                self.fall = None
            if self.engaged:
                self.disengage()
                self.staged = True
            self.enable = True
            self.returning = True
            self.release = False
            self.gait_only = False      # the way back is stage()'s, not the gait's
            self.stop_reason = None
            self.get_logger().warn("BACK TO STANDING: " + msg)
        resp.success, resp.message = ok, msg
        return resp

    # ---- stored gait only ----------------------------------------------------

    def _gait_refusal(self):
        """Why a GAIT button cannot act now, or None. Not a start condition on
        the robot - feet, roll, pose and phase are deliberately not looked at -
        only what makes the request meaningless or the tilt stop blind."""
        if self.fall is not None:
            return f"latched after a fall ({self.fall}) - press STOP to acknowledge first"
        if self.returning:
            return "going back to the standing pose - STOP first"
        if self.engaged and not self.gait_only:
            return "the policy is walking - STOP first"
        if self.state is None:
            return "no state from the board"
        if self.gait_tilt_stop_deg <= 0.0:
            return None
        blind = self.imu_tilt.why_blind(self.state.health, HEALTH_IMU)
        if blind:
            return "the tilt stop cannot work: " + blind
        tilt = self.imu_tilt.deg
        if tilt > self.gait_tilt_stop_deg:
            return (f"torso already tilted {tilt:.1f} deg, past the {self.gait_tilt_stop_deg:.0f} "
                    "deg stop - it would stop on the first tick")
        return None

    def on_gait_hold(self, _req, resp):
        if self.gait_only and self.staged and not self.release:
            resp.success, resp.message = True, "already holding for the stored gait"
            return resp
        why = self._gait_refusal()
        if why is None and self.enable:
            why = f"already running ({self.mode}) - STOP first"
        if why:
            resp.success, resp.message = False, why
            return resp
        self.enable, self.gait_only = True, True
        self.release = False
        self.stop_reason = None
        self.get_logger().warn("GAIT HOLD: arming into the hold for the STORED GAIT ONLY - "
                               "no policy, no start checks")
        resp.success, resp.message = True, ("arming into the hold - stored gait only, "
                                            "no start checks; GAIT WALK plays it")
        return resp

    def on_gait_walk(self, _req, resp):
        if self.engaged and self.gait_only:
            resp.success, resp.message = True, "already walking the stored gait"
            return resp
        why = self._gait_refusal()
        if why is None and self.enable and self.session_policy:
            # The board latched POLICY MODE when it armed for the policy's hold (protocol v13): its
            # reference is the policy's standing pose, not the hard-coded gait, until it disarms.
            # Released from here it would just stand there. Before v13 both holds were the stored
            # gait's, and GAIT WALK played it from either.
            why = ("holding in policy mode - the hard-coded gait needs the board armed for it: "
                   "STOP, then GAIT WALK (or GAIT HOLD)")
        if why:
            resp.success, resp.message = False, why
            return resp
        # From the stored gait's own hold, or from idle, when the board ramps
        # straight into the running stride. Not from the policy's (above).
        from_hold = self.enable and self.staged
        self.enable, self.gait_only, self.release = True, True, True
        self.stop_reason = None
        self.get_logger().warn(
            "GAIT WALK: STORED GAIT ONLY, zero residual, no start checks - "
            + (f"stops at {self.gait_tilt_stop_deg:.0f} deg tilt" if self.gait_tilt_stop_deg > 0
               else "NO tilt stop")
            + ("" if from_hold else "; arming, the board ramps into the stride over 3 s"))
        resp.success, resp.message = True, (
            "stored gait released - no policy" if from_hold else
            "arming straight into the stored gait - the board ramps into the stride over 3 s")
        return resp

    def on_stop(self, _req, resp):
        was = self.mode
        self.fall = None                # STOP is the acknowledgement of a fall
        self.halt("operator STOP")
        self.stand_down()
        self.get_logger().warn(f"STOP (was {was}): enable off, the board idles the drives")
        resp.success, resp.message = True, "stopped: drives idle"
        return resp

    def publish_status(self):
        msg = String()
        msg.data = json.dumps({
            "node": "rl_policy",
            "mode": self.mode,
            "blockers": self.blockers,
            "enabled": bool(self.enable),
            "release": bool(self.release),
            "dry_run": bool(self.dry_run),
            "can_walk": True,
            "can_gait": True,
            "gait_only": bool(self.gait_only),
            "gait_tilt_stop_deg": round(self.gait_tilt_stop_deg, 1),
            "imu_tilt_deg": (None if self.imu_tilt.deg is None else round(self.imu_tilt.deg, 2)),
            "level": self.leveler.info,
            "residual_peak_deg": round(float(np.degrees(self.peak_rad)), 2),
            "fall": self.fall,
            "stop_reason": self.stop_reason,
            "policy": self.policy.manifest.get("name", "?"),
            "policy_mode": bool(self.state is not None
                                and int(self.state.stream_flags) & STREAM_POLICY),
        })
        self.status_pub.publish(msg)

    def step(self):
        now = time.monotonic()
        if self.last_tick is not None and now - self.last_tick > 3.0 / RATE_HZ:
            self.get_logger().warn(f"tick late by {1e3 * (now - self.last_tick):.1f} ms",
                                   throttle_duration_sec=2.0)
        self.last_tick = now

        cmd = NexusCommand()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.residual_rad = [0.0] * NUM_JOINTS
        cmd.enable = False

        s = self.state
        age = (now - self.state_time) if s is not None else float("inf")
        fresh = age < STALE_SEC

        # A joint far from its command and not moving is jammed, not slow:
        # stop before it is pushed any harder (precheck.JamWatch).
        if fresh and (self.engaged or self.staged) and s.safety_state == SAFETY_ARMED:
            why = self.jam.update(s.act_target, s.joint_pos, s.joint_vel, now)
            if why:
                self.get_logger().error("STOP: " + why)
                self.halt(why)
        else:
            self.jam.reset()

        self.blockers = []
        if not self.handshake_done:
            # enable false until the link node is listening AND the board says
            # IDLE or ARMED - which is what clears a latched fault
            ready = (fresh and self.pub.get_subscription_count() > 0
                     and s.safety_state in (SAFETY_IDLE, SAFETY_ARMED))
            self.confirmed = self.confirmed + 1 if ready else 0
            self.handshake_done = self.confirmed >= HANDSHAKE_TICKS
            self.mode = "handshake"
        elif self.fall is not None:
            self.disengage()
            self.mode = "fallen"
        elif age > HALT_STALE_SEC:
            # A tenth of a second blind is not a hiccup: stop, and stay stopped.
            if self.engaged or self.staged:
                self.get_logger().error(f"STOP: no state from the board for {1e3 * age:.0f} ms")
                self.halt("the board's state stopped arriving")
            self.mode = "no_state"
        elif not fresh and (self.engaged or self.staged) and self.last_cmd is not None:
            # A short gap - DDS delivery or a loaded Pi, measured on the fake
            # board at >20 ms under test load. Keep sending exactly what went
            # out last: the board keeps interpolating towards it, and its own
            # link watchdog is 200 ms. Disarming here dropped the robot out of
            # its ramp; doing nothing would let the board's link fault do it.
            self.last_cmd.header.stamp = self.get_clock().now().to_msg()
            self.pub.publish(self.last_cmd)
            return
        elif not fresh:
            self.mode = "no_state"
        elif not self.enable:
            if self.engaged or self.staged:
                self.disengage()
            self.mode = "watching"
        elif not self.engaged and not self.staged and self.returning:
            # Going home needs none of the arm guards - not the estimator, not
            # the feet, not an upright torso: that is what it is for.
            self.session_policy = False
            self.staged = True
            self.mode = "returning"
            self.stage(s, cmd)
        elif not self.engaged and not self.staged and self.gait_only:
            # STORED GAIT ONLY: none of the arm guards.
            self.session_policy = False
            self.staged = True
            self.mode = "gait_arming"
            self.get_logger().warn("stored gait only: arming, no guards"
                                   + ("" if self.release else " - into the hold"))
            self.stage_gait(s, cmd)
        elif not self.engaged and not self.staged:
            why = self.gate.arm_blockers(s, health_names)
            if why:
                self.mode, self.blockers = "blocked", why
                self.get_logger().info("not arming: " + "; ".join(why),
                                       throttle_duration_sec=2.0)
            else:
                self.session_policy = True
                self.staged = True
                self.mode = "arming"
                self.get_logger().warn("arm guards clear: arming into HOLD, policy mode - the "
                                       "board ramps to the standing pose over 3 s")
                self.stage(s, cmd)
        elif self.staged and self.gait_only:
            self.stage_gait(s, cmd)
        elif self.staged:
            self.stage(s, cmd)
        elif self.gait_only:
            self.run_gait(s, cmd)
        else:
            self.mode = "walking"
            self.run_policy(s, cmd)

        self.pub.publish(cmd)
        self.last_cmd = cmd
        if self.timing_row is not None:
            self.timing.row(*self.timing_row, time.monotonic_ns())
            self.timing_row = None

    def stage(self, s, cmd):
        """Armed into the hold: keep it there, and release when allowed."""
        if not self.returning and (s.health or self.adapter.tilt_deg(s.quat) > C.MAX_TILT_DEG):
            # Something went wrong while the robot was being moved to the pose.
            # Stand down, and STAY down: START has to be pressed again.
            reason = ("health faults during the soft start: " + ", ".join(health_names(s.health))
                      if s.health else "torso past the tilt limit during the soft start")
            self.get_logger().error("STOP: " + reason)
            self.halt(reason)
            self.mode = "stopped"
            return

        cmd.enable = True
        cmd.hold = True
        cmd.return_home = self.returning
        cmd.policy = self.session_policy
        if s.stream_flags & STREAM_RETURN:
            # The board's going back is final until disarm, whatever is sent
            # now - a START pressed at home does not head out again.
            self.mode = "returning" if s.stream_flags & STREAM_RAMP else "home"
            self.blockers = [] if self.returning else ["at the standing pose: STOP, then START"]
            self.get_logger().info("back at the standing pose - STOP to idle the drives"
                                   if self.mode == "home" else "going back to the standing pose",
                                   throttle_duration_sec=2.0)
            return
        if s.stream_flags & STREAM_ARM_BLOCKED and self.returning:
            # BACK TO STANDING arms whatever has a position (2026-12-13), so
            # refused means none had one.
            self.mode, self.blockers = "arm_refused", [
                "the board refuses to arm: no joint reports a position "
                "(drives off, or the ankles not zeroed)"]
            self.get_logger().warn("board refuses to go back: no joint reports a position",
                                   throttle_duration_sec=2.0)
            return
        if s.stream_flags & STREAM_ARM_BLOCKED:
            self.mode, self.blockers = "arm_refused", [
                "the board refuses to arm: a joint has no position (zero the ankles)"]
            self.get_logger().warn("board refuses to arm: a joint has no position "
                                   "(zero the ankles: ros2 run zeus_bringup zeus zero-ankles)",
                                   throttle_duration_sec=2.0)
            return
        if s.stream_flags & STREAM_RAMP:
            self.mode = "ramping"
            self.get_logger().info("ramping to the standing pose", throttle_duration_sec=1.0)
            return
        if not s.stream_flags & STREAM_HOLD:
            self.mode = "arming"
            return      # not armed yet: the board is bringing the drives up

        # Auto-level against the legs before anything looks at the tilt (config.py LEVEL_*).
        level_why = self.leveler.update(s)
        self.adapter.R_level = self.leveler.R_fix if self.leveler.valid else np.eye(3)
        why = self.gate.arm_blockers(s, health_names) + self.gate.release_blockers(s)
        if level_why:
            why = [level_why] + why
        self.blockers = why
        if not self.release:
            self.mode = "holding" if why else "ready"
            self.get_logger().info("HOLDING the standing pose"
                                   + (" - would not release: " + "; ".join(why) if why else
                                      " - ready to walk"),
                                   throttle_duration_sec=2.0)
            return
        if why:
            self.mode = "holding"
            self.get_logger().info("holding, not releasing: " + "; ".join(why),
                                   throttle_duration_sec=2.0)
            return

        self.staged = False
        self.engaged, self.tick = True, 0
        self.adapter.arm(s.quat)            # heading frame fixed here, action filter at rest
        self.q_target = self.gate.stand_board.copy()
        self.get_logger().warn(f"released at phase {s.phase:.3f}: the clock starts, policy engaged; "
                               f"auto-level {self.leveler.info}")
        cmd.hold = False
        self.run_policy(s, cmd)

    def gait_tilt_stop(self, s):
        """True if the gait-only run had to stop this tick (and has)."""
        if s.safety_state == SAFETY_FAULT:
            # The board idled the drives itself and ignores enable:true until
            # it has seen enable:false - sending true on would leave the page
            # saying "arming" forever (gait_passthrough_node, the same lesson).
            why = "board fault" + (f" ({', '.join(health_names(s.health))})" if s.health else "")
            self.get_logger().error(f"STOP (stored gait only): {why}")
            self.halt(why)
            self.mode = "stopped"
            return True
        if self.gait_tilt_stop_deg <= 0.0:
            return False                      # no tilt stop: run it
        blind = self.imu_tilt.why_blind(s.health, HEALTH_IMU)
        if blind:
            self.get_logger().error("STOP (stored gait only): the tilt stop went blind - " + blind)
            self.halt("stored gait only: tilt stop blind - " + blind)
            self.mode = "stopped"
            return True
        tilt = self.imu_tilt.deg
        if tilt > self.gait_tilt_stop_deg:
            # A fall: latched like the policy's, STOP acknowledges it.
            self.fall = f"tilt {tilt:.1f} deg (stored gait only, stop at {self.gait_tilt_stop_deg:.0f})"
            self.get_logger().error(f"STOP: {self.fall}. Drives idled; press STOP to "
                                    "acknowledge.")
            self.halt(f"fall: {self.fall}")
            self.mode = "fallen"
            return True
        return False

    def stage_gait(self, s, cmd):
        """STORED GAIT ONLY, before the stride runs: arming, the ramp, the hold.
        Nothing but the tilt stop is checked, and the hold is released the
        moment GAIT WALK asks - by clearing HOLD, the board does the rest."""
        if self.gait_tilt_stop(s):
            return
        cmd.enable = True
        cmd.hold = not self.release
        cmd.policy = False
        self.blockers = []
        f = s.stream_flags
        if f & STREAM_ARM_BLOCKED:
            self.mode, self.blockers = "arm_refused", [
                "the board refuses to arm: a joint has no position (zero the ankles)"]
            return
        if s.safety_state != SAFETY_ARMED:
            self.mode = "gait_arming"
            return
        if f & STREAM_RAMP:
            self.mode = "gait_ramping"
            return
        if f & STREAM_HOLD:
            # Asked to walk: HOLD went out clear above; the next state shows
            # the stride running.
            self.mode = "gait_holding"
            self.get_logger().info("stored gait only: HOLDING the start pose - GAIT WALK plays "
                                   "the gait", throttle_duration_sec=2.0)
            return
        if not self.release:
            self.mode = "gait_arming"       # armed, the hold not reported yet
            return
        self.staged = False
        self.engaged = True
        self.get_logger().warn(f"stored gait only: the stride is running from phase "
                               f"{s.phase:.3f}, zero residual")
        self.run_gait(s, cmd)

    def run_gait(self, s, cmd):
        """STORED GAIT ONLY, the stride running: zero residual, the tilt stop."""
        if self.gait_tilt_stop(s):
            return
        self.mode = "gait_walking"
        cmd.enable = True
        cmd.hold = False
        cmd.policy = False
        if s.safety_state == SAFETY_ARMED:
            t = self.imu_tilt.deg
            self.get_logger().info(f"stored gait only: phase {s.phase:.2f}, IMU tilt "
                                   + ("-" if t is None else f"{t:.1f}") + " deg",
                                   throttle_duration_sec=2.0)

    def run_policy(self, s, cmd):
        why = self.gate.fallen(s)
        if why is None and self.tick % self.decim == 0:
            t0 = time.monotonic_ns()
            obs = self.adapter.build(s)
            if obs is None:
                why = "state went non-finite"
            else:
                self.q_target = self.adapter.joints_to_board(self.policy.step(obs), NUM_JOINTS)
                self.timing_row = (s.seq, self.state_rx_ns, t0, time.monotonic_ns())
        residual = self.q_target - np.asarray(s.ref_angle, dtype=np.float64)
        if why is None and not np.isfinite(residual).all():
            why = "the residual went non-finite"
        if why is None and np.abs(residual).max() > C.BOARD_POLICY_RESIDUAL_LIMIT_RAD:
            # Cannot happen with a policy whose targets stay in its own range - so a bug, here or
            # in the board's reference, and not one to send for the board to refuse ten times.
            why = (f"residual {np.degrees(np.abs(residual).max()):.0f} deg, past what the board "
                   "accepts in policy mode")
        if why is not None:
            self.fall = why
            self.get_logger().error(f"STOP: {why}. Drives idled; press STOP to acknowledge, "
                                    "then START to go again.")
            self.halt(f"fall: {why}")
            return

        self.tick += 1
        self.peak_rad = max(self.peak_rad, float(np.abs(residual).max()))
        cmd.enable = True
        cmd.policy = True
        if not self.dry_run:
            cmd.residual_rad = residual.astype(np.float32)
        if s.safety_state == SAFETY_ARMED:
            self.get_logger().info(
                f"{'DRY RUN, sending zero - standing at the pose; ' if self.dry_run else ''}"
                f"target off the standing pose by up to {np.degrees(self.peak_rad):.1f} deg, "
                f"phase {s.phase:.2f}", throttle_duration_sec=2.0)

    def stand_down(self):
        cmd = NexusCommand()
        cmd.header.stamp = self.get_clock().now().to_msg()
        cmd.residual_rad = [0.0] * NUM_JOINTS
        cmd.enable = False
        try:
            for _ in range(3):
                self.pub.publish(cmd)
        except Exception:
            # The context can die between rclpy.ok() and here on ctrl-c. The
            # robot is idled regardless: commands stop, the link node sends
            # enable false on its own way out, and the board's 200 ms link
            # fault takes the drives if neither gets there.
            pass


def main(args=None):
    rclpy.init(args=args)
    node = RLPolicyNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # Ctrl-C can surface from inside an rclpy read as a RuntimeError while
        # the context is being torn down (Jazzy). After shutdown has begun
        # it is noise; while ROS is still running it is a real error.
        if rclpy.ok():
            raise
    finally:
        if rclpy.ok():
            node.stand_down()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
