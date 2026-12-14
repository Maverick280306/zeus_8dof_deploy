"""
The one process that talks to the STM32.

Only one program can hold the serial port, so everything else on the Pi - the
policy, rerun, a bag recording, `ros2 topic echo` - goes through this node.

    STM32 ──USB 1 kHz──► link_node ──► /zeus/state    zeus_msgs/NexusState
                                   ──► /joint_states  sensor_msgs/JointState
    STM32 ◄──USB 250 Hz── link_node ◄── /zeus/command zeus_msgs/NexusCommand

Services:
    /zeus/stand_down   std_srvs/Trigger   latch: forward every command with
                                          enable false, and send one now
    /zeus/resume       std_srvs/Trigger   release that latch
    /zeus/set_gains    zeus_msgs/SetGains write drive gains, between runs only
    /zeus/zero_ankles  std_srvs/Trigger   both ankle drives' position := 0, while
                                          disarmed only - asserts the feet are flat.
                                          Also done AUTOMATICALLY once at start
                                          (zero_ankles_on_start, default true):
                                          whatever the ankles read then is zero.

Parameters (zeus_bringup/config/link.yaml):
    port                 "auto" or a device path
    joint_state_rate_hz  /joint_states rate; 0 disables it
    stats_period_sec     how often to log link health
    frame_id             header.frame_id for published messages
    record               true: flight-record every byte, both directions,
                         from the moment the port opens (flight_log.py)
    record_dir           where recordings go; one zeus_<date>_<time>.flt per run

Reading and publishing are decoupled. NexusLink's thread drains the port at
1 kHz no matter what; this node's publish thread takes the newest packet each
time it is ready. If publishing ever falls behind, packets are skipped - never
queued - so /zeus/state cannot go stale. The periodic log shows both rates.
"""

from __future__ import annotations

import math
import threading
import time

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.logging import get_logger
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_srvs.srv import Trigger
from zeus_msgs.srv import SetGains
from zeus_msgs.msg import NexusCommand, NexusState

from .convert import (POLICY_RESIDUAL_LIMIT_TURNS, RESIDUAL_LIMIT_TURNS, fill_state_msg,
                      joint_state_arrays, names_of, residual_rad_to_turns)
from .flight_log import FlightRecorder, default_path, make_room
from .joint_memory import JointMemory
from .nexus_link import NexusLink
from .nexus_proto import (ACT_TELEM_FRESH, CMD_HOLD, CMD_POLICY, CMD_RETURN, CMD_ZERO_ANKLES, HEALTH_NAMES, JOINT_INDEX, JOINT_NAMES,
                          NUM_JOINTS, PROTO_VERSION, SAFETY_ARMED, SAFETY_NAMES,
                          STREAM_ANKLES_ZEROED, STREAM_LEG_TEST)
from .odrive_names import axis_state_name, error_names
from .ports import PortError, find_port
from .qos import COMMAND_QOS, STATE_QOS

FUSION_NAMES = {0: "INVALID", 1: "CONVERGING", 2: "OK"}

# No packet for this long after opening the port gets a specific warning. The
# port opening is not proof of a running robot: a board flashed with a test
# mode in nexus_mode.h enumerates the same USB device and never sends a packet.
FIRST_PACKET_WARN_SEC = 2.0


class LinkNode(Node):

    def __init__(self) -> None:
        super().__init__("zeus_link")

        requested = self.declare_parameter("port", "auto").value
        self._js_rate = float(self.declare_parameter("joint_state_rate_hz", 100.0).value)
        stats_period = float(self.declare_parameter("stats_period_sec", 5.0).value)
        self._frame_id = str(self.declare_parameter("frame_id", "base_link").value)
        # On by default. The run worth looking at afterwards is never the one
        # somebody remembered to record, and at ~1.5 GB an hour it costs less
        # than having to reproduce a fall.
        record = bool(self.declare_parameter("record", True).value)
        record_dir = str(self.declare_parameter("record_dir", "~/zeus_logs").value)
        # Oldest recordings go first when the card runs low (KEEP protects the
        # ones worth keeping): a full card stopped the robot launching at all.
        min_free_gb = float(self.declare_parameter("record_min_free_gb", 4.0).value)

        self._port = find_port(requested)   # PortError propagates to main()

        self._state_pub = self.create_publisher(NexusState, "zeus/state", STATE_QOS)
        # The same state at a display rate. Anything that only LOOKS - the GUI,
        # a monitor - subscribes here: a Python node handling all 1000 a second
        # starves its own threads (the GUI's web server answered in up to 2.2 s,
        # and its dead-man fired on heartbeats that were sent but not handled).
        viz_rate = float(self.declare_parameter("viz_rate_hz", 50.0).value)
        self._viz_period = 1.0 / viz_rate if viz_rate > 0.0 else 0.0
        self._viz_pub = (self.create_publisher(NexusState, "zeus/state_viz", STATE_QOS)
                         if viz_rate > 0.0 else None)
        self._js_pub = (self.create_publisher(JointState, "joint_states", 10)
                        if self._js_rate > 0.0 else None)
        self.create_subscription(NexusCommand, "zeus/command", self._on_command, COMMAND_QOS)
        self.create_service(Trigger, "zeus/stand_down", self._on_stand_down)
        self.create_service(Trigger, "zeus/resume", self._on_resume)
        self.create_service(SetGains, "zeus/set_gains", self._on_set_gains)
        self.create_service(Trigger, "zeus/zero_ankles", self._on_zero_ankles)
        self.create_service(Trigger, "zeus/accept_joint_angles", self._on_accept_joint_angles)
        # Last angle of each motor-encoder joint, across power cycles - see
        # joint_memory.py. Off unless a file is given (link.yaml gives one on
        # the robot; tests and the fake board run without it).
        mem_file = str(self.declare_parameter("joint_memory_file", "").value)
        mem_joints = list(self.declare_parameter("joint_memory_joints", ["right_hip_roll"]).value)
        mem_tol = float(self.declare_parameter("joint_memory_tol_deg", 3.0).value)
        self._memory = (JointMemory(mem_file, mem_joints, list(JOINT_NAMES), math.radians(mem_tol))
                        if mem_file else None)
        if self._memory is not None:
            last = ", ".join(f"{k} {math.degrees(v):+.2f} deg" for k, v in self._memory.stored.items())
            self.get_logger().info(f"joint memory {self._memory.path}: "
                                   + (last or "nothing stored yet - the first reading is taken"))
        # Whatever the ankles read when this node starts IS their zero. The
        # builder sets the feet flat before launching; the ankle drives keep no
        # usable zero across a reboot (motor-side encoders through 15:1), so
        # this is done every session, automatically, instead of by a button
        # that could be forgotten. Retried until an ankle drive reports and the
        # zero is confirmed - for each ankle that reports then; never while
        # armed. An ankle drive that is off is skipped, not waited for.
        self._auto_zero = bool(self.declare_parameter("zero_ankles_on_start", True).value)
        # Until that first zero has happened, every command goes out with
        # enable false while an ankle is reporting: an arm before it would
        # leave that ankle on whatever stale zero it came up with, and once
        # armed the zero is refused.
        self._zero_pending = self._auto_zero
        if self._auto_zero:
            self._auto_zero_timer = self.create_timer(0.5, self._auto_zero_ankles)

        self._stood_down = False
        self._published = 0
        self._commands = 0
        self._last_rx_packets = 0
        self._last_published = 0
        self._last_commands = 0
        self._last_report = time.monotonic()
        self._opened_at = time.monotonic()

        # What was last reported, so the log carries changes rather than a
        # repeat of the same state 1000 times a second.
        self._seen_safety = None
        self._seen_source = None
        self._seen_fusion = None
        self._seen_health = None
        self._seen_act_error = [0] * NUM_JOINTS
        self._seen_act_state = [None] * NUM_JOINTS

        self._stop = threading.Event()
        self._new_packet = threading.Event()
        # Created BEFORE the link starts, so the recording begins with the
        # first byte the board sends - t+0 - not with the first packet parsed.
        self._recorder = None
        if record:
            gone = make_room(record_dir, int(min_free_gb * (1 << 30)))
            if gone:
                self.get_logger().warn(
                    f"low disk: removed the {len(gone)} oldest recordings to keep "
                    f"{min_free_gb:.0f} GB free (protect one by naming it in "
                    f"{record_dir}/KEEP)")
            try:
                self._recorder = FlightRecorder(default_path(record_dir), port=self._port,
                                                proto_version=PROTO_VERSION)
            except OSError as exc:
                self.get_logger().error(f"flight recorder could not start: {exc}")
        self._recorder_warned = False

        self._link = NexusLink(self._port, on_packet=lambda _pkt: self._new_packet.set(),
                               recorder=self._recorder)
        self._link.start()

        self._pub_thread = threading.Thread(target=self._publish_loop,
                                            name="zeus-publish", daemon=True)
        self._pub_thread.start()

        self.create_timer(stats_period, self._report)

        self.get_logger().info(
            f"link open on {self._port}"
            + ("" if requested == "auto" else " (set by the port parameter)")
            + f"; publishing zeus/state, joint_states at {self._js_rate:g} Hz")
        self.get_logger().info(
            f"flight recording to {self._recorder.path}" if self._recorder is not None
            else "flight recording OFF")

    # ---- STM32 -> ROS -----------------------------------------------------

    def _publish_loop(self) -> None:
        msg = NexusState()
        msg.header.frame_id = self._frame_id
        js = JointState()
        js_period = (1.0 / self._js_rate) if self._js_rate > 0.0 else 0.0
        last_js = 0.0
        last_viz = 0.0
        last_seq = None

        while not self._stop.is_set():
            if not self._new_packet.wait(timeout=0.5):
                continue
            self._new_packet.clear()

            pkt = self._link.latest()
            if pkt is None or pkt.seq == last_seq:
                continue
            last_seq = pkt.seq

            # Nothing may end this loop but _stop. It is the only thing
            # publishing /zeus/state, and a thread that dies here leaves the
            # policy acting on its last observation while commands still flow -
            # which is what happened, at the first FAULT, before this guard.
            try:
                stamp = self.get_clock().now().to_msg()
                msg.header.stamp = stamp
                fill_state_msg(msg, pkt)
                self._state_pub.publish(msg)
                self._published += 1

                now = time.monotonic()
                if self._viz_pub is not None and (now - last_viz) >= self._viz_period:
                    last_viz = now
                    self._viz_pub.publish(msg)
                if self._js_pub is not None and (now - last_js) >= js_period:
                    last_js = now
                    js.header.stamp = stamp
                    js.name, js.position, js.velocity, js.effort = joint_state_arrays(pkt)
                    self._js_pub.publish(js)

                self._log_changes(pkt)
                if self._memory is not None:
                    fresh = [bool(f & ACT_TELEM_FRESH) for f in pkt.act_flags]
                    for line in self._memory.update(pkt.joint_pos, fresh, now):
                        self.get_logger().error(line)
            except Exception as exc:    # noqa: BLE001 - logged, and the stream goes on
                if self._stop.is_set() or not rclpy.ok():
                    break               # shutting down: the context went first
                self.get_logger().error(f"state publish failed: {exc!r}",
                                        throttle_duration_sec=1.0)

    def _log_changes(self, pkt) -> None:
        log = self.get_logger()

        source = bool(pkt.stream_flags & STREAM_LEG_TEST)
        if source != self._seen_source:
            if source:
                log.warn("source: the STM32 single-leg bench test (NEXUS_MODE_LEG_CAN). "
                         "Only its joints are real, and the board ignores commands.")
            else:
                log.info("source: the STM32 robot loop (NEXUS_MODE_ROBOT)")
            self._seen_source = source

        # One severity per line of code. rclpy keys its logging state on the
        # call site and raises if the same line logs at two severities, so
        # "(log.warn if fault else log.info)(...)" throws on the first FAULT.
        if pkt.safety_state != self._seen_safety:
            name = SAFETY_NAMES.get(pkt.safety_state, str(pkt.safety_state))
            if name == "FAULT":
                log.warn(f"safety state -> {name}")
            else:
                log.info(f"safety state -> {name}")
            self._seen_safety = pkt.safety_state

        if pkt.fused_valid != self._seen_fusion:
            log.info(f"estimator -> {FUSION_NAMES.get(pkt.fused_valid, pkt.fused_valid)}")
            self._seen_fusion = pkt.fused_valid

        if pkt.health != self._seen_health:
            faults = [n for bit, n in HEALTH_NAMES.items() if pkt.health & bit]
            if faults:
                log.warn("health faults: " + ", ".join(faults))
            elif self._seen_health is not None:
                log.info("health: all watched subsystems OK")
            self._seen_health = pkt.health

        for j in range(NUM_JOINTS):
            err = pkt.act_error[j]
            if err != self._seen_act_error[j]:
                if err:
                    log.error(f"{JOINT_NAMES[j]}: ODrive error 0x{err:08X} "
                              + " | ".join(error_names(err)))
                else:
                    log.info(f"{JOINT_NAMES[j]}: ODrive error cleared")
                self._seen_act_error[j] = err

            st = pkt.act_state[j]
            if st != self._seen_act_state[j]:
                if self._seen_act_state[j] is not None:
                    log.info(f"{JOINT_NAMES[j]}: axis {axis_state_name(st)}")
                self._seen_act_state[j] = st

    # ---- ROS -> STM32 -----------------------------------------------------

    def _on_command(self, msg: NexusCommand) -> None:
        policy = bool(getattr(msg, "policy", False))
        limit = POLICY_RESIDUAL_LIMIT_TURNS if policy else RESIDUAL_LIMIT_TURNS
        try:
            turns, over = residual_rad_to_turns(msg.residual_rad, limit)
        except ValueError as exc:
            self.get_logger().error(f"command dropped: {exc}", throttle_duration_sec=1.0)
            return

        if over:
            self.get_logger().warn(
                "residual beyond the STM32's +/-%.4f rad for %s - the board will "
                "reject this command" % (limit * 2.0 * math.pi, ", ".join(names_of(over))),
                throttle_duration_sec=1.0)

        flags = 0
        if policy:
            flags |= CMD_POLICY
        if getattr(msg, "hold", False):
            flags |= CMD_HOLD
        if getattr(msg, "zero_ankles", False):
            flags |= CMD_ZERO_ANKLES
        if getattr(msg, "return_home", False):
            flags |= CMD_RETURN
        # Held only while an ankle that IS reporting waits for its zero
        # (2026-12-13). With both ankle drives off it held every enable for
        # good - so a robot with one live hip could not even be sent home. A
        # silent ankle cannot be armed on a stale zero: it has no position, and
        # the board arms only joints that do.
        zero_hold = self._zero_pending and bool(self._reporting_ankles())
        if msg.enable and zero_hold:
            self.get_logger().info("holding enable false until the ankles are zeroed on start",
                                   throttle_duration_sec=2.0)
        # A motor-encoder joint that powered up a turn off (joint_memory.py).
        mem_hold = self._memory is not None and self._memory.blocking()
        if msg.enable and mem_hold:
            self.get_logger().error("holding enable false: " + self._memory.why(),
                                    throttle_duration_sec=2.0)
        self._send(turns, bool(msg.enable) and not self._stood_down and not zero_hold
                   and not mem_hold, flags)
        self._commands += 1

    def _send(self, turns, enable: bool, flags: int = 0) -> None:
        try:
            self._link.send_command(turns, enable=enable, flags=flags)
        except Exception as exc:    # serial write on an unplugged board, mostly
            self.get_logger().error(f"USB write failed: {exc}", throttle_duration_sec=1.0)

    def _reporting_ankles(self):
        """The ankle joints whose drives are reporting now (telemetry fresh)."""
        pkt = self._link.latest()
        if pkt is None:
            return ()
        return tuple(i for i in (JOINT_INDEX["left_ankle_pitch"], JOINT_INDEX["right_ankle_pitch"])
                     if pkt.act_flags[i] & ACT_TELEM_FRESH)

    def _on_zero_ankles(self, _req, resp):
        """
        Both ankle drives: position := 0. The feet must be flat - this call is
        the operator saying so; the board cannot see the feet.

        Refused while armed: the board would ignore it anyway, and the frames
        that carry it have enable false, which would stand a running robot
        down. Succeeds only once the board reports the zeroing done AND every
        REPORTING ankle reads within half a degree of zero - the drives can
        drop a command, and "sent" is not "set". An ankle drive that is off is
        left out (2026-12-13): it has nothing to zero, and requiring it made
        one dead ankle block the live one. Press it again once that drive is on.
        """
        pkt = self._link.latest()
        if pkt is None:
            resp.success, resp.message = False, "no state from the board yet"
            return resp
        if pkt.safety_state == SAFETY_ARMED:
            resp.success, resp.message = False, "refused: the robot is armed - stand down first"
            return resp

        ankles = self._reporting_ankles()
        if not ankles:
            resp.success, resp.message = False, "neither ankle drive is reporting - nothing to zero"
            return resp
        # A rising edge of the flag, then the flag cleared, so a second call
        # makes a second edge.
        for flags in (CMD_ZERO_ANKLES,) * 3 + (0,) * 3:
            self._send([0.0] * NUM_JOINTS, enable=False, flags=flags)
            time.sleep(0.004)

        # This callback holds the executor, so no other command is forwarded
        # while it waits. Keep the link alive with enable-false frames, or 200 ms
        # of silence faults the board.
        deadline = time.monotonic() + 1.0
        while time.monotonic() < deadline:
            self._send([0.0] * NUM_JOINTS, enable=False)
            pkt = self._link.latest()
            if (pkt is not None and pkt.stream_flags & STREAM_ANKLES_ZEROED and
                    all(math.isfinite(pkt.joint_pos[i]) and abs(pkt.joint_pos[i]) < math.radians(0.5)
                        for i in ankles)):
                resp.success = True
                resp.message = "ankles zeroed: " + ", ".join(
                    f"{JOINT_NAMES[i]} {math.degrees(pkt.joint_pos[i]):+.2f} deg" for i in ankles)
                if len(ankles) < 2:
                    resp.message += " (the other ankle's drive is off - not zeroed)"
                self.get_logger().warn(resp.message)
                return resp
            time.sleep(0.004)

        pkt = self._link.latest()
        now = ", ".join(f"{JOINT_NAMES[i]} {math.degrees(pkt.joint_pos[i]):+.2f} deg"
                        for i in ankles) if pkt is not None else "no state"
        resp.success = False
        resp.message = ("the board did not confirm within 1 s "
                        f"(zeroed flag {'set' if pkt is not None and pkt.stream_flags & STREAM_ANKLES_ZEROED else 'clear'}; {now})")
        self.get_logger().error("zero_ankles: " + resp.message)
        return resp

    def _auto_zero_ankles(self) -> None:
        pkt = self._link.latest()
        ankles = (JOINT_INDEX["left_ankle_pitch"], JOINT_INDEX["right_ankle_pitch"])
        if pkt is None:
            return
        if pkt.safety_state == SAFETY_ARMED:
            self.get_logger().warn("ankle auto-zero skipped: the board is already armed")
            self._auto_zero_timer.cancel()
            self._zero_pending = False
            return
        silent = [JOINT_NAMES[i] for i in ankles if not pkt.act_flags[i] & ACT_TELEM_FRESH]
        if len(silent) == len(ankles):
            # Nothing to zero yet - and nothing held for it either (_on_command).
            self.get_logger().info("ankle auto-zero waiting for an ankle drive to report "
                                   "(powered?)", throttle_duration_sec=5.0)
            return
        if silent:
            # One ankle is off: zero the live one now rather than hold every
            # arm until both are on (2026-12-13). The other is left for the
            # ZERO ANKLES button once its drive is up and the foot is flat.
            self.get_logger().warn("ankle auto-zero: " + ", ".join(silent)
                                   + " not reporting - zeroing the other one only",
                                   throttle_duration_sec=5.0)
        before = ", ".join(f"{JOINT_NAMES[i]} {math.degrees(pkt.joint_pos[i]):+.2f}" for i in ankles)
        resp = self._on_zero_ankles(None, Trigger.Response())
        if resp.success:
            self._auto_zero_timer.cancel()
            self._zero_pending = False
            self.get_logger().warn(f"ANKLES ZEROED ON START (they read {before} deg) - "
                                   "the feet must have been flat")

    def _on_accept_joint_angles(self, _req, resp):
        pkt = self._link.latest()
        if self._memory is None:
            resp.success, resp.message = False, "joint memory is off (no joint_memory_file)"
        elif pkt is None:
            resp.success, resp.message = False, "no state from the board yet"
        elif pkt.safety_state == SAFETY_ARMED:
            resp.success, resp.message = False, "refused: the robot is armed"
        else:
            resp.success, resp.message = True, self._memory.accept(pkt.joint_pos)
            self.get_logger().warn("joint memory: " + resp.message)
        return resp

    def _on_stand_down(self, _req, resp):
        self._stood_down = True
        self._send([0.0] * NUM_JOINTS, enable=False)
        resp.success = True
        resp.message = ("standing down: commands are forwarded with enable false "
                        "until zeus/resume")
        self.get_logger().warn("stand down requested")
        return resp

    def _on_set_gains(self, req, resp):
        """
        Hand drive gains to the board and wait for it to say they landed.

        The board refuses them while it is driving, and says so by not
        advancing gains_seq - so this sends, then watches the state packets for
        the echo. No echo inside the timeout means refused (or the board is not
        talking), and the caller is told which.
        """
        for name in ("pos_gain", "vel_gain", "vel_integrator_gain"):
            if len(getattr(req, name)) != NUM_JOINTS:
                resp.applied = False
                resp.message = f"{name} must have {NUM_JOINTS} entries"
                return resp

        try:
            seq = self._link.send_gains(req.pos_gain, req.vel_gain, req.vel_integrator_gain)
        except Exception as exc:
            resp.applied = False
            resp.message = f"USB write failed: {exc}"
            return resp

        want = seq & 0xFF
        deadline = time.monotonic() + 0.5

        while time.monotonic() < deadline:
            pkt = self._link.latest()
            if pkt is not None and pkt.gains_seq == want:
                resp.applied = True
                resp.message = f"applied (gains_seq {want})"
                self.get_logger().info(f"drive gains applied, gains_seq {want}")
                return resp
            time.sleep(0.01)

        pkt = self._link.latest()
        resp.applied = False
        if pkt is None:
            resp.message = "no state packets - is the board connected?"
        else:
            resp.message = (f"refused: the board is {SAFETY_NAMES.get(pkt.safety_state, '?')}. "
                            "Gains can only be changed between runs - stand down first.")
        self.get_logger().warn(resp.message)
        return resp

    def _on_resume(self, _req, resp):
        # Every GUI button that arms calls this first, so a refusal here is
        # what the operator SEES - not a robot that silently never arms.
        if self._memory is not None and self._memory.blocking():
            resp.success = False
            resp.message = self._memory.why()
            self.get_logger().error("resume refused: " + resp.message)
            return resp
        self._stood_down = False
        resp.success = True
        resp.message = "enable is passed through again"
        self.get_logger().info("resume requested")
        return resp

    # ---- health of the link itself ----------------------------------------

    def _report(self) -> None:
        now = time.monotonic()
        dt = max(now - self._last_report, 1e-6)
        stats = self._link.stats

        rec = self._recorder
        if rec is not None:
            # Flush on the report timer: a power cut loses at most one period.
            rec.flush()
            if rec.error and not self._recorder_warned:
                self._recorder_warned = True
                self.get_logger().error(
                    f"flight recording STOPPED ({rec.error}); the robot is unaffected. "
                    f"{rec.bytes_written / 1e6:.0f} MB were saved in {rec.path}")

        rx_hz = (stats.packets - self._last_rx_packets) / dt
        pub_hz = (self._published - self._last_published) / dt
        cmd_hz = (self._commands - self._last_commands) / dt
        self._last_rx_packets = stats.packets
        self._last_published = self._published
        self._last_commands = self._commands
        self._last_report = now

        if stats.packets == 0:
            if now - self._opened_at > FIRST_PACKET_WARN_SEC:
                self.get_logger().warn(
                    f"no packets from {self._port} yet. If the board is powered, check "
                    "NEXUS_MODE in Appli/App/nexus_mode.h is NEXUS_MODE_ROBOT - the test "
                    "modes enumerate the same USB device and never send a state packet.")
            return

        self.get_logger().info(
            f"rx {rx_hz:6.1f} Hz | published {pub_hz:6.1f} Hz | commands {cmd_hz:5.1f} Hz | "
            f"{stats}" + (" | STOOD DOWN" if self._stood_down else "")
            + (f" | rec {rec.bytes_written / 1e6:.0f} MB" if rec is not None and rec.active else ""))

    def destroy_node(self) -> None:
        # Hand the actuators back before letting go of the port, so a stopped
        # node idles the robot now instead of 200 ms later via a link fault.
        #
        # A second Ctrl-C must not cut this short. SIGINT during the sleep
        # below raises KeyboardInterrupt right through the stand-down, so an
        # impatient double tap could stop the node WITHOUT having told the
        # drives to let go - the robot then stays live until the link fault
        # times out 200 ms later. Someone pressing Ctrl-C twice is someone who
        # wants it stopped sooner, not later, so the interrupt is swallowed
        # here and the disable frames go out regardless.
        try:
            for _ in range(3):
                try:
                    self._send([0.0] * NUM_JOINTS, enable=False)
                    time.sleep(0.005)
                except KeyboardInterrupt:
                    pass
        finally:
            self._stop.set()
            self._pub_thread.join(timeout=1.0)
            self._link.stop()
            if self._recorder is not None:
                self._recorder.close()
                self.get_logger().info(
                    f"flight recording saved: {self._recorder.path} "
                    f"({self._recorder.bytes_written / 1e6:.1f} MB)")
            super().destroy_node()


def main(args=None) -> None:
    rclpy.init(args=args)
    node = None
    try:
        node = LinkNode()
        rclpy.spin(node)
    except PortError as exc:
        get_logger("zeus_link").fatal(str(exc))
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
