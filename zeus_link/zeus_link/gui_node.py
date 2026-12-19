"""
The operator's window on the robot: a web page served by the Pi.

    ros2 launch zeus_bringup walk.launch.py policy:=rl      # starts this node too
    # the log prints the address, with its key:
    #   GUI: http://nexus.local:8080/?key=Xy3...
    # open that on the laptop

What it does, and what it deliberately does not:

  * It shows everything the robot reports, live: board and soft-start state,
    every joint's actual / commanded / reference angle, the estimator, the
    springs, the feet, health, and what the commander (rl_policy_node or the
    gait passthrough) says is blocking it.
  * Two ways to walk. START / WALK run the policy (lower_ankle_v1, in the
    board's policy mode, protocol v13); GAIT HOLD / GAIT WALK play the board's
    hard-coded gait with no policy (below). With ZERO ANKLES, BACK TO STANDING
    and STOP that is seven buttons, and each one only CALLS A SERVICE. It never publishes a command itself, so there is still
    exactly one thing commanding the robot: the commander node. Two command
    publishers would interleave enable true and false and fight each other.
  * STOP calls /zeus/stand_down on the link node first - which forwards every
    command with enable false from then on, whatever the commander does - and
    then the commander's own stop. START undoes the stand-down and asks the
    commander to arm into the HOLD. WALK is accepted by the commander only when
    it reports "ready". BACK TO STANDING (protocol v12 RETURN) is for the ramp
    or the hold: the board ramps over 3 s to zero on every joint, the standing
    pose, and holds it there, so the STOP that follows does not drop the legs
    from the start pose's 35 degree knee bend.
  * GAIT HOLD / GAIT WALK (2026-12-04): the stored gait with NO policy and
    none of the policy's start checks - feet, roll, pose, phase, estimator.
    GAIT HOLD arms into the hold; GAIT WALK plays the gait from any hold, or
    straight from idle. The commander stops it at gait_tilt_stop_deg of IMU
    tilt - off by default since 2026-12-05, the builder's call. Only
    rl_policy_node offers them (status can_gait).
  * DEAD-MAN. While the robot is armed from this page, the page must keep
    saying so: it sends a heartbeat every 200 ms. Nothing for HEARTBEAT_LOSS_S
    and this node stops the robot exactly as the STOP button does - a closed
    tab, a sleeping laptop, a dropped Wi-Fi link. The physical motor cut-off is
    still the first stop; this is the second.
  * A KEY. Anyone on the network could otherwise open the page and arm the
    robot. The page must be opened with the key, and every request without it
    is refused. The key is made ONCE and kept in KEY_FILE (readable only by
    its owner), so the address stays the same across launches and can be
    bookmarked - a new key per launch meant an old bookmark or an address
    copied a minute earlier was refused after every restart. `zeus gui`
    prints the address; delete the file to change the key; the `key`
    parameter overrides it.

  * NEXUS CONTROL, 2026-12-19: the page's look, a live 3D model of the robot
    (web/nexus3d.js: the installed URDF's CAD posed at the measured joints and
    springs, the commanded pose as a ghost, feet lit while their switches are
    pressed) and an attitude indicator showing the tilt the walk check sees
    (pose_view.py). Both read /pose, 25 frames a second. If WebGL or the model
    fails, the view's box says so and nothing else on the page changes.
  * /view, a read-only display for a screen visitors can see: the same 3D
    model, horizon and status, no buttons. Its address carries a second,
    DERIVED key (gui_key.view_key) that opens only the display and the
    streams it reads; every button's request with it is refused, and the
    operator key is stripped from what it is sent.

Python standard library and numpy only - http.server and Server-Sent Events -
so nothing has to be installed on the Pi. three.js is vendored in web/ (r169,
MIT), so the page works on a network with no internet.
"""

from __future__ import annotations

import collections
import glob
import json
import math
import os
import secrets
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Optional
from urllib.parse import parse_qs, urlparse

import rclpy
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from std_msgs.msg import String
from std_srvs.srv import Trigger
from zeus_msgs.msg import NexusState

from .estimator_view import estimator_panel, pitch_roll_1dp as _pr
from .tilt import ImuTilt, accel_tilt, legs_tilt

from .nexus_proto import (FUSION_OK, HEALTH_NAMES, JOINT_NAMES, SAFETY_ARMED, SAFETY_NAMES,
                          SPRING_NAMES, STREAM_ANKLES_ZEROED, STREAM_ARM_BLOCKED, STREAM_HOLD,
                          STREAM_RAMP, STREAM_RETURN)
from .gui_key import gui_url, stable_key, view_key, view_url
from .pose_view import pose_frame
from .tilt import quat_tilt
from .web_model import ModelCache
from .odrive_names import axis_state_name, error_names
from .qos import STATE_QOS

# No heartbeat this long while armed from the page -> STOP. Not 0.5: browsers
# throttle timers in a background tab to about once a second, so a shorter
# limit stops the robot every time the operator switches tabs.
HEARTBEAT_LOSS_S = 1.5
WINDOW = 50                 # zeus/state_viz samples kept for freshness, ~1 s at 50 Hz
SERVICE_TIMEOUT_S = 3.0
GRAVITY = 9.81
POSE_PERIOD_S = 0.04        # /pose at 25 Hz: the 3D view and the horizon (pose_view.py)
WEB_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "web")
# What /static serves, and nothing else: no path from the request reaches the
# filesystem, so ../ tricks have nothing to work with.
STATIC = {"three.module.min.js": "text/javascript", "nexus3d.js": "text/javascript"}


def _deg(v: float) -> Optional[float]:
    return round(math.degrees(v), 2) if math.isfinite(v) else None


class GuiNode(Node):

    def __init__(self) -> None:
        super().__init__("zeus_gui")
        self.port = int(self.declare_parameter("port", 8080).value)
        self.key = str(self.declare_parameter("key", "").value) or stable_key()
        self.view_key = view_key(self.key)
        # The 3D view's model, built from the installed URDF in a thread (a few
        # seconds on the Pi the first time, then cached): web_model.py.
        self.model = ModelCache().start()

        self.lock = threading.Lock()
        self.state: Optional[NexusState] = None
        self.state_t = 0.0
        self.window = collections.deque(maxlen=WINDOW)   # (act_flags, enc_valid)
        self.rate_seq = collections.deque(maxlen=200)     # (monotonic, seq)
        # The tilt shown as THE tilt, and the one the stored gait stops on:
        # the IMU's alone (tilt.py ImuTilt), not the estimator's (2026-12-05).
        self.imu_tilt = ImuTilt()
        self.commander: Optional[dict] = None
        self.commander_t = 0.0

        self.armed_by_gui = False
        self.last_hb = 0.0
        self.events = collections.deque(maxlen=40)
        self.run = None              # the run in progress, while ARMED
        self.last_run = None         # its summary, once it ends
        self.was_armed = False

        cb = ReentrantCallbackGroup()
        # The 50 Hz display copy, NOT zeus/state: handling 1000 messages a second
        # in Python starved this node's web server (heartbeats answered in up to
        # 2.2 s - the dead-man fired on a page that was still open).
        self.create_subscription(NexusState, "zeus/state_viz", self._on_state, STATE_QOS,
                                 callback_group=cb)
        self.create_subscription(String, "zeus/commander_status", self._on_commander, 10,
                                 callback_group=cb)
        self.cli = {name: self.create_client(Trigger, srv, callback_group=cb) for name, srv in (
            ("cmd_start", "zeus/commander/start"), ("cmd_walk", "zeus/commander/walk"),
            ("cmd_stop", "zeus/commander/stop"), ("stand_down", "zeus/stand_down"),
            ("resume", "zeus/resume"), ("zero_ankles", "zeus/zero_ankles"),
            ("cmd_return", "zeus/commander/return"),
            ("gait_hold", "zeus/commander/gait_hold"),
            ("gait_walk", "zeus/commander/gait_walk"))}
        self.create_timer(0.05, self._watchdog, callback_group=cb)

        self.url = gui_url(self.port, self.key)
        self.get_logger().warn(f"GUI: {self.url}   (the same every launch; "
                               "`ros2 run zeus_bringup zeus gui` prints it)")
        self.get_logger().info(f"display, read-only: {view_url(self.port, self.key)}")
        self.event("GUI started")

    # ---- inputs --------------------------------------------------------------

    def _on_state(self, msg: NexusState) -> None:
        now = time.monotonic()
        with self.lock:
            self.state, self.state_t = msg, now
            self.imu_tilt.update(msg.imu_gyro, msg.imu_accel, msg.timestamp_us)
            self.window.append((tuple(msg.act_flags), int(msg.enc_valid)))
            self.rate_seq.append((now, int(msg.seq)))
            armed = msg.safety_state == SAFETY_ARMED
            if armed and not self.was_armed:
                self.run = dict(t0=now, max_err=[0.0] * len(JOINT_NAMES), max_tilt=0.0,
                                rec=self.recording(), soft_seen=set())
                self.event("board ARMED")
            if armed and self.run is not None:
                for j in range(len(JOINT_NAMES)):
                    e = float(msg.act_target[j]) - float(msg.joint_pos[j])
                    if math.isfinite(e):
                        self.run["max_err"][j] = max(self.run["max_err"][j], abs(e))
                t = self.imu_tilt.deg
                if t is not None:
                    self.run["max_tilt"] = max(self.run["max_tilt"], t)
                if msg.stream_flags & STREAM_RAMP:
                    self.run["soft_seen"].add("ramp")
                if msg.stream_flags & STREAM_HOLD:
                    self.run["soft_seen"].add("hold")
                if msg.stream_flags & STREAM_RETURN:
                    self.run["soft_seen"].add("back to standing")
            if not armed and self.was_armed and self.run is not None:
                why = (self.commander or {}).get("stop_reason") or SAFETY_NAMES.get(
                    msg.safety_state, "?").lower()
                health = [n for b, n in HEALTH_NAMES.items() if msg.health & b]
                self.last_run = dict(
                    duration_s=round(now - self.run["t0"], 2),
                    max_err_deg={JOINT_NAMES[j]: round(math.degrees(v), 2)
                                 for j, v in enumerate(self.run["max_err"])},
                    max_tilt_deg=round(self.run["max_tilt"], 2),
                    reached=sorted(self.run["soft_seen"]),
                    stopped_because=why + (f" (health: {', '.join(health)})" if health else ""),
                    recording=self.run["rec"])
                self.run = None
                self.event(f"board disarmed: {why}")
            self.was_armed = armed

    def _on_commander(self, msg: String) -> None:
        try:
            st = json.loads(msg.data)
        except ValueError:
            return
        with self.lock:
            old = (self.commander or {}).get("mode")
            self.commander, self.commander_t = st, time.monotonic()
        if st.get("mode") != old:
            self.event(f"{st.get('node', 'commander')}: {st.get('mode')}")

    def event(self, text: str) -> None:
        self.events.appendleft([time.strftime("%H:%M:%S"), text])

    @staticmethod
    def recording() -> Optional[str]:
        files = glob.glob(os.path.expanduser("~/zeus_logs/*.flt"))
        return max(files, key=os.path.getmtime) if files else None

    # ---- the dead-man --------------------------------------------------------

    def _watchdog(self) -> None:
        if not self.armed_by_gui:
            return
        if time.monotonic() - self.last_hb > HEARTBEAT_LOSS_S:
            self.armed_by_gui = False
            self.get_logger().error(f"GUI heartbeat lost for {HEARTBEAT_LOSS_S} s while armed "
                                    "- STOPPING the robot")
            self.event("DEAD-MAN: page went quiet - robot stopped")
            threading.Thread(target=self.do_stop, args=("GUI heartbeat lost",),
                             daemon=True).start()

    # ---- actions -------------------------------------------------------------

    def call(self, name: str) -> tuple:
        """Never raises: this is on the STOP path, where an exception escaping
        would skip the rest of the stop. Seen at shutdown - the dead-man firing
        while ROS was being torn down - as an RCLError on a dead context."""
        try:
            cli = self.cli[name]
            if not cli.wait_for_service(timeout_sec=1.0):
                return False, f"service for {name} is not running"
            fut = cli.call_async(Trigger.Request())
            deadline = time.monotonic() + SERVICE_TIMEOUT_S
            while not fut.done() and time.monotonic() < deadline:
                time.sleep(0.01)
            if not fut.done():
                return False, f"{name}: no answer within {SERVICE_TIMEOUT_S:g} s"
            r = fut.result()
            return bool(r.success), str(r.message)
        except Exception as exc:     # noqa: BLE001 - reported, never raised
            return False, f"{name}: {exc}"

    def do_stop(self, why: str = "operator STOP") -> tuple:
        # The link node first: from here every command reaches the board with
        # enable false, whatever the commander is doing.
        ok1, m1 = self.call("stand_down")
        ok2, m2 = self.call("cmd_stop")
        self.armed_by_gui = False
        self.event(f"STOP ({why})")
        return ok1, f"{m1} | {m2}" if ok2 else f"{m1} | commander: {m2}"

    def do_start(self) -> tuple:
        ok, msg = self.call("resume")
        if not ok:
            return False, f"resume refused: {msg}"
        ok, msg = self.call("cmd_start")
        if ok:
            self.last_hb = time.monotonic()
            self.armed_by_gui = True
            self.event("START")
        return ok, msg

    def do_walk(self) -> tuple:
        ok, msg = self.call("cmd_walk")
        self.event("WALK" if ok else f"WALK refused: {msg}")
        return ok, msg

    def do_return(self) -> tuple:
        # From anywhere, including after a STOP - which also stood the link
        # node down. Like START, lift that first, or the enable the commander
        # sends never reaches the board. The dead-man then watches this run.
        ok, msg = self.call("resume")
        if not ok:
            return False, f"resume refused: {msg}"
        ok, msg = self.call("cmd_return")
        if ok:
            self.last_hb = time.monotonic()
            self.armed_by_gui = True
        self.event("BACK TO STANDING" if ok else f"BACK TO STANDING refused: {msg}")
        return ok, msg

    def do_gait(self, name: str, label: str) -> tuple:
        # Like START: lift a STOP's stand-down first, or the commander's
        # enable never reaches the board; then the dead-man watches the run.
        ok, msg = self.call("resume")
        if not ok:
            return False, f"resume refused: {msg}"
        ok, msg = self.call(name)
        if ok:
            self.last_hb = time.monotonic()
            self.armed_by_gui = True
        self.event(label if ok else f"{label} refused: {msg}")
        return ok, msg

    def do_gait_hold(self) -> tuple:
        return self.do_gait("gait_hold", "GAIT HOLD")

    def do_gait_walk(self) -> tuple:
        return self.do_gait("gait_walk", "GAIT WALK")

    def do_zero(self) -> tuple:
        ok, msg = self.call("zero_ankles")
        self.event("ankles zeroed" if ok else f"zero ankles failed: {msg}")
        return ok, msg

    # ---- the picture ---------------------------------------------------------

    def pose(self) -> Optional[dict]:
        """The /pose frame (pose_view.py), or None with no fresh state."""
        now = time.monotonic()
        with self.lock:
            s, age = self.state, now - self.state_t
            imu = self.imu_tilt.pitch_roll()
            level = (self.commander or {}).get("level")
        if s is None or age > 1.0:
            return None
        return pose_frame(s, quat_tilt(s.quat), imu, level)

    def snapshot(self) -> dict:
        now = time.monotonic()
        with self.lock:
            s, st_age = self.state, now - self.state_t
            win = list(self.window)
            rs = list(self.rate_seq)
            cmd, cmd_age = self.commander, now - self.commander_t
            run, last_run = self.run, self.last_run
            events = list(self.events)
        out = dict(url=self.url, events=events, last_run=last_run,
                   deadman=dict(armed_by_gui=self.armed_by_gui,
                                heartbeat_age_ms=round(1000 * (now - self.last_hb))
                                if self.armed_by_gui else None,
                                limit_ms=int(1000 * HEARTBEAT_LOSS_S)))
        out["commander"] = dict(cmd or {}, age_s=round(cmd_age, 1)) if cmd else None
        if s is None or st_age > 1.0:
            out["link"] = dict(connected=False, age_s=None if s is None else round(st_age, 1))
            return out

        rate = 0.0
        if len(rs) >= 2 and rs[-1][0] > rs[0][0]:
            rate = (rs[-1][1] - rs[0][1]) / (rs[-1][0] - rs[0][0])
        n = max(1, len(win))
        fresh = [sum(f[j] & 1 for f, _ in win) / n for j in range(len(JOINT_NAMES))]
        enc = [sum((e >> i) & 1 for _, e in win) / n for i in range(len(SPRING_NAMES))]
        health = [name for b, name in HEALTH_NAMES.items() if s.health & b]

        out["link"] = dict(connected=True, rate_hz=round(rate, 1), age_ms=round(1000 * st_age),
                           board_uptime_s=round(int(s.seq) / 1000.0, 1))
        sf = s.stream_flags
        soft = ("RETURN" if sf & STREAM_RETURN and sf & STREAM_RAMP else
                "HOME" if sf & STREAM_RETURN else
                "RAMP" if sf & STREAM_RAMP else "HOLD" if sf & STREAM_HOLD else "")
        out["board"] = dict(
            safety=SAFETY_NAMES.get(s.safety_state, "?"), soft=soft,
            ankles_zeroed=bool(s.stream_flags & STREAM_ANKLES_ZEROED),
            arm_blocked=bool(s.stream_flags & STREAM_ARM_BLOCKED),
            health=health, loop_us_max=int(s.loop_us_max), overruns=int(s.overruns),
            phase=round(float(s.phase), 3))
        out["joints"] = [dict(
            name=name, pos=_deg(s.joint_pos[j]), target=_deg(s.act_target[j]),
            ref=_deg(s.ref_angle[j]),
            err=_deg(float(s.act_target[j]) - float(s.joint_pos[j])),
            fresh=round(100 * fresh[j]), state=axis_state_name(s.act_state[j]),
            error=error_names(s.act_error[j])) for j, name in enumerate(JOINT_NAMES)]
        out["springs"] = [dict(name=name, deg=_deg(s.spring_angle[i]), valid=round(100 * enc[i]))
                          for i, name in enumerate(SPRING_NAMES)]
        acc = math.sqrt(sum(float(v) ** 2 for v in s.imu_accel))
        # Height above the lower foot, and nothing of the estimator's while it
        # is INVALID: estimator_view.py says why.
        out["estimator"] = dict(
            estimator_panel(s),
            tilt=(None if self.imu_tilt.deg is None else round(self.imu_tilt.deg, 2)),
            contacts=[bool(c > 0.5) for c in s.contact], accel=round(acc, 2),
            # Three independent tilts side by side (zeus_link/tilt.py): the
            # accelerometer alone, the board's filter (est_tilt, from
            # estimator_panel), and the legs.
            imu_tilt=_pr(accel_tilt(s.imu_accel)),
            legs_tilt={k: _pr(v) for k, v in legs_tilt(s.joint_pos, s.spring_angle).items()},
            gyro=round(max(abs(float(v)) for v in s.imu_gyro), 3))
        if run is not None:
            out["run"] = dict(duration_s=round(now - run["t0"], 1))

        # Pre-flight, the same rules as `zeus check`.
        checks = []

        def chk(ok, good, bad, warn=False):
            checks.append(dict(ok=bool(ok), text=good if ok else bad,
                               level="ok" if ok else ("warn" if warn else "fail")))

        chk(rate >= 900, f"board ticking at {rate:.0f} Hz", f"board at only {rate:.0f} Hz")
        bad = [f"{JOINT_NAMES[j]}: {', '.join(error_names(s.act_error[j])) or 'not reporting'}"
               for j in range(len(JOINT_NAMES)) if s.act_error[j] or fresh[j] < 0.5]
        chk(not bad, "all 8 drives reporting, no errors", "; ".join(bad))
        # A drive can report, error-free, a position that is not a number - the
        # ankles after a reboot, and the left knee at times. The board will not
        # arm with one; say which, before START is pressed.
        nan = [JOINT_NAMES[j] for j in range(len(JOINT_NAMES))
               if not math.isfinite(float(s.joint_pos[j]))]
        chk(not nan, "every joint has a position",
            "no position (NaN): " + ", ".join(nan) + " - the board will not arm")
        chk(abs(acc - GRAVITY) < 0.5, f"IMU reads {acc:.2f} m/s^2",
            f"IMU reads {acc:.2f} m/s^2 (expected ~9.81 standing still)", warn=True)
        low = [f"{SPRING_NAMES[i]} {100 * v:.0f}%" for i, v in enumerate(enc) if v < 0.95]
        chk(not low, "spring encoders all reading", "spring encoders: " + ", ".join(low), warn=True)
        bad_health = [h for h in health if h != "pi-link" or (cmd and cmd.get("enabled"))]
        chk(not bad_health, "no board health faults", "health: " + ", ".join(bad_health))
        chk(s.fused_valid == FUSION_OK, "estimator OK",
            "estimator not OK - the policy will not arm until it is", warn=True)
        out["checks"] = checks
        return out


def make_handler(node: GuiNode):

    class Handler(BaseHTTPRequestHandler):
        # Keep-alive: a browser sends every heartbeat down one connection
        # instead of opening a new one five times a second. With HTTP/1.0 each
        # heartbeat was a fresh connection, the accept queue overflowed while
        # the server waited its turn, and the kernel's retries stretched single
        # heartbeats to 5 s - long enough to trip the dead-man on an open page.
        protocol_version = "HTTP/1.1"

        def log_message(self, *_a):
            pass

        def _access(self) -> Optional[str]:
            """"operator" (everything), "view" (the read-only display), or None.

            The view key (gui_key.view_key) reads the display's streams and
            files; it never presses a button and never sees the operator key.
            """
            q = parse_qs(urlparse(self.path).query)
            got = self.headers.get("X-Zeus-Key") or (q.get("key") or [""])[0]
            if secrets.compare_digest(got, node.key):
                return "operator"
            if secrets.compare_digest(got, node.view_key):
                return "view"
            return None

        def _authorised(self) -> bool:
            return self._access() == "operator"

        def _bytes(self, data: bytes, ctype: str, cache: bool = False) -> None:
            self.send_response(200)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            # three.js and the model are big and change only with a deploy:
            # let the browser keep them for the session. Pages never.
            self.send_header("Cache-Control", "private, max-age=3600" if cache else "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _json(self, code: int, body: dict) -> None:
            data = json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)

        def _snapshot(self, access: str) -> dict:
            snap = node.snapshot()
            if access != "operator":
                snap.pop("url", None)            # the operator key, in the address
            return snap

        def _stream(self, make, period: float) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            try:
                while rclpy.ok():
                    body = make()
                    if body is not None:
                        self.wfile.write(b"data: " + json.dumps(body).encode() + b"\n\n")
                        self.wfile.flush()
                    time.sleep(period)
            except (BrokenPipeError, ConnectionResetError, OSError):
                pass

        def do_GET(self):
            path = urlparse(self.path).path
            access = self._access()
            # The display key reaches the display and what it reads, nothing else.
            if access is None or (access == "view" and path == "/"):
                self._json(403, dict(error="wrong or missing key: open the address the "
                                           "GUI printed in the launch log"))
                return
            if path == "/":
                self._bytes(PAGE.encode(), "text/html; charset=utf-8")
            elif path == "/view":
                with open(os.path.join(WEB_DIR, "view.html"), "rb") as f:
                    self._bytes(f.read(), "text/html; charset=utf-8")
            elif path.startswith("/static/"):
                name = path[len("/static/"):]
                if name == "model.bin":
                    if node.model.blob is not None:
                        self._bytes(node.model.blob, "application/octet-stream", cache=True)
                    else:
                        msg = (f"3D model unavailable: {node.model.error}" if node.model.error
                               else "building the 3D model on the robot (first start only)…")
                        data = msg.encode()
                        self.send_response(500 if node.model.error else 503)
                        self.send_header("Content-Type", "text/plain; charset=utf-8")
                        self.send_header("Content-Length", str(len(data)))
                        self.end_headers()
                        self.wfile.write(data)
                elif name in STATIC:
                    with open(os.path.join(WEB_DIR, name), "rb") as f:
                        self._bytes(f.read(), STATIC[name], cache=name.startswith("three"))
                else:
                    self._json(404, dict(error="not found"))
            elif path == "/api/state":
                self._json(200, self._snapshot(access))
            elif path == "/events":
                self._stream(lambda: self._snapshot(access), 0.1)
            elif path == "/pose":
                self._stream(node.pose, POSE_PERIOD_S)
            else:
                self._json(404, dict(error="not found"))

        def do_POST(self):
            path = urlparse(self.path).path
            if not self._authorised():
                self._json(403, dict(error="wrong or missing key"))
                return
            if path == "/api/heartbeat":
                node.last_hb = time.monotonic()
                self._json(200, dict(ok=True))
                return
            act = {"/api/start": node.do_start, "/api/walk": node.do_walk,
                   "/api/stop": node.do_stop, "/api/zero_ankles": node.do_zero,
                   "/api/return": node.do_return, "/api/gait_hold": node.do_gait_hold,
                   "/api/gait_walk": node.do_gait_walk}.get(path)
            if act is None:
                self._json(404, dict(error="not found"))
                return
            ok, msg = act()
            self._json(200, dict(success=ok, message=msg))

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True
    request_queue_size = 64        # the default 5 overflowed: see Handler


def main(args=None) -> None:
    rclpy.init(args=args)
    node = GuiNode()
    try:
        server = Server(("0.0.0.0", node.port), make_handler(node))
    except OSError as exc:
        node.get_logger().fatal(f"GUI cannot open port {node.port}: {exc}. Another GUI or "
                                "launch still running? Stop it, or pass gui_port:=8081.")
        node.destroy_node()
        rclpy.try_shutdown()
        return
    threading.Thread(target=server.serve_forever, daemon=True).start()
    # One executor thread is enough at 50 Hz, and every extra one competes with
    # the web server for the interpreter. Service calls are still answered: the
    # HTTP threads wait on futures this thread completes.
    ex = SingleThreadedExecutor()
    ex.add_node(node)
    try:
        ex.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # Ctrl-C can surface from inside an rclpy read as a RuntimeError while
        # the context is being torn down (Jazzy). After shutdown has begun
        # it is noise; while ROS is still running it is a real error.
        if rclpy.ok():
            raise
    finally:
        server.shutdown()
        ex.shutdown(timeout_sec=1.0)
        node.destroy_node()
        rclpy.try_shutdown()


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Nexus Control</title>
<style>
:root{--bg:#0a0e13;--panel:#0f151c;--panel2:#131b24;--line:#1e2833;--ink:#dce6ee;--dim:#7d8d9c;
--ok:#3fb27f;--warn:#e0a83a;--fail:#e5534b;--acc:#5ab4e5;--hold:#9b7be0;--sky:#17344d;--ground:#2b2219;
--mono:ui-monospace,"JetBrains Mono","SF Mono",Menlo,Consolas,monospace}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--ink);font:14px/1.45 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
background-image:radial-gradient(ellipse at 50% -20%,#12202d 0,transparent 60%),
linear-gradient(rgba(90,180,229,.035) 1px,transparent 1px),linear-gradient(90deg,rgba(90,180,229,.035) 1px,transparent 1px);
background-size:auto,32px 32px,32px 32px;background-attachment:fixed}
header{display:flex;gap:18px;align-items:center;flex-wrap:wrap;padding:10px 16px;
border-bottom:1px solid var(--line);position:sticky;top:0;background:rgba(10,14,19,.92);backdrop-filter:blur(6px);z-index:5}
.brand{display:flex;align-items:center;gap:10px}
.brand svg{width:26px;height:26px}
h1{font-size:17px;margin:0;letter-spacing:.32em;font-weight:800}
h1 span{font-weight:300;color:var(--acc);letter-spacing:.24em}
.sub{font:11px var(--mono);color:var(--dim);letter-spacing:.12em;text-transform:uppercase}
.telemetry{display:flex;gap:16px;margin-left:auto;font:12px var(--mono);color:var(--dim);flex-wrap:wrap}
.telemetry b{color:var(--ink);font-weight:600;margin-left:6px}
.live-dot{display:inline-block;width:8px;height:8px;border-radius:50%;background:var(--ok);margin-right:6px;
box-shadow:0 0 0 0 rgba(63,178,127,.6);animation:pulse 1.6s infinite}
.live-dot.off{background:var(--fail);animation:none}
@keyframes pulse{0%{box-shadow:0 0 0 0 rgba(63,178,127,.55)}70%{box-shadow:0 0 0 8px rgba(63,178,127,0)}100%{box-shadow:0 0 0 0 rgba(63,178,127,0)}}
@media (prefers-reduced-motion:reduce){.live-dot{animation:none}}
.pill{padding:3px 10px;border-radius:4px;font:600 12px var(--mono);letter-spacing:.08em;background:var(--line)}
.ARMED{background:var(--fail);color:#fff}.IDLE{background:var(--ok);color:#06150e}
.FAULT{background:var(--warn);color:#1b1300}.BOOT{background:var(--line)}
.RAMP{background:var(--acc);color:#04121b}.HOLD{background:var(--hold);color:#120a24}
.RETURN{background:var(--acc);color:#04121b}.HOME{background:var(--ok);color:#06150e}
main{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:12px;padding:12px 16px}
@media (max-width:900px){main{grid-template-columns:minmax(0,1fr)}}
section{background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:12px;min-width:0}
h2{font:600 11px var(--mono);text-transform:uppercase;letter-spacing:.14em;color:var(--dim);margin:0 0 8px}
.controls{display:flex;gap:10px;flex-wrap:wrap}
button{font:700 14px system-ui,sans-serif;letter-spacing:.06em;padding:12px 18px;border-radius:5px;border:0;cursor:pointer;
transition:filter .12s,transform .06s}
button:hover:not(:disabled){filter:brightness(1.12)}button:active:not(:disabled){transform:translateY(1px)}
button:disabled{opacity:.3;cursor:not-allowed}button:focus-visible{outline:3px solid var(--acc);outline-offset:2px}
#start{background:var(--acc);color:#04121b}#walk{background:var(--ok);color:#06150e}
#zero{background:var(--panel2);color:var(--ink);border:1px solid var(--line)}
#back{background:var(--hold);color:#120a24}
.gait{display:flex;gap:10px;flex-wrap:wrap;align-items:center;margin-top:10px;padding-top:10px;
border-top:1px solid var(--line)}
#ghold,#gwalk{background:transparent;color:var(--warn);border:2px solid var(--warn)}
#stop{background:var(--fail);color:#fff;font-size:20px;padding:16px 40px;margin-left:auto;letter-spacing:.14em;
box-shadow:0 0 0 1px rgba(229,83,75,.4),0 0 24px rgba(229,83,75,.25)}
.mode{font-size:22px;font-weight:700;margin:8px 0 2px;letter-spacing:.02em}.dim{color:var(--dim)}
ul.checks{list-style:none;margin:0;padding:0}ul.checks li{padding:3px 0}
.ok::before{content:"✓ ";color:var(--ok)}.warn::before{content:"! ";color:var(--warn)}
.fail::before{content:"✗ ";color:var(--fail)}
.tablewrap{overflow-x:auto}table{border-collapse:collapse;width:100%;font:13px var(--mono);font-variant-numeric:tabular-nums}
th,td{padding:4px 6px;text-align:right;border-bottom:1px solid var(--line);white-space:nowrap}
th:first-child,td:first-child{text-align:left}th{color:var(--dim);font-weight:500}
.bad{color:var(--fail)}.meh{color:var(--warn)}
.banner{margin:8px 0;padding:8px 10px;border-radius:4px;background:#3a1d1b;color:#ffd7d4}
.blockers{margin:6px 0 0;padding-left:18px;color:var(--warn)}
.full{grid-column:1/-1}
#events{max-height:180px;overflow:auto;font:12px var(--mono);color:#a9b7c4}
#est{font-variant-numeric:tabular-nums}
/* ---- the live view ---- */
.stage{display:grid;grid-template-columns:minmax(0,1fr) 300px;gap:12px;padding:0;overflow:hidden}
@media (max-width:900px){.stage{grid-template-columns:minmax(0,1fr)}}
.viewport{position:relative;min-height:460px;height:52vh;background:radial-gradient(ellipse at 50% 85%,#142331 0,#0b1118 70%)}
.hud{position:absolute;font:11px var(--mono);letter-spacing:.1em;text-transform:uppercase;color:var(--dim);pointer-events:none}
.hud.tl{top:12px;left:14px}.hud.bl{bottom:12px;left:14px}.hud.tr{top:12px;right:14px;text-align:right}.hud.br{bottom:12px;right:14px}
.hud .chip{display:inline-flex;align-items:center;gap:6px;margin-right:14px}
.sw{width:12px;height:12px;border-radius:2px;display:inline-block}
.sw.real{background:#8e9aa6}.sw.ghost{border:1px solid var(--acc);background:rgba(90,180,229,.2)}
.foot{width:10px;height:10px;border-radius:50%;background:#3a4652;display:inline-block}.foot.on{background:var(--ok);box-shadow:0 0 8px var(--ok)}
.corner{position:absolute;width:18px;height:18px;border-color:rgba(90,180,229,.45);border-style:solid;pointer-events:none}
.corner.a{top:6px;left:6px;border-width:2px 0 0 2px}.corner.b{top:6px;right:6px;border-width:2px 2px 0 0}
.corner.c{bottom:6px;left:6px;border-width:0 0 2px 2px}.corner.d{bottom:6px;right:6px;border-width:0 2px 2px 0}
#v3msg{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;font:12px var(--mono);color:var(--dim);pointer-events:none;text-align:center;padding:20px}
.side{padding:14px 14px 14px 0;display:flex;flex-direction:column;gap:10px}
@media (max-width:900px){.side{padding:0 14px 14px}}
#horizon{width:100%;aspect-ratio:1;max-width:260px;align-self:center}
.att{display:grid;grid-template-columns:1fr 1fr;gap:8px}
.att div{background:var(--panel2);border:1px solid var(--line);border-radius:4px;padding:6px 8px}
.att small{display:block;font:10px var(--mono);letter-spacing:.12em;color:var(--dim);text-transform:uppercase}
.att b{font:600 20px var(--mono);font-variant-numeric:tabular-nums}
#attsrc{font:11px var(--mono);color:var(--dim)}
</style></head><body>
<header>
  <div class="brand">
    <svg viewBox="0 0 32 32" aria-hidden="true"><path d="M16 2 28 9v14L16 30 4 23V9z" fill="none" stroke="#5ab4e5" stroke-width="2"/>
    <circle cx="16" cy="16" r="3.2" fill="#5ab4e5"/><path d="M16 16 16 6M16 16 24.5 21M16 16 7.5 21" stroke="#5ab4e5" stroke-width="1.6"/></svg>
    <div><h1>NEXUS <span>CONTROL</span></h1><div class="sub">Zeus · 8-DOF biped · operator</div></div>
  </div>
  <span id="safety" class="pill">—</span><span id="soft" class="pill" hidden></span>
  <div class="telemetry">
    <span><i class="live-dot off" id="livedot"></i><span id="link" class="dim">connecting…</span></span>
    <span>LOOP<b id="loopus">—</b></span>
    <span>BOARD T+<b id="uptime">—</b></span>
    <span>RUN T+<b id="runclock">—</b></span>
    <span id="deadman" class="dim"></span>
  </div>
</header>
<main>
<section class="full">
  <div class="controls">
    <button id="zero">ZERO ANKLES</button>
    <span class="dim" id="polname">Policy:</span>
    <button id="start" title="arm in policy mode: ramp to the policy's standing pose and hold it">START</button>
    <button id="walk" title="hand the robot to the policy">WALK</button>
    <button id="back" title="from anywhere - walking, holding, stopped, fallen: ramp every joint to zero over 3 s, then STOP. With drives off, it moves the joints that report a position and leaves the rest off">BACK TO STANDING</button>
    <button id="stop" title="space bar">STOP</button>
  </div>
  <div class="gait">
    <span class="dim">Hard-coded gait — no policy, no start checks:</span>
    <button id="ghold" title="arm into the hold, with none of the policy's checks">GAIT HOLD</button>
    <button id="gwalk" title="play the stored gait with zero residual - from the hold, or straight from idle">GAIT WALK</button>
    <span class="dim" id="gaitinfo"></span>
  </div>
  <div class="mode" id="mode">—</div>
  <div class="dim" id="modeinfo"></div>
  <ul class="blockers" id="blockers"></ul>
  <div class="banner" id="banner" hidden></div>
</section>
<section class="full stage">
  <div class="viewport" id="v3">
    <div id="v3msg">starting the 3D view…</div>
    <i class="corner a"></i><i class="corner b"></i><i class="corner c"></i><i class="corner d"></i>
    <div class="hud tl">Live digital twin</div>
    <div class="hud tr" id="v3mode"></div>
    <div class="hud bl"><span class="chip"><i class="sw real"></i>measured</span><span class="chip"><i class="sw ghost"></i>commanded</span></div>
    <div class="hud br"><span class="chip"><i class="foot" id="footL"></i>L foot</span><span class="chip"><i class="foot" id="footR"></i>R foot</span></div>
  </div>
  <div class="side">
    <h2>Attitude</h2>
    <canvas id="horizon"></canvas>
    <div class="att">
      <div><small>pitch</small><b id="attp">—</b></div>
      <div><small>roll</small><b id="attr">—</b></div>
      <div><small>height</small><b id="atth">—</b></div>
      <div><small>fwd speed</small><b id="attv">—</b></div>
    </div>
    <div id="attsrc"></div>
  </div>
</section>
<section><h2>Pre-flight</h2><ul class="checks" id="checks"></ul></section>
<section><h2>Estimator &amp; feet</h2><div id="est"></div></section>
<section class="full"><h2>Joints (deg)</h2><div class="tablewrap"><table id="joints"></table></div></section>
<section><h2>Springs</h2><div class="tablewrap"><table id="springs"></table></div></section>
<section><h2>Last run</h2><div id="run" class="dim">no run yet</div></section>
<section class="full"><h2>Events</h2><div id="events"></div></section>
</main>
<script>
const key = new URLSearchParams(location.search).get("key") || "";
const H = {"X-Zeus-Key": key};
const $ = id => document.getElementById(id);
let S = null, armedHere = false;
const f = (v, d=2) => v === null || v === undefined ? "—" : Number(v).toFixed(d);
// "+1.2° / -0.4°": a (pitch, roll) pair, pitch positive nose down
const pr = p => p ? `${p[0]===null?"—":(p[0]>=0?"+":"")+f(p[0],1)}° / ${p[1]===null?"—":(p[1]>=0?"+":"")+f(p[1],1)}°` : "—";
// The accelerometer and the board's filter should agree within a couple of
// degrees once the robot is still; more than that is worth a look.
const tiltOff = E => E.imu_tilt && E.est_tilt && E.imu_tilt[0]!==null && E.est_tilt[0]!==null &&
  Math.max(Math.abs(E.imu_tilt[0]-E.est_tilt[0]), Math.abs(E.imu_tilt[1]-E.est_tilt[1])) > 2;
const esc = s => String(s).replace(/[&<>"]/g, c => ({"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]));

async function act(path, confirmText){
  if (confirmText && !confirm(confirmText)) return;
  try{
    const r = await fetch(path, {method:"POST", headers:H});
    const j = await r.json();
    if (!j.success) alert(j.message || j.error || "refused");
  }catch(e){ alert("no answer from the robot: " + e); }
}
$("zero").onclick = () => act("/api/zero_ankles",
  "ZERO ANKLES: both feet must be FLAT right now. Zero them?");
$("start").onclick = () => act("/api/start");
$("walk").onclick = () => act("/api/walk", S && S.commander && S.commander.dry_run ?
  "DRY RUN: this releases the STORED GAIT with no policy - it falls within a second in " +
  "simulation. Release anyway?" : null);
$("stop").onclick = () => act("/api/stop");
$("back").onclick = () => act("/api/return");
$("ghold").onclick = () => act("/api/gait_hold");
$("gwalk").onclick = () => act("/api/gait_walk",
  "STORED GAIT ONLY: the recorded gait, open loop - no policy corrections and none of the " +
  "start checks (feet, roll, pose). It stops only at " +
  ((S && S.commander && S.commander.gait_tilt_stop_deg > 0) ? S.commander.gait_tilt_stop_deg +
   " deg of torso tilt, " : "(NO tilt stop) ") + "a jammed " +
  "joint, or STOP / space bar." + (S && S.board && S.board.safety === "ARMED" ? "" :
  " From idle the board first ramps into the stride over 3 s.") + " Go?");
document.addEventListener("keydown", e => { if (e.code === "Space"){ e.preventDefault(); act("/api/stop"); }});

setInterval(() => { fetch("/api/heartbeat", {method:"POST", headers:H}).catch(()=>{}); }, 200);

const MODES = {handshake:"Connecting to the board", watching:"Ready to START",
blocked:"Cannot arm yet", arming:"Arming the drives",
  arm_refused:"Board refuses to arm", ramping:"Ramping to the policy's standing pose",
  holding:"Holding the policy's standing pose",
  returning:"Going back to the standing pose", home:"Back at the standing pose — press STOP to idle the drives", ready:"Holding — READY TO WALK", walking:"WALKING",
  running:"Running", stopped:"Stopped", fallen:"FALLEN — press STOP to acknowledge",
  no_state:"No state from the board",
  gait_arming:"Hard-coded gait — arming", gait_ramping:"Hard-coded gait — ramping",
  gait_holding:"Hard-coded gait — HOLDING, press GAIT WALK",
  gait_walking:"HARD-CODED GAIT — WALKING (no policy)"};

let render = function(){
  if (!S) return;
  const L = S.link || {};
  $("link").textContent = L.connected ? `link ${f(L.rate_hz,0)} Hz` : "NO LINK TO THE BOARD";
  $("link").className = L.connected ? "dim" : "bad";
  const B = S.board || {};
  $("safety").textContent = B.safety || "—"; $("safety").className = "pill " + (B.safety||"");
  $("soft").hidden = !B.soft; $("soft").textContent = B.soft; $("soft").className = "pill " + B.soft;
  const D = S.deadman || {};
  $("deadman").textContent = D.armed_by_gui ? `dead-man armed (${D.heartbeat_age_ms} ms / ${D.limit_ms})` : "";

  const C = S.commander;
  const mode = C ? C.mode : null;
  $("mode").textContent = C ? (MODES[mode] || mode) : "No commander running";
  $("polname").textContent = C && C.policy ? `Policy ${C.policy}:` : "Policy:";
  $("modeinfo").textContent = C ? `${C.node} · ${C.policy}` + (C.dry_run ? " · DRY RUN" : "") +
     (C.policy_mode ? " · board in POLICY MODE" : "") +
     (C.residual_peak_deg ? ` · policy target up to ${f(C.residual_peak_deg,1)}° off the standing pose` : "") +
     (C.stop_reason ? ` · last stop: ${C.stop_reason}` : "") : "start walk.launch.py";
  $("blockers").innerHTML = C && C.blockers ? C.blockers.map(b => `<li>${esc(b)}</li>`).join("") : "";
  const ban = [];
  if (C && C.dry_run) ban.push("DRY RUN: the policy computes but sends zero. In policy mode zero is the standing pose: a released dry run stands still.");
  if (C && C.fall) ban.push("FALL: " + C.fall);
  if (B.arm_blocked) ban.push("The board refuses to arm: a joint has no position.");
  $("banner").hidden = !ban.length; $("banner").textContent = ban.join(" ");

  const armed = B.safety === "ARMED";
  $("zero").disabled = !L.connected || armed;
  $("start").disabled = !L.connected || !C || C.enabled || mode === "fallen";
  $("walk").disabled = !C || !C.can_walk || mode !== "ready";
  $("back").disabled = !C || ["handshake","no_state","returning","home"].includes(mode);
  const G = C && C.can_gait;
  $("ghold").disabled = !L.connected || !G || C.enabled || mode === "fallen";
  // From idle, or from the stored gait's own hold. Not from the policy's: the board holds that
  // in policy mode (v13), whose reference is the policy's pose, until it disarms.
  $("gwalk").disabled = !L.connected || !G || mode === "fallen" ||
    (C.enabled && mode !== "gait_holding");
  $("gaitinfo").textContent = !C ? "" : !G ? "needs policy:=rl (the commander that offers it)" :
    (C.gait_tilt_stop_deg > 0 ? `stops at ${f(C.gait_tilt_stop_deg,0)}° tilt` : "no tilt stop");

  $("checks").innerHTML = (S.checks||[]).map(c => `<li class="${c.level}">${esc(c.text)}</li>`).join("");

  const E = S.estimator || {};
  $("est").innerHTML = L.connected ? `
    <div class="${E.ok ? "" : "meh"}">estimator ${["INVALID","CONVERGING","OK"][E.fused_valid] || E.fused_valid}${E.shown ? "" : " · its numbers hidden until a foot switch closes"}</div>
    <div>IMU height above the lower foot ${f(E.height,3)} m · IMU tilt ${f(E.tilt,1)}°</div>
    <div>velocity lat/fwd/up ${(E.vel||[]).map(v=>f(v,3)).join(" / ")} m/s</div>
    <div class="${tiltOff(E)?"meh":""}">tilt pitch/roll: IMU ${pr(E.imu_tilt)} · estimator ${pr(E.est_tilt)}</div>
    <div class="dim">legs, if that sole is flat: left ${pr((E.legs_tilt||{}).left)} · right ${pr((E.legs_tilt||{}).right)}</div>
    <div>feet: left ${E.contacts&&E.contacts[0]?"DOWN":"up"}, right ${E.contacts&&E.contacts[1]?"DOWN":"up"} ·
         above the lower foot R/L ${(E.feet_above||[]).map(v=>f(v,3)).join(" / ")} m</div>
    <div class="dim">IMU |a| ${f(E.accel,2)} m/s² · |gyro| ${f(E.gyro,3)} rad/s</div>` : "";

  const J = S.joints || [];
  $("joints").innerHTML = "<tr><th>joint</th><th>actual</th><th>commanded</th><th>gait ref</th><th>error</th><th>fresh</th><th>drive</th></tr>" +
    J.map(j => `<tr><td>${j.name}</td><td>${f(j.pos)}</td><td>${f(j.target)}</td><td>${f(j.ref)}</td>
      <td class="${j.err!==null && Math.abs(j.err)>5?"bad":j.err!==null && Math.abs(j.err)>2?"meh":""}">${f(j.err)}</td>
      <td class="${j.fresh<50?"bad":""}">${j.fresh}%</td>
      <td class="${j.error.length?"bad":""}">${esc(j.state)}${j.error.length?" · "+esc(j.error.join(", ")):""}</td></tr>`).join("");
  $("springs").innerHTML = "<tr><th>spring</th><th>deflection</th><th>valid</th></tr>" +
    (S.springs||[]).map(s => `<tr><td>${s.name}</td><td>${f(s.deg,3)}</td><td class="${s.valid<95?"meh":""}">${s.valid}%</td></tr>`).join("");

  const R = S.last_run;
  $("run").innerHTML = R ? `<div>${f(R.duration_s,1)} s armed · reached ${esc(R.reached.join(", ")||"—")} · max tilt ${f(R.max_tilt_deg,1)}°</div>
    <div>stopped because: ${esc(R.stopped_because)}</div>
    <div class="tablewrap"><table>${Object.entries(R.max_err_deg).map(([k,v]) =>
      `<tr><td>${k}</td><td class="${v>5?"bad":v>2?"meh":""}">max error ${f(v)}°</td></tr>`).join("")}</table></div>
    <div class="dim">recording: ${esc(R.recording||"—")}</div>` : "no run yet";
  $("events").innerHTML = (S.events||[]).map(e => `<div>${esc(e[0])}  ${esc(e[1])}</div>`).join("");
}
;

const hms = s => { if (s === null || s === undefined) return "—"; s = Math.max(0, Math.floor(s));
  return [Math.floor(s/3600), Math.floor(s/60)%60, s%60].map(v => String(v).padStart(2,"0")).join(":"); };
const _render0 = render;
render = function(){
  _render0();
  const L = (S && S.link) || {}, B = (S && S.board) || {};
  $("livedot").className = "live-dot" + (L.connected ? "" : " off");
  $("loopus").textContent = L.connected && B.loop_us_max !== undefined ? B.loop_us_max + " µs" : "—";
  $("uptime").textContent = L.connected ? hms(L.board_uptime_s) : "—";
  $("runclock").textContent = S && S.run ? hms(S.run.duration_s) : "—";
  const C = S && S.commander;
  $("v3mode").textContent = C ? (MODES[C.mode] || C.mode) : "";
  const E = (S && S.estimator) || {};
  $("atth").textContent = E.height !== null && E.height !== undefined ? f(E.height, 2) + " m" : "—";
  $("attv").textContent = E.vel && E.vel[1] !== null && E.vel[1] !== undefined ? f(E.vel[1], 2) + " m/s" : "—";
};

function connect(){
  const es = new EventSource("/events?key=" + encodeURIComponent(key));
  es.onmessage = m => { S = JSON.parse(m.data); render(); };
  es.onerror = () => { $("link").textContent = "GUI connection lost - retrying"; $("link").className = "bad"; };
}
connect();
</script>
<script type="module">
// The live view. Separate from the controls on purpose: if WebGL or the model
// fails, this says so in the view's box and every button still works.
const key = new URLSearchParams(location.search).get("key") || "";
const msg = t => { document.getElementById("v3msg").textContent = t; };
const SRC = {levelled: "estimator, auto-levelled (what the 3° walk check uses)",
  estimator: "estimator", imu: "IMU only - the estimator is idle", none: "no tilt from the board"};
try {
  const m = await import("/static/nexus3d.js?key=" + encodeURIComponent(key));
  const view = await new m.RobotView(document.getElementById("v3"), {onStatus: msg}).init(key);
  const hz = document.getElementById("horizon");
  const sg = v => (v >= 0 ? "+" : "") + v.toFixed(1) + "°";
  m.poseStream(key, P => {
    view.push(P);
    const live = P.src !== "none";
    m.drawHorizon(hz, P.tilt[0], P.tilt[1], 3, live);
    document.getElementById("attp").textContent = live ? sg(P.tilt[0]) : "—";
    document.getElementById("attr").textContent = live ? sg(P.tilt[1]) : "—";
    document.getElementById("attsrc").textContent = "tilt from: " + (SRC[P.src] || P.src);
    document.getElementById("footL").className = "foot" + (P.c[0] ? " on" : "");
    document.getElementById("footR").className = "foot" + (P.c[1] ? " on" : "");
  });
  m.drawHorizon(hz, 0, 0, 3, false);
} catch (e) {
  msg("3D view unavailable: " + e.message + " - the controls are unaffected");
}
</script></body></html>
"""


if __name__ == "__main__":
    main()
