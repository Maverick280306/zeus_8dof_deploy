"""
End-to-end: rl_policy_node and the real link node against fake_board, over a pty.

Needs a built, sourced workspace, like zeus_link/test/e2e_fake_board.py:

    source install/setup.bash && python3 zeus_control_interface/test/e2e_policy.py

The policy is lower_ankle_v1, which runs in the board's POLICY MODE (protocol v13): START arms
into the hold with NexusCommand.policy set, the board ramps to the policy's standing pose, and
WALK releases it to the policy. fake_board models a robot standing on its feet (--standing) and,
in policy mode, drives the joints exactly where ref_angle + residual says.

  1. enable false                     the board never arms
  2. enable true, default dry_run     arms in POLICY mode, releases, and sends zero - standing
  3. enable true, dry_run false       arms in POLICY mode, targets go out, none rejected
  4. enable true, release false       arms into the hold at the standing pose, never walks
  5. a lost right-ankle zero          zeroed by the link node on start, then arms
  6. both foot switches open          holds at the pose, but WALK is never released
"""

import json
import os
import signal
import subprocess
import sys
import tempfile
import time

from ament_index_python.packages import get_package_prefix

PKG = "zeus_control_interface"
LINK = os.path.join(get_package_prefix("zeus_link"), "lib", "zeus_link")
NODE = os.path.join(get_package_prefix(PKG), "lib", PKG, "rl_policy_node")
failures = []


def check(ok, what):
    print(("  ok    " if ok else "  FAIL  ") + what, flush=True)
    if not ok:
        failures.append(what)


tmp = tempfile.mkdtemp(prefix="zeus_policy_e2e_")
ENV = dict(os.environ, ROS_DOMAIN_ID=str(100 + os.getpid() % 50),
           ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST", PYTHONUNBUFFERED="1")


def scenario(name, seconds, *params, board_extra=()):
    link, summary = os.path.join(tmp, name), os.path.join(tmp, name + ".json")
    log = open(os.path.join(tmp, name + ".log"), "w+")
    board_args = ["--link", link, "--summary", summary, "--duration", str(seconds + 8),
                  *board_extra]
    board = subprocess.Popen([os.path.join(LINK, "fake_board"), *board_args, "--standing"],
                             stdout=log, stderr=subprocess.STDOUT, env=ENV)
    for _ in range(50):
        if os.path.exists(link):
            break
        time.sleep(0.1)
    ln = subprocess.Popen([os.path.join(LINK, "link_node"), "--ros-args", "-p", f"port:={link}"],
                          stdout=log, stderr=subprocess.STDOUT, env=ENV)
    args = [x for p in params for x in ("-p", p)]
    pol = subprocess.Popen([NODE, "--ros-args", *args], stdout=log, stderr=subprocess.STDOUT, env=ENV)

    time.sleep(seconds)
    for p in (pol, ln):
        p.send_signal(signal.SIGINT)
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.kill()
    board.send_signal(signal.SIGTERM)
    board.wait(timeout=10)
    log.seek(0)
    return json.load(open(summary)), log.read()


def armed_policy(s):
    """The fake board's own record: armed, into the hold, in policy mode."""
    return any(e[2] == "ARMED" and "HOLD" in e[3] and "POLICY" in e[3] for e in s["events"])


print("enable false:", flush=True)
s, log = scenario("idle", 8, "enable:=false")
check(s["enables"] == 0 and s["commands"] > 500, f"{s['commands']} commands, none enabled")
check(not [e for e in s["events"] if e[2] == "ARMED"], "board never armed")

print("enable true, dry run:", flush=True)
s, log = scenario("dry", 10, "enable:=true")
check(armed_policy(s), "board armed into the hold, in POLICY mode")
check("guards clear" in log, "guards cleared")
check("released at phase" in log, "released to the policy")
check("DRY RUN" in log, "node says it is sending zero - standing at the pose")
check("Traceback" not in log, "no exception")

print("enable true, live:", flush=True)
s, log = scenario("live", 10, "enable:=true", "dry_run:=false")
check(armed_policy(s), "board armed into the hold, in POLICY mode")
check(s["rejected"] == 0 and s["crc_bad"] == 0, f"{s['enables']} enabled, none rejected")
check("Traceback" not in log, "no exception")
peak = [ln for ln in log.splitlines() if "off the standing pose by up to" in ln]
check(bool(peak) and "DRY RUN" not in peak[-1] and "up to 0.0 deg" not in peak[-1],
      "the policy's targets are really going out: " + (peak[-1].split("]: ")[-1] if peak else "none"))
# Warnings are throttled to one per 2 s, so this counts bad windows. One is a
# loaded machine; a run of them is inference not fitting in the tick.
late = log.count("tick late")
check(late <= 1, f"250 Hz timer kept up with inference ({late} late windows)")

print("enable true, release false - the first thing to run on the robot:", flush=True)
s, log = scenario("hold", 9, "enable:=true", "release:=false")
check(armed_policy(s), "board armed INTO A HOLD, in policy mode")
check("HOLDING the standing pose" in log, "node reports it is holding the standing pose")
check("released at phase" not in log, "and never released")
check("Traceback" not in log, "no exception")

print("right ankle reads 6.5 deg at launch: the link node zeroes it, then it arms:", flush=True)
s, log = scenario("ankle", 9, "enable:=true", "release:=false",
                  board_extra=("--ankle-offset", "6.5"))
check(s.get("ankle_zeroings", 0) >= 1, "the link node zeroed the ankles on start")
check(armed_policy(s), "and the robot then armed into the hold from the new zero")

print("both foot switches open:", flush=True)
s, log = scenario("feet", 9, "enable:=true", "dry_run:=false", board_extra=("--feet-up",))
check(armed_policy(s), "armed into the hold at the pose")
check("released at phase" not in log, "but never released to the policy")
check("feet must be down on their switches" in log, "and the node said why")

print(f"\nlogs in {tmp}")
if failures:
    print(f"{len(failures)} FAILED")
    sys.exit(1)
print("POLICY END-TO-END PASSED")
