"""
The right hip roll reads its motor encoder through 26:1 since 2026-12-14, and
the drive picks the motor turn nearest zero at power-up. Powered up more than
6.9 deg from zero, it reads a whole motor turn (13.85 deg) off with no error.
joint_memory.py keeps the last angle seen and refuses arming when the drive
comes back reading something else.

What a failure would mean on the robot: an arm that drives the hip roll toward
a zero 13.85 deg from the real one, into its stop - or a memory that blocks
every run for nothing.
"""

import json
import math

from zeus_link.joint_memory import JointMemory
from zeus_link.nexus_proto import JOINT_NAMES

R = JOINT_NAMES.index("right_hip_roll")
D = math.radians


def pos(rhr_deg, others=0.0):
    p = [others] * len(JOINT_NAMES)
    p[R] = D(rhr_deg) if rhr_deg is not None else float("nan")
    return p


ALL = [True] * len(JOINT_NAMES)
OFF = [True] * len(JOINT_NAMES)
OFF[R] = False


def mem(tmp_path):
    return JointMemory(str(tmp_path / "m.json"), ["right_hip_roll"], list(JOINT_NAMES))


def test_first_run_takes_the_reading_and_remembers_it(tmp_path):
    m = mem(tmp_path)
    assert m.update(pos(0.4), ALL, 0.0) == [] and not m.blocking()
    saved = json.load(open(tmp_path / "m.json"))
    assert abs(saved["rad"]["right_hip_roll"] - D(0.4)) < 1e-9


def test_a_power_up_where_it_was_left_is_fine(tmp_path):
    m = mem(tmp_path)
    m.update(pos(5.0), ALL, 0.0)            # session ends at +5 deg
    m2 = mem(tmp_path)                      # the link node restarts
    assert m2.update(pos(5.3), ALL, 10.0) == [] and not m2.blocking()


def test_a_turn_off_after_a_drive_power_cycle_blocks_and_says_why(tmp_path):
    # Left at +8 deg (past half a motor turn), the drive powers up at 8 - 13.85.
    m = mem(tmp_path)
    m.update(pos(8.0), ALL, 0.0)
    m.update(pos(None), OFF, 1.0)           # drive power cut
    lines = m.update(pos(8.0 - 13.85), ALL, 5.0)
    assert m.blocking() and lines and "right_hip_roll" in lines[0] and "+8.00" in lines[0]
    # ... and the wrong reading never overwrites the truth
    m.update(pos(8.0 - 13.85), ALL, 9.0)
    assert abs(json.load(open(tmp_path / "m.json"))["rad"]["right_hip_roll"] - D(8.0)) < 1e-9


def test_accept_takes_the_drive_and_unblocks(tmp_path):
    m = mem(tmp_path)
    m.update(pos(8.0), ALL, 0.0)
    m.update(pos(None), OFF, 1.0)
    m.update(pos(-5.85), ALL, 2.0)
    assert m.blocking()
    assert "accepted" in m.accept(pos(-5.85)) and not m.blocking()
    assert abs(mem(tmp_path).stored["right_hip_roll"] - D(-5.85)) < 1e-9


def test_writes_are_throttled_and_only_on_real_change(tmp_path):
    m = mem(tmp_path)
    m.update(pos(0.0), ALL, 0.0)
    m.update(pos(2.0), ALL, 0.1)            # inside the write period: held back
    assert abs(json.load(open(tmp_path / "m.json"))["rad"]["right_hip_roll"]) < 1e-9
    m.update(pos(2.0), ALL, 0.7)
    assert abs(json.load(open(tmp_path / "m.json"))["rad"]["right_hip_roll"] - D(2.0)) < 1e-9


def test_a_corrupt_file_is_treated_as_nothing_stored(tmp_path):
    (tmp_path / "m.json").write_text("{not json")
    m = mem(tmp_path)
    assert m.stored == {} and m.update(pos(1.0), ALL, 0.0) == [] and not m.blocking()
