"""
The last angle of each joint that reads its MOTOR encoder, kept across power cycles.

Why (2026-12-14): the right hip roll's load-side encoder died and the builder
would not strip the robot to fix it, so its drive now reads the motor's onboard
encoder through the 26:1 box. That encoder is absolute only within one motor
turn - 13.85 deg of hip roll. At power-up the ODrive picks the motor turn
nearest zero (approx_init_pos 0), so the joint must power up within +/-6.9 deg
of zero; the builder ends every session at the standing pose to make sure of it.

When that does not happen - a fall, a STOP mid-walk, a brownout - the drive
does not fail safely: it reports a believable angle exactly one motor turn off,
with no error. The joint is non-backdrivable, so it powers up where it was
left, and the last angle this node saw is the truth. This module keeps that
angle in a file and, each time the drive appears (link node start, or the
drive's telemetry returning after a power cycle), compares. A difference past
the tolerance BLOCKS enable until someone looks: an arm would drive the joint
toward a zero that is 13.85 deg away from the real one, into its stop.

Pure Python, no ROS, so it can be tested on its own.
"""

from __future__ import annotations

import json
import math
import os
import tempfile
from typing import Dict, Iterable, List, Optional


class JointMemory:

    def __init__(self, path: str, joints: Iterable[str], names: List[str],
                 tol_rad: float = math.radians(3.0),
                 write_min_rad: float = math.radians(0.05),
                 write_period_s: float = 0.5) -> None:
        self.path = os.path.expanduser(path)
        self.names = list(names)
        self.watch = [n for n in joints if n in self.names]
        self.tol = tol_rad
        self.write_min = write_min_rad
        self.write_period = write_period_s
        self.stored: Dict[str, float] = self._load()
        self.present = {n: False for n in self.watch}
        self.mismatch: Dict[str, tuple] = {}          # name -> (reads, last seen)
        self._last_write_t = -1e9
        self._written = dict(self.stored)

    # ---- file -----------------------------------------------------------------

    def _load(self) -> Dict[str, float]:
        try:
            with open(self.path) as f:
                d = json.load(f)
            return {k: float(v) for k, v in d.get("rad", {}).items()
                    if k in self.watch and math.isfinite(float(v))}
        except (OSError, ValueError, TypeError, AttributeError):
            return {}

    def _save(self) -> None:
        d = {"note": "last joint angles seen by zeus_link (joint_memory.py) - radians, "
                     "board frame. Delete to start over.",
             "rad": self.stored,
             "deg": {k: round(math.degrees(v), 3) for k, v in self.stored.items()}}
        folder = os.path.dirname(self.path) or "."
        os.makedirs(folder, exist_ok=True)
        # Write-then-rename: a power cut mid-write leaves the old file, never half of one.
        fd, tmp = tempfile.mkstemp(dir=folder, prefix=".joint_memory_")
        with os.fdopen(fd, "w") as f:
            json.dump(d, f, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, self.path)
        self._written = dict(self.stored)

    # ---- per packet -----------------------------------------------------------

    def update(self, joint_pos, fresh, now: float) -> List[str]:
        """One state packet. `fresh[i]`: drive i's telemetry is current. Returns
        log lines for anything that changed (a mismatch found or cleared)."""
        lines = []
        dirty = False
        for name in self.watch:
            i = self.names.index(name)
            q = joint_pos[i]
            here = bool(fresh[i]) and math.isfinite(q)
            if not here:
                self.present[name] = False      # gone: checked again when it returns
                continue
            if not self.present[name]:
                self.present[name] = True
                last = self.stored.get(name)
                if last is not None and abs(q - last) > self.tol:
                    self.mismatch[name] = (q, last)
                    lines.append(self.why(name))
                    continue
                self.mismatch.pop(name, None)
            if name in self.mismatch:
                continue                        # never overwrite the truth with a wrong reading
            if name not in self.stored or abs(q - self._written.get(name, 1e9)) > self.write_min:
                self.stored[name] = q
                dirty = True
        if dirty and now - self._last_write_t >= self.write_period:
            self._last_write_t = now
            self._save()
        return lines

    # ---- the gate -------------------------------------------------------------

    def blocking(self) -> bool:
        return bool(self.mismatch)

    def why(self, name: Optional[str] = None) -> str:
        items = [name] if name else list(self.mismatch)
        parts = []
        for n in items:
            q, last = self.mismatch[n]
            parts.append(f"{n} reads {math.degrees(q):+.2f} deg but was {math.degrees(last):+.2f} deg "
                         f"when last seen ({math.degrees(q - last):+.2f} deg)")
        return ("; ".join(parts) + " - a motor-encoder joint that powered up away from zero "
                "reads a whole motor turn off. Arming refused. If the drive is right "
                "(re-zeroed, or moved on purpose): "
                "ros2 service call /zeus/accept_joint_angles std_srvs/srv/Trigger")

    def accept(self, joint_pos) -> str:
        """The operator says the drives are right: take what they read now."""
        took = []
        for name in list(self.mismatch):
            q = joint_pos[self.names.index(name)]
            if math.isfinite(q):
                self.stored[name] = q
                took.append(f"{name} {math.degrees(q):+.2f} deg")
                del self.mismatch[name]
        if took:
            self._save()
        return ("accepted: " + ", ".join(took)) if took else "nothing to accept"
