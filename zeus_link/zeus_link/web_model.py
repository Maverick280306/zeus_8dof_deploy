"""
The robot as the GUI's 3D view draws it: the URDF's kinematic tree plus every
link's CAD mesh, shrunk to something a browser can load over Wi-Fi.

The CAD export is 69 MB of STL - 1.4 million triangles, most of them in the
four motors' cooling fins and fasteners. Sent as-is, the page would take a
minute to open on the Pi's Wi-Fi and the laptop would draw it at a few frames a
second. Vertex clustering (snap every vertex to a grid, merge what lands in the
same cell, drop the triangles that collapse) brings each mesh under
TRIANGLE_BUDGET while keeping its silhouette - about 3 MB for the whole robot.
Fine detail goes; nobody reads a fin count off the live view.

It is built from the URDF installed on THIS machine, at GUI start, and cached
under the URDF's sha256 - so it can never show an older robot than the one
the rest of the workspace uses, and a new CAD export rebuilds it by itself.
Nothing generated is committed.

numpy only, no ROS, so CI's job without ROS tests it too.

File format (little-endian), read by web/nexus3d.js:
    b"NXM1", uint32 header length, header JSON (utf-8, space-padded to 4 bytes),
    then float32 positions and uint32 indices at the byte offsets the header
    gives, relative to the start of the data. Positions are metres in the
    LINK's frame - the visual origin and the mesh scale are already applied.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import struct
import threading
import xml.etree.ElementTree as ET
from typing import Dict, List, Optional, Tuple

import numpy as np

TRIANGLE_BUDGET = 12000          # per mesh; small parts are kept exactly
FIRST_CELL = 1.0                 # grid cell to try first, in the STL's units (mm)
MAGIC = b"NXM1"
CACHE_DIR = os.path.expanduser("~/.cache/zeus")


def find_description() -> Optional[str]:
    """zeus_description: the installed share dir, else next to this source tree."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return get_package_share_directory("zeus_description")
    except Exception:
        pass
    here = os.path.dirname(os.path.abspath(__file__))
    for up in ("../..", "../../.."):
        cand = os.path.normpath(os.path.join(here, up, "zeus_description"))
        if os.path.isdir(os.path.join(cand, "urdf")):
            return cand
    return None


# ---- geometry ----------------------------------------------------------------

def read_stl(path: str) -> np.ndarray:
    """(n, 3, 3) float64 triangle corners. Binary STL, or ASCII as a fallback."""
    with open(path, "rb") as f:
        data = f.read()
    if len(data) >= 84:
        n = struct.unpack_from("<I", data, 80)[0]
        if 84 + 50 * n == len(data):
            rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
            return np.frombuffer(data, rec, n, 84)["v"].astype(np.float64)
    # ASCII: every "vertex x y z" line, three per facet.
    vals = [line.split()[1:4] for line in data.decode("ascii", "replace").splitlines()
            if line.strip().startswith("vertex")]
    return np.asarray(vals, dtype=np.float64).reshape(-1, 3, 3)


def cluster(tris: np.ndarray, cell: float) -> Tuple[np.ndarray, np.ndarray]:
    """Weld vertices onto a grid of `cell`; (vertices (m,3), faces (k,3)).

    cell 0 welds only identical corners - the exact mesh, indexed. Faces that
    collapse to a line or a point, and duplicates, are dropped.
    """
    v = tris.reshape(-1, 3)
    # One int64 key per grid cell, 21 bits an axis: np.unique on a 1-D array
    # is ~20x faster than on rows (30 s for the robot became ~1.5 s). "Exact"
    # is a 0.001-unit grid: 2 million cells span 2 m in mm, past any part.
    g = np.floor((v - v.min(axis=0)) / (cell if cell > 0 else 1e-3) + 0.5).astype(np.int64)
    if g.max(initial=0) >= 1 << 21:
        raise ValueError("mesh too large for the grid: is it in metres, not mm?")
    keys = (g[:, 0] << 42) | (g[:, 1] << 21) | g[:, 2]
    _, inv, counts = np.unique(keys, return_inverse=True, return_counts=True)
    inv = inv.reshape(-1)
    verts = np.stack([np.bincount(inv, v[:, k], len(counts)) for k in range(3)], 1)
    verts /= counts[:, None]
    f = inv.reshape(-1, 3)
    f = f[(f[:, 0] != f[:, 1]) & (f[:, 1] != f[:, 2]) & (f[:, 0] != f[:, 2])]
    if len(f):
        s = np.sort(f, axis=1).astype(np.int64)
        _, first = np.unique((s[:, 0] << 42) | (s[:, 1] << 21) | s[:, 2], return_index=True)
        f = f[np.sort(first)]
    # drop vertices no face uses any more
    used, f = np.unique(f, return_inverse=True)
    return verts[used], f.reshape(-1, 3)


def simplify(tris: np.ndarray, budget: int = TRIANGLE_BUDGET) -> Tuple[np.ndarray, np.ndarray]:
    """The exact mesh if it is within budget, else the finest grid that is."""
    verts, faces = cluster(tris, 0.0)
    cell = FIRST_CELL
    while len(faces) > budget:
        verts, faces = cluster(tris, cell)
        cell *= 1.4
    return verts, faces


def rpy_matrix(r: float, p: float, y: float) -> np.ndarray:
    """URDF fixed-axis roll, pitch, yaw: R = Rz(y) Ry(p) Rx(r)."""
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _vec(el, attr: str, default: str) -> List[float]:
    return [float(x) for x in (el.get(attr, default) if el is not None else default).split()]


# ---- the model ---------------------------------------------------------------

def build(desc_dir: str, budget: int = TRIANGLE_BUDGET) -> bytes:
    """The whole robot, in the NXM1 format above."""
    urdf_path = os.path.join(desc_dir, "urdf", "zeus.urdf")
    root = ET.parse(urdf_path).getroot()
    with open(urdf_path, "rb") as f:
        sha = hashlib.sha256(f.read()).hexdigest()

    joints, children = [], set()
    for j in root.findall("joint"):
        o, ax = j.find("origin"), j.find("axis")
        joints.append(dict(name=j.get("name"), type=j.get("type"),
                           parent=j.find("parent").get("link"), child=j.find("child").get("link"),
                           xyz=_vec(o, "xyz", "0 0 0"), rpy=_vec(o, "rpy", "0 0 0"),
                           axis=_vec(ax, "xyz", "1 0 0")))
        children.add(j.find("child").get("link"))

    chunks: List[bytes] = []
    offset = 0
    links: Dict[str, list] = {}
    tri_total = 0
    cache: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}     # left/right parts share STLs
    for link in root.findall("link"):
        out = []
        for vis in link.findall("visual"):
            m = vis.find("geometry/mesh")
            if m is None:
                continue
            fn = m.get("filename").split("package://zeus_description/")[-1]
            path = os.path.join(desc_dir, fn)
            if path not in cache:
                cache[path] = simplify(read_stl(path), budget)
            verts, faces = cache[path]
            o = vis.find("origin")
            R = rpy_matrix(*_vec(o, "rpy", "0 0 0"))
            t = np.array(_vec(o, "xyz", "0 0 0"))
            scale = np.array(_vec(m, "scale", "1 1 1"))
            pos = ((verts * scale) @ R.T + t).astype("<f4").tobytes()
            idx = faces.astype("<u4").tobytes()
            out.append(dict(mesh=os.path.basename(fn), pos=[offset, len(verts) * 3],
                            idx=[offset + len(pos), len(faces) * 3]))
            chunks += [pos, idx]
            offset += len(pos) + len(idx)
            tri_total += len(faces)
        links[link.get("name")] = out

    roots = [name for name in links if name not in children]
    header = json.dumps(dict(urdf_sha256=sha, root=roots[0] if roots else None, joints=joints,
                             links=links, triangles=tri_total)).encode()
    header += b" " * (-len(header) % 4)
    return MAGIC + struct.pack("<I", len(header)) + header + b"".join(chunks)


def parse_header(blob: bytes) -> dict:
    """The JSON header of an NXM1 blob (for tests and checks)."""
    if blob[:4] != MAGIC:
        raise ValueError("not an NXM1 model")
    n = struct.unpack_from("<I", blob, 4)[0]
    return json.loads(blob[8:8 + n])


class ModelCache:
    """Builds the model once, off the caller's thread, and keeps it.

    The GUI must answer its first heartbeat within a second, and the build
    takes a few seconds on the Pi the first time - so it runs in a thread and
    the page asks again until it is ready. After that it comes from the cache
    file, named by the URDF's hash.
    """

    def __init__(self, desc_dir: Optional[str] = None, cache_dir: str = CACHE_DIR):
        self.desc_dir = desc_dir or find_description()
        self.cache_dir = cache_dir
        self.blob: Optional[bytes] = None
        self.error: Optional[str] = None
        self._thread = threading.Thread(target=self._load, daemon=True)

    def start(self) -> "ModelCache":
        self._thread.start()
        return self

    def _load(self) -> None:
        try:
            if self.desc_dir is None:
                raise FileNotFoundError("zeus_description not found")
            with open(os.path.join(self.desc_dir, "urdf", "zeus.urdf"), "rb") as f:
                sha = hashlib.sha256(f.read()).hexdigest()[:16]
            path = os.path.join(self.cache_dir, f"gui_model_{sha}_{TRIANGLE_BUDGET}.bin")
            try:
                with open(path, "rb") as f:
                    self.blob = f.read()
                return
            except OSError:
                pass
            blob = build(self.desc_dir)
            try:
                os.makedirs(self.cache_dir, exist_ok=True)
                tmp = path + ".tmp"
                with open(tmp, "wb") as f:
                    f.write(blob)
                os.replace(tmp, path)
            except OSError:
                pass                # no cache: rebuilt next start, still served now
            self.blob = blob
        except Exception as exc:     # the 3D view is a nicety: never take the GUI down
            self.error = f"{type(exc).__name__}: {exc}"
