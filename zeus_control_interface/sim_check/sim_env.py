"""
sim_env.py -- the policy's own training environment, as the two sim checks here use it.

    PY=~/simvenv/bin/python            # numpy, mujoco, gymnasium
    $PY zeus_control_interface/sim_check/check_interface.py
    $PY zeus_control_interface/sim_check/run_sim_check.py

The env and model are the ones the policy was trained with: policy/lower_ankle_v1/source/. Its
model names ten leg-against-leg collision meshes (../meshes/hulls/*.stl) that the bundle does not
carry, so the model is loaded from a scratch copy with those ten geoms taken out. They only ever
touch the OTHER leg, never the floor, and a straight walk with the feet 0.22 m apart never brings
the legs together; everything the policy feels - the soles on the floor, the joints, the PD - is
unchanged.

fake_board_state() reports the robot the way the board does in policy mode: the IMU's height
and heading-frame velocity, every joint in the board's own convention (config.BOARD_MAP), foot
heights in the estimator's world, the centre switch of each foot, the standing pose as ref_angle.
"""
import os
import shutil
import sys
import tempfile
import warnings
import xml.etree.ElementTree as ET

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
PKG = os.path.dirname(HERE)
sys.path.insert(0, PKG)

from zeus_control_interface import config as C                       # noqa: E402
from zeus_control_interface.obs_adapter import quat_to_mat, rot_z, yaw_of   # noqa: E402

SOURCE = os.path.join(PKG, C.POLICY_DIR, "source")

# The robot's foot switch is one button at the centre of the sole: pressed when that point is
# on the floor. Within this much of it counts.
SWITCH_TRAVEL_M = 0.001


def load_env_module(env_dir: str = ""):
    """zeus_pure_env, importable from a folder whose biped_sim.xml loads without the hull meshes."""
    warnings.filterwarnings("ignore")
    src = env_dir or SOURCE
    xml = os.path.join(src, "biped_sim.xml")
    hulls = os.path.join(src, "..", "meshes", "hulls")
    if not os.path.isdir(hulls):
        dst = tempfile.mkdtemp(prefix="zeus_sim_env_")
        for f in ("zeus_pure_env.py", "biped_sim.xml", "biped.xml"):
            if os.path.exists(os.path.join(src, f)):
                shutil.copy(os.path.join(src, f), dst)
        t = ET.parse(xml)
        r = t.getroot()
        gone = set()
        for asset in r.iter("asset"):
            for m in list(asset):
                if m.tag == "mesh" and "hulls/" in (m.get("file") or ""):
                    gone.add(m.get("name"))
                    asset.remove(m)
        for parent in r.iter():
            for g in list(parent):
                if g.tag == "geom" and g.get("mesh") in gone:
                    parent.remove(g)
        t.write(os.path.join(dst, "biped_sim.xml"))
        src = dst
    sys.path.insert(0, src)
    import zeus_pure_env
    return zeus_pure_env


def sole_bottoms(env) -> np.ndarray:
    """World position of the centre of each sole's underside, [left, right]."""
    import mujoco
    m, d = env.model, env.data
    out = []
    for name in ("L_foot_1_sole", "R_foot_1_sole"):
        sid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SITE, name)
        R = d.site_xmat[sid].reshape(3, 3)
        out.append(d.site_xpos[sid] + R @ np.array([0.0, 0.0, -m.site_size[sid][2]]))
    return np.array(out)


def fake_board_state(env, adapter, ref_board, phase) -> dict:
    """What the board would report about the simulated robot, in policy mode."""
    d = env.data
    R = quat_to_mat(d.qpos[3:7] / np.linalg.norm(d.qpos[3:7]))      # not xmat: stale after step
    w_b = d.qvel[3:6].copy()
    r_w = R @ adapter.imu_in_base
    v_imu = d.qvel[0:3] + np.cross(R @ w_b, r_w)
    v_h = rot_z(-yaw_of(R)) @ v_imu                                   # heading frame
    sole = sole_bottoms(env)
    q, dq = d.qpos[env.qpos_adr], d.qvel[env.qvel_adr]
    return {"pelvis_z": [d.qpos[2] + r_w[2]], "quat": d.qpos[3:7].copy(), "gyro": w_b,
            "vel_hdg": [v_h[1] / adapter.LATERAL_SIGN, v_h[0], v_h[2]],
            "joint_pos": adapter.joints_to_board(q), "joint_vel": adapter.joints_to_board(dq),
            "ref_angle": np.asarray(ref_board, dtype=float),
            "contact": [float(z < SWITCH_TRAVEL_M) for z in sole[:, 2]],
            "foot_z": [sole[1, 2], sole[0, 2]],                       # right, left - fusion.c
            "phase": [phase]}
