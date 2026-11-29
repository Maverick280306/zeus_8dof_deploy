#!/usr/bin/env python3
"""
The policy walking on the FIRMWARE ESTIMATOR's numbers, in its own training
simulator.

closed_loop_check.py feeds the deployed Pi code the simulator's truth: it
proves the adapter is faithful, and says nothing about the estimator. Here
MuJoCo plays the robot's SENSORS instead - accelerometer, gyro, joint angles,
springs and the foot switches - and the board's own fusion.c, built from a
stm32_zeuss checkout, turns them into pelvis_z, quat, vel_hdg and foot_z, as
it does on the robot. The policy acts on those, through obs_adapter.

    ~/simvenv/bin/python zeus_control_interface/sim_check/estimator_loop.py
    ... --firmware ~/Downloads/stm32_zeuss --starts 8 --modes truth,est

Needs mujoco and gymnasium (a --system-site-packages venv; never pip
--user on the Pi) and a C compiler. Nothing else from training.

Modes, each over the same randomised starts (training's domain randomisation
on, start phase spread over the stride, from rest after the estimator has
watched the robot stand still for 1 s):

    truth     the simulator's own values, as trained           - the ceiling
    est       the estimator, contact from a centre switch      - the robot
    est_any   the estimator, contact = any part of the sole    - the estimator
                                                                 alone
    truth_sw  the truth, but the policy's CONTACT input from   - the switch
              a centre switch                                    alone

What it found (2026-11-29, 8 starts, 10 s each):

    truth                         8/8 walked, mean 10.0 s
    est, glitch filter before     0/8 walked, mean  2.7 s
    est, glitch filter after      4/8 walked, mean  7.5 s
    est_any (after)               5/8 walked, mean  7.5 s
    truth_sw                      3/8 walked, mean  7.0 s

A centre switch costs about as much as everything else the estimator does
wrong. Eight starts of a policy this sensitive move a run or two between
builds that differ only in timing; compare means over many, not one start.

The centre "switch" closes when the sole site is within 3 mm of the floor.
"""
from __future__ import annotations

import argparse
import ctypes
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
import types
from types import SimpleNamespace

import numpy as np

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BUNDLE = os.path.join(REPO, "zeus_control_interface", "policy", "z1_softland_tol05")
SWITCH_GAP_M = 0.003
STAND_TICKS = 500           # 2 ms physics steps: 1 s still before the walk
FP = ctypes.POINTER(ctypes.c_float)


def build_estimator(firmware: str, out_dir: str) -> ctypes.CDLL:
    app = os.path.join(firmware, "Appli", "App")
    src = [os.path.join(firmware, "tools", "replay", "est_lib.c")] + \
          [os.path.join(app, f) for f in ("fusion.c", "inekf.c", "lie_group.c",
                                          "zeus_kinematics.c", "robot_config.c")]
    lib = os.path.join(out_dir, "libest.so")
    subprocess.run(["cc", "-shared", "-fPIC", "-std=c11", "-O2", "-DNEXUS_HOSTTEST=1",
                    "-I" + os.path.join(firmware, "tools", "hosttest", "stub"), "-I" + app,
                    "-o", lib] + src + ["-lm"], check=True)
    L = ctypes.CDLL(lib)
    L.est_tick.argtypes = [ctypes.c_uint, FP, FP, FP, FP, ctypes.c_ubyte, FP]
    return L


def training_env(out_dir: str):
    """The bundle's training source, with its mesh paths pointed at this repo."""
    src = os.path.join(out_dir, "source")
    shutil.copytree(os.path.join(BUNDLE, "source"), src)
    xml = os.path.join(src, "zeus.xml")
    meshes = os.path.join(REPO, "zeus_description", "meshes")
    text = re.sub(r'(meshdir|file)="[^"]*/meshes', lambda m: f'{m.group(1)}="{meshes}', open(xml).read())
    open(xml, "w").write(text)
    sys.path[:0] = [src, os.path.join(REPO, "zeus_control_interface"), os.path.join(REPO, "zeus_link")]
    os.chdir(src)
    os.environ.setdefault("QUIET_LIMITS", "1")


def f32(v):
    return (ctypes.c_float * len(v))(*[float(x) for x in v])


def run(L, ze, mujoco, pol, ObsAdapter, mode: str, phase: float, seed: int, secs: float):
    use_est = mode.startswith("est")
    est_contact = "any" if mode == "est_any" else "switch"
    pol_contact = "switch" if mode in ("est", "truth_sw") else "any"

    e = ze.ZeusWalkEnv("gait_library.npz", dr=True, seed=seed)
    e.set_vcmd(pol.gait.speed)
    m = e.m
    sid = lambda n: m.sensor_adr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_SENSOR, n)]
    s_acc, s_gyro, s_quat, s_vel = sid("imu_acc"), sid("imu_gyro"), sid("imu_quat"), sid("imu_vel")
    imu = m.site("imu").id
    out = (ctypes.c_float * 12)()
    L.est_init()
    clock = [0]

    def contacts(d, how):
        if how == "switch":
            return (1 if d.site_xpos[e.site_l][2] < SWITCH_GAP_M else 0) | \
                   (2 if d.site_xpos[e.site_r][2] < SWITCH_GAP_M else 0)
        cl, cr, _ = e._contacts()
        return (1 if cl else 0) | (2 if cr else 0)

    def feed(d, accel, gyro):
        clock[0] += 2000            # one physics step; the board's tick is 1 ms, its IMU 2.5
        L.est_tick(clock[0], f32(accel), f32(gyro), f32(d.qpos[e.qa] / (2 * math.pi)),
                   f32(d.qpos[e.sqa]), contacts(d, est_contact), out)

    # Every physics step, the estimator sees that step's sensors.
    real_step = mujoco.mj_step

    def step(mm, dd):
        real_step(mm, dd)
        sd = dd.sensordata
        feed(dd, sd[s_acc:s_acc + 3], sd[s_gyro:s_gyro + 3])

    ze.mujoco = types.SimpleNamespace(**{k: getattr(mujoco, k) for k in dir(mujoco) if not k.startswith("__")})
    ze.mujoco.mj_step = step

    e.reset(seed=seed, options={"phase": phase})
    e.d.qvel[:] = 0
    mujoco.mj_forward(e.m, e.d)
    e._cl, e._cr, _ = e._contacts()
    e.hist = None
    g_body = e.d.site_xmat[imu].reshape(3, 3).T @ np.array([0.0, 0.0, 9.81])
    for _ in range(STAND_TICKS):
        feed(e.d, g_body, [0.0, 0.0, 0.0])

    ad = ObsAdapter(pol)
    x0 = e.d.qpos[0]
    verr = []
    for i in range(int(secs * 50)):
        d = e.d
        sd = d.sensordata
        q, dq = e._joint_out()
        tq = sd[s_quat:s_quat + 4].copy()
        gy = sd[s_gyro:s_gyro + 3].copy()
        vw = d.site_xmat[imu].reshape(3, 3) @ sd[s_vel:s_vel + 3]
        yaw = math.atan2(2 * (tq[0] * tq[3] + tq[1] * tq[2]), 1 - 2 * (tq[2] ** 2 + tq[3] ** 2))
        cy, sy = math.cos(yaw), math.sin(yaw)
        true_v = [-sy * vw[0] + cy * vw[1], cy * vw[0] + sy * vw[1], vw[2]]
        if use_est:
            st = SimpleNamespace(pelvis_z=out[2], quat=list(out[6:10]), vel_hdg=list(out[3:6]),
                                 foot_z=[out[10], out[11]])
        else:
            st = SimpleNamespace(pelvis_z=d.site_xpos[imu][2], quat=tq, vel_hdg=true_v,
                                 foot_z=[d.site_xpos[e.site_r][2], d.site_xpos[e.site_l][2]])
        c = contacts(d, pol_contact)
        st.gyro = gy
        st.joint_pos, st.joint_vel, st.spring_angle = q, dq, d.qpos[e.sqa].copy()
        st.ref_angle = e._ref(e.phase, "q_joints")
        st.contact = [float(c & 1), float((c >> 1) & 1)]
        st.phase = e.phase % 1.0
        verr.append(math.hypot(out[3] - true_v[0], out[4] - true_v[1]))
        frame = ad.frame(st)
        if frame is None:
            return i / 50, float("nan"), float(np.median(verr))
        a = pol.act(ad.stack(frame))
        ad.a_prev = a.astype(np.float64)
        _, _, term, *_ = e.step(a)
        if term:
            return (i + 1) / 50, e.d.qpos[0] - x0, float(np.median(verr))
    return secs, e.d.qpos[0] - x0, float(np.median(verr))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--firmware", default=os.path.join(REPO, "..", "stm32_zeuss"),
                    help="stm32_zeuss checkout whose Appli/App estimator to test")
    ap.add_argument("--starts", type=int, default=8)
    ap.add_argument("--secs", type=float, default=10.0)
    ap.add_argument("--modes", default="truth,est,est_any,truth_sw")
    a = ap.parse_args(argv)
    firmware = os.path.abspath(a.firmware)

    with tempfile.TemporaryDirectory() as tmp:
        L = build_estimator(firmware, tmp)
        training_env(tmp)
        import mujoco
        import zeus_env as ze
        from zeus_control_interface.obs_adapter import ObsAdapter
        from zeus_control_interface.policy_runtime import Policy
        pol = Policy(BUNDLE)

        print(f"firmware {firmware}, {a.starts} starts x {a.secs:.0f} s, training randomisation on")
        for mode in a.modes.split(","):
            alive = []
            for k in range(a.starts):
                t, dx, ve = run(L, ze, mujoco, pol, ObsAdapter, mode, k / a.starts, 100 + k, a.secs)
                alive.append(t)
                print(f"  {mode:8s} start {k} (phase {k / a.starts:.3f}): alive {t:5.2f} s  "
                      f"{dx:+.2f} m  velocity error {ve:.3f} m/s", flush=True)
            full = sum(t >= a.secs for t in alive)
            print(f"{mode:8s} {full}/{a.starts} walked {a.secs:.0f} s, mean alive {np.mean(alive):.2f} s",
                  flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
