"""
convert_lower.py -- Lower_4Dec.urdf (Fusion export) -> MuJoCo MJCF ready for RL (env/biped.xml).

    python convert_lower.py Lower_4Dec.urdf --meshdir meshes --out env/biped.xml
    python -m mujoco.viewer --mjcf=env/biped.xml

The robot: 8 motors (hip pitch, hip roll, knee pitch, ankle pitch per leg) and 4 passive series
springs (behind the hip-pitch and knee motors).  No ankle roll.  Same part family as the old
8-DOF Zeus (spring, roll-bracket, knee-bracket and foot masses match zeus.xml exactly), so the
drive data below is the old Zeus data (zeus_model.py, geared build 2026-09-21).

What this script fixes in the export
  * Joint names: Fusion's Revolute_N, with left/right swapped on several links.  JOINT_MAP gives
    each one the env's name (L_hip_pitch_joint, L_hip_pitch_spring_joint, ...).
  * Motor vs spring: in each hip/knee pair the joint between the motor housing and the small
    spring link is the MOTOR, the joint between the spring link and the bracket is the SPRING
    (the same layout as the old zeus.xml).
  * Frame: in the CAD, +y is forward, -x is the robot's left, and the base origin is 0.73 m
    below the hips.  The base is re-expressed so x is forward, y left, z up, origin at the hip
    centre (the same convention the old clean_urdf.py used: a 90 deg turn about z).
  * Joint signs: the export mirrors the right leg's pitch axes (and the left hip roll), so the
    same command moved the two legs differently.  Axes are flipped where needed so that, on BOTH
    legs:  hip pitch + = leg swings forward;  knee pitch - = knee bends (shin back);  ankle pitch
    + = toes up;  hip roll + = foot moves inward.  The flipped joints are printed and listed in
    README.md -- a policy run on the real robot must apply the same sign per joint.
  * Limits: every joint is +-180 deg / 100 N m / 20 rad/s in the export (placeholders).  Ranges
    come from RANGE_DEG (collision-checked against the meshes with joint_limits.py), torque and
    speed from DRIVES.
  * Meshes over MuJoCo's 200k-triangle limit were split into two files beforehand (lossless).
    All meshes are visual only; each foot gets a fitted box for contact.
"""
import argparse
import copy
import json
import os
import sys
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

# ---------------------------------------------------------------------------------------------
# EDIT ME
# ---------------------------------------------------------------------------------------------
# env name -> Fusion joint name.  Left = the leg on the CAD's -x side (Hip_pitch_left).
JOINT_MAP = {
    "L_hip_pitch_joint": "Revolute_11_Hip_spring_right",
    "L_hip_pitch_spring_joint": "Revolute_12_hip_pitch_bracket_left",
    "L_hip_roll_joint": "Revolute_14_hip_roll_brackett_left",
    "L_knee_pitch_joint": "Revolute_16_Knee_spring_right",
    "L_knee_pitch_spring_joint": "Revolute_17_knee_brackett_left",
    "L_ankle_pitch_joint": "Revolute_19_foot_left",
    "R_hip_pitch_joint": "Revolute_2_Hip_Spring_left",
    "R_hip_pitch_spring_joint": "Revolute_3_hip_pitch_bracket_right",
    "R_hip_roll_joint": "Revolute_6_Hip_roll_bracket_right",
    "R_knee_pitch_joint": "Revolute_7_Knee_spring_left",
    "R_knee_pitch_spring_joint": "Revolute_8_knee_brackett_right",
    "R_ankle_pitch_joint": "Revolute_10_Foot_right",
}
FEET = {"L": "foot_left", "R": "Foot_right"}
IMU_BODY = "IMU_1"
ROOT = "base_link"

# Joint ranges in degrees (in the sign convention above).  joint_limits.py against the real
# meshes, same leg and body only (leg-vs-leg contact is simulated, see LEG_COLLIDERS): no contact
# before hip pitch +-74, hip roll +-52, knee +-103, ankle +-117 deg.  So the limits below are
# choices, not collisions:
#   hip pitch, hip roll  +-45: the old Zeus hard stops (zeus.urdf)
#   knee  -100 (bent) .. +5 (straight): the CAD has no stop in either direction before 103 deg;
#         walking needs ~60-70 deg of bend.  ** The old Zeus URDF had +-45 on the knee -- if the
#         real knee stops at 45 deg, set (-45, 5) here, or the policy will plan bends it can't do. **
#   ankle +-25: as chosen for the 10-joint robot
# ** Ballpark until the real hard stops are known. **
RANGE_DEG = {
    "hip_pitch": (-45.0, 45.0),
    "hip_roll": (-45.0, 45.0),
    "knee_pitch": (-100.0, 5.0),
    "ankle_pitch": (-25.0, 25.0),
}
# Drive data per class, old Zeus (zeus_model.py): gear 47 / 26 / 15, peak torque = rotor peak x
# gear, armature = reflected rotor inertia, max speed = 6.4 rad/s at the 47:1 output.
DRIVES = {
    #               peak N m   speed rad/s   armature kg m^2   damping N m s/rad
    "hip_pitch":   (188.0,     6.40,         1.1045,           0.5),
    "knee_pitch":  (188.0,     6.40,         1.1045,           0.5),
    "hip_roll":    (43.68,     11.57,        0.1508,           0.5),
    "ankle_pitch": (25.20,     20.05,        0.0502,           0.2),
}
# Springs (old Zeus): 60 N m/deg, +-1.7 deg of travel to a hard stop, small damping.
SPRING_K = 60.0 * 180.0 / np.pi
SPRING_TRAVEL = np.radians(1.7)
SPRING_DAMPING = 2.0
SPRING_ARMATURE = 0.0002
SOLE_THICKNESS = 0.02   # m, height of the foot contact box
# Leg-vs-leg collision: the two ankle housings are only 10.6 mm apart with the legs straight, so
# a little inward hip roll makes them touch.  These parts get collision geoms (MuJoCo uses each
# mesh's convex hull) that collide ONLY with the other leg -- not the floor, not their own leg.
LEG_COLLIDERS = {"L": ["Ankel_left", "knee_brackett_left", "hip_roll_brackett_left", "knee_actuator_left"],
                 "R": ["Ankel_right", "knee_brackett_right", "Hip_roll_bracket_right", "knee_right"]}
LEG_BITS = {"L": (2, 4), "R": (4, 2)}   # (contype, conaffinity): left hits right only
TIMESTEP = 0.001
# ---------------------------------------------------------------------------------------------

# desired axis direction in the CAD frame at the zero pose (CAD +x = robot's right, +y = forward):
# pitch joints about CAD +x  -> + swings the leg forward, knee bends negative, ankle + = toes up
# roll joints about CAD -y on the left, +y on the right -> + moves the foot inward on both legs
WANT_AXIS = {"pitch": {"L": np.array([1.0, 0, 0]), "R": np.array([1.0, 0, 0])},
             "roll": {"L": np.array([0, -1.0, 0]), "R": np.array([0, 1.0, 0])}}


def kind_of(name):
    return name.split("_", 1)[1].removesuffix("_joint")


def fmt(v):
    return " ".join(f"{x:.7g}" for x in v)


def fvec(s, n=3):
    return np.array([float(x) for x in s.split()]) if s else (np.zeros(3) if n == 3 else np.array([1., 0, 0, 0]))


def prepare_urdf(src, meshdir, dst, split):
    """Rename joints, flip axes to the common sign convention, attach split meshes."""
    tree = ET.parse(src)
    root = tree.getroot()
    by_name = {j.get("name"): j for j in root.findall("joint")}
    links = {l.get("name"): l for l in root.findall("link")}
    # zero-pose world rotation of every link (needed to express axes in the CAD frame)
    parent_of = {j.find("child").get("link"): j for j in root.findall("joint")}

    def link_rot(link):
        R = np.eye(3)
        chain = []
        while link in parent_of:
            j = parent_of[link]
            chain.append(fvec(j.find("origin").get("rpy") if j.find("origin") is not None else "0 0 0"))
            link = j.find("parent").get("link")
        for rpy in reversed(chain):
            q = np.zeros(4)
            mujoco.mju_euler2Quat(q, rpy, "XYZ")
            m = np.zeros(9)
            mujoco.mju_quat2Mat(m, q)
            R = R @ m.reshape(3, 3)
        return R

    flipped = []
    for env_name, fus in JOINT_MAP.items():
        j = by_name.get(fus)
        if j is None:
            sys.exit(f"[convert] {fus} not in the URDF")
        j.set("name", env_name)
        k = kind_of(env_name)
        side = env_name[0]
        if "spring" in k:
            k = k.replace("_spring", "")
        typ = "roll" if "roll" in k else "pitch"
        ax_local = fvec(j.find("axis").get("xyz"))
        ax_cad = link_rot(j.find("parent").get("link")) @ ax_local
        if ax_cad @ WANT_AXIS[typ][side] < 0:
            j.find("axis").set("xyz", fmt(-ax_local))
            flipped.append((env_name, fus))
        lim = j.find("limit")
        if lim is not None:
            j.remove(lim)
    left = set(by_name) - set(JOINT_MAP.values())
    moving = [n for n in left if by_name[n].get("type") not in ("fixed",)]
    if moving:
        sys.exit(f"[convert] moving joints not in JOINT_MAP: {moving}")

    for tag in ("gazebo", "transmission", "mujoco"):
        for el in root.findall(tag):
            root.remove(el)
    missing = []
    for l in links.values():
        for c in l.findall("collision"):
            l.remove(c)
        for v in list(l.findall("visual")):
            mesh = v.find("geometry/mesh")
            base = os.path.basename(mesh.get("filename").split("://")[-1])
            mesh.set("filename", base)
            if base in split:
                l.remove(v)
                for i, part in enumerate(split[base]):
                    v2 = copy.deepcopy(v)
                    v2.set("name", f"{l.get('name')}_vis{i}")
                    v2.find("geometry/mesh").set("filename", part)
                    l.append(v2)
    for mesh in root.iter("mesh"):
        if not os.path.exists(os.path.join(meshdir, mesh.get("filename"))):
            missing.append(mesh.get("filename"))
    if missing:
        sys.exit(f"[convert] missing in {meshdir}: {missing}")
    mj = ET.SubElement(root, "mujoco")
    ET.SubElement(mj, "compiler", meshdir=os.path.abspath(meshdir), balanceinertia="true",
                  discardvisual="false", strippath="false", fusestatic="false")
    tree.write(dst)
    return flipped


def reframe_base(base, centre, Rnew):
    """Re-express everything attached to `base` in a frame with origin `centre` and axes Rnew
    (columns = new x, y, z in the old frame)."""
    Rt = Rnew.T
    qr = np.zeros(4)
    mujoco.mju_mat2Quat(qr, Rt.flatten())
    for el in base:
        if el.tag not in ("body", "geom", "site", "inertial", "camera", "light"):
            continue
        p = fvec(el.get("pos"))
        el.set("pos", fmt(Rt @ (p - centre)))
        if el.tag == "inertial" and el.get("fullinertia"):
            ixx, iyy, izz, ixy, ixz, iyz = fvec(el.get("fullinertia"), 6)
            I = np.array([[ixx, ixy, ixz], [ixy, iyy, iyz], [ixz, iyz, izz]])
            I2 = Rt @ I @ Rt.T
            el.set("fullinertia", fmt([I2[0, 0], I2[1, 1], I2[2, 2], I2[0, 1], I2[0, 2], I2[1, 2]]))
            continue
        for k in ("axisangle", "euler", "xyaxes", "zaxis"):
            if el.get(k):
                sys.exit(f"[convert] unexpected {k} on {el.tag}")
        q = fvec(el.get("quat"), 4)
        out = np.zeros(4)
        mujoco.mju_mulQuat(out, qr, q)
        el.set("quat", fmt(out))


def build(raw_xml, out, meshdir):
    tree = ET.parse(raw_xml)
    m = tree.getroot()
    m.set("model", "lower_4dec")
    comp = m.find("compiler")
    comp.set("meshdir", os.path.relpath(os.path.abspath(meshdir), os.path.dirname(os.path.abspath(out))))
    comp.set("angle", "radian")
    comp.set("autolimits", "true")
    for tag in ("option", "default"):
        for el in m.findall(tag):
            m.remove(el)
    m.insert(1, ET.Element("option", timestep=str(TIMESTEP), integrator="implicitfast"))
    d = ET.Element("default")
    ET.SubElement(d, "geom", contype="0", conaffinity="0", group="1", density="0")
    m.insert(2, d)

    world = m.find("worldbody")
    base = next(b for b in world.findall("body") if b.get("name") == ROOT)

    # find the hip centre (midpoint of the two hip-pitch axes) at the zero pose
    model = mujoco.MjModel.from_xml_path(raw_xml)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    jid = lambda n: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
    aL, aR = data.xanchor[jid("L_hip_pitch_joint")], data.xanchor[jid("R_hip_pitch_joint")]
    axL = data.xaxis[jid("L_hip_pitch_joint")]
    # project both anchors onto a common point on the hip axis line: the leg mid-planes
    fL = [b for b in range(model.nbody) if model.body(b).name == FEET["L"]][0]
    fR = [b for b in range(model.nbody) if model.body(b).name == FEET["R"]][0]
    mid_x = 0.5 * (data.xipos[fL][0] + data.xipos[fR][0])
    centre = np.array([mid_x, 0.5 * (aL[1] + aR[1]), 0.5 * (aL[2] + aR[2])])
    # new axes in the CAD frame: x forward = CAD +y, y left = CAD -x, z up
    Rnew = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])
    reframe_base(base, centre, Rnew)
    base.set("pos", "0 0 0")
    base.set("quat", "1 0 0 0")
    base.insert(0, ET.Element("freejoint", name="root"))

    world.insert(0, ET.Element("light", pos="0 0 3", dir="0 0 -1", directional="true"))
    world.insert(0, ET.Element("geom", name="floor", type="plane", size="0 0 0.05", contype="1",
                               conaffinity="1", group="0", rgba="0.75 0.75 0.75 1",
                               friction="1.0 0.005 0.0001"))
    for el in m.findall("actuator") + m.findall("sensor"):
        m.remove(el)
    act = ET.SubElement(m, "actuator")
    for j in world.iter("joint"):
        name = j.get("name")
        if name not in JOINT_MAP:
            continue
        k = kind_of(name)
        if k.endswith("_spring"):
            j.set("range", fmt([-SPRING_TRAVEL, SPRING_TRAVEL]))
            j.set("limited", "true")
            j.set("solreflimit", "0.004 1")
            j.set("stiffness", f"{SPRING_K:.4f}")
            j.set("springref", "0")
            j.set("damping", str(SPRING_DAMPING))
            j.set("armature", str(SPRING_ARMATURE))
            continue
        lo, hi = RANGE_DEG[k]
        peak, speed, arm, damp = DRIVES[k]
        j.set("range", fmt(np.radians([lo, hi])))
        j.set("limited", "true")
        j.set("armature", str(arm))
        j.set("damping", str(damp))
        j.set("frictionloss", "0.05")   # the env writes its own friction table over this
        j.set("actuatorfrcrange", fmt([-peak, peak]))
        ET.SubElement(act, "motor", name=name, joint=name, gear="1", ctrlrange=fmt([-peak, peak]))
    # IMU site on the IMU board
    imu = next((b for b in world.iter("body") if b.get("name") == IMU_BODY), base)
    ET.SubElement(imu, "site", name="imu", pos="0 0 0", size="0.01")
    sens = ET.SubElement(m, "sensor")
    ET.SubElement(sens, "gyro", name="imu_gyro", site="imu")
    ET.SubElement(sens, "accelerometer", name="imu_acc", site="imu")
    ET.SubElement(sens, "framequat", name="imu_quat", objtype="site", objname="imu")
    ET.SubElement(sens, "framelinvel", name="imu_linvel", objtype="site", objname="imu")
    ET.indent(tree)
    tree.write(out)
    return centre


def add_foot_boxes(out):
    tree = ET.parse(out)
    probe = out + ".probe.xml"
    tree.write(probe)
    model = mujoco.MjModel.from_xml_path(probe)
    os.remove(probe)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    boxes = {}
    for side, f in FEET.items():
        bid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f)
        pts = []
        for g in range(model.ngeom):
            if model.geom_bodyid[g] == bid and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH:
                mid = model.geom_dataid[g]
                v = model.mesh_vert[model.mesh_vertadr[mid]:model.mesh_vertadr[mid] + model.mesh_vertnum[mid]]
                w = data.geom_xpos[g] + v @ data.geom_xmat[g].reshape(3, 3).T
                pts.append((w - data.xpos[bid]) @ data.xmat[bid].reshape(3, 3))
        pts = np.vstack(pts)
        pts = pts[pts[:, 2] <= pts[:, 2].min() + SOLE_THICKNESS]
        lo, hi = pts.min(0), pts.max(0)
        boxes[side] = (f, (lo + hi) / 2, (hi - lo) / 2)
    tree = ET.parse(out)
    bodies = {b.get("name"): b for b in tree.getroot().iter("body")}
    for side, (f, c, h) in boxes.items():
        # names kept from the 10-joint robot so zeus_pure_env.py finds them
        ET.SubElement(bodies[f], "geom", name=f"{side}_foot_1_box", type="box", pos=fmt(c), size=fmt(h),
                      contype="1", conaffinity="1", group="0", condim="3",
                      friction="1.0 0.005 0.0001", rgba="0.2 0.6 0.9 0.4")
        ET.SubElement(bodies[f], "site", name=f"{side}_foot_1_sole", type="box",
                      pos=fmt(c - [0, 0, h[2] * 0.5]), size=fmt(h * [1.01, 1.01, 0.55]))
    # leg-vs-leg collision geoms (convex hulls of the visual meshes)
    for side, names in LEG_COLLIDERS.items():
        ct, ca = LEG_BITS[side]
        for bname in names:
            body = bodies[bname]
            for g in list(body.findall("geom")):
                if g.get("type") == "mesh":
                    c = ET.SubElement(body, "geom", type="mesh", mesh=g.get("mesh"), contype=str(ct),
                                      conaffinity=str(ca), group="3", condim="3", margin="0.002",
                                      rgba="1 0.3 0.3 0.25")
                    for k in ("pos", "quat"):
                        if g.get(k):
                            c.set(k, g.get(k))
    sens = tree.getroot().find("sensor")
    for side in FEET:
        ET.SubElement(sens, "touch", name=f"{side}_foot_1_touch", site=f"{side}_foot_1_sole")
    ET.indent(tree)
    tree.write(out)
    return boxes


def write_sim_xml(out, meshdir):
    """A light copy of the model for training: no visual meshes, and the leg-vs-leg colliders use
    convex-hull meshes (what MuJoCo collides with anyway) instead of the full CAD meshes.  The full
    model costs ~1 GB of RAM per worker process; this one a few MB.  Physics is identical
    (inertias come from the URDF, not the meshes)."""
    import trimesh
    sim = out.replace(".xml", "_sim.xml")
    tree = ET.parse(out)
    root = tree.getroot()
    asset = root.find("asset")
    meshes = {mm.get("name"): mm for mm in asset.findall("mesh")}
    hull_dir = os.path.join(meshdir, "hulls")
    os.makedirs(hull_dir, exist_ok=True)
    used = set()
    for body in root.iter("body"):
        for g in list(body.findall("geom")):
            if g.get("type") != "mesh":
                continue
            if g.get("group") == "3":                     # leg-vs-leg collider -> hull
                name = g.get("mesh")
                src = meshes[name]
                hull_name = name + "_hull"
                if hull_name not in used:
                    v = trimesh.load(os.path.join(meshdir, src.get("file")), force="mesh").convex_hull
                    v.export(os.path.join(hull_dir, hull_name + ".stl"))
                    ET.SubElement(asset, "mesh", name=hull_name, file=f"hulls/{hull_name}.stl",
                                  scale=src.get("scale", "1 1 1"))
                    used.add(hull_name)
                g.set("mesh", hull_name)
            else:                                          # visual only
                body.remove(g)
    for name, mm in meshes.items():
        asset.remove(mm)
    tree.write(sim)
    return sim


def set_start_height(out, clearance=0.002):
    model = mujoco.MjModel.from_xml_path(out)
    data = mujoco.MjData(model)
    mujoco.mj_forward(model, data)
    low = min(data.geom_xpos[g][2] - np.abs(data.geom_xmat[g].reshape(3, 3)[2]) @ model.geom_size[g]
              for g in range(model.ngeom) if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX)
    tree = ET.parse(out)
    base = next(b for b in tree.getroot().find("worldbody").findall("body") if b.get("name") == ROOT)
    base.set("pos", fmt([0, 0, clearance - low]))
    tree.write(out)
    return -low


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("urdf")
    ap.add_argument("--meshdir", default=None, help="default: <urdf dir>/meshes")
    ap.add_argument("--split", default=None, help="split_meshes.json (default: <meshdir>/split_meshes.json)")
    ap.add_argument("--out", default="env/biped.xml")
    a = ap.parse_args()
    meshdir = a.meshdir or os.path.join(os.path.dirname(os.path.abspath(a.urdf)), "meshes")
    split_file = a.split or os.path.join(meshdir, "split_meshes.json")
    split = json.load(open(split_file)) if os.path.exists(split_file) else {}
    os.makedirs(os.path.dirname(os.path.abspath(a.out)) or ".", exist_ok=True)
    tmp_urdf, tmp_xml = a.out + ".clean.urdf", a.out + ".raw.xml"
    flipped = prepare_urdf(a.urdf, meshdir, tmp_urdf, split)
    mujoco.mj_saveLastXML(tmp_xml, mujoco.MjModel.from_xml_path(tmp_urdf))
    centre = build(tmp_xml, a.out, meshdir)
    os.remove(tmp_urdf)
    os.remove(tmp_xml)
    boxes = add_foot_boxes(a.out)
    z0 = set_start_height(a.out)
    sim = write_sim_xml(a.out, meshdir)

    model = mujoco.MjModel.from_xml_path(a.out)
    print(f"[convert] wrote {a.out} (full, for videos) and {sim} (light, for training)")
    print(f"  mass {model.body_subtreemass[1]:.3f} kg | nq {model.nq} nv {model.nv} nu {model.nu}")
    print(f"  hip centre in the CAD frame {fmt(centre)}; standing height (hip centre above the soles) {z0:.4f} m")
    print(f"  actuators: {[model.actuator(i).name for i in range(model.nu)]}")
    for side, (f, c, h) in boxes.items():
        print(f"  {side} sole box on {f}: centre {fmt(c)}  size {fmt(2 * h)} m")
    print("  axes flipped to the common sign convention (apply the same flip on hardware):")
    for env_name, fus in flipped:
        print(f"    {env_name:28s} (CAD {fus})")


if __name__ == "__main__":
    main()
