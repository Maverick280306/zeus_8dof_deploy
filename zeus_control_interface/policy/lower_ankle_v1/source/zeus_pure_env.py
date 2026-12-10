"""
zeus_pure_env.py -- pure-RL walking environment for the Lower_4Dec biped (8 actuated joints).

ADAPTED 6 Dec 2026 from the 10-joint robot's env (knee + natural-gait version) for Lower_4Dec:
8 motors (no ankle roll), old-Zeus drive data (same part family), 0.72 m hip height.  Robot-
specific constants: JOINT_NAMES, SPRING_K_RANGE, EFFORT_PEAK / VEL_PEAK / TORQUE_CAP, FRICTION,
KP / KD, STAND_QPOS / Z_TARGET.  Joint signs (same on both legs, see convert_lower.py): hip pitch
+ = leg forward, knee - = bent, ankle + = toes up, hip roll + = foot inward.  The notes below were
written for the 10-joint robot; where they quote its numbers, the constants here win.

SMOOTH-GAIT UPDATE (6 Dec 2026, after lower_v1): lower_v1 walked (6.3 m in 20 s) but its commands
chattered -- hip/knee actions reversed 30-43 times a second and the commanded hip-pitch torque
swung by ~90 % of its limit every 20 ms (hidden in the joint angles by the 1.1 kg m^2 rotor
inertia, but on hardware it is 20 Hz torque vibration) -- and it walked with the feet 0.30 m
apart (0.20 m with the legs straight under the hips).  Changes:
  * ACTION FILTER: the PD target now comes from a low-pass filtered action,
    a_f = ACTION_ALPHA * a_f(prev) + (1 - ACTION_ALPHA) * a.  The observation's "previous action"
    slot holds a_f.  ** The robot's controller must run the same filter at 50 Hz and feed a_f to
    action_to_target(). **
  * action-rate penalty is now linear in the squared change of a_f (the old 1 - exp() form had
    saturated at ~0.9, so chattering more or less cost the same);
  * new torque-rate penalty on the change of the commanded torque between control steps;
  * new step-width reward: lateral distance between the soles near STEP_WIDTH.
  alive raised so it still exceeds every penalty combined.

SYMMETRY + TORQUE-HEADROOM UPDATE (7 Dec 2026, after lower_smooth_v1): the right knee hit its
61 N m limit 4 % of the time (left 0 %), the ankles 2 %, and the legs held small steady left/right
offsets.  The model is symmetric (leg masses equal, CoM within 0.5 mm), so the bias is learned:
  * random gait-clock start per episode (randomize=True), so either leg can step first -- every
    episode used to start the same way, so the policy learned one fixed, lopsided sequence;
  * new mirror-offset penalty: ~1 s running mean of each joint, left vs right (catches steady
    biases the instant half-cycle mirror term barely sees);
  * new torque-headroom penalty: grows from 0 at SAT_START x limit to 1 at the limit, per joint
    and substep, so the policy keeps torque below the limits instead of riding them.
  alive raised again so it still exceeds every penalty combined (1.75 max).
  MIRROR UPDATE (7 Dec 2026, after lower_sym_v1): the offset penalty only evened out the slow
  means (already within 1-2 deg) while the peaks got more lopsided.  It is switched off (weight 0);
  symmetry now comes from a mirror loss in train.py that trains the policy to give the mirrored
  action for the mirrored observation (mirror_spec() below).  Random clock start kept.
  ANKLE-TORQUE UPDATE (7 Dec 2026, after lower_mirror_v1): both ankles sat at their 20.2 N m limit
  4 % of the time (knees peaked at 93 %).  The torque-headroom penalty now starts at 60 % of the
  limit on the ankles (80 % elsewhere) and weighs 0.8 (was 0.3), and a new ankle-effort penalty
  (weight 0.6) charges the ankles' mean (tau / limit)^2 directly.  alive raised to keep exceeding all penalties.

Model: the "zeus" biped.xml next to this file (meshes in ./meshes), sole boxes L_foot_1_box /
R_foot_1_box, floor geom "floor".  Forward is +x of the root body.  Joint ranges are READ FROM THE
XML.  Where the notes below mention torso -x, left_sole_box or RANGE_DEG, this paragraph applies.
10 actuated joints (hip pitch / hip roll / knee pitch / ankle pitch / ankle roll, per side).  The
four series springs (*_hip_pitch_spring_joint, *_knee_pitch_spring_joint) are passive and not part
of obs or action; with randomize=True each reset draws a new stiffness per spring from
SPRING_K_RANGE (60-70 N m/deg, as the URDF asks).

LIMITS -- all of them come from biped.urdf plus the table values below, and are WRITTEN INTO THE
MuJOCO MODEL when the env is built, so a stale value in biped.xml cannot change them (the env warns
if it finds one):
  * torque:    CAPACITY (80 %) of the URDF effort limit -- 112 N m hip/knee pitch (no 61 N m
               gearbox cap any more), 26.4 N m hip roll, 17.6 N m ankle.  Applies to the commanded
               torque, before the gearbox efficiency.
  * speed:     CAPACITY (80 %) of the URDF velocity limit -- 6.37 rad/s hip/knee pitch, 12.9 hip
               roll, 21.8 ankle.  Enforced inside the 1 kHz PD loop (see step()): torque that would
               speed a joint up ramps to zero at the limit, braking torque is never limited, and
               as a hard backstop the joint speed is clamped to the limit after every substep
               (gravity and the series spring are not limited by the motor, so torque alone
               let the hips reach 1.4-1.5x).
  * friction:  FRICTION table (N m of dry friction per joint).
  * range:     RANGE_DEG, degrees either side of standing.  It limits the PD target, and (with
               ENFORCE_JOINT_RANGE) the physical joint too, RANGE_MARGIN wider.
  The other 20 % of torque and speed is the fallback for hardware.

GAIT / REWARD: the original reward made falling the best strategy on this robot, so
every term is bounded, torque is measured as a fraction of each motor's limit (averaged over the
20 physics substeps), forward speed is taken along the robot's heading, and a fall costs
FALL_PENALTY.  The 1 s phase clock in the observation drives a left/right contact schedule and a
swing-foot clearance reward, and a sliding foot is penalised.  Forward progress is a linear,
saturating term plus a Gaussian on a smoothed (EMA) forward speed, gated on an upright, correctly
timed gait, so marching in place no longer pays almost as well as walking.  Anti-limp terms: a
half-cycle mirror term (left leg now ~ right leg half a period ago), a left/right effort balance
penalty and a torso angular-rate penalty.  Assumes a flat floor at z = 0 and
box-shaped soles.  Z_TARGET / FALL_Z: qpos[2] is the torso origin, 0.4530 m above the soles
in the bent-knee STAND_QPOS (0.4653 in the straight zero pose, checked against biped.urdf).  Forward is the torso's -x.

Observation (38, for 8 joints): projected gravity (3), base angular velocity (3), joint pos (8), joint vel
(8), previous action (8), commanded velocity (1), phase sin/cos (2), foot contacts (2), base
height (1), base xy velocity (2).  Action (8,) in [-1, 1] -> joint position targets through
action_to_target(); a PD loop converts targets to torque on every physics substep.  Anything that
runs the policy outside the sim (sim-to-real, exports) must use the same action_to_target().
"""
from __future__ import annotations

import os
import warnings
import xml.etree.ElementTree as ET
from collections import deque

import gymnasium as gym
import mujoco
import numpy as np
from gymnasium import spaces

HERE = os.path.dirname(os.path.abspath(__file__))
# biped_sim.xml: the light copy for training (no visual meshes, ~10x less RAM per worker);
# biped.xml: the full model, same physics, for videos (pass model_xml=...).
MODEL_XML = os.path.join(HERE, "biped_sim.xml")
FULL_XML = os.path.join(HERE, "biped.xml")

JOINT_NAMES = [
    "L_hip_pitch_joint", "L_hip_roll_joint", "L_knee_pitch_joint", "L_ankle_pitch_joint",
    "R_hip_pitch_joint", "R_hip_roll_joint", "R_knee_pitch_joint", "R_ankle_pitch_joint",
]
SPRING_NAMES = ["L_hip_pitch_spring_joint", "L_knee_pitch_spring_joint",
                "R_hip_pitch_spring_joint", "R_knee_pitch_spring_joint"]
NJ = len(JOINT_NAMES)
_KIND = [n.split("_", 1)[1][: -len("_joint")] for n in JOINT_NAMES]  # hip_pitch, hip_roll, ...
# series-spring stiffness, N m/rad: 60 N m/deg nominal (old Zeus, unmeasured), randomised 55-65
SPRING_K_RANGE = (55.0 * 180 / np.pi, 65.0 * 180 / np.pi)

# ---- joint limits ------------------------------------------------------------------------
CAPACITY = 0.8   # train at 80 % of the URDF torque and speed limits; 20 % is the hardware fallback

# Drive peaks, old Zeus geared build (zeus_model.py): rotor peak x gear 47 / 26 / 15, and max
# output speed 6.4 rad/s at 47:1.  ** Lower_4Dec's own export has placeholders (100 N m, 20 rad/s
# on every joint); these assume it uses the old Zeus drives. **
EFFORT_PEAK = {"hip_pitch": 188.0, "hip_roll": 43.68, "knee_pitch": 188.0, "ankle_pitch": 25.2}   # N m
VEL_PEAK = {"hip_pitch": 6.40, "hip_roll": 11.57, "knee_pitch": 6.40, "ankle_pitch": 20.05}        # rad/s
# Gearbox output rating, N m (Zeus_policy_retraining, 3 Dec 2026: 61 N m on hip and knee pitch --
# also the drive's nominal 1.30 N m x 47).  The torque limit is min(CAPACITY x peak, cap).
TORQUE_CAP = {"hip_pitch": 61.0, "knee_pitch": 61.0}
TORQUE_LIMIT = np.array([min(CAPACITY * EFFORT_PEAK[k], TORQUE_CAP.get(k, np.inf)) for k in _KIND])  # 61 / 34.9 / 61 / 20.2
VEL_LIMIT = CAPACITY * np.array([VEL_PEAK[k] for k in _KIND])         # 5.12 / 9.26 / 5.12 / 16.0
VEL_SOFT = 0.1   # accelerating torque ramps from full to zero over the last 10 % below VEL_LIMIT

# dry friction per joint, N m (replaces the 0.05 N m in the XML)
FRICTION = {"hip_pitch": 12.0, "knee_pitch": 12.0, "hip_roll": 1.0, "ankle_pitch": 0.5}
FRICTION_NM = np.array([FRICTION[k] for k in _KIND])

# Joint ranges (rad, relative to standing) come from the XML, so the action mapping and the physical
# limits cannot drift apart.  Positive pitch swings the leg forward; knee flexion is negative.
_XML_JOINTS = {j.get("name"): j for j in ET.parse(MODEL_XML).iter("joint")}
Q_LO, Q_HI = np.array([_XML_JOINTS[n].get("range").split() for n in JOINT_NAMES], dtype=float).T

# Gearbox losses (Zeus_policy_retraining, 3 Dec 2026: hips stalled 7-10 deg short of every peak
# on the first walk).  Both are drawn per joint, per episode, when randomize=True:
#  * efficiency: output torque = efficiency x commanded torque (set as the actuator gear, so
#    it costs nothing per substep).  Hip/knee pitch: estimated 0.3 (left) to 0.5-0.6 (right)
#    from the walks; that estimate may already include friction, so the range reaches 1.0.
#  * friction: the FRICTION table above x a scale.
# randomize=False uses the nominal values.  Replace both with bench measurements when they exist.
# Measured only on hip and knee pitch (the 140 N m actuators); the roll and ankle drives are
# different, faster units, so they get a milder, unmeasured range.
_HK = np.array([k in ("hip_pitch", "knee_pitch") for k in _KIND])
EFF_LO = np.where(_HK, 0.3, 0.7)
EFF_HI = np.ones(NJ)
EFF_NOMINAL = np.where(_HK, 0.65, 0.85)
FRICTION_SCALE = (0.5, 1.25)

CTRL_DT = 0.02      # policy at 50 Hz
PHYSICS_DT = 0.001  # physics at 1 kHz: 20 substeps per control step
# placeholders -- keep in step with the JOINTS table in convert_biped.py.  Ankles raised from 30/1
# to 100/3: at 30 the two ankles (x 0.85 efficiency) were barely stiffer than gravity's pull on a
# 13 kg body 0.31 m above them, so zero action leaned 17 deg in 3 s (sanity_check.py).
# Hip/knee pitch raised from 60/2 to 150/4 (knee fix, 5 Dec 2026): with 12 N m friction and ~0.65
# efficiency, KP = 60 left a dead band of 12 / (0.65 x 60) = 0.31 rad (18 deg) -- a 30 deg knee command
# stopped at ~20 deg, so bending the knee barely worked and the policy learned to keep it straight.
# At 150 the dead band is ~7 deg.  These are sim placeholders: the real drives must run the same gains.
# Lower_4Dec: the old Zeus env's gains (zeus_env.py: 150/12 SEA, 60/4 roll, ankle raised from 30/1.2,
# see the ankle note above).  KD is high on hip/knee because the reflected rotor inertia (armature)
# is 1.1 kg m^2 there.
_KP_BY = {"hip_pitch": 150.0, "hip_roll": 60.0, "knee_pitch": 150.0, "ankle_pitch": 60.0}
_KD_BY = {"hip_pitch": 12.0, "hip_roll": 4.0, "knee_pitch": 12.0, "ankle_pitch": 2.0}
KP = np.array([_KP_BY[k] for k in _KIND], dtype=np.float64)
KD = np.array([_KD_BY[k] for k in _KIND], dtype=np.float64)

# Standing pose with soft knees (knee fix): hip +0.2, knee -0.4 (23 deg), ankle +0.2 rad.  hip + knee +
# ankle = 0 keeps the sole flat, and the foot stays under the hip (checked in the model).  In the old
# zero pose the knee sat 5 deg from its hyperextension stop, so locking it straight against the stop
# carried the weight for free -- the policy did exactly that.
_STAND_BY = {"hip_pitch": 0.2, "hip_roll": 0.0, "knee_pitch": -0.4, "ankle_pitch": 0.2}
STAND_QPOS = np.array([_STAND_BY[k] for k in _KIND])
Z_TARGET = 0.7188           # base origin (hip centre) above the soles in STAND_QPOS (0.7327 with straight legs)
# the PD target for the knee never goes straighter than this, so the policy cannot park the knee on the
# hyperextension stop (the physical joint range is unchanged)
KNEE_TARGET_MAX = -0.05
_KNEE = np.array([k == "knee_pitch" for k in _KIND])
T_HI = np.where(_KNEE, KNEE_TARGET_MAX, Q_HI)
FALL_Z = 0.68 * Z_TARGET     # same ratio as the original robot (0.45 / 0.6643)
FALL_UP = 0.6                # dot(body z-axis, world z-axis) below this = fallen


def action_to_target(action):
    """Action in [-1, 1] -> joint position target (rad).  0 is STAND_QPOS; +1 / -1 reach the highest /
    lowest allowed target (the XML range, knee capped at KNEE_TARGET_MAX), so the two sides of a joint
    can have different reach (the knee)."""
    a = np.clip(action, -1.0, 1.0)
    return STAND_QPOS + np.where(a >= 0.0, a * (T_HI - STAND_QPOS), a * (STAND_QPOS - Q_LO))


# Reward = sum of bounded terms, W[k] * r_k, each r_k in [0, 1], minus penalties; see step().
# Per step, approximately (smooth-gait update): perfect walk up to +5.35, standing still ~ +3.1.
# Forward terms (prog, vel) are multiplied by a gait gate (upright x contact-match), so lunging,
# dragging a foot or hopping earns less.  alive exceeds the penalties combined (2.70 max with the
# ankle-torque penalties; 1.75 with the symmetry/headroom penalties; 1.30 / 0.90 / 0.55 before), so the
# per-step reward stays positive and falling does not pay.
W = dict(
    prog=1.0,     # clip(v_ema / v_cmd, 0, 1): linear progress, gradient from standstill, no bonus above v_cmd
    vel=0.5,      # exp(-((v_ema - v_cmd) / VEL_TOL)^2): precise speed tracking on the smoothed speed
    lat=0.2,      # exp(-(v_lat / 0.15)^2): no sideways drift
    upright=0.3,  # exp(-(tilt_deg / 10)^2)
    height=0.2,   # exp(-((z - Z_TARGET) / 0.05)^2): torso origin; walking bends the knees a little
    alive=2.75,   # per step not fallen (2.75 since the ankle-torque update, 1.8 since the symmetry update, 1.35 since the smooth-gait update; raised with the natural-gait penalties so alive still exceeds all penalties)
    contact=0.5,  # all-or-nothing: both feet match the gait clock
    clear=0.4,    # height of the scheduled swing foot: peaks at SWING_HEIGHT, back to 0 at 2x; 0 if it touches
    sym=0.3,      # exp(-(rms_err / SYM_TOL)^2): left leg ~ right leg half a period ago (and vice versa)
    slip=0.25,    # penalty: horizontal speed of feet in contact, in [0, 1]
    torque=0.1,   # penalty: mean over joints and substeps of (tau / tau_limit)^2, in [0, 1]
    bal=0.1,      # penalty: left/right imbalance of smoothed leg effort, in [0, 1]
    ang=0.1,      # penalty: torso angular rate (roll/pitch/yaw), in [0, 1]
    knee=0.4,     # swing leg: knee flexion peaking at KNEE_SWING; stance leg: knee not locked straight
    # natural-gait terms (6 Dec 2026, after biped_knee_v1 walked with jittery bang-bang actions,
    # 75-90 deg high-stepping knees, +-20 deg hip-roll waddle, toe-first touchdowns, L/R asymmetry)
    rate=0.25,    # penalty: change of the filtered action per step, min(1, mean(da_f^2) / RATE_SCALE)
    dtau=0.2,     # penalty: change of the commanded torque per step, min(1, mean((dtau/limit)^2) / DTAU_SCALE)
    width=0.2,    # exp(-((w - STEP_WIDTH) / WIDTH_TOL)^2): lateral distance between the soles
    sat=0.8,      # penalty: torque above SAT_START x limit, mean over joints/substeps of ((|t|/lim - S)/(1 - S))^2
    ankle=0.6,    # penalty: mean over the ankles and substeps of (tau / limit)^2, in [0, 1]
    offset=0.0,   # (off since the mirror loss in train.py) penalty: 1 - exp(-(rms of (mean left joint - mean right joint) / OFFSET_TOL)^2)
    footflat=0.1, # penalty: tilt of soles that are on the floor, in [0, 1]
    roll=0.1,     # penalty: hip roll away from standing, in [0, 1]
)
GAIT_PERIOD = 1.0     # s; the clock in the observation
STANCE_FRAC = 0.6     # share of the cycle each foot is on the ground (right is half a cycle late)
SWING_HEIGHT = 0.05   # m, sole clearance that earns the full clearance reward
KNEE_SWING = 0.87     # rad (50 deg) swing-knee flexion that earns the full reward; it falls back to 0 at
                      # KNEE_SWING_MAX, so bending further no longer pays (v1 averaged 73 deg, peaking at 89)
KNEE_SWING_MAX = 1.57 # rad (90 deg)
RATE_SCALE = 0.1      # mean squared change of the filtered action that costs the full rate penalty
DTAU_SCALE = 0.5      # mean squared (torque change / torque limit) that costs the full torque-rate penalty
                      # (lower_v1: 0.45 -- hip pitch 0.85 -- i.e. most of the limit every 20 ms)
ACTION_ALPHA = 0.5    # action low-pass filter: a_f = ALPHA a_f(prev) + (1 - ALPHA) a  (~20 ms time constant)
STEP_WIDTH = 0.22     # m, target lateral distance between the sole centres (0.204 with straight legs;
                      # slightly wider keeps the 10.6 mm ankle-housing gap from closing).  lower_v1: 0.30
WIDTH_TOL = 0.06      # m
SAT_START_BY = {"hip_pitch": 0.8, "hip_roll": 0.8, "knee_pitch": 0.8, "ankle_pitch": 0.6}
SAT_START = np.array([SAT_START_BY[k] for k in _KIND])   # fraction of each limit where the headroom penalty starts
OFFSET_EMA = 0.02     # smoothing of each joint's angle for the mirror-offset term (~1 s at 50 Hz)
OFFSET_TOL = 0.05     # rad (2.9 deg) rms left/right offset at which that penalty reaches 1 - 1/e
FOOT_TILT_TOL = 10.0  # deg; a sole on the floor tilted this much costs 1 - 1/e of the foot-flat penalty
ROLL_TOL = 0.15       # rad (8.6 deg) of hip roll at which the roll penalty reaches 1 - 1/e
KNEE_LOCK = 0.15      # rad; a stance knee straighter than this is treated as locked
SLIP_TOL = 0.2        # m/s
VEL_TOL = 0.15        # m/s; at v_cmd = 0.3 standing still earns exp(-4) = 0.02 of W["vel"]
FALL_PENALTY = 4.0    # one-off, on termination (not on the 20 s time limit); raised with the forward weight
VEL_EMA = 0.08        # smoothing of forward speed per control step (~0.25 s time constant at 50 Hz)
EFF_EMA = 0.04        # smoothing of per-leg effort for the balance penalty (~1 s, about a gait period)
SYM_TOL = 0.15        # rad rms error at which the mirror reward has fallen to exp(-1)
SYM_HALF = int(round(GAIT_PERIOD / 2.0 / CTRL_DT))   # control steps in half a gait period (25)
# Mirror sign per joint for the half-cycle symmetry term: pitch joints are +1 (positive swings the
# leg forward on both sides).  Roll joints are 0 = left out, because their sign depends on the URDF
# axes: set to -1 (mirrored axes) or +1 (same axes) once checked, e.g. by commanding the same
# action on both hip rolls and seeing whether the feet move the same way or apart.
# Roll signs checked 6 Dec 2026: +0.2 rad on both hip rolls (and on both ankle rolls) moves the feet
# mirror-symmetrically (left -y, right +y), so a mirrored gait has equal values: sign +1 for every joint.
SYM_SIGN = np.ones(NJ)
ANG_TOL = np.array([1.0, 1.0, 0.5])   # rad/s: roll, pitch, yaw rate scale for the angular-rate penalty
OBS_DIM = 3 + 3 + NJ + NJ + NJ + 1 + 2 + 2 + 1 + 2


def mirror_spec():
    """Left/right mirror of the observation and action, for the symmetry loss in train.py.
    mirrored[i] = sign[i] * x[perm[i]].  Mirroring = reflect across the robot's sagittal plane
    (y -> -y) and swap the legs.  Joint signs are the same on both legs (see convert_lower.py),
    so joints just swap.  Swapping the legs equals shifting the gait clock by half a period, so
    sin/cos of the phase flip sign.  Keep in step with _obs()."""
    H = NJ // 2
    swap = [(k + H) % NJ for k in range(NJ)]
    perm, sign = [], []
    perm += [0, 1, 2]; sign += [1, -1, 1]                 # projected gravity (body): gy flips
    perm += [3, 4, 5]; sign += [-1, 1, -1]                # body angular velocity: roll, yaw rates flip
    for base in (6, 6 + NJ, 6 + 2 * NJ):                  # joint pos, joint vel, previous action
        perm += [base + k for k in swap]; sign += [1] * NJ
    j = 6 + 3 * NJ
    perm += [j, j + 1, j + 2, j + 4, j + 3, j + 5, j + 6, j + 7]
    sign += [1, -1, -1, 1, 1, 1, 1, -1]                   # v_cmd, sin, cos, contacts swap, z, vx, vy flips
    assert len(perm) == OBS_DIM
    return np.array(perm), np.array(sign, dtype=np.float64), np.array(swap), np.ones(NJ)


class ZeusPureEnv(gym.Env):
    metadata = {"render_modes": []}

    def __init__(self, v_cmd: float = 0.3, randomize: bool = False, model_xml: str | None = None,
                 v_cmd_range: tuple[float, float] | None = None):
        super().__init__()
        self.model = mujoco.MjModel.from_xml_path(model_xml or MODEL_XML)
        self.data = mujoco.MjData(self.model)
        self.model.opt.timestep = PHYSICS_DT
        self.substeps = int(round(CTRL_DT / PHYSICS_DT))

        m = self.model
        self.jids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in JOINT_NAMES])
        self.aids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, n) for n in JOINT_NAMES])
        self.spring_ids = np.array([mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, n) for n in SPRING_NAMES])
        self.sole_l = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "L_foot_1_box")
        self.sole_r = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "R_foot_1_box")
        self.floor = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        missing = [n for n, i in zip(JOINT_NAMES, self.jids) if i < 0] + \
                  [n for n, i in zip(SPRING_NAMES, self.spring_ids) if i < 0] + \
                  [n for n, i in zip(JOINT_NAMES, self.aids) if i < 0] + \
                  [n for n, i in (("L_foot_1_box", self.sole_l), ("R_foot_1_box", self.sole_r),
                                    ("floor", self.floor)) if i < 0]
        if missing:
            raise ValueError(f"{model_xml or MODEL_XML} has no joint/actuator/geom named {missing}")
        self.qpos_adr = m.jnt_qposadr[self.jids]
        self.qvel_adr = m.jnt_dofadr[self.jids]
        self.dof_ids = m.jnt_dofadr[self.jids]
        self.spring_k0 = m.jnt_stiffness[self.spring_ids].copy()

        # ---- limits from the URDF / tables above, written into the model ------------------
        # torque: ctrlrange is the limit on the command, before the efficiency (gear) multiplies it
        self.ctrl_range = np.stack([-TORQUE_LIMIT, TORQUE_LIMIT], axis=1)
        xml_ctrl = m.actuator_ctrlrange[self.aids]
        if not (m.actuator_ctrllimited[self.aids].all() and np.allclose(xml_ctrl, self.ctrl_range, atol=1e-6)):
            warnings.warn("biped.xml torque ctrlrange differs from CAPACITY x URDF effort "
                          f"({np.abs(xml_ctrl).max(axis=1).round(2).tolist()}); the env's values are used")
        m.actuator_ctrllimited[self.aids] = 1
        m.actuator_ctrlrange[self.aids] = self.ctrl_range
        # friction
        xml_fric = m.dof_frictionloss[self.dof_ids]
        if not np.allclose(xml_fric, FRICTION_NM):
            warnings.warn(f"biped.xml frictionloss {xml_fric.round(3).tolist()} replaced by the FRICTION table")
        m.dof_frictionloss[self.dof_ids] = FRICTION_NM
        self.friction0 = m.dof_frictionloss[self.dof_ids].copy()
        self.v_cmd = v_cmd
        self.v_cmd_range = v_cmd_range   # None: fixed v_cmd; (lo, hi): drawn per episode in reset()
        self.randomize = randomize
        self.v_ema = 0.0
        self.eff_l = self.eff_r = 0.0
        self.q_hist = deque(maxlen=SYM_HALF)
        self._contact_frac = 0.0
        self._stance_sched = [True, True]
        self._knee_idx = [JOINT_NAMES.index("L_knee_pitch_joint"), JOINT_NAMES.index("R_knee_pitch_joint")]
        self._ankle_idx = np.array([i for i, k in enumerate(_KIND) if k == "ankle_pitch"])
        self._roll_idx = np.array([JOINT_NAMES.index("L_hip_roll_joint"), JOINT_NAMES.index("R_hip_roll_joint")])
        self._foot_h = [0.0, 0.0]
        self._foot_touch = [False, False]
        self._swing_peak = [0.0, 0.0]
        self._last_peak = [0.0, 0.0]
        self.prev_action = np.zeros(NJ)
        self.t = 0.0
        self.ep_steps = 0
        self.max_ep_steps = 1000  # 20 s at 50 Hz

        self.observation_space = spaces.Box(-np.inf, np.inf, (OBS_DIM,), dtype=np.float32)
        self.action_space = spaces.Box(-1.0, 1.0, (NJ,), dtype=np.float32)

        # scratch buffers: numpy calls on 10-element arrays cost more in call overhead than in
        # arithmetic, so the 1 kHz loop allocates nothing
        self._q = np.empty(NJ)
        self._dq = np.empty(NJ)
        self._kd_dq = np.empty(NJ)
        self._tau = np.empty(NJ)
        self._tau2 = np.empty(NJ)      # running sum of (tau / limit)^2 over the substeps
        self._tsum = np.empty(NJ)      # running sum of tau over the substeps (torque-rate penalty)
        self._sat = np.empty(NJ)       # running sum of the torque-headroom penalty over the substeps
        self._sbuf = np.empty(NJ)
        self._q_mean = None            # ~1 s running mean of the joint angles (mirror-offset term)
        self._tau_prev = None          # mean commanded torque of the previous control step
        self._tmp = np.empty(NJ)
        self._hp = np.empty(NJ)        # torque headroom when moving in +, - direction (velocity limit)
        self._hn = np.empty(NJ)
        self._inv_lim = 1.0 / TORQUE_LIMIT
        self._inv_wr = 1.0 / (VEL_LIMIT * VEL_SOFT)
        self._neg_w = -VEL_LIMIT
        self._mat = np.zeros(9)
        self._obs_buf = np.empty(OBS_DIM, dtype=np.float32)
        self._ctrl_is_slice = bool((self.aids == np.arange(m.nu)).all())
        self._lo_t = self.ctrl_range[:, 0].copy()
        self._hi_t = self.ctrl_range[:, 1].copy()

    # ---- helpers -------------------------------------------------------
    def _speed_clamp(self, dq, dq_lim):
        over = dq != dq_lim
        dofs = self.qvel_adr[over]
        e = np.zeros((len(dofs), self.model.nv))
        e[np.arange(len(dofs)), dofs] = 1.0
        x = np.empty_like(e)
        mujoco.mj_solveM(self.model, self.data, x, e)        # rows: M^-1 columns for those joints
        lam = np.linalg.solve(x[:, dofs], dq_lim[over] - dq[over])
        self.data.qvel[:] += lam @ x

    def _projected_gravity(self):
        mujoco.mju_quat2Mat(self._mat, self.data.qpos[3:7])
        return self._mat.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])

    def _contacts(self):
        n = self.data.ncon
        if n == 0:
            return 0.0, 0.0
        sl, sr = self.sole_l, self.sole_r
        left = right = False
        for g1, g2 in self.data.contact.geom[:n].tolist():
            if self.floor not in (g1, g2):
                continue  # the soles can also touch each other
            if sl in (g1, g2):
                left = True
            if sr in (g1, g2):
                right = True
        return float(left), float(right)

    def _sole_height(self, gid):
        """Height of the lowest point of a box sole above the floor (z = 0)."""
        up_row = self.data.geom_xmat[gid][6:9]
        return self.data.geom_xpos[gid][2] - np.abs(up_row) @ self.model.geom_size[gid]

    def _sole_speed(self, gid):
        """Horizontal speed of the sole centre, world frame."""
        vel = np.zeros(6)  # angular (3), linear (3)
        mujoco.mj_objectVelocity(self.model, self.data, mujoco.mjtObj.mjOBJ_GEOM, gid, vel, 0)
        return np.hypot(vel[3], vel[4])

    def _gait_terms(self):
        """(contact match, swing clearance, foot drag), each in [0, 1]."""
        phase = (self.t % GAIT_PERIOD) / GAIT_PERIOD
        clear = drag = 0.0
        correct = []
        for i, (gid, offset, touching) in enumerate(zip((self.sole_l, self.sole_r), (0.0, 0.5), self._contacts())):
            stance = (phase + offset) % 1.0 < STANCE_FRAC
            correct.append(stance == bool(touching))
            h = self._sole_height(gid)
            self._foot_h[i] = h
            self._foot_touch[i] = bool(touching)
            if not stance and not touching:
                # peaks at SWING_HEIGHT and falls back to 0 at twice that: no reward for high-stepping
                clear += float(np.clip(min(h / SWING_HEIGHT, 2.0 - h / SWING_HEIGHT), 0.0, 1.0))
            # penalise moving while on OR near the floor
            low = np.clip(1.0 - h / 0.02, 0.0, 1.0)
            drag += 0.5 * low * min(1.0, (self._sole_speed(gid) / SLIP_TOL) ** 2)
        self._contact_frac = float(sum(correct)) / len(correct)   # 0, 0.5 or 1
        self._stance_sched = [(phase + off) % 1.0 < STANCE_FRAC for off in (0.0, 0.5)]
        return float(all(correct)), float(clear), float(drag)

    def _natural_terms(self):
        """(action-rate, foot-flat, hip-roll) penalties, each in [0, 1]."""
        da = self._da
        p_rate = min(1.0, float(da @ da) / NJ / RATE_SCALE)
        tilt, n = 0.0, 0
        for gid, touching in zip((self.sole_l, self.sole_r), self._foot_touch):
            if touching:
                cz = float(np.clip(self.data.geom_xmat[gid][8], -1.0, 1.0))  # sole z-axis . world z
                t = np.degrees(np.arccos(cz))
                tilt += 1.0 - np.exp(-(t / FOOT_TILT_TOL) ** 2)
                n += 1
        p_foot = tilt / n if n else 0.0
        roll = self.data.qpos[self.qpos_adr[self._roll_idx]] - STAND_QPOS[self._roll_idx]
        p_roll = float(np.mean(1.0 - np.exp(-(roll / ROLL_TOL) ** 2)))
        return float(p_rate), float(p_foot), p_roll

    def _knee_term(self):
        """In [0, 1], averaged over the legs: the scheduled swing leg earns knee flexion up to
        KNEE_SWING while its foot is off the floor; the scheduled stance leg earns staying off the
        straight, locked knee."""
        r = 0.0
        for kidx, stance, touching in zip(self._knee_idx, self._stance_sched, self._foot_touch):
            flex = -float(self.data.qpos[self.qpos_adr[kidx]])   # knee flexion is negative q
            if stance:
                r += float(np.clip(flex / KNEE_LOCK, 0.0, 1.0))
            elif not touching:   # only a foot that is actually in the air earns the swing-knee reward
                up = flex / KNEE_SWING
                down = (KNEE_SWING_MAX - flex) / (KNEE_SWING_MAX - KNEE_SWING)
                r += float(np.clip(min(up, down), 0.0, 1.0))
        return 0.5 * r

    def _obs(self, pg):
        d = self.data
        o = self._obs_buf
        phase = (self.t % GAIT_PERIOD) / GAIT_PERIOD * 2 * np.pi
        cl, cr = self._contacts()
        j = 6 + 3 * NJ
        o[0:3] = pg
        o[3:6] = d.qvel[3:6]
        o[6:6 + NJ] = d.qpos[self.qpos_adr]
        o[6 + NJ:6 + 2 * NJ] = d.qvel[self.qvel_adr]
        o[6 + 2 * NJ:j] = self.prev_action
        o[j] = self.v_cmd
        o[j + 1] = np.sin(phase)
        o[j + 2] = np.cos(phase)
        o[j + 3] = cl
        o[j + 4] = cr
        o[j + 5] = d.qpos[2]
        o[j + 6:j + 8] = d.qvel[0:2]
        return o.copy()

    # ---- gym API ---------------------------------------------------------
    def reset(self, *, seed=None, randomize_mass=None, **kwargs):
        super().reset(seed=seed)
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[2] = Z_TARGET
        self.data.qpos[3:7] = self.model.qpos0[3:7]  # starting orientation from the model
        self.data.qpos[self.qpos_adr] = STAND_QPOS
        if self.randomize:
            self.data.qpos[self.qpos_adr] += self.np_random.uniform(-0.05, 0.05, NJ)
            self.model.jnt_stiffness[self.spring_ids] = self.np_random.uniform(*SPRING_K_RANGE, len(self.spring_ids))
            self.model.actuator_gear[self.aids, 0] = self.np_random.uniform(EFF_LO, EFF_HI)
            self.model.dof_frictionloss[self.dof_ids] = self.friction0 * self.np_random.uniform(*FRICTION_SCALE, NJ)
        else:
            self.model.jnt_stiffness[self.spring_ids] = self.spring_k0
            self.model.actuator_gear[self.aids, 0] = EFF_NOMINAL
            self.model.dof_frictionloss[self.dof_ids] = self.friction0
        mujoco.mj_forward(self.model, self.data)
        self.data.warning[mujoco.mjtWarning.mjWARN_BADQACC].number = 0
        self.prev_action = np.zeros(NJ)
        self._da = np.zeros(NJ)
        self._tau_prev = None
        self._q_mean = None
        # random gait-clock start when randomizing, so either leg can step first
        self.t = float(self.np_random.uniform(0.0, GAIT_PERIOD)) if self.randomize else 0.0
        self.ep_steps = 0
        if self.v_cmd_range is not None:
            self.v_cmd = float(self.np_random.uniform(*self.v_cmd_range))
        self.v_ema = 0.0
        self.eff_l = self.eff_r = 0.0
        self.q_hist.clear()
        q0 = self.data.qpos[self.qpos_adr].copy()
        for _ in range(SYM_HALF):
            self.q_hist.append(q0.copy())
        self._swing_peak = [0.0, 0.0]
        self._last_peak = [0.0, 0.0]
        return self._obs(self._projected_gravity()), {}

    def step(self, action: np.ndarray):
        action = np.clip(action, -1.0, 1.0)
        a_f = ACTION_ALPHA * self.prev_action + (1.0 - ACTION_ALPHA) * action   # low-pass filter
        q_target = action_to_target(a_f)

        # PD-to-torque on every physics substep: tau = KP (q* - q) - KD dq.  The torque is then
        # limited twice: to +-TORQUE_LIMIT, and by the speed limit -- the torque that would speed a
        # joint up shrinks linearly to zero over the last VEL_SOFT of VEL_LIMIT, so a drive cannot
        # take a joint past its limit; torque that slows the joint is never cut.
        m, d = self.model, self.data
        qpos, qvel, ctrl = d.qpos, d.qvel, d.ctrl
        qa, va, q, dq, tau = self.qpos_adr, self.qvel_adr, self._q, self._dq, self._tau
        kd_dq, hp, hn = self._kd_dq, self._hp, self._hn
        take, sub, add, mul = np.take, np.subtract, np.add, np.multiply
        mx, mn, clip = np.maximum, np.minimum, np.clip
        lo_t, hi_t, aids, sl = self._lo_t, self._hi_t, self.aids, self._ctrl_is_slice
        wlim, negw, inv_wr = VEL_LIMIT, self._neg_w, self._inv_wr
        mj_step = mujoco.mj_step
        tau2, tmp, inv_lim = self._tau2, self._tmp, self._inv_lim
        tau2[:] = 0.0
        tsum = self._tsum
        tsum[:] = 0.0
        sat, sbuf = self._sat, self._sbuf
        sat[:] = 0.0
        s0, s1 = SAT_START, 1.0 / (1.0 - SAT_START)    # per joint
        for _ in range(self.substeps):
            take(qpos, qa, out=q, mode="clip")
            take(qvel, va, out=dq, mode="clip")
            sub(q_target, q, out=q)
            mul(KP, q, out=q)
            mul(KD, dq, out=kd_dq)
            sub(q, kd_dq, out=tau)
            # upper bound = +limit x headroom(moving +), lower bound = -limit x headroom(moving -)
            mx(dq, 0.0, out=hp)
            sub(wlim, hp, out=hp)
            mul(hp, inv_wr, out=hp)
            clip(hp, 0.0, 1.0, out=hp)
            mn(dq, 0.0, out=hn)
            add(wlim, hn, out=hn)
            mul(hn, inv_wr, out=hn)
            clip(hn, 0.0, 1.0, out=hn)
            mul(hp, hi_t, out=hp)
            mul(hn, lo_t, out=hn)
            mx(tau, hn, out=tau)
            mn(tau, hp, out=tau)
            if sl:
                ctrl[:] = tau
            else:
                ctrl[aids] = tau
            add(tsum, tau, out=tsum)
            mul(tau, inv_lim, out=tmp)
            np.abs(tmp, out=sbuf)                       # torque-headroom penalty
            sub(sbuf, s0, out=sbuf)
            mul(sbuf, s1, out=sbuf)
            clip(sbuf, 0.0, 1.0, out=sbuf)
            mul(sbuf, sbuf, out=sbuf)
            add(sat, sbuf, out=sat)
            mul(tmp, tmp, out=tmp)
            add(tau2, tmp, out=tau2)
            mj_step(m, d)
            # hard speed limit: no joint leaves a substep faster than VEL_LIMIT.  Done as an internal
            # impulse on the over-speed joints (qvel += M^-1 J^T lam, sized so those joints land exactly
            # on the limit), so -- like a real brake -- it conserves the robot's momentum.  Simply
            # overwriting the joint speeds did not, and pumped spin into the airborne torso.
            take(qvel, va, out=dq, mode="clip")
            clip(dq, negw, wlim, out=tmp)
            if (dq != tmp).any():
                self._speed_clamp(dq, tmp)

        self.t += CTRL_DT
        self.ep_steps += 1
        self._da = a_f - self.prev_action      # for the action-rate penalty (filtered command)
        self.prev_action = a_f                 # the filter state; also the obs's previous-action slot

        z = d.qpos[2]
        pg = self._projected_gravity()
        up = pg[2] * -1.0
        # velocity in the robot's heading frame (yaw only), so walking forward counts whichever
        # way the robot faces; forward is +x of the root body in this XML
        qw, qx, qy, qz = d.qpos[3:7]
        yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        cy, sy = np.cos(yaw), np.sin(yaw)  # the robot faces the root body's +x
        vx, vy = d.qvel[0], d.qvel[1]
        v_fwd = cy * vx + sy * vy
        v_lat = -sy * vx + cy * vy
        tilt_deg = np.degrees(np.arccos(min(1.0, max(-1.0, up))))

        # smoothed forward speed: the instantaneous speed oscillates within every stride
        self.v_ema += VEL_EMA * (v_fwd - self.v_ema)
        v_ref = max(self.v_cmd, 0.05)
        r_prog = float(np.clip(self.v_ema / v_ref, 0.0, 1.0))
        r_vel = np.exp(-((self.v_ema - self.v_cmd) / VEL_TOL) ** 2)
        r_lat = np.exp(-(v_lat / 0.15) ** 2)
        r_upright = np.exp(-(tilt_deg / 10.0) ** 2)
        r_height = np.exp(-((z - Z_TARGET) / 0.05) ** 2)
        p_torque = float(tau2.sum()) / (NJ * self.substeps)
        r_contact, r_clear, p_slip = self._gait_terms()
        r_knee = self._knee_term()
        p_rate, p_foot, p_roll = self._natural_terms()
        # torque-rate: change of the step-mean commanded torque, as a fraction of each limit
        tau_mean = tsum / self.substeps
        if self._tau_prev is None:
            p_dtau = 0.0
        else:
            dt_ = (tau_mean - self._tau_prev) * self._inv_lim
            p_dtau = min(1.0, float(dt_ @ dt_) / NJ / DTAU_SCALE)
        self._tau_prev = tau_mean.copy()
        p_sat = float(sat.sum()) / (NJ * self.substeps)
        p_ankle = float(tau2[self._ankle_idx].sum()) / (len(self._ankle_idx) * self.substeps)
        # mirror offset: slow mean of each joint, left vs right (all joints mirror with sign +1)
        qn = d.qpos[self.qpos_adr]
        if self._q_mean is None:
            self._q_mean = qn.copy()
        else:
            self._q_mean += OFFSET_EMA * (qn - self._q_mean)
        Hh = NJ // 2
        off = self._q_mean[:Hh] - SYM_SIGN[Hh:] * self._q_mean[Hh:]
        p_offset = float(1.0 - np.exp(-float(np.mean(off ** 2)) / OFFSET_TOL ** 2))
        # step width: lateral distance between the sole centres in the heading frame
        dl = d.geom_xpos[self.sole_l] - d.geom_xpos[self.sole_r]
        width = -sy * dl[0] + cy * dl[1]
        r_width = float(np.exp(-((width - STEP_WIDTH) / WIDTH_TOL) ** 2))

        # forward reward only counts when the gait is healthy: upright and feet matching the clock
        gate = r_upright * (0.5 + 0.5 * self._contact_frac)

        # half-cycle mirror: left now ~ right half a period ago, right now ~ left half a period ago
        q_now = d.qpos[qa].copy()
        q_old = self.q_hist[0]
        self.q_hist.append(q_now)
        H = NJ // 2   # joints per leg
        err = np.concatenate([q_now[:H] - SYM_SIGN[H:] * q_old[H:], q_now[H:] - SYM_SIGN[:H] * q_old[:H]])
        used = np.concatenate([SYM_SIGN[H:], SYM_SIGN[:H]]) != 0.0
        sym_rms = float(np.sqrt(np.mean(err[used] ** 2)))
        r_sym = float(np.exp(-(sym_rms / SYM_TOL) ** 2))

        # left/right effort balance, on a ~1 s average so the normal stance/swing alternation cancels
        denom = NJ // 2 * self.substeps
        self.eff_l += EFF_EMA * (float(tau2[:NJ // 2].sum()) / denom - self.eff_l)
        self.eff_r += EFF_EMA * (float(tau2[NJ // 2:].sum()) / denom - self.eff_r)
        p_bal = abs(self.eff_l - self.eff_r) / (self.eff_l + self.eff_r + 0.02)

        # torso angular rate (body frame): hip-hiking / lurching shows up here
        w = d.qvel[3:6] / ANG_TOL
        p_ang = float(1.0 - np.exp(-float(w @ w)))

        reward = (gate * (W["prog"] * r_prog + W["vel"] * r_vel)
                  + W["lat"] * r_lat + W["upright"] * r_upright + W["height"] * r_height + W["alive"]
                  + W["contact"] * r_contact + W["clear"] * r_clear + W["sym"] * r_sym + W["knee"] * r_knee
                  - W["rate"] * p_rate - W["footflat"] * p_foot - W["roll"] * p_roll
                  - W["dtau"] * p_dtau + W["width"] * r_width
                  - W["sat"] * p_sat - W["offset"] * p_offset - W["ankle"] * p_ankle
                  - W["slip"] * p_slip - W["torque"] * p_torque - W["bal"] * p_bal - W["ang"] * p_ang)

        # peak sole height of each foot's last swing (limp diagnostic, not part of the reward)
        for i in range(2):
            if self._foot_touch[i]:
                if self._swing_peak[i] > 0.0:
                    self._last_peak[i] = self._swing_peak[i]
                    self._swing_peak[i] = 0.0
            else:
                self._swing_peak[i] = max(self._swing_peak[i], self._foot_h[i])

        fallen = (z < FALL_Z) or (up < FALL_UP)
        terminated = bool(fallen)
        truncated = self.ep_steps >= self.max_ep_steps
        # Simulation blow-up guard: if MuJoCo's integrator ever diverges it silently resets the state
        # mid-episode.  End such an episode as a time-out (no fall penalty, it is a sim artefact)
        # instead of training on the reset state.
        sim_blowup = d.warning[mujoco.mjtWarning.mjWARN_BADQACC].number > 0
        if sim_blowup and not terminated:
            truncated = True
        if terminated:
            reward -= FALL_PENALTY

        # fastest joint as a fraction of its speed limit (1.0 = the limiter is fully engaged)
        vel_frac = float(np.max(np.abs(d.qvel[va]) / VEL_LIMIT))
        info = {"sim_blowup": bool(sim_blowup), "fell": fallen, "v_fwd": float(v_fwd), "v_lat": float(v_lat),
                "tilt_deg": float(tilt_deg), "p_torque": p_torque, "vel_frac": vel_frac,
                "r_contact": r_contact, "r_clear": r_clear, "p_slip": p_slip,
                "v_ema": float(self.v_ema), "r_prog": r_prog, "gate": float(gate),
                "r_sym": r_sym, "sym_rms": sym_rms, "r_knee": r_knee, "p_rate": p_rate, "p_dtau": p_dtau, "p_sat": p_sat, "p_ankle": p_ankle, "p_offset": p_offset, "r_width": r_width, "width": float(width), "p_foot": p_foot, "p_roll": p_roll, "p_bal": float(p_bal), "p_ang": p_ang,
                "eff_l": float(self.eff_l), "eff_r": float(self.eff_r),
                "peak_l": float(self._last_peak[0]), "peak_r": float(self._last_peak[1])}
        return self._obs(pg), float(reward), terminated, truncated, info
