"""
config.py -- everything robot-specific about running lower_ankle_v1, in one place.

Policy: lower_ankle_v1 (Lower_4Dec, 8 joints, pure RL, ABSOLUTE joint targets), trained by the
software team on 2026-12-07 (policy/lower_ankle_v1/manifest.json).

Every item the team's package marked CONFIRM was checked against THIS robot's board on 2026-12-10,
and the answer is written next to it. Two of their defaults were wrong for this board and are
corrected here (BOARD_MAP and IMU_IN_BASE); the rest were right.
"""
import os

import numpy as np

POLICY_NAME = "lower_ankle_v1"
POLICY_DIR = os.path.join("policy", POLICY_NAME)       # relative to the package share/source dir

# ---- joints -----------------------------------------------------------------------------------
# The policy's joint order and sign convention (both legs): hip pitch + = leg forward, knee - =
# bent, ankle + = toes up, hip roll + = foot inward.
SIM_JOINTS = ["L_hip_pitch", "L_hip_roll", "L_knee_pitch", "L_ankle_pitch",
              "R_hip_pitch", "R_hip_roll", "R_knee_pitch", "R_ankle_pitch"]

# For each SIM joint: (index of that joint in the board's joint arrays, sign).
#   sim_angle = sign * board_angle      board_angle = sign * sim_angle
#
# CHECKED 2026-12-10, and the team's default was WRONG on three joints. Their map assumed the board
# used the raw CAD axes. It does not: the board reports every joint in zeus.urdf's convention
# (stm32_zeuss robot_config.c g_joint_dir), where hip pitch + = leg BACK, knee + = bent, ankle + =
# toes DOWN and hip roll + = foot to the robot's LEFT, on both legs. Measured, not assumed: each
# joint nudged +0.1 rad in the policy's own MuJoCo model (source/biped_sim.xml) and in the firmware's
# zeus_kinematics, and the foot's motion compared:
#
#   joint        policy model: foot moves    firmware: foot moves    sign
#   hip pitch    +x (forward)                -x                      -1   both legs
#   knee         +x                          -x                      -1   both legs
#   ankle        +x                          -x                      -1   both legs
#   L hip roll   -y (inward)                 +y                      -1
#   R hip roll   +y (inward)                 +y                      +1
#
# The team's default had +1 on the left hip pitch, the left knee and the right ankle: on the robot
# those three joints would have been driven the wrong way from the first step. The index is the
# identity - the board's NEXUS_J_* order is the policy's order (left hip pitch, roll, knee, ankle,
# then right).
BOARD_MAP = {
    "L_hip_pitch":   (0, -1.0),
    "L_hip_roll":    (1, -1.0),
    "L_knee_pitch":  (2, -1.0),
    "L_ankle_pitch": (3, -1.0),
    "R_hip_pitch":   (4, -1.0),
    "R_hip_roll":    (5, +1.0),
    "R_knee_pitch":  (6, -1.0),
    "R_ankle_pitch": (7, -1.0),
}

# The board's name for each sim joint (zeus_link.nexus_proto JOINT_NAMES), so the node can refuse to
# start if the two orders ever disagree.
BOARD_NAMES = {
    "L_hip_pitch": "left_hip_pitch", "L_hip_roll": "left_hip_roll",
    "L_knee_pitch": "left_knee_pitch", "L_ankle_pitch": "left_ankle_pitch",
    "R_hip_pitch": "right_hip_pitch", "R_hip_roll": "right_hip_roll",
    "R_knee_pitch": "right_knee_pitch", "R_ankle_pitch": "right_ankle_pitch",
}

# ---- IMU --------------------------------------------------------------------------------------
# Where the board's estimator reference point (imu_link: pelvis_z and vel_hdg are its height and
# velocity) sits in the policy's base frame (x forward, y left, z up, origin at the hip centre -
# the midpoint of the two hip pitch axes, checked in biped_sim.xml), m.
#
# CHECKED 2026-12-10: the team took the CAD's IMU_1 board origin, (-8.5, +7.7, +58.8) mm. What
# matters is the point the ESTIMATOR reports, imu_link, which zeus_kinematics_model.h puts at the
# hip pitch axes' midpoint + (0.5, -2.4, 59.6) mm. The two differ by a centimetre sideways - harmless
# either way, but this is the one the numbers are measured at.
IMU_IN_BASE = np.array([0.000495, -0.002408, 0.059612])

# CHECKED 2026-12-10: the board's quat and gyro are in imu_link, which IS the robot's frame (x
# forward, y left, z up): imu_bno085.c rotates the chip's axes into it with g_imu_mount_R before
# anything else sees them. So no rotation here.
R_BASE_FROM_IMU = np.eye(3)

# ---- gait clock --------------------------------------------------------------------------------
# The policy expects: period 1.0 s; left foot in stance for clock phase < 0.6, right foot half a
# cycle later. CHECKED: in policy mode (protocol v13) the board runs exactly that clock
# (ROBOT_POLICY_CYCLE_S), held at phase 0 through the soft start (ROBOT_POLICY_HOLD_PHASE), so
# policy_phase = board_phase. Training started every episode at a random phase, so phase 0 is a
# start it has seen.
GAIT_PERIOD_S = 1.0
PHASE_OFFSET = 0.0

V_CMD = 0.3                                                   # m/s, what the policy was trained on

# ---- the floor and the feet (what the board reports, made what training saw) --------------------
# Training's base height is the hip centre above the FLOOR, and its contact flag is "any part of
# that sole touches the floor". The board's estimator has neither: its world height drifts with
# every step (absolute height is unobservable - fusion.c), and each foot has one switch, at the
# centre of the sole, open whenever the foot rocks onto its heel or toe (open 37-79% of every walk
# recorded 2026-11-23..27). So, as for the policy before this one:
#   height   from the LOWER FOOT: pelvis_z - min(foot_z), the drift cancelling out of both
#   contact  a closed switch, OR a foot within CONTACT_HEIGHT_M of the lower foot
# Checked in this policy's own simulator, 8 walks of 15 s, with no switch at all - contact from foot
# height alone: it walked all 8 the full 15 s, and the rule agreed with training's contact on 96%
# of steps. The lower sole centre sat a median 0.2 mm from the floor, so no floor offset is added.
CONTACT_HEIGHT_M = 0.008
FLOOR_OFFSET_M = 0.0

# ---- rates and filter --------------------------------------------------------------------------
LOOP_HZ = 250                                                 # node loop (matches the board)
POLICY_DECIMATION = 5                                         # policy at 250 / 5 = 50 Hz (as trained)

# ---- guards (training limits, tightened like the existing stack) -------------------------------
MAX_TILT_DEG = 20.0                                           # stand down above this (training: 53)
MIN_BASE_Z = 0.40                                             # m, hip centre (training fall: 0.49)
# Release: as close to training's own start as the hold can get (2026-12-14, W14). Training
# starts upright with every joint within 0.05 rad (2.9 deg) of the standing pose. W14 was released
# leaning back 6.2 deg with the hips 3-5 deg short - projected gravity 3.8 sigma outside anything
# training saw - and the policy's first act was to throw both hips 28 deg forward. The old limits
# (5 deg per joint, 15 deg of tilt) let that through.
# 4.0 since 2026-12-15 (the builder's call): with the gantry slack the hold reached 0.5-1.3 deg on
# most joints, but the right knee stalls 3.7 deg short (its spring sees ~4 % of the motor's torque -
# suspected drive-train slip) and the left hip 2.8. Training starts within 2.9 deg; 4 is 1.4x that.
ARM_JOINT_TOL_DEG = 4.0                                       # each joint within this of standing ...
ARM_ANKLE_TOL_DEG = 10.0                                      # ... ankles 10: the floor sets them
RELEASE_TILT_DEG = 3.0                                        # upright: training starts at 0
STAND_REF_TOL_DEG = 1.0                                       # the board's standing pose is ours

# ---- auto-level in the hold (2026-12-19) -------------------------------------------------------
# The release kept refusing "leaning > 3 deg" with the torso visibly level. 47 holds since 12-14:
# the legs read roll 0 +/- 0.8 deg every time, the raw IMU -7.6 .. +4 (7 deg apart within one
# session), and the estimator worse still - it learns a sideways accel "bias" of up to 0.9 m/s^2,
# 5 deg of fake roll. So in the hold, both feet down and still, ROLL comes from the legs (minus the
# hip roll, soles flat) and PITCH from the raw accelerometer (the legs' pitch is no reference:
# left and right disagree by 4-9 deg in most holds - Leveler's docstring). The estimator's orientation is turned by the small fixed rotation that makes its gravity agree,
# for the release check, the policy's projected gravity and the fall check; frozen at release,
# cleared at STOP. Past LEVEL_MAX_DEG it refuses instead: the IMU has come loose.
LEVEL_MAX_DEG = 15.0                                          # IMU vs legs: more is a loose IMU
LEVEL_LEGS_ROLL_AGREE_DEG = 2.0                               # L vs R hip roll: more, a sole is not flat
LEVEL_STILL_RAD_S = 0.15                                      # gyro norm: still enough to trust gravity
LEVEL_SAMPLES = 125                                           # 0.5 s at the node's 250 Hz

# ---- the board's policy mode (stm32_zeuss robot_config.c / safety.h), for checks -----------------
# Its standing pose, board convention, rad - must be this policy's stand_qpos through BOARD_MAP.
BOARD_STAND_RAD = np.array([-0.2, 0.0, 0.4, -0.2, -0.2, 0.0, 0.4, -0.2])
# SAFETY_MAX_POLICY_RESIDUAL_TURNS: a residual past this is refused by the board.
BOARD_POLICY_RESIDUAL_LIMIT_RAD = 0.35 * 2.0 * np.pi
