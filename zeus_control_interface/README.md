# zeus_control_interface: the policy `lower_ankle_v1`, and the hard-coded gait

Runs the pure-RL policy `lower_ankle_v1` (25 M steps, trained 2026-12-07 on the Lower_4Dec
model: mirror-symmetric gait, ankle-torque fine-tune) on the robot, and the board's hard-coded
gait beside it. The policy outputs **absolute joint targets**, not a residual on a stored gait.

```
zeus_control_interface/
├── zeus_control_interface/
│   ├── rl_policy_node.py     the ROS node: handshake, soft start, guards, the GUI's services,
│   │                         the 250/50 Hz loop - for the policy AND the hard-coded gait
│   ├── obs_adapter.py        board state -> training observation; target -> residual; Guards
│   ├── policy_runtime.py     the network in plain numpy, no torch on the Pi
│   └── config.py             everything robot-specific, each item checked against this board
├── policy/lower_ankle_v1/    policy.npz, golden.npz, manifest.json, source/, policy_runtime_ref.py
├── scripts/export_policy.py  trained run -> bundle (the training machine's)
├── sim_check/                the deployed code in the loop with the policy's own MuJoCo model
└── test/                     numpy-only tests (CI), and the end-to-end test against fake_board
```

## Two ways to walk

From the web GUI (`ros2 launch zeus_bringup walk.launch.py policy:=rl ...`):

| buttons | what walks | how the board is armed |
|---|---|---|
| **START**, then **WALK** | the policy `lower_ankle_v1` | **policy mode** (protocol v13) |
| **GAIT HOLD**, then **GAIT WALK** (or GAIT WALK from idle) | the board's stored, hard-coded gait, no policy, no start checks | the stored gait |

GAIT WALK is refused from the policy's hold: the board stays in policy mode until it disarms,
so STOP first.

## Policy mode (protocol v13)

The board's reference is normally its stored gait, and the drives get `ref_angle + residual`.
START arms the board with `NexusCommand.policy` set, and then, until it disarms:

- `ref_angle` is the policy's **standing pose**, still: knees 23 deg bent, hips 11.5 deg forward,
  toes 11.5 deg up, the sole flat - the pose every training episode started from;
- `phase` is the policy's own **1.0 s** clock, held at 0 through the soft start;
- there is **no feed-forward**: training's PD was `tau = KP (q* - q) - KD dq`, nothing else;
- the drives get the policy's **trained gains** (KP/KD 150/12 hip pitch and knee, 60/4 hip roll,
  60/2 ankle, no integrator), whatever was pushed for the hard-coded gait;
- the envelope is the policy's **whole trained range**: hip pitch and roll +-45 deg, knee 3-100
  deg bent, ankle +-25 deg, each plus 2.

So the node sends `residual = target - ref_angle`, and the drives track the policy's target
exactly. START ramps the robot to the standing pose over 3 s and holds it; WALK starts the clock
and hands the robot to the policy.

## What the policy does

Every 4 ms (250 Hz):

1. read the newest `/zeus/state`
2. every fifth tick (50 Hz, as trained), build the observation and run the network. This gives
   absolute joint targets q* (the runtime applies the training's 50/50 action filter)
3. `residual = q*` (board order and signs) `- ref_angle`
4. publish `/zeus/command`: that residual, `enable`, `policy`

## The observation (38 values, one frame, not stacked)

Built by `ObsAdapter.build()` from the board's state, by field name:

| slice | value | from the board |
|---|---|---|
| 0-2 | projected gravity | `quat` -> the gravity direction (0, 0, -1) in the base frame |
| 3-5 | base angular velocity | `gyro` |
| 6-13 | joint positions | `joint_pos`, through `config.BOARD_MAP` (sim = sign x board) |
| 14-21 | joint velocities | `joint_vel`, the same map |
| 22-29 | previous action | the runtime's own filter state |
| 30 | commanded speed | `V_CMD` = 0.3 m/s |
| 31-32 | sin, cos of the gait clock | `phase` - in policy mode the board's clock is the policy's |
| 33-34 | foot contacts L, R | `contact`, OR the foot within 8 mm of the lower one (`foot_z`) |
| 35 | hip-centre height | `pelvis_z - min(foot_z)` (at the IMU, over the lower foot), moved to the hip centre |
| 36-37 | hip-centre velocity x, y | `vel_hdg` (at the IMU, heading frame), moved to the hip centre and into the heading at arming |

Not used: `spring_angle`. `ref_angle` is used only to form the residual.

### What changed from the team's adapter, and why

| | the team's default | here | why |
|---|---|---|---|
| `BOARD_MAP` signs | left hip pitch, left knee, right ankle +1 | every pitch joint and the left hip roll -1, the right hip roll +1 | the board reports zeus.urdf's convention, not the CAD's raw axes. Measured: each joint nudged in the policy's model and in the firmware's kinematics, the foot's motion compared. Their default would have driven three joints backwards |
| height | raw `pelvis_z` | from the lower foot | the estimator's world zero drifts with every step (absolute height is unobservable); this policy's height has a training spread of 1.2 cm |
| contact | the switch | the switch, or within 8 mm of the lower foot | training: any part of the sole on the floor. The board: one switch at the centre of the sole, open whenever the foot rocks (37-79% of every walk recorded in November) |
| `IMU_IN_BASE` | the CAD's IMU board origin | imu_link, the point the estimator reports | 1 cm sideways; harmless either way |

Checked in the policy's own simulator through a fake board in policy mode that reports what the
robot does: six 20 s walks, three with randomised physics, all walked at 0.31 m/s; contact agreed
with training's on 91-94% of steps. With contact from foot height alone, no switches at all, it
walked 8 of 8.

### The board's policy block

`zeus_link.convert.policy_block(msg)` gives the 44 values of the packet's policy
block as one `np.float32` array, in this order:

| slice | field | size | units |
|---|---|---|---|
| 0 | `pelvis_z` | 1 | m, **at the IMU**, in the estimator's world - see the height row above |
| 1–4 | `quat` | 4 | w, x, y, z — body → world |
| 5–7 | `gyro` | 3 | rad/s, body frame |
| 8–10 | `vel_hdg` | 3 | m/s: lateral, forward, vertical, **at the IMU** likewise |
| 11–18 | `joint_pos` | 8 | rad, output side, before the spring - the board's convention |
| 19–26 | `joint_vel` | 8 | rad/s |
| 27–30 | `spring_angle` | 4 | rad, spring deflection |
| 31–38 | `ref_angle` | 8 | rad: in policy mode the standing pose |
| 39–40 | `contact` | 2 | 0/1: left, right (one switch per foot) |
| 41–42 | `foot_z` | 2 | m: right, left — may be NaN |
| 43 | `phase` | 1 | 0..1, the board's clock |

A command of zeros with `enable` true holds the standing pose in policy mode, and walks the
stored gait otherwise: `residual_rad = [0.0] * 8`.

## Guards

`enable` stays false until all of these hold, and the log gives the reason every 2 s:

| check | why |
|---|---|
| START: estimator OK, both legs' joints reading, no health faults, torso under 20 deg | the observation is real |
| WALK: the board in policy mode, at THIS policy's standing pose (within 1 deg) | a v12 board, or one armed for the stored gait, would add the targets to the wrong reference |
| WALK: both feet on their switches | released on one foot, the robot has nothing under the other side |
| WALK: every joint within 5 deg of the standing pose (ankles 10), upright to 15 deg, hip over 0.40 m | the policy starts from standing, as trained |

Once walking, more than 20 deg of tilt, a hip height under 0.40 m, a non-finite state or the
board leaving policy mode stands the board down. That latches until STOP.

`dry_run` (default true) runs everything and sends zero: in policy mode zero is the standing pose,
so a released dry run stands still while the policy computes.

## Checks

```bash
python3 -m pytest zeus_control_interface/test -q          # numpy only, in CI
source install/setup.bash && python3 zeus_control_interface/test/e2e_policy.py   # against fake_board
PY=~/simvenv/bin/python                                   # numpy, mujoco, gymnasium
$PY zeus_control_interface/sim_check/check_interface.py   # the team's checks, on this adapter
$PY zeus_control_interface/sim_check/run_sim_check.py     # closed loop through a fake board
```

The runtime reproduces the training code's golden cases to 2.9e-7. These prove the code
reproduces the policy; they cannot check the robot. Before the first run:

- the joints' mechanical stops at least as wide as the policy's range above;
- both foot switches working, the IMU mount re-measured, every leg zero right;
- firmware and workspace both at protocol v13 - flash and deploy together.

The drives' torque limits are left as the drives have them (builder's call, 2026-12-10).
Training capped torque at 61 / 34.9 / 61 / 20.2 Nm (hip pitch / roll / knee / ankle).
