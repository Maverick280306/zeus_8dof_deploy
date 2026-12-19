# Policy deployment: change log

This file is kept up to date: any change to `zeus_control_interface/`, or to
anything else that changes what the network sees or the PD it drives, gets an
entry here in the same commit.

---

# lower_ankle_v1, deployed since 2026-12-10

**Baseline:** the software team's bundle, delivered as `zeus_control_interface_new`:
`lower_ankle_v1`, 25 M steps, trained 2026-12-07 on the Lower_4Dec model. A pure-RL
policy: 38 observations, one frame, and **absolute** joint targets at 50 Hz through
its own action filter - not a residual on a stored gait. Everything below changed
in putting it on this robot.

## Summary

| | status |
|---|---|
| Network, `policy.npz`, `golden.npz`, `manifest.json`, `policy_runtime_ref.py`, `source/` | **unchanged** from the team's bundle. The runtime reproduces the golden cases to 2.9e-7 |
| `policy_runtime.py` | the team's, plus a lookup for the installed bundle |
| Joint map, `config.BOARD_MAP` | **changed: three signs were wrong.** The team's default assumed the board used the CAD's raw axes; it uses zeus.urdf's. Left hip pitch, left knee and right ankle would have been driven backwards |
| IMU position, `config.IMU_IN_BASE` | **changed**: the point the board's estimator reports (imu_link), not the CAD's IMU board origin. 1 cm sideways; harmless either way |
| Observation: base height | **changed**: measured from the lower foot, `pelvis_z - min(foot_z)`, not the estimator's drifting world zero |
| Observation: foot contact | **changed**: the centre switch, or a foot within 8 mm of the lower one |
| Everything else in the observation | **unchanged** from the team's adapter (frames, yaw at arming, IMU to hip centre, clock) |
| The node, `rl_policy_node.py` | **ours, with the policy path rebuilt.** The team's node was a template (placeholder message names, unwired status fields) and had no GUI services or hard-coded gait |
| Guards | **new**: arm needs the estimator OK, both legs reading, no faults, under 20 deg; WALK needs the board in policy mode at this policy's standing pose, both feet on their switches, upright, the hip over 0.40 m. A fall is 20 deg of tilt, the hip under 0.40 m, or the board leaving policy mode |
| Firmware | **policy mode, protocol v13** - see the table below |
| Ankle gear ratio, 2026-12-14 | **changed 15 -> 15.21** (the builder's exact ratio; stm32 robot_config.c `g_joint_enc_ratio`, `g_joint_gear`). Ankle `joint_pos` was 1.4% too large before (the motor encoder divided by 15). Policy-mode ankle vel_gain 0.0558505 -> 0.0543190 so the joint-side KD stays the trained 2; KP unchanged. Default gains and `gains.yaml` 0.033510 -> 0.032591 the same way |
| Right hip roll encoder, 2026-12-14 | **changed: load encoder -> motor (onboard) encoder.** Its SPI load encoder reads raw 0 (dead). Drive: load_encoder 13, use_commutation_vel off, offset -0.310328 (= -raw at the zero pose), approx_init_pos 0 - it must power up within +/-6.9 deg of zero. Board: `g_joint_enc_ratio` 26; vel_gain 0.96664 -> 0.037179 (default) and 0.966644 -> 0.0371786 (policy mode), KD 4 at the joint unchanged. Backlash and gearbox wind-up are now invisible in its `joint_pos`. The link node's joint memory refuses arming if it powers up a motor turn off |
| IMU mounting table, 2026-12-14 | **changed: re-levelled** (stm32 robot_config.c `g_imu_mount_R/q`, tools/imu_level.py `--level -1 1`). On the new torso plate (12-04) the IMU board sits ~20 deg differently, so the 11-28 table read the robot standing straight as **pitch +5.5, roll +19.7 deg** - the policy would have believed it was falling sideways. Now it reads what a phone level on the torso read: pitch -1 (leaning back), roll +1 (right side down). The table's yaw is unchanged; the tip test on the robot proves the axes |
| Policy-mode gains, hips and knees, 2026-12-14 | **REVERTED the same evening** (stm32 4ca6b3a): with them the knees buzzed in the hold and the robot sank into a crouch (knees 77 / 60 deg). Back to the manifest's PD. What was tried: (stm32 robot_config.c `g_policy_gains`): vel_gain 1.60422 -> **1.84483** and an **integrator of 9.22** on hip pitch and knee - the gains tuned on this robot for the stored gait. The trained PD (no integrator) left the hip pitches 3-5 deg short of the standing pose under the robot's weight and the gearboxes' friction, so the release check never cleared. Hip rolls and ankles keep the manifest's PD. Not what training had - watch the first walks for overshoot |
| Release guard, 2026-12-14 (after W14) | **tightened**: joints within **2.5 deg** of the standing pose (was 5; ankles stay 10) and torso tilt under **3 deg** (was 15). W14 was released leaning back 6.2 deg with the hips 3-5 deg short; replayed offline, its observation had projected gravity 3.8 sigma outside training (which starts upright, joints within 2.9 deg) and the policy's first targets threw both hips +28 deg forward. The gains were not the cause: training already models 12 N m friction and 0.3-1.0 gearbox efficiency at these gains |
| Left ankle policy gain, 2026-12-15 | **changed** (stm32 robot_config.c `g_policy_gains`): left ankle vel_gain 0.0543190 -> **0.037** (KD 2 -> 1.36, KP 60 -> 41; pos_gain unchanged). In the policy hold it ran a 25 Hz limit cycle (2.4 deg pk-pk, ~128 deg/s) while the right ankle on the same gains stayed still. Right ankle and every other joint keep the manifest's PD |
| Release joint tolerance, 2026-12-15 | **loosened 2.5 -> 4.0 deg** per joint (ankles 10, tilt under 3 unchanged), at the builder's request. With the gantry slack the hold reached most joints within 1.3 deg, but the right knee stalls 3.7 deg short - its spring sees ~4 % of the motor's torque, a suspected drive-train slip - and the left hip 2.8. Training starts within 2.9 deg |
| Right ankle policy gain, 2026-12-15 | **changed** (stm32 c88a9f0, robot_config.c `g_policy_gains`): right ankle vel_gain 0.0543190 -> **0.037**, same as the left (KD 2 -> 1.36, KP 60 -> 41; pos_gain unchanged). In the policy hold it buzzed at 125-130 Hz (90-170 deg/s RMS, torque +/-0.3 Nm) once settled on target with near-zero torque - the gear in its lash, the motor seeing only its own inertia. Both ankles now run below the trained KD; every other joint keeps the manifest's PD |
| Auto-level in the hold, 2026-12-19 | **new** (`obs_adapter.Leveler`, config.py `LEVEL_*`): the release kept refusing "leaning > 3 deg" with the torso visibly level. 47 recorded holds since 12-14: the legs read roll 0 +/- 0.8 deg every time, the raw IMU -7.6 .. +4 (7 deg apart within one session), and the estimator worse - its learned accel bias reached 0.9 m/s^2, 5 deg of fake roll; 12-19 it read roll -12.7. Now, in the hold (both switches, still, the hip rolls agreeing within 2 deg), the estimator's orientation is turned by a fixed base-frame rotation so its gravity matches a reference: **roll from the legs** (minus the hip roll, soles flat), **pitch from the raw accelerometer** (the legs' pitch is no reference: left and right disagree by 4-9 deg in most holds). It feeds everything that reads the orientation - the 3 deg release check, the policy's **projected gravity**, the hip height and the fall check; frozen at release, cleared at STOP. Over 15 deg it refuses (a loose IMU). Replayed on the 47 holds: the release check passes in 26 (was 11); today's 6.0 deg -> 0.8. A real lean by gravity is still refused |
| Right hip roll zero, 2026-12-19 | **changed** (stm32 7230a7a): drive offset -0.250581 -> -0.053148, so the leg sitting 5 deg foot-out (the builder's eye) reads -5.0. An intermediate +2.21 zero (b2d6058) was wrong by ~7 deg the other way. The 12-14 zero had it read -7.7 at the same place |
| Drive torque limits | **unchanged**: the drives keep their own saved limits (builder's call, 2026-12-10). Training capped torque at 61 / 34.9 / 61 / 20.2 Nm |
| GAIT WALK from the policy's hold | **refused**: the board holds in policy mode until it disarms. STOP, then GAIT WALK |
| `z1_softland_tol05`, `m1_mukesh_3M` | **removed** from the package, with their sim checks and tests |

## The firmware's policy mode (`stm32_zeuss`, protocol v13)

| | stored gait (GAIT HOLD / GAIT WALK) | policy mode (START / WALK) |
|---|---|---|
| selected by | `NexusCommand.policy` false | `NexusCommand.policy` true, read until the arm, then latched |
| reference (`ref_angle`) | the hard-coded gait | the policy's standing pose, still: hip pitch -11.5, knee +22.9, ankle -11.5 deg (board convention) |
| clock (`phase`) | 0.828 s, held at 0.95 | **1.0 s**, held at 0 |
| feed-forward | the gait's velocity and torque | **none**: training's PD had none |
| gains | `g_drive_gains`, or what the Pi pushed | **`g_policy_gains`**: KP/KD 150/12 hip pitch and knee, 60/4 hip roll, **60/2 ankle** (was 30/1.2), no integrator, whatever was pushed |
| envelope | `g_joint_limit` (knee to 53, hip roll 12-16 deg) | **`g_policy_joint_limit`**, the policy's whole trained range + 2 deg: hip pitch and roll +-47, knee -5..+102, ankle +-27 (builder's call: "Policy's full range") |
| residual cap | 0.1 turn | 0.35 turn (the envelope bounds it) |

So the node sends `residual = target - ref_angle` and the drives track the policy's
target exactly. Without the envelope change the board would have refused the
policy within its first steps: its simulated stride bends the knee to 92 deg and
swings the hips to their 45 deg limit.

## Checked in the policy's own simulator (2026-12-10)

`sim_check/run_sim_check.py`: the deployed adapter and node loop, through a fake
board in policy mode that reports what the robot does - the IMU's height and
heading-frame velocity, joints in the board's convention, foot heights in the
estimator's world, one centre switch per foot. Six 20 s walks, three with
randomised physics: all walked, 6.25-6.38 m (0.31 m/s, as trained); contact
agreed with training's on 91-94% of steps; the board's target equalled the
policy's to the bit. With no switches at all, contact from foot height alone,
it walked 8 of 8. The lower sole centre sat a median 0.2 mm off the floor, so no
height offset is added.

`sim_check/check_interface.py`: the team's own checks on the deployed adapter.

## Before it runs on the robot

- The joints' mechanical stops must be at least as wide as the envelope above.
- Both foot switches working: WALK needs both pressed, and the estimator needs one.
- The IMU mount re-measured after the rebuild (`zeus imu-level`, and tipped forward).
- The right knee calibrated and the right hip roll encoder working.
- Firmware and workspace both at protocol v13: flash and deploy together.

---

# History: z1_softland_tol05, 2026-11-06 to 2026-12-05

**Baseline:** commit `706d305`, 2026-11-06, Vedant Mudras, *"Zeus (8-DOF) policy
deployment: z1_softland_tol05 (6M steps)"*. Everything below was changed after
that, during bring-up on the robot. The bundle and the code below were removed
on 2026-12-10; see the section above. `git diff 706d305 a58894f --
zeus_control_interface` shows that period.

## Summary

| | status |
|---|---|
| Network, weights, `policy.npz`, `golden.npz`, `manifest.json` | **unchanged** — but **NOT FOR USE since 2026-12-05**: the robot's model changed under it (row 23) |
| `sim_check/` (closed-loop check and its results) | `closed_loop_check.py` **unchanged**; `estimator_loop.py` **added** (2026-11-29) |
| Observation construction (`ObsAdapter`: frame, history, normalisation) | **changed** 2026-11-29: `foot_z` measured from the lower foot; 2026-11-30: the lower foot reads 5 mm, and `contact` is the switch or a foot within 8 mm of the lower one; nothing else |
| Action path (`ResidualFilter`, 50 Hz decimation, scaling, residual clip) | **unchanged** |
| Fall detection (`Guards.fallen`: tilt and height thresholds) | **unchanged** |
| Default bundle | **changed**: it pointed at the 10-joint Mukesh policy |
| How the node arms, holds, releases and stops | **changed**: soft start, operator services; 2026-12-04: a STORED GAIT ONLY mode beside the policy (no network, no guards, tilt stop) |
| What the network sees, through firmware changes | **changed**: see the last section. 2026-12-04: the firmware's default stored gait is the hard-coded one; the policy needs `NEXUS_GAIT=rl` (row 22) |

---

## Changes inside `zeus_control_interface/`

### `policy_runtime.py`

- `DEFAULT_BUNDLE`: `"m1_mukesh_3M"` → `"z1_softland_tol05"`. The default was
  the ten-joint Mukesh bundle, whose action vector is two joints longer than
  this robot has drives. (`b7679de`)

Nothing else in this file changed.

### `obs_adapter.py`: the `Guards` class, and `foot_z` in the frame

- **`engage_blockers()` split in two.** `arm_blockers()` is everything except
  where the robot stands. `release_blockers()` is the start-phase window plus
  "every joint within 5° of the reference". The old single check could never
  pass on a standing robot, which is 20–35° from any stride pose. The robot now
  arms first, the board ramps it to the start pose, and then it releases.
  `engage_blockers()` still exists and returns both lists. (`3ce6af5`)
- **The training-gait refusal says what to do** (2026-12-04). Since
  `stm32_zeuss` `a3bd4e8` the firmware's default stored gait is the mechanical
  lead's hard-coded gait, so on a board built that way this refusal is the
  expected answer. It now adds that such a board walks with GAIT HOLD /
  GAIT WALK, and that the policy needs firmware built with `NEXUS_GAIT=rl`.
  The check itself (1° on any joint) is unchanged.
- **`watch_clock()` ignores a frozen clock.** During the board's ramp and hold
  the phase is held still on purpose. Measuring the stride rate across that
  read as a broken clock. (`3ce6af5`)
- **Start window tolerance, `PHASE_EPS = 1e-4`.** The board holds at phase
  0.95 and sends it as float32 (0.94999999), which the strict comparison put
  outside the window `(0.95, 0.30)`. WALK would have been refused at exactly the
  phase the board holds. The window itself is unchanged. (`15d3b07`)

- **Upright to release: tilt under 3°** (`RELEASE_TILT_DEG`, 2026-11-25). **Temporarily 15° since 2026-11-27** (builder's call): the IMU board is loose and its level moved 3–5° on a still robot, so 3° blocked every release. Back to 3° once the mount is fixed. Released
  leaning 7.6° onto the left foot, the gait asked that loaded foot to swing and the
  other leg to push the body the other way; both hips stalled at the trained PD's
  60–70 Nm (KP × error, the drives had 178 Nm available) and it rolled over in 1 s.
  Released at 3°, it walked 3 s. On 2026-11-26 it was released at 5.6° (the leg
  kinematics put it at 4.3°, so the lean was real, not the IMU) and it spun 128°
  and fell back in 1.15 s.
- **On the right foot to release: roll within 3° of −2.8°** (`START_ROLL_DEG`,
  2026-11-28). With no ankle roll, the robot holding the start pose rests on one
  flat sole. The gait lifts the LEFT foot first and starts (and trained) with the
  RIGHT sole flat at −2.8°; every hold 2026-11-26..28 rested on the left foot
  (+0.9…+4.4°, IMU and leg kinematics agreeing within 0.8°). The left foot stayed
  loaded, dragged, the swing hip stalled at −9° of −21°, and the robot fell
  forward before the knee lifted. The hold message says which way to tip it.
- **Both feet must be down to release** (2026-11-25). The gait's first move out of
  phase 0.95 lifts the left foot; a release on the left foot alone (the right
  switch open all hold) left nothing under the robot, and it rolled 8→16° in 0.9 s.
  The estimator check alone allowed it, since one foot is enough for OK.
- **Ankles get a 10° pose tolerance for release** (`ANKLE_POSE_TOL_RAD`, 2026-11-24);
  every other joint keeps 5°. The trained ankle gains are soft and the floor sets
  the ankle: holding the start pose, body weight pushed the right ankle 8.4° off,
  and WALK could never be released.

Thresholds otherwise unchanged: `POSE_TOL_RAD` (5°), `START_WINDOW`, the tilt and
height limits.

- **`foot_z` is measured from the lower foot** (2026-11-29, `frame()`): the
  network gets `foot_z - min(foot_z)`, so the lower foot reads 0. Training's
  `foot_z` is each sole's height above the floor; the board's is its height in
  the estimator's world, whose ground drifts with every step, because absolute
  height is unobservable. In the training simulator, the firmware estimator's
  stance foot read 7 cm under the floor after 6 s, and the policy fell within
  2.3 s even with perfect contact sensing. `pelvis_z` was already measured from
  the lower foot here (`pelvis_z - min(foot_z)`), so the drift now cancels out
  of both. What is left is leg kinematics and the filter's tilt, good to
  millimetres. Cost against training: when the foot rocks onto its heel or toe,
  the lower sole centre sits a few mm up and now reads 0.
  `test_a_drifted_ground_reads_as_the_same_robot`. Works with the old firmware
  too; no flash needed.
- **The lower foot reads 5 mm, and a foot on the floor is in contact**
  (2026-11-30, `frame()`, `FLOOR_OFFSET_M`, `CONTACT_HEIGHT_M`). Two more
  differences from training, both found with `estimator_loop.py`'s method
  (96 paired starts, 10 s each, the robot's measured IMU noise, firmware
  estimator with the gyro-only glitch filter):
  - *Floor.* Training's floor meets a sole at its lowest corner and its
    `foot_z` is the sole's centre; a foot is rarely flat, so the lower sole
    centre sat a median 4 mm up, where the line above made it exactly 0. Lower
    foot at 0: 6.0 s walked on average; 3 mm 7.1; **5 mm 7.6**; 10 mm 7.2;
    20 mm 4.7. Measuring from the lower foot's lowest corner (from the foot's
    tilt) walked 8.0 s, but only with the simulator's true foot angles; on the
    robot they come from leg zeros that disagreed by up to 5° in the recorded
    walks, about 1.8 mm of corner height per degree. A constant until the leg
    zeros are measured.
  - *Contact.* Training's flag is "any part of the sole touches"; the board's
    is one switch at the centre of the sole, and both switches were open for
    37–79% of every walk recorded 2026-11-23…27. `contact` is now the switch,
    or 1 for a foot within 8 mm of the lower foot, so the lower foot always
    reads down. A closed switch is always believed. Switch alone 6.0 s; switch
    or within 8 mm 8.5 s; **both changes 8.9 s, 67 of 96 starts the full 10 s**;
    everything true 9.7 s.

  `pelvis_z` and `Guards` are untouched: training's height was already from the
  lower sole centre, and arming and release still read the raw switches
  ("both feet must be down"). `closed_loop_check.py`'s `check_obs` compares with
  training's own observation, so it now reports these two differences on
  purpose. `test_the_lower_foot_reads_where_training_s_did`,
  `test_contact_is_the_switch_or_a_foot_on_the_floor`. No flash needed.

### `rl_policy_node.py`

- **Timing log** (2026-11-27): one CSV row per policy action while walking
  (`policy_timing_*.csv` in `~/zeus_logs`, parameter `timing_dir`, empty turns
  it off) - the board tick of the state used, when it arrived, inference start
  and end, publish time. Logging only: no change to what the policy sees or
  sends. `zeus_link latency_report` reads it with the flight recording.

**Starting from a standing robot (soft start).** (`3ce6af5`)

1. The arm guards pass, and the node sends `enable` + `hold` with zero residual.
2. The board ramps every joint over 3 s to the gait's start pose and holds it,
   with the gait clock frozen.
3. When the board reports HOLD and the release guards pass, the node clears
   `hold`. The stride starts from the held phase and the policy engages.

New parameter `release` (default true). Set false, it stops after step 2:
armed, holding the start pose, not walking.

**Operator interface.** (`c843fe9`, `5dd1fb4`)

| service (`std_srvs/Trigger`) | does |
|---|---|
| `zeus/commander/start` | arm into the hold (not walking) |
| `zeus/commander/walk` | release into the gait; accepted only in mode `ready` |
| `zeus/commander/stop` | enable off. Also the acknowledgement that clears a fall latch |
| `zeus/commander/return` | from **anywhere** (since 2026-11-24: walking, holding, stopped, after a fall): ramp every joint back to 0 over 3 s and hold. Out of the gait it starts from the measured pose; it clears a fall latch |

Plus `zeus/commander_status`: JSON at 10 Hz with mode, blockers, stop reason
and residual peak. The browser GUI uses these; it never publishes commands
itself.

**Stored gait only** (2026-12-04, the builder's call). Two more services, and
two GUI buttons (GAIT HOLD, GAIT WALK), that run the board's stored gait with
**no network and none of the guards**: no feet-down, start-roll, pose, phase
window, estimator-OK, stride-clock, training-gait or health check. The point is
to see what the gait does on its own, which the guards made impossible.

| service (`std_srvs/Trigger`) | does |
|---|---|
| `zeus/commander/gait_hold` | arm into the hold, no guards. Refused only while something else runs |
| `zeus/commander/gait_walk` | zero residual, HOLD clear: from any hold (this one's, or the policy's whatever its guards say), or straight from idle, where the board ramps into the running stride over 3 s |

It stops at **torso tilt > `gait_tilt_stop_deg`** (default the policy's own
`tilt_stop`, 20°, from the board's estimator), latched like a policy fall until
STOP. Also kept: the jammed-joint stop, the stale-state stop, and a stop on a
board fault (the board ignores enable until it sees enable false). The one
thing refused is a tilt stop that cannot see: an IMU health fault, or the
estimator not running (its quaternion then reads level whatever the robot
does) - `zeus_link.precheck.tilt_stop_blind`. The base-height test of
`Guards.fallen` is not used: it needs the policy's model.

**Nothing the policy sees or does is changed by this**: `run_policy()`,
`stage()` and the guards are untouched, and START / WALK / BACK TO STANDING
behave as before. START is refused while the stored gait owns the robot, and
WALK on a gait-only hold.

**Behaviour changes worth knowing:**

| | Vedant's version | now | why |
|---|---|---|---|
| State older than 20 ms | disengage | **repeat the last command** | a 20 ms DDS gap under load dropped the robot out of its ramp; the board's own link watchdog is 200 ms |
| State older than 100 ms | (n/a) | **halt, and stay halted** until START | a tenth of a second blind is not a hiccup |
| After a fall | latched until the **node restarts** | latched until **STOP**, then START | an operator acknowledges it from the GUI |
| A joint jams | (n/a) | **halt**: any hip or knee >20° from its command and moving <5°/s for 0.3 s (ankles excluded) | 2026-11-24: the right knee jammed mid-stride and every later run pushed 36–75 Nm into it. Worst normal error on the first walk was 18°, and only while moving. `zeus_link.precheck.JamWatch` |
| Any stop | `disengage()` | `halt()`: enable stays **off**, nothing re-arms on its own | the node used to re-arm itself after a stop |
| Shutdown | publish enable false | same, tolerating a dead ROS context on Ctrl-C | an exception on exit hid whether the stand-down went out |

Unchanged inside `run_policy()`: the 50 Hz decimation, `adapter.frame` →
`adapter.stack` → `policy.act` → `filter.command`, the clip to
`RESIDUAL_LIMIT_RAD`, and `dry_run` sending zero. (A released dry run therefore
walks the stored gait alone. That isn't a change, but the docstring now says
it.)

An ankle-zero pre-check was added (`814ebec`) and later removed (`1fbeb43`):
the robot can't always stand on flat feet to satisfy it. The link node now
zeroes the ankles when it starts, and on demand.

### Tests, packaging, README

- `test_obs_adapter.py`: tests for the arm/release split, the frozen clock, and
  the float32 start phase; and (2026-11-30) the 5 mm floor and the contact flag.
- `README.md` (2026-11-30): the adapter paragraph says what it does to foot
  heights and contact, and gives the 8-joint frame (53 values, 159 inputs); it
  still said 61 and 183, for ten joints.
- `e2e_policy.py`: soft start, hold, release, and ankle cases against
  `fake_board`.
- `setup.py`, `package.xml`, `README.md`: back to protocol v9 defaults and the
  8-joint bundle (`b7679de`); `std_srvs` dependency (`c843fe9`).
- `sim_check/estimator_loop.py` (2026-11-29): the policy in its own training
  simulator, acting on the **firmware estimator's** output (built from a
  `stm32_zeuss` checkout) rather than the simulator's truth, with training's
  domain randomisation on. This is how the two estimator faults below were
  found and measured. Over 8 starts: truth 8/8 walked 10 s; estimator with
  centre switch 0/8 (mean 2.7 s) before, 4/8 (mean 7.5 s) after; truth with
  only the policy's contact input from a centre switch 3/8 (mean 7.0 s).

---

## Changes outside the package that change what the network sees

None of these touch Vedant's code, but each one changes the observation or the
PD the policy acts through. These are the ones that matter for sim-to-real.

| # | change | effect on the policy | where |
|---|---|---|---|
| 1 | **Board holds at phase 0.95** (0.0 originally; 0.15 and 0.10 tried on 2026-11-24 and reverted the same evening) | the policy starts at 0.95, inside its start window. The ramp to the start pose happens under load, and the soft trained ankles cannot push the body forward: the more ankle bend a pose asks for, the further the robot sits back (0.95: −8/−6° ankles, ~6° back; 0.15: 12–19° back; 0.10: toppled). `sim_check` walks 20 s from rest at 0.95 (tilt p95 5.2°) | `stm32_zeuss` `soft_start.h` |
| 2 | **Right-leg spring encoder signs flipped to −1** (measured 2026-11-23) | `spring_angle` for the right hip and knee had the wrong sign until now | `robot_config.c` `g_spring_enc` |
| 3 | **Estimator fixed**: double precision, garbled-IMU-sample rejection, contact updates on every drive frame | `quat`, `vel_hdg`, `pelvis_z` were drifting to metres per second while standing; now about 0.006 m/s rms | `fusion.c`, `inekf.c`, `lie_group.h` |
| 4 | **Estimator signed off 2026-11-23** (`ROBOT_CONFIG_CALIBRATED 1`) | `fused_valid` now reaches OK once converged, so `arm_blockers` can pass; before this, the policy could never arm | `robot_config.h` |
| 5 | **Drives forced to position control + passthrough on every arm.** Seven of eight drives had velocity or pos-filter modes saved | the trained PD now actually runs on every joint; before, four joints ignored the position target | `act_odrive.c` |
| 6 | **Drive gains = the trained PD**, no integrator: hip/knee KP 150 KD 12, hip roll KP 60 KD 4, ankle KP 30 KD 1.2 | matches training | `robot_config.c` `g_drive_gains` |
| 7 | **Measured gearbox friction:** hip pitch needs more than 12 Nm to move; the training model has 0.05 Nm on every joint | on the first walk the hips stalled 7–10° short of every peak. **Partly compensated since 2026-11-24**: see row 12 | observed 2026-11-23 |
| 8 | **The hold has no torque feed-forward** (as on the first walk). Tried on 2026-11-24 (the gait's torque at the start phase) and switched off the same day: those are mid-stride torques for a particular stance foot, and at phase 0.10 the −13.2 Nm right hip roll shoved the unloaded right leg 9° off its target, so WALK could never release | the start pose sags under weight until release; the gait's torque arrives with the gait | `soft_start.h` `SOFT_HOLD_TAU_SCALE` 0 |
| 13 | **IMU level correction: the board is rolled 8.81° on the torso** — superseded by row 17 (measured 2026-11-24: gravity read 8.7–9.0° of roll on six occasions at the zero pose, both feet down, robot confirmed straight) | `quat`, `gyro` and the estimator now read 0° roll on a straight robot. Before, the policy would have seen a constant 9° sideways tilt (sim tolerance: ±3° of IMU mount error) and the tilt guard started every run 9° into its 20° | `robot_config.c` `g_imu_mount_R`, `g_imu_mount_q` |
| 14 | **Drive position glitch rejection** (2026-11-25): a position frame further from the last good one than its own velocity allows (+2°) is dropped and the last good value kept; 5 in a row are believed | after a rewiring the left knee's encoder read single-frame spikes of −29…+66° (10,000 in ten minutes) while the frame's velocity stayed smooth; the policy was seeing them at 50 Hz | `act_odrive.c` `pos_believable` |
| 15 | **Free ankles in the hold** (2026-11-25) — **OFF again since 2026-11-25** (`222dde6`, `SOFT_HOLD_ANKLES_FREE` 0; the ankles hold the start pose): while holding the start pose the ankles' target follows their measured angle, so they have no stiffness (damping only) and the feet settle flat; WALK drives them to the gait again | the policy starts with the ankles where the floor put them, up to 10° from the start pose (the release check's ankle tolerance), instead of fighting the floor and lifting the front foot | `soft_start.h` `SOFT_HOLD_ANKLES_FREE` |
| 16 | **Encoder `max_error_rate` 0.7 on every drive**, saved 2026-11-25 (was 0.005 / 0.2 / 0.3 / 0.9, mixed) | a burst of bad encoder reads no longer makes a drive declare its encoder lost (0x8) mid-run; bad reads that pass are caught by row 14 | drive config, `test_can_cfg.c` `CANCFG_FIX_ERROR_RATE` |
| 9 | **Protocol v12** | same bytes as v9; the 44-float policy block is unchanged | `link_proto.h` |
| 10 | **Ankle drive `vel_limit` 10 → 40 turn/s** (saved on both ankle drives 2026-11-24) | on the first walk the drive's velocity clamp cut the ankle PD: the left ankle sat 25–31° off its target. The trained ankle PD has no velocity limit, so this moves the real ankle closer to training. Hips and knees stay at 10 | ODrive config, written by `test_can_cfg.c` `CANCFG_FIX_ANKLE_VEL` |
| 12 | **Friction feed-forward on hip pitch 9 Nm, knee 4 Nm, hip roll 1.5 Nm** — **OFF again since 2026-11-25** (`stm32_zeuss` `222dde6`, back to the first walk's configuration; all `g_friction_ff_nm` 0) (output side, in the direction of the commanded velocity, smooth sign with v0 = 0.01 turn/s) | cancels about 60% of the gearbox friction measured on the first walk (hip pitch 15.5 Nm, against 0.05 Nm in training), so the joints act closer to the model the policy trained in. KP/KD unchanged | `robot_config.c` `g_friction_ff_nm`, `app.c` |
| 11 | **Contact = foot switch only.** A pressed switch means that foot is in contact; there is no spring- or force-based contact detection | `fused_valid` (and so arm/release) needs at least one switch pressed. A foot resting on its toe or heel reads open, because the switch is at the centre of the sole | `contact.c`, `fusion.c` |
| 17 | **IMU mount measured in full** (2026-11-26, `stm32_zeuss` `11cc821`): built from two positions, standing straight and tipped forward on flat feet, instead of roll-only corrections. Chip X left, Y back (as marked), tilted about 15°: 6.2° from the table the walks of 2026-11-24…26 used, mostly pitch that was never corrected | `quat`, `gyro`, `imu_accel` and the estimator now agree with the leg kinematics within about 2° held still (forward tilt: IMU +11.75°, legs +13.3/+15.1°). The walks before saw a few degrees of pitch error (sim tolerance ±3°) | `robot_config.c` `g_imu_mount_R`, `g_imu_mount_q` |
| 18 | **Right ankle drive direction reversed** (2026-11-26, `11cc821`): `g_joint_dir` −1, was +1. Measured on its load-side encoder, never re-measured after the drive moved to its motor encoder on 2026-11-22 | **every walk from 2026-11-22 to 2026-11-26 drove the right ankle as the mirror of the policy's command**: toes up when it asked for down, with the reading mirrored to match, so the observation looked like perfect tracking. Found by rocking the robot on flat feet with the ankles backdriven: the ankles read opposite signs; after the fix both read together (−13.7 / −15.1° tipped forward) | `robot_config.c` `g_joint_dir` |
| 19 | **TEMPORARY IMU offset, 9.1°** — superseded by row 20 (2026-11-27, `stm32_zeuss` after `11cc821`): the IMU board is loose on its mount (roll moved 0.3 → 7.45° in minutes with the legs still). Row 17's table turned so the builder's upright reads vertical | the policy's tilt observation is only right while the board stays where it was; it can shift with handling or impacts. **Fix the mount and re-measure (two positions) before trusting any run** | `robot_config.c` `g_imu_mount_R` |
| 20 | **IMU re-mounted rigidly and measured** (2026-11-28, `stm32_zeuss` after `0737ed9`): chip X right, Y forward, Z up, from two held positions (straight; tipped forward on flat feet) with the flashed table undone | straight reads 0.0/0.0°, a 15.9° forward tilt reads +15.9° pitch and 0.0° roll; the legs agree within 1.3°. **The previous table would have read a forward lean as backward** for this mount. The release tilt limit (row in the soft-start section, temporarily 15°) can go back to 3° once a walk confirms the mount holds | `robot_config.c` `g_imu_mount_R`, `g_imu_mount_q` |
| 24 | **New hard-coded gait for the new model** (2026-12-05, `Zeus_hardcoded_gait_4dec.xlsx`): stride 0.828 s, 10.5 mm foot lift, hold pose (right/left) ≈ hip pitch −10/−7°, knees 26/28°, ankles −11/−15°, hip roll −3/+1°. Replaces row 22's table as the firmware default | none for the network (it is not run on this model, row 23). GAIT HOLD / GAIT WALK walk this table | `stm32_zeuss` `tools/model/hardcoded_gait.xlsx`, `Appli/App/gait/hardcoded/` |
| 23 | **New CAD model** (2026-12-05, Lower_4Dec export; `zeus_description`, `stm32_zeuss` kinematics). Torso: a new plate the hips bolt to, a PDB base and one more part; 9.917 → 10.279 kg, centre of mass 13.7 mm higher. Hips 1.2 mm further apart each side; the rest of each leg unchanged to 0.1 mm | **`z1_softland_tol05` was trained on the previous model and is not to be run on this one** (builder's call). Nothing in the policy package was changed for it; its `zeus.xml` is still the old model. A policy trained on the new URDF replaces it | `zeus_description/urdf/zeus.urdf`, `stm32_zeuss` `zeus_kinematics_model.h` |
| 22 | **The board's DEFAULT stored gait is no longer the policy's** (2026-12-04, `stm32_zeuss` `a3bd4e8`). Firmware now carries two tables and builds one with `NEXUS_GAIT`: `hardcoded` (default), the mechanical lead's designed "controlled fall" gait from `Zeus_hardcoded_gait.xlsx`, stride 0.539 s, hold pose ≈ hips −11/−13°, knees 22°, ankles −9/−12°; or `rl`, the policy's own 1.857507 s stride, unchanged to the bit | **the policy cannot run on the default build**: `arm_blockers` refuses with "stored gait is not the training gait" and the stride clock is 3.4× too fast. That is by design: the hard-coded gait is walked with GAIT HOLD / GAIT WALK (zero residual). For the policy, build with `NEXUS_GAIT=rl`; its boot banner says `APPLI: stored gait rl z1_softland_tol05 v0.30` | `stm32_zeuss` `Appli/CMakeLists.txt` `NEXUS_GAIT`, `Appli/App/gait/` |
| 21 | **IMU glitch filter: gyro only, and nothing thrown away** (2026-11-29, `stm32_zeuss` `fusion.c`). It used to hold any sample stepping more than 0.4 rad/s or 3 m/s² from the last one believed, and propagate the old sample in its place; tuned on a robot standing still. Now only a gyro sample that leaps more than 0.4 rad/s **and** comes straight back on the next sample is a glitch, smoothed to the midpoint of its neighbours. Every sample is integrated, a leap 2.5 ms late. At most one prediction per tick (the loop budget). Also: gravity added to the gyro-bias coupling terms in `inekf.c` (small) | **`vel_hdg` was wrong while walking.** Every foot strike steps the accelerometer by more than 3 m/s². The old filter dropped 61% of a test foot strike, and in simulation the policy's velocity was off by 0.13 m/s median; it is now 0.02. On the recorded runs, real gyro glitches are still caught, about 1 sample in 11,000 standing. Policy on the estimator, centre switches, 8 randomised starts: mean survival 2.7 → 7.5 s (truth: 10 s) | `fusion.c` `IMU_GYRO_STEP`, `imu_take_one`; `inekf.c` |

---

## Commits in `zeus_control_interface/` since the baseline

| commit | date | change |
|---|---|---|
| `b7679de` | 2026-11-06 | back to protocol v9; default bundle is the 8-joint policy |
| `3ce6af5` | 2026-11-22 | soft start: arm into a hold, ramp, release; arm/release guard split |
| `814ebec` | 2026-11-22 | ankle-zero pre-check (removed later) |
| `c843fe9` | 2026-11-22 | operator services and status topic for the GUI |
| `5dd1fb4` | 2026-11-22 | BACK TO STANDING (`zeus/commander/return`) |
| `a0461a4` | 2026-11-22 | test update for ankles zeroed at link start |
| `aa48140` | 2026-11-23 | BACK TO STANDING goes to zero (log text) |
| `1fbeb43` | 2026-11-23 | ankle-zero pre-check removed |
| `15d3b07` | 2026-11-23 | start window accepts the board's float32 0.95 |
| `f6f0759` | 2026-11-29 | `foot_z` from the lower foot; `sim_check/estimator_loop.py` |
| `7b5ee4a` | 2026-11-30 | lower foot reads 5 mm; `contact` from the switch or the foot's height |
| `4428da6` | 2026-12-04 | stored gait only: `gait_hold` / `gait_walk`, no guards, tilt stop |
| `a58894f` | 2026-12-04 | the training-gait refusal names GAIT HOLD / GAIT WALK and `NEXUS_GAIT=rl` |
