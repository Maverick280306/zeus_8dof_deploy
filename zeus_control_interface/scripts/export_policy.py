"""
export_policy.py -- trained run -> deployable policy bundle (plain numpy, no torch needed to run it).

    python export_policy.py --run-dir runs/lower_mirror_v1 --out policy/lower_mirror_v1

Writes <out>/:
  policy.npz      actor network weights (W0, b0, W1, b1, ...; activation ELU, linear output layer)
                  + the frozen observation normaliser (obs_mean, obs_std, obs_clip)
                  + everything action_to_target() needs (stand_qpos, q_lo, t_hi) and the action
                  filter coefficient (action_alpha)
  golden.npz      reference cases from real rollouts: raw observation -> action (network output)
                  -> filtered action -> joint target, computed with the TRAINING code (torch +
                  the env).  Any runtime on the robot must reproduce these to ~1e-5.
  manifest.json   what the robot must feed in and do with the output: observation layout with
                  units, action meaning, filter, PD gains, torque/speed limits, joint names, the
                  joint sign flips relative to the CAD, control rates, provenance and checksums
  source/         the exact env, model and training files the policy was trained with
  policy_runtime_ref.py
                  a ~60-line numpy reference runtime (Policy.act, Policy.step) that this script
                  verifies against golden.npz before finishing

This is for the PURE-RL policies trained here (zeus_pure_env.py): the network outputs absolute
joint-position targets (via action_to_target), not a residual on a stored gait.  A robot stack
built for residual policies (stored gait + correction) cannot run it without changing its
interface -- see manifest.json "interface".
"""
import argparse
import hashlib
import json
import os
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

RUNTIME_REF = '''"""
policy_runtime_ref.py -- reference runtime for a bundle made by export_policy.py (numpy only).

    pol = Policy("policy/lower_mirror_v1")
    pol.reset()                       # at arming: filter state = 0 (= standing pose command)
    q_target = pol.step(raw_obs)      # every 20 ms (50 Hz); raw_obs as in manifest.json
    # then run the PD loop at 1 kHz: tau = KP (q_target - q) - KD dq, clipped (manifest "pd")

raw_obs MUST contain, in its "previous action" slot, the FILTERED action from the last step
(pol.prev), exactly as in training -- use pol.build_obs(...) or fill it from pol.prev.
"""
import json, os
import numpy as np


class Policy:
    def __init__(self, bundle_dir):
        p = np.load(os.path.join(bundle_dir, "policy.npz"))
        self.W = [p[f"W{i}"] for i in range(int(p["n_layers"]))]
        self.b = [p[f"b{i}"] for i in range(int(p["n_layers"]))]
        self.mean, self.std, self.clip = p["obs_mean"], p["obs_std"], float(p["obs_clip"])
        self.stand, self.q_lo, self.t_hi = p["stand_qpos"], p["q_lo"], p["t_hi"]
        self.alpha = float(p["action_alpha"])
        self.manifest = json.load(open(os.path.join(bundle_dir, "manifest.json")))
        self.prev = np.zeros(self.W[-1].shape[0])

    def reset(self):
        self.prev[:] = 0.0

    def act(self, raw_obs):
        """raw observation -> network action (deterministic mean), before clipping/filtering."""
        x = np.clip((np.asarray(raw_obs, dtype=np.float64) - self.mean) / self.std, -self.clip, self.clip)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = W @ x + b
            if i < len(self.W) - 1:
                x = np.where(x > 0, x, np.expm1(x))          # ELU
        return x

    def target(self, a_f):
        """filtered action in [-1, 1] -> joint position target, rad (training's action_to_target)."""
        return self.stand + np.where(a_f >= 0, a_f * (self.t_hi - self.stand), a_f * (self.stand - self.q_lo))

    def step(self, raw_obs):
        a = np.clip(self.act(raw_obs), -1.0, 1.0)
        a_f = self.alpha * self.prev + (1.0 - self.alpha) * a
        self.prev = a_f
        return self.target(a_f)
'''


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run-dir", required=True, help="training run folder with final.zip + final_vecnorm.pkl")
    ap.add_argument("--model", default=None, help="policy .zip (default <run-dir>/final.zip)")
    ap.add_argument("--vecnorm", default=None, help="normaliser .pkl (default <run-dir>/final_vecnorm.pkl)")
    ap.add_argument("--out", required=True, help="bundle folder to create")
    ap.add_argument("--golden-steps", type=int, default=300, help="rollout steps sampled for golden.npz")
    ap.add_argument("--v-cmd", type=float, default=0.3)
    a = ap.parse_args()

    model_path = a.model or os.path.join(a.run_dir, "final.zip")
    vn_path = a.vecnorm or os.path.join(a.run_dir, "final_vecnorm.pkl")
    for p in (model_path, vn_path):
        if not os.path.exists(p):
            sys.exit(f"[export] missing {p}")

    # torch / SB3 first, mujoco after (importing mujoco first can segfault the checkpoint load)
    import torch
    from stable_baselines3 import PPO
    from stable_baselines3.common.monitor import Monitor
    from stable_baselines3.common.vec_env import DummyVecEnv, VecNormalize
    model = PPO.load(model_path, device="cpu")
    sys.path.insert(0, os.path.join(HERE, "env"))
    import zeus_pure_env as Z

    pol = model.policy
    layers = [m for m in pol.mlp_extractor.policy_net if isinstance(m, torch.nn.Linear)] + [pol.action_net]
    acts = [type(m).__name__ for m in pol.mlp_extractor.policy_net if not isinstance(m, torch.nn.Linear)]
    if any(x != "ELU" for x in acts):
        sys.exit(f"[export] expected ELU activations, found {acts}")
    if getattr(pol, "squash_output", False):
        sys.exit("[export] squashed (tanh) policies are not supported")

    venv = VecNormalize.load(vn_path, DummyVecEnv([lambda: Monitor(Z.ZeusPureEnv(v_cmd=a.v_cmd, randomize=False))]))
    venv.training = False
    venv.norm_reward = False
    rms = venv.obs_rms
    obs_std = np.sqrt(rms.var + venv.epsilon)

    os.makedirs(a.out, exist_ok=True)
    arrays = dict(n_layers=np.array(len(layers)),
                  obs_mean=rms.mean.astype(np.float64), obs_std=obs_std.astype(np.float64),
                  obs_clip=np.array(float(venv.clip_obs)),
                  stand_qpos=Z.STAND_QPOS.astype(np.float64), q_lo=Z.Q_LO.astype(np.float64),
                  t_hi=np.asarray(getattr(Z, "T_HI", Z.Q_HI), dtype=np.float64),
                  action_alpha=np.array(float(getattr(Z, "ACTION_ALPHA", 0.0))))
    for i, lin in enumerate(layers):
        arrays[f"W{i}"] = lin.weight.detach().cpu().numpy().astype(np.float64)
        arrays[f"b{i}"] = lin.bias.detach().cpu().numpy().astype(np.float64)
    np.savez(os.path.join(a.out, "policy.npz"), **arrays)

    # ---- golden cases from a real deterministic rollout, computed with the training code ----
    env = venv.envs[0].env
    obs_n = venv.reset()
    raw, act_out, a_filt, q_tgt = [], [], [], []
    prev = np.zeros(Z.NJ)
    alpha = float(arrays["action_alpha"])
    for t in range(a.golden_steps):
        raw_o = venv.get_original_obs()[0].copy()
        with torch.no_grad():
            mu = pol.get_distribution(torch.as_tensor(obs_n, dtype=torch.float32)).distribution.mean.numpy()[0]
        a_c = np.clip(mu, -1, 1)
        a_f = alpha * prev + (1 - alpha) * a_c
        raw.append(raw_o); act_out.append(mu); a_filt.append(a_f); q_tgt.append(Z.action_to_target(a_f))
        prev = a_f
        obs_n, _, done, _ = venv.step(mu[None])
        if done[0]:
            prev = np.zeros(Z.NJ)
    np.savez(os.path.join(a.out, "golden.npz"), raw_obs=np.array(raw), action=np.array(act_out),
             action_filtered=np.array(a_filt), joint_target=np.array(q_tgt))

    # ---- source snapshot ----
    src = os.path.join(a.out, "source")
    os.makedirs(src, exist_ok=True)
    for f in ("env/zeus_pure_env.py", "env/biped_sim.xml", "env/biped.xml", "train.py", "mirror_ppo.py",
              "convert_lower.py", "Lower_4Dec.urdf"):
        p = os.path.join(HERE, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(src, os.path.basename(p)))
    for f in ("config.json", "status.json"):
        p = os.path.join(a.run_dir, f)
        if os.path.exists(p):
            shutil.copy(p, os.path.join(src, "run_" + f))
    with open(os.path.join(a.out, "policy_runtime_ref.py"), "w") as f:
        f.write(RUNTIME_REF)

    # ---- manifest ----
    NJ, j = Z.NJ, 6 + 3 * Z.NJ
    jn = list(Z.JOINT_NAMES)
    obs_layout = [
        {"slice": [0, 3], "field": "projected_gravity", "units": "unit vector, body frame (gravity direction (0,0,-1) seen from the torso)"},
        {"slice": [3, 6], "field": "base_angular_velocity", "units": "rad/s, body frame (roll, pitch, yaw rates)"},
        {"slice": [6, 6 + NJ], "field": "joint_pos", "units": "rad, sim sign convention", "joints": jn},
        {"slice": [6 + NJ, 6 + 2 * NJ], "field": "joint_vel", "units": "rad/s", "joints": jn},
        {"slice": [6 + 2 * NJ, j], "field": "previous_action_filtered", "units": "[-1, 1], the filter state a_f from the previous step"},
        {"slice": [j, j + 1], "field": "v_cmd", "units": "m/s commanded forward speed"},
        {"slice": [j + 1, j + 3], "field": "phase_sin_cos", "units": f"sin, cos of 2 pi t / {Z.GAIT_PERIOD} s gait clock; left foot stance for phase < {Z.STANCE_FRAC}, right half a period later"},
        {"slice": [j + 3, j + 5], "field": "foot_contact", "units": "0/1 left, right"},
        {"slice": [j + 5, j + 6], "field": "base_height", "units": "m, hip centre (base origin) above the floor"},
        {"slice": [j + 6, j + 8], "field": "base_lin_vel_xy", "units": "m/s, world frame x, y (x = walking direction at start)"},
    ]
    flips = [n for n in jn if n in ("L_hip_roll_joint", "L_ankle_pitch_joint", "R_hip_pitch_joint", "R_knee_pitch_joint")]
    man = {
        "name": os.path.basename(os.path.normpath(a.out)),
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source_run": os.path.abspath(a.run_dir),
        "interface": "ABSOLUTE joint-position targets from a pure-RL policy (zeus_pure_env.py). "
                     "Not a residual on a stored gait.",
        "rates_hz": {"policy": int(round(1 / Z.CTRL_DT)), "pd": int(round(1 / Z.PHYSICS_DT))},
        "observation": {"dim": int(Z.OBS_DIM), "layout": obs_layout,
                        "normalise": "x = clip((raw - obs_mean) / obs_std, -obs_clip, obs_clip)"},
        "network": {"layers": [list(arrays[f"W{i}"].shape) for i in range(len(layers))],
                    "activation": "ELU on hidden layers, linear output", "output": "action mean, deterministic"},
        "action": {"dim": NJ, "joints": jn,
                   "post": f"a = clip(net, -1, 1); a_f = {arrays['action_alpha']:.3g} * a_f_prev + "
                           f"{1 - float(arrays['action_alpha']):.3g} * a; q_target = action_to_target(a_f)",
                   "action_to_target": "q = stand + (a_f >= 0 ? a_f * (t_hi - stand) : a_f * (stand - q_lo))",
                   "at_arming": "a_f_prev = 0 (standing pose)"},
        "pd": {"kp": dict(zip(jn, Z.KP.tolist())), "kd": dict(zip(jn, Z.KD.tolist())),
               "torque_limit_Nm": dict(zip(jn, Z.TORQUE_LIMIT.round(3).tolist())),
               "speed_limit_rad_s": dict(zip(jn, Z.VEL_LIMIT.round(3).tolist())),
               "law": "tau = KP (q_target - q) - KD dq, clipped to torque_limit; speed limit enforced"},
        "joint_signs": {"convention": "hip pitch + = leg forward; knee - = bent; ankle + = toes up; hip roll + = foot inward (both legs)",
                        "flipped_vs_cad": flips + ["R_knee_pitch_spring_joint"],
                        "note": "on flipped joints negate command and measured angle/speed between the robot and the policy"},
        "stand_qpos_rad": dict(zip(jn, Z.STAND_QPOS.tolist())),
        "safety_from_training": {"fall_tilt_deg": float(np.degrees(np.arccos(Z.FALL_UP))), "fall_base_height_m": float(Z.FALL_Z)},
        "files": {},
    }
    for f in ("policy.npz", "golden.npz", "policy_runtime_ref.py"):
        man["files"][f] = sha256(os.path.join(a.out, f))
    with open(os.path.join(a.out, "manifest.json"), "w") as f:
        json.dump(man, f, indent=1)

    # ---- verify the numpy runtime against the golden cases ----
    sys.path.insert(0, a.out)
    import importlib
    rt = importlib.import_module("policy_runtime_ref")
    P = rt.Policy(a.out)
    g = np.load(os.path.join(a.out, "golden.npz"))
    err_act = max(np.abs(P.act(o) - y).max() for o, y in zip(g["raw_obs"], g["action"]))
    err_tgt = max(np.abs(P.target(af) - q).max() for af, q in zip(g["action_filtered"], g["joint_target"]))
    print(f"[export] wrote {a.out}: {len(layers)} layers {man['network']['layers']}, obs {Z.OBS_DIM}, act {NJ}")
    print(f"[export] numpy runtime vs training code on {len(g['raw_obs'])} golden cases: "
          f"max action error {err_act:.2e}, max joint-target error {err_tgt:.2e} rad")
    if err_act > 1e-4 or err_tgt > 1e-6:
        sys.exit("[export] VERIFICATION FAILED")
    print("[export] verified")


if __name__ == "__main__":
    main()
