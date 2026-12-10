"""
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
