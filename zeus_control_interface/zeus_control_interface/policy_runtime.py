"""
policy_runtime.py -- the network in plain numpy (no torch on the Pi).

Loads a bundle written by scripts/export_policy.py (policy.npz + manifest.json) and reproduces
the training pipeline exactly:

    a   = clip(net(normalise(raw_obs)), -1, 1)
    a_f = alpha * a_f_prev + (1 - alpha) * a          # action filter, alpha = 0.5
    q*  = action_to_target(a_f)                       # absolute joint targets, sim convention

The observation's "previous action" slot must hold a_f_prev (self.prev) -- ObsAdapter does that.
test/test_policy_runtime.py checks this against golden.npz, cases computed with the training code.
"""
import json
import os

import numpy as np

from . import config as C


def bundle_dir(name: str = C.POLICY_NAME) -> str:
    """The installed share directory if there is one, else the source tree."""
    try:
        from ament_index_python.packages import get_package_share_directory
        d = os.path.join(get_package_share_directory("zeus_control_interface"), "policy", name)
        if os.path.isfile(os.path.join(d, "policy.npz")):
            return d
    except Exception:       # no ROS, or not installed: the source tree
        pass
    return os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "policy", name)


class Policy:
    def __init__(self, bundle: str = ""):
        bundle = bundle or bundle_dir()
        p = np.load(os.path.join(bundle, "policy.npz"))
        n = int(p["n_layers"])
        self.W = [p[f"W{i}"] for i in range(n)]
        self.b = [p[f"b{i}"] for i in range(n)]
        self.mean, self.std, self.clip = p["obs_mean"], p["obs_std"], float(p["obs_clip"])
        self.stand, self.q_lo, self.t_hi = p["stand_qpos"], p["q_lo"], p["t_hi"]
        self.alpha = float(p["action_alpha"])
        with open(os.path.join(bundle, "manifest.json")) as f:
            self.manifest = json.load(f)
        self.obs_dim = self.W[0].shape[1]
        self.nj = self.W[-1].shape[0]
        self.prev = np.zeros(self.nj)
        self.policy_hz = float(self.manifest["rates_hz"]["policy"])
        self.joints = [j[:-len("_joint")] for j in self.manifest["action"]["joints"]]

    def reset(self):
        """At arming: filter state = 0, i.e. the standing pose."""
        self.prev = np.zeros(self.nj)

    def act(self, raw_obs):
        x = np.clip((np.asarray(raw_obs, dtype=np.float64) - self.mean) / self.std, -self.clip, self.clip)
        for i, (W, b) in enumerate(zip(self.W, self.b)):
            x = W @ x + b
            if i < len(self.W) - 1:
                x = np.where(x > 0, x, np.expm1(x))      # ELU
        return x

    def target(self, a_f):
        return self.stand + np.where(a_f >= 0, a_f * (self.t_hi - self.stand), a_f * (self.stand - self.q_lo))

    def step(self, raw_obs):
        """One 50 Hz policy step: raw observation -> absolute joint targets (rad, sim convention)."""
        a = np.clip(self.act(raw_obs), -1.0, 1.0)
        a_f = self.alpha * self.prev + (1.0 - self.alpha) * a
        self.prev = a_f
        return self.target(a_f)
