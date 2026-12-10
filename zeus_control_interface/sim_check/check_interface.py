"""
check_interface.py -- the software team's interface checks (their test/test_interface.py), on the
adapter as deployed. Runs on any machine with numpy + mujoco + gymnasium; no ROS:

    PY=~/simvenv/bin/python
    $PY zeus_control_interface/sim_check/check_interface.py

  1. the numpy runtime reproduces the training code's golden cases
  2. the adapter's observation equals the training env's, along a real rollout, on everything the
     board measures exactly - gravity, angular velocity, joints, clock, velocity - and on the two
     it measures its own way, height and contact, it stays within what those ways allow:
       height   from the LOWER FOOT's sole centre, not the floor: off by that point's height
                above the floor, a few mm when the foot rocks
       contact  one centre switch per foot, or a foot within 8 mm of the lower one -
                reported, not asserted, on these random actions (see below)
  3. residual + ref_angle = the policy's target, for any ref_angle; board <-> sim round-trips

pytest does not collect this (it is not in test/, and needs MuJoCo); test/ holds the numpy-only
versions of 1 and 3 that CI runs.
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_env                                                          # noqa: E402
from zeus_control_interface import config as C                         # noqa: E402
from zeus_control_interface.obs_adapter import ObsAdapter               # noqa: E402
from zeus_control_interface.policy_runtime import Policy                # noqa: E402


def check_golden(pol, bundle):
    g = np.load(os.path.join(bundle, "golden.npz"))
    e = max(np.abs(pol.act(o) - y).max() for o, y in zip(g["raw_obs"], g["action"]))
    e2 = max(np.abs(pol.target(af) - q).max() for af, q in zip(g["action_filtered"], g["joint_target"]))
    assert e < 1e-4 and e2 < 1e-9, (e, e2)
    print(f"  golden: action err {e:.1e}, target err {e2:.1e}  OK")


def check_obs_matches_env(Z, pol):
    ad = ObsAdapter(pol)
    env = Z.ZeusPureEnv(v_cmd=C.V_CMD, randomize=False)
    env.reset(seed=0)
    d = env.data
    ad.arm(d.qpos[3:7].copy())
    rng = np.random.default_rng(0)
    exact = np.r_[0:22, 30:33, 36:38]           # all but previous action, contact, height
    worst, worst_h, agree, n = 0.0, 0.0, 0, 0
    for _ in range(200):
        o_env, *_ = env.step(np.clip(rng.normal(0, 0.3, Z.NJ), -1, 1))
        st = sim_env.fake_board_state(env, ad, C.BOARD_STAND_RAD, (env.t / C.GAIT_PERIOD_S) % 1.0)
        o_ad = ad.build(st)
        worst = max(worst, float(np.abs(o_ad[exact] - o_env[exact]).max()))
        lower = float(np.min(sim_env.sole_bottoms(env)[:, 2]))      # the lower sole centre's height
        worst_h = max(worst_h, abs((o_env[35] - o_ad[35]) - lower))
        agree += int(np.array_equal(o_ad[33:35] > 0.5, o_env[33:35] > 0.5))
        n += 1
        if env.data.qpos[2] < Z.FALL_Z:
            break
    assert worst < 1e-5, worst
    assert worst_h < 1e-6, worst_h
    # Contact is reported, not asserted: these are RANDOM actions, a robot flailing rather than
    # walking, where an 8 mm rule and a centre switch disagree with training most. Walking -
    # run_sim_check.py - is where it counts, and agrees on 91-94% of steps (2026-12-10).
    print(f"  adapter obs vs training env obs: max err {worst:.1e} on what the board measures "
          f"exactly; height off by exactly the lower sole centre's height (err {worst_h:.1e}); "
          f"contact as training on {100 * agree / n:.0f}% of a random rollout's steps  OK")


def check_residual(pol):
    ad = ObsAdapter(pol)
    rng = np.random.default_rng(1)
    for _ in range(100):
        q = rng.normal(0, 0.5, 8)
        ref = rng.normal(0, 0.5, 8)
        assert np.allclose(ad.joints_to_sim(ref + ad.residual(q, ref)), q)
        assert np.allclose(ad.joints_to_sim(ad.joints_to_board(q, 8)), q)
    print("  residual + ref_angle = q*, mapping round-trips  OK")


if __name__ == "__main__":
    bundle = os.path.join(sim_env.PKG, C.POLICY_DIR)
    pol = Policy(bundle)
    check_golden(pol, bundle)
    check_obs_matches_env(sim_env.load_env_module(), pol)
    check_residual(pol)
    print("all passed")
