"""
sim_check/run_sim_check.py -- the deployed code (ObsAdapter + Policy, the node's 250/50 Hz loop
and residual) in the loop with the policy's own MuJoCo model, through a FAKE BOARD in policy mode
that reports the robot the way the real one does:

  * the IMU's height and heading-frame velocity, the joints in the board's own convention,
  * foot heights in the estimator's world and ONE centre switch per foot (sim_env.py),
  * the standing pose as ref_angle, and the published residual added to it, like the STM32.

Pass = every run walks as in training, and the board's resulting target equals the policy's q*.

    PY=~/simvenv/bin/python
    $PY zeus_control_interface/sim_check/run_sim_check.py [--seconds 20] [--runs 6]
"""
import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import sim_env                                                          # noqa: E402
from zeus_control_interface import config as C                         # noqa: E402
from zeus_control_interface.obs_adapter import ObsAdapter               # noqa: E402
from zeus_control_interface.policy_runtime import Policy                # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--env-dir", default="", help="folder with zeus_pure_env.py and biped_sim.xml "
                "(default: the bundle's own source/)")
ap.add_argument("--seconds", type=float, default=20.0)
ap.add_argument("--runs", type=int, default=6, help="seeds; odd ones with randomised physics")
a = ap.parse_args()
Z = sim_env.load_env_module(a.env_dir)

pol = Policy(os.path.join(sim_env.PKG, C.POLICY_DIR))
ad = ObsAdapter(pol)
inject = {"q": pol.stand.copy()}
Z.action_to_target = lambda a_f: inject["q"]       # the env's PD tracks exactly what the board commands

ok = True
for seed in range(a.runs):
    env = Z.ZeusPureEnv(v_cmd=C.V_CMD, randomize=bool(seed % 2))
    env.reset(seed=seed)
    d = env.data
    x0 = d.qpos[0]
    ad.arm(d.qpos[3:7].copy())
    q_t = pol.stand.copy()
    worst, fell, contact_agree, n = 0.0, False, 0, 0
    for k in range(int(a.seconds * C.LOOP_HZ)):
        # the env's own clock: 0 at the start without randomisation, as the board's is at WALK;
        # a random start with it, as training saw
        st = sim_env.fake_board_state(env, ad, C.BOARD_STAND_RAD, (env.t / C.GAIT_PERIOD_S) % 1.0)
        if k % C.POLICY_DECIMATION == 0:
            o = ad.build(st)
            if o is None:
                fell = True
                break
            contact_agree += int(np.array_equal(o[33:35] > 0.5, np.array(env._contacts()) > 0.5))
            n += 1
            q_t = pol.step(o)
        res = ad.residual(q_t, st["ref_angle"])
        board_target = st["ref_angle"] + res                           # what the STM32 tracks
        q_cmd = ad.joints_to_sim(board_target)
        worst = max(worst, float(np.abs(q_cmd - q_t).max()))
        inject["q"] = q_cmd
        if k % C.POLICY_DECIMATION == C.POLICY_DECIMATION - 1:          # sim advances 20 ms per step
            _, _, term, _, info = env.step(np.zeros(Z.NJ))
            if term:
                fell = True
                break
    dist = d.qpos[0] - x0
    good = (not fell) and dist > 0.8 * C.V_CMD * a.seconds and worst < 1e-9
    ok &= good
    print(f"[sim_check] seed {seed}{' randomised' if seed % 2 else ''}: {env.t:.1f} s"
          f"{' FELL' if fell else ''}, {dist:.2f} m ({dist / max(env.t, 1e-9):.3f} m/s); "
          f"contact as training {100 * contact_agree / max(n, 1):.0f}%; "
          f"board target vs q* {worst:.1e} rad - {'ok' if good else 'FAIL'}")
print("[sim_check] PASS" if ok else "[sim_check] FAIL")
sys.exit(0 if ok else 1)
