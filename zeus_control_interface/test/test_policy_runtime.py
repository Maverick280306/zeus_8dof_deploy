"""
The numpy runtime against the training code (policy/lower_ankle_v1/golden.npz).

golden.npz holds real rollouts' observations and what the TRAINING code made of them - the
network's action, the filtered action, and the joint target - computed with torch and the env
when the bundle was exported.

What a failure here would mean on the robot: the Pi runs a different network, or a different
action filter or target mapping, than the one that learned to walk - and nothing else in the
stack could tell, because every number it produced would still look like a plausible joint angle.
"""

import os

import numpy as np
import pytest

from zeus_control_interface.policy_runtime import Policy, bundle_dir


@pytest.fixture(scope="module")
def pol():
    return Policy(bundle_dir())


def golden():
    return np.load(os.path.join(bundle_dir(), "golden.npz"))


def test_the_network_reproduces_the_training_code(pol):
    g = golden()
    worst = max(np.abs(pol.act(o) - y).max() for o, y in zip(g["raw_obs"], g["action"]))
    assert worst < 1e-4, worst


def test_the_target_mapping_reproduces_the_training_code(pol):
    g = golden()
    worst = max(np.abs(pol.target(af) - q).max()
                for af, q in zip(g["action_filtered"], g["joint_target"]))
    assert worst < 1e-9, worst


def test_the_action_filter_is_training_s(pol):
    # a_f = 0.5 a_f_prev + 0.5 a, from rest: a step of +1 reaches half, then three quarters.
    pol.reset()
    raw = pol.mean.copy()                    # any observation will do for the filter's arithmetic
    a = np.clip(pol.act(raw), -1, 1)
    q1 = pol.step(raw)
    assert pol.prev == pytest.approx(0.5 * a)
    assert q1 == pytest.approx(pol.target(0.5 * a))
    pol.step(raw)
    assert pol.prev == pytest.approx(0.75 * a)


def test_at_rest_the_target_is_the_standing_pose(pol):
    # Arming resets the filter, and a zero filtered action IS the standing pose: hip pitch +0.2,
    # knee -0.4, ankle +0.2 (policy convention), the sole flat.
    pol.reset()
    assert pol.target(pol.prev) == pytest.approx(pol.stand)
    assert pol.stand == pytest.approx([0.2, 0.0, -0.4, 0.2, 0.2, 0.0, -0.4, 0.2])


def test_the_bundle_is_the_one_the_manifest_describes(pol):
    m = pol.manifest
    assert m["name"] == "lower_ankle_v1"
    assert pol.obs_dim == m["observation"]["dim"] == 38
    assert pol.nj == m["action"]["dim"] == 8
    assert pol.policy_hz == 50
    assert pol.alpha == 0.5
