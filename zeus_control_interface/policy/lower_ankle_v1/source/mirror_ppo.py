"""
mirror_ppo.py -- PPO with a left/right mirror-symmetry loss (stable-baselines3 2.x).

Each PPO minibatch also trains the policy to output the mirrored action for the mirrored
observation:

    L_mirror = mean || mu(M_obs(o)) - M_act(mu(o)) ||^2      (action means, both sides get gradients)
             + 0.5 * mean ( V(M_obs(o)) - V(o) )^2             (the value of a state = its mirror's)

added to the usual PPO loss with weight mirror_coef.  M_obs / M_act come from the env's
mirror_spec() (permutation + sign per entry).  Observations reach the network normalised by
VecNormalize, so the mirror is applied in raw units: un-normalise, mirror, re-normalise.

The train() below is stable-baselines3 2.x PPO.train() with the mirror term added (marked
MIRROR); everything else is unchanged.
"""
import numpy as np
import torch as th
from gymnasium import spaces
from torch.nn import functional as F
from stable_baselines3 import PPO
from stable_baselines3.common.utils import explained_variance


class MirrorPPO(PPO):
    mirror_coef = 1.0
    _mirror = None            # (obs_perm, obs_sign, act_perm, act_sign) as numpy, set by set_mirror()

    def set_mirror(self, spec, coef):
        self._mirror = tuple(np.asarray(x) for x in spec)
        self.mirror_coef = float(coef)

    def _mirror_tensors(self):
        op, os_, ap, as_ = self._mirror
        dev = self.device
        t = lambda x, dt: th.as_tensor(x, device=dev, dtype=dt)
        vn = self.get_vec_normalize_env()
        if vn is not None and vn.norm_obs:
            mean = t(vn.obs_rms.mean, th.float32)
            std = th.sqrt(t(vn.obs_rms.var, th.float32) + vn.epsilon)
            clip = float(vn.clip_obs)
        else:
            mean = std = None
            clip = None
        return t(op, th.long), t(os_, th.float32), t(ap, th.long), t(as_, th.float32), mean, std, clip

    def _mirror_obs(self, obs, mt):
        op, os_, _, _, mean, std, clip = mt
        if mean is None:
            return obs[:, op] * os_
        raw = obs * std + mean
        mraw = raw[:, op] * os_
        out = (mraw - mean) / std
        return th.clamp(out, -clip, clip)

    def train(self) -> None:
        self.policy.set_training_mode(True)
        self._update_learning_rate(self.policy.optimizer)
        clip_range = self.clip_range(self._current_progress_remaining)  # type: ignore[operator]
        if self.clip_range_vf is not None:
            clip_range_vf = self.clip_range_vf(self._current_progress_remaining)  # type: ignore[operator]

        entropy_losses = []
        pg_losses, value_losses = [], []
        clip_fractions = []
        mirror_losses = []                                                        # MIRROR
        use_mirror = self._mirror is not None and self.mirror_coef > 0            # MIRROR
        mt = self._mirror_tensors() if use_mirror else None                       # MIRROR

        continue_training = True
        for epoch in range(self.n_epochs):
            approx_kl_divs = []
            for rollout_data in self.rollout_buffer.get(self.batch_size):
                actions = rollout_data.actions
                if isinstance(self.action_space, spaces.Discrete):
                    actions = rollout_data.actions.long().flatten()

                values, log_prob, entropy = self.policy.evaluate_actions(rollout_data.observations, actions)
                values = values.flatten()
                advantages = rollout_data.advantages
                if self.normalize_advantage and len(advantages) > 1:
                    advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

                ratio = th.exp(log_prob - rollout_data.old_log_prob)
                policy_loss_1 = advantages * ratio
                policy_loss_2 = advantages * th.clamp(ratio, 1 - clip_range, 1 + clip_range)
                policy_loss = -th.min(policy_loss_1, policy_loss_2).mean()

                pg_losses.append(policy_loss.item())
                clip_fraction = th.mean((th.abs(ratio - 1) > clip_range).float()).item()
                clip_fractions.append(clip_fraction)

                if self.clip_range_vf is None:
                    values_pred = values
                else:
                    values_pred = rollout_data.old_values + th.clamp(
                        values - rollout_data.old_values, -clip_range_vf, clip_range_vf
                    )
                value_loss = F.mse_loss(rollout_data.returns, values_pred)
                value_losses.append(value_loss.item())

                if entropy is None:
                    entropy_loss = -th.mean(-log_prob)
                else:
                    entropy_loss = -th.mean(entropy)
                entropy_losses.append(entropy_loss.item())

                loss = policy_loss + self.ent_coef * entropy_loss + self.vf_coef * value_loss

                # ---- MIRROR: symmetry loss on the action mean and the value ----
                if use_mirror:
                    obs = rollout_data.observations
                    mobs = self._mirror_obs(obs, mt)
                    mu = self.policy.get_distribution(obs).distribution.mean
                    mu_m = self.policy.get_distribution(mobs).distribution.mean
                    _, _, ap, as_, _, _, _ = mt
                    act_sym = F.mse_loss(mu_m, mu[:, ap] * as_)
                    v_m = self.policy.predict_values(mobs).flatten()
                    val_sym = F.mse_loss(v_m, values)
                    mirror_loss = act_sym + 0.5 * val_sym
                    loss = loss + self.mirror_coef * mirror_loss
                    mirror_losses.append(act_sym.item())

                with th.no_grad():
                    log_ratio = log_prob - rollout_data.old_log_prob
                    approx_kl_div = th.mean((th.exp(log_ratio) - 1) - log_ratio).cpu().numpy()
                    approx_kl_divs.append(approx_kl_div)

                if self.target_kl is not None and approx_kl_div > 1.5 * self.target_kl:
                    continue_training = False
                    if self.verbose >= 1:
                        print(f"Early stopping at step {epoch} due to reaching max kl: {approx_kl_div:.2f}")
                    break

                self.policy.optimizer.zero_grad()
                loss.backward()
                th.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
                self.policy.optimizer.step()

            self._n_updates += 1
            if not continue_training:
                break

        explained_var = explained_variance(self.rollout_buffer.values.flatten(), self.rollout_buffer.returns.flatten())

        self.logger.record("train/entropy_loss", np.mean(entropy_losses))
        self.logger.record("train/policy_gradient_loss", np.mean(pg_losses))
        self.logger.record("train/value_loss", np.mean(value_losses))
        self.logger.record("train/approx_kl", np.mean(approx_kl_divs))
        self.logger.record("train/clip_fraction", np.mean(clip_fractions))
        self.logger.record("train/loss", loss.item())
        self.logger.record("train/explained_variance", explained_var)
        if mirror_losses:                                                         # MIRROR
            self.logger.record("train/mirror_loss", np.mean(mirror_losses))
        if hasattr(self.policy, "log_std"):
            self.logger.record("train/std", th.exp(self.policy.log_std).mean().item())

        self.logger.record("train/n_updates", self._n_updates, exclude="tensorboard")
        self.logger.record("train/clip_range", clip_range)
        if self.clip_range_vf is not None:
            self.logger.record("train/clip_range_vf", clip_range_vf)
