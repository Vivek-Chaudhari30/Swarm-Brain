"""MAPPO (centralized critic) and IPPO (local critic) with parameter sharing.

One actor is shared by all drones; one critic produces a value per drone. Minibatches are drawn over
world-steps ``(t, e)`` of the ``[T, E, N]`` batch and include all N drones of each world-step, so the
centralized critic can attend across the swarm; every drone sample is used exactly once per epoch, as with
minibatches over the flattened batch (architecture.md §10, M2 notes).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch
from omegaconf import DictConfig
from torch import Tensor, nn

from swarm_brain.algos.normalizers import ObsNormalizer, RunningMeanStd
from swarm_brain.algos.rollout_buffer import RolloutBuffer
from swarm_brain.envs.swarm_env import NEIGHBOUR_DIM, OBSTACLE_DIM, SELF_DIM, STATE_DIM, SwarmEnv
from swarm_brain.policy.actor import Actor
from swarm_brain.policy.critic import CentralCritic, LocalCritic
from swarm_brain.policy.encoders import LocalEncoder


def masked_mean(x: Tensor, mask: Tensor) -> Tensor:
    """Mean of ``x`` over True entries of ``mask`` (same shape); 0 if none."""
    m = mask.float()
    return (x * m).sum() / m.sum().clamp(min=1.0)


def build_actor_critic(cfg: DictConfig) -> tuple[Actor, nn.Module, ObsNormalizer]:
    """Build actor, critic and shared obs normalizer from ``cfg.policy`` / ``cfg.algo``."""
    pc = cfg.policy
    dims = {"self": SELF_DIM, "neighbours": NEIGHBOUR_DIM, "obstacles": OBSTACLE_DIM, "state": STATE_DIM}
    normalizer = ObsNormalizer(dims, enabled=bool(cfg.algo.normalize_obs))

    def encoder() -> LocalEncoder:
        return LocalEncoder(
            SELF_DIM, NEIGHBOUR_DIM, OBSTACLE_DIM, int(pc.embed), int(pc.hidden), int(pc.heads)
        )

    actor = Actor(encoder(), 3, float(pc.init_log_std), normalizer)
    critic: nn.Module
    if cfg.algo.critic == "centralized":
        critic = CentralCritic(
            STATE_DIM, int(pc.critic_hidden), int(pc.heads), int(pc.critic_layers), normalizer
        )
    elif cfg.algo.critic == "local":
        critic = LocalCritic(encoder(), normalizer)
    else:
        raise ValueError(f"unknown critic {cfg.algo.critic!r}")
    return actor, critic, normalizer


@dataclass
class RolloutStats:
    """On-device accumulators for finished episodes during one rollout (read once per iteration)."""

    episodes: Tensor
    ret: Tensor
    length: Tensor
    success: Tensor
    collision: Tensor
    reward_sum: Tensor
    alive_steps: Tensor

    @staticmethod
    def zeros(device: torch.device) -> RolloutStats:
        z = torch.zeros((), device=device)
        return RolloutStats(z.clone(), z.clone(), z.clone(), z.clone(), z.clone(), z.clone(), z.clone())

    def summary(self) -> dict[str, float]:
        """Host-side means (one sync)."""
        vals = torch.stack(
            [
                self.episodes,
                self.ret,
                self.length,
                self.success,
                self.collision,
                self.reward_sum,
                self.alive_steps,
            ]
        ).tolist()
        n, ret, length, succ, coll, rsum, steps = vals
        out = {"rollout/reward_per_drone_step": rsum / max(steps, 1.0), "rollout/episodes": n}
        if n > 0:
            out.update(
                {
                    "episode/return": ret / n,
                    "episode/length": length / n,
                    "episode/success_rate": succ / n,
                    "episode/collision_rate": coll / n,
                }
            )
        return out


class MAPPO:
    """PPO with a shared actor and a per-drone critic.

    Args:
        actor, critic: networks (critic returns normalized values ``[..., N]``).
        normalizer: obs normalizer shared by actor and critic (updated after each PPO update).
        cfg: ``algo`` config node.
        num_iterations: total PPO iterations (for linear LR decay).
        device: torch device.
        generator: RNG for action sampling and minibatch shuffling.
    """

    def __init__(
        self,
        actor: Actor,
        critic: nn.Module,
        normalizer: ObsNormalizer,
        cfg: DictConfig,
        num_iterations: int,
        device: torch.device,
        generator: torch.Generator,
    ) -> None:
        self.actor = actor.to(device)
        self.critic = critic.to(device)
        self.normalizer = normalizer.to(device)
        self.cfg = cfg
        self.device = device
        self.gen = generator
        self.num_iterations = max(num_iterations, 1)
        self.iteration = 0
        self.centralized = cfg.critic == "centralized"
        self.value_norm = RunningMeanStd((), clip=None).to(device)
        self.normalize_value = bool(cfg.normalize_value)
        self.lr = float(cfg.lr)
        self.actor_opt = torch.optim.Adam(self.actor.parameters(), lr=self.lr, eps=1e-5)
        self.critic_opt = torch.optim.Adam(self.critic.parameters(), lr=self.lr, eps=1e-5)
        self.buffer: RolloutBuffer | None = None

    # ------------------------------------------------------------------ values
    def value(self, obs: dict[str, Tensor]) -> Tensor:
        """Denormalized value per drone ``[..., N]``."""
        v = self.critic(obs)
        return self.value_norm.denormalize(v) if self.normalize_value else v

    # ------------------------------------------------------------------ rollout
    @torch.no_grad()
    def collect(self, env: SwarmEnv, obs: dict[str, Tensor]) -> tuple[dict[str, Tensor], RolloutStats]:
        """Run ``rollout_length`` steps in ``env`` starting from ``obs``; fill the buffer; compute GAE.

        No host syncs inside the loop. Returns the next observation and episode accumulators.
        """
        T, E, N = int(self.cfg.rollout_length), env.num_envs, env.num_drones
        if self.buffer is None or (self.buffer.E, self.buffer.N) != (E, N):
            self.buffer = RolloutBuffer(T, E, N, obs, 3, self.device)
        buf = self.buffer
        gamma = float(self.cfg.gamma)
        stats = RolloutStats.zeros(self.device)
        self.actor.eval()
        self.critic.eval()
        for t in range(T):
            action, u, logp = self.actor.act(obs, generator=self.gen)
            value = self.value(obs)
            next_obs, reward, done, info = env.step(action)
            # time-limit truncation: bootstrap from V(s_final) for drones still alive at the end
            final_obs = {"state": info["final_state"]} if self.centralized else info["final_obs"]
            alive_after = info["final_state"][..., 9] > 0.5
            boot = (info["truncated"][:, None] & alive_after).float()
            reward_b = reward + gamma * self.value(final_obs) * boot
            buf.store(t, obs, u, logp, value, reward_b, done, info["alive"])

            ep = info["episode_done"].float()
            stats.episodes += ep.sum()
            stats.ret += (info["episode_return"] * ep).sum()
            stats.length += (info["episode_length"].float() * ep).sum()
            stats.success += (info["episode_success"] * ep).sum()
            stats.collision += (info["episode_collision_rate"] * ep).sum()
            stats.reward_sum += (reward * info["alive"]).sum()
            stats.alive_steps += info["alive"].float().sum()
            obs = next_obs
        buf.compute_gae(self.value(obs), gamma, float(self.cfg.gae_lambda))
        return obs, stats

    # ------------------------------------------------------------------ update
    def _set_lr(self) -> float:
        frac = 1.0 - self.iteration / self.num_iterations if self.cfg.lr_decay == "linear" else 1.0
        lr = self.lr * max(frac, 0.0)
        for opt in (self.actor_opt, self.critic_opt):
            for g in opt.param_groups:
                g["lr"] = lr
        return lr

    def update(self) -> dict[str, float]:
        """PPO update on the filled buffer; then update obs statistics. Returns host-side metrics."""
        assert self.buffer is not None, "call collect() first"
        buf, cfg = self.buffer, self.cfg
        lr = self._set_lr()
        self.actor.train()
        self.critic.train()

        mask_all = buf.alive
        if self.normalize_value:
            self.value_norm.update(buf.returns, mask_all)
        adv = buf.advantage
        adv_mean = masked_mean(adv, mask_all)
        adv_std = masked_mean((adv - adv_mean) ** 2, mask_all).sqrt()
        adv = (adv - adv_mean) / (adv_std + 1e-8)

        W = buf.T * buf.E  # world-steps
        flat = lambda x: x.reshape(W, *x.shape[2:])  # noqa: E731  [T, E, ...] -> [W, ...]
        obs = {k: flat(v) for k, v in buf.obs.items()}
        u, old_logp, old_v = flat(buf.u), flat(buf.log_prob), flat(buf.value)
        ret, adv, mask = flat(buf.returns), flat(adv), flat(mask_all)
        if self.normalize_value:
            ret_n, old_v_n = self.value_norm.normalize(ret), self.value_norm.normalize(old_v)
        else:
            ret_n, old_v_n = ret, old_v

        clip, vclip = float(cfg.clip), float(cfg.value_clip)
        nmb = int(cfg.num_minibatches)
        mb_size = max(W // nmb, 1)
        sums: dict[str, Tensor] = {}
        n_updates = 0
        for _ in range(int(cfg.epochs)):
            perm = torch.randperm(W, generator=self.gen, device=self.device)
            for start in range(0, W - mb_size + 1, mb_size):
                idx = perm[start : start + mb_size]
                mb_obs = {k: v[idx] for k, v in obs.items()}
                m = mask[idx]
                logp, entropy = self.actor.evaluate(mb_obs, u[idx])
                log_ratio = logp - old_logp[idx]
                ratio = log_ratio.exp()
                a = adv[idx]
                pg_loss = -masked_mean(torch.min(ratio * a, ratio.clamp(1 - clip, 1 + clip) * a), m)
                ent = masked_mean(entropy, m)
                actor_loss = pg_loss - float(cfg.entropy_coef) * ent

                v = self.critic(mb_obs)
                v_clipped = old_v_n[idx] + (v - old_v_n[idx]).clamp(-vclip, vclip)
                v_loss = 0.5 * masked_mean(torch.max((v - ret_n[idx]) ** 2, (v_clipped - ret_n[idx]) ** 2), m)
                critic_loss = float(cfg.value_coef) * v_loss

                self.actor_opt.zero_grad(set_to_none=True)
                self.critic_opt.zero_grad(set_to_none=True)
                (actor_loss + critic_loss).backward()
                gn_a = nn.utils.clip_grad_norm_(self.actor.parameters(), float(cfg.max_grad_norm))
                gn_c = nn.utils.clip_grad_norm_(self.critic.parameters(), float(cfg.max_grad_norm))
                self.actor_opt.step()
                self.critic_opt.step()

                with torch.no_grad():
                    batch = {
                        "loss/policy": pg_loss,
                        "loss/value": v_loss,
                        "loss/entropy": ent,
                        "train/approx_kl": masked_mean((ratio - 1) - log_ratio, m),
                        "train/clip_frac": masked_mean(((ratio - 1).abs() > clip).float(), m),
                        "train/grad_norm_actor": gn_a,
                        "train/grad_norm_critic": gn_c,
                    }
                for k, val in batch.items():
                    sums[k] = sums.get(k, torch.zeros((), device=self.device)) + val.detach()
                n_updates += 1

        with torch.no_grad():
            pred = self.value_norm.denormalize(self.critic(obs)) if self.normalize_value else self.critic(obs)
            var_ret = masked_mean((ret - masked_mean(ret, mask)) ** 2, mask)
            explained = 1 - masked_mean((ret - pred) ** 2, mask) / var_ret.clamp(min=1e-8)
        self.normalizer.update(buf.obs | {"alive": buf.alive})
        self.iteration += 1

        keys = list(sums)
        vals = torch.stack([sums[k] / max(n_updates, 1) for k in keys] + [explained]).tolist()
        out: dict[str, float] = dict(zip([*keys, "train/explained_variance"], vals, strict=True))
        out["train/lr"] = lr
        out["train/action_std"] = self.actor.log_std.exp().mean().item()
        return out

    # ------------------------------------------------------------------ checkpoints
    def state_dict(self) -> dict[str, Any]:
        """Everything needed to resume or evaluate."""
        return {
            "actor": self.actor.state_dict(),
            "critic": self.critic.state_dict(),
            "value_norm": self.value_norm.state_dict(),
            "actor_opt": self.actor_opt.state_dict(),
            "critic_opt": self.critic_opt.state_dict(),
            "iteration": self.iteration,
        }

    def load_state_dict(self, sd: dict[str, Any]) -> None:
        """Inverse of ``state_dict``."""
        self.actor.load_state_dict(sd["actor"])
        self.critic.load_state_dict(sd["critic"])
        self.value_norm.load_state_dict(sd["value_norm"])
        self.actor_opt.load_state_dict(sd["actor_opt"])
        self.critic_opt.load_state_dict(sd["critic_opt"])
        self.iteration = int(sd["iteration"])
