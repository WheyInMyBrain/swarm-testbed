from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import jax
import jax.numpy as jnp
import optax

NUM_DISCRETE_ACTIONS: int = 6


@dataclass(frozen=True)
class HybridTrainingConfig:
    shac_horizon: int = 16
    shac_lr: float = 3e-4
    mappo_lr: float = 3e-4
    gamma: float = 0.99
    gae_lambda: float = 0.95
    ppo_clip_eps: float = 0.2
    entropy_coef: float = 0.01


def init_mlp_params(
    rng_key: jax.Array,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
) -> dict[str, jax.Array]:
    k1, k2 = jax.random.split(rng_key)
    scale1 = jnp.sqrt(2.0 / max(in_dim, 1))
    scale2 = jnp.sqrt(2.0 / max(hidden_dim, 1))
    return {
        "w1": jax.random.normal(k1, (in_dim, hidden_dim), dtype=jnp.float64) * scale1,
        "b1": jnp.zeros((hidden_dim,), dtype=jnp.float64),
        "w2": jax.random.normal(k2, (hidden_dim, out_dim), dtype=jnp.float64) * scale2,
        "b2": jnp.zeros((out_dim,), dtype=jnp.float64),
    }


def apply_tanh_mlp(params: dict[str, jax.Array], x: jnp.ndarray) -> jnp.ndarray:
    h = jnp.tanh(x @ params["w1"] + params["b1"])
    return h @ params["w2"] + params["b2"]


@dataclass
class HybridPolicyBundle:
    shac_actor: dict[str, jax.Array]
    shac_critic: dict[str, jax.Array]
    mappo_actor: dict[str, jax.Array]
    mappo_central_critic: dict[str, jax.Array]


def create_policy_bundle(
    seed: int,
    local_obs_dim: int,
    global_state_dim: int,
    cont_action_dim: int = 4,
    hidden_dim: int = 128,
) -> HybridPolicyBundle:
    key = jax.random.PRNGKey(seed)
    k1, k2, k3, k4 = jax.random.split(key, 4)
    return HybridPolicyBundle(
        shac_actor=init_mlp_params(k1, local_obs_dim, hidden_dim, cont_action_dim),
        shac_critic=init_mlp_params(k2, local_obs_dim, hidden_dim, 1),
        mappo_actor=init_mlp_params(k3, local_obs_dim, hidden_dim, NUM_DISCRETE_ACTIONS),
        mappo_central_critic=init_mlp_params(k4, global_state_dim, hidden_dim, 1),
    )


def sample_continuous_action_shac(
    actor_params: dict[str, jax.Array],
    obs: jnp.ndarray,
    hover_thrust_norm: float = 0.49,
    max_rate_rad_s: float = 2.0,
) -> jnp.ndarray:
    """Outputs bounded continuous action [thrust_norm, roll_rate, pitch_rate, yaw_rate]."""
    raw = apply_tanh_mlp(actor_params, obs)
    thrust = jnp.clip(hover_thrust_norm + 0.35 * jnp.tanh(raw[0]), 0.05, 0.98)
    rates = jnp.tanh(raw[1:4]) * max_rate_rad_s
    return jnp.concatenate([jnp.array([thrust], dtype=jnp.float64), rates], axis=0)


def mappo_discrete_loss(
    actor_params: dict[str, jax.Array],
    critic_params: dict[str, jax.Array],
    obs_batch: jnp.ndarray,
    global_state_batch: jnp.ndarray,
    actions_discrete: jnp.ndarray,
    old_log_probs: jnp.ndarray,
    advantages: jnp.ndarray,
    returns: jnp.ndarray,
    cfg: HybridTrainingConfig,
) -> Tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Computes clipped PPO surrogate + value regression + entropy bonus for MAPPO."""
    logits = jax.vmap(lambda o: apply_tanh_mlp(actor_params, o))(obs_batch)
    log_probs_all = jax.nn.log_softmax(logits, axis=-1)
    probs_all = jnp.exp(log_probs_all)

    idx = jnp.arange(actions_discrete.shape[0])
    new_log_probs = log_probs_all[idx, actions_discrete]
    ratio = jnp.exp(new_log_probs - old_log_probs)

    surr1 = ratio * advantages
    surr2 = jnp.clip(ratio, 1.0 - cfg.ppo_clip_eps, 1.0 + cfg.ppo_clip_eps) * advantages
    policy_loss = -jnp.mean(jnp.minimum(surr1, surr2))

    values = jax.vmap(lambda g: apply_tanh_mlp(critic_params, g)[0])(global_state_batch)
    value_loss = 0.5 * jnp.mean((returns - values) ** 2)

    entropy = -jnp.mean(jnp.sum(probs_all * log_probs_all, axis=-1))
    total_loss = policy_loss + value_loss - cfg.entropy_coef * entropy

    return total_loss, {
        "policy_loss": policy_loss,
        "value_loss": value_loss,
        "entropy": entropy,
    }


def make_mappo_update_step(cfg: HybridTrainingConfig):
    optimizer = optax.adam(cfg.mappo_lr)

    def update_fn(
        bundle: HybridPolicyBundle,
        opt_state: optax.OptState,
        obs_batch: jnp.ndarray,
        global_state_batch: jnp.ndarray,
        actions_discrete: jnp.ndarray,
        old_log_probs: jnp.ndarray,
        advantages: jnp.ndarray,
        returns: jnp.ndarray,
    ) -> Tuple[HybridPolicyBundle, optax.OptState, dict[str, jnp.ndarray]]:
        def loss_wrapper(actor_p, critic_p):
            return mappo_discrete_loss(
                actor_p,
                critic_p,
                obs_batch,
                global_state_batch,
                actions_discrete,
                old_log_probs,
                advantages,
                returns,
                cfg,
            )

        (_, metrics), grads = jax.value_and_grad(loss_wrapper, argnums=(0, 1), has_aux=True)(
            bundle.mappo_actor,
            bundle.mappo_central_critic,
        )
        grad_bundle = HybridPolicyBundle(
            shac_actor=jax.tree_util.tree_map(jnp.zeros_like, bundle.shac_actor),
            shac_critic=jax.tree_util.tree_map(jnp.zeros_like, bundle.shac_critic),
            mappo_actor=grads[0],
            mappo_central_critic=grads[1],
        )
        updates, next_opt_state = optimizer.update(grad_bundle, opt_state, bundle)
        next_bundle = optax.apply_updates(bundle, updates)
        return next_bundle, next_opt_state, metrics

    return optimizer, update_fn