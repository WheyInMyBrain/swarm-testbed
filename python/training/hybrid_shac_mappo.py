from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import jax
import jax.numpy as jnp
import optax

from python.diff_sim.surrogate_6dof import (
    SurrogateParams,
    compute_step_cost,
    default_float_dtype,
    quat_to_rot_ned_to_frd,
    step_surrogate_rk4,
)

NUM_DISCRETE_ACTIONS: int = 6
LOCAL_OBS_DIM: int = 16


@dataclass(frozen=True)
class HybridTrainingConfig:
    shac_horizon: int = 16
    shac_lr: float = 1e-3
    mappo_lr: float = 3e-4
    gamma: float = 0.98
    gae_lambda: float = 0.95
    ppo_clip_eps: float = 0.2
    entropy_coef: float = 0.01
    grad_clip_norm: float = 1.0


def init_mlp_params(
    rng_key: jax.Array,
    in_dim: int,
    hidden_dim: int,
    out_dim: int,
) -> dict[str, jax.Array]:
    dtype = default_float_dtype()
    k1, k2 = jax.random.split(rng_key)
    scale1 = jnp.sqrt(jnp.array(2.0 / max(in_dim, 1), dtype=dtype))
    scale2 = jnp.sqrt(jnp.array(2.0 / max(hidden_dim, 1), dtype=dtype))
    return {
        "w1": jax.random.normal(k1, (in_dim, hidden_dim), dtype=dtype) * scale1,
        "b1": jnp.zeros((hidden_dim,), dtype=dtype),
        "w2": jax.random.normal(k2, (hidden_dim, out_dim), dtype=dtype) * scale2,
        "b2": jnp.zeros((out_dim,), dtype=dtype),
    }


def apply_tanh_mlp(params: dict[str, jax.Array], x: jnp.ndarray) -> jnp.ndarray:
    h = jnp.tanh(x @ params["w1"] + params["b1"])
    return h @ params["w2"] + params["b2"]


@jax.tree_util.register_pytree_node_class
@dataclass
class HybridPolicyBundle:
    shac_actor: dict[str, jax.Array]
    shac_critic: dict[str, jax.Array]
    mappo_actor: dict[str, jax.Array]
    mappo_central_critic: dict[str, jax.Array]

    def tree_flatten(
        self,
    ) -> tuple[
        tuple[
            dict[str, jax.Array],
            dict[str, jax.Array],
            dict[str, jax.Array],
            dict[str, jax.Array],
        ],
        None,
    ]:
        children = (
            self.shac_actor,
            self.shac_critic,
            self.mappo_actor,
            self.mappo_central_critic,
        )
        return children, None

    @classmethod
    def tree_unflatten(
        cls,
        aux_data: None,
        children: tuple[
            dict[str, jax.Array],
            dict[str, jax.Array],
            dict[str, jax.Array],
            dict[str, jax.Array],
        ],
    ) -> HybridPolicyBundle:
        del aux_data
        shac_actor, shac_critic, mappo_actor, mappo_central_critic = children
        return cls(
            shac_actor=shac_actor,
            shac_critic=shac_critic,
            mappo_actor=mappo_actor,
            mappo_central_critic=mappo_central_critic,
        )


def create_policy_bundle(
    seed: int,
    local_obs_dim: int = LOCAL_OBS_DIM,
    global_state_dim: int = 32,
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


def build_pursuer_observation(
    agent_state: jnp.ndarray,
    target_pos_ned: jnp.ndarray,
    target_vel_ned: jnp.ndarray,
) -> jnp.ndarray:
    """Builds 16-D ego-centric observation in FRD/NED from 14-D state and target estimate."""
    dtype = default_float_dtype()
    pos = agent_state[0:3]
    vel = agent_state[3:6]
    q = agent_state[6:10]
    omega = agent_state[10:13]
    thrust = agent_state[13:14]

    r_ned_to_frd = quat_to_rot_ned_to_frd(q)
    rel_pos_frd = (r_ned_to_frd @ (target_pos_ned - pos)) / 50.0
    rel_vel_frd = (r_ned_to_frd @ (target_vel_ned - vel)) / 20.0
    own_vel_frd = (r_ned_to_frd @ vel) / 20.0
    own_omega = omega / 3.0

    return jnp.concatenate(
        [
            rel_pos_frd,
            rel_vel_frd,
            own_vel_frd,
            own_omega,
            q[1:4],
            thrust.astype(dtype),
        ],
        axis=0,
    )


def sample_continuous_action_shac(
    actor_params: dict[str, jax.Array],
    obs: jnp.ndarray,
    hover_thrust_norm: float = 0.4903325,
    max_rate_rad_s: float = 2.0,
) -> jnp.ndarray:
    """Outputs bounded continuous action [thrust_norm, roll_rate, pitch_rate, yaw_rate]."""
    dtype = default_float_dtype()
    raw = apply_tanh_mlp(actor_params, obs)
    thrust = jnp.clip(hover_thrust_norm + 0.35 * jnp.tanh(raw[0]), 0.05, 0.98)
    rates = jnp.tanh(raw[1:4]) * max_rate_rad_s
    return jnp.concatenate([jnp.array([thrust], dtype=dtype), rates], axis=0)


def sample_discrete_action_mappo(
    mappo_actor_params: dict[str, jax.Array],
    obs: jnp.ndarray,
) -> tuple[int, jnp.ndarray]:
    """Selects discrete tactical action in 0..5 and returns (action_id, log_prob)."""
    logits = apply_tanh_mlp(mappo_actor_params, obs)
    log_probs = jax.nn.log_softmax(logits, axis=-1)
    action_idx = int(jnp.argmax(log_probs))
    return action_idx, log_probs[action_idx]


def shac_rollout_actor_critic_loss(
    actor_params: dict[str, jax.Array],
    critic_params: dict[str, jax.Array],
    initial_states_batch: jnp.ndarray,
    target_pos_seq_batch: jnp.ndarray,
    target_vel_seq_batch: jnp.ndarray,
    wind_ned_batch: jnp.ndarray,
    obstacle_centers_ned: jnp.ndarray,
    obstacle_radii_m: jnp.ndarray,
    dt_s: float,
    sim_params: SurrogateParams,
    cfg: HybridTrainingConfig,
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
    """Differentiable SHAC actor + critic loss across a batch of trajectories."""
    dtype = default_float_dtype()

    def single_traj_loss(
        s0: jnp.ndarray,
        t_pos_seq: jnp.ndarray,
        t_vel_seq: jnp.ndarray,
        wind_ned: jnp.ndarray,
    ) -> tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        def step_fn(
            carry: tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray],
            step_data: tuple[jnp.ndarray, jnp.ndarray],
        ) -> tuple[tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray], jnp.ndarray]:
            state, acc_discounted_cost, discount = carry
            tgt_p, tgt_v = step_data
            obs = build_pursuer_observation(state, tgt_p, tgt_v)
            act = sample_continuous_action_shac(
                actor_params, obs, hover_thrust_norm=sim_params.hover_thrust_norm
            )
            next_state = step_surrogate_rk4(state, act, wind_ned, dt_s, sim_params)
            cost = compute_step_cost(
                next_state, act, tgt_p, tgt_v, obstacle_centers_ned, obstacle_radii_m, sim_params
            )
            next_acc = acc_discounted_cost + discount * cost
            next_disc = discount * cfg.gamma
            return (next_state, next_acc, next_disc), cost

        (s_final, discounted_cost, final_discount), step_costs = jax.lax.scan(
            step_fn,
            (s0, jnp.array(0.0, dtype=dtype), jnp.array(1.0, dtype=dtype)),
            (t_pos_seq, t_vel_seq),
        )

        horizon_f = jnp.maximum(jnp.array(t_pos_seq.shape[0], dtype=dtype), 1.0)
        obs_final = build_pursuer_observation(s_final, t_pos_seq[-1], t_vel_seq[-1])
        critic_stopped = jax.lax.stop_gradient(critic_params)
        v_final = jax.nn.softplus(apply_tanh_mlp(critic_stopped, obs_final)[0])
        actor_obj = (discounted_cost + final_discount * v_final) / horizon_f

        obs_0 = build_pursuer_observation(s0, t_pos_seq[0], t_vel_seq[0])
        v_0_pred = jax.nn.softplus(apply_tanh_mlp(critic_params, obs_0)[0])
        target_return = jax.lax.stop_gradient(
            (discounted_cost + final_discount * v_final) / horizon_f
        )
        critic_obj = 0.5 * (v_0_pred - target_return) ** 2

        return actor_obj, critic_obj, jnp.mean(step_costs)

    actor_losses, critic_losses, mean_costs = jax.vmap(single_traj_loss)(
        initial_states_batch,
        target_pos_seq_batch,
        target_vel_seq_batch,
        wind_ned_batch,
    )
    mean_actor_loss = jnp.mean(actor_losses)
    mean_critic_loss = jnp.mean(critic_losses)
    total_loss = mean_actor_loss + 0.5 * mean_critic_loss

    return total_loss, {
        "shac_actor_loss": mean_actor_loss,
        "shac_critic_loss": mean_critic_loss,
        "mean_step_cost": jnp.mean(mean_costs),
    }


ShacStepFn = Callable[
    [
        HybridPolicyBundle,
        optax.OptState,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        float,
    ],
    tuple[HybridPolicyBundle, optax.OptState, dict[str, jnp.ndarray]],
]

MappoStepFn = Callable[
    [
        HybridPolicyBundle,
        optax.OptState,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
        jnp.ndarray,
    ],
    tuple[HybridPolicyBundle, optax.OptState, dict[str, jnp.ndarray]],
]


def make_shac_update_step(
    sim_params: SurrogateParams,
    cfg: HybridTrainingConfig,
) -> tuple[optax.GradientTransformation, ShacStepFn]:
    """Creates JIT-compatible SHAC actor + critic optimizer and gradient update function."""
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.adam(cfg.shac_lr),
    )

    @jax.jit
    def update_fn(
        bundle: HybridPolicyBundle,
        opt_state: optax.OptState,
        initial_states_batch: jnp.ndarray,
        target_pos_seq_batch: jnp.ndarray,
        target_vel_seq_batch: jnp.ndarray,
        wind_ned_batch: jnp.ndarray,
        obstacle_centers_ned: jnp.ndarray,
        obstacle_radii_m: jnp.ndarray,
        dt_s: float,
    ) -> tuple[HybridPolicyBundle, optax.OptState, dict[str, jnp.ndarray]]:
        def loss_wrapper(
            actor_p: dict[str, jax.Array],
            critic_p: dict[str, jax.Array],
        ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
            return shac_rollout_actor_critic_loss(
                actor_p,
                critic_p,
                initial_states_batch,
                target_pos_seq_batch,
                target_vel_seq_batch,
                wind_ned_batch,
                obstacle_centers_ned,
                obstacle_radii_m,
                dt_s,
                sim_params,
                cfg,
            )

        (_, metrics), grads = jax.value_and_grad(loss_wrapper, argnums=(0, 1), has_aux=True)(
            bundle.shac_actor,
            bundle.shac_critic,
        )
        zero_mappo_actor = jax.tree_util.tree_map(jnp.zeros_like, bundle.mappo_actor)
        zero_mappo_critic = jax.tree_util.tree_map(jnp.zeros_like, bundle.mappo_central_critic)
        grad_bundle = HybridPolicyBundle(
            shac_actor=grads[0],
            shac_critic=grads[1],
            mappo_actor=zero_mappo_actor,
            mappo_central_critic=zero_mappo_critic,
        )
        updates, next_opt_state = optimizer.update(grad_bundle, opt_state, bundle)
        next_bundle = optax.apply_updates(bundle, updates)
        return next_bundle, next_opt_state, metrics

    return optimizer, update_fn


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
) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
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


def make_mappo_update_step(
    cfg: HybridTrainingConfig,
) -> tuple[optax.GradientTransformation, MappoStepFn]:
    optimizer = optax.chain(
        optax.clip_by_global_norm(cfg.grad_clip_norm),
        optax.adam(cfg.mappo_lr),
    )

    @jax.jit
    def update_fn(
        bundle: HybridPolicyBundle,
        opt_state: optax.OptState,
        obs_batch: jnp.ndarray,
        global_state_batch: jnp.ndarray,
        actions_discrete: jnp.ndarray,
        old_log_probs: jnp.ndarray,
        advantages: jnp.ndarray,
        returns: jnp.ndarray,
    ) -> tuple[HybridPolicyBundle, optax.OptState, dict[str, jnp.ndarray]]:
        def loss_wrapper(
            actor_p: dict[str, jax.Array],
            critic_p: dict[str, jax.Array],
        ) -> tuple[jnp.ndarray, dict[str, jnp.ndarray]]:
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


def train_zero_shot_hybrid_policy(
    seed: int,
    sim_params: SurrogateParams,
    cfg: HybridTrainingConfig,
    num_updates: int = 24,
) -> HybridPolicyBundle:
    """Trains continuous SHAC and discrete MAPPO heads on surrogate training rollouts."""
    dtype = default_float_dtype()
    bundle = create_policy_bundle(seed=seed, local_obs_dim=16, global_state_dim=32, hidden_dim=64)
    shac_opt, shac_step = make_shac_update_step(sim_params, cfg)
    mappo_opt, mappo_step = make_mappo_update_step(cfg)
    shac_state = shac_opt.init(bundle)
    mappo_state = mappo_opt.init(bundle)

    s0 = jnp.array(
        [
            0.0,
            0.0,
            -20.0,
            9.5,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            sim_params.hover_thrust_norm,
        ],
        dtype=dtype,
    )
    t_steps = jnp.arange(1, cfg.shac_horizon + 1, dtype=dtype) * 0.02
    t_pos = jnp.stack(
        [22.0 + 9.0 * t_steps, 5.0 * jnp.sin(t_steps * 2.1), jnp.full_like(t_steps, -20.0)],
        axis=-1,
    )
    t_vel = jnp.stack(
        [jnp.full_like(t_steps, 9.0), 10.5 * jnp.cos(t_steps * 2.1), jnp.zeros_like(t_steps)],
        axis=-1,
    )
    wind = jnp.array([2.0, -1.0, 0.2], dtype=dtype)
    obs_c = jnp.zeros((0, 3), dtype=dtype)
    obs_r = jnp.zeros((0,), dtype=dtype)

    for _ in range(num_updates):
        bundle, shac_state, _ = shac_step(
            bundle,
            shac_state,
            s0[None, :],
            t_pos[None, :, :],
            t_vel[None, :, :],
            wind[None, :],
            obs_c,
            obs_r,
            0.02,
        )

    obs_batch = jnp.stack(
        [build_pursuer_observation(s0, t_pos[k], t_vel[k]) for k in range(cfg.shac_horizon)],
        axis=0,
    )
    global_batch = jnp.concatenate([obs_batch, obs_batch], axis=-1)
    actions_disc = jnp.array(
        [k % NUM_DISCRETE_ACTIONS for k in range(cfg.shac_horizon)], dtype=jnp.int32
    )
    logits = jax.vmap(lambda o: apply_tanh_mlp(bundle.mappo_actor, o))(obs_batch)
    log_probs_all = jax.nn.log_softmax(logits, axis=-1)
    old_lp = log_probs_all[jnp.arange(cfg.shac_horizon), actions_disc]
    adv = jnp.ones((cfg.shac_horizon,), dtype=dtype)
    ret = jnp.ones((cfg.shac_horizon,), dtype=dtype) * 5.0

    for _ in range(10):
        bundle, mappo_state, _ = mappo_step(
            bundle, mappo_state, obs_batch, global_batch, actions_disc, old_lp, adv, ret
        )

    return bundle
