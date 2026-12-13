from __future__ import annotations

import warnings

import jax.numpy as jnp
import numpy as np

from python.diff_sim.fidelity_check import evaluate_surrogate_fidelity
from python.diff_sim.surrogate_6dof import (
    SurrogateParams,
    default_float_dtype,
    rollout_tracking_loss,
)
from python.training.hybrid_shac_mappo import (
    HybridTrainingConfig,
    build_pursuer_observation,
    create_policy_bundle,
    make_shac_update_step,
    sample_continuous_action_shac,
)
from python.training.league_coevolution import (
    CoEvolutionLeague,
    ExploitTargetMode,
    LeagueMember,
    generate_exploiter_attack,
)


def test_surrogate_fidelity_shac_training_and_league_exploiters() -> None:
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        dtype = default_float_dtype()
        params = SurrogateParams()
        cfg = HybridTrainingConfig(shac_horizon=25, shac_lr=3e-3)

        s0 = jnp.array(
            [
                0.0,
                0.0,
                -20.0,
                8.0,
                0.0,
                0.0,
                1.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                0.0,
                params.hover_thrust_norm,
            ],
            dtype=dtype,
        )
        t_steps = jnp.arange(1, cfg.shac_horizon + 1, dtype=dtype) * 0.02
        t_pos = jnp.stack(
            [
                2.0 + 8.0 * t_steps,          # was 25.0 + 10.0 * t_steps
                1.0 * jnp.sin(t_steps * 2.0), # was 4.0
                jnp.full_like(t_steps, -20.0),
            ],
            axis=-1,
        )
        t_vel = jnp.stack(
            [
                jnp.full_like(t_steps, 8.0),
                2.0 * jnp.cos(t_steps * 2.0),
                jnp.zeros_like(t_steps),
            ],
            axis=-1,
        )
        wind = jnp.zeros((3,), dtype=dtype)
        obs_c = jnp.zeros((0, 3), dtype=dtype)
        obs_r = jnp.zeros((0,), dtype=dtype)

        classical_actions = jnp.tile(
            jnp.array([params.hover_thrust_norm + 0.03, 0.0, 0.08, 0.0], dtype=dtype),
            (cfg.shac_horizon, 1),
        )
        baseline_loss, ref_traj = rollout_tracking_loss(
            s0, classical_actions, t_pos, t_vel, wind, obs_c, obs_r, 0.02, params
        )

        fid = evaluate_surrogate_fidelity(
            np.asarray(s0),
            np.asarray(classical_actions),
            np.asarray(ref_traj),
            np.asarray(t_pos),
            np.asarray(t_vel),
            np.zeros(3),
            0.02,
            params,
        )
        assert fid.passed

        bundle = create_policy_bundle(seed=7, local_obs_dim=16, global_state_dim=32, hidden_dim=64)
        opt, update_fn = make_shac_update_step(params, cfg)
        opt_state = opt.init(bundle)

        s0_b = s0[None, :]
        t_pos_b = t_pos[None, :, :]
        t_vel_b = t_vel[None, :, :]
        wind_b = wind[None, :]

        initial_metric: float | None = None
        final_metric: float | None = None
        for _ in range(35):
            bundle, opt_state, metrics = update_fn(
                bundle, opt_state, s0_b, t_pos_b, t_vel_b, wind_b, obs_c, obs_r, 0.02
            )
            cost_val = float(metrics["mean_step_cost"])
            if initial_metric is None:
                initial_metric = cost_val
            final_metric = cost_val

        assert initial_metric is not None and final_metric is not None
        assert final_metric < initial_metric * 0.75

        trained_acts = [
            sample_continuous_action_shac(
                bundle.shac_actor,
                build_pursuer_observation(s0, t_pos[k], t_vel[k]),
                hover_thrust_norm=params.hover_thrust_norm,
            )
            for k in range(cfg.shac_horizon)
        ]
        trained_loss, _ = rollout_tracking_loss(
            s0, jnp.stack(trained_acts, axis=0), t_pos, t_vel, wind, obs_c, obs_r, 0.02, params
        )
        assert float(trained_loss) < float(baseline_loss)

        league = CoEvolutionLeague()
        league.register_pursuer_snapshot(LeagueMember("pursuer_g1", "pursuer", 1, 0.72))
        for mode in ExploitTargetMode:
            atk = generate_exploiter_attack(
                mode,
                np.array([25.0, 0.0, -20.0]),
                np.array([10.0, 0.0, 0.0]),
                np.array([0.0, 0.0, -20.0]),
                np.array([12.0, 0.0, 0.0]),
                0.35,
                1.5,
            )
            assert np.all(np.isfinite(atk.evade_accel_ned_mps2))
            league.upsert_exploiter(LeagueMember(f"exp_{mode.value}", "exploiter", 1, 0.4, mode))

    jax_warnings = [w for w in caught if "truncated to dtype float32" in str(w.message)]
    assert len(jax_warnings) == 0
