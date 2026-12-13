use core_sim::rigid_body::GRAVITY_MPS2;
use py_bridge::{
    ACTION_STRIDE, BatchedAeroParams, STATE_STRIDE, rollout_batched_6dof_contiguous,
    step_batched_6dof_contiguous,
};

#[test]
fn batched_6dof_step_and_rollout_are_deterministic_and_reject_bad_strides() {
    let params = BatchedAeroParams::default_quadrotor().to_core_params();
    let hover = (2.0 * GRAVITY_MPS2) / 40.0;

    let mut states = Vec::with_capacity(2 * STATE_STRIDE);
    for idx in 0..2 {
        states.extend_from_slice(&[
            (idx as f64) * 5.0,
            0.0,
            -20.0,
            10.0,
            0.0,
            0.0,
            1.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            hover,
        ]);
    }
    let mut actions = Vec::with_capacity(2 * ACTION_STRIDE);
    actions.extend_from_slice(&[hover, 0.0, 0.0, 0.0]);
    actions.extend_from_slice(&[hover + 0.02, 0.0, 0.1, 0.0]);
    let winds = vec![0.0_f64; 6];

    let (next_a, sum_a) = step_batched_6dof_contiguous(&states, &actions, &winds, &params, 0.01)
        .unwrap_or_else(|e| panic!("step_a failed: {e}"));
    let (next_b, sum_b) = step_batched_6dof_contiguous(&states, &actions, &winds, &params, 0.01)
        .unwrap_or_else(|e| panic!("step_b failed: {e}"));
    assert_eq!(next_a, next_b);
    assert_eq!(sum_a.batch_state_hash, sum_b.batch_state_hash);
    assert_eq!(next_a.len(), 2 * STATE_STRIDE);

    let mut seq_actions = Vec::new();
    for _ in 0..5 {
        seq_actions.extend_from_slice(&actions);
    }
    let (final_s, hashes) =
        rollout_batched_6dof_contiguous(&states, &seq_actions, &winds, 5, &params, 0.01)
            .unwrap_or_else(|e| panic!("rollout failed: {e}"));
    assert_eq!(final_s.len(), 2 * STATE_STRIDE);
    assert_eq!(hashes.len(), 5);

    let bad = step_batched_6dof_contiguous(&[1.0, 2.0], &actions, &winds, &params, 0.01);
    assert!(bad.is_err());
}
