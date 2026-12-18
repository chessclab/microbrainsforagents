//! Real-time Control Barrier Function solver re-exported from the Kani-verified core.
//!
//! Consolidating onto `aetheris_rt_core::rt_cbf` ensures all exported C-ABI and
//! WASM entry points execute the exact implementation covered by formal proofs.

pub use aetheris_rt_core::rt_cbf::*;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn single_halfspace_projection_is_exact() {
        let hs = [CbfHalfspace::new(&[2.0], 1.0)];
        let res = dykstra_cbf_project(&[-1.0], &hs, Some(&[-2.0]), Some(&[2.0]), 200, 1e-10);
        assert!(res.verified_safe);
        assert_eq!(res.status, CbfStatus::Safe);
        assert!((res.u_filtered[0] - 0.5).abs() < 1e-9);
        assert!(res.min_barrier_slack >= -1e-9);
    }

    #[test]
    fn hocbf_halfspace_matches_double_integrator_math() {
        let hs = compute_hocbf_halfspace(0.2, -0.5, 0.0, &[1.0], 1.0, 2.0, 0.05);
        assert!((hs.a[0] - 1.0).abs() < 1e-12);
        assert!((hs.b - 1.2).abs() < 1e-12);
    }

    #[test]
    fn infeasible_constraints_trigger_simplex_braking_fallback() {
        let hs = [
            CbfHalfspace::new(&[1.0], 1.5),
            CbfHalfspace::new(&[-1.0], 1.5),
        ];
        let res = rt_cbf_filter_or_brake(
            &[0.8],
            &[3.0],
            &hs,
            0.5,
            &SolverConfig {
                u_min: Some(&[-1.0]),
                u_max: Some(&[1.0]),
                max_iters: 100,
                tol: 1e-9,
            },
        );
        assert!(!res.verified_safe);
        assert_eq!(res.status, CbfStatus::SimplexFallback);
        assert!((res.u_filtered[0] - (-1.0)).abs() < 1e-12);
    }

    #[test]
    fn watchdog_authority_decays_linearly_and_fails_closed() {
        assert!((watchdog_authority_scale(0.0, 50.0, 100.0) - 1.0).abs() < 1e-12);
        assert!((watchdog_authority_scale(50.0, 50.0, 100.0) - 1.0).abs() < 1e-12);
        assert!((watchdog_authority_scale(100.0, 50.0, 100.0) - 0.5).abs() < 1e-12);
        assert!((watchdog_authority_scale(150.0, 50.0, 100.0) - 0.0).abs() < 1e-12);
        assert!((watchdog_authority_scale(200.0, 50.0, 100.0) - 0.0).abs() < 1e-12);
        assert!((watchdog_authority_scale(-1.0, 50.0, 100.0) - 0.0).abs() < 1e-12);
        assert!((watchdog_authority_scale(f64::NAN, 50.0, 100.0) - 0.0).abs() < 1e-12);
    }

    #[test]
    fn flat_wrappers_handle_zero_barriers_and_dim_checks() {
        let res_free = dykstra_cbf_project_flat(
            &[],
            &[],
            0,
            &[1.5, -2.5],
            &SolverConfig {
                u_min: Some(&[-1.0, -1.0]),
                u_max: Some(&[1.0, 1.0]),
                max_iters: 50,
                tol: 1e-9,
            },
        );
        assert!(res_free.verified_safe);
        assert_eq!(res_free.status.to_c_code(), CBF_STATUS_SAFE);
        assert!((res_free.u_filtered[0] - 1.0).abs() < 1e-12);
        assert!((res_free.u_filtered[1] - (-1.0)).abs() < 1e-12);

        let res_bad_vel = rt_cbf_filter_or_brake_flat(
            &[],
            &[],
            0,
            &[0.5, 0.5],
            &[0.1],
            2.0,
            &SolverConfig {
                u_min: None,
                u_max: None,
                max_iters: 50,
                tol: 1e-9,
            },
        );
        assert_eq!(res_bad_vel.status, CbfStatus::DimMismatch);
        assert_eq!(res_bad_vel.status.to_c_code(), CBF_STATUS_DIM_MISMATCH);
    }
}
