//! Standalone 2D incompressible Taylor-Green vortex solver and binomial cohort
//! wave scheduler benchmark harness.

#![forbid(unsafe_code)]

use taylor_green_2d::{fluid, scheduler};

use std::fmt::Write as _;

fn main() {
    let args: Vec<String> = std::env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        println!("usage: taylor-green-2d [N] [--steps S] [--re RE] [--json]");
        return;
    }

    let mut n: usize = 16_384;
    let mut steps: Option<usize> = None;
    let mut reynolds: f64 = 100.0;
    let mut json = false;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--json" => json = true,
            "--steps" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    steps = Some(v);
                }
            }
            "--re" => {
                i += 1;
                if let Some(v) = args.get(i).and_then(|s| s.parse().ok()) {
                    if v > 0.0 {
                        reynolds = v;
                    }
                }
            }
            other => {
                if let Ok(v) = other.parse() {
                    n = v;
                }
            }
        }
        i += 1;
    }
    let steps = steps.unwrap_or(if n > 20_000_000 { 1 } else { 100 });

    let mut human = String::new();
    writeln!(human, "============================================================").unwrap();
    writeln!(human, "  2D Taylor-Green Incompressible Solver & Binomial Cohorts  ").unwrap();
    writeln!(human, "============================================================").unwrap();
    let sched = scheduler::PingalaScheduler::new(18, n);
    let plan = sched.build_schedule();
    let mut solver = fluid::FluidSolver::new(n, 1.0 / reynolds, 1.0e-3, 0.0);
    let initial = solver.metrics();

    let start = std::time::Instant::now();
    let wave_metrics = sched.execute_wave(&plan);
    let fluid_state = solver.run(steps);
    let elapsed = start.elapsed();
    let solves_per_sec =
        (fluid_state.cells_solved as f64 * steps as f64) / elapsed.as_secs_f64().max(1.0e-12);

    writeln!(human, "Execution Time:          {:.4} s", elapsed.as_secs_f64()).unwrap();
    writeln!(human, "Grid:                    {} x {}", fluid_state.grid_nx, fluid_state.grid_ny).unwrap();
    writeln!(human, "Reynolds Number:         {:.1}", fluid_state.reynolds).unwrap();
    writeln!(human, "CFL:                     {:.4}", fluid_state.cfl).unwrap();
    writeln!(human, "Initial Kinetic Energy:  {:.6}", initial.kinetic_energy).unwrap();
    writeln!(human, "Final Kinetic Energy:    {:.6}", fluid_state.kinetic_energy).unwrap();
    writeln!(human, "Vorticity Retention:     {:.6}", fluid_state.vorticity_retention).unwrap();
    writeln!(human, "Divergence Residual:     {:.6e}", fluid_state.divergence_residual).unwrap();
    writeln!(human, "Poisson Residual:        {:.6e}", fluid_state.poisson_residual).unwrap();
    writeln!(human, "Schedule Conflicts:      {}", wave_metrics.conflicts_detected).unwrap();

    let report = serde_json::json!({
        "benchmark": "taylor-green-2d-v1",
        "n_requested": n,
        "steps_requested": steps,
        "reynolds": reynolds,
        "scheduler": {
            "agents_dispatched": wave_metrics.agents_dispatched,
            "cohorts_executed": wave_metrics.waves_executed,
            "conflicts_detected": wave_metrics.conflicts_detected,
            "schedule_plan_cohorts": plan.num_cohorts,
            "max_cohort_size": plan.max_cohort_size,
        },
        "initial": &initial,
        "fluid": &fluid_state,
        "timing": {
            "elapsed_s": elapsed.as_secs_f64(),
            "solves_per_sec": solves_per_sec,
        },
    });

    if json {
        eprintln!("{human}");
        println!(
            "{}",
            serde_json::to_string_pretty(&report).expect("json serialization")
        );
    } else {
        print!("{human}");
    }
}

#[cfg(test)]
mod tests {
    use super::{fluid, scheduler};

    #[test]
    fn taylor_green_2d_conserves_mass_decays_energy_and_stays_divergence_free() {
        let mut solver = fluid::FluidSolver::new(4096, 1.0 / 100.0, 1.0e-3, 0.0);
        let init = solver.metrics();
        assert_eq!(init.grid_nx, 64);
        assert_eq!(init.grid_ny, 64);
        assert!(init.kinetic_energy > 0.0);
        assert!(init.enstrophy > 0.0);

        let final_state = solver.run(25);
        assert_eq!(final_state.step, 25);
        assert_eq!(final_state.mass_residual, 0.0);
        assert!(final_state.cfl < 1.0, "CFL exceeded stability bound: {}", final_state.cfl);
        assert!(
            final_state.divergence_residual < 1.0e-3,
            "divergence residual too large: {}",
            final_state.divergence_residual
        );
        assert!(
            final_state.kinetic_energy < init.kinetic_energy,
            "viscous flow must dissipate kinetic energy"
        );
        assert!(
            final_state.vorticity_retention > 0.5 && final_state.vorticity_retention < 1.0,
            "unexpected vorticity retention: {}",
            final_state.vorticity_retention
        );
    }

    #[test]
    fn binomial_cohort_scheduler_is_exhaustive_and_conflict_free() {
        let n_bits = 8u32;
        let total = 1usize << n_bits;
        let sched = scheduler::PingalaScheduler::new(n_bits, total);
        let plan = sched.build_schedule();
        assert_eq!(plan.num_cohorts, (n_bits + 1) as usize);
        for k in 0..=n_bits {
            assert_eq!(
                plan.cohorts[k as usize].size as u64,
                scheduler::PingalaScheduler::binomial(n_bits, k)
            );
        }
        let metrics = sched.execute_wave(&plan);
        assert_eq!(metrics.agents_dispatched, total);
        assert_eq!(metrics.conflicts_detected, 0);
    }
}
