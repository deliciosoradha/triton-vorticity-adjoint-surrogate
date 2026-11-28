# Register-Fused 1D Vorticity-Transport Surrogate & 2D Taylor-Green Reference Solver

[![Zenodo DOI](https://img.shields.io/badge/Zenodo-10.5281%2Fzenodo.23871065-blue)](https://doi.org/10.5281/zenodo.23871065)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

Public reproducibility repository for:

> **Axel Domingo Padilla Arriaga**, *"Register-Fused 1D Vorticity-Transport Surrogate and Quasi-Reversible Adjoint Step at $43.7\,\mu\text{s}$ per $10.8\text{M}$ Points on NVIDIA Blackwell"* (Zenodo DOI: `10.5281/zenodo.23871065`).

## Components

1. **1D Vorticity-Adjoint Triton Surrogate (`src/vorticity_surrogate_triton.py` & `src/vorticity_surrogate_cpu.py`):**
   Evaluates the forward 1D periodic viscous Burgers-type vorticity update ($\nu = 0.05$, $\lambda = 0.11$, $Q_{24}$ Gray-code stratum factor $\gamma_i = 1 + 0.02(k(i)-12)$) fused with a rational-damped inverse adjoint estimate and block reductions:
   $$\omega_i(t+\Delta t) = \omega_i + \nu \gamma_i \nabla^2 \omega_i - \lambda \omega_i (\nabla \omega_i), \qquad \omega_i^{\text{hindcast}} = \omega_i - \nu \frac{\nabla^2 \omega_i}{1 + 0.5|\nabla^2 \omega_i|} - \lambda \omega_i (\nabla \omega_i).$$
   On an NVIDIA RTX PRO 6000 Blackwell (`sm_120`, $N = 10,800,000$ FP32 points initialized with $\sin(4\theta)\cos(12\theta)$), single-step kernel latency measures `0.0437 ms` (`43.7 us`), yielding `2,967.03 GB/s` effective algorithmic bandwidth (`12 B/pt`) due to L2 residency of the warmed 43.2 MB array.
2. **Standalone 2D Incompressible Taylor–Green Reference Solver (`rust-taylor-green-2d/`):**
   Pure-Rust CPU reference solver for the 2D periodic vorticity–streamfunction Navier–Stokes equations ($\nabla^2\psi = -\omega$, $\partial_t\omega + \mathbf{u}\cdot\nabla\omega = \nu\nabla^2\omega$) paired with a binomial cohort wave scheduler. Explicitly separated from the 1D GPU surrogate kernel.

## Offline Verification

```bash
# 1. Python / NumPy CPU reference tests for the 1D Triton surrogate
pytest -v tests/test_vorticity_surrogate.py

# 2. Rust 2D incompressible Taylor-Green solver tests
cargo test --manifest-path rust-taylor-green-2d/Cargo.toml
```

## License

Apache License 2.0. See [LICENSE](LICENSE).
