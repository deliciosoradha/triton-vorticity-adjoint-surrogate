"""
Register-Fused 1D Vorticity-Transport Surrogate and Quasi-Reversible Adjoint
Kernel in OpenAI Triton.

Accompanies:
  A. D. Padilla Arriaga, "Register-Fused 1D Vorticity-Transport Surrogate and
  Quasi-Reversible Adjoint Step at 43.7 us per 10.8M Points on NVIDIA Blackwell",
  Zenodo DOI: 10.5281/zenodo.23871065 (2026).

Requires CUDA + PyTorch + OpenAI Triton for GPU execution.
For offline verification, see `src/vorticity_surrogate_cpu.py`,
`tests/test_vorticity_surrogate.py`, and the standalone 2D incompressible Rust
Taylor-Green solver in `rust-taylor-green-2d/`.
"""

from __future__ import annotations

import json

try:
    import torch
except ImportError:  # pragma: no cover - optional on CPU-only hosts
    torch = None

try:
    import triton
    import triton.language as tl
except ImportError:  # pragma: no cover - optional on CPU-only hosts
    triton = None
    tl = None


DEFAULT_N = 10_800_000
HYPERCUBE_BITS = 24
STRIDE_PRIME = 104_729
VISCOSITY_NU = 0.05
ADV_LAMBDA = 0.11


if triton is not None:
    @triton.jit
    def vorticity_adjoint_surrogate_kernel(
        w_in_ptr,           # Vorticity field omega_i
        w_out_ptr,          # Forward step omega_i(t + dt)
        w_hindcast_ptr,     # Stabilized quasi-reversible inverse omega_i^hindcast
        obs_max_ptr,        # Per-block max |omega_i(t + dt)|
        obs_energy_ptr,     # Per-block discrete energy/enstrophy proxy
        N,
        n_bits,
        viscosity_nu,
        adv_lambda,
        BLOCK_SIZE: tl.constexpr,
    ):
        pid = tl.program_id(axis=0)
        offsets = pid * BLOCK_SIZE + tl.arange(0, BLOCK_SIZE)
        mask = offsets < N

        # 1. Q_24 Gray-code Hamming stratification (branchless 32-bit SWAR popcount)
        idx64 = offsets.to(tl.int64)
        domain_mask = (1 << n_bits) - 1
        affine = (idx64 * 104729) & domain_mask
        gray_coord = affine ^ (affine >> 1)
        x = gray_coord.to(tl.int32)
        x = x - ((x >> 1) & 0x55555555)
        x = (x & 0x33333333) + ((x >> 2) & 0x33333333)
        stratum_k = (((x + (x >> 4)) & 0x0F0F0F0F) * 0x01010101) >> 24
        gamma_i = 1.0 + 0.02 * (stratum_k.to(tl.float32) - (n_bits * 0.5))

        # 2. Periodic 3-point central finite differences
        left_off = tl.where(offsets == 0, N - 1, offsets - 1)
        right_off = tl.where(offsets == N - 1, 0, offsets + 1)

        w_c = tl.load(w_in_ptr + offsets, mask=mask, other=0.0)
        w_l = tl.load(w_in_ptr + left_off, mask=mask, other=0.0)
        w_r = tl.load(w_in_ptr + right_off, mask=mask, other=0.0)

        laplacian = (w_l - 2.0 * w_c) + w_r
        grad_w = 0.5 * (w_r - w_l)

        # 3. Forward vorticity-transport update
        nonlinear_adv = -adv_lambda * w_c * grad_w
        w_next = w_c + (viscosity_nu * gamma_i * laplacian) + nonlinear_adv

        # 4. Quasi-reversible inverse step with rational Laplacian limiter
        stabilized_lap = laplacian / (1.0 + 0.5 * tl.abs(laplacian))
        w_prev = w_c - (viscosity_nu * stabilized_lap) + nonlinear_adv

        tl.store(w_out_ptr + offsets, w_next, mask=mask)
        tl.store(w_hindcast_ptr + offsets, w_prev, mask=mask)

        # 5. In-register block reductions
        local_energy = 0.5 * (w_next * w_next + grad_w * grad_w)
        tl.store(obs_max_ptr + pid, tl.max(tl.where(mask, tl.abs(w_next), 0.0), axis=0))
        tl.store(obs_energy_ptr + pid, tl.sum(tl.where(mask, local_energy, 0.0), axis=0))


def run_gpu_benchmark(n: int = DEFAULT_N) -> dict:
    """Benchmark the 1D vorticity-adjoint surrogate kernel on CUDA."""
    if torch is None or triton is None or not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU with PyTorch and OpenAI Triton is required for GPU benchmarking. "
            "Use src/vorticity_surrogate_cpu.py and pytest for CPU verification."
        )

    device = torch.device("cuda:0")
    props = torch.cuda.get_device_properties(device)
    block_size = 1024
    num_blocks = triton.cdiv(n, block_size)

    theta = torch.linspace(0.0, 6.283185, n, device=device, dtype=torch.float32)
    w_in = torch.sin(theta * 4.0) * torch.cos(theta * 12.0)
    w_out = torch.empty_like(w_in)
    w_hind = torch.empty_like(w_in)
    obs_max = torch.empty(num_blocks, device=device, dtype=torch.float32)
    obs_energy = torch.empty(num_blocks, device=device, dtype=torch.float32)

    # Warmup
    vorticity_adjoint_surrogate_kernel[(num_blocks,)](
        w_in, w_out, w_hind, obs_max, obs_energy,
        n, HYPERCUBE_BITS, VISCOSITY_NU, ADV_LAMBDA, BLOCK_SIZE=block_size,
    )
    torch.cuda.synchronize()

    s_ev = torch.cuda.Event(enable_timing=True)
    e_ev = torch.cuda.Event(enable_timing=True)
    s_ev.record()
    vorticity_adjoint_surrogate_kernel[(num_blocks,)](
        w_in, w_out, w_hind, obs_max, obs_energy,
        n, HYPERCUBE_BITS, VISCOSITY_NU, ADV_LAMBDA, BLOCK_SIZE=block_size,
    )
    e_ev.record()
    torch.cuda.synchronize()

    ms = s_ev.elapsed_time(e_ev)
    alg_bw_gbs = (n * 12 / (ms / 1000.0)) / 1e9
    report = {
        "gpu": props.name,
        "grid_points": n,
        "kernel_latency_ms": round(ms, 4),
        "algorithmic_bw_gb_s_12B_pt": round(alg_bw_gbs, 2),
        "peak_abs_vorticity": round(float(torch.max(obs_max).item()), 4),
        "energy_enstrophy_proxy": round(float(torch.sum(obs_energy).item()), 2),
        "forward_hindcast_mae": round(float(torch.mean(torch.abs(w_out - w_hind)).item()), 6),
    }
    print(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    run_gpu_benchmark()
