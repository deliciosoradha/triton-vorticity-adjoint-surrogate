"""
CPU/NumPy IEEE-754 reference implementation of the 1D vorticity-transport
surrogate and rational-damped inverse adjoint step.
"""

from __future__ import annotations

import numpy as np

HYPERCUBE_BITS = 24
STRIDE_PRIME = 104_729
VISCOSITY_NU = 0.05
ADV_LAMBDA = 0.11


def swar_popcount_u32(x: np.ndarray) -> np.ndarray:
    v = np.asarray(x, dtype=np.uint32)
    v = v - ((v >> np.uint32(1)) & np.uint32(0x55555555))
    v = (v & np.uint32(0x33333333)) + ((v >> np.uint32(2)) & np.uint32(0x33333333))
    return (((v + (v >> np.uint32(4))) & np.uint32(0x0F0F0F0F)) * np.uint32(0x01010101)) >> np.uint32(24)


def q24_stratum_factor(n: int, n_bits: int = HYPERCUBE_BITS, dtype=np.float64) -> tuple[np.ndarray, np.ndarray]:
    domain_mask = np.uint64((1 << n_bits) - 1)
    idx = np.arange(n, dtype=np.uint64)
    affine = (idx * np.uint64(STRIDE_PRIME)) & domain_mask
    gray = affine ^ (affine >> np.uint64(1))
    k = swar_popcount_u32(gray.astype(np.uint32))
    gamma = dtype(1.0) + dtype(0.02) * (k.astype(dtype) - dtype(n_bits * 0.5))
    return k, gamma


def init_harmonic_vorticity(n: int, dtype=np.float64) -> np.ndarray:
    """omega_i(0) = sin(4 * theta_i) * cos(12 * theta_i), theta in [0, 2*pi)."""
    theta = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False, dtype=dtype)
    return np.sin(dtype(4.0) * theta) * np.cos(dtype(12.0) * theta)


def step_vorticity_surrogate(
    w_field: np.ndarray,
    n_bits: int = HYPERCUBE_BITS,
    nu: float = VISCOSITY_NU,
    lam: float = ADV_LAMBDA,
    dtype=np.float64,
) -> dict[str, np.ndarray | float]:
    w_c = np.asarray(w_field, dtype=dtype)
    n = w_c.shape[0]
    _, gamma = q24_stratum_factor(n, n_bits=n_bits, dtype=dtype)

    w_l = np.roll(w_c, 1)
    w_r = np.roll(w_c, -1)
    laplacian = (w_l - dtype(2.0) * w_c) + w_r
    grad_w = dtype(0.5) * (w_r - w_l)

    nonlinear_adv = -dtype(lam) * w_c * grad_w
    w_next = w_c + (dtype(nu) * gamma * laplacian) + nonlinear_adv

    stabilized_lap = laplacian / (dtype(1.0) + dtype(0.5) * np.abs(laplacian))
    w_hindcast = w_c - (dtype(nu) * stabilized_lap) + nonlinear_adv

    local_energy = dtype(0.5) * (w_next * w_next + grad_w * grad_w)
    return {
        "w_next": w_next,
        "w_hindcast": w_hindcast,
        "peak_abs": float(np.max(np.abs(w_next))),
        "energy": float(np.sum(local_energy.astype(np.float64))),
        "laplacian_sum": float(np.sum(laplacian.astype(np.float64))),
        "forward_hindcast_mae": float(np.mean(np.abs(w_next - w_hindcast).astype(np.float64))),
    }
