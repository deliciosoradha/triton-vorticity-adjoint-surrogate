from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import vorticity_surrogate_cpu as ref


def test_harmonic_vorticity_symmetry_and_zero_mean():
    w0 = ref.init_harmonic_vorticity(16384, dtype=np.float64)
    # sin(4x)cos(12x) = 0.5*(sin(16x) - sin(8x)) has zero mean over [0, 2*pi)
    assert abs(float(np.mean(w0))) < 1e-12
    assert float(np.max(np.abs(w0))) <= 1.0 + 1e-12


def test_vorticity_surrogate_fp32_vs_fp64_and_laplacian_cancellation():
    n = 16384
    w64 = ref.init_harmonic_vorticity(n, dtype=np.float64)
    res64 = ref.step_vorticity_surrogate(w64, dtype=np.float64)
    res32 = ref.step_vorticity_surrogate(w64.astype(np.float32), dtype=np.float32)

    rel_l2_fwd = np.linalg.norm(res32["w_next"].astype(np.float64) - res64["w_next"]) / np.linalg.norm(res64["w_next"])
    rel_l2_inv = np.linalg.norm(res32["w_hindcast"].astype(np.float64) - res64["w_hindcast"]) / np.linalg.norm(res64["w_hindcast"])

    assert rel_l2_fwd < 1e-6
    assert rel_l2_inv < 1e-6
    assert abs(res64["laplacian_sum"]) < 1e-11
    assert res64["energy"] > 0.0


def test_rational_adjoint_limiter_prevents_blowup():
    n = 2048
    alt = np.where((np.arange(n) & 1) == 0, 5.0, -5.0)
    res = ref.step_vorticity_surrogate(alt, dtype=np.float64)
    assert np.all(np.isfinite(res["w_hindcast"]))
    assert float(np.max(np.abs(res["w_hindcast"]))) < 5.5
