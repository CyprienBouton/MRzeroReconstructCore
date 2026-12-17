"""NUFFT backend: sign and scale conventions, Pipe-Menon weights, CPU/GPU agreement."""

import math

import numpy as np
import pytest
import torch

from MRzeroReconstructCoreLib import nufft, reco_utils


def _cartesian_omega(shape):
    """Frequencies of every point of a centred Cartesian grid, in grid order."""
    axes = [2 * math.pi * (torch.arange(n) - n // 2) / n for n in shape]
    return torch.stack(torch.meshgrid(*axes, indexing="ij")).reshape(len(shape), -1)


def test_adjoint_of_full_cartesian_grid_is_centred_inverse_dft():
    shape = (12, 10)
    kspace = torch.randn(2, *shape, dtype=torch.complex64)
    image = nufft.adjoint(kspace.reshape(2, -1), _cartesian_omega(shape), shape, "cpu")
    expected = reco_utils.centered_ifft(kspace, dims=(1, 2), norm="forward")
    torch.testing.assert_close(image, expected, rtol=1e-4, atol=1e-4 * expected.abs().max())


def test_forward_is_the_adjoint_transpose():
    rng = np.random.default_rng(0)
    omega = torch.as_tensor(rng.uniform(-np.pi, np.pi, (3, 500)), dtype=torch.float32)
    operator = nufft.NufftOperator(omega, (8, 6, 4), "cpu")
    x = torch.randn(8, 6, 4, dtype=torch.complex64)
    y = torch.randn(500, dtype=torch.complex64)
    lhs = (operator.forward(x).conj() * y).sum()
    rhs = (x.conj() * operator.adjoint(y)).sum()
    assert abs(lhs - rhs) < 1e-4 * abs(rhs)


def test_pipe_weights_are_the_area_per_sample():
    # Fully sampled Cartesian grid: one grid cell per sample.
    shape = (16, 16)
    weights = nufft.pipe_density(_cartesian_omega(shape), shape, device="cpu")
    assert weights.mean().item() == pytest.approx(1, abs=0.03)
    assert (weights.max() - weights.min()).item() < 1e-3

    # 2D radial, 2 n_spokes samples per ring of radius |c|: area pi |c| / n_spokes.
    n_spokes, n = 101, 32
    radius = torch.arange(-n // 2, n // 2)
    angle = torch.arange(n_spokes) * math.pi / n_spokes
    direction = torch.stack((torch.cos(angle), torch.sin(angle)), 1)
    omega = (direction[:, None, :] * radius[None, :, None] * 2 * math.pi / n).reshape(-1, 2).T
    weights = nufft.pipe_density(omega, (n, n), device="cpu").reshape(n_spokes, n)
    for c in (4, 8):
        assert weights[:, n // 2 + c].mean().item() == pytest.approx(
            math.pi * c / n_spokes, rel=0.02)


def test_default_device_without_gpu_is_cpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert nufft.resolve_device(None).type == "cpu"


@pytest.mark.skipif(not nufft.gpu_available(), reason="needs a CUDA GPU and cuFINUFFT")
def test_cufinufft_matches_finufft():
    rng = np.random.default_rng(1)
    omega = torch.as_tensor(rng.uniform(-np.pi, np.pi, (2, 2000)), dtype=torch.float32)
    samples = torch.randn(3, 2000, dtype=torch.complex64)
    cpu = nufft.adjoint(samples, omega, (20, 24), "cpu")
    gpu = nufft.adjoint(samples, omega, (20, 24), "cuda").cpu()
    assert (gpu - cpu).norm() / cpu.norm() < 1e-4
    w_cpu = nufft.pipe_density(omega, (20, 24), device="cpu")
    w_gpu = nufft.pipe_density(omega, (20, 24), device="cuda").cpu()
    # cuFINUFFT and FINUFFT choose slightly different spreading kernels, so
    # the Pipe-Menon weights differ by about 1 %; their mean agrees closely.
    assert (w_gpu - w_cpu).norm() / w_cpu.norm() < 0.03
    assert abs(w_gpu.mean() - w_cpu.mean()) < 0.005 * w_cpu.mean()


def test_large_grid_runs_in_single_precision():
    # FINUFFT rejects single-precision tolerances below ~epsilon * grid size.
    omega = torch.zeros(2, 4)
    image = nufft.adjoint(torch.ones(4, dtype=torch.complex64), omega, (300, 300), "cpu")
    assert image.shape == (300, 300)
    weights = nufft.pipe_density(omega, (300, 300), iterations=1, device="cpu")
    assert torch.isfinite(weights).all()
