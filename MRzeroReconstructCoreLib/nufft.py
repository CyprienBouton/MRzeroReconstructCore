"""Non-uniform FFT: cuFINUFFT on a CUDA device, FINUFFT on the CPU.

Frequencies ``omega`` are in radians per voxel, within [-pi, pi], with one
row per image axis (shape ``[ndim, K]``). Voxel index ``r`` counts from the
grid centre, ``r = -N/2 ... N/2 - 1`` along an axis of ``N`` voxels.

* :meth:`NufftOperator.adjoint` (type 1) is the plain sum
  ``x(r) = sum_j y_j exp(+i omega_j . r)``, without normalisation.
* :meth:`NufftOperator.forward` (type 2) is
  ``y_j = sum_r x(r) exp(-i omega_j . r)``.

Both libraries run in single precision (complex64) with relative accuracy
:func:`tolerance` (``EPS`` on small grids). Leading dimensions of the data
are batched as independent transforms that share the sample positions.
"""

from importlib.util import find_spec
from typing import Optional, Sequence, Union

import numpy as np
import torch

#: Requested relative accuracy of the transforms on small grids.
EPS = 1e-5

#: Fine-grid oversampling of the Pipe-Menon density iteration.
_DENSITY_UPSAMPLING = 2

Device = Union[str, torch.device, None]


def tolerance(shape: Sequence[int]) -> float:
    """Relative accuracy requested for a transform on grid ``shape``.

    In single precision the rounding error of a transform grows with the grid
    size, about ``float32 epsilon * max(shape)``; FINUFFT rejects a tolerance
    below that bound. Twice the bound, and at least ``EPS``, gives 6e-5 on a
    256 grid and 1.2e-4 on a 512 grid.
    """
    return max(EPS, 2 * float(np.finfo(np.float32).eps) * max(shape))


def gpu_available() -> bool:
    """True when PyTorch sees a CUDA device and cuFINUFFT is installed."""
    return torch.cuda.is_available() and find_spec("cufinufft") is not None


def default_device() -> torch.device:
    """``cuda`` when :func:`gpu_available`, else ``cpu``."""
    return torch.device("cuda" if gpu_available() else "cpu")


def resolve_device(device: Device = None) -> torch.device:
    """Device for a transform: ``None`` picks :func:`default_device`.

    A CUDA device needs cuFINUFFT (``pip install cufinufft``); the CPU uses
    FINUFFT (``pip install finufft``).
    """
    device = default_device() if device is None else torch.device(device)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA NUFFT device was requested but PyTorch sees no GPU.")
        if find_spec("cufinufft") is None:
            raise ImportError("A NUFFT on a CUDA device needs cuFINUFFT: pip install cufinufft")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
    elif device.type == "cpu":
        if find_spec("finufft") is None:
            raise ImportError("A NUFFT on the CPU needs FINUFFT: pip install finufft")
    else:
        raise ValueError(f"Unsupported NUFFT device: {device}.")
    return device


class NufftOperator:
    """Type 1 and type 2 transforms of one sample set on an image grid.

    Plans are made on first use and reused, so repeated calls (one per coil,
    say) pay for sorting the sample positions once.

    Args:
        omega: ``[ndim, K]`` frequencies in radians per voxel, within [-pi, pi].
        shape: image grid, ``ndim`` sizes.
        device: see :func:`resolve_device`.
        spread_only: skip the FFT and the kernel deconvolution. The adjoint
            then spreads the samples onto ``shape`` with the interpolation
            kernel, and the forward interpolates from it; ``shape`` is the
            fine grid. Used by :func:`pipe_density`.
    """

    def __init__(self, omega, shape: Sequence[int], device: Device = None,
                 spread_only: bool = False):
        self.device = resolve_device(device)
        self.shape = tuple(int(n) for n in shape)
        omega = torch.as_tensor(omega).detach()
        if omega.ndim != 2 or omega.shape[0] != len(self.shape):
            raise ValueError("NUFFT frequencies must have shape [ndim, samples] "
                             "with one row per image axis.")
        if not torch.isfinite(omega).all() or omega.abs().max() > np.pi * 1.001:
            raise ValueError("NUFFT frequencies must be finite and within [-pi, pi].")
        self.n_samples = omega.shape[1]
        self._points = [self._to_backend(row, torch.float32) for row in omega]
        self._spread_only = spread_only
        self._plans = {}

    # -- backend conversion ---------------------------------------------------

    @property
    def _gpu(self) -> bool:
        return self.device.type == "cuda"

    def _to_backend(self, data, dtype):
        """Contiguous ``dtype`` copy: a torch CUDA tensor or a NumPy array."""
        data = torch.as_tensor(data).detach().to(dtype)
        if self._gpu:
            return data.to(self.device).contiguous()
        return np.ascontiguousarray(data.cpu().numpy())

    def _plan(self, kind: int, n_trans: int):
        key = (kind, n_trans)
        if key not in self._plans:
            common = dict(n_trans=n_trans, eps=tolerance(self.shape),
                          isign=1 if kind == 1 else -1, dtype="complex64")
            if self._gpu:
                import cufinufft
                options = {"gpu_device_id": self.device.index}
                if self._spread_only:
                    options.update(gpu_spreadinterponly=1, upsampfac=float(_DENSITY_UPSAMPLING))
                plan = cufinufft.Plan(kind, self.shape, **common, **options)
            else:
                import finufft
                options = {}
                if self._spread_only:
                    options.update(spreadinterponly=1, upsampfac=float(_DENSITY_UPSAMPLING))
                plan = finufft.Plan(kind, self.shape, **common, **options)
            plan.setpts(*self._points)
            self._plans[key] = plan
        return self._plans[key]

    def _run(self, kind: int, data: torch.Tensor, batch: tuple, out_shape: tuple):
        n_trans = int(np.prod(batch, dtype=int))
        plan = self._plan(kind, n_trans)
        result = plan.execute(self._to_backend(data, torch.complex64))
        result = torch.as_tensor(result, device=self.device)
        return result.reshape(*batch, *out_shape)

    # -- transforms -----------------------------------------------------------

    def adjoint(self, samples) -> torch.Tensor:
        """Type 1: samples ``[..., K]`` to images ``[..., *shape]`` (complex64)."""
        samples = torch.as_tensor(samples)
        if samples.shape[-1] != self.n_samples:
            raise ValueError("NUFFT samples and frequencies have different lengths.")
        batch = tuple(samples.shape[:-1])
        flat = samples.reshape(-1, self.n_samples) if batch else samples
        return self._run(1, flat, batch, self.shape)

    def forward(self, images) -> torch.Tensor:
        """Type 2: images ``[..., *shape]`` to samples ``[..., K]`` (complex64)."""
        images = torch.as_tensor(images)
        ndim = len(self.shape)
        if tuple(images.shape[images.ndim - ndim:]) != self.shape:
            raise ValueError(f"NUFFT images must end with the grid shape {self.shape}.")
        batch = tuple(images.shape[:images.ndim - ndim])
        flat = images.reshape(-1, *self.shape) if batch else images
        return self._run(2, flat, batch, (self.n_samples,))


def adjoint(samples, omega, shape: Sequence[int], device: Device = None) -> torch.Tensor:
    """One-off :meth:`NufftOperator.adjoint`."""
    return NufftOperator(omega, shape, device).adjoint(samples)


def forward(images, omega, device: Device = None) -> torch.Tensor:
    """One-off :meth:`NufftOperator.forward`; the grid is the trailing ``omega.shape[0]`` axes."""
    omega = torch.as_tensor(omega)
    images = torch.as_tensor(images)
    shape = tuple(images.shape[images.ndim - omega.shape[0]:])
    return NufftOperator(omega, shape, device).forward(images)


def pipe_density(omega, shape: Sequence[int], iterations: int = 10,
                 device: Device = None) -> torch.Tensor:
    """Pipe-Menon density compensation weights (MRM 1999;41:179-186).

    Iterates ``w <- w / |C * w|``, where ``C * w`` spreads the weighted
    samples onto a grid ``2 x shape`` with the interpolation kernel and reads
    the result back at the samples. The weights are then scaled to the
    k-space area (volume) each sample covers, in units of one grid cell of
    ``shape``: a fully sampled Cartesian grid gets weights close to one.

    Args:
        omega: ``[ndim, K]`` frequencies in radians per voxel.
        shape: image grid the weights are meant for.
        iterations: Pipe-Menon iterations.
        device: see :func:`resolve_device`.

    Returns:
        ``[K]`` float32 weights on the transform device.
    """
    shape = tuple(int(n) for n in shape)
    fine = tuple(_DENSITY_UPSAMPLING * n for n in shape)
    operator = NufftOperator(omega, fine, device, spread_only=True)
    weights = torch.ones(operator.n_samples, dtype=torch.complex64, device=operator.device)
    for _ in range(iterations):
        response = operator.forward(operator.adjoint(weights)).abs()
        weights = weights / response.clamp_min(torch.finfo(torch.float32).tiny)

    # For a uniform density of rho samples per fine cell the iteration
    # converges to w = 1 / (rho * S), S being the integral of the kernel
    # autocorrelation, (sum of the kernel over the fine grid)^2. The area per
    # sample, 1 / rho fine cells, is then w * S fine cells, or w * S / u^d
    # cells of ``shape``.
    origin = NufftOperator(torch.zeros(len(shape), 1), fine, operator.device, spread_only=True)
    kernel_sum = origin.adjoint(torch.ones(1)).real.sum()
    scale = kernel_sum ** 2 / _DENSITY_UPSAMPLING ** len(shape)
    return (weights.real * scale).to(torch.float32)
