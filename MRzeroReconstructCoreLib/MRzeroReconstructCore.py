"""High-level reconstruction entry point for MRzero simulated signals.

:class:`MRzeroReconstructLogic` is the API used by the 3D Slicer extension
``MRzeroReconstruct``. It loads a sequence (``.seq`` or pickled
``MRzeroCore.Sequence``) and a simulated signal (``.npy``), reconstructs it
and returns SimpleITK images ready to be loaded in Slicer.
"""

import os
import pickle
from typing import Optional, Sequence

import numpy as np
import SimpleITK as sitk
import torch

from . import nufft, reco_utils
from .RecoMRzero import RecoMRzero

#: Reconstruction methods accepted by ``runReconstruction`` (case-insensitive).
METHODS = ("FFT", "GRAPPA", "NUFFT", "KWIC", "Zero-filled")

#: Orientation of reconstructed MRzero images, chosen so that the image overlays the phantom
#: maps/masks exported by the MRzeroReconstruct Slicer module. Since 2026-12-10 that module's
#: PHANTOM_DIRECTION is this same matrix (0,1,0, 1,0,0, 0,0,1), matching the current
#: (un-mirrored) phantom files and their Slicer export.
#: The previous value (-1,0,0, 0,1,0, 0,0,1) left the image rotated 90 deg in-plane w.r.t. the phantom.
IMAGE_DIRECTION = (0.0, 1.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0)


#: Minimal Pulseq 1.5 file: a weak block pulse (MRzero starts a repetition at each pulse),
#: then one x trapezoid + ADC rotated by +90 deg about z (quaternion (cos 45, 0, 0, sin 45)).
#: Read with the Pulseq convention G_phys = R(q) G_log, its gradient points along +y; an
#: importer applying R^T gives -y, one ignoring the extension gives +x.
_ROTATION_PROBE_SEQ = """[VERSION]
major 1
minor 5
revision 0

[DEFINITIONS]
AdcRasterTime 1e-07
BlockDurationRaster 1e-05
GradientRasterTime 1e-05
RadiofrequencyRasterTime 1e-06
RequiredExtensions ROTATIONS

# NUM DUR RF  GX  GY  GZ  ADC  EXT
[BLOCKS]
1 10 1 0 0 0 0 0
2 100 0 1 0 0 1 1

# id ampl. mag_id phase_id time_shape_id center delay freqPPM phasePPM freq phase use
[RF]
1 250 1 2 0 5 0 0 0 0 0 e

# id amplitude rise flat fall delay
[TRAP]
1 100000 10 980 10 0

# id num dwell delay freqPPM phasePPM freq phase phase_id
[ADC]
1 10 100000 0 0 0 0 0 0

[EXTENSIONS]
1 1 1 0

extension ROTATIONS 1
1 0.7071067811865476 0 0 0.7071067811865476

[SHAPES]

shape_id 1
num_samples 10
1
0
0
7

shape_id 2
num_samples 10
0
0
8
"""

_rotation_convention = None


def mrzero_rotation_convention() -> int:
    """How the installed MRzeroCore applies the Pulseq ROTATIONS extension.

    Returns +1 for the Pulseq convention (G_phys = R(q) G_log), -1 if it applies the
    transpose R(q)^T (pulseq-rs before CyprienBouton/MRzero-Core 1f3bca4), 0 if it
    ignores the extension or cannot read it (MRzeroCore 1.1.x panics). Measured once
    on a one-block probe sequence and cached.
    """
    global _rotation_convention
    if _rotation_convention is None:
        import tempfile
        import MRzeroCore as mr0
        fd, path = tempfile.mkstemp(suffix=".seq")
        try:
            with os.fdopen(fd, "w") as f:
                f.write(_ROTATION_PROBE_SEQ)
            try:
                seq = mr0.Sequence.import_file(path)
            except (KeyboardInterrupt, SystemExit):
                raise
            except BaseException as e:  # older pulseq-rs panics (pyo3 PanicException) on rotations
                print(f"[load_sequence] MRzeroCore cannot read the ROTATIONS extension: {e}")
                _rotation_convention = 0
                return _rotation_convention
        finally:
            os.remove(path)
        if len(seq) == 0:
            raise RuntimeError("ROTATIONS probe sequence imported without repetitions")
        moment = sum(rep.gradm.sum(0) for rep in seq)
        gx, gy = float(moment[0]), float(moment[1])
        if abs(gy) > 10 * abs(gx):
            _rotation_convention = 1 if gy > 0 else -1
        elif abs(gx) > 10 * abs(gy):
            _rotation_convention = 0
        else:
            raise RuntimeError(f"Unexpected ROTATIONS probe gradient moment {moment.tolist()}")
    return _rotation_convention


def _seq_uses_rotations(sequencePath: str) -> bool:
    with open(sequencePath, "r", errors="replace") as f:
        for line in f:
            if line.startswith("extension ROTATIONS") or (
                line.startswith("RequiredExtensions") and "ROTATIONS" in line
            ):
                return True
            if line.startswith("[SHAPES]"):
                break
    return False


def _conjugate_rotations(sequencePath: str, outPath: str) -> int:
    """Copy a .seq with every ROTATIONS quaternion (w, x, y, z) replaced by (w, -x, -y, -z)."""
    count, in_rot = 0, False
    with open(sequencePath, "r") as src, open(outPath, "w") as dst:
        for line in src:
            s = line.strip()
            if line.startswith("extension "):
                in_rot = line.split()[1] == "ROTATIONS"
            elif line.startswith("[") or line.startswith("extension"):
                in_rot = False
            elif in_rot and s and not s.startswith("#"):
                f = s.split()
                if len(f) == 5:
                    line = f"{f[0]} {f[1]} {-float(f[2]):.17g} {-float(f[3]):.17g} {-float(f[4]):.17g}\n"
                    count += 1
            dst.write(line)
    return count


def load_sequence(sequencePath: str):
    """Load an MRzero sequence from a Pulseq ``.seq`` file or a pickled ``.pkl``.

    Sequences using the Pulseq 1.5 ROTATIONS extension are read with the Pulseq
    convention G_phys = R(q) G_log whatever the installed MRzeroCore does: if it
    applies R^T, the quaternions are conjugated in a temporary copy first; if it
    ignores the extension, a RuntimeError is raised.

    ``.pkl`` files are unpickled: only load files you trust.
    """
    sequencePath = os.path.normpath(os.fspath(sequencePath))
    if sequencePath.endswith(".seq"):
        import MRzeroCore as mr0
        if not _seq_uses_rotations(sequencePath):
            return mr0.Sequence.import_file(sequencePath)
        convention = mrzero_rotation_convention()
        if convention == 1:
            return mr0.Sequence.import_file(sequencePath)
        if convention == 0:
            raise RuntimeError(
                f"{sequencePath} uses the Pulseq ROTATIONS extension, which the installed "
                "MRzeroCore cannot read or ignores: install MRzeroCore 1.6.1 or later, ideally "
                "git+https://github.com/CyprienBouton/MRzero-Core@unique_voxel (applies R directly)."
            )
        import tempfile
        fd, tmp = tempfile.mkstemp(suffix=".seq")
        os.close(fd)
        try:
            n = _conjugate_rotations(sequencePath, tmp)
            print(f"[load_sequence] MRzeroCore applies ROTATIONS as R^T: conjugated {n} quaternions")
            return mr0.Sequence.import_file(tmp)
        finally:
            os.remove(tmp)
    if sequencePath.endswith(".pkl"):
        import MRzeroCore  # noqa: F401  (classes needed to unpickle the sequence)
        with open(sequencePath, "rb") as f:
            return pickle.load(f)
    raise ValueError(f"Unsupported sequence file format: {sequencePath} (expected .seq or .pkl)")


class MRzeroReconstructLogic:
    """Reconstruct MRzero simulated signals into SimpleITK volumes."""

    # ================================================================
    # HELPERS (kept as static methods for backward compatibility)
    # ================================================================

    @staticmethod
    def add_gaussian_noise(signal: np.ndarray, signal_ref: np.ndarray,
                           noise_factor: float) -> np.ndarray:
        """Add complex white Gaussian noise to a simulated signal.

        The standard deviations of the real and imaginary noise are
        ``noise_factor * max(Re(signal_ref))`` and
        ``noise_factor * max(Im(signal_ref))`` respectively.
        """
        noise_std_real = signal_ref.real.max() * noise_factor
        noise_std_imag = signal_ref.imag.max() * noise_factor
        real = signal.real + np.random.normal(0, noise_std_real, signal.real.shape)
        imag = signal.imag + np.random.normal(0, noise_std_imag, signal.imag.shape)
        return real + 1j * imag

    @staticmethod
    def kspace_to_sitk(kspace: torch.Tensor) -> sitk.Image:
        """Multi-coil k-space -> log-compressed RSS display volume (centred, unit spacing)."""
        return reco_utils.kspace_to_sitk(kspace, center_volume=True)

    @staticmethod
    def center_origin(sitk_img: sitk.Image) -> sitk.Image:
        """Put physical (0, 0, 0) at the centre of the volume."""
        return reco_utils.center_origin(sitk_img)

    @staticmethod
    def make_sitk_image(volume: torch.Tensor,
                        spacing: Sequence[float] = (1.0, 1.0, 1.0),
                        origin: Sequence[float] = (0.0, 0.0, 0.0),
                        direction: Sequence[float] = reco_utils.IDENTITY_DIRECTION,
                        center_volume: bool = False) -> sitk.Image:
        """Real ``[z, y, x]`` tensor -> float32 SimpleITK image."""
        return reco_utils.make_sitk_image(volume, spacing=spacing, origin=origin,
                                          direction=direction, center_volume=center_volume)

    # ================================================================
    # MAIN RECONSTRUCTION
    # ================================================================

    def runReconstruction(
        self,
        signalPath: str,
        sequencePath: str,
        method: str = "FFT",
        kernelSize: Sequence[int] = (4, 1, 5),
        reg: float = 1e-4,
        tol: float = 0.1,
        reg_cs: float = 0.1,
        reference_scan: str = "mode",
        signalPathRef: Optional[str] = None,
        gaussian_noise_factor: float = 0.0,
        doRemoveNavigator: bool = True,
        af: Optional[Sequence[int]] = None,
        nufft_shape: Sequence[int] = (128, 128, 1),
        nufft_fov: Optional[Sequence[float]] = None,
        kwic_shells: int = 10,
        kwic_shot_starts: Optional[Sequence[int]] = None,
        nufft_device: Optional[str] = None,
    ):
        """Reconstruct one simulated signal.

        Args:
            signalPath: ``.npy`` simulated signal ``[n_samples, ncoils]``.
            sequencePath: ``.seq`` or ``.pkl`` MRzero sequence used for the
                simulation.
            method: One of ``METHODS`` (case-insensitive).
            kernelSize: GRAPPA kernel ``(ky, kz, kx)``.
            reg: GRAPPA Tikhonov regularisation.
            tol: Zero-filled: relative tolerance on the recovery duration.
            reg_cs: Zero-filled: L1-wavelet regularisation.
            reference_scan: Zero-filled: reference duration, ``"mode"`` or
                ``"min"``.
            signalPathRef: optional reference signal whose maximum sets the
                noise level; defaults to the signal itself.
            gaussian_noise_factor: noise standard deviation relative to the
                maximum of the reference signal (0 = no noise).
            doRemoveNavigator: discard navigator blocks
                (:meth:`RecoMRzero.remove_navigator`).
            nufft_shape: NUFFT image dimensions (x, y, z).
            nufft_fov: NUFFT field of view (x, y, z) in metres. None estimates
                the sampling FOV from uniform radial readout spacing.
            kwic_shells: Number of equal-width radial shells (default 10).
            kwic_shot_starts: Optional zero-based sequence repetition indices
                starting shots. Defaults to detecting near-180-degree pulses.
            nufft_device: device for NUFFT and KWIC: "cuda" (cuFINUFFT) or
                "cpu" (FINUFFT). None uses the GPU when PyTorch sees one and
                cuFINUFFT is installed, else the CPU.
            af: GRAPPA acceleration ``(af_y, af_z)``; ``None`` = estimated.

        Returns:
            ``(image_sitk, reconstruction_kspace_sitk, raw_kspace_sitk)``:
            the magnitude image (RSS over coils, physical spacing in mm,
            centred on the origin), the k-space corresponding to that image
            and the gridded raw k-space, both as log-magnitude display
            volumes.
        """
        method_key = method.strip().upper()
        if method_key not in {m.upper() for m in METHODS}:
            raise ValueError(
                f"Unknown reconstruction method: {method}. "
                f"Available methods: {', '.join(METHODS)}."
            )

        reco = RecoMRzero(load_sequence(sequencePath))

        signal_np = np.load(signalPath)
        if gaussian_noise_factor > 0.0:
            signal_ref_np = np.load(signalPathRef) if signalPathRef is not None else signal_np
            signal_np = self.add_gaussian_noise(signal_np, signal_ref_np, gaussian_noise_factor)
        signal = torch.from_numpy(np.asarray(signal_np))

        # ------------------------------------------------------------
        # Raw Cartesian k-space
        # ------------------------------------------------------------
        if doRemoveNavigator:
            reco.remove_navigator()
        if method_key in {"NUFFT", "KWIC"}:
            signal = signal.to(nufft.resolve_device(nufft_device))
            if method_key == "KWIC":
                output = reco.kwic_reconstruct(signal, nufft_shape, nufft_fov,
                                               kwic_shells, kwic_shot_starts)
            else:
                output = reco.nufft_reconstruct(signal, nufft_shape, nufft_fov)
            output = output.cpu()
            reconstruction_kspace = reco_utils.centered_fft(output)
            # Nonuniform samples have no Cartesian raw volume. Display their
            # reconstructed Cartesian spectrum in this API's third volume.
            raw_kspace_sitk = self.kspace_to_sitk(reconstruction_kspace)
        else:
            raw_kspace, _, _, _ = reco.cartesian_kspace_grid(signal)
            raw_kspace_sitk = self.kspace_to_sitk(raw_kspace)

            # ------------------------------------------------------------
            # Reconstruction
            # ------------------------------------------------------------
            if method_key == "FFT":
                reconstruction_kspace, _ = reco.center_kspace(raw_kspace)
                output = reco.fft_reconstruct(reconstruction_kspace)

            elif method_key == "GRAPPA":
                kspace, center = reco.center_kspace(raw_kspace)
                acs = reco.get_acs_from_kspace(kspace, center)
                reconstruction_kspace = reco.grappa_reconstruct(
                    kspace, acs, af=af, kernel_size=kernelSize, reg=reg
                )
                output = reco.fft_reconstruct(reconstruction_kspace)

            else:  # "ZERO-FILLED"
                output = reco.zero_filled_cs(
                    raw_kspace,
                    tolerance=tol,
                    regularization=reg_cs,
                    reference_scan=reference_scan,
                )
                # K-space consistent with the coil-combined CS image.
                reconstruction_kspace = reco_utils.centered_fft(output, dims=(0, 1, 2))

        # ------------------------------------------------------------
        # Coil combination and conversion
        # ------------------------------------------------------------
        magnitude = reco_utils.rss(output, dim=-1) if output.dim() == 4 else output.abs()
        image_sitk = self.make_sitk_image(
            magnitude.permute(2, 1, 0),
            spacing=reco.get_spacing(magnitude.shape),
            direction=IMAGE_DIRECTION,
            center_volume=True,
        )
        reconstruction_kspace_sitk = self.kspace_to_sitk(reconstruction_kspace)

        return image_sitk, reconstruction_kspace_sitk, raw_kspace_sitk

    # ================================================================
    # MULTIPLE-FILE RECONSTRUCTION
    # ================================================================

    def runMultipleReconstructions(self, signalPaths, sequencePath, method="FFT", **kwargs):
        """Run :meth:`runReconstruction` on several signals with one sequence.

        Extra keyword arguments are forwarded to :meth:`runReconstruction`.
        Errors are caught per file.

        Returns:
            list of ``{"filename", "result", "error"}`` dicts, where ``result``
            is the tuple returned by :meth:`runReconstruction` (or None) and
            ``error`` the error message (or None).
        """
        results = []
        for signalPath in signalPaths:
            try:
                result = self.runReconstruction(signalPath, sequencePath, method, **kwargs)
                results.append({"filename": signalPath, "result": result, "error": None})
            except Exception as exc:  # keep going with the other files
                results.append({"filename": signalPath, "result": None, "error": str(exc)})
        return results
