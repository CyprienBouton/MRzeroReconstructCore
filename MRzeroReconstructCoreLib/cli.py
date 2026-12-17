"""Reconstruct MRzero simulated signals and save the results as NIfTI.

Example::

    mrzero-reconstruct signal_*.npy --sequence seq.seq --method GRAPPA -o out/

Writes ``<name>_<method>_image.nii.gz``, ``<name>_<method>_kspace.nii.gz``
and ``<name>_raw_kspace.nii.gz`` for every input signal.
"""

import argparse
import os

import numpy as np
import SimpleITK as sitk

from . import METHODS, MRzeroReconstructLogic


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("signals", nargs="+", help="simulated signal(s), .npy")
    parser.add_argument("--sequence", required=True, help="MRzero sequence, .seq or .pkl")
    parser.add_argument("--method", default="FFT", choices=METHODS)
    parser.add_argument("--noise", type=float, default=0.0,
                        help="Gaussian noise level relative to the signal maximum")
    parser.add_argument("--noise-ref", metavar="SIGNAL",
                        help="reference signal (.npy) whose maximum sets the noise level "
                             "(default: each signal itself); use the same one to compare signals")
    parser.add_argument("--seed", type=int,
                        help="random seed for the noise, reset before each signal so every "
                             "signal gets the same noise realisation (default: unseeded)")
    parser.add_argument("--nufft-shape", nargs=3, type=int, default=(128, 128, 1),
                        metavar=("NX", "NY", "NZ"), help="NUFFT/KWIC image matrix")
    parser.add_argument("--nufft-fov", nargs=3, type=float, metavar=("FX", "FY", "FZ"),
                        help="NUFFT/KWIC field of view in metres")
    parser.add_argument("--nufft-device", help="NUFFT/KWIC device: cuda (cuFINUFFT) or cpu "
                        "(FINUFFT); default: the GPU when available")
    parser.add_argument("--kwic-shells", type=int, default=10,
                        help="Number of equal-width KWIC shells (default: 10)")
    parser.add_argument("--kwic-shot-starts", nargs="+", type=int,
                        help="Zero-based shot-start repetition indices (default: infer from inversion pulses)")
    parser.add_argument("-o", "--output", default=".", help="output directory")
    args = parser.parse_args(argv)

    os.makedirs(args.output, exist_ok=True)
    logic = MRzeroReconstructLogic()
    failed = False
    for signal in args.signals:
        if args.seed is not None:
            np.random.seed(args.seed)
        entry, = logic.runMultipleReconstructions(
            [signal], args.sequence, method=args.method,
            signalPathRef=args.noise_ref, gaussian_noise_factor=args.noise,
            nufft_shape=args.nufft_shape, nufft_fov=args.nufft_fov,
            nufft_device=args.nufft_device, kwic_shells=args.kwic_shells,
            kwic_shot_starts=args.kwic_shot_starts)
        name = os.path.splitext(os.path.basename(entry["filename"]))[0]
        if entry["error"] is not None:
            failed = True
            print(f"[ERROR] {name}: {entry['error']}")
            continue
        image, kspace, raw_kspace = entry["result"]
        prefix = os.path.join(args.output, name)
        sitk.WriteImage(image, f"{prefix}_{args.method}_image.nii.gz")
        sitk.WriteImage(kspace, f"{prefix}_{args.method}_kspace.nii.gz")
        sitk.WriteImage(raw_kspace, f"{prefix}_raw_kspace.nii.gz")
        print(f"[OK] {name} -> {prefix}_*.nii.gz")

    return int(failed)


if __name__ == "__main__":
    raise SystemExit(main())
