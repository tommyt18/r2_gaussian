"""Convert a ZYX TIFF stack to the R2-Gaussian focus-stack data format."""

import argparse
import json
from pathlib import Path

import numpy as np
import tifffile


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path, help="Input TIFF with axes Z,Y,X")
    parser.add_argument("output", type=Path, help="Output dataset directory")
    parser.add_argument("--xy-step", type=float, required=True)
    parser.add_argument("--z-step", type=float, required=True)
    parser.add_argument("--clip-min", type=float, default=None)
    parser.add_argument("--clip-max", type=float, default=None)
    parser.add_argument(
        "--focus-sigma",
        type=float,
        default=None,
        help="Physical axial sigma; defaults to --z-step (Nyquist estimate)",
    )
    args = parser.parse_args()

    raw = tifffile.imread(args.input)
    if raw.ndim != 3:
        raise ValueError(f"Expected a ZYX TIFF, got shape {raw.shape}")
    nz, ny, nx = raw.shape
    raw_float = raw.astype(np.float32)
    clip_min = float(raw_float.min() if args.clip_min is None else args.clip_min)
    clip_max = float(raw_float.max() if args.clip_max is None else args.clip_max)
    if clip_max <= clip_min:
        raise ValueError("clip-max must be greater than clip-min")
    normalized_zyx = (
        np.clip(raw_float, clip_min, clip_max) - clip_min
    ) / (clip_max - clip_min)
    volume_xyz = np.ascontiguousarray(normalized_zyx.transpose(2, 1, 0))

    physical_spacing = np.array(
        [args.xy_step, args.xy_step, args.z_step], dtype=np.float64
    )
    physical_size = physical_spacing * np.array([nx, ny, nz])
    scene_scale = 2.0 / physical_size.max()
    spacing = physical_spacing * scene_scale
    size = physical_size * scene_scale
    focus_sigma = (
        args.z_step if args.focus_sigma is None else args.focus_sigma
    ) * scene_scale
    z_centers = (
        (np.arange(nz, dtype=np.float64) + 0.5) * spacing[2]
        - 0.5 * size[2]
    )

    args.output.mkdir(parents=True, exist_ok=True)
    np.save(args.output / "vol_gt.npy", volume_xyz)
    metadata = {
        "data_format": "r2_gaussian_zstack_v1",
        "zstack": "vol_gt.npy",
        "vol": "vol_gt.npy",
        "scanner": {
            "mode": "slice",
            "filter": None,
            "DSD": 1.0,
            "DSO": 0.0,
            "nDetector": [ny, nx],
            "sDetector": [float(size[1]), float(size[0])],
            "dDetector": [float(spacing[1]), float(spacing[0])],
            "nVoxel": [nx, ny, nz],
            "sVoxel": size.tolist(),
            "dVoxel": spacing.tolist(),
            "offOrigin": [0.0, 0.0, 0.0],
            "offDetector": [0.0, 0.0],
            "focus_sigma": float(focus_sigma),
            "voxel_order": "xyz",
            "voxel_size_physical": physical_spacing.tolist(),
            "world_scale": float(scene_scale),
            "intensity_clip": [clip_min, clip_max],
            "source": {
                "file": args.input.name,
                "raw_shape": list(raw.shape),
                "raw_axes": "ZYX",
                "raw_dtype": str(raw.dtype),
            },
        },
        "proj_train": [
            {"angle": 0.0, "z": float(z), "slice_index": i}
            for i, z in enumerate(z_centers)
        ],
        "proj_test": [],
    }
    with open(args.output / "meta_data.json", "w") as handle:
        json.dump(metadata, handle, indent=4)

    print(f"Wrote {volume_xyz.shape} XYZ z-stack to {args.output}")
    print(f"Scene scale: {scene_scale:g}; focus sigma: {focus_sigma:g}")


if __name__ == "__main__":
    main()
