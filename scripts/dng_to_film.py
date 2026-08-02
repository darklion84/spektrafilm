"""DNG -> linear scene-referred float RGB -> spektrafilm simulate.

Demonstrates the full path an iOS app would use server-side:
  1. ProRAW DNG comes in from the camera
  2. rawpy demosaics with no tonemap, linear gamma, ProPhoto primaries
  3. Result fed to spektrafilm.simulate() with chosen film + paper

Usage:
    python scripts/dng_to_film.py <input.dng> [--film NAME] [--paper NAME] [--scale 0.25]
"""

from __future__ import annotations
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import rawpy

from spektrafilm import init_params, simulate
from spektrafilm.utils.io import save_image_oiio


def dng_to_linear(path: Path) -> np.ndarray:
    """Decode a DNG into linear scene-referred float32 RGB in ProPhoto primaries.

    Returns array shape (H, W, 3), values in [0, 1] but unbounded highlights possible.
    """
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            output_color=rawpy.ColorSpace.ProPhoto,
            output_bps=16,
            gamma=(1, 1),
            no_auto_bright=True,
            use_camera_wb=True,
            user_flip=0,
        )
    return (rgb.astype(np.float32) / 65535.0)


def maybe_downscale(image: np.ndarray, scale: float) -> np.ndarray:
    if scale >= 0.999:
        return image
    from skimage.transform import resize as sk_resize
    h, w = image.shape[:2]
    new_shape = (int(h * scale), int(w * scale), image.shape[2])
    out = sk_resize(image, new_shape, order=1, anti_aliasing=True,
                    preserve_range=True).astype(np.float32)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("--film", default="kodak_portra_400")
    ap.add_argument("--paper", default="kodak_portra_endura")
    ap.add_argument("--scale", type=float, default=1.0,
                    help="Downscale linear input before sim (0.5 = half-res, etc.)")
    ap.add_argument("--out", type=Path, default=Path("dng_out"))
    ap.add_argument("--negative-scan", action="store_true",
                    help="Skip print stage (faster, like 'scanned negative' look)")
    args = ap.parse_args()
    args.out.mkdir(exist_ok=True)

    print(f"[1/3] Decoding DNG: {args.input}")
    t0 = time.perf_counter()
    linear = dng_to_linear(args.input)
    print(f"  decoded {linear.shape} in {time.perf_counter()-t0:.2f}s "
          f"range=[{linear.min():.4f},{linear.max():.4f}] mean={linear.mean():.4f}")

    if args.scale < 1.0:
        print(f"[2/3] Downscaling to {args.scale}x")
        linear = maybe_downscale(linear, args.scale)
        print(f"  -> {linear.shape}")
    else:
        print("[2/3] Full resolution (no downscale)")

    print(f"[3/3] Simulating: film={args.film} paper={args.paper} "
          f"negative_scan={args.negative_scan}")
    params = init_params(film_profile=args.film, print_profile=args.paper)
    params.camera.exposure_compensation_ev = 0.0
    params.enlarger.print_exposure = 0.5
    params.io.scan_film = args.negative_scan

    t1 = time.perf_counter()
    result = simulate(linear, params, print_timings=True)
    print(f"  simulate took {time.perf_counter()-t1:.2f}s")

    stub = args.input.stem
    suffix = "negative_scan" if args.negative_scan else "print"
    out_path = args.out / f"{stub}_{args.film}_{args.paper}_{suffix}_s{args.scale}.jpg"
    save_image_oiio(str(out_path), result)
    print(f"\nSaved -> {out_path}")

    # Also save the raw linear decode for reference
    ref_path = args.out / f"{stub}_linear_decode_s{args.scale}.jpg"
    save_image_oiio(str(ref_path), np.clip(linear * 4.0, 0, 1).astype(np.float32))
    print(f"Reference (linear*4 clipped) -> {ref_path}")


if __name__ == "__main__":
    main()
