"""Render a grid of variants of one DNG at preview scale (fast)."""

from __future__ import annotations
import time
from pathlib import Path

import numpy as np
import rawpy

from spektrafilm import init_params, simulate
from spektrafilm.utils.io import save_image_oiio
from skimage.transform import resize as sk_resize


def dng_to_linear(path: Path) -> np.ndarray:
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            output_color=rawpy.ColorSpace.ProPhoto,
            output_bps=16, gamma=(1, 1),
            no_auto_bright=True, use_camera_wb=True, user_flip=0,
        )
    return (rgb.astype(np.float32) / 65535.0)


def downscale(image, scale):
    h, w = image.shape[:2]
    return sk_resize(image, (int(h*scale), int(w*scale), 3),
                     order=1, anti_aliasing=True, preserve_range=True).astype(np.float32)


VARIANTS = [
    # (label, film, paper, ev, print_exp, y_shift, m_shift, scan_film)
    ("portra400_endura_default",         "kodak_portra_400",      "kodak_portra_endura", 0.0, 0.5,  0,  0, False),
    ("portra400_endura_warm",            "kodak_portra_400",      "kodak_portra_endura", 1.0, 0.5, 17,  9, False),
    ("portra400_endura_neg_scan",        "kodak_portra_400",      "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("portra400_endura_ev+1_neg",        "kodak_portra_400",      "kodak_portra_endura", 1.0, 0.5,  0,  0, True),
    ("portra800_endura_neg_scan",        "kodak_portra_800",      "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("ektacolor_edge_neg",               "kodak_ektacolor_edge",  "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("gold200_neg",                      "kodak_gold_200",        "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("ultramax400_neg",                  "kodak_ultramax_400",    "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("fuji_c200_neg",                    "fujifilm_c200",         "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("fuji_xtra400_neg",                 "fujifilm_xtra_400",     "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("fuji_pro400h_neg",                 "fujifilm_pro_400h",     "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("velvia100_neg",                    "fujifilm_velvia_100",   "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("kodachrome64_neg",                 "kodak_kodachrome_64",   "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("vision3_50d_neg",                  "kodak_vision3_50d",     "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
    ("vision3_200t_neg",                 "kodak_vision3_200t",    "kodak_portra_endura", 0.0, 0.5,  0,  0, True),
]


def main():
    src = Path("test_dng/iphone12pro_IMG_1361.DNG")
    out = Path("variants_out"); out.mkdir(exist_ok=True)
    print(f"Decode {src}")
    linear = downscale(dng_to_linear(src), 0.25)
    print(f"  -> {linear.shape}")

    for i, v in enumerate(VARIANTS, 1):
        label, film, paper, ev, pe, ys, ms, neg = v
        print(f"\n[{i}/{len(VARIANTS)}] {label}")
        params = init_params(film_profile=film, print_profile=paper)
        params.camera.exposure_compensation_ev = ev
        params.enlarger.print_exposure = pe
        params.enlarger.y_filter_shift = ys
        params.enlarger.m_filter_shift = ms
        params.io.scan_film = neg
        t0 = time.perf_counter()
        try:
            result = simulate(linear, params)
            print(f"  {time.perf_counter()-t0:.1f}s")
            save_image_oiio(str(out / f"{i:02d}_{label}.jpg"), result)
        except Exception as e:
            print(f"  FAILED: {e}")


if __name__ == "__main__":
    main()
