"""Render portrait test image through spectral pipeline with slide-like profiles.

Uses the bundled portrait_leaves test image (already linear ProPhoto float -
the same format as iPhone DNG after demosaic). Focus on Velvia / slide looks.
"""

from __future__ import annotations
import time
from pathlib import Path

from spektrafilm import init_params, simulate
from spektrafilm.utils.io import load_image_oiio, save_image_oiio


VARIANTS = [
    # (label, film, paper, ev, print_exp, y_shift, m_shift, scan_film)
    # All as negative scan (no enlarger) for slide / saturated look:
    ("01_velvia100_neg_default",      "fujifilm_velvia_100",  "kodak_portra_endura",   0.0, 0.5,  0,  0, True),
    ("02_velvia100_neg_ev+0.5",       "fujifilm_velvia_100",  "kodak_portra_endura",   0.5, 0.5,  0,  0, True),
    ("03_velvia100_neg_ev+1",         "fujifilm_velvia_100",  "kodak_portra_endura",   1.0, 0.5,  0,  0, True),
    ("04_velvia100_neg_ev-0.5",       "fujifilm_velvia_100",  "kodak_portra_endura",  -0.5, 0.5,  0,  0, True),
    ("05_kodachrome64_neg",           "kodak_kodachrome_64",  "kodak_portra_endura",   0.0, 0.5,  0,  0, True),
    ("06_kodachrome64_neg_ev+0.5",    "kodak_kodachrome_64",  "kodak_portra_endura",   0.5, 0.5,  0,  0, True),
    ("07_vision3_50d_neg",            "kodak_vision3_50d",    "kodak_portra_endura",   0.0, 0.5,  0,  0, True),
    ("08_vision3_200t_neg",           "kodak_vision3_200t",   "kodak_portra_endura",   0.0, 0.5,  0,  0, True),
    # Portra prints (these need paper) - the warm examples-style:
    ("09_portra400_endura_print_warm","kodak_portra_400",     "kodak_portra_endura",   1.0, 0.5, 17,  9, False),
    ("10_portra400_endura_print_cool","kodak_portra_400",     "kodak_portra_endura",   0.0, 0.5, -5, -5, False),
    ("11_portra800_endura_print_warm","kodak_portra_800",     "kodak_portra_endura",   1.0, 0.5, 17,  9, False),
    ("12_portra400_endura_print_neutral","kodak_portra_400",  "kodak_portra_endura",   0.5, 0.7,  5,  3, False),
    # Print stocks:
    ("13_vision3_50d_to_2393",        "kodak_vision3_50d",    "kodak_2393",            0.0, 0.5,  0,  0, False),
    ("14_vision3_200t_to_2393",       "kodak_vision3_200t",   "kodak_2393",            0.0, 0.5,  0,  0, False),
]


def main():
    src = "img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif"
    out = Path("portrait_out"); out.mkdir(exist_ok=True)
    print(f"Loading {src}")
    image = load_image_oiio(src)
    print(f"  {image.shape} dtype={image.dtype}")

    for label, film, paper, ev, pe, ys, ms, neg in VARIANTS:
        print(f"\n{label}")
        params = init_params(film_profile=film, print_profile=paper)
        params.camera.exposure_compensation_ev = ev
        params.enlarger.print_exposure = pe
        params.enlarger.y_filter_shift = ys
        params.enlarger.m_filter_shift = ms
        params.io.scan_film = neg
        # quality tweaks similar to examples/run_simulation.py:
        params.film_render.grain.sublayers_active = True
        params.settings.use_enlarger_lut = True
        params.settings.use_scanner_lut = True
        t0 = time.perf_counter()
        try:
            result = simulate(image, params)
            print(f"  {time.perf_counter()-t0:.1f}s")
            save_image_oiio(str(out / f"{label}.jpg"), result)
        except Exception as e:
            print(f"  FAILED: {e}")


if __name__ == "__main__":
    main()
