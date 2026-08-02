"""Baseline timing & quality check of spektrafilm on the bundled test image.

Renders both negative-scan and print-scan paths with Portra 400 + Endura,
saves outputs to baseline_out/, prints stage timings.
"""

from __future__ import annotations
import os
import time
from pathlib import Path

from spektrafilm import init_params, simulate, Simulator, digest_params
from spektrafilm.utils.io import load_image_oiio, save_image_oiio


OUT = Path("baseline_out")
OUT.mkdir(exist_ok=True)


def render(label: str, params, image):
    print(f"\n=== {label} ===")
    digested = digest_params(params)
    sim = Simulator(digested)
    t0 = time.perf_counter()
    out = sim.process(image)
    dt = time.perf_counter() - t0
    print(f"Total: {dt:.2f}s on {image.shape[1]}x{image.shape[0]}")
    print(sim.format_timings())
    save_path = OUT / f"{label}.jpg"
    save_image_oiio(str(save_path), out)
    print(f"Saved -> {save_path}")
    return dt


def main():
    image = load_image_oiio("img/test/portrait_leaves_32bit_linear_prophoto_rgb.tif")
    print(f"Input: {image.shape} dtype={image.dtype} range=[{image.min():.4f},{image.max():.4f}]")

    # Print scan: portra 400 negative -> portra endura paper
    params = init_params(film_profile="kodak_portra_400",
                         print_profile="kodak_portra_endura")
    params.camera.exposure_compensation_ev = 0.0
    params.enlarger.print_exposure = 0.5
    params.io.scan_film = False
    render("portra400_endura_print", params, image)

    # Negative scan
    params.io.scan_film = True
    render("portra400_negative_scan", params, image)

    # Velvia positive
    params2 = init_params(film_profile="fujifilm_velvia_100",
                          print_profile="kodak_portra_endura")
    params2.io.scan_film = True
    render("velvia100_negative_scan", params2, image)


if __name__ == "__main__":
    main()
