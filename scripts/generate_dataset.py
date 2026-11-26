#!/usr/bin/env python3
"""Generate a deterministic batch of varied grayscale PGM test images."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from PIL import Image


def make_image(index: int, width: int, height: int, rng: np.random.Generator) -> np.ndarray:
    """Create a distinct synthetic scene with edges for Sobel to detect."""
    yy, xx = np.mgrid[0:height, 0:width]
    pattern = index % 5

    if pattern == 0:
        pixels = (xx * (index % 7 + 1) + yy * (index % 11 + 2)) % 256
    elif pattern == 1:
        cell = max(4, (index % 12) + 4)
        pixels = (((xx // cell + yy // cell + index) % 2) * 210 + 20)
    elif pattern == 2:
        stripe = max(3, (index % 15) + 3)
        pixels = ((xx // stripe + index) % 2) * 190 + 30
        pixels = np.where(((yy + index * 3) % (stripe * 2)) < stripe, pixels, 255 - pixels)
    elif pattern == 3:
        center_x = (width // 2 + index * 13) % width
        center_y = (height // 2 + index * 7) % height
        radius = np.sqrt((xx - center_x) ** 2 + (yy - center_y) ** 2)
        pixels = ((radius.astype(np.int32) * (index % 4 + 2)) % 256)
    else:
        pixels = rng.integers(0, 256, size=(height, width), dtype=np.uint8)
        pixels = ((pixels.astype(np.uint16) + xx * 2 + yy * 3) % 256)

    pixels = np.asarray(pixels, dtype=np.uint8)
    # Add repeatable high-contrast shapes to ensure both smooth and sharp edges.
    pixels[height // 4 : height // 4 + max(2, height // 8), :] = (index * 17) % 256
    pixels[:, width // 3 : width // 3 + max(2, width // 10)] = (255 - index * 11) % 256
    return pixels


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="directory for generated PGM files")
    parser.add_argument("--count", type=int, default=256)
    parser.add_argument("--width", type=int, default=128)
    parser.add_argument("--height", type=int, default=128)
    parser.add_argument("--seed", type=int, default=2026)
    args = parser.parse_args()
    if args.count < 1 or args.width < 3 or args.height < 3:
        parser.error("count must be positive and image dimensions must be at least 3")

    args.output.mkdir(parents=True, exist_ok=True)
    for stale_image in args.output.glob("*.pgm"):
        stale_image.unlink()

    rng = np.random.default_rng(args.seed)
    for index in range(args.count):
        pixels = make_image(index, args.width, args.height, rng)
        Image.fromarray(pixels, mode="L").save(args.output / f"image_{index:04d}.pgm")

    total_pixels = args.count * args.width * args.height
    print(
        f"Generated {args.count} images ({args.width}x{args.height}; "
        f"{total_pixels:,} pixels) in {args.output} with seed {args.seed}"
    )


if __name__ == "__main__":
    main()
