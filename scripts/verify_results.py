#!/usr/bin/env python3
"""Compare CUDA outputs with a NumPy reference and create proof artifacts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


def load_gray(path: Path) -> np.ndarray:
    return np.asarray(Image.open(path).convert("L"), dtype=np.uint8)


def sobel_reference(image: np.ndarray) -> np.ndarray:
    values = image.astype(np.int32)
    output = np.zeros_like(image)
    gx = (
        -values[:-2, :-2]
        + values[:-2, 2:]
        - 2 * values[1:-1, :-2]
        + 2 * values[1:-1, 2:]
        - values[2:, :-2]
        + values[2:, 2:]
    )
    gy = (
        -values[:-2, :-2]
        - 2 * values[:-2, 1:-1]
        - values[:-2, 2:]
        + values[2:, :-2]
        + 2 * values[2:, 1:-1]
        + values[2:, 2:]
    )
    output[1:-1, 1:-1] = np.minimum(255, np.abs(gx) + np.abs(gy)).astype(np.uint8)
    return output


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--proof", type=Path, required=True)
    args = parser.parse_args()

    input_paths = sorted(args.input.glob("*.pgm"))
    if not input_paths:
        raise SystemExit(f"No PGM input images found in {args.input}")

    mismatches = 0
    nonzero_pixels = 0
    examples: list[tuple[str, np.ndarray, np.ndarray]] = []
    for input_path in input_paths:
        output_path = args.output / f"{input_path.stem}_sobel.pgm"
        if not output_path.exists():
            raise SystemExit(f"Missing CUDA output image: {output_path}")
        original = load_gray(input_path)
        actual = load_gray(output_path)
        expected = sobel_reference(original)
        if actual.shape != expected.shape:
            raise SystemExit(f"Output shape mismatch for {output_path}")
        mismatches += int(np.count_nonzero(actual != expected))
        nonzero_pixels += int(np.count_nonzero(actual))
        if len(examples) < 8:
            examples.append((input_path.name, original, actual))

    args.proof.mkdir(parents=True, exist_ok=True)
    columns = 4
    tile_width = 280
    tile_height = 176
    contact_sheet = Image.new("RGB", (columns * tile_width, 2 * tile_height), "#101820")
    draw = ImageDraw.Draw(contact_sheet)
    for index, (name, original, processed) in enumerate(examples):
        column = index % columns
        row = index // columns
        origin_x = column * tile_width
        origin_y = row * tile_height
        draw.text((origin_x + 8, origin_y + 5), name, fill="#f2f5f7")
        input_image = Image.fromarray(original, mode="L").convert("RGB")
        output_image = Image.fromarray(processed, mode="L").convert("RGB")
        input_image.thumbnail((128, 128))
        output_image.thumbnail((128, 128))
        contact_sheet.paste(input_image, (origin_x + 6, origin_y + 26))
        contact_sheet.paste(output_image, (origin_x + 144, origin_y + 26))
        draw.text((origin_x + 6, origin_y + 156), "Input", fill="#88d498")
        draw.text((origin_x + 144, origin_y + 156), "CUDA Sobel", fill="#83c5f5")
    contact_sheet.save(args.proof / "contact_sheet.png")

    total_pixels = sum(load_gray(path).size for path in input_paths)
    report = {
        "status": "PASS" if mismatches == 0 else "FAIL",
        "input_images": len(input_paths),
        "dimensions": list(load_gray(input_paths[0]).shape[::-1]),
        "total_pixels": total_pixels,
        "compared_output_pixels": total_pixels,
        "mismatched_pixels": mismatches,
        "nonzero_edge_pixels": nonzero_pixels,
        "visual_samples": len(examples),
        "reference": "NumPy implementation of the same 3x3 Sobel L1 magnitude with zero-valued borders",
    }
    report_path = args.proof / "verification.json"
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"Verification: {report['status']} - {len(input_paths)} images, "
        f"{total_pixels:,} pixels checked, {mismatches} mismatches"
    )
    print(f"Proof artifacts: {args.proof}")
    if mismatches:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
