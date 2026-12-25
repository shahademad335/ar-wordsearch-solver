

from __future__ import annotations

try:
    from experiments.common import paper_mask, RESULTS, CLEAN_IMAGES, load_gray, print_table, save_fig, write_csv
except ImportError:
    from common import paper_mask, RESULTS, CLEAN_IMAGES, load_gray, print_table, save_fig, write_csv  

import matplotlib.pyplot as plt
import numpy as np

from ar_wordsearch.preprocessing import binarize, ink_iou, psnr, sharpness
from ar_wordsearch.synthetic import add_motion_blur

LENGTHS = [1, 3, 5, 9, 15, 25, 35]
ANGLES = [0, 45, 90]


def run():
    rows = []
    for image_name in CLEAN_IMAGES:
        clean = load_gray(image_name)
        gt = binarize(clean, "otsu")
        base_sharp = sharpness(clean)
        mask = paper_mask(clean)
        for angle in ANGLES:
            for length in LENGTHS:
                blurred = add_motion_blur(clean, length, angle)
                rows.append({
                    "image": image_name,
                    "angle": angle,
                    "length_px": length,
                    "psnr_db": round(psnr(clean, blurred), 2),
                    "ink_iou": round(ink_iou(gt, binarize(blurred, "otsu"), mask), 3),
                    "sharpness": round(sharpness(blurred), 1),
                    "sharpness_ratio": round(sharpness(blurred) / base_sharp, 3),
                })
    write_csv(RESULTS / "motion_blur.csv", rows)

    summary = []
    for length in LENGTHS:
        sel = [r for r in rows if r["length_px"] == length]
        summary.append({
            "length_px": length,
            "mean_psnr_db": round(np.mean([r["psnr_db"] for r in sel if np.isfinite(r["psnr_db"])] or [np.inf]), 2),
            "mean_ink_iou": round(np.mean([r["ink_iou"] for r in sel]), 3),
            "mean_sharpness_ratio": round(np.mean([r["sharpness_ratio"] for r in sel]), 3),
        })
    write_csv(RESULTS / "motion_blur_summary.csv", summary)
    print()
    print_table(summary, list(summary[0].keys()))

    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for angle in ANGLES:
        sel = [r for r in rows if r["angle"] == angle and r["image"] == CLEAN_IMAGES[0]]
        axes[0].plot(LENGTHS, [r["ink_iou"] for r in sel], "o-", label=f"{angle} deg")
        axes[1].plot(LENGTHS, [r["sharpness_ratio"] for r in sel], "o-", label=f"{angle} deg")
    axes[0].set_title("Ink IoU vs blur length")
    axes[1].set_title("Sharpness (Laplacian var) / clean")
    for ax in axes:
        ax.set_xlabel("blur length (px)")
        ax.grid(alpha=0.3)
        ax.legend()
    save_fig(fig, "motion_blur_metrics.png")
    plt.close(fig)

    clean = load_gray(CLEAN_IMAGES[0])
    crop = (slice(260, 560), slice(100, 560))
    show = [1, 9, 25]
    fig, axes = plt.subplots(1, len(show), figsize=(4 * len(show), 2.8))
    for ax, length in zip(axes, show):
        ax.imshow(add_motion_blur(clean, length, 0)[crop], cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"motion blur {length}px")
        ax.axis("off")
    save_fig(fig, "motion_blur_examples.png")
    plt.close(fig)
    return summary


if __name__ == "__main__":
    run()
