

from __future__ import annotations

try:
    from experiments.common import (paper_mask, FIGURES, RESULTS, CLEAN_IMAGES, load_gray, print_table,
                                    save_fig, time_ms, write_csv)
except ImportError:  
    from common import (paper_mask, FIGURES, RESULTS, CLEAN_IMAGES, load_gray, print_table,  
                        save_fig, time_ms, write_csv)

import cv2
import matplotlib.pyplot as plt
import numpy as np

from ar_wordsearch.preprocessing import DENOISE_METHODS, binarize, denoise, ink_iou, psnr
from ar_wordsearch.synthetic import add_gaussian_noise, add_salt_pepper

NOISES = {
    "gauss_s10": lambda g: add_gaussian_noise(g, 10),
    "gauss_s25": lambda g: add_gaussian_noise(g, 25),
    "gauss_s40": lambda g: add_gaussian_noise(g, 40),
    "saltpep_2%": lambda g: add_salt_pepper(g, 0.02),
    "saltpep_8%": lambda g: add_salt_pepper(g, 0.08),
    "gauss_s25+sp_2%": lambda g: add_salt_pepper(add_gaussian_noise(g, 25), 0.02),
}
KSIZE = 5


def run():
    rows = []
    examples = {}
    for image_name in CLEAN_IMAGES:
        clean = load_gray(image_name)
        clean_bin = binarize(clean, "otsu")
        mask = paper_mask(clean)
        for noise_name, add_noise in NOISES.items():
            noisy = add_noise(clean)
            for method in DENOISE_METHODS:
                out = denoise(noisy, method, KSIZE)
                rows.append({
                    "image": image_name,
                    "noise": noise_name,
                    "filter": method,
                    "psnr_db": round(psnr(clean, out), 2),
                    "ink_iou": round(ink_iou(clean_bin, binarize(out, "otsu"), mask), 3),
                })
                if image_name == CLEAN_IMAGES[0] and noise_name == "gauss_s25+sp_2%":
                    examples[method] = out

    frame = cv2.resize(load_gray(CLEAN_IMAGES[1]), (1280, 720))
    noisy = add_gaussian_noise(frame, 25)
    small = cv2.resize(noisy, (640, 360), interpolation=cv2.INTER_AREA)
    speed = {m: (time_ms(lambda: denoise(noisy, m, KSIZE)),
                 time_ms(lambda: denoise(small, m, KSIZE))) for m in DENOISE_METHODS}
    for r in rows:
        r["ms_720p"] = round(speed[r["filter"]][0], 2)
        r["ms_640"] = round(speed[r["filter"]][1], 2)

    write_csv(RESULTS / "filters.csv", rows)

    summary = []
    for m in DENOISE_METHODS:
        sel = [r for r in rows if r["filter"] == m]
        summary.append({
            "filter": m,
            "mean_psnr_db": round(np.mean([r["psnr_db"] for r in sel]), 2),
            "mean_ink_iou": round(np.mean([r["ink_iou"] for r in sel]), 3),
            "ms_720p": round(speed[m][0], 2),
            "ms_640": round(speed[m][1], 2),
        })
    write_csv(RESULTS / "filters_summary.csv", summary)
    print()
    print_table(summary, list(summary[0].keys()))

    noises = list(NOISES)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.5))
    width = 0.2
    for i, m in enumerate(DENOISE_METHODS):
        psnrs = [np.mean([r["psnr_db"] for r in rows if r["filter"] == m and r["noise"] == n]) for n in noises]
        ious = [np.mean([r["ink_iou"] for r in rows if r["filter"] == m and r["noise"] == n]) for n in noises]
        x = np.arange(len(noises)) + (i - 1.5) * width
        axes[0].bar(x, psnrs, width, label=m)
        axes[1].bar(x, ious, width, label=m)
    for ax, title in zip(axes, ["PSNR vs clean (dB, higher is better)", "Ink IoU vs clean letters (1 = perfect)"]):
        ax.set_xticks(np.arange(len(noises)))
        ax.set_xticklabels(noises, rotation=20)
        ax.set_title(title)
        ax.legend()
        ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "filters_metrics.png")
    plt.close(fig)

    clean = load_gray(CLEAN_IMAGES[0])
    y0, y1, x0, x1 = 260, 560, 100, 560  
    panels = [("clean", clean), ("noisy", NOISES["gauss_s25+sp_2%"](clean))] + [(k, v) for k, v in examples.items() if k != "none"]
    fig, axes = plt.subplots(1, len(panels), figsize=(3.2 * len(panels), 2.6))
    for ax, (name, img) in zip(axes, panels):
        ax.imshow(img[y0:y1, x0:x1], cmap="gray", vmin=0, vmax=255)
        ax.set_title(name)
        ax.axis("off")
    save_fig(fig, "filters_examples.png")
    plt.close(fig)
    return summary


if __name__ == "__main__":
    run()
