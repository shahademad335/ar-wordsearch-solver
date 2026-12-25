

from __future__ import annotations

try:
    from experiments.common import paper_mask, RESULTS, CLEAN_IMAGES, load_gray, print_table, save_fig, time_ms, write_csv
except ImportError:
    from common import paper_mask, RESULTS, CLEAN_IMAGES, load_gray, print_table, save_fig, time_ms, write_csv  

import matplotlib.pyplot as plt
import numpy as np

from ar_wordsearch.preprocessing import apply_clahe, binarize, denoise, ink_iou
from ar_wordsearch.synthetic import add_uneven_lighting

LIGHTING = {
    "even": dict(gradient=0.0, shadow=0.0),
    "gradient_40%": dict(gradient=0.4, shadow=0.0),
    "gradient_70%": dict(gradient=0.7, shadow=0.0),
    "shadow_60%": dict(gradient=0.0, shadow=0.6),
    "gradient+shadow": dict(gradient=0.6, shadow=0.6),
}

METHODS = {
    "otsu": lambda g: binarize(g, "otsu"),
    "adaptive": lambda g: binarize(g, "adaptive", block_size=51, C=12),
    "clahe+otsu": lambda g: binarize(apply_clahe(g), "otsu"),
}


def run():
    rows = []
    worst = {}
    for image_name in CLEAN_IMAGES:
        clean = load_gray(image_name)
        gt = binarize(clean, "otsu")
        mask = paper_mask(clean)
        for light_name, params in LIGHTING.items():
            lit = denoise(add_uneven_lighting(clean, **params), "gaussian", 5)
            for method, fn in METHODS.items():
                out = fn(lit)
                rows.append({
                    "image": image_name,
                    "lighting": light_name,
                    "method": method,
                    "ink_iou": round(ink_iou(gt, out, mask), 3),
                    "ms": round(time_ms(lambda: fn(lit), repeats=5), 2),
                })
                if image_name == CLEAN_IMAGES[0] and light_name == "gradient+shadow":
                    worst["lit"] = lit
                    worst[method] = out

    write_csv(RESULTS / "threshold.csv", rows)

    summary = []
    for light in LIGHTING:
        row = {"lighting": light}
        for m in METHODS:
            row[m] = round(np.mean([r["ink_iou"] for r in rows if r["lighting"] == light and r["method"] == m]), 3)
        summary.append(row)
    write_csv(RESULTS / "threshold_summary.csv", summary)
    print("\nInk IoU (1.0 = identical to clean letters):")
    print_table(summary, list(summary[0].keys()))

    fig, ax = plt.subplots(figsize=(10, 4))
    width = 0.25
    for i, m in enumerate(METHODS):
        ax.bar(np.arange(len(LIGHTING)) + (i - 1) * width, [s[m] for s in summary], width, label=m)
    ax.set_xticks(np.arange(len(LIGHTING)))
    ax.set_xticklabels(list(LIGHTING))
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("ink IoU")
    ax.set_title("Threshold methods under uneven lighting")
    ax.legend()
    ax.grid(axis="y", alpha=0.3)
    save_fig(fig, "threshold_metrics.png")
    plt.close(fig)

    panels = [("lit (gradient+shadow)", worst["lit"])] + [(m, 255 - worst[m]) for m in METHODS]
    fig, axes = plt.subplots(1, len(panels), figsize=(4 * len(panels), 5.5))
    for ax, (name, img) in zip(axes, panels):
        ax.imshow(img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(name)
        ax.axis("off")
    save_fig(fig, "threshold_examples.png")
    plt.close(fig)
    return summary


if __name__ == "__main__":
    run()
