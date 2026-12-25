

from __future__ import annotations

try:
    from experiments.common import ROOT, RESULTS, print_table, save_fig, time_ms, write_csv
except ImportError:
    from common import ROOT, RESULTS, print_table, save_fig, time_ms, write_csv  

import cv2
import matplotlib.pyplot as plt
import numpy as np

from ar_wordsearch.grid import GridDetector, draw_grid_overlay, draw_warped_with_lines
from ar_wordsearch.preprocessing import Preprocessor
from ar_wordsearch.synthetic import make_grid_page, make_text_page, place_page
from ar_wordsearch.video_source import IMAGE_EXTS

OUT = RESULTS / "grid"
FOLDERS = [ROOT / "data" / "examples", ROOT / "data" / "snapshots"]
ROTATIONS = list(range(0, 360, 30))
TILTS = [0, 10, 20, 30, 35, 40, 45, 50]


def _read(path):
    return cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_COLOR)


def _side_by_side(frame, grid):
    view = frame.copy()
    draw_grid_overlay(view, grid, show_cells=True)
    warped = draw_warped_with_lines(grid)
    h = view.shape[0]
    warped = cv2.resize(warped, (int(warped.shape[1] * h / warped.shape[0]), h))
    return np.hstack([view, warped])


def real_images(pre, det):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for folder in FOLDERS:
        if not folder.exists():
            continue
        for path in sorted(folder.iterdir()):
            if path.suffix.lower() not in IMAGE_EXTS or "solution" in path.name:
                continue
            frame = _read(path)
            res = pre.process(frame)
            grid = det.detect(res)
            ms = time_ms(lambda: det.detect(res), repeats=5)
            rows.append({
                "folder": folder.name,
                "file": path.name,
                "found": grid is not None,
                "rows": grid.rows if grid else "",
                "cols": grid.cols if grid else "",
                "score": round(grid.score, 3) if grid else "",
                "reason": "" if grid else det.info.reason,
                "detect_ms": round(ms, 2),
            })
            if grid is not None:
                out = _side_by_side(frame, grid)
            else:
                out = frame.copy()
                cv2.putText(out, "NO GRID: " + det.info.reason, (20, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)
            ok, buf = cv2.imencode(".jpg", out)
            buf.tofile(str(OUT / f"{folder.name}_{path.stem}.jpg"))
    write_csv(RESULTS / "grid_real.csv", rows)
    print()
    print_table(rows, ["folder", "file", "found", "rows", "cols", "score", "reason", "detect_ms"])
    print(f"[img] annotated pictures in {OUT.relative_to(ROOT)}")
    return rows


def rejection(pre, det):
    page_grid, _, _ = make_grid_page(10, 10)
    empty = np.full((720, 1280, 3), 240, np.uint8)
    cv2.rectangle(empty, (300, 150), (900, 600), (20, 20, 20), 6)
    cases = {
        "blank surface": np.full((720, 1280, 3), 130, np.uint8),
        "text page": place_page(make_text_page(), rotation=8)[0],
        "text page (tilted)": place_page(make_text_page(seed=3), rotation=-20, tilt=25)[0],
        "random noise": np.random.default_rng(1).integers(0, 255, (720, 1280, 3)).astype(np.uint8),
        "empty frame": empty,
        "control: real grid": place_page(page_grid, rotation=10)[0],
    }
    rows = []
    for name, img in cases.items():
        g = det.detect(pre.process(img))
        expected = name.startswith("control")
        rows.append({"case": name, "grid_found": g is not None,
                     "correct": (g is not None) == expected,
                     "reason": "" if g else det.info.reason})
    write_csv(RESULTS / "grid_rejection.csv", rows)
    print()
    print_table(rows, ["case", "grid_found", "correct", "reason"])
    return rows


def robustness(pre, det, rows_cols=(12, 12)):
    R, C = rows_cols
    page, _, frame = make_grid_page(R, C)
    ok_map = np.zeros((len(TILTS), len(ROTATIONS)), bool)
    rows = []
    for i, tilt in enumerate(TILTS):
        for j, rot in enumerate(ROTATIONS):
            img, H = place_page(page, rotation=rot, tilt=tilt, seed=rot + tilt)
            g = det.detect(pre.process(img))
            ok = g is not None and sorted(g.shape) == sorted((R, C))
            err = ""
            if ok:
                true = cv2.perspectiveTransform(frame.reshape(-1, 1, 2), H).reshape(-1, 2)
                err = round(float(np.linalg.norm(g.grid_corners[:, None] - true[None], axis=2).min(axis=1).mean()), 2)
            ok_map[i, j] = ok
            rows.append({"tilt": tilt, "rotation": rot, "ok": ok,
                         "found": "" if g is None else f"{g.rows}x{g.cols}",
                         "corner_err_px": err})
    write_csv(RESULTS / "grid_robustness.csv", rows)

    summary = [{"tilt": t, "success_rate": round(float(ok_map[i].mean()), 2)} for i, t in enumerate(TILTS)]
    write_csv(RESULTS / "grid_robustness_summary.csv", summary)
    print()
    print_table(summary, ["tilt", "success_rate"])
    full = [t for i, t in enumerate(TILTS) if ok_map[i].all()]
    print(f"Largest tilt with 100% success: {max(full) if full else 'none'} deg")

    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(ok_map, cmap="RdYlGn", vmin=0, vmax=1, aspect="auto")
    ax.set_xticks(range(len(ROTATIONS)))
    ax.set_xticklabels(ROTATIONS)
    ax.set_yticks(range(len(TILTS)))
    ax.set_yticklabels(TILTS)
    ax.set_xlabel("rotation (deg)")
    ax.set_ylabel("tilt (deg)")
    ax.set_title(f"Grid detection on a synthetic {R}x{C} sheet (green = correct size)")
    save_fig(fig, "grid_robustness.png")
    plt.close(fig)
    return summary


def run():
    pre, det = Preprocessor(), GridDetector()
    print("--- real images")
    real_images(pre, det)
    print("\n--- rejection")
    rejection(pre, det)
    print("\n--- robustness (synthetic)")
    robustness(pre, det)


if __name__ == "__main__":
    run()
