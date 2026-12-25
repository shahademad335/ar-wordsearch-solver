
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path
from typing import Callable, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:         
    sys.path.insert(0, str(ROOT))

import cv2  
import numpy as np  

import matplotlib  

matplotlib.use("Agg")  

EXAMPLES = ROOT / "data" / "examples"
RESULTS = ROOT / "results"
FIGURES = RESULTS / "figures"
CLEAN_IMAGES = ["example_1.png", "example_2.jpg"]


def load_gray(name: str) -> np.ndarray:
    path = EXAMPLES / name
    img = cv2.imdecode(np.fromfile(str(path), np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    return img


def paper_mask(gray: np.ndarray, erode_px: int = 15) -> np.ndarray:
    
    _, bright = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(bright)
    if n <= 1:
        return np.full_like(gray, 255)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    pts = np.column_stack(np.where(labels == biggest)[::-1]).astype(np.int32)
    mask = np.zeros_like(gray)
    cv2.fillConvexPoly(mask, cv2.convexHull(pts), 255)
    if erode_px:
        mask = cv2.erode(mask, np.ones((erode_px, erode_px), np.uint8))
    return mask


def time_ms(fn: Callable, repeats: int = 15) -> float:
    fn()
    times = []
    for _ in range(repeats):
        t = time.perf_counter()
        fn()
        times.append((time.perf_counter() - t) * 1000)
    return float(np.median(times))


def write_csv(path: Path, rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        wr.writeheader()
        wr.writerows(rows)
    print(f"[csv] {path.relative_to(ROOT)}")


def save_fig(fig, name: str) -> None:
    FIGURES.mkdir(parents=True, exist_ok=True)
    path = FIGURES / name
    fig.savefig(path, dpi=110, bbox_inches="tight")
    print(f"[fig] {path.relative_to(ROOT)}")


def print_table(rows: List[Dict], cols: List[str]) -> None:
    widths = [max(len(c), *(len(str(r[c])) for r in rows)) for c in cols]
    print("  ".join(c.ljust(w) for c, w in zip(cols, widths)))
    for r in rows:
        print("  ".join(str(r[c]).ljust(w) for c, w in zip(cols, widths)))
