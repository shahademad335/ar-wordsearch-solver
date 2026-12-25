from __future__ import annotations

from typing import Optional

import cv2
import numpy as np


def _rng(seed: Optional[int]) -> np.random.Generator:
    return np.random.default_rng(seed)


def add_gaussian_noise(img: np.ndarray, sigma: float, seed: Optional[int] = 0) -> np.ndarray:
    noise = _rng(seed).normal(0.0, sigma, img.shape)
    return np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)


def add_salt_pepper(img: np.ndarray, amount: float, seed: Optional[int] = 0) -> np.ndarray:
    out = img.copy()
    rng = _rng(seed)
    mask = rng.random(img.shape[:2])
    out[mask < amount / 2] = 0
    out[(mask >= amount / 2) & (mask < amount)] = 255
    return out


def motion_blur_kernel(length: int, angle_deg: float = 0.0) -> np.ndarray:
    length = max(1, int(length))
    if length == 1:
        return np.ones((1, 1), np.float32)
    size = length if length % 2 == 1 else length + 1
    kernel = np.zeros((size, size), np.float32)
    kernel[size // 2, (size - length) // 2 : (size - length) // 2 + length] = 1.0
    rot = cv2.getRotationMatrix2D((size / 2 - 0.5, size / 2 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, rot, (size, size), flags=cv2.INTER_LINEAR)
    s = kernel.sum()
    return kernel / s if s > 0 else kernel


def add_motion_blur(img: np.ndarray, length: int, angle_deg: float = 0.0) -> np.ndarray:
    if length <= 1:
        return img.copy()
    return cv2.filter2D(img, -1, motion_blur_kernel(length, angle_deg), borderType=cv2.BORDER_REPLICATE)


def add_uneven_lighting(
    img: np.ndarray,
    gradient: float = 0.6,
    shadow: float = 0.5,
    seed: Optional[int] = 0,
) -> np.ndarray:
    h, w = img.shape[:2]
    x = np.linspace(0, 1, w, dtype=np.float32)
    field = 1.0 - gradient * x[None, :]                      
    field = np.repeat(field, h, axis=0)

    rng = _rng(seed)
    cx, cy = rng.uniform(0.3, 0.7) * w, rng.uniform(0.3, 0.7) * h
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    rx, ry = 0.25 * w, 0.2 * h
    blob = np.exp(-(((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2))
    field *= 1.0 - shadow * blob

    if img.ndim == 3:
        field = field[..., None]
    return np.clip(img.astype(np.float32) * field, 0, 255).astype(np.uint8)


LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"


def make_grid_page(rows: int = 12, cols: int = 12, cell: int = 60, seed: Optional[int] = 0):
    
    rng = _rng(seed)
    letters = rng.choice(list(LETTERS), size=(rows, cols))
    margin, top, bottom = cell, 2 * cell, 3 * cell
    gw, gh = cols * cell, rows * cell
    page = np.full((top + gh + bottom, gw + 2 * margin), 245, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(page, "WORD SEARCH", (margin, int(1.3 * cell)), font, cell / 40, 20, max(2, cell // 15), cv2.LINE_AA)

    x0, y0 = margin, top
    cv2.rectangle(page, (x0, y0), (x0 + gw, y0 + gh), 15, max(3, cell // 10))
    scale, thick = cell / 55, max(2, cell // 18)
    for r in range(rows):
        for c in range(cols):
            ch = str(letters[r, c])
            (tw, th), _ = cv2.getTextSize(ch, font, scale, thick)
            cx, cy = x0 + c * cell + cell // 2, y0 + r * cell + cell // 2
            cv2.putText(page, ch, (cx - tw // 2, cy + th // 2), font, scale, 15, thick, cv2.LINE_AA)
    words = ["CAMERA", "PIXEL", "KERNEL", "FILTER", "EDGE", "VISION"]
    for i, wd in enumerate(words):
        cv2.putText(page, wd, (margin + (i % 3) * gw // 3, top + gh + cell + (i // 3) * cell),
                    font, cell / 70, 40, max(1, cell // 30), cv2.LINE_AA)
    corners = np.array([[x0, y0], [x0 + gw, y0], [x0 + gw, y0 + gh], [x0, y0 + gh]], np.float32)
    return page, letters, corners


def make_text_page(width: int = 800, height: int = 1100, seed: Optional[int] = 0) -> np.ndarray:
    rng = _rng(seed)
    page = np.full((height, width), 245, np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    y = 70
    while y < height - 40:
        x = 50
        while x < width - 120:
            n = int(rng.integers(2, 9))
            word = "".join(rng.choice(list(LETTERS.lower()), n))
            cv2.putText(page, word, (x, y), font, 0.9, 25, 2, cv2.LINE_AA)
            x += cv2.getTextSize(word, font, 0.9, 2)[0][0] + int(rng.integers(12, 25))
        y += 42
    return page


def place_page(
    page: np.ndarray,
    size=(1280, 720),
    rotation: float = 0.0,
    tilt: float = 0.0,
    fill: float = 0.8,
    focal: float = 1000.0,
    background: int = 110,
    seed: Optional[int] = 0,
):
    
    W, Hh = size
    ph, pw = page.shape[:2]
    s = 1.0 / ph
    P = np.array([[-pw / 2, -ph / 2, 0], [pw / 2, -ph / 2, 0], [pw / 2, ph / 2, 0], [-pw / 2, ph / 2, 0]]) * s
    t, r = np.radians(tilt), np.radians(rotation)
    Rx = np.array([[1, 0, 0], [0, np.cos(t), -np.sin(t)], [0, np.sin(t), np.cos(t)]])
    Rz = np.array([[np.cos(r), -np.sin(r), 0], [np.sin(r), np.cos(r), 0], [0, 0, 1]])
    X = P @ Rx.T @ Rz.T
    X[:, 2] += 1.0
    proj = X[:, :2] / X[:, 2:3]
    span = proj.max(0) - proj.min(0)
    k = fill * min(W / span[0], Hh / span[1])
    proj = (proj - (proj.max(0) + proj.min(0)) / 2) * k + np.array([W / 2, Hh / 2])

    src = np.array([[0, 0], [pw, 0], [pw, ph], [0, ph]], np.float32)
    Hm = cv2.getPerspectiveTransform(src, proj.astype(np.float32))
    rng = _rng(seed)
    bg = np.clip(background + rng.normal(0, 8, (Hh, W)), 0, 255).astype(np.uint8)
    bg = cv2.GaussianBlur(bg, (0, 0), 3)
    warped = cv2.warpPerspective(page, Hm, (W, Hh), flags=cv2.INTER_LINEAR, borderValue=0)
    mask = cv2.warpPerspective(np.full_like(page, 255), Hm, (W, Hh), flags=cv2.INTER_NEAREST)
    out = np.where(mask > 0, warped, bg)
    return cv2.cvtColor(out, cv2.COLOR_GRAY2BGR), Hm
