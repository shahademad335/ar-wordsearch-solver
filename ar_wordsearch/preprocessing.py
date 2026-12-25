from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import cv2
import numpy as np

DENOISE_METHODS = ("none", "gaussian", "median", "bilateral")
THRESHOLD_METHODS = ("adaptive", "otsu")


def to_gray(img: np.ndarray) -> np.ndarray:
    if img.ndim == 2:
        return img
    return cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)


def downscale(img: np.ndarray, target_width: int) -> Tuple[np.ndarray, float]:
    
    h, w = img.shape[:2]
    if target_width <= 0 or w <= target_width:
        return img, 1.0
    scale = target_width / float(w)
    small = cv2.resize(img, (target_width, round(h * scale)), interpolation=cv2.INTER_AREA)
    return small, scale


def to_full_coords(points: np.ndarray, scale: float) -> np.ndarray:
    return np.asarray(points, dtype=np.float32) / float(scale)


def denoise(gray: np.ndarray, method: str = "gaussian", ksize: int = 5) -> np.ndarray:
    if ksize % 2 == 0:
        ksize += 1
    if method == "none":
        return gray
    if method == "gaussian":
        return cv2.GaussianBlur(gray, (ksize, ksize), 0)
    if method == "median":
        return cv2.medianBlur(gray, ksize)
    if method == "bilateral":
        
        return cv2.bilateralFilter(gray, ksize + 2, 50, 50)
    raise ValueError(f"Unknown denoise method: {method!r} (use {DENOISE_METHODS})")


def binarize(
    gray: np.ndarray,
    method: str = "adaptive",
    block_size: int = 31,
    C: int = 10,
) -> np.ndarray:
    
    if method == "otsu":
        _, out = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return out
    if method == "adaptive":
        if block_size % 2 == 0:
            block_size += 1
        return cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block_size, C
        )
    raise ValueError(f"Unknown threshold method: {method!r} (use {THRESHOLD_METHODS})")


def apply_clahe(gray: np.ndarray, clip_limit: float = 2.0, tile: int = 8) -> np.ndarray:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(tile, tile))
    return clahe.apply(gray)


def psnr(reference: np.ndarray, test: np.ndarray, max_value: float = 255.0) -> float:
    ref = reference.astype(np.float64)
    tst = test.astype(np.float64)
    mse = np.mean((ref - tst) ** 2)
    if mse == 0:
        return float("inf")
    return float(10.0 * np.log10(max_value**2 / mse))


def sharpness(gray: np.ndarray) -> float:
   
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def ink_iou(reference_bin: np.ndarray, test_bin: np.ndarray, mask: Optional[np.ndarray] = None) -> float:
    
    a = reference_bin > 0
    b = test_bin > 0
    if mask is not None:
        m = mask > 0
        a, b = a & m, b & m
    union = np.logical_or(a, b).sum()
    if union == 0:
        return 1.0
    return float(np.logical_and(a, b).sum() / union)


@dataclass
class PreprocessConfig:
    detect_width: int = 640          
    denoise: str = "gaussian"
    ksize: int = 5
    threshold: str = "adaptive"
    block_size: int = 31            
    C: int = 10
    use_clahe: bool = False


@dataclass
class PreprocessResult:
    frame: np.ndarray                
    gray: np.ndarray                 
    small_gray: np.ndarray           
    small_binary: np.ndarray         
    scale: float                    
    extras: dict = field(default_factory=dict)


class Preprocessor:
    

    def __init__(self, config: Optional[PreprocessConfig] = None):
        self.config = config or PreprocessConfig()

    def process(self, frame: np.ndarray) -> PreprocessResult:
        c = self.config
        gray = to_gray(frame)
        small, scale = downscale(gray, c.detect_width)
        if c.use_clahe:
            small = apply_clahe(small)
        small = denoise(small, c.denoise, c.ksize)
        small_bin = binarize(small, c.threshold, c.block_size, c.C)
        return PreprocessResult(frame, gray, small, small_bin, scale)
