from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import cv2
import numpy as np

from .preprocessing import PreprocessResult, binarize, denoise

THRESH_FRAC = 0.35         

DIRECTIONS: Dict[str, Tuple[int, int]] = {
    "N": (-1, 0), "NE": (-1, 1), "E": (0, 1), "SE": (1, 1),
    "S": (1, 0), "SW": (1, -1), "W": (0, -1), "NW": (-1, -1),
}


@dataclass
class GridConfig:
    min_area_frac: float = 0.02        
    max_candidates: int = 8            
    approx_eps: Tuple[float, ...] = (0.02, 0.03, 0.04, 0.05)
    min_fill_ratio: float = 0.80      
    min_hull_cover: float = 0.95       
    analysis_size: int = 400           
    refine_size: int = 720             
    min_cells: int = 4                 
    max_cells: int = 30
    max_spacing_cv: float = 0.22      
    max_pitch_ratio: float = 2.5       
    min_occupancy: float = 0.85        
    cell_size: int = 48                
    subpix_win: int = 5                
    subpix_max_shift: float = 6.0      


@dataclass
class Profile:
    count: int                         
    centers: np.ndarray               
    pitch: float                       
    offset: float                      
    cv: float                         


@dataclass
class Cell:
    row: int
    col: int
    center: Tuple[float, float]        
    neighbors: Dict[str, Tuple[int, int]]


@dataclass
class GridResult:
    frame_corners: np.ndarray          
    grid_corners: np.ndarray           
    rows: int
    cols: int
    cell_size: int
    H: np.ndarray                     
    H_inv: np.ndarray                  
    warped: np.ndarray                 
    score: float
    cells: List[List[Cell]] = field(default_factory=list)

    @property
    def shape(self) -> Tuple[int, int]:
        return self.rows, self.cols

    def cell(self, row: int, col: int) -> Cell:
        return self.cells[row][col]

    def cell_image(self, row: int, col: int, margin: float = 0.0) -> np.ndarray:
        
        s = self.cell_size
        m = int(round(margin * s))
        y0, x0 = row * s + m, col * s + m
        y1, x1 = (row + 1) * s - m, (col + 1) * s - m
        h, w = self.warped.shape[:2]
        return self.warped[max(y0, 0):min(y1, h), max(x0, 0):min(x1, w)]

    def to_image(self, points) -> np.ndarray:
        return _transform(points, self.H_inv)

    def to_grid(self, points) -> np.ndarray:
        return _transform(points, self.H)


@dataclass
class DetectionInfo:
    candidates: List[np.ndarray] = field(default_factory=list)  
    scores: List[float] = field(default_factory=list)
    reasons: List[str] = field(default_factory=list)
    reason: str = ""                                            


def _transform(points, H: np.ndarray) -> np.ndarray:
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def order_corners(pts, reference: Optional[np.ndarray] = None) -> np.ndarray:
    
    pts = np.asarray(pts, dtype=np.float32).reshape(4, 2)
    c = pts.mean(axis=0)
    ang = np.arctan2(pts[:, 1] - c[1], pts[:, 0] - c[0])
    pts = pts[np.argsort(ang)]                
    if reference is not None:
        ref = np.asarray(reference, np.float32).reshape(4, 2)
        costs = [np.linalg.norm(np.roll(pts, -k, axis=0) - ref, axis=1).sum() for k in range(4)]
        start = int(np.argmin(costs))
    else:
        start = int(np.argmin(pts.sum(axis=1)))
    return np.roll(pts, -start, axis=0)


def quad_size(q: np.ndarray) -> Tuple[float, float]:
    w = max(np.linalg.norm(q[1] - q[0]), np.linalg.norm(q[2] - q[3]))
    h = max(np.linalg.norm(q[3] - q[0]), np.linalg.norm(q[2] - q[1]))
    return float(w), float(h)


def _rect(w: float, h: float) -> np.ndarray:
    return np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)


def warp_quad(img: np.ndarray, quad: np.ndarray, longest: int, interp=cv2.INTER_LINEAR):
   
    w, h = quad_size(quad)
    s = longest / max(w, h, 1e-6)
    W, Hh = max(int(round(w * s)), 8), max(int(round(h * s)), 8)
    M = cv2.getPerspectiveTransform(quad.astype(np.float32), _rect(W, Hh))
    return cv2.warpPerspective(img, M, (W, Hh), flags=interp), M, (W, Hh)


def find_quads(binary: np.ndarray, cfg: GridConfig) -> List[np.ndarray]:
    h, w = binary.shape[:2]
    img = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(img, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    min_area = cfg.min_area_frac * h * w
    max_area = 0.97 * h * w                        

    quads: List[Tuple[float, np.ndarray]] = []
    for c in contours:
        area = cv2.contourArea(c)
        if area < min_area:
            continue
        hull = cv2.convexHull(c)
        peri = cv2.arcLength(hull, True)
        quad = None
        for eps in cfg.approx_eps:                
            approx = cv2.approxPolyDP(hull, eps * peri, True)
            if len(approx) == 4:
                quad = approx.reshape(4, 2).astype(np.float32)
                break
        if quad is None:
            continue
        q_area = cv2.contourArea(quad)
        if not (min_area <= q_area <= max_area):
            continue
        if area / q_area < cfg.min_fill_ratio:     
            continue
        if q_area / cv2.contourArea(hull) < cfg.min_hull_cover:   
            continue
        if not cv2.isContourConvex(quad.reshape(-1, 1, 2).astype(np.int32)):
            continue
        quads.append((q_area, order_corners(quad)))

    quads.sort(key=lambda t: -t[0])
    kept: List[np.ndarray] = []
    tol = 0.01 * np.hypot(w, h)
    for _, q in quads:
        if all(np.abs(q - k).max() > tol for k in kept):
            kept.append(q)
        if len(kept) >= cfg.max_candidates:
            break
    return kept


def analyze_profile(binary: np.ndarray, axis: int) -> Optional[Profile]:
    
    prof = binary.sum(axis=axis).astype(np.float64) / 255.0
    L = prof.size
    across = binary.shape[axis]                     
    lines = prof > 0.85 * across
    if lines.any():
        lines = np.convolve(lines.astype(float), np.ones(5), mode="same") > 0
        prof[lines] = 0
    trim = 2
    prof[:trim] = 0
    prof[-trim:] = 0
    k = max(1, L // 150)
    if k > 1:
        prof = np.convolve(prof, np.ones(k) / k, mode="same")
    positive = prof[prof > 0]
    if positive.size == 0:
        return None
    thr = THRESH_FRAC * np.percentile(positive, 95)
    above = prof > thr

    diff = np.diff(np.concatenate(([0], above.astype(np.int8), [0])))
    starts, ends = np.where(diff == 1)[0], np.where(diff == -1)[0]
    if starts.size == 0:
        return None
    widths = ends - starts
    med = np.median(widths)
    keep = widths >= 0.25 * med
    edge = max(trim, int(0.02 * L))
    touching = (starts <= edge) | (ends >= L - edge)
    keep &= ~(touching & (widths < 0.4 * med))
    starts, ends = starts[keep], ends[keep]
    if starts.size == 0:
        return None

    x = np.arange(L)
    centers = np.array([np.average(x[s:e], weights=prof[s:e] + 1e-9) for s, e in zip(starts, ends)])
    
    while centers.size >= 4:
        d = np.diff(centers)
        med_d = np.median(d)
        if d[0] < 0.7 * med_d:
            centers = centers[1:]
        elif d[-1] < 0.7 * med_d:
            centers = centers[:-1]
        else:
            break

    n = centers.size
    if n < 2:
        return Profile(n, centers, float("nan"), float(centers[0]), float("inf"))
    d = np.diff(centers)
    cv = float(d.std() / max(d.mean(), 1e-9))
    pitch, offset = np.polyfit(np.arange(n), centers, 1)   
    return Profile(n, centers, float(pitch), float(offset), cv)


def cell_occupancy(binary: np.ndarray, px: Profile, py: Profile) -> float:
    
    H, W = binary.shape[:2]
    filled = 0
    hx, hy = 0.3 * px.pitch, 0.3 * py.pitch              
    for r in range(py.count):
        cy = py.offset + r * py.pitch
        y0, y1 = int(max(cy - hy, 0)), int(min(cy + hy, H))
        for c in range(px.count):
            cx = px.offset + c * px.pitch
            x0, x1 = int(max(cx - hx, 0)), int(min(cx + hx, W))
            patch = binary[y0:y1, x0:x1]
            if patch.size and (patch > 0).mean() > 0.04:
                filled += 1
    return filled / float(px.count * py.count)


def _check_profiles(binary: np.ndarray, px: Optional[Profile], py: Optional[Profile],
                    cfg: GridConfig) -> Tuple[float, str]:
    if px is None or py is None:
        return 0.0, "no ink inside"
    for name, p in (("cols", px), ("rows", py)):
        if not (cfg.min_cells <= p.count <= cfg.max_cells):
            return 0.0, f"{name}={p.count} out of range"
        if p.cv > cfg.max_spacing_cv:
            return 0.0, f"irregular {name} (cv={p.cv:.2f})"
    ratio = max(px.pitch, py.pitch) / max(min(px.pitch, py.pitch), 1e-9)
    if ratio > cfg.max_pitch_ratio:
        return 0.0, f"cells not square (ratio={ratio:.2f})"
    occ = cell_occupancy(binary, px, py)
    if occ < cfg.min_occupancy:
        return 0.0, f"empty cells (occupancy={occ:.2f})"
    return float((1.0 - max(px.cv, py.cv)) * occ), ""


def _warp_and_binarize(gray: np.ndarray, quad: np.ndarray, longest: int):
    warp_g, M, (W, Hh) = warp_quad(gray, quad, longest)
    block = max(15, (min(W, Hh) // 25) | 1)
    warp_b = binarize(denoise(warp_g, "gaussian", 3), "adaptive", block, 10)
    return warp_b, M, (W, Hh)


def score_candidate(gray_full: np.ndarray, quad_full: np.ndarray, cfg: GridConfig):
    
    warped, _, _ = _warp_and_binarize(gray_full, quad_full, cfg.analysis_size)
    ink = (warped > 0).mean()
    if not 0.02 <= ink <= 0.6:
        return 0.0, f"ink={ink:.2f}"
    px = analyze_profile(warped, axis=0)
    py = analyze_profile(warped, axis=1)
    return _check_profiles(warped, px, py, cfg)


def refine_corners(gray: np.ndarray, corners: np.ndarray, cfg: GridConfig) -> np.ndarray:
    pts = corners.reshape(-1, 1, 2).astype(np.float32).copy()
    criteria = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)
    win = (cfg.subpix_win, cfg.subpix_win)
    refined = cv2.cornerSubPix(gray, pts, win, (-1, -1), criteria).reshape(-1, 2)
    shift = np.linalg.norm(refined - corners, axis=1)
    out = np.where((shift <= cfg.subpix_max_shift)[:, None], refined, corners)
    return out.astype(np.float32)


def build_cells(rows: int, cols: int, cell: int, H_inv: np.ndarray) -> List[List[Cell]]:
    rr, cc = np.mgrid[0:rows, 0:cols]
    grid_pts = np.stack([(cc + 0.5) * cell, (rr + 0.5) * cell], axis=-1).reshape(-1, 2)
    img_pts = _transform(grid_pts, H_inv).reshape(rows, cols, 2)
    cells = []
    for r in range(rows):
        row = []
        for c in range(cols):
            nb = {name: (r + dr, c + dc) for name, (dr, dc) in DIRECTIONS.items()
                  if 0 <= r + dr < rows and 0 <= c + dc < cols}
            row.append(Cell(r, c, (float(img_pts[r, c, 0]), float(img_pts[r, c, 1])), nb))
        cells.append(row)
    return cells


def _contains(outer: np.ndarray, inner: np.ndarray) -> bool:
    poly = outer.reshape(-1, 1, 2)
    return all(cv2.pointPolygonTest(poly, (float(x), float(y)), False) >= 0 for x, y in inner)


def _choose_candidate(quads: List[np.ndarray], scores: List[float]) -> np.ndarray:
   
    valid = [(q, s, cv2.contourArea(q)) for q, s in zip(quads, scores) if s > 0]
    kept = [v for v in valid
            if not any(o is not v and o[2] < 0.8 * v[2] and _contains(v[0], o[0]) for o in valid)]
    best, _, best_area = max(kept or valid, key=lambda v: v[1])
    for q, s, area in valid:
        if area > best_area and best_area / area >= 0.8 and _contains(q, best):
            return q
    return best


class GridDetector:
    def __init__(self, config: Optional[GridConfig] = None):
        self.config = config or GridConfig()
        self.info = DetectionInfo()

    def detect(self, pre: PreprocessResult, previous: Optional[GridResult] = None) -> Optional[GridResult]:
        
        cfg = self.config
        info = self.info = DetectionInfo()

        quads = find_quads(pre.small_binary, cfg)
        info.candidates = quads
        if not quads:
            info.reason = "no quadrilateral"
            return None

        for q in quads:
            s, why = score_candidate(pre.gray, q / pre.scale, cfg)
            info.scores.append(s)
            info.reasons.append(why)
        best_score = max(info.scores)
        if best_score <= 0:
            info.reason = "no regular grid (" + (info.reasons[0] or "?") + ")"
            return None
        best = _choose_candidate(quads, info.scores)

        ref = previous.frame_corners if previous is not None else None
        corners = order_corners(best / pre.scale, ref)
        corners = refine_corners(pre.gray, corners, cfg)

        warp_b, M, (W, Hh) = _warp_and_binarize(pre.gray, corners, cfg.refine_size)
        px, py = analyze_profile(warp_b, 0), analyze_profile(warp_b, 1)
        score, why = _check_profiles(warp_b, px, py, cfg)
        if score <= 0:
            info.reason = "refine failed: " + why
            return None

        x0 = max(px.offset - px.pitch / 2, 0)
        x1 = min(px.offset + (px.count - 0.5) * px.pitch, W)
        y0 = max(py.offset - py.pitch / 2, 0)
        y1 = min(py.offset + (py.count - 0.5) * py.pitch, Hh)
        area_in_warp = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], np.float32)
        grid_corners = _transform(area_in_warp, np.linalg.inv(M))

        rows, cols, s = py.count, px.count, cfg.cell_size
        H = cv2.getPerspectiveTransform(grid_corners, _rect(cols * s, rows * s))
        H_inv = np.linalg.inv(H)
        warped = cv2.warpPerspective(pre.gray, H, (cols * s, rows * s), flags=cv2.INTER_LINEAR)

        cells = build_cells(rows, cols, s, H_inv)
        return GridResult(corners, grid_corners, rows, cols, s, H, H_inv, warped, score, cells)


def draw_grid_overlay(frame: np.ndarray, grid: GridResult, show_cells: bool = False,
                      scale: float = 1.0) -> None:
    fc = grid.frame_corners * scale
    cv2.polylines(frame, [fc.astype(np.int32)], True, (80, 220, 80), 2, cv2.LINE_AA)
    cv2.polylines(frame, [(grid.grid_corners * scale).astype(np.int32)], True, (255, 200, 0), 1, cv2.LINE_AA)
    for i, (x, y) in enumerate(fc):
        color = (60, 60, 230) if i == 0 else (80, 220, 80)
        cv2.circle(frame, (int(x), int(y)), 7 if i == 0 else 4, color, -1, cv2.LINE_AA)
        cv2.putText(frame, str(i), (int(x) + 8, int(y) - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2, cv2.LINE_AA)
    if show_cells:
        for row in grid.cells:
            for cell in row:
                cv2.circle(frame, (int(cell.center[0] * scale), int(cell.center[1] * scale)), 2, (0, 200, 255), -1)


def draw_warped_with_lines(grid: GridResult, width: Optional[int] = None) -> np.ndarray:
    
    img = grid.warped
    k = 1.0
    if width is not None and width != img.shape[1]:
        k = width / img.shape[1]
        img = cv2.resize(img, (width, max(1, round(img.shape[0] * k))), interpolation=cv2.INTER_AREA)
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    h, w = img.shape[:2]
    s = grid.cell_size * k
    for r in range(grid.rows + 1):
        y = min(int(round(r * s)), h - 1)
        cv2.line(img, (0, y), (w - 1, y), (0, 140, 255), 1)
    for c in range(grid.cols + 1):
        x = min(int(round(c * s)), w - 1)
        cv2.line(img, (x, 0), (x, h - 1), (0, 140, 255), 1)
    return img
