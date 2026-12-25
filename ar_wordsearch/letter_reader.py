from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import matplotlib
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image, ImageDraw, ImageFont

LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
IDX_C = LETTERS.index("C")
IDX_D = LETTERS.index("D")
IDX_G = LETTERS.index("G")
IDX_I = LETTERS.index("I")
IDX_L = LETTERS.index("L")
IDX_O = LETTERS.index("O")
IDX_Q = LETTERS.index("Q")
IDX_U = LETTERS.index("U")
IDX_V = LETTERS.index("V")

EXPECTED_HOLES: Dict[str, int] = {
    ch: (2 if ch == "B" else 1 if ch in ("A", "D", "O", "P", "Q", "R") else 0)
    for ch in LETTERS
}
EXP_HOLES_ARR = np.array([EXPECTED_HOLES[ch] for ch in LETTERS], dtype=np.int32)

DEFAULT_FONTS: Tuple[str, ...] = (
    "DejaVuSans-Bold",
    "DejaVuSans",
    "DejaVuSerif-Bold",
    "DejaVuSansMono-Bold",
    "Arial-Bold",
    "Hershey-Simplex",
)


@dataclass
class LetterReaderConfig:

    cell_canvas: int = 22
    template_size: int = 20
    glyph_box: int = 16
    blur_sigma: float = 0.7
    top_k: int = 3
    use_secondary_features: bool = True
    use_cv2_match_template: bool = False
    min_contrast: float = 25.0
    min_ink_area: int = 8
    max_ink_ratio: float = 0.78
    fonts: Optional[Tuple[str, ...]] = None


@dataclass
class GlyphFeatures:

    holes: int
    largest_hole_ratio: float
    aspect_ratio: float
    ink_ratio: float
    se_tail_score: float
    left_bar_density: float
    bottom_width_ratio: float
    mid_right_bar: float
    bottom_foot_ratio: float
    is_valid: bool = True
    hole_asym: float = 0.0


@dataclass
class CellReading:

    row: int
    col: int
    letter: str
    confidence: float
    candidates: List[Tuple[str, float]]
    raw_candidates: List[Tuple[str, float]]
    features: Optional[GlyphFeatures] = None


def _resolve_ttf_fonts() -> Dict[str, Path]:
    found: Dict[str, Path] = {}
    mpl_ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    candidates = {
        "DejaVuSans-Bold": [mpl_ttf / "DejaVuSans-Bold.ttf"],
        "DejaVuSans": [mpl_ttf / "DejaVuSans.ttf"],
        "DejaVuSerif-Bold": [mpl_ttf / "DejaVuSerif-Bold.ttf"],
        "DejaVuSansMono-Bold": [mpl_ttf / "DejaVuSansMono-Bold.ttf"],
        "DejaVuSerif": [mpl_ttf / "DejaVuSerif.ttf"],
        "Arial-Bold": [
            Path("C:/Windows/Fonts/arialbd.ttf"),
            Path("/usr/share/fonts/truetype/msttcorefonts/Arial_Bold.ttf"),
            mpl_ttf / "DejaVuSerif.ttf",
        ],
    }
    for name, paths in candidates.items():
        for p in paths:
            if p.exists():
                found[name] = p
                break
    return found


def _count_holes(glyph_mask: np.ndarray) -> Tuple[int, float]:
    padded = cv2.copyMakeBorder(glyph_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None or len(contours) == 0:
        return 0, 0.0
    ink_area = max(float(np.count_nonzero(glyph_mask)), 1.0)
    min_hole_area = max(8.0, 0.045 * ink_area)
    holes = 0
    max_area = 0.0
    hier = hierarchy[0]
    for i, cnt in enumerate(contours):
        if hier[i][3] != -1:
            area = float(cv2.contourArea(cnt))
            if area >= min_hole_area:
                holes += 1
                if area > max_area:
                    max_area = area
    return holes, max_area / ink_area


def _hole_vertical_asymmetry(glyph_mask: np.ndarray) -> float:
    h = glyph_mask.shape[0]
    padded = cv2.copyMakeBorder(glyph_mask, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=0)
    contours, hierarchy = cv2.findContours(padded, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return 0.0
    best, best_area = None, 0.0
    for i, cnt in enumerate(contours):
        if hierarchy[0][i][3] != -1:
            area = float(cv2.contourArea(cnt))
            if area > best_area:
                best, best_area = cnt, area
    if best is None:
        return 0.0
    _, y, _, bh = cv2.boundingRect(best)
    y -= 1
    return float(((h - (y + bh)) - y) / max(h, 1))


def _compute_zonal_descriptors(glyph_mask: np.ndarray) -> Tuple[float, float, float, float, float]:
    box = cv2.resize(glyph_mask, (24, 24), interpolation=cv2.INTER_AREA) > 127

    nw = float(box[:7, :7].mean())
    ne = float(box[:7, 17:].mean())
    sw = float(box[17:, :7].mean())
    se = float(box[17:, 17:].mean())
    se_tip = float(box[19:, 19:].mean())
    other_tips = (float(box[:5, :5].mean()) + float(box[:5, 19:].mean()) + float(box[19:, :5].mean())) / 3.0
    se_tail_score = 0.5 * (se - (nw + ne + sw) / 3.0) + 0.5 * (se_tip - other_tips)

    left_coverage = float(box[:, :4].any(axis=1).mean())
    tl_corner = float(box[:5, :5].mean())
    bl_corner = float(box[19:, :5].mean())
    left_bar_density = 0.5 * left_coverage + 0.25 * (tl_corner + bl_corner)

    def _row_span(rows_slice: np.ndarray) -> float:
        cols_with_ink = np.where(rows_slice.any(axis=0))[0]
        if cols_with_ink.size == 0:
            return 0.0
        return float(cols_with_ink[-1] - cols_with_ink[0] + 1) / 24.0

    mid_span = max(_row_span(box[9:15, :]), 1e-6)
    bot_span = _row_span(box[18:23, :])
    bottom_width_ratio = float(bot_span / mid_span)

    mid_right_bar = float(box[10:16, 12:].mean())

    bottom_foot_ratio = float(box[18:, 12:].mean())

    return se_tail_score, left_bar_density, bottom_width_ratio, mid_right_bar, bottom_foot_ratio


def _compute_glyph_features(glyph_mask: np.ndarray, bw: int, bh: int, ink_ratio: float) -> GlyphFeatures:
    holes, largest_hole_ratio = _count_holes(glyph_mask)
    aspect_ratio = float(bw) / float(max(bh, 1))
    se_tail, left_bar, bot_w, mid_right, bot_foot = _compute_zonal_descriptors(glyph_mask)

    return GlyphFeatures(
        holes=holes,
        largest_hole_ratio=largest_hole_ratio,
        aspect_ratio=aspect_ratio,
        ink_ratio=ink_ratio,
        se_tail_score=se_tail,
        left_bar_density=left_bar,
        bottom_width_ratio=bot_w,
        mid_right_bar=mid_right,
        bottom_foot_ratio=bot_foot,
        is_valid=True,
        hole_asym=_hole_vertical_asymmetry(glyph_mask),
    )


def extract_glyph(
    cell_gray: np.ndarray,
    cfg: Optional[LetterReaderConfig] = None,
    target_size: Optional[int] = None,
) -> Tuple[Optional[np.ndarray], Optional[GlyphFeatures]]:
    cfg = cfg or LetterReaderConfig()
    out_size = target_size if target_size is not None else cfg.cell_canvas
    if cell_gray is None or cell_gray.size == 0:
        return None, None

    if cell_gray.ndim == 3:
        cell_gray = cv2.cvtColor(cell_gray, cv2.COLOR_BGR2GRAY)

    if float(cell_gray.max()) - float(cell_gray.min()) < cfg.min_contrast:
        return None, None

    _, bw = cv2.threshold(cell_gray, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    ink_ratio = float(np.count_nonzero(bw)) / float(bw.size)
    if ink_ratio < 0.008 or ink_ratio > cfg.max_ink_ratio:
        return None, None

    H, W = bw.shape[:2]
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if num_labels <= 1:
        return None, None

    cx_img, cy_img = W * 0.5, H * 0.5
    sigma = 0.28 * max(min(H, W), 1)
    two_sig2 = 2.0 * sigma * sigma

    valid_comps: List[Tuple[int, float, Tuple[int, int, int, int]]] = []
    for i in range(1, num_labels):
        x, y, cw, ch, area = (
            int(stats[i, 0]),
            int(stats[i, 1]),
            int(stats[i, 2]),
            int(stats[i, 3]),
            int(stats[i, 4]),
        )
        if area < cfg.min_ink_area:
            continue

        touches_border = (x == 0 or y == 0 or x + cw >= W or y + ch >= H)
        if touches_border:
            mx, my = float(centroids[i, 0]), float(centroids[i, 1])
            near_edge = (
                mx < 0.18 * W or mx > 0.82 * W or my < 0.18 * H or my > 0.82 * H
            )
            thin_h_strip = cw > 0.72 * W and ch <= max(6, int(0.18 * H))
            thin_v_strip = ch > 0.72 * H and cw <= max(6, int(0.18 * W))
            edge_hugger = (
                (x == 0 and x + cw < 0.24 * W)
                or (x + cw >= W and x > 0.76 * W)
                or (y == 0 and y + ch < 0.24 * H)
                or (y + ch >= H and y > 0.76 * H)
            )
            l_frame = (cw >= 0.78 * W or ch >= 0.78 * H) and (area / float(max(cw * ch, 1)) < 0.24)
            if thin_h_strip or thin_v_strip or edge_hugger or near_edge or l_frame:
                continue

        dx = float(centroids[i, 0]) - cx_img
        dy = float(centroids[i, 1]) - cy_img
        score = float(area) * math.exp(-(dx * dx + dy * dy) / max(two_sig2, 1e-6))
        valid_comps.append((i, score, (x, y, cw, ch)))

    if not valid_comps:
        return None, None

    valid_comps.sort(key=lambda t: t[1], reverse=True)
    primary_idx, _, (px, py, pw, ph) = valid_comps[0]

    mask_bool = labels == primary_idx
    margin = 4
    px0, py0, px1, py1 = px - margin, py - margin, px + pw + margin, py + ph + margin
    for idx, _, (x, y, cw, ch) in valid_comps[1:]:
        mx, my = float(centroids[idx, 0]), float(centroids[idx, 1])
        in_central = (0.15 * W <= mx <= 0.85 * W) and (0.15 * H <= my <= 0.85 * H)
        overlaps = not (x + cw < px0 or x > px1 or y + ch < py0 or y > py1)
        if in_central and overlaps:
            mask_bool |= (labels == idx)

    col_any = np.flatnonzero(mask_bool.any(axis=0))
    row_any = np.flatnonzero(mask_bool.any(axis=1))
    if col_any.size == 0 or row_any.size == 0:
        return None, None
    x0, x1 = int(col_any[0]), int(col_any[-1]) + 1
    y0, y1 = int(row_any[0]), int(row_any[-1]) + 1
    glyph_crop = mask_bool[y0:y1, x0:x1].astype(np.uint8) * 255
    gh, gw = glyph_crop.shape[:2]
    if gh < 3 or gw < 1:
        return None, None

    features = _compute_glyph_features(glyph_crop, gw, gh, ink_ratio)

    scale = float(cfg.glyph_box) / float(max(gw, gh))
    new_w = max(1, int(round(gw * scale)))
    new_h = max(1, int(round(gh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(glyph_crop, (new_w, new_h), interpolation=interp)

    canvas = np.zeros((out_size, out_size), dtype=np.float32)
    ox = (out_size - new_w) // 2
    oy = (out_size - new_h) // 2
    canvas[oy : oy + new_h, ox : ox + new_w] = resized.astype(np.float32) / 255.0

    if cfg.blur_sigma > 0:
        canvas = cv2.GaussianBlur(canvas, (3, 3), cfg.blur_sigma)

    return canvas, features


def _render_ttf_letter(ch: str, font_path: Path, size: int = 96) -> np.ndarray:
    pil_img = Image.new("L", (size, size), 255)
    draw = ImageDraw.Draw(pil_img)
    font = ImageFont.truetype(str(font_path), int(size * 0.66))
    bbox = draw.textbbox((0, 0), ch, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    x = (size - tw) / 2.0 - bbox[0]
    y = (size - th) / 2.0 - bbox[1]
    draw.text((x, y), ch, fill=0, font=font)
    return np.asarray(pil_img, dtype=np.uint8)


def _render_hershey_letter(ch: str, size: int = 96) -> np.ndarray:
    img = np.full((size, size), 255, dtype=np.uint8)
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale, thick = 2.0, 4
    (tw, th), _ = cv2.getTextSize(ch, font, scale, thick)
    x = (size - tw) // 2
    y = (size + th) // 2
    cv2.putText(img, ch, (x, y), font, scale, 0, thick, cv2.LINE_AA)
    return img


class TemplateBank:

    def __init__(self, cfg: Optional[LetterReaderConfig] = None):
        self.cfg = cfg or LetterReaderConfig()
        self.fonts: List[str] = []
        self.templates: List[Tuple[int, str, np.ndarray]] = []
        self.ar_ranges: Dict[str, Tuple[float, float]] = {}
        self.ar_low_arr: np.ndarray = np.full(len(LETTERS), 0.3, dtype=np.float32)
        self.ar_high_arr: np.ndarray = np.full(len(LETTERS), 1.4, dtype=np.float32)
        self.template_letter_idx: np.ndarray = np.empty(0, dtype=np.int32)
        self.template_unit_matrix: np.ndarray = np.empty((0, 0), dtype=np.float32)
        self._build()

    def _build(self) -> None:
        ttf_map = _resolve_ttf_fonts()
        requested = self.cfg.fonts or DEFAULT_FONTS

        ar_by_letter: Dict[str, List[float]] = {ch: [] for ch in LETTERS}

        for font_name in requested:
            if font_name == "Hershey-Simplex":
                renderer = _render_hershey_letter
            elif font_name in ttf_map:
                fpath = ttf_map[font_name]
                renderer = lambda c, p=fpath: _render_ttf_letter(c, p)
            else:
                continue

            loaded_any = False
            for idx, ch in enumerate(LETTERS):
                raw = renderer(ch)
                patch, feat = extract_glyph(raw, self.cfg, target_size=self.cfg.template_size)
                if patch is None or feat is None:
                    continue
                self.templates.append((idx, font_name, patch))
                ar_by_letter[ch].append(feat.aspect_ratio)
                loaded_any = True

            if loaded_any:
                self.fonts.append(font_name)

        if len(self.fonts) < 4:
            for fname, fpath in ttf_map.items():
                if fname in self.fonts:
                    continue
                for idx, ch in enumerate(LETTERS):
                    raw = _render_ttf_letter(ch, fpath)
                    patch, feat = extract_glyph(raw, self.cfg, target_size=self.cfg.template_size)
                    if patch is not None and feat is not None:
                        self.templates.append((idx, fname, patch))
                        ar_by_letter[ch].append(feat.aspect_ratio)
                self.fonts.append(fname)
                if len(self.fonts) >= 4:
                    break

        for idx, ch in enumerate(LETTERS):
            vals = ar_by_letter[ch]
            lo, hi = (min(vals), max(vals)) if vals else (0.4, 1.0)
            self.ar_ranges[ch] = (lo, hi)
            self.ar_low_arr[idx] = lo * 0.72
            self.ar_high_arr[idx] = hi * 1.32

        if self.templates:
            self.template_letter_idx = np.array([t[0] for t in self.templates], dtype=np.int32)
            flat = np.stack([t[2].reshape(-1) for t in self.templates], axis=0).astype(np.float32)
            zero = flat - flat.mean(axis=1, keepdims=True)
            norms = np.maximum(np.linalg.norm(zero, axis=1, keepdims=True), 1e-6)
            self.template_unit_matrix = (zero / norms).astype(np.float32)


class LetterReader:

    def __init__(
        self,
        config: Optional[LetterReaderConfig] = None,
        bank: Optional[TemplateBank] = None,
    ):
        self.config = config or LetterReaderConfig()
        self.bank = bank or TemplateBank(self.config)

    def _apply_secondary_features(
        self,
        raw_scores: np.ndarray,
        feat: Optional[GlyphFeatures],
    ) -> np.ndarray:
        scores = raw_scores.copy()
        if not self.config.use_secondary_features or feat is None:
            return scores

        has_large_hole = feat.holes >= 1 and feat.largest_hole_ratio >= 0.16
        if feat.holes == 0:
            scores[EXP_HOLES_ARR >= 1] -= 0.015
        elif feat.holes == 1:
            scores[EXP_HOLES_ARR == 0] -= (0.035 if has_large_hole else 0.010)
            scores[EXP_HOLES_ARR == 2] -= 0.012
            scores[EXP_HOLES_ARR == 1] += 0.015
        else:
            scores[EXP_HOLES_ARR == 0] -= (0.040 if has_large_hole else 0.012)
            scores[EXP_HOLES_ARR == 1] -= 0.018
            scores[EXP_HOLES_ARR == 2] += 0.020

        ar = feat.aspect_ratio
        low_mask = ar < self.bank.ar_low_arr
        if low_mask.any():
            rel = (self.bank.ar_low_arr[low_mask] - ar) / np.maximum(self.bank.ar_low_arr[low_mask], 1e-6)
            scores[low_mask] -= np.minimum(0.10, 0.22 * rel)
        high_mask = ar > self.bank.ar_high_arr
        if high_mask.any():
            rel = (ar - self.bank.ar_high_arr[high_mask]) / np.maximum(self.bank.ar_high_arr[high_mask], 1e-6)
            scores[high_mask] -= np.minimum(0.10, 0.22 * rel)

        top_score = float(scores.max())
        margin = 0.065

        if scores[IDX_O] >= top_score - margin and scores[IDX_Q] >= top_score - margin:
            if feat.hole_asym > 0.065 or feat.se_tail_score > 0.12:
                q_evidence = max(feat.hole_asym - 0.065, 0.0) * 0.6 + max(feat.se_tail_score - 0.12, 0.0) * 0.30
                delta = min(0.06, 0.02 + q_evidence)
                scores[IDX_Q] += delta
                scores[IDX_O] -= delta
            elif feat.hole_asym < 0.05 and feat.se_tail_score < 0.08:
                delta = min(0.040, 0.45 * (0.08 - feat.se_tail_score))
                scores[IDX_O] += delta
                scores[IDX_Q] -= delta

        if scores[IDX_O] >= top_score - margin and scores[IDX_D] >= top_score - margin:
            if feat.left_bar_density > 0.68:
                delta = min(0.040, 0.25 * (feat.left_bar_density - 0.68))
                scores[IDX_D] += delta
                scores[IDX_O] -= delta
            elif feat.left_bar_density < 0.55:
                delta = min(0.040, 0.25 * (0.55 - feat.left_bar_density))
                scores[IDX_O] += delta
                scores[IDX_D] -= delta

        if scores[IDX_U] >= top_score - margin and scores[IDX_V] >= top_score - margin:
            if feat.bottom_width_ratio > 0.64:
                delta = min(0.040, 0.22 * (feat.bottom_width_ratio - 0.64))
                scores[IDX_U] += delta
                scores[IDX_V] -= delta
            elif feat.bottom_width_ratio < 0.46:
                delta = min(0.040, 0.22 * (0.46 - feat.bottom_width_ratio))
                scores[IDX_V] += delta
                scores[IDX_U] -= delta

        if scores[IDX_C] >= top_score - margin and scores[IDX_G] >= top_score - margin:
            if feat.mid_right_bar > 0.28:
                delta = min(0.045, 0.25 * (feat.mid_right_bar - 0.28))
                scores[IDX_G] += delta
                scores[IDX_C] -= delta
            elif feat.mid_right_bar < 0.14:
                scores[IDX_C] += 0.025
                scores[IDX_G] -= 0.025

        if scores[IDX_I] >= top_score - margin and scores[IDX_L] >= top_score - margin:
            if feat.bottom_foot_ratio > 0.18 and feat.aspect_ratio > 0.42:
                scores[IDX_L] += 0.035
                scores[IDX_I] -= 0.035
            elif feat.bottom_foot_ratio < 0.10 and feat.aspect_ratio < 0.38:
                scores[IDX_I] += 0.035
                scores[IDX_L] -= 0.035

        return scores

    def _build_reading(
        self,
        row: int,
        col: int,
        raw_scores: np.ndarray,
        feat: Optional[GlyphFeatures],
    ) -> CellReading:
        k = max(1, self.config.top_k)
        raw_clamped = np.clip(raw_scores, 0.0, 1.0)
        raw_order = np.argsort(-raw_clamped)[:k]
        raw_cands = [(LETTERS[int(i)], round(float(raw_clamped[i]), 4)) for i in raw_order]

        adj_scores = np.clip(self._apply_secondary_features(raw_scores, feat), 0.0, 1.0)
        order = np.argsort(-adj_scores)[:k]
        cands = [(LETTERS[int(i)], round(float(adj_scores[i]), 4)) for i in order]
        best_ch, best_conf = cands[0]
        return CellReading(
            row=row,
            col=col,
            letter=best_ch,
            confidence=best_conf,
            candidates=cands,
            raw_candidates=raw_cands,
            features=feat,
        )

    def read_cell(self, cell_gray: np.ndarray, row: int = 0, col: int = 0) -> CellReading:
        patch, feat = extract_glyph(cell_gray, self.config, target_size=self.config.cell_canvas)
        if patch is None or feat is None:
            return CellReading(row=row, col=col, letter="?", confidence=0.0, candidates=[], raw_candidates=[], features=None)

        raw_scores = np.full(len(LETTERS), -1.0, dtype=np.float32)
        for letter_idx, _, tpl in self.bank.templates:
            res = cv2.matchTemplate(patch, tpl, cv2.TM_CCOEFF_NORMED)
            score = float(res.max())
            if score > raw_scores[letter_idx]:
                raw_scores[letter_idx] = score

        return self._build_reading(row, col, raw_scores, feat)

    def _match_patches_batch(self, patches: np.ndarray) -> np.ndarray:
        n_cells = patches.shape[0]
        if n_cells == 0 or not self.bank.templates:
            return np.full((n_cells, len(LETTERS)), -1.0, dtype=np.float32)

        tsz = self.config.template_size
        shift_span = self.config.cell_canvas - tsz + 1
        n_shifts = shift_span * shift_span

        win = sliding_window_view(patches, (tsz, tsz), axis=(1, 2))
        w_flat = win.reshape(n_cells * n_shifts, tsz * tsz)
        w_zero = w_flat - w_flat.mean(axis=1, keepdims=True)
        w_norm = np.linalg.norm(w_zero, axis=1, keepdims=True)
        w_unit = w_zero / np.maximum(w_norm, 1e-6)
        w_unit[w_norm[:, 0] < 1e-5] = 0.0

        tpl_scores = (w_unit @ self.bank.template_unit_matrix.T).reshape(n_cells, n_shifts, -1)
        best_per_tpl = tpl_scores.max(axis=1)

        letter_scores = np.full((n_cells, len(LETTERS)), -1.0, dtype=np.float32)
        l_idx = self.bank.template_letter_idx
        for li in range(len(LETTERS)):
            cols_mask = l_idx == li
            if cols_mask.any():
                letter_scores[:, li] = best_per_tpl[:, cols_mask].max(axis=1)
        return letter_scores

    def _match_tiled_cv2(
        self,
        patches_grid: np.ndarray,
        valid: np.ndarray,
        rows: int,
        cols: int,
    ) -> np.ndarray:
        cfg = self.config
        csz = cfg.cell_canvas
        tsz = cfg.template_size
        shift_span = csz - tsz + 1
        stride = csz + 4
        tiled = np.zeros((rows * stride, cols * stride), dtype=np.float32)
        for r in range(rows):
            for c in range(cols):
                if valid[r, c]:
                    tiled[r * stride : r * stride + csz, c * stride : c * stride + csz] = patches_grid[r, c]

        raw_scores = np.full((rows, cols, len(LETTERS)), -1.0, dtype=np.float32)
        if not valid.any():
            return raw_scores

        row_starts = np.arange(rows) * stride
        col_starts = np.arange(cols) * stride
        r_idx = (row_starts[:, None] + np.arange(shift_span)[None, :]).reshape(-1)
        c_idx = (col_starts[:, None] + np.arange(shift_span)[None, :]).reshape(-1)

        for letter_idx, _, tpl in self.bank.templates:
            res = cv2.matchTemplate(tiled, tpl, cv2.TM_CCOEFF_NORMED)
            sub = res[np.ix_(r_idx, c_idx)]
            cell_max = sub.reshape(rows, shift_span, cols, shift_span).max(axis=(1, 3))
            np.maximum(raw_scores[:, :, letter_idx], cell_max, out=raw_scores[:, :, letter_idx])
        return raw_scores

    def read_grid(
        self,
        warped_gray: np.ndarray,
        rows: int,
        cols: int,
        cell_size: int,
    ) -> List[List[CellReading]]:
        cfg = self.config
        if warped_gray.ndim == 3:
            warped_gray = cv2.cvtColor(warped_gray, cv2.COLOR_BGR2GRAY)

        csz = cfg.cell_canvas
        patches_grid = np.zeros((rows, cols, csz, csz), dtype=np.float32)
        features: List[List[Optional[GlyphFeatures]]] = [[None] * cols for _ in range(rows)]
        valid = np.zeros((rows, cols), dtype=bool)

        for r in range(rows):
            y0, y1 = r * cell_size, (r + 1) * cell_size
            for c in range(cols):
                x0, x1 = c * cell_size, (c + 1) * cell_size
                patch, feat = extract_glyph(warped_gray[y0:y1, x0:x1], cfg, target_size=csz)
                if patch is not None and feat is not None:
                    patches_grid[r, c] = patch
                    features[r][c] = feat
                    valid[r, c] = True

        if cfg.use_cv2_match_template:
            raw_scores = self._match_tiled_cv2(patches_grid, valid, rows, cols)
        else:
            raw_scores = np.full((rows, cols, len(LETTERS)), -1.0, dtype=np.float32)
            if valid.any():
                raw_scores[valid] = self._match_patches_batch(patches_grid[valid])

        readings: List[List[CellReading]] = []
        for r in range(rows):
            row_list: List[CellReading] = []
            for c in range(cols):
                if not valid[r, c]:
                    row_list.append(
                        CellReading(row=r, col=c, letter="?", confidence=0.0, candidates=[], raw_candidates=[], features=None)
                    )
                else:
                    row_list.append(self._build_reading(r, c, raw_scores[r, c], features[r][c]))
            readings.append(row_list)
        return readings

    def read_grid_all_orientations(
        self,
        warped_gray: np.ndarray,
        rows: int,
        cols: int,
        cell_size: int,
    ) -> Dict[int, List[List[CellReading]]]:
        if self.config.use_cv2_match_template:
            return {
                0: self.read_grid(warped_gray, rows, cols, cell_size),
                90: self.read_grid(cv2.rotate(warped_gray, cv2.ROTATE_90_CLOCKWISE), cols, rows, cell_size),
                180: self.read_grid(cv2.rotate(warped_gray, cv2.ROTATE_180), rows, cols, cell_size),
                270: self.read_grid(cv2.rotate(warped_gray, cv2.ROTATE_90_COUNTERCLOCKWISE), cols, rows, cell_size),
            }

        cfg = self.config
        if warped_gray.ndim == 3:
            warped_gray = cv2.cvtColor(warped_gray, cv2.COLOR_BGR2GRAY)

        csz = cfg.cell_canvas
        patches_0 = np.zeros((rows, cols, csz, csz), dtype=np.float32)
        feats_0: List[List[Optional[GlyphFeatures]]] = [[None] * cols for _ in range(rows)]
        valid_0 = np.zeros((rows, cols), dtype=bool)

        for r in range(rows):
            y0, y1 = r * cell_size, (r + 1) * cell_size
            for c in range(cols):
                x0, x1 = c * cell_size, (c + 1) * cell_size
                patch, feat = extract_glyph(warped_gray[y0:y1, x0:x1], cfg, target_size=csz)
                if patch is not None and feat is not None:
                    patches_0[r, c] = patch
                    feats_0[r][c] = feat
                    valid_0[r, c] = True

        rot_specs = [
            (0, 0, rows, cols),
            (90, 3, cols, rows),
            (180, 2, rows, cols),
            (270, 1, cols, rows),
        ]

        all_valid_patches: List[np.ndarray] = []
        orient_meta: List[Tuple[int, int, int, np.ndarray, List[List[Optional[GlyphFeatures]]]]] = []

        for rot_deg, k_ccw, r_rot, c_rot in rot_specs:
            p_rot = np.rot90(patches_0, k=k_ccw, axes=(0, 1))
            if k_ccw:
                p_rot = np.rot90(p_rot, k=k_ccw, axes=(2, 3))
            v_rot = np.rot90(valid_0, k=k_ccw, axes=(0, 1))

            f_rot: List[List[Optional[GlyphFeatures]]] = [[None] * c_rot for _ in range(r_rot)]
            for rr in range(r_rot):
                for cc in range(c_rot):
                    if not v_rot[rr, cc]:
                        continue
                    if rot_deg == 0:
                        f_rot[rr][cc] = feats_0[rr][cc]
                    elif rot_deg == 90:
                        f_src = feats_0[rows - 1 - cc][rr]
                        f_rot[rr][cc] = _rotate_features(f_src, p_rot[rr, cc], 90)
                    elif rot_deg == 180:
                        f_src = feats_0[rows - 1 - rr][cols - 1 - cc]
                        f_rot[rr][cc] = _rotate_features(f_src, p_rot[rr, cc], 180)
                    else:
                        f_src = feats_0[cc][cols - 1 - rr]
                        f_rot[rr][cc] = _rotate_features(f_src, p_rot[rr, cc], 270)

            if v_rot.any():
                all_valid_patches.append(p_rot[v_rot])
            orient_meta.append((rot_deg, r_rot, c_rot, v_rot, f_rot))

        batch_scores = (
            self._match_patches_batch(np.concatenate(all_valid_patches, axis=0))
            if all_valid_patches
            else np.empty((0, len(LETTERS)), dtype=np.float32)
        )

        out: Dict[int, List[List[CellReading]]] = {}
        offset = 0
        for rot_deg, r_rot, c_rot, v_rot, f_rot in orient_meta:
            n_v = int(v_rot.sum())
            scores_rot = np.full((r_rot, c_rot, len(LETTERS)), -1.0, dtype=np.float32)
            if n_v > 0:
                scores_rot[v_rot] = batch_scores[offset : offset + n_v]
                offset += n_v

            readings: List[List[CellReading]] = []
            for rr in range(r_rot):
                row_list: List[CellReading] = []
                for cc in range(c_rot):
                    if not v_rot[rr, cc]:
                        row_list.append(
                            CellReading(row=rr, col=cc, letter="?", confidence=0.0, candidates=[], raw_candidates=[], features=None)
                        )
                    else:
                        row_list.append(self._build_reading(rr, cc, scores_rot[rr, cc], f_rot[rr][cc]))
                readings.append(row_list)
            out[rot_deg] = readings
        return out


def _rotate_features(
    src: Optional[GlyphFeatures],
    patch_rot: np.ndarray,
    rot_deg: int,
) -> Optional[GlyphFeatures]:
    if src is None:
        return None
    ar = src.aspect_ratio if rot_deg == 180 else (1.0 / max(src.aspect_ratio, 1e-6))

    fg = patch_rot > 0.35
    col_any = np.flatnonzero(fg.any(axis=0))
    row_any = np.flatnonzero(fg.any(axis=1))
    if col_any.size == 0 or row_any.size == 0:
        return src
    crop = fg[int(row_any[0]) : int(row_any[-1]) + 1, int(col_any[0]) : int(col_any[-1]) + 1].astype(np.uint8) * 255
    se_tail, left_bar, bot_w, mid_right, bot_foot = _compute_zonal_descriptors(crop)

    return GlyphFeatures(
        holes=src.holes,
        largest_hole_ratio=src.largest_hole_ratio,
        aspect_ratio=ar,
        ink_ratio=src.ink_ratio,
        se_tail_score=se_tail,
        left_bar_density=left_bar,
        bottom_width_ratio=bot_w,
        mid_right_bar=mid_right,
        bottom_foot_ratio=bot_foot,
        is_valid=True,
        hole_asym=_hole_vertical_asymmetry(crop),
    )
