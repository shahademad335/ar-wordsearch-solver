import cv2
import numpy as np



def word_colors(results):
    found = sorted(word for word, result in (results or {}).items() if result.found)
    return {word: tuple(int(v) for v in cv2.cvtColor(np.uint8([[[round(i * 180 / len(found)) % 180, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])
            for i, word in enumerate(found)}


class AROverlay:
    def __init__(self, opacity=0.38, thickness_ratio=0.65):
        if not 0 < opacity < 1 or not 0 < thickness_ratio <= 1:
            raise ValueError('Invalid opacity or thickness ratio')
        self.opacity = opacity
        self.thickness_ratio = thickness_ratio
        self.reset()

    def reset(self):
        self._key = None
        self.layer = None
        self.build_count = 0

    def update(self, grid, results):
        placements = tuple((word, tuple(tuple(o.grid_cells) for o in res.occurrences))
                           for word, res in sorted(results.items()) if res.found)
        h, w = grid.warped.shape[:2]
        key = (h, w, grid.rows, grid.cols, grid.cell_size, placements)
        if key == self._key:
            return self.layer, False
        layer = np.zeros((h, w, 4), np.uint8)
        thickness = max(1, round(grid.cell_size * self.thickness_ratio))
        colors = word_colors(results)
        for word, occurrences in placements:
            color = colors[word]
            for cells in occurrences:
                if not cells:
                    continue
                if any(not (0 <= r < grid.rows and 0 <= c < grid.cols) for r, c in cells):
                    raise ValueError('Word outside canonical grid')
                points = [(round((c + 0.5) * grid.cell_size), round((r + 0.5) * grid.cell_size)) for r, c in cells]
                mask = np.zeros((h, w), np.uint8)
                cv2.line(mask, points[0], points[-1], 255, thickness, cv2.LINE_AA)
                cv2.circle(mask, points[0], thickness // 2, 255, -1, cv2.LINE_AA)
                cv2.circle(mask, points[-1], thickness // 2, 255, -1, cv2.LINE_AA)
                selected = mask > 0
                layer[selected, :3] = color
                layer[selected, 3] = np.rint(mask[selected] * self.opacity).astype(np.uint8)
        self.layer, self._key = layer, key
        self.build_count += 1
        return layer, True

    @staticmethod
    def blend(image, layer):
        base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image
        alpha = layer[:, :, 3:4].astype(np.float32) / 255
        return np.rint(base * (1 - alpha) + layer[:, :, :3] * alpha).astype(np.uint8)


def project_overlay(frame, layer, H_inv):
    if frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8:
        raise ValueError('Expected uint8 BGR frame')
    if layer.ndim != 3 or layer.shape[2] != 4 or layer.dtype != np.uint8:
        raise ValueError('Expected uint8 BGRA overlay')
    H = np.asarray(H_inv, dtype=np.float64)
    if H.shape != (3, 3) or not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
        raise ValueError('Invalid homography')
    h, w = frame.shape[:2]
    lh, lw = layer.shape[:2]
    corners = cv2.perspectiveTransform(np.float32([[[0,0],[lw,0],[lw,lh],[0,lh]]]), H)[0]
    denom = np.array([H[2,2], H[2,0]*lw+H[2,2], H[2,0]*lw+H[2,1]*lh+H[2,2], H[2,1]*lh+H[2,2]])
    if np.isfinite(corners).all() and (np.all(denom>0) or np.all(denom<0)):
        expanded = cv2.perspectiveTransform(np.float32([[[-1,-1],[lw+1,-1],[lw+1,lh+1],[-1,lh+1]]]), H)[0]
        x0,y0 = np.maximum(np.floor(expanded.min(axis=0))-2,0).astype(int)
        x1,y1 = np.minimum(np.ceil(expanded.max(axis=0))+2,[w,h]).astype(int)
    else:
        x0,y0,x1,y1=0,0,w,h
    out=frame.copy()
    if x1<=x0 or y1<=y0:
        return out
    alpha = layer[:,:,3:4].astype(np.float32)/255.0
    premult = np.empty(layer.shape,np.float32)
    premult[:,:,:3] = layer[:,:,:3]*alpha
    premult[:,:,3:4] = alpha
    local = H.copy()
    local[0] -= x0*H[2]
    local[1] -= y0*H[2]
    projected=cv2.warpPerspective(premult,local,(x1-x0,y1-y0),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_CONSTANT,borderValue=0)
    roi=out[y0:y1,x0:x1]
    roi[:] = np.clip(np.rint(roi*(1-projected[:,:,3:4])+projected[:,:,:3]),0,255).astype(np.uint8)
    return out


class PoseSmoother:
    def __init__(self, alpha=0.25, fast_motion_px=12.0):
        if not 0 < alpha <= 1 or fast_motion_px <= 0:
            raise ValueError('Invalid smoothing parameters')
        self.alpha = alpha
        self.fast_motion_px = fast_motion_px
        self.reset()

    def reset(self):
        self._corners = None
        self._source = None

    def update(self, grid):
        if grid is None:
            self.reset()
            return None
        w, h = grid.cols * grid.cell_size, grid.rows * grid.cell_size
        src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
        dst = np.asarray(grid.grid_corners, dtype=np.float32).reshape(4, 2)
        if not np.isfinite(src).all() or not np.isfinite(dst).all():
            self.reset()
            raise ValueError('Nonfinite corners')
        if not cv2.isContourConvex(dst) or not cv2.isContourConvex(src):
            self.reset()
            raise ValueError('Invalid quadrilateral')
        if self._corners is None or not np.array_equal(src, self._source):
            smoothed = dst.copy()
        else:
            distance = float(np.max(np.linalg.norm(dst - self._corners, axis=1)))
            weight = self.alpha + (1 - self.alpha) * min(distance / self.fast_motion_px, 1)
            smoothed = ((1-weight)*self._corners + weight*dst).astype(np.float32)
            if not cv2.isContourConvex(smoothed) or cv2.contourArea(smoothed) < 1:
                smoothed = dst.copy()
        H = cv2.getPerspectiveTransform(src, smoothed)
        if not np.isfinite(H).all() or np.linalg.matrix_rank(H) != 3:
            self.reset()
            raise ValueError('Invalid display homography')
        self._corners = smoothed.copy()
        self._source = src.copy()
        return H


class OcclusionMask:
    def __init__(self, difference_threshold=0.55):
        self.difference_threshold = difference_threshold
        self.reset()

    def reset(self):
        self.reference = None
        self.geometry = None
        self.color_reference = None

    @staticmethod
    def _features(warped, rows, cols, cell_size=None):
        gray = cv2.cvtColor(warped, cv2.COLOR_BGR2GRAY) if warped.ndim == 3 else warped
        h, w = gray.shape
        sy, sx = (cell_size, cell_size) if cell_size else (h / rows, w / cols)
        if rows <= 0 or cols <= 0 or rows * sy > h + 1 or cols * sx > w + 1:
            raise ValueError('Invalid grid geometry')
        masks = []
        valid = []
        for r in range(rows):
            for c in range(cols):
                cell = gray[round((r+.14)*sy):round((r+.86)*sy),
                            round((c+.14)*sx):round((c+.86)*sx)]
                if cell.size == 0:
                    raise ValueError('Empty cell')
                cell = cv2.resize(cell, (32, 32), interpolation=cv2.INTER_AREA)
                cell = cv2.GaussianBlur(cell, (3, 3), 0)
                flat = np.partition(cell.ravel(), (51, 52, 971, 972))
                lo = float(flat[51]) + .15 * (float(flat[52])-float(flat[51]))
                hi = float(flat[971]) + .85 * (float(flat[972])-float(flat[971]))
                _, mask = cv2.threshold(cell, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
                mask = mask > 0
                original_ink = mask.mean()
                ys, xs = np.where(mask)
                if len(xs):
                    glyph = mask[ys.min():ys.max()+1, xs.min():xs.max()+1]
                    mask = cv2.resize(glyph.astype(np.uint8), (32, 32),
                                      interpolation=cv2.INTER_NEAREST).astype(bool)
                ink = original_ink
                valid.append(hi-lo >= 25 and .025 <= ink <= .60)
                masks.append(mask)
        return np.array(masks), np.array(valid)


    @staticmethod
    def _chroma(grid, frame):
        n = 12
        scale = n / grid.cell_size
        H = np.diag([scale, scale, 1.0]) @ grid.H
        small = cv2.warpPerspective(frame, H, (grid.cols*n, grid.rows*n))
        bgr = small.astype(np.float32)
        total = bgr.sum(axis=2)
        chroma = bgr / np.maximum(total[..., None], 1)
        cells = chroma.reshape(grid.rows,n,grid.cols,n,3).transpose(0,2,1,3,4)
        bright = (total.reshape(grid.rows,n,grid.cols,n).transpose(0,2,1,3) >= 75)
        return cells, bright

    def accept(self, grid, frame=None):
        self.geometry = (grid.rows, grid.cols, grid.cell_size, grid.warped.shape[:2])
        self.reference = self._features(grid.warped, grid.rows, grid.cols, grid.cell_size)

        self.color_reference = None
        if frame is not None:
            cells, bright = self._chroma(grid, frame)
            self.color_reference = (cells * bright[...,None]).sum(axis=(2,3)) / np.maximum(bright.sum(axis=(2,3))[...,None],1)

    def hidden_cells(self, grid, frame=None):
        geometry = (grid.rows, grid.cols, grid.cell_size, grid.warped.shape[:2])
        if self.reference is None or geometry != self.geometry:
            return np.ones((grid.rows, grid.cols), dtype=bool)
        masks, valid = self._features(grid.warped, grid.rows, grid.cols, grid.cell_size)
        ref, ref_valid = self.reference
        union = (masks | ref).sum(axis=(1, 2))
        diff = (masks ^ ref).sum(axis=(1, 2)) / np.maximum(union, 1)
        hidden = ~valid | ~ref_valid | (diff >= self.difference_threshold)
        kernel = np.ones((5, 5), np.uint8)
        for i in np.flatnonzero(valid & ref_valid & (diff >= self.difference_threshold)):
            a, b = masks[i], ref[i]
            da = cv2.dilate(a.astype(np.uint8), kernel).astype(bool)
            db = cv2.dilate(b.astype(np.uint8), kernel).astype(bool)
            missing = (b & ~da).sum() / max(b.sum(), 1)
            extra = (a & ~db).sum() / max(a.sum(), 1)
            if max(missing, extra) <= .20:
                hidden[i] = False
        hidden = hidden.reshape(grid.rows, grid.cols)
        if frame is not None and self.color_reference is not None:
            cells, bright = self._chroma(grid, frame)
            delta = np.max(np.abs(cells - self.color_reference[:,:,None,None,:]), axis=-1)
            colored = ((delta > .055) & bright).mean(axis=(2,3)) >= .25
            hidden |= colored
        return hidden

    def apply(self, layer, grid, frame=None):
        if layer.shape != (*grid.warped.shape[:2], 4):
            raise ValueError('Overlay and grid dimensions differ')
        hidden = self.hidden_cells(grid, frame)
        out = layer.copy()
        s = grid.cell_size
        guard = max(1, round(.20*s))
        h, w = out.shape[:2]
        for r, c in np.argwhere(hidden):
            out[max(0, round(r*s)-guard):min(h, round((r+1)*s)+guard),
                max(0, round(c*s)-guard):min(w, round((c+1)*s)+guard), 3] = 0
        return out, hidden