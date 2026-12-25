from __future__ import annotations
from enum import Enum
from dataclasses import dataclass
from typing import Optional
import cv2
import numpy as np
from collections import Counter, deque
from typing import Optional, Sequence
from dataclasses import replace
import time
from .grid import GridDetector, build_cells

class TrackingState(str, Enum):
    SEARCH = "SEARCH"
    LOCK = "LOCK"
    READ = "READ"
    TRACK = "TRACK"
    LOST = "LOST"


class StateMachine:

    def __init__(self):
        self.state = TrackingState.SEARCH
        self.transitions = []

    def reset(self):
        self.state = TrackingState.SEARCH
        self.transitions.clear()

    def update(self, event: str) -> TrackingState:
        transitions = {
            (TrackingState.SEARCH, "grid_found"): TrackingState.LOCK,
            (TrackingState.LOCK, "pose_locked"): TrackingState.READ,
            (TrackingState.READ, "read_complete"): TrackingState.TRACK,
            (TrackingState.TRACK, "paper_changed"): TrackingState.LOCK,
            (TrackingState.TRACK, "tracking_failed"): TrackingState.LOST,
            (TrackingState.LOCK, "tracking_failed"): TrackingState.LOST,
            (TrackingState.READ, "tracking_failed"): TrackingState.LOST,
            (TrackingState.LOST, "retry_search"): TrackingState.SEARCH,
        }

        valid_events = {
            "grid_found",
            "pose_locked",
            "read_complete",
            "tracking_failed",
            "paper_changed",
            "retry_search",
        }
        if event not in valid_events:
            raise ValueError(f"Unknown state-machine event: {event!r}")

        next_state = transitions.get((self.state, event))
        if next_state is not None:
            previous = self.state
            self.state = next_state
            self.transitions.append((previous.value, event, next_state.value))

        return self.state

    @property
    def label(self) -> str:
        return self.state.value

@dataclass
class TrackingResult:
    success: bool
    corners: Optional[np.ndarray] = None
    homography: Optional[np.ndarray] = None
    tracked_points: int = 0
    inliers: int = 0
    reprojection_error: float = float("inf")
    reason: str = ""


class OpticalFlowTracker:

    def __init__(
        self,
        max_corners: int = 160,
        quality_level: float = 0.01,
        min_distance: float = 7.0,
        block_size: int = 7,
        min_points: int = 12,
        min_inliers: int = 8,
        ransac_threshold: float = 3.0,
        max_reprojection_error: float = 1.0,
    ):
        self.max_corners = int(max_corners)
        self.quality_level = float(quality_level)
        self.min_distance = float(min_distance)
        self.block_size = int(block_size)
        self.min_points = int(min_points)
        self.min_inliers = int(min_inliers)
        self.ransac_threshold = float(ransac_threshold)
        self.max_reprojection_error = float(max_reprojection_error)

        self._previous_gray: Optional[np.ndarray] = None
        self._previous_points: Optional[np.ndarray] = None
        self._reference_corners: Optional[np.ndarray] = None
        self._active = False

        self.lk_params = dict(
            winSize=(21, 21),
            maxLevel=3,
            criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 30, 0.01),
        )

    @staticmethod
    def _gray(frame: np.ndarray) -> np.ndarray:
        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty image")
        if frame.ndim == 2:
            return frame.copy()
        return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    def initialize(self, frame: np.ndarray, corners: np.ndarray) -> bool:
        gray = self._gray(frame)
        quad = np.asarray(corners, dtype=np.float32).reshape(4, 2)

        mask = np.zeros(gray.shape, dtype=np.uint8)
        polygon = np.round(quad).astype(np.int32)
        cv2.fillConvexPoly(mask, polygon, 255)

        points = cv2.goodFeaturesToTrack(
            gray,
            maxCorners=self.max_corners,
            qualityLevel=self.quality_level,
            minDistance=self.min_distance,
            mask=mask,
            blockSize=self.block_size,
            useHarrisDetector=False,
        )

        if points is None or len(points) < self.min_points:
            self.reset()
            return False

        self._previous_gray = gray
        self._previous_points = points.astype(np.float32)
        self._reference_corners = quad.copy()
        self._active = True
        return True

    def update(self, frame: np.ndarray) -> TrackingResult:
        if not self._active or self._previous_gray is None or self._previous_points is None:
            return TrackingResult(False, reason="tracker is not initialized")

        gray = self._gray(frame)
        next_points, status, _ = cv2.calcOpticalFlowPyrLK(
            self._previous_gray, gray, self._previous_points, None, **self.lk_params
        )

        if next_points is None or status is None:
            self.reset()
            return TrackingResult(False, reason="Lucas-Kanade returned no points")

        good = status.reshape(-1) == 1
        old_good = self._previous_points.reshape(-1, 2)[good]
        new_good = next_points.reshape(-1, 2)[good]

        if len(old_good) < self.min_points:
            self.reset()
            return TrackingResult(
                False, tracked_points=len(old_good),
                reason="not enough tracked points",
            )

        H, inlier_mask = cv2.findHomography(
            old_good, new_good, cv2.RANSAC, self.ransac_threshold
        )
        if H is None or inlier_mask is None:
            self.reset()
            return TrackingResult(
                False, tracked_points=len(old_good),
                reason="RANSAC could not estimate homography",
            )

        inliers = inlier_mask.reshape(-1).astype(bool)
        inlier_count = int(inliers.sum())
        if inlier_count < self.min_inliers:
            self.reset()
            return TrackingResult(
                False, tracked_points=len(old_good), inliers=inlier_count,
                reason="not enough RANSAC inliers",
            )

        projected = cv2.perspectiveTransform(
            old_good[inliers].reshape(-1, 1, 2), H
        ).reshape(-1, 2)
        errors = np.linalg.norm(projected - new_good[inliers], axis=1)
        reprojection_error = float(np.median(errors)) if len(errors) else float("inf")

        if not np.isfinite(reprojection_error) or reprojection_error > self.max_reprojection_error:
            self.reset()
            return TrackingResult(
                False, homography=H, tracked_points=len(old_good),
                inliers=inlier_count, reprojection_error=reprojection_error,
                reason="reprojection error too high",
            )

        corners = cv2.perspectiveTransform(
            self._reference_corners.reshape(-1, 1, 2), H
        ).reshape(4, 2)

        if not np.isfinite(corners).all():
            self.reset()
            return TrackingResult(False, reason="invalid projected corners")

        self._previous_gray = gray
        self._previous_points = new_good[inliers].reshape(-1, 1, 2).astype(np.float32)
        self._reference_corners = corners.astype(np.float32)

        return TrackingResult(
            True,
            corners=corners.astype(np.float32),
            homography=H,
            tracked_points=len(old_good),
            inliers=inlier_count,
            reprojection_error=reprojection_error,
            reason="tracking",
        )

    def reset(self) -> None:
        self._previous_gray = None
        self._previous_points = None
        self._reference_corners = None
        self._active = False

@dataclass
class StabilityResult:
    ready: bool
    letters: Optional[list[list[str]]]
    changed: bool
    blur_score: float
    motion_px: float
    reason: str = ""
    candidates: Optional[list[list[tuple[str, float]]]] = None


class TemporalStability:
    def __init__(
        self,
        history_size: int = 5,
        min_votes: int = 3,
        blur_threshold: float = 45.0,
        motion_threshold_px: float = 2.5,
    ):
        if history_size < 1:
            raise ValueError("history_size must be at least 1")
        if not 1 <= min_votes <= history_size:
            raise ValueError("min_votes must be between 1 and history_size")
        self.history_size = int(history_size)
        self.min_votes = int(min_votes)
        self.blur_threshold = float(blur_threshold)
        self.motion_threshold_px = float(motion_threshold_px)
        self._history: deque[list[list[tuple[str, float]]]] = deque(maxlen=self.history_size)
        self._last_corners: Optional[np.ndarray] = None
        self._accepted_matrix: Optional[list[list[str]]] = None

    @staticmethod
    def blur_score(frame: np.ndarray) -> float:
        if frame is None or frame.size == 0:
            raise ValueError("frame must be a non-empty image")
        gray = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return float(cv2.Laplacian(gray, cv2.CV_64F).var())

    @staticmethod
    def _normalize_candidates(
        candidates: Sequence[Sequence[object]],
    ) -> list[list[tuple[str, float]]]:
        normalized = []
        for cell in candidates:
            cell_values = []
            for item in cell:
                if isinstance(item, str):
                    letter, confidence = item, 1.0
                else:
                    letter, confidence = item
                letter = str(letter).strip().upper()
                if len(letter) != 1:
                    continue
                cell_values.append((letter, float(confidence)))
            normalized.append(cell_values)
        return normalized

    def _motion(self, corners: Optional[np.ndarray]) -> float:
        if corners is None:
            return 0.0
        current = np.asarray(corners, dtype=np.float32).reshape(-1, 2)
        if self._last_corners is None or self._last_corners.shape != current.shape:
            self._last_corners = current.copy()
            return 0.0
        motion = float(np.mean(np.linalg.norm(current - self._last_corners, axis=1)))
        self._last_corners = current.copy()
        return motion

    def update(
        self,
        frame: np.ndarray,
        cell_candidates: Sequence[Sequence[object]],
        rows: int,
        cols: int,
        corners: Optional[np.ndarray] = None,
    ) -> StabilityResult:
        blur = self.blur_score(frame)
        motion = self._motion(corners)

        if blur < self.blur_threshold:
            self._history.clear()
            return StabilityResult(False, self._accepted_matrix, False, blur, motion, "motion blur / low sharpness")
        if corners is not None and motion > self.motion_threshold_px:
            self._history.clear()
            return StabilityResult(False, self._accepted_matrix, False, blur, motion, "paper is still moving")

        normalized = self._normalize_candidates(cell_candidates)
        expected = int(rows) * int(cols)
        if rows <= 0 or cols <= 0 or len(normalized) != expected:
            raise ValueError(f"expected {expected} cell candidate lists, got {len(normalized)}")

        self._history.append(normalized)
        if len(self._history) < self.min_votes:
            return StabilityResult(False, self._accepted_matrix, False, blur, motion, "collecting temporal votes")

        matrix: list[list[str]] = []
        aggregated = []
        for cell_index in range(expected):
            votes: Counter[str] = Counter()
            confidence_sum: dict[str, float] = {}
            for frame_candidates in self._history:
                if not frame_candidates[cell_index]:
                    continue
                letter, confidence = frame_candidates[cell_index][0]
                votes[letter] += 1
                confidence_sum[letter] = confidence_sum.get(letter, 0.0) + confidence

            if not votes:
                return StabilityResult(False, self._accepted_matrix, False, blur, motion, "insufficient cell observations")

            best_letter, best_count = max(
                votes.items(),
                key=lambda pair: (pair[1], confidence_sum.get(pair[0], 0.0)),
            )
            if best_count < self.min_votes:
                return StabilityResult(False, self._accepted_matrix, False, blur, motion, "letters have not stabilized")
            matrix.append([best_letter])
            totals = Counter()
            for observations in self._history:
                for letter, score in dict(observations[cell_index]).items():
                    totals[letter] += score
            n = len(self._history)
            primary = totals[best_letter] / n
            alternatives = sorted(((letter, min(primary, score / n))
                                   for letter, score in totals.items()
                                   if letter != best_letter),
                                  key=lambda pair: (-pair[1], pair[0]))[:2]
            aggregated.append([(best_letter, primary), *alternatives])

        letters = [matrix[r * cols:(r + 1) * cols] for r in range(rows)]
        letters = [[cell[0] for cell in row] for row in letters]
        changed = letters != self._accepted_matrix
        self._accepted_matrix = letters
        return StabilityResult(True, letters, changed, blur, motion, "stable", aggregated)

    def reset(self) -> None:
        self._history.clear()
        self._last_corners = None
        self._accepted_matrix = None

@dataclass(frozen=True)
class ChangeResult:
    changed: bool
    changed_fraction: float
    comparable_fraction: float
    consecutive: int


class PaperChangeDetector:
    def __init__(self, change_fraction=0.35, cell_threshold=0.22,
                 confirmations=3, min_comparable=0.70):
        self.change_fraction = change_fraction
        self.cell_threshold = cell_threshold
        self.confirmations = confirmations
        self.min_comparable = min_comparable
        self.reset()

    def reset(self):
        self.reference = None
        self.consecutive = 0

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
                lo, hi = np.percentile(cell, [5, 95])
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

    def accept(self, warped, rows, cols, cell_size=None):
        self.reference = self._features(warped, rows, cols, cell_size)
        self.shape = (rows, cols)
        self.consecutive = 0

    def update(self, warped, rows, cols, cell_size=None, *, stable=True):
        if self.reference is None:
            raise RuntimeError('Accept a reference grid first')
        if not stable:
            self.consecutive = 0
            return ChangeResult(False, 0., 0., 0)
        if (rows, cols) != self.shape:
            fraction, comparable = 1., 1.
        else:
            masks, valid = self._features(warped, rows, cols, cell_size)
            ref, ref_valid = self.reference
            good = valid & ref_valid
            comparable = float(good.mean())
            union = (masks | ref).sum(axis=(1, 2))
            diff = (masks ^ ref).sum(axis=(1, 2)) / np.maximum(union, 1)
            fraction = float((good & (diff >= self.cell_threshold)).mean())
        suspicious = comparable >= self.min_comparable and fraction >= self.change_fraction
        self.consecutive = self.consecutive + 1 if suspicious else 0
        return ChangeResult(self.consecutive >= self.confirmations, fraction, comparable, self.consecutive)

class TrackingManager:
    def __init__(self, detector=None, lock_frames=3):
        self.detector = detector or GridDetector()
        self.machine = StateMachine()
        self.tracker = OpticalFlowTracker()
        self.stability = TemporalStability()
        self.paper_change = PaperChangeDetector()
        self.change_interval = 0.5
        self.lock_frames = max(1, int(lock_frames))
        self.reset()

    @property
    def state(self):
        return self.machine.state

    @property
    def detection_ratio(self):
        return self.detection_count / max(1, self.frame_count)

    def reset(self):
        self.machine.reset()
        self.paper_change.reset()
        self.change_checks = self.replacements = self.suspicions = self.false_alarms = 0
        self._accepted_letters = None
        self._pending_change = False
        self.last_change_result = None
        self._last_check = 0.0
        self._change_anchor = None
        self.tracker.reset()
        self.stability.reset()
        self.grid = None
        self.frame_count = self.detection_count = 0
        self._stable = 0
        self.reprojection_error = None

    def _lose(self):
        self.paper_change.reset()
        self._change_anchor = None
        self.last_change_result = None
        self.machine.update('tracking_failed')
        self.grid = None
        self.tracker.reset()
        self.stability.reset()
        self._stable = 0
        self.reprojection_error = None

    def update(self, pre):
        self.frame_count += 1
        if self.state == TrackingState.LOST:
            self.machine.update('retry_search')
        if self.state == TrackingState.SEARCH:
            self.detection_count += 1
            grid = self.detector.detect(pre)
            if grid is not None and self.tracker.initialize(pre.frame, grid.grid_corners):
                self.grid = grid
                self.machine.update('grid_found')
            return self.grid
        result = self.tracker.update(pre.frame)
        if not result.success:
            self._lose()
            return None
        old = self.grid
        corners = result.corners
        if not cv2.isContourConvex(corners.astype(np.float32)) or abs(cv2.contourArea(corners)) < 100:
            self._lose()
            return None
        motion = float(np.linalg.norm(corners - old.grid_corners, axis=1).mean())
        H_inv = result.homography @ old.H_inv
        H = np.linalg.inv(H_inv)
        h, w = old.warped.shape[:2]
        warped = cv2.warpPerspective(pre.gray, H, (w, h))
        outer = cv2.perspectiveTransform(old.frame_corners.astype(np.float32).reshape(-1,1,2), result.homography).reshape(4,2)
        self.grid = replace(old, grid_corners=corners, frame_corners=outer, H=H, H_inv=H_inv, warped=warped, cells=build_cells(old.rows, old.cols, old.cell_size, H_inv))
        self.reprojection_error = result.reprojection_error
        if self.state == TrackingState.LOCK:
            sharp = self.stability.blur_score(warped) >= self.stability.blur_threshold
            self._stable = self._stable + 1 if sharp and motion <= self.stability.motion_threshold_px else 0
            if self._stable >= self.lock_frames:
                self.machine.update('pose_locked')
        elif self.state == TrackingState.TRACK:
            self._check_paper(motion, time.monotonic())
        return self.grid

    def _check_paper(self, motion, now):
        g = self.grid
        if self.paper_change.reference is None:
            return
        threshold = self.stability.motion_threshold_px
        drift = (float(np.linalg.norm(g.grid_corners - self._change_anchor, axis=1).mean())
                 if self._change_anchor is not None else 0.0)
        if motion > threshold or drift > threshold or self.stability.blur_score(g.warped) < self.stability.blur_threshold:
            self.paper_change.consecutive = 0
            self._change_anchor = None
            self._last_check = now
            self.last_change_result = None
            return
        if self._change_anchor is None:
            self._change_anchor = g.grid_corners.copy()
        if now - self._last_check < self.change_interval:
            return
        self._last_check = now
        self.change_checks += 1
        self.last_change_result = self.paper_change.update(g.warped, g.rows, g.cols, g.cell_size)
        if self.last_change_result.changed:
            self.suspicions += 1
            self._pending_change = True
            self.stability.reset()
            self.paper_change.reset()
            self._change_anchor = None
            self._stable = 0
            self.machine.update('paper_changed')

    def vote(self, candidates):
        if self.state != TrackingState.READ or self.grid is None:
            return None
        g = self.grid
        result = self.stability.update(g.warped, candidates, g.rows, g.cols, g.grid_corners)
        if result.ready:
            letters = tuple(tuple(row) for row in result.letters)
            if self._pending_change:
                if letters != self._accepted_letters:
                    self.replacements += 1
                else:
                    self.false_alarms += 1
                self._pending_change = False
            self._accepted_letters = letters
            self.paper_change.accept(g.warped, g.rows, g.cols, g.cell_size)
            self._last_check = time.monotonic()
            self._change_anchor = g.grid_corners.copy()
            self.last_change_result = None
            self.machine.update('read_complete')
        return result
