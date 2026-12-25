from __future__ import annotations

import csv
import json
import time
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np

from .preprocessing import (
    DENOISE_METHODS,
    THRESHOLD_METHODS,
    PreprocessConfig,
    Preprocessor,
    PreprocessResult,
    sharpness,
)
from .grid import GridDetector, GridResult, draw_grid_overlay, draw_warped_with_lines
from .timing import FPSCounter, StageTimer
from .video_source import VideoSource
from .word_search import SolveResult, WordSearchSolver

WINDOW = "AR Word Search"
DISPLAY_MAX = (1280, 720)   
FONT = cv2.FONT_HERSHEY_SIMPLEX

GREEN = (80, 220, 80)
RED = (60, 60, 230)
WHITE = (255, 255, 255)
YELLOW = (0, 220, 255)

HELP_LINES = [
    "q/Esc quit   space pause   s snapshot",
    "d debug   f filter   t threshold   c CLAHE",
    "m mirror   n/b next/prev image   h help",
]


def _cycle(options, current):
    return options[(options.index(current) + 1) % len(options)]


def draw_text_block(img, lines, origin=(10, 10), scale=0.55, color=WHITE, alpha=0.55):
    if not lines:
        return
    pad, line_h = 8, int(26 * scale / 0.55)
    items = [(l, color) if isinstance(l, str) else l for l in lines]
    width = max(cv2.getTextSize(t, FONT, scale, 1)[0][0] for t, _ in items)
    x0, y0 = origin
    x1, y1 = x0 + width + 2 * pad, y0 + line_h * len(items) + pad
    h, w = img.shape[:2]
    x1, y1 = min(x1, w), min(y1, h)
    roi = img[y0:y1, x0:x1]
    roi[:] = (roi * (1 - alpha)).astype(np.uint8)
    for i, (text, col) in enumerate(items):
        y = y0 + pad + line_h * (i + 1) - 8
        cv2.putText(img, text, (x0 + pad, y), FONT, scale, col, 1, cv2.LINE_AA)


class App:
    def __init__(
        self,
        source: VideoSource,
        config: Optional[PreprocessConfig] = None,
        words: Optional[List[str]] = None,
        mirror: bool = False,
        debug: bool = False,
        snapshot_dir: str | Path = "data/snapshots",
        results_dir: str | Path = "results",
        headless: bool = False,
        max_frames: int = 0,
    ):
        self.source = source
        self.pre = Preprocessor(config)
        self.words = words or []
        self.mirror = mirror
        self.debug = debug
        self.snapshot_dir = Path(snapshot_dir)
        self.results_dir = Path(results_dir)
        self.headless = headless
        self.max_frames = max_frames

        self.fps = FPSCounter()
        self.timer = StageTimer()
        self.paused = False
        self.show_help = True
        self.running = True
        self.processed = 0

        self._frame: Optional[np.ndarray] = None  
        self._raw: Optional[np.ndarray] = None     
        self._advance = True                       
        self._go_back = False
        self._result: Optional[PreprocessResult] = None
        self.detector = GridDetector()
        self.grid: Optional[GridResult] = None
        self.grid_found = 0
        self.solver = WordSearchSolver()
        self.solution: Optional[SolveResult] = None
        self._solved_key = None
        self._display: Optional[np.ndarray] = None

    def run(self) -> dict:
        if not self.headless:
            cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL | cv2.WINDOW_KEEPRATIO)
            self._window_size = None
        try:
            while self.running:
                if not self.paused:
                    if not self._step():
                        break
                if not self.headless:
                    with self.timer.stage("display"):
                        size = self._display.shape[1::-1]
                        if size != self._window_size:   
                            cv2.resizeWindow(WINDOW, *size)
                            self._window_size = size
                        cv2.imshow(WINDOW, self._display)
                        key = cv2.waitKey(1) & 0xFF
                    self._handle_key(key)
                    if cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) < 1:
                        break  
                if self.max_frames and self.processed >= self.max_frames:
                    break
        finally:
            self.source.release()
            if not self.headless:
                cv2.destroyAllWindows()
        return self.save_report()

    def _step(self) -> bool:
        with self.timer.stage("capture"):
            if self.source.is_static and self._raw is not None and not (self._advance or self._go_back):
                frame = self._raw  
            else:
                ok, frame = self.source.previous() if self._go_back else self.source.read()
                self._advance = self._go_back = False
                if not ok:
                    return False
                self._raw = frame
            if self.mirror:
                frame = cv2.flip(frame, 1)
            self._frame = frame

        with self.timer.stage("preprocess"):
            self._result = self.pre.process(frame)

        with self.timer.stage("detect"):
            self.grid = self.detector.detect(self._result, previous=self.grid)
        if self.grid is not None:
            self.grid_found += 1
            c = self.pre.config
            cache_key = (id(self._raw), c.denoise, c.threshold, c.use_clahe)
            if not (self.source.is_static and self.solution is not None and self._solved_key == cache_key):
                with self.timer.stage("read_search"):
                    self.solution = self.solver.solve(self.grid, self.words)
                    self._solved_key = cache_key
        else:
            self.solution = None
            self._solved_key = None

        with self.timer.stage("draw"):
            self._display = self._draw(frame, self._result)

        self.fps.tick()
        self.processed += 1
        return True

    def _draw(self, frame: np.ndarray, res: PreprocessResult) -> np.ndarray:
        fh, fw = frame.shape[:2]
        k = min(1.0, DISPLAY_MAX[0] / fw, DISPLAY_MAX[1] / fh)
        if k < 1:
            small = cv2.resize(frame, (round(fw * k), round(fh * k)), interpolation=cv2.INTER_AREA)
            out = np.full((DISPLAY_MAX[1], DISPLAY_MAX[0], 3), 40, np.uint8)
            out[:small.shape[0], :small.shape[1]] = small
        else:
            out = frame.copy()
        h, w = out.shape[:2]
        c = self.pre.config

        fps = self.fps.fps
        fps_color = GREEN if fps >= 15 else RED
        lines = [
            (f"FPS {fps:5.1f}   median {self.fps.median_fps:5.1f}", fps_color),
            f"Source: {self.source.kind}  {self.source.current_name}  {fw}x{fh}",
            f"Detect copy: {res.small_gray.shape[1]}x{res.small_gray.shape[0]}  (scale {res.scale:.2f})",
            f"Filter: {c.denoise}   Threshold: {c.threshold}   CLAHE: {'on' if c.use_clahe else 'off'}",
        ]
        if self.grid is not None:
            g = self.grid
            lines.append((f"Grid: {g.rows}x{g.cols}   score {g.score:.2f}", GREEN))
            if self.solution is not None:
                sol = self.solution
                lines.append((f"Read: rot {sol.rotation_deg}deg   conf {sol.mean_confidence:.2f}", GREEN))
        else:
            lines.append((f"No grid: {self.detector.info.reason}", RED))
        if self.words:
            if self.solution is not None and self.solution.word_results:
                sol = self.solution
                found_cnt = len(sol.found_words)
                tot_cnt = len(sol.word_results)
                unc_cnt = len(sol.uncertain_words)
                msg = f"Words: {found_cnt}/{tot_cnt}" + (f" ({unc_cnt} uncertain)" if unc_cnt else "")
                lines.append((msg, GREEN if found_cnt else YELLOW))
                if sol.exact_words:
                    lines.append(("  Found: " + ", ".join(sol.exact_words), GREEN))
                if sol.uncertain_words:
                    lines.append(("  Uncertain: " + ", ".join(w + "?" for w in sol.uncertain_words), YELLOW))
                if sol.not_found_words:
                    lines.append(("  Missing: " + ", ".join(sol.not_found_words), RED))
            else:
                lines.append(f"Words loaded: {len(self.words)}")
        for name, ms in self.timer.items():
            lines.append(f"  {name:<11}{ms:6.1f} ms")
        if self.paused:
            lines.append(("PAUSED", YELLOW))
        draw_text_block(out, lines, (10, 10))

        if self.show_help:
            draw_text_block(out, HELP_LINES, (10, h - 100), scale=0.5)

        if self.grid is not None:
            draw_grid_overlay(out, self.grid, show_cells=self.debug, scale=k)
        if self.debug:
            self._draw_debug(out, res)
        return out

    def _draw_debug(self, out: np.ndarray, res: PreprocessResult) -> None:
        h, w = out.shape[:2]
        panel_w = min(w // 3, 420)
        sb = res.small_binary
        pip_w = panel_w
        pip_h = int(sb.shape[0] * pip_w / sb.shape[1])
        max_h = int(0.42 * h) if self.grid is not None else h - 20   
        if pip_h > max_h:
            pip_h = max_h
            pip_w = int(sb.shape[1] * pip_h / sb.shape[0])
        pip = cv2.resize(sb, (pip_w, pip_h), interpolation=cv2.INTER_NEAREST)
        pip = cv2.cvtColor(pip, cv2.COLOR_GRAY2BGR)
        x0, y0 = w - pip_w - 10, 10
        out[y0 : y0 + pip_h, x0 : x0 + pip_w] = pip
        cv2.rectangle(out, (x0 - 1, y0 - 1), (x0 + pip_w, y0 + pip_h), YELLOW, 2)
        cv2.putText(out, "binary (ink=white)", (x0 + 5, y0 + pip_h - 8), FONT, 0.5, YELLOW, 1, cv2.LINE_AA)

        if self.grid is not None:
            g = self.grid
            y1 = y0 + pip_h + 28                    
            gw = panel_w
            gh = int(g.warped.shape[0] * gw / g.warped.shape[1])
            if y1 + gh > h - 10:                    
                gh = h - 10 - y1
                gw = int(g.warped.shape[1] * gh / g.warped.shape[0])
            if gh > 20 and gw > 20:
                wg = draw_warped_with_lines(g, width=gw)[:gh]
                if self.solution is not None:
                    sol = self.solution
                    rot_map = {
                        90: cv2.ROTATE_90_CLOCKWISE,
                        180: cv2.ROTATE_180,
                        270: cv2.ROTATE_90_COUNTERCLOCKWISE,
                    }
                    if sol.rotation_deg in rot_map:
                        wg = cv2.rotate(wg, rot_map[sol.rotation_deg])
                    wh, ww = wg.shape[:2]
                    cw_px = ww / float(max(sol.cols, 1))
                    ch_px = wh / float(max(sol.rows, 1))
                    found_cells = {
                        cell_rc
                        for wr in sol.word_results.values()
                        if wr.found
                        for cell_rc in wr.cells
                    }
                    for r in range(sol.rows):
                        for c in range(sol.cols):
                            rd = sol.readings[r][c]
                            if (r, c) in found_cells:
                                x_a, y_a = int(c * cw_px) + 1, int(r * ch_px) + 1
                                x_b, y_b = int((c + 1) * cw_px) - 1, int((r + 1) * ch_px) - 1
                                cv2.rectangle(wg, (x_a, y_a), (x_b, y_b), (0, 200, 0), 1)
                            col = GREEN if rd.confidence >= 0.80 else YELLOW
                            tx = int((c + 0.12) * cw_px)
                            ty = int((r + 0.42) * ch_px)
                            cv2.putText(wg, rd.letter, (tx, ty), FONT, 0.38, col, 1, cv2.LINE_AA)
                gh, gw = wg.shape[:2]
                xg = w - gw - 10
                if y1 + gh <= h:
                    out[y1:y1 + gh, xg:xg + gw] = wg
                    cv2.rectangle(out, (xg - 1, y1 - 1), (xg + gw, y1 + gh), GREEN, 2)
                    label = f"warped {g.rows}x{g.cols}"
                    if self.solution is not None:
                        label = f"read {self.solution.rows}x{self.solution.cols} (rot {self.solution.rotation_deg}deg)"
                    draw_text_block(out, [(label, GREEN)], (xg - 1, y1 - 27), scale=0.5)

    def _handle_key(self, key: int) -> None:
        if key == 255:
            return
        c = self.pre.config
        k = chr(key).lower() if key < 128 else ""
        if key == 27 or k == "q":
            self.running = False
        elif k in (" ", "p"):
            self.paused = not self.paused
            self.fps.reset_clock()
            if self.paused and self._frame is not None:
                self._display = self._draw(self._frame, self._result)
        elif k == "s":
            self.save_snapshot()
        elif k == "d":
            self.debug = not self.debug
        elif k == "f":
            c.denoise = _cycle(DENOISE_METHODS, c.denoise)
        elif k == "t":
            c.threshold = _cycle(THRESHOLD_METHODS, c.threshold)
        elif k == "c":
            c.use_clahe = not c.use_clahe
        elif k == "m":
            self.mirror = not self.mirror
        elif k == "h":
            self.show_help = not self.show_help
        elif k == "n":
            self._advance = True
        elif k == "b":
            self._go_back = True
        if self.paused and self._frame is not None and k in "dfthc":
            self._result = self.pre.process(self._frame)
            self.grid = self.detector.detect(self._result)
            self.solution = self.solver.solve(self.grid, self.words) if self.grid is not None else None
            self._display = self._draw(self._frame, self._result)

    def save_snapshot(self) -> Optional[Path]:
        if self._frame is None:
            return None
        self.snapshot_dir.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")[:-3]
        path = self.snapshot_dir / f"snap_{stamp}.png"
        ok, buf = cv2.imencode(".png", self._frame)
        if ok:
            buf.tofile(str(path))  

        gray = self._result.gray if self._result is not None else cv2.cvtColor(self._frame, cv2.COLOR_BGR2GRAY)
        index = self.snapshot_dir / "snapshots.csv"
        new = not index.exists()
        with index.open("a", newline="", encoding="utf-8") as f:
            wr = csv.writer(f)
            if new:
                wr.writerow(["file", "time", "width", "height", "brightness", "contrast",
                             "sharpness", "rotation", "distance", "lighting", "note"])
            h, w = self._frame.shape[:2]
            wr.writerow([path.name, datetime.now().isoformat(timespec="seconds"), w, h,
                         round(float(gray.mean()), 1), round(float(gray.std()), 1),
                         round(sharpness(gray), 1), "", "", "", ""])
        print(f"[snapshot] saved {path}")
        if self._display is not None:
            cv2.putText(self._display, "SNAPSHOT SAVED", (self._display.shape[1] // 2 - 120, 60),
                        FONT, 1.0, GREEN, 2, cv2.LINE_AA)
        return path

    def save_report(self) -> dict:
        report = {
            "time": datetime.now().isoformat(timespec="seconds"),
            "source": str(self.source.source),
            "source_kind": self.source.kind,
            "frames": self.processed,
            "frame_size": None if self._frame is None else list(self._frame.shape[1::-1]),
            "median_fps": round(self.fps.median_fps, 2),
            "meets_15_fps": self.fps.median_fps >= 15,
            "grid_found_frames": self.grid_found,
            "grid_found_ratio": round(self.grid_found / max(self.processed, 1), 3),
            "stages": self.timer.summary(),
            "config": asdict(self.pre.config),
        }
        if self.processed >= 2:
            self.results_dir.mkdir(parents=True, exist_ok=True)
            path = self.results_dir / f"fps_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
            path.write_text(json.dumps(report, indent=2), encoding="utf-8")
            print(f"[report] {path}")
        print(f"[report] frames={self.processed}  median FPS={report['median_fps']}  "
              f"(>=15: {report['meets_15_fps']})")
        return report
