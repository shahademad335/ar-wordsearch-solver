import argparse
from pathlib import Path
import time
import json
from datetime import datetime
from .video_source import VideoSource
from .timing import StageTimer
import cv2
import numpy as np
from .preprocessing import Preprocessor, PreprocessConfig, DENOISE_METHODS, THRESHOLD_METHODS
from .tracking_manager import TrackingManager
from .letter_reader import LetterReader
from .tracking_manager import TrackingState
from .cached_word_search import CachedWordSearch
from .words import load_words
from .word_search import WordSearchSolver, rotated_to_orig
from .ar_renderer import AROverlay, PoseSmoother, OcclusionMask, project_overlay
from .ar_display import render_display


class ARApp:
    def __init__(self, words, config=None):
        self.words = tuple(words)
        self.pre = Preprocessor(config)
        self.reader = LetterReader()
        self.orientation_solver = WordSearchSolver(reader=self.reader)
        self.manager = TrackingManager()
        self.solver = CachedWordSearch(self.words)
        self.overlay = AROverlay()
        self.smoother = PoseSmoother()
        self.occlusion = OcclusionMask()
        self.reset()

    def reset(self):
        self.timer = StageTimer()
        self.manager.reset()
        self.solver.reset()
        self.overlay.reset()
        self.smoother.reset()
        self.occlusion.reset()
        self.previous = self.anchor = self.vote_corners = self.stable_since = None
        self.rotation = None
        self.last_read = -float('inf')
        self.results = None
        self.reads = 0
        self.hidden = 0
        self.corner_error = None

    def process(self, frame, now=None):
        now = time.monotonic() if now is None else now
        m = self.manager
        with self.timer.stage("preprocess"):
            pre = self.pre.process(frame)
        with self.timer.stage("detect_track"):
            grid = m.update(pre)
        self.hidden = 0
        self.corner_error = None
        if m.state != TrackingState.TRACK:
            self.results = None
            self.smoother.reset()
            self.occlusion.reset()
        if grid is None:
            self.previous = self.anchor = self.vote_corners = self.stable_since = None
            return frame.copy(), grid
        corners = grid.grid_corners.copy()
        motion = np.linalg.norm(corners-self.previous, axis=1).mean() if self.previous is not None else float('inf')
        self.previous = corners
        if m.state != TrackingState.READ:
            self.anchor = self.vote_corners = self.stable_since = None
            self.rotation = None
        else:
            threshold = m.stability.motion_threshold_px
            drift = np.linalg.norm(corners-self.anchor, axis=1).mean() if self.anchor is not None else 0
            vote_motion = np.linalg.norm(corners-self.vote_corners, axis=1).mean() if self.vote_corners is not None else 0
            if max(motion, drift, vote_motion) > threshold or m.stability.blur_score(grid.warped) < m.stability.blur_threshold:
                m.stability.reset()
                self.rotation = None
                self.anchor = self.vote_corners = self.stable_since = None
            elif self.stable_since is None:
                self.stable_since, self.anchor = now, corners.copy()
            elif now-self.stable_since >= .5 and now-self.last_read >= .25:
                self.last_read = now
                read_start = time.perf_counter()
                if self.rotation is None:
                    solved = self.orientation_solver.solve(grid, self.words)
                    self.rotation = solved.rotation_deg
                    readings = solved.readings
                else:
                    warped = np.ascontiguousarray(np.rot90(grid.warped, k=-(self.rotation // 90)))
                    rows, cols = (grid.cols, grid.rows) if self.rotation in (90, 270) else (grid.rows, grid.cols)
                    readings = self.reader.read_grid(warped, rows, cols, grid.cell_size)
                candidates = [None] * (grid.rows * grid.cols)
                for row in readings:
                    for cell in row:
                        r, c = rotated_to_orig(cell.row, cell.col, grid.rows, grid.cols, self.rotation)
                        candidates[r * grid.cols + c] = cell.candidates
                result = m.vote(candidates)
                self.vote_corners = corners.copy()
                self.reads += 1
                self.timer.add("read_vote", (time.perf_counter()-read_start)*1000)
                if result.ready:
                    with self.timer.stage("search"):
                        self.results, _ = self.solver.update(result.letters, result.candidates)
                    self.occlusion.accept(grid, frame)
        if m.state != TrackingState.TRACK or self.results is None:
            return frame.copy(), grid
        render_start = time.perf_counter()
        layer, _ = self.overlay.update(grid, self.results)
        masked, hidden = self.occlusion.apply(layer, grid, frame)
        self.hidden = int(hidden.sum())
        H = self.smoother.update(grid)
        w,h = grid.cols*grid.cell_size, grid.rows*grid.cell_size
        src = np.float32([[0,0],[w,0],[w,h],[0,h]])
        projected = cv2.perspectiveTransform(src[None], H)[0]
        self.corner_error = float(np.linalg.norm(projected-corners,axis=1).mean())
        out = project_overlay(frame, masked, H)
        self.timer.add("render_project", (time.perf_counter()-render_start)*1000)
        return out, grid


def save_snapshot(frame, directory):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / ('snap_ar_' + datetime.now().strftime('%Y%m%d_%H%M%S_%f') + '.png')
    ok, encoded = cv2.imencode('.png', frame)
    if not ok:
        raise RuntimeError('Snapshot encoding failed')
    encoded.tofile(str(path))
    return path


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', default='0')
    p.add_argument('--words', default=str(Path(__file__).resolve().parent.parent/'data/examples/words.txt'))
    p.add_argument('--mirror', action='store_true')
    p.add_argument('--debug', action='store_true')
    p.add_argument('--width', type=int, default=1280)
    p.add_argument('--height', type=int, default=720)
    p.add_argument('--detect-width', type=int, default=640)
    p.add_argument('--filter', choices=DENOISE_METHODS, default='gaussian')
    p.add_argument('--threshold', choices=THRESHOLD_METHODS, default='adaptive')
    p.add_argument('--clahe', action='store_true')
    p.add_argument('--no-loop', action='store_true')
    p.add_argument('--snapshots', default='data/snapshots')
    p.add_argument('--results', default='results')
    p.add_argument('--headless', action='store_true')
    p.add_argument('--max-frames', type=int, default=0)
    args = p.parse_args(argv)
    config = PreprocessConfig(detect_width=args.detect_width, denoise=args.filter,
                              threshold=args.threshold, use_clahe=args.clahe)
    app = ARApp(load_words(Path(args.words)), config)
    source = VideoSource(args.source, args.width, args.height, loop=not args.no_loop)
    times=[]; track_times=[]; fps=0.; last_state=None; last_log=0.; resolutions=set()
    paused=False; frame=None; out=None; grid=None; total=0
    static_count=0; clock=0.; step=1/30
    print('R reset | M mirror | D debug | SPACE pause | S snapshot | Q quit', flush=True)
    try:
        while True:
            start=time.perf_counter(); before=app.manager.state
            if not paused or frame is None:
                with app.timer.stage('capture'):
                    if not source.is_static or frame is None or static_count>=60:
                        ok,frame=source.read()
                        if not ok: break
                        static_count=0
                static_count+=1
                resolutions.add((frame.shape[1],frame.shape[0]))
                clock += step if source.is_static else (1/max(source.nominal_fps,1) if source.kind=='video' else 0)
                out,grid=app.process(frame, now=clock if source.kind in ('images','video') else None)
                total+=1
            m=app.manager
            with app.timer.stage('display') if not paused else __import__('contextlib').nullcontext():
                shown=out.copy()
                if args.debug and grid is not None:
                    cv2.polylines(shown,[np.rint(grid.grid_corners).astype(np.int32)],True,(0,255,0),2)
                shown=render_display(shown,m.state,fps,app.words,app.results,args.mirror)
                if args.debug or paused:
                    err='N/A' if app.corner_error is None else f'{app.corner_error:.2f}px'
                    lines=[f'Corner delta: {err} | Hidden: {app.hidden} | Reads: {app.reads}',
                           ' | '.join(f'{n}: {app.timer.ms(n):.1f}ms' for n in ('preprocess','detect_track','read_vote','search','render_project'))]
                    if paused: lines.insert(0,'PAUSED')
                    for i,line in enumerate(lines):
                        for color,thick in (((0,0,0),3),((255,255,255),1)):
                            cv2.putText(shown,line,(10,25+22*i),cv2.FONT_HERSHEY_SIMPLEX,.5,color,thick)
                if not args.headless:
                    h,w=shown.shape[:2]; f=min(1.0, 1280/w, 700/h)
                    if f<1.0: shown=cv2.resize(shown,(int(w*f),int(h*f)),interpolation=cv2.INTER_AREA)
                    cv2.imshow('AR Word Search - T1-T5',shown)
            key=-1 if args.headless else cv2.waitKey(20 if paused else 1)&255
            if not paused:
                fps=1/max(time.perf_counter()-start,1e-9); times.append(fps)
                if before==m.state==TrackingState.TRACK: track_times.append(fps)
                if m.state!=last_state or start-last_log>=5:
                    print(f'State={m.state.name} | Reads={app.reads} | Searches={app.solver.search_count} | Builds={app.overlay.build_count} | Hidden={app.hidden} | Detection={m.detection_ratio:.2%} | FPS={fps:.1f}',flush=True)
                    last_state=m.state; last_log=start
            if key in (27,ord('q')) or (args.max_frames and total>=args.max_frames): break
            if key==ord('m'): args.mirror=not args.mirror
            if key==ord('d'): args.debug=not args.debug
            if key==32:
                paused=not paused
                if not paused and m.state==TrackingState.READ:
                    m.stability.reset(); app.rotation=None
                    app.anchor=app.vote_corners=app.stable_since=None
            if key==ord('s'): print(f'[snapshot] {save_snapshot(frame,args.snapshots)}',flush=True)
            if key==ord('r'):
                app.reset(); times.clear(); track_times.clear(); resolutions.clear(); last_state=None; paused=False
    finally:
        source.release()
        if not args.headless: cv2.destroyAllWindows()
        report=dict(frames=len(times), median_fps=float(np.median(times)) if times else 0.,
                    track_median_fps=float(np.median(track_times)) if track_times else 0.,
                    resolutions=sorted(resolutions), detection_ratio=app.manager.detection_ratio,
                    reads=app.reads, searches=app.solver.search_count, builds=app.overlay.build_count,
                    stages=app.timer.summary(), source=str(args.source))
        print(f'FINAL | Frames={report["frames"]} | Median FPS={report["median_fps"]:.2f} | TRACK median FPS={report["track_median_fps"]:.2f} | Resolution={report["resolutions"]} | Detection={report["detection_ratio"]:.2%} | Reads={app.reads} | Searches={app.solver.search_count} | Builds={app.overlay.build_count}',flush=True)
        directory=Path(args.results); directory.mkdir(parents=True,exist_ok=True)
        path=directory/('ar_run_'+datetime.now().strftime('%Y%m%d_%H%M%S_%f')+'.json')
        path.write_text(json.dumps(report,indent=2),encoding='utf-8')
        print(f'[results] {path}',flush=True)
    return 0

if __name__=='__main__': main()
