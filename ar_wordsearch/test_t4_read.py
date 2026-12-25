from pathlib import Path
import cv2
import time
import numpy as np
from .preprocessing import Preprocessor
from .tracking_manager import TrackingManager
from .letter_reader import LetterReader
from .tracking_manager import TrackingState
from .cached_word_search import CachedWordSearch
from .words import load_words


def main():
    words_path = Path(__file__).resolve().parent.parent / "data" / "examples" / "words.txt"
    solver = CachedWordSearch(load_words(words_path))
    print(f"Words: {', '.join(solver.words)}", flush=True)
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        cap.release()
        raise RuntimeError('Cannot open camera 0')
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    pre = Preprocessor()
    manager = TrackingManager()
    reader = LetterReader()
    previous = None
    stable_since = None
    anchor = None
    vote_corners = None
    last_read = 0.0
    reads = 0
    message = "Waiting for grid"
    last = time.perf_counter()
    last_state = None
    start = time.perf_counter()
    next_log = 1.0
    blocked_motion = blocked_blur = 0
    track_start = None
    track_reads = 0
    track_searches = 0
    track_frames = track_detections = 0
    reported = False
    all_times = []
    track_times = []
    resolutions = set()
    print('Hold paper steady. Press R to reset or Q to finish.', flush=True)
    try:
        while True:
            frame_start = time.perf_counter()
            state_before = manager.state
            ok, frame = cap.read()
            if not ok:
                break
            resolution = (frame.shape[1], frame.shape[0])
            if resolution not in resolutions:
                print(f"[CAMERA] Actual resolution={resolution[0]}x{resolution[1]}", flush=True)
                resolutions.add(resolution)
            old_checks = manager.change_checks
            old_suspicions = manager.suspicions
            grid = manager.update(pre.process(frame))
            if manager.change_checks != old_checks:
                change = manager.last_change_result
                print(f"[PAPER CHECK] checks={manager.change_checks} | changed={change.changed_fraction:.1%} | comparable={change.comparable_fraction:.1%} | confirmations={change.consecutive}", flush=True)
            if manager.suspicions != old_suspicions:
                print(f"[PAPER SUSPECTED] count={manager.suspicions} | TRACK -> LOCK", flush=True)
            now = time.perf_counter()
            motion = sharp = None
            if grid is not None:
                corners = grid.grid_corners.copy()
                motion = float(np.linalg.norm(corners - previous, axis=1).mean()) if previous is not None else float('inf')
                previous = corners
                if manager.state != TrackingState.READ:
                    stable_since = anchor = vote_corners = None
                if manager.state == TrackingState.READ:
                    sharp = manager.stability.blur_score(grid.warped)
                    threshold = manager.stability.motion_threshold_px
                    drift = float(np.linalg.norm(corners-anchor, axis=1).mean()) if anchor is not None else 0.0
                    vote_motion = float(np.linalg.norm(corners-vote_corners, axis=1).mean()) if vote_corners is not None else 0.0
                    moving = motion > threshold or drift > threshold or vote_motion > threshold
                    if moving or sharp < manager.stability.blur_threshold:
                        blocked_motion += int(moving)
                        blocked_blur += int(sharp < manager.stability.blur_threshold)
                        manager.stability.reset()
                        stable_since = anchor = vote_corners = None
                        message = 'Waiting for stable sharp grid'
                    elif stable_since is None:
                        stable_since = now
                        anchor = corners.copy()
                        message = 'Starting stability timer'
                    elif now - stable_since < 0.5:
                        message = 'Waiting for 0.5s continuous stability'
                    elif now - last_read >= 0.25:
                        last_read = now
                        readings = reader.read_grid(grid.warped, grid.rows, grid.cols, grid.cell_size)
                        old_replacements = manager.replacements
                        old_false_alarms = manager.false_alarms
                        result = manager.vote([cell.candidates for row in readings for cell in row])
                        vote_corners = corners.copy()
                        reads += 1
                        print(f"[{now-start:.2f}s] READ CALL #{reads} | stable={now-stable_since:.2f}s | motion={motion:.2f}px | drift={drift:.2f}px | vote_motion={vote_motion:.2f}px | sharpness={sharp:.1f}", flush=True)
                        message = result.reason
                        if result.ready:
                            if manager.replacements != old_replacements:
                                print('[PAPER REPLACED] confirmed by stable letters', flush=True)
                            if manager.false_alarms != old_false_alarms:
                                print('[SAME PAPER] stable letters unchanged', flush=True)
                            print('Stable letters:', flush=True)
                            for row in result.letters:
                                print(' '.join(row), flush=True)
                            results, executed = solver.update(result.letters)
                            print(f'[WORD SEARCH] executed={executed} | Searches={solver.search_count} | Cache hits={solver.cache_hits}', flush=True)
                            for word, match in results.items():
                                print(f'  {word}: {"FOUND" if match.found else "NOT FOUND"} | cells={match.grid_cells}', flush=True)
            else:
                previous = None
                stable_since = anchor = vote_corners = None
                message = 'Waiting for grid'
            if manager.state == TrackingState.TRACK:
                message = 'Stable letters accepted'
            out = frame.copy()
            if grid is not None:
                cv2.polylines(out, [np.rint(grid.grid_corners).astype(np.int32)], True, (0,255,0), 3)
            now = time.perf_counter()
            fps = 1 / max(now-last, 1e-6)
            last = now
            lines = [f'State: {manager.state.name}', f'Detection: {100*manager.detection_ratio:.1f}%  FPS: {fps:.1f}', f'Reads: {reads} | {message}', 'R reset / Q quit']
            for i, line in enumerate(lines):
                cv2.putText(out, line, (10,30+i*30), cv2.FONT_HERSHEY_SIMPLEX, .65, (0,0,0), 4)
                cv2.putText(out, line, (10,30+i*30), cv2.FONT_HERSHEY_SIMPLEX, .65, (255,255,255), 1)
            if manager.state != last_state:
                print(f'[{now-start:.2f}s] State: {manager.state.name} | Reads={reads} | Detection={100*manager.detection_ratio:.2f}%', flush=True)
                last_state = manager.state
                if manager.state == TrackingState.TRACK:
                    track_times.clear()
                    track_start = now
                    track_reads = reads
                    track_searches = solver.search_count
                    track_frames = manager.frame_count
                    track_detections = manager.detection_count
                    reported = False
                else:
                    track_start = None
            elapsed = now - start
            if elapsed >= next_log:
                m = 'N/A' if motion is None or not np.isfinite(motion) else f'{motion:.2f}'
                b = 'N/A' if sharp is None else f'{sharp:.1f}'
                print(f'[{elapsed:.2f}s] {manager.state.name} | Reads={reads} | Detection={100*manager.detection_ratio:.2f}% | FPS={fps:.1f} | Motion(px)={m} | Sharpness={b} | READ blocked motion={blocked_motion}, blur={blocked_blur} | {message}', flush=True)
                next_log = int(elapsed) + 1
            cv2.imshow('T4 camera test', out)
            key = cv2.waitKey(1) & 255
            frame_duration = time.perf_counter() - frame_start
            all_times.append(frame_duration)
            if state_before == TrackingState.TRACK and manager.state == TrackingState.TRACK and not reported:
                track_times.append(frame_duration)
            if track_start is not None and not reported and now-track_start >= 30:
                ratio = 100*(manager.detection_count-track_detections)/max(1,manager.frame_count-track_frames)
                print(f'[TRACK 30s SUMMARY] Reads before={track_reads}, after={reads}, extra={reads-track_reads} | Searches before={track_searches}, after={solver.search_count}, extra={solver.search_count-track_searches} | Detection during TRACK={ratio:.2f}% | Cumulative detection={100*manager.detection_ratio:.2f}%', flush=True)
                median_fps = float(np.median(1 / np.maximum(track_times, 1e-9))) if track_times else 0.0
                print(f'[PERFORMANCE 30s] Frames={len(track_times)} | Median FPS={median_fps:.2f} | Actual resolutions={sorted(resolutions)} | Detection={ratio:.2f}% | FPS target met={median_fps >= 15 and resolutions == {(1280, 720)}}', flush=True)
                reported = True
            if key in (27, ord('q')):
                break
            if key == ord('r'):
                all_times.clear()
                track_times.clear()
                resolutions.clear()
                manager.reset()
                solver.reset()
                previous = None
                stable_since = anchor = vote_corners = None
                reads = 0
                last_read = 0.0
                start = time.perf_counter()
                next_log = 1.0
                blocked_motion = blocked_blur = 0
                last_state = None
                track_start = None
                reported = False
                print('--- RESET: hold paper steady ---', flush=True)
    finally:
        if all_times:
            median_fps = float(np.median(1 / np.maximum(all_times, 1e-9)))
            print(f'[PERFORMANCE FINAL] Frames={len(all_times)} | Overall Median FPS={median_fps:.2f} | Actual resolutions={sorted(resolutions)} | Detection={100*manager.detection_ratio:.2f}% | FPS target met={median_fps >= 15 and resolutions == {(1280, 720)}}', flush=True)
        if not reported:
            print('[PERFORMANCE] No completed 30s continuous TRACK window in current session.', flush=True)
        print(f'[FINAL] Paper checks={manager.change_checks} | Suspicions={manager.suspicions} | False alarms={manager.false_alarms} | Replacements={manager.replacements} | Searches={solver.search_count} | Cache hits={solver.cache_hits} | elapsed={time.perf_counter()-start:.2f}s | Reads={reads} | Detection={100*manager.detection_ratio:.2f}% | READ blocked motion={blocked_motion}, blur={blocked_blur}', flush=True)
        cap.release()
        cv2.destroyAllWindows()

if __name__ == '__main__':
    main()
