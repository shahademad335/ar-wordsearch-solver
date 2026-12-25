from __future__ import annotations
import cv2
import numpy as np
from .tracking_manager import TrackingManager
from .tracking_manager import OpticalFlowTracker
from .tracking_manager import TrackingState
from .tracking_manager import PaperChangeDetector
from types import SimpleNamespace
from unittest.mock import Mock, patch
from .synthetic import make_grid_page, place_page
from .preprocessing import Preprocessor
from .letter_reader import LetterReader
from .cached_word_search import CachedWordSearch

def run_test_t4():
    manager = TrackingManager()
    assert manager.state == TrackingState.SEARCH
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (480, 640), dtype=np.uint8)
    corners = np.array([[100,100],[500,100],[500,380],[100,380]], dtype=np.float32)
    tracker = OpticalFlowTracker()
    assert tracker.initialize(frame, corners), 'Tracker initialization failed'
    shifted = cv2.warpAffine(frame, np.float32([[1,0,5],[0,1,4]]), (640,480))
    result = tracker.update(shifted)
    assert result.success, result.reason
    error = np.linalg.norm(result.corners - corners - [5,4], axis=1).mean()
    assert error < 2, f'Corner error: {error:.3f}'
    print('PASS: T4 imports and manager initialization')
    print(f'PASS: Optical flow, corner error = {error:.3f} px')
    print('T4 smoke test passed (not full integration).')

def render(seed):
    rng = np.random.default_rng(seed)
    image = np.full((600, 600), 245, np.uint8)
    for r in range(10):
        for c in range(10):
            ch = chr(int(rng.integers(65, 91)))
            (w, h), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2)
            cv2.putText(image, ch, (c*60+(60-w)//2, r*60+(60+h)//2),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.2, 2, 2, cv2.LINE_AA)
    for i in range(0, 600, 60):
        cv2.line(image, (i, 0), (i, 599), 0, 1)
        cv2.line(image, (0, i), (599, i), 0, 1)
    return image


def run_test_paper_change():
    original = render(12)
    other = render(34)
    shadow = (original.astype(float) * np.linspace(.45, 1., 600)[None, :]).astype(np.uint8)
    covered = original.copy()
    covered[:300, :300] = 130
    cases = [('Same grid', original, False), ('Lighting gradient', shadow, False),
             ('25% occlusion', covered, False), ('Different grid', other, True)]
    for name, image, expected in cases:
        detector = PaperChangeDetector()
        detector.accept(original, 10, 10, 60)
        for i in range(3):
            result = detector.update(image, 10, 10, 60)
            print(f'{name} | sample={i+1} | changed cells={result.changed_fraction:.1%} | comparable={result.comparable_fraction:.1%} | replacement={result.changed}')
            assert result.changed == (expected and i == 2), name
        print('PASS:', name)
    detector = PaperChangeDetector()
    detector.accept(original, 10, 10, 60)
    detector.update(other, 10, 10, 60)
    detector.update(other, 10, 10, 60, stable=False)
    assert not detector.update(other, 10, 10, 60).changed
    print('PASS: unstable sample resets confirmation')
    print('ALL SYNTHETIC TESTS PASSED')

def run_test_reprojection():
    rng = np.random.default_rng(42)
    frame = rng.integers(0, 256, (480, 640), dtype=np.uint8)
    corners = np.float32([[100,100],[500,100],[500,380],[100,380]])
    shifted = cv2.warpAffine(frame, np.float32([[1,0,5],[0,1,4]]), (640,480))
    tracker = OpticalFlowTracker()
    assert tracker.initialize(frame, corners)
    result = tracker.update(shifted)
    assert result.success, result.reason
    print(f'PASS: real LK translation | reprojection={result.reprojection_error:.4f}px')
    detector = Mock()
    detector.detect.return_value = SimpleNamespace(grid_corners=corners)
    manager = TrackingManager(detector=detector)
    pre = SimpleNamespace(frame=frame, gray=frame)
    manager.update(pre)
    manager.machine.update('pose_locked')
    manager.machine.update('read_complete')
    points = manager.tracker._previous_points.copy()
    noisy = points + rng.normal(0, 1.0, points.shape).astype(np.float32)
    status = np.ones((len(points),1), np.uint8)
    manager.tracker.max_reprojection_error = 4.0
    with patch.object(cv2, 'calcOpticalFlowPyrLK', return_value=(noisy,status,None)):
        result = manager.tracker.update(frame)
    assert result.success, result.reason
    print(f'Comparison threshold=4px | noisy reprojection={result.reprojection_error:.4f}px | accepted={result.success}')
    manager.tracker.max_reprojection_error = OpticalFlowTracker().max_reprojection_error
    assert manager.tracker.initialize(frame, corners)
    points = manager.tracker._previous_points.copy()
    noisy = points + rng.normal(0, 1.0, points.shape).astype(np.float32)
    status = np.ones((len(points),1), np.uint8)
    with patch.object(cv2, 'calcOpticalFlowPyrLK', return_value=(noisy,status,None)):
        with patch.object(manager.tracker,'update', wraps=manager.tracker.update) as update:
            captured = []
            original = update._mock_wraps
            def record(frame):
                r = original(frame)
                captured.append(r)
                return r
            update.side_effect = record
            assert manager.update(pre) is None
    r = captured[0]
    assert r.reason == 'reprojection error too high', r.reason
    assert manager.state == TrackingState.LOST
    print(f'PASS: rejection | threshold={manager.tracker.max_reprojection_error:g}px | error={r.reprojection_error:.4f}px | state=LOST')
    before = manager.detection_count
    manager.update(pre)
    assert manager.detection_count == before + 1
    assert manager.state == TrackingState.LOCK
    assert ('LOST','retry_search','SEARCH') in manager.machine.transitions
    print('PASS: LOST -> SEARCH -> LOCK | detector called again (mock detector)')
    print('ALL CONTROLLED TESTS PASSED')

cv2.setNumThreads(1)
pre=Preprocessor(); reader=LetterReader()
def manager():
    m=TrackingManager(); m.tracker.max_reprojection_error=1.; return m

def read(m,frame,n=15):
    for _ in range(n):
        g=m.update(pre.process(frame))
        if g is not None and m.state==TrackingState.READ:
            if m.stability.blur_score(g.warped)<m.stability.blur_threshold: continue
            r=m.vote([c.candidates for row in reader.read_grid(g.warped,g.rows,g.cols,g.cell_size) for c in row])
            if r.ready: return np.array(r.letters)
    return None

def run_test_final_t4():
    page,expected,corners=make_grid_page(10,10,60,seed=42)
    for fill in [.95,.9,.85,.8,.75,.7,.65,.6,.55,.5,.45,.4,.35,.3,.25,.2]:
        frame,H=place_page(page,fill=fill); m=manager(); a=read(m,frame)
        p=cv2.perspectiveTransform(corners[None],H)[0]; cell=np.linalg.norm(p[1]-p[0])/10
        print('READ',fill,round(cell,2),None if a is None else a.shape,round(float(np.mean(a==expected))*100,1) if a is not None and a.shape==expected.shape else 'FAIL',flush=True)
    m=manager(); frame,H=place_page(page,fill=.95); a=read(m,frame); g=m.grid
    truth=cv2.perspectiveTransform(corners[None],H)[0]; order=np.argmin(np.linalg.norm(g.grid_corners[:,None]-truth[None,:],axis=2),axis=1)
    errors=[]; d=m.detection_count
    for angle in range(361):
        frame,H=place_page(page,fill=.95,rotation=angle); g=m.update(pre.process(frame))
        if g is None or m.state!=TrackingState.TRACK: print('ROT LOST',angle); break
        error=float(np.linalg.norm(g.grid_corners-cv2.perspectiveTransform(corners[None],H)[0][order],axis=1).mean()); errors.append(error)
    print('ROT',len(errors),max(errors),m.detection_count-d,flush=True)
    assert len(errors) == 361 and m.detection_count == d
    assert np.isfinite(errors).all()
    m=manager(); m.change_interval=0; frame,_=place_page(page,fill=.95); a=read(m,frame); cache=CachedWordSearch([''.join(expected[0,:5])]); cache.update(a); cache.update(a)
    page2,expected2,_=make_grid_page(10,10,60,seed=43); frame2,_=place_page(page2,fill=.95)
    b=read(m,frame2,40)
    if b is not None: cache.update(b)
    assert b is not None and b.shape == expected2.shape
    assert m.state == TrackingState.TRACK and m.replacements == 1
    assert cache.search_count == 2 and cache.cache_hits == 1
    print('REPLACE',m.state.name,m.suspicions,m.replacements,cache.search_count,cache.cache_hits,None if b is None else b.shape, None if b is None or b.shape!=expected2.shape else np.mean(b==expected2),flush=True)

if __name__ == "__main__":
    run_test_t4()
    run_test_paper_change()
    run_test_reprojection()
    run_test_final_t4()
    print("ALL T4 MERGED TESTS PASSED")
