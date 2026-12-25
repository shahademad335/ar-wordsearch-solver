import cv2
import numpy as np
from .grid import GridResult, build_cells
from .cached_word_search import CachedWordSearch
from .ar_renderer import AROverlay
from .ar_renderer import project_overlay
from .ar_renderer import PoseSmoother
from .ar_display import render_display, status_lines
from .tracking_manager import TrackingState
from dataclasses import replace
from .ar_renderer import OcclusionMask, word_colors

def test_ar_overlay():
    letters = [list(row) for row in ['CATX', 'XOXD', 'XGXO', 'XXXG']]
    s = 48
    image = np.full((4*s, 4*s), 245, np.uint8)
    for r, row in enumerate(letters):
        for c, ch in enumerate(row):
            cv2.putText(image, ch, (c*s+12, r*s+34), cv2.FONT_HERSHEY_SIMPLEX, 1, 20, 2, cv2.LINE_AA)
    H_inv = np.array([[1.,0,100],[0,1,50],[0,0,1]])
    corners = np.float32([[0,0],[192,0],[192,192],[0,192]])
    grid = GridResult(corners+np.float32([100,50]), corners, 4,4,s,np.linalg.inv(H_inv),H_inv,image,1.,build_cells(4,4,s,H_inv))
    results, _ = CachedWordSearch(['CAT','DOG','BIRD']).update(letters)
    assert results['CAT'].found and results['DOG'].found and not results['BIRD'].found
    overlay = AROverlay()
    layer, built = overlay.update(grid, results)
    assert built and layer.shape == (192,192,4)
    assert 0 < layer[24,24,3] < 255 and layer[24,72,3] > 0
    assert layer[72,168,3] > 0 and layer[168,24,3] == 0
    assert not np.array_equal(layer[24,24,:3],layer[72,168,:3])
    assert layer[24,12,3] > 0 and layer[8,8,3] == 0
    assert tuple(layer[24,24,:3]) == word_colors(results)['CAT']
    assert tuple(layer[72,168,:3]) == word_colors(results)['DOG']
    print('PASS: canonical coordinates, distinct colors, transparency, rounded ends')
    cached, built = overlay.update(grid, results)
    assert not built and cached is layer and overlay.build_count == 1
    print('PASS: unchanged results reuse overlay')
    preview = overlay.blend(image, layer)
    assert np.array_equal(preview[168,24], [image[168,24]]*3)
    assert cv2.imwrite('t5_overlay_preview.png', preview)
    empty, built = overlay.update(grid, {})
    assert built and not empty.any() and overlay.build_count == 2
    print('PASS: changed results rebuild and clear overlay')
    print('ALL T5 STEP 1 TESTS PASSED | preview=t5_overlay_preview.png')

def test_ar_projection():
    s = 48
    letters = [list(r) for r in ['CATX', 'XOXD', 'XGXO', 'XXXG']]
    image = np.full((192, 192), 245, np.uint8)
    for r, row in enumerate(letters):
        for c, ch in enumerate(row):
            cv2.putText(image, ch, (c*s+12, r*s+34), cv2.FONT_HERSHEY_SIMPLEX, 1, 20, 2, cv2.LINE_AA)
    corners = np.float32([[0,0],[192,0],[192,192],[0,192]])
    results, _ = CachedWordSearch(['CAT','DOG','BIRD']).update(letters)
    overlay = AROverlay()
    previews = []
    for name, dst in [('translation', [[80,60],[272,60],[272,252],[80,252]]),
                      ('rotation', [[170,25],[306,161],[170,297],[34,161]]),
                      ('perspective', [[65,55],[310,95],[260,285],[105,245]])]:
        dst = np.float32(dst)
        H = cv2.getPerspectiveTransform(corners, dst)
        grid = GridResult(dst, corners, 4,4,s,np.linalg.inv(H),H,image,1.,build_cells(4,4,s,H))
        layer, built = overlay.update(grid, results)
        assert built == (name == 'translation')
        before = layer.copy()
        frame = cv2.warpPerspective(cv2.cvtColor(image, cv2.COLOR_GRAY2BGR), H, (360,320), borderValue=(95,95,95))
        original = frame.copy()
        output = project_overlay(frame, layer, grid.H_inv)
        for x,y in [(24,24),(72,24),(120,24),(168,72),(168,120),(168,168)]:
            px,py = np.rint(cv2.perspectiveTransform(np.float32([[[x,y]]]), H)[0,0]).astype(int)
            assert np.max(np.abs(output[py,px].astype(int)-frame[py,px])) > 10
        for x,y in [(24,168),(72,120),(168,24)]:
            px,py = np.rint(cv2.perspectiveTransform(np.float32([[[x,y]]]), H)[0,0]).astype(int)
            assert np.array_equal(output[py,px], frame[py,px])
        assert np.array_equal(output[0,0], frame[0,0])
        assert np.array_equal(frame, original) and np.array_equal(layer, before)
        previews.append(output)
        print(f'PASS: {name} | correct highlighted and untouched cells')
    assert overlay.build_count == 1
    print('PASS: pose changes reuse canonical overlay')
    base = np.full((192,192,3), 200, np.uint8)
    assert np.array_equal(project_overlay(base, layer, np.eye(3)), overlay.blend(base, layer))
    assert np.array_equal(project_overlay(base, np.zeros_like(layer), np.eye(3)), base)
    print('PASS: alpha blending and empty overlay')
    assert cv2.imwrite('t5_projection_preview.png', np.hstack(previews))
    print('ALL T5 STEP 2 TESTS PASSED | preview=t5_projection_preview.png')

def test_pose_smoothing():
    src = np.float32([[0,0],[192,0],[192,192],[0,192]])
    truth = src + np.float32([80,60])
    def grid(dst):
        dst = np.float32(dst)
        H = cv2.getPerspectiveTransform(src, dst)
        return GridResult(dst + 15, dst, 4,4,48,np.linalg.inv(H),H,
                          np.zeros((192,192),np.uint8),1.,build_cells(4,4,48,H))
    def project(H):
        return cv2.perspectiveTransform(src[None], H)[0]
    smoother = PoseSmoother()
    assert np.allclose(project(smoother.update(grid(truth))), truth, atol=1e-3)
    rng = np.random.default_rng(42)
    raw, smooth = [], []
    for _ in range(200):
        dst = truth + rng.normal(0, 1.5, (4,2))
        g = grid(dst)
        original = g.H_inv.copy()
        raw.append(np.mean(np.sum((dst-truth)**2, axis=1)))
        smooth.append(np.mean(np.sum((project(smoother.update(g))-truth)**2, axis=1)))
        assert np.array_equal(g.H_inv, original)
    a,b = np.sqrt(np.mean(raw)), np.sqrt(np.mean(smooth))
    assert b < a * .8
    print(f'PASS: jitter RMS {a:.3f}px -> {b:.3f}px | reduction={(1-b/a)*100:.1f}%')
    moved = truth + [45,20]
    assert np.allclose(project(smoother.update(grid(moved))), moved, atol=1e-3)
    print('PASS: fast motion follows immediately')
    target = moved + [4,0]
    first = np.mean(np.linalg.norm(project(smoother.update(grid(target)))-target,axis=1))
    for _ in range(20):
        last = np.mean(np.linalg.norm(project(smoother.update(grid(target)))-target,axis=1))
    assert last < .05 and last < first
    print(f'PASS: small motion converges | error {first:.3f}px -> {last:.3f}px')
    assert smoother.update(None) is None
    assert np.allclose(project(smoother.update(grid(truth))), truth, atol=1e-3)
    smoother.reset()
    assert np.allclose(project(smoother.update(grid(moved))), moved, atol=1e-3)
    print('PASS: loss and explicit reset discard old pose')
    print('ALL T5 STEP 3 TESTS PASSED')

def test_ar_display():
    words = ['CAT', 'DOG', 'BIRD']
    results, _ = CachedWordSearch(words).update([list(r) for r in ['CATX','XOXD','XGXO','XXXG']])
    lines = status_lines(TrackingState.TRACK, 31.5, words, results)
    assert lines[0][0] == 'State: TRACK | FPS: 31.5'
    assert lines[1][0] == 'Found: CAT, DOG' and lines[2][0] == 'Missing: BIRD'
    assert 'pending' in status_lines(TrackingState.READ, 0, words)[2][0]
    print('PASS: state, FPS, found and missing words, pending reading')
    frame = np.full((320, 640, 3), 95, np.uint8)
    frame[40:280, 80:320] = 245
    for r, row in enumerate(['CATX','XOXD','XGXO','XXXG']):
        for c, ch in enumerate(row):
            cv2.putText(frame, ch, (95+c*60, 80+r*60), cv2.FONT_HERSHEY_SIMPLEX, 1, (20,20,20), 2, cv2.LINE_AA)
    layer = np.zeros((240,240,4), np.uint8)
    cv2.line(layer,(30,30),(150,30),(80,80,255,97),36,cv2.LINE_AA)
    cv2.line(layer,(210,90),(210,210),(255,240,50,97),36,cv2.LINE_AA)
    composite = project_overlay(frame, layer, np.float64([[1,0,80],[0,1,40],[0,0,1]]))
    original = composite.copy()
    normal = render_display(composite, TrackingState.TRACK, 31.5, words, results)
    mirror = render_display(composite, TrackingState.TRACK, 31.5, words, results, True)
    assert np.array_equal(normal[:320], composite)
    assert np.array_equal(mirror[:320], cv2.flip(composite,1))
    assert np.array_equal(composite, original)
    print('PASS: mirror preserves exact image and overlay alignment; input unchanged')
    assert np.array_equal(normal[350:], mirror[350:])
    assert np.any(normal[320:] != 28)
    for color in word_colors(results).values():
        assert np.min(np.linalg.norm(normal[320:].astype(float) - color, axis=2)) < 30
    print("PASS: HUD word colors match overlay palette")
    print('PASS: status text remains readable and unmirrored')
    assert cv2.imwrite('t5_display_preview.png', np.hstack((normal, mirror)))
    print('ALL T5 STEP 4 TESTS PASSED | preview=t5_display_preview.png')

def test_ar_occlusion():
    s = 48
    letters = [list(r) for r in ['CATX', 'XOXD', 'XGXO', 'XXXG']]
    image = np.full((192,192),245,np.uint8)
    for r,row in enumerate(letters):
        for c,ch in enumerate(row):
            cv2.putText(image,ch,(c*s+12,r*s+34),cv2.FONT_HERSHEY_SIMPLEX,1,20,2,cv2.LINE_AA)
    corners = np.float32([[0,0],[192,0],[192,192],[0,192]])
    dst = np.float32([[65,55],[310,95],[260,285],[105,245]])
    H = cv2.getPerspectiveTransform(corners,dst)
    grid = GridResult(dst,corners,4,4,s,np.linalg.inv(H),H,image,1.,build_cells(4,4,s,H))
    results,_ = CachedWordSearch(['CAT','DOG','BIRD']).update(letters)
    overlay = AROverlay()
    layer,_ = overlay.update(grid,results)
    original = layer.copy()
    mask = OcclusionMask()
    mask.accept(grid)
    clear,hidden = mask.apply(layer,grid)
    assert not hidden.any() and np.array_equal(clear,layer)
    print('PASS: clear reference preserves all highlights')
    gradient = (image * np.linspace(.55,1,192)[None,:]).astype(np.uint8)
    _,hidden = mask.apply(layer,replace(grid,warped=gradient))
    assert not hidden.any(), hidden
    print('PASS: gradual lighting change preserves highlights')
    covered = cv2.cvtColor(image,cv2.COLOR_GRAY2BGR)
    covered[:96,48:144] = (115,155,195)
    blocked = replace(grid,warped=covered)
    masked,hidden = mask.apply(layer,blocked)
    expected = np.zeros((4,4),bool); expected[:2,1:3]=True
    assert np.array_equal(hidden,expected), hidden
    assert not masked[:96,48:144,3].any()
    assert masked[24,24,3]>0 and masked[72,168,3]>0
    print('PASS: 25% occlusion hides only covered cells')
    frame = cv2.warpPerspective(covered,H,(360,320),borderValue=(95,95,95))
    projected = project_overlay(frame,masked,H)
    for x,y in [(72,24),(120,24)]:
        px,py=np.rint(cv2.perspectiveTransform(np.float32([[[x,y]]]),H)[0,0]).astype(int)
        assert np.array_equal(projected[py,px],frame[py,px])
    print('PASS: projected overlay does not color covered cell centers')
    assert not masked[24,40:48,3].any() and layer[24,40:48,3].any()
    assert masked[24,24,3]>0
    print("PASS: boundary guard suppresses adjacent highlight strip")
    restored,hidden = mask.apply(layer,grid)
    assert not hidden.any() and np.array_equal(restored,original) and np.array_equal(layer,original)
    assert overlay.build_count==1
    print('PASS: recovery without rebuilding cached overlay')
    distorted = cv2.warpAffine(image, np.float32([[1,.06,5],[0,1,0]]),
                               (192,192), borderValue=245)
    distorted = cv2.GaussianBlur(distorted,(5,5),0)
    recovered, hidden = mask.apply(layer,replace(grid,warped=distorted))
    assert not hidden.any() and np.array_equal(recovered,original), hidden
    print('PASS: residual warp and blur preserve visible highlights')
    distorted[:96,48:144] = 155
    _,hidden = mask.apply(layer,replace(grid,warped=distorted))
    assert np.array_equal(hidden,expected), hidden
    print('PASS: real flat occlusion still detected under residual warp')
    base = cv2.cvtColor(image, cv2.COLOR_GRAY2BGR)
    colored = base.copy()
    colored[:96,48:144,0] = (colored[:96,48:144,0]*.55).astype(np.uint8)
    colored[:96,48:144,1] = (colored[:96,48:144,1]*.75).astype(np.uint8)
    raw = lambda im: cv2.warpPerspective(im,H,(360,320))
    mask.accept(grid,raw(base))
    _, hidden = mask.apply(layer,grid,raw(colored))
    assert np.array_equal(hidden,expected), hidden
    _, hidden = mask.apply(layer,grid,raw((base*.65).astype(np.uint8)))
    assert not hidden.any(), hidden
    restored, hidden = mask.apply(layer,grid,raw(base))
    assert not hidden.any() and np.array_equal(restored,original)
    print('PASS: colored occluder, neutral dimming and immediate recovery')
    mask.reset()
    empty,_=mask.apply(layer,grid)
    assert not empty[:,:,3].any()
    print('PASS: reset suppresses stale overlay')
    preview=np.hstack([overlay.blend(image,layer),overlay.blend(covered,masked),overlay.blend(image,restored)])
    assert cv2.imwrite('t5_occlusion_preview.png',preview)
    print('ALL T5 STEP 5 TESTS PASSED | preview=t5_occlusion_preview.png')

def test_reference_projection():
    from .synthetic import make_grid_page, place_page
    from .preprocessing import Preprocessor
    from .tracking_manager import TrackingManager
    from .letter_reader import LetterReader
    page, letters, corners = make_grid_page(10,10,60,seed=42)
    pre, reader = Preprocessor(), LetterReader()
    m, smoother = TrackingManager(), PoseSmoother()
    frame, H = place_page(page,fill=.95)
    for _ in range(20):
        g = m.update(pre.process(frame))
        if g is not None and m.state == TrackingState.READ:
            m.vote([c.candidates for row in reader.read_grid(g.warped,g.rows,g.cols,g.cell_size) for c in row])
        if m.state == TrackingState.TRACK: break
    assert m.state == TrackingState.TRACK and (g.rows,g.cols)==(10,10)
    truth = cv2.perspectiveTransform(corners[None],H)[0]
    order = np.argmin(np.linalg.norm(g.grid_corners[:,None]-truth[None,:],axis=2),axis=1)
    assert len(set(order))==4
    errors=[]; raw=[]
    for angle in list(range(31))+list(range(29,-1,-1)):
        frame,H = place_page(page,fill=.95,rotation=angle,tilt=angle*.5)
        g=m.update(pre.process(frame))
        assert g is not None and m.state==TrackingState.TRACK
        w,h=g.cols*g.cell_size,g.rows*g.cell_size
        src=np.float32([[[0,0],[w,0],[w,h],[0,h]]])
        projected=cv2.perspectiveTransform(src,smoother.update(g))[0]
        truth=cv2.perspectiveTransform(corners[None],H)[0][order]
        errors.extend(np.linalg.norm(projected-truth,axis=1))
        raw.extend(np.linalg.norm(g.grid_corners-truth,axis=1))
    assert np.isfinite(errors).all()
    print(f'REFERENCE | frames={len(errors)//4} | mean={np.mean(errors):.3f}px | RMS={np.sqrt(np.mean(np.square(errors))):.3f}px | max={max(errors):.3f}px | raw mean={np.mean(raw):.3f}px')


def test_temporal_tolerant_search():
    from .tracking_manager import TemporalStability
    stability = TemporalStability(blur_threshold=0)
    frame = np.zeros((32, 96), np.uint8)
    for _ in range(3):
        result = stability.update(frame, [[('C', .95)], [('O', .79), ('A', .75), ('Q', .60)], [('T', .95)]], 1, 3)
    assert result.ready and result.letters == [['C', 'O', 'T']]
    cache = CachedWordSearch(['CAT', 'COT', 'DOG'])
    results, changed = cache.update(result.letters, result.candidates)
    assert changed and results['CAT'].found and results['CAT'].uncertain
    assert results['COT'].found and not results['COT'].uncertain
    assert not results['DOG'].found
    assert results['CAT'].grid_cells == [(0,0), (0,1), (0,2)]
    assert 'CAT?' in status_lines(TrackingState.TRACK, 30, cache.words, results)[1][0]
    assert not cache.update(result.letters, result.candidates)[1]
    assert cache.search_count == 1
    print('PASS: temporal candidates, tolerant search, uncertainty HUD and cache')


def main():
    test_temporal_tolerant_search()
    test_ar_overlay()
    test_ar_projection()
    test_pose_smoothing()
    test_ar_display()
    test_ar_occlusion()
    test_reference_projection()
    print("ALL T5 MERGED TESTS PASSED")

if __name__ == "__main__":
    main()
