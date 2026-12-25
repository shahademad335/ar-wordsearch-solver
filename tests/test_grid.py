import cv2
import numpy as np
import pytest
from pathlib import Path

from ar_wordsearch.grid import (
    DIRECTIONS, GridDetector, analyze_profile, find_quads, order_corners, GridConfig,
)
from ar_wordsearch.preprocessing import Preprocessor
from ar_wordsearch.synthetic import make_grid_page, make_text_page, place_page

EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "examples"


@pytest.fixture(scope="module")
def pre():
    return Preprocessor()


@pytest.fixture(scope="module")
def det():
    return GridDetector()


def _detect(det, pre, img):
    return det.detect(pre.process(img))


def test_order_corners_clockwise_from_top_left():
    sq = np.array([[10, 10], [110, 10], [110, 110], [10, 110]], np.float32)
    shuffled = sq[[2, 0, 3, 1]]
    assert np.array_equal(order_corners(shuffled), sq)


def test_order_corners_never_mirrored_when_rotated():
    sq = np.array([[0, 0], [100, 0], [100, 60], [0, 60]], np.float32)
    for ang in range(0, 360, 20):
        R = cv2.getRotationMatrix2D((50, 30), ang, 1.0)
        pts = cv2.transform(sq[None], R)[0]
        o = order_corners(pts[np.random.default_rng(ang).permutation(4)])
        area = 0.5 * sum(o[i, 0] * o[(i + 1) % 4, 1] - o[(i + 1) % 4, 0] * o[i, 1] for i in range(4))
        assert area > 0


def test_order_corners_follows_reference():
    sq = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], np.float32)
    ref = np.roll(sq, 1, axis=0)                  
    assert np.array_equal(order_corners(sq, reference=ref), ref)


def test_profile_counts_columns():
    img = np.zeros((300, 500), np.uint8)
    for c in range(7):
        x = 30 + c * 65
        img[40:260, x:x + 25] = 255
    p = analyze_profile(img, axis=0)
    assert p.count == 7 and p.cv < 0.05 and p.pitch == pytest.approx(65, abs=1)


def test_profile_ignores_frame_lines():
    img = np.zeros((300, 500), np.uint8)
    img[:, 0:6] = 255
    img[:, -6:] = 255                       
    for c in range(6):
        img[50:250, 40 + c * 75:60 + c * 75] = 255
    assert analyze_profile(img, axis=0).count == 6


@pytest.mark.parametrize("rows,cols", [(10, 10), (12, 12), (10, 14), (15, 10), (6, 8)])
def test_detects_size_straight(det, pre, rows, cols):
    page, _, _ = make_grid_page(rows, cols)
    img, _ = place_page(page)
    g = _detect(det, pre, img)
    assert g is not None and g.shape == (rows, cols)
    assert g.warped.shape == (rows * g.cell_size, cols * g.cell_size)


@pytest.mark.parametrize("rotation,tilt", [(20, 0), (90, 0), (180, 0), (0, 30), (35, 25), (300, 35)])
def test_detects_rotated_and_tilted(det, pre, rotation, tilt):
    page, _, _ = make_grid_page(10, 14)
    img, _ = place_page(page, rotation=rotation, tilt=tilt, seed=rotation + tilt)
    g = _detect(det, pre, img)
    assert g is not None and sorted(g.shape) == [10, 14]


def test_grid_corners_match_truth(det, pre):
    page, _, frame = make_grid_page(12, 12)
    img, H = place_page(page, rotation=15, tilt=20)
    g = _detect(det, pre, img)
    true = cv2.perspectiveTransform(frame.reshape(-1, 1, 2), H).reshape(-1, 2)
    d = np.linalg.norm(g.grid_corners[:, None] - true[None], axis=2).min(axis=1)
    assert d.max() < 12


def test_paper_is_not_chosen(det, pre):
    page, _, _ = make_grid_page(10, 10)
    img, _ = place_page(page, fill=0.9)
    g = _detect(det, pre, img)
    assert g.shape == (10, 10)                  


def test_examples(det, pre):
    g1 = _detect(det, pre, cv2.imread(str(EXAMPLES / "example_1.png")))
    g2 = _detect(det, pre, cv2.imread(str(EXAMPLES / "example_2.jpg")))
    assert g1.shape == (10, 10)
    assert g2.shape == (12, 12)


def test_cell_map_and_neighbors(det, pre):
    page, _, _ = make_grid_page(6, 8)
    img, _ = place_page(page)
    g = _detect(det, pre, img)
    assert len(g.cells) == 6 and len(g.cells[0]) == 8
    assert len(g.cell(0, 0).neighbors) == 3       
    assert len(g.cell(0, 3).neighbors) == 5        
    assert len(g.cell(2, 3).neighbors) == 8        
    assert g.cell(2, 3).neighbors["NE"] == (1, 4)
    assert set(g.cell(2, 3).neighbors) == set(DIRECTIONS)


def test_cell_center_round_trip(det, pre):
    page, _, _ = make_grid_page(8, 8)
    img, _ = place_page(page, rotation=30, tilt=20)
    g = _detect(det, pre, img)
    c = g.cell(3, 5)
    back = g.to_grid([c.center])[0]
    s = g.cell_size
    assert back == pytest.approx(((5 + 0.5) * s, (3 + 0.5) * s), abs=0.5)
    assert g.cell_image(3, 5).shape == (s, s)


def test_reject_blank(det, pre):
    assert _detect(det, pre, np.full((720, 1280, 3), 130, np.uint8)) is None


def test_reject_text_page(det, pre):
    img, _ = place_page(make_text_page(), rotation=8)
    assert _detect(det, pre, img) is None
    assert det.info.reason


def test_reject_noise(det, pre):
    noise = np.random.default_rng(1).integers(0, 255, (720, 1280, 3)).astype(np.uint8)
    assert _detect(det, pre, noise) is None


def test_reject_empty_frame(det, pre):
    img = np.full((720, 1280, 3), 240, np.uint8)
    cv2.rectangle(img, (300, 150), (900, 600), (20, 20, 20), 6)
    assert _detect(det, pre, img) is None
