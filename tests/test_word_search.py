from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import DIRECTIONS, GridDetector
from ar_wordsearch.letter_reader import CellReading, LetterReader
from ar_wordsearch.preprocessing import Preprocessor
from ar_wordsearch.word_search import (
    TolerantSearchConfig,
    WordSearchEngine,
    WordSearchSolver,
    orig_to_rotated,
    rotated_to_orig,
)
from ar_wordsearch.words import load_words

EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "examples"
SNAPSHOTS = Path(__file__).resolve().parents[1] / "data" / "snapshots"


def _make_readings(rows_str, conf=0.95, overrides=None):
    overrides = overrides or {}
    grid = []
    for r, row in enumerate(rows_str):
        line = []
        for c, ch in enumerate(row):
            if (r, c) in overrides:
                cands = overrides[(r, c)]
                line.append(CellReading(r, c, cands[0][0], cands[0][1], cands, cands))
            else:
                line.append(CellReading(r, c, ch, conf, [(ch, conf), ("X", 0.2), ("Z", 0.1)], [(ch, conf)]))
        grid.append(line)
    return grid


def test_all_eight_directions():
    base = [list("ZZZZZZZ") for _ in range(7)]
    for dname, (dr, dc) in DIRECTIONS.items():
        for i, ch in enumerate("CAT"):
            base[3 + i * dr][3 + i * dc] = ch
    readings = _make_readings(["".join(r) for r in base])
    res = WordSearchEngine().search_word(readings, "CAT")
    assert res.found and not res.uncertain
    found_dirs = {occ.direction for occ in res.occurrences}
    assert found_dirs == set(DIRECTIONS.keys())


def test_repeated_and_intersecting_words():
    grid_str = [
        "CAMERAZ",
        "ZZZZZZZ",
        "CAMERAQ",
        "ZAZZZZZ",
        "ZPIXELZ",
        "ZAZZZZZ",
    ]
    grid_str = [
        "CAMERAZ",
        "ZZZZWZZ",
        "CAMERAO",
        "ZPIXELZ",
        "ZZZZDZZ",
        "ZZZZZZZ",
    ]
    grid_str = [
        "CAMERAZ",
        "ZAZZZZZ",
        "ZTZZZZZ",
        "ZRZZZZZ",
        "ZIZZZZZ",
        "ZXZZZZZ",
        "CAMERAQ",
    ]
    grid_str = [
        "CAMERAZ",
        "ZZAZZZZ",
        "ZZTZZZZ",
        "ZZRZZZZ",
        "ZZIZZZZ",
        "ZZXZZZZ",
        "CAMERAQ",
    ]
    readings = _make_readings(grid_str)
    eng = WordSearchEngine()
    cam = eng.search_word(readings, "CAMERA")
    mat = eng.search_word(readings, "MATRIX")
    assert cam.found and len(cam.occurrences) == 2
    assert mat.found and len(mat.occurrences) == 1
    assert set(cam.occurrences[0].cells) & set(mat.occurrences[0].cells) == {(0, 2)}


def test_palindrome_dedup_and_multiple_placements():
    grid_str = [
        "LEVELZZ",
        "ZZZZZZZ",
        "ZZRADAR",
        "ZZZZZZZ",
        "LEVELZZ",
    ]
    readings = _make_readings(grid_str)
    eng = WordSearchEngine()
    res_level = eng.search_word(readings, "LEVEL")
    res_radar = eng.search_word(readings, "RADAR")
    assert res_level.is_palindrome is True
    assert res_radar.is_palindrome is True
    assert len(res_level.occurrences) == 2
    assert len(res_radar.occurrences) == 1


def test_tolerant_search_recovers_low_conf_but_rejects_fake_words():
    grid_str = [
        "CAMERA",
        "ZZZZZZ",
        "ZZZZZZ",
        "ZZZZZZ",
    ]
    overrides = {
        (0, 2): [("N", 0.78), ("M", 0.74), ("H", 0.60)],
        (0, 4): [("K", 0.76), ("R", 0.71), ("P", 0.55)],
    }
    readings = _make_readings(grid_str, conf=0.92, overrides=overrides)
    eng = WordSearchEngine(TolerantSearchConfig())
    cam = eng.search_word(readings, "CAMERA")
    assert cam.found and cam.uncertain
    assert len(cam.occurrences[0].substitutions) == 2

    fake = eng.search_word(readings, "ROBOT")
    assert not fake.found

    high_conf_override = {
        (0, 2): [("N", 0.96), ("M", 0.62), ("H", 0.50)],
    }
    readings_strict = _make_readings(grid_str, conf=0.95, overrides=high_conf_override)
    cam_strict = eng.search_word(readings_strict, "CAMERA")
    assert not cam_strict.found


def test_rotation_round_trip_nonsquare():
    R, C = 10, 14
    for rot in (0, 90, 180, 270):
        for r in range(R):
            for c in range(C):
                rr, cc = orig_to_rotated(r, c, R, C, rot)
                r_back, c_back = rotated_to_orig(rr, cc, R, C, rot)
                assert (r_back, c_back) == (r, c)


def test_orientation_detection_prefers_word_count_over_180_symmetry():
    from ar_wordsearch.grid import GridResult

    cell = 48
    rows, cols = 6, 6
    page = np.full((rows * cell, cols * cell), 245, np.uint8)
    letters = [
        "CAMERA",
        "HNSZXO",
        "OXZSNH",
        "ZZZZZZ",
        "PIXELZ",
        "ZZZZZZ",
    ]
    for r in range(rows):
        for c in range(cols):
            ch = letters[r][c]
            (tw, th), _ = cv2.getTextSize(ch, cv2.FONT_HERSHEY_SIMPLEX, 0.85, 2)
            cv2.putText(
                page,
                ch,
                (c * cell + (cell - tw) // 2, r * cell + (cell + th) // 2),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.85,
                15,
                2,
                cv2.LINE_AA,
            )

    warped_180 = cv2.rotate(page, cv2.ROTATE_180)
    H = np.eye(3, dtype=np.float32)
    dummy_grid = GridResult(
        frame_corners=np.zeros((4, 2), np.float32),
        grid_corners=np.zeros((4, 2), np.float32),
        rows=rows,
        cols=cols,
        cell_size=cell,
        H=H,
        H_inv=H,
        warped=warped_180,
        score=1.0,
    )
    sol = WordSearchSolver().solve(dummy_grid, ["CAMERA", "PIXEL", "ROBOT"])
    assert sol.rotation_deg == 180
    assert sol.word_results["CAMERA"].found
    assert sol.word_results["PIXEL"].found
    assert not sol.word_results["ROBOT"].found
    assert sol.word_results["CAMERA"].grid_cells[0] == (5, 5)


def test_end_to_end_examples_and_rotated_snapshot():
    words = load_words(EXAMPLES / "words.txt")
    pre, det, solver = Preprocessor(), GridDetector(), WordSearchSolver()

    for fname in ("example_1.png", "example_2.jpg"):
        img = cv2.imread(str(EXAMPLES / fname))
        g = det.detect(pre.process(img))
        assert g is not None
        sol = solver.solve(g, words)
        assert sol.rotation_deg == 0
        assert len(sol.found_words) == 8
        assert sol.not_found_words == ["ROBOT"]

    snap = cv2.imread(str(SNAPSHOTS / "snap_20261214_205550_499.png"))
    if snap is not None:
        g_s = det.detect(pre.process(snap))
        assert g_s is not None
        sol_s = solver.solve(g_s, words)
        assert sol_s.rotation_deg == 180
        assert not sol_s.word_results["ROBOT"].found
        assert len(sol_s.found_words) >= 7
