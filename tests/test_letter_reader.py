from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.grid import GridDetector
from ar_wordsearch.letter_reader import (
    LETTERS,
    LetterReader,
    LetterReaderConfig,
    TemplateBank,
    _render_hershey_letter,
    _render_ttf_letter,
    _resolve_ttf_fonts,
    extract_glyph,
)
from ar_wordsearch.preprocessing import Preprocessor

EXAMPLES = Path(__file__).resolve().parents[1] / "data" / "examples"


@pytest.fixture(scope="module")
def reader():
    return LetterReader()


def test_template_bank_has_at_least_four_fonts_and_all_letters():
    bank = TemplateBank()
    assert len(bank.fonts) >= 4
    covered = {LETTERS[idx] for idx, _, _ in bank.templates}
    assert covered == set(LETTERS)
    for font_name in bank.fonts:
        font_letters = {LETTERS[idx] for idx, fn, _ in bank.templates if fn == font_name}
        assert font_letters == set(LETTERS)


def test_extract_glyph_handles_blank_and_occluded_cells():
    blank = np.full((48, 48), 240, dtype=np.uint8)
    patch, feat = extract_glyph(blank)
    assert patch is None and feat is None

    black = np.full((48, 48), 10, dtype=np.uint8)
    patch2, feat2 = extract_glyph(black)
    assert patch2 is None and feat2 is None


def test_extract_glyph_rejects_corner_frame_border():
    cell = np.full((48, 48), 245, dtype=np.uint8)
    cell[:4, :] = 15
    cell[:, :4] = 15
    cv2.putText(cell, "E", (17, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, 15, 2, cv2.LINE_AA)
    patch, feat = extract_glyph(cell)
    assert patch is not None and feat is not None
    assert feat.aspect_ratio < 0.9


def test_extract_glyph_handles_narrow_letter_I():
    cell = np.full((48, 48), 245, dtype=np.uint8)
    cv2.rectangle(cell, (22, 12), (25, 36), 20, -1)
    patch, feat = extract_glyph(cell)
    assert patch is not None and feat is not None
    assert feat.aspect_ratio < 0.35


def test_vectorized_batch_matches_cv2_match_template(reader):
    img = cv2.imread(str(EXAMPLES / "example_1.png"))
    g = GridDetector().detect(Preprocessor().process(img))
    r_fast = LetterReader(LetterReaderConfig(use_cv2_match_template=False), bank=reader.bank)
    r_cv2 = LetterReader(LetterReaderConfig(use_cv2_match_template=True), bank=reader.bank)

    out_fast = r_fast.read_grid(g.warped, g.rows, g.cols, g.cell_size)
    out_cv2 = r_cv2.read_grid(g.warped, g.rows, g.cols, g.cell_size)
    for r in range(g.rows):
        for c in range(g.cols):
            assert out_fast[r][c].letter == out_cv2[r][c].letter
            assert out_fast[r][c].confidence == pytest.approx(out_cv2[r][c].confidence, abs=1e-3)


def test_top3_candidates_and_bounds(reader):
    img = _render_ttf_letter("G", _resolve_ttf_fonts()["DejaVuSans-Bold"], size=64)
    rd = reader.read_cell(img, row=2, col=3)
    assert rd.row == 2 and rd.col == 3
    assert rd.letter == "G"
    assert len(rd.candidates) == 3
    assert len({ch for ch, _ in rd.candidates}) == 3
    confs = [s for _, s in rd.candidates]
    assert confs == sorted(confs, reverse=True)
    assert all(0.0 <= s <= 1.0 for s in confs)


@pytest.mark.parametrize("pair", [("O", "Q"), ("O", "D"), ("I", "L"), ("U", "V"), ("C", "G")])
def test_confusable_pairs_distinguished_across_fonts(reader, pair):
    ttf_map = _resolve_ttf_fonts()
    for ch in pair:
        for fname in ("DejaVuSans-Bold", "DejaVuSans", "DejaVuSerif-Bold"):
            img = _render_ttf_letter(ch, ttf_map[fname], size=64)
            rd = reader.read_cell(img)
            assert rd.letter == ch, f"Expected {ch} in {fname}, got {rd.candidates}"
        hershey = _render_hershey_letter(ch, size=64)
        rd_h = reader.read_cell(hershey)
        assert rd_h.letter == ch, f"Expected {ch} in Hershey, got {rd_h.candidates}"


def test_hole_counts_on_clean_glyphs():
    ttf = _resolve_ttf_fonts()["DejaVuSans-Bold"]
    for ch, expected in [("B", 2), ("O", 1), ("D", 1), ("Q", 1), ("A", 1), ("C", 0), ("S", 0), ("U", 0)]:
        _, feat = extract_glyph(_render_ttf_letter(ch, ttf, size=64))
        assert feat is not None
        assert feat.holes == expected


def test_real_examples_high_accuracy(reader):
    ex1_gt = [
        "ELSBKQGBCN", "NGCHCERNBS", "DHDUUSRBSS", "MBHEBRMNEJ", "CAMERAROEN",
        "PERDTESIJL", "IRVRTFDSSS", "XUILGLDIRW", "EXICSBTVGP", "LFVRRENROC",
    ]
    ex2_gt = [
        "MQLEXVGIOCAH", "TOADICWPNOAQ", "UXNSCLYBGRZB", "SLIVFATGXNLS",
        "YOLSJVMKSECP", "NFWPSEZEORVU", "FFZFRKGVRXQL", "GLEXIPSDIADE",
        "CDNBSISREISN", "KDLJRJTYORGR", "IEDTZADWZPHE", "KREXMFILTERK",
    ]
    pre, det = Preprocessor(), GridDetector()

    for fname, gt in [("example_1.png", ex1_gt), ("example_2.jpg", ex2_gt)]:
        img = cv2.imread(str(EXAMPLES / fname))
        g = det.detect(pre.process(img))
        assert g is not None
        readings = reader.read_grid(g.warped, g.rows, g.cols, g.cell_size)
        correct = sum(
            1 for r in range(len(gt)) for c in range(len(gt[0])) if readings[r][c].letter == gt[r][c]
        )
        assert correct / (len(gt) * len(gt[0])) >= 0.98
