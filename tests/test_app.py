import json
import time
from pathlib import Path

import numpy as np
import pytest

from ar_wordsearch.__main__ import main
from ar_wordsearch.app import App
from ar_wordsearch.timing import FPSCounter, StageTimer
from ar_wordsearch.video_source import VideoSource
from ar_wordsearch.words import load_words

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "data" / "examples"


def test_load_words(tmp_path):
    f = tmp_path / "w.txt"
    f.write_text("camera\n\n  Pixel \n# comment\nCAMERA\nedge-2\n", encoding="utf-8")
    assert load_words(f) == ["CAMERA", "PIXEL", "EDGE"]


def test_example_words_file():
    words = load_words(EXAMPLES / "words.txt")
    assert "CAMERA" in words and 5 <= len(words) <= 10


def test_fps_counter():
    fps = FPSCounter()
    for _ in range(6):
        fps.tick()
        time.sleep(0.01)
    assert 30 < fps.median_fps < 110


def test_stage_timer():
    t = StageTimer()
    with t.stage("a"):
        time.sleep(0.005)
    assert t.ms("a") >= 4
    assert t.summary()["a"]["count"] == 1


def test_headless_app_on_examples(tmp_path):
    src = VideoSource(str(EXAMPLES))
    app = App(src, headless=True, max_frames=20, snapshot_dir=tmp_path / "snaps",
              results_dir=tmp_path / "results")
    report = app.run()
    assert report["frames"] == 20
    assert {"capture", "preprocess", "draw"} <= set(report["stages"])
    saved = list((tmp_path / "results").glob("fps_*.json"))
    assert saved and json.loads(saved[0].read_text())["frames"] == 20


def test_snapshot(tmp_path):
    src = VideoSource(str(EXAMPLES))
    app = App(src, headless=True, max_frames=1, snapshot_dir=tmp_path, results_dir=tmp_path)
    app.run()
    path = app.save_snapshot()
    assert path.exists()
    assert (tmp_path / "snapshots.csv").read_text().count("\n") == 2   


def test_cli_headless(tmp_path):
    code = main(["--source", str(EXAMPLES), "--words", str(EXAMPLES / "words.txt"),
                 "--headless", "--max-frames", "5", "--results", str(tmp_path)])
    assert code == 0


def test_cli_bad_source():
    assert main(["--source", "nope/missing.mp4", "--headless"]) == 1


def test_next_and_back_keys(tmp_path):
    src = VideoSource(str(EXAMPLES))
    app = App(src, headless=True, snapshot_dir=tmp_path, results_dir=tmp_path)
    app._step(); first = src.current_name
    app._step(); assert src.current_name == first    
    app._handle_key(ord("n")); app._step(); second = src.current_name
    assert second != first
    app._handle_key(ord("b")); app._step()
    assert src.current_name == first                   
