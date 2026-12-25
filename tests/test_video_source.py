from pathlib import Path

import cv2
import numpy as np
import pytest

from ar_wordsearch.video_source import KIND_IMAGES, KIND_VIDEO, VideoSource


def _write_images(folder: Path, n: int = 3):
    for i in range(n):
        img = np.full((40, 60, 3), i * 50, np.uint8)
        cv2.imwrite(str(folder / f"img{i + 1}.png"), img)


def test_image_folder_reads_in_order_and_loops(tmp_path):
    _write_images(tmp_path, 3)
    (tmp_path / "notes.txt").write_text("ignore me")
    src = VideoSource(str(tmp_path), loop=True)
    assert src.kind == KIND_IMAGES and src.is_static and len(src) == 3
    values = [int(src.read()[1][0, 0, 0]) for _ in range(4)]
    assert values == [0, 50, 100, 0]          


def test_image_folder_without_loop_ends(tmp_path):
    _write_images(tmp_path, 2)
    src = VideoSource(str(tmp_path), loop=False)
    assert src.read()[0] and src.read()[0]
    ok, frame = src.read()
    assert not ok and frame is None


def test_natural_sort(tmp_path):
    for name in ["img10.png", "img2.png", "img1.png"]:
        cv2.imwrite(str(tmp_path / name), np.zeros((5, 5, 3), np.uint8))
    src = VideoSource(str(tmp_path), loop=False)
    names = []
    while src.read()[0]:
        names.append(src.current_name)
    assert names == ["img1.png", "img2.png", "img10.png"]


def test_previous_image(tmp_path):
    _write_images(tmp_path, 3)
    src = VideoSource(str(tmp_path))
    src.read(); src.read()                    
    ok, frame = src.previous()
    assert ok and int(frame[0, 0, 0]) == 0    

def test_single_image_file(tmp_path):
    _write_images(tmp_path, 1)
    src = VideoSource(str(tmp_path / "img1.png"))
    ok, frame = src.read()
    assert ok and frame.shape == (40, 60, 3)


def test_video_file_and_iteration(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (64, 48))
    if not writer.isOpened():
        pytest.skip("No video writer available in this OpenCV build")
    for i in range(5):
        writer.write(np.full((48, 64, 3), i * 40, np.uint8))
    writer.release()

    with VideoSource(str(path), loop=False) as src:
        assert src.kind == KIND_VIDEO
        frames = list(src)
    assert len(frames) == 5 and frames[0].shape == (48, 64, 3)


def test_missing_source_raises():
    with pytest.raises(FileNotFoundError):
        VideoSource("does/not/exist.mp4")


def test_empty_folder_raises(tmp_path):
    with pytest.raises(ValueError):
        VideoSource(str(tmp_path))
