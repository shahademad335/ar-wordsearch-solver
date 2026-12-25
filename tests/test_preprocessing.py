import cv2
import numpy as np
import pytest

from ar_wordsearch.preprocessing import (
    DENOISE_METHODS,
    PreprocessConfig,
    Preprocessor,
    binarize,
    denoise,
    downscale,
    ink_iou,
    psnr,
    sharpness,
    to_full_coords,
)
from ar_wordsearch.synthetic import (
    add_gaussian_noise,
    add_motion_blur,
    add_salt_pepper,
    add_uneven_lighting,
    motion_blur_kernel,
)


@pytest.fixture
def page():
    img = np.full((360, 640), 235, np.uint8)
    for r in range(4):
        for c in range(8):
            cv2.putText(img, "AB"[(r + c) % 2], (20 + c * 75, 70 + r * 85),
                        cv2.FONT_HERSHEY_SIMPLEX, 2.0, 20, 5)
    return img


def test_downscale_and_back(page):
    big = cv2.resize(page, (1280, 720))
    small, scale = downscale(big, 640)
    assert small.shape == (360, 640) and scale == pytest.approx(0.5)
    pt = to_full_coords([[100, 50]], scale)
    assert pt.tolist() == [[200.0, 100.0]]


def test_downscale_never_upscales(page):
    small, scale = downscale(page, 2000)
    assert small is page and scale == 1.0


def test_psnr():
    a = np.full((10, 10), 100, np.uint8)
    assert psnr(a, a) == float("inf")
    b = a.copy(); b[0, 0] = 110            
    assert psnr(a, b) == pytest.approx(10 * np.log10(255 ** 2), rel=1e-6)
    assert np.isclose(psnr(a, b), cv2.PSNR(a, b))


@pytest.mark.parametrize("method", DENOISE_METHODS)
def test_denoise_keeps_shape_and_improves_psnr(page, method):
    noisy = add_gaussian_noise(page, 25)
    out = denoise(noisy, method)
    assert out.shape == page.shape and out.dtype == np.uint8
    if method != "none":
        assert psnr(page, out) > psnr(page, noisy)


def test_median_best_on_salt_pepper(page):
    noisy = add_salt_pepper(page, 0.05)
    scores = {m: psnr(page, denoise(noisy, m)) for m in ("gaussian", "median")}
    assert scores["median"] > scores["gaussian"]


def test_binarize_ink_is_white(page):
    for method in ("otsu", "adaptive"):
        b = binarize(page, method)
        assert set(np.unique(b)) <= {0, 255}
        assert (b > 0).mean() < 0.5            


def test_adaptive_beats_otsu_under_uneven_lighting(page):
    gt = binarize(page, "otsu")
    lit = add_uneven_lighting(page, gradient=0.7, shadow=0.6)
    assert ink_iou(gt, binarize(lit, "adaptive", 51, 12)) > ink_iou(gt, binarize(lit, "otsu"))


def test_motion_blur_kernel_and_sharpness(page):
    k = motion_blur_kernel(15, 30)
    assert k.sum() == pytest.approx(1.0, abs=1e-5)
    s0 = sharpness(page)
    s1 = sharpness(add_motion_blur(page, 9))
    s2 = sharpness(add_motion_blur(page, 25))
    assert s0 > s1 > s2


def test_inputs_are_not_modified(page):
    before = page.copy()
    add_gaussian_noise(page, 20); add_salt_pepper(page, 0.1)
    add_motion_blur(page, 9); add_uneven_lighting(page)
    assert np.array_equal(page, before)


def test_preprocessor_outputs(page):
    frame = cv2.cvtColor(cv2.resize(page, (1280, 720)), cv2.COLOR_GRAY2BGR)
    res = Preprocessor(PreprocessConfig(detect_width=640)).process(frame)
    assert res.gray.shape == (720, 1280)
    assert res.small_gray.shape == (360, 640)
    assert res.small_binary.shape == (360, 640)
    assert res.scale == pytest.approx(0.5)
    assert res.frame is frame               
