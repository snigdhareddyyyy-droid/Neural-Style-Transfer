"""Fast checks that need neither the VGG19 weights nor a long run."""
import os
import sys

import numpy as np
import pytest
import tensorflow as tf
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import main

MASK = os.path.join(main.PROJECT_DIR, "masks", "mask.png")
FEATHERS = os.path.join(main.PROJECT_DIR, "dataset", "feathers.jpg")


def features(seed):
    rng = np.random.default_rng(seed)
    return {name: tf.constant(rng.random((1, 8, 8, 4)), tf.float32) for name in main.STYLE_LAYER_NAMES}


def test_default_images_exist():
    args = main.parse_args([])
    assert os.path.isfile(args.content) and os.path.isfile(args.style)


def test_two_style_flags_are_parsed():
    args = main.parse_args(["--two-styles", "--styleA", FEATHERS, "--styleB", FEATHERS, "--boundary-mask", MASK])
    assert args.two_styles and args.style == FEATHERS


@pytest.mark.parametrize("argv", [
    ["--two-styles"],
    ["--styleB", FEATHERS],
    ["--content", "missing.png"],
    ["--iters", "0"],
    ["--mask", MASK, "--two-styles", "--styleB", FEATHERS, "--boundary-mask", MASK],
])
def test_bad_arguments_are_rejected(argv):
    with pytest.raises(SystemExit):
        main.parse_args(argv)


def test_full_mask_matches_single_style_loss():
    a, b, comb = features(0), features(1), features(2)
    mixed = main.compute_style_loss_mixed(a, b, comb, 64 * 64, tf.ones((1, 64, 64, 1)))
    single = main.compute_style_loss_weighted(a, comb, 64 * 64)
    assert float(mixed) == pytest.approx(float(single), rel=1e-5)


def test_style_loss_is_normalised_by_active_area():
    a, comb = features(0), features(2)
    mask = np.zeros((1, 64, 64, 1), "float32")
    mask[:, :16, :16] = 1.0  # 1/16 of the image
    # Style B equals the generated image, so only the masked side contributes.
    mixed = main.compute_style_loss_mixed(a, comb, comb, 64 * 64, tf.constant(mask))

    total_w = sum(main.LAYER_WEIGHTS.values())
    expected = 0.0
    for name in main.STYLE_LAYER_NAMES:
        m = main.resize_mask_to_feature(tf.constant(mask), (8, 8))[0]
        expected += main.LAYER_WEIGHTS[name] * main.style_loss(a[name][0] * m, comb[name][0] * m, 16.0 * 16.0)
    assert float(mixed) == pytest.approx(float(expected) / total_w, rel=1e-5)


def test_montage_keeps_given_order(tmp_path):
    files = []
    for step, color in ((50, (255, 0, 0)), (100, (0, 255, 0))):
        f = tmp_path / f"generated_at_iter_{step}.png"
        Image.new("RGB", (8, 8), color).save(f)
        files.append(str(f))
    out = main.make_progress_montage(files, grid_size=2, thumb_size=(8, 8), out_path=str(tmp_path / "progress.png"))
    grid = Image.open(out)
    assert grid.getpixel((4, 4)) == (255, 0, 0)
    assert grid.getpixel((12, 4)) == (0, 255, 0)
