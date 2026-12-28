# Mask-Guided Neural Style Transfer

Repaint a photo in the style of an artwork, or blend two styles in one image using a mask.
Built on VGG-19 features and the approach of Gatys et al. (2016).

Course project for CS663 (Digital Image Processing) by Ananya Latchupatula and Snigdha Reddy.

| Content | Style | Result |
|---|---|---|
| <img src="dataset/paris.jpg" width="260"> | <img src="dataset/starry_night.jpg" width="220"> | <img src="result/ratio_10e-3.png" width="260"> |

**Two styles, one image:** abstraction inside the mask (white), feathers outside it.

| Content | Mask | Result |
|---|---|---|
| <img src="dataset/gentlecat.png" width="260"> | <img src="masks/mask.png" width="260"> | <img src="result/two_style_set/result_300_cw0.0008_sw0.8.png" width="260"> |

The images in `result/` come from the original course submission.

## Setup

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

The first run downloads the VGG-19 weights (about 80 MB).

## Usage

Results are saved in `outputs/`. Add `--quick` to any command for a fast preview.

**One style**

```bash
python main.py --content dataset/paris.jpg --style dataset/starry_night.jpg --iters 300
```

**Two styles split by a mask** (white = style A, black = style B)

```bash
python main.py --two-styles --content dataset/gentlecat.png --styleA dataset/abstraction.jpg --styleB dataset/feathers.jpg --boundary-mask masks/mask.png --iters 300
```

**Extra detail in one region:** stylizes the whole image, then refines the white area of the mask

```bash
python main.py --content dataset/gentlecat.png --style dataset/abstraction.jpg --mask masks/mask.png
```

| Option | Default | Effect |
|---|---|---|
| `--style-weight` | `0.8` | Higher is more abstract |
| `--content-weight` | `0.0008` | Higher stays closer to the photo |
| `--init` | `content` | Start from `content`, `style` or `random` noise |
| `--boundary-feather` | `20` | Softness of the border between two styles |
| `--show-progress` | off | Save a montage of intermediate images |

Run `python main.py --help` for the full list.

## How it works

The output image itself is optimized with Adam to minimize four losses:

- **Content:** distance between `block5_conv2` features.
- **Style:** distance between Gram matrices at five VGG layers, weighted toward `block3_conv1`. Its weight ramps up during the run.
- **SSIM:** keeps edges and structure close to the photo.
- **Total variation:** suppresses noise, and fades out so fine texture can form.

In two-style mode, a feathered mask splits the features into two streams. Each style loss is normalized by its own active area, so a style covering a small region is not drowned out. In the one-style and two-style modes, histogram matching then restores the photo's original colors.

## Tests

```bash
pip install pytest
python -m pytest tests
```

## Reference

L. A. Gatys, A. S. Ecker, M. Bethge, *Image Style Transfer Using Convolutional Neural Networks*, CVPR 2016.
