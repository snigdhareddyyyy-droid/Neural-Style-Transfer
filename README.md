# Mask-Guided Neural Style Transfer

Repaint a photo in the style of an artwork, or use a mask to blend two styles in one image. Built with TensorFlow and a pre-trained VGG-19 network.

| Photo | Artwork | Result |
|---|---|---|
| <img src="dataset/paris.jpg" width="260" alt="Paris skyline photo"> | <img src="dataset/starry_night.jpg" width="220" alt="The Starry Night by Van Gogh"> | <img src="result/ratio_10e-3.png" width="260" alt="Paris skyline with Starry Night brushstrokes"> |

Course project for CS663 (Digital Image Processing) by Ananya Latchupatula and Snigdha Reddy.

**Contents:** [Concept](#concept) · [Architecture](#architecture) · [Results](#results) · [Setup](#setup) · [Usage](#usage)

## Concept

Neural style transfer combines the **content** of one image (what is in it and where) with the **style** of another (its colors, textures and brushstrokes).

A network trained to recognize objects, such as VGG-19, already separates the two:

- **Content** is in the deeper layers. They respond to shapes and their arrangement, and ignore exact pixel values.
- **Style** is in how strongly the features of a layer occur *together*. A **Gram matrix** records these correlations and discards position, so it describes texture without describing layout.

No network is trained here. VGG-19 stays frozen and only measures images. The thing being optimized is **the output image itself**: starting from the photo, its pixels are adjusted step by step until its content matches the photo and its style matches the artwork.

### What this project adds

The starting point is the method of [Gatys et al. (2016)](#reference), which applies one style to the whole image. This project adds:

| Addition | Why |
|---|---|
| **Two styles with a mask** | Applies a different style to each part of the image |
| **Area-based normalization** | Keeps a style from fading when it covers only a small region |
| **Feathered mask edges** | Avoids a hard line where two styles meet |
| **SSIM loss** | Protects the edges and structure of the photo |
| **Fading noise reduction** | Smooths early noise, then lets fine texture form |
| **Histogram matching** | Restores the photo's original colors at the end |

## Architecture

```mermaid
flowchart TD
    P[Photo] --> V[VGG-19, frozen]
    A[Style A] --> V
    B[Style B, optional] --> V
    G[Generated image, starts as the photo] --> V
    V --> C[Content loss]
    V --> S[Style loss]
    M[Feathered mask, optional] --> S
    P --> Q[SSIM loss]
    G --> Q
    G --> T[Total variation loss]
    C --> L[Weighted total loss]
    S --> L
    Q --> L
    T --> L
    L -->|Adam updates the pixels| G
    G -->|after the last step| H[Histogram matching]
    H --> R[Final image]
```

### 1. Feature extraction

Images are resized to 384 pixels high and passed through VGG-19 without its classifier layers.

| Used for | VGG-19 layer | Weight within the style loss |
|---|---|---|
| Content | `block5_conv2` | – |
| Style | `block1_conv1` | 0.2 |
| Style | `block2_conv1` | 0.4 |
| Style | `block3_conv1` | 1.0 |
| Style | `block4_conv1` | 0.8 |
| Style | `block5_conv1` | 0.3 |

The middle layers count most because they capture brushstrokes rather than pixel noise.

### 2. Loss

$$L = \alpha L_{content} + \beta L_{style} + 0.6\,L_{SSIM} + \lambda_{TV} L_{TV}$$

| Term | What it measures | Weight during the run |
|---|---|---|
| Content | Difference between the features of the photo and the output | Constant, α = 0.0008 |
| Style | Difference between the Gram matrices of the artwork and the output | Rises to β = 0.8 |
| SSIM | Loss of structural similarity to the photo | Constant, 0.6 |
| Total variation | Noise between neighboring pixels | Falls to 0 |

### 3. Two-style blending

The mask is blurred and resized to fit each style layer. It splits the features `F` into two streams: `F × mask` is compared with style A, and `F × (1 − mask)` with style B.

The standard style loss divides by the area of the whole image. For a style covering a small region, that makes the loss almost vanish. Here, each stream is divided by the area it actually covers, `M_active`:

$$L_{layer} = \frac{1}{4 N^2 M_{active}^2} \sum_{i,j} (G_{ij} - A_{ij})^2$$

`N` is the number of feature channels, and `G` and `A` are the Gram matrices of the output and the artwork.

### 4. Optimization

Adam updates the pixels with a learning rate that starts at 8.0 and slowly decays. Starting from the photo rather than random noise keeps objects in place.

## Results

These images come from the original course submission. The two-style image was made before area-based normalization was corrected in the code, so a new run will look slightly different.

### Two styles in one image

Abstraction is applied inside the white area of the mask, and feathers in the black area.

| Photo | Mask |
|---|---|
| <img src="dataset/gentlecat.png" width="380" alt="Sleeping cat wearing a hat"> | <img src="masks/mask.png" width="380" alt="Mask, white at the top and black at the bottom"> |

| Style A: abstraction | Style B: feathers |
|---|---|
| <img src="dataset/abstraction.jpg" height="240" alt="Abstract painting"> | <img src="dataset/feathers.jpg" height="240" alt="Watercolor feathers"> |

<img src="result/two_style_set/result_300_cw0.0008_sw0.8.png" width="560" alt="Cat stylized with two styles">

The hat and wall pick up blocky patches of color, while the paws and sofa pick up fine feather-like lines. There is no visible seam between them.

### Content and style balance

The ratio α/β sets how much of the photo is kept. A lower ratio gives a stronger style.

| 10e-2 | 10e-3 | 10e-4 |
|---|---|---|
| <img src="result/ratio_10e-2.png" width="270" alt="Ratio 10e-2"> | <img src="result/ratio_10e-3.png" width="270" alt="Ratio 10e-3"> | <img src="result/ratio_10e-4.png" width="270" alt="Ratio 10e-4"> |

The swirls in the sky become larger and the yellows stronger as the ratio falls, but the skyline stays recognizable throughout.

### Number of style layers

| 1 layer | 3 layers | 5 layers |
|---|---|---|
| <img src="result/style_1layer_10e-3.png" width="270" alt="One style layer"> | <img src="result/style_3layers_10e-3.png" width="270" alt="Three style layers"> | <img src="result/ratio_10e-3.png" width="270" alt="Five style layers"> |

One layer barely changes the photo. Adding deeper layers brings in the larger brushstrokes.

### Choice of content layer

| Block 3 | Block 5 |
|---|---|
| <img src="result/content_block3_conv_10e-3.png" width="380" alt="Content from block 3"> | <img src="result/ratio_10e-3.png" width="380" alt="Content from block 5"> |

Matching content at block 3 holds on to so much detail that little style comes through. Block 5 leaves room for the style, so it is the default.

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

## Tests

```bash
pip install pytest
python -m pytest tests
```

## Reference

L. A. Gatys, A. S. Ecker, M. Bethge, *Image Style Transfer Using Convolutional Neural Networks*, CVPR 2016.
