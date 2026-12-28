#!/usr/bin/env python3

import os
os.environ["CUDA_VISIBLE_DEVICES"] = ""
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

import argparse
import time
import math
import glob
import numpy as np
from PIL import Image, ImageFilter
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras.applications import vgg19
from tensorflow.image import ssim
try:
    from skimage.exposure import match_histograms
    SKIMAGE = True
except Exception:
    SKIMAGE = False

RESIZE_HEIGHT = 384
NUM_ITER = 200            
CONTENT_WEIGHT = 8e-4
STYLE_WEIGHT = 8e-1
CONTENT_LAYER_NAME = "block5_conv2"
STYLE_LAYER_NAMES = [
    "block1_conv1",
    "block2_conv1",
    "block3_conv1",
    "block4_conv1",
    "block5_conv1",
]
LAYER_WEIGHTS = {
    "block1_conv1": 0.2,
    "block2_conv1": 0.4,
    "block3_conv1": 1.0,
    "block4_conv1": 0.8,
    "block5_conv1": 0.3,
}
SAVE_EVERY_DEFAULT = 100
PROGRESS_GRID_DEFAULT = 3 

FALLBACK_UPLOADED_CONTENT = "/mnt/data/ee68c70c-379c-4e92-bceb-c320aa3db861.png"

def get_result_image_size(image_path, result_height):
    image_width, image_height = keras.preprocessing.image.load_img(image_path).size
    result_width = int(image_width * result_height / image_height)
    return result_height, result_width

def preprocess_image(image_path, target_height, target_width):
    img = keras.preprocessing.image.load_img(image_path, target_size=(target_height, target_width))
    arr = keras.preprocessing.image.img_to_array(img).astype("float32")
    arr = np.expand_dims(arr, axis=0)
    arr = vgg19.preprocess_input(arr)
    return tf.convert_to_tensor(arr, dtype=tf.float32)

def deprocess_image(tensor, result_height, result_width):
    tensor = tensor.numpy()
    tensor = tensor.reshape((result_height, result_width, 3))
    tensor[:, :, 0] += 103.939
    tensor[:, :, 1] += 116.779
    tensor[:, :, 2] += 123.680
    tensor = tensor[:, :, ::-1]
    return np.clip(tensor, 0, 255).astype("uint8")

def save_result(generated_image, result_height, result_width, name):
    img = deprocess_image(generated_image, result_height, result_width)
    os.makedirs(os.path.dirname(name), exist_ok=True)
    Image.fromarray(img).save(name)

def color_preserve_final_and_save(generated_image, result_height, result_width, out_path, content_path=None):
    gen = deprocess_image(generated_image, result_height, result_width)
    gen_pil = Image.fromarray(gen).convert("RGB")
    if content_path and os.path.exists(content_path):
        content_pil = Image.open(content_path).convert("RGB").resize((result_width, result_height), Image.LANCZOS)
        if SKIMAGE:
            matched = match_histograms(np.array(gen_pil), np.array(content_pil))
            matched = np.clip(matched, 0, 255).astype("uint8")
            Image.fromarray(matched).save(out_path)
            return out_path
        else:
            gen_np = np.array(gen_pil).astype(np.float32)
            cont_np = np.array(content_pil).astype(np.float32)
            for c in range(3):
                g = gen_np[:,:,c]; t = cont_np[:,:,c]
                gm, gs = g.mean(), g.std()
                tm, ts = t.mean(), t.std()
                if gs < 1e-6: gs = 1.0
                gen_np[:,:,c] = (g - gm) * (ts / gs) + tm
            gen_np = np.clip(gen_np, 0, 255).astype("uint8")
            Image.fromarray(gen_np).save(out_path)
            return out_path
    else:
        Image.fromarray(gen).save(out_path)
        return out_path

def get_model():
    model = vgg19.VGG19(weights='imagenet', include_top=False)
    outputs_dict = {layer.name: layer.output for layer in model.layers}
    return keras.Model(inputs=model.inputs, outputs=outputs_dict)

def get_optimizer():
    return keras.optimizers.Adam(
        keras.optimizers.schedules.ExponentialDecay(
            initial_learning_rate=8.0, decay_steps=445, decay_rate=0.98
        )
    )

def gram_matrix(x):
    # x: H x W x C
    x = tf.transpose(x, (2, 0, 1))
    features = tf.reshape(x, (tf.shape(x)[0], -1))
    gram = tf.matmul(features, tf.transpose(features))
    return gram

def style_loss(style_features, combination_features, combination_size):
    S = gram_matrix(style_features)
    C = gram_matrix(combination_features)
    channels = tf.cast(tf.shape(style_features)[2], tf.float32)
    return tf.reduce_sum(tf.square(S - C)) / (4.0 * (channels ** 2) * (combination_size ** 2))

def compute_content_loss(content_features, combination_features):
    original_image = content_features[CONTENT_LAYER_NAME]
    generated_image = combination_features[CONTENT_LAYER_NAME]
    return tf.reduce_sum(tf.square(generated_image - original_image)) / 2.0

def compute_style_loss(style_features, combination_features, combination_size):
    loss_style = 0.0
    for layer_name in STYLE_LAYER_NAMES:
        style_feature = style_features[layer_name][0]
        combination_feature = combination_features[layer_name][0]
        loss_style += style_loss(style_feature, combination_feature, combination_size) / len(STYLE_LAYER_NAMES)
    return loss_style

def compute_style_loss_weighted(style_features, comb_features, comb_size):
    loss_style = 0.0
    for layer_name in STYLE_LAYER_NAMES:
        style_feature = style_features[layer_name][0]
        comb_feature = comb_features[layer_name][0]
        base = style_loss(style_feature, comb_feature, comb_size)
        w = LAYER_WEIGHTS.get(layer_name, 1.0)
        loss_style += w * base
    total_w = sum(LAYER_WEIGHTS.get(l,1.0) for l in STYLE_LAYER_NAMES)
    return loss_style / (total_w + 1e-12)
def resize_mask_to_feature(mask_tensor, feat_shape):
    """Resize mask_tensor (1,H,W,1) to feature spatial shape (h_feat, w_feat) as (1,h_feat,w_feat,1)."""
    h_feat, w_feat = feat_shape
    resized = tf.image.resize(mask_tensor, (h_feat, w_feat), method='bilinear')
    return resized  # shape (1, h_feat, w_feat, 1)

def style_loss_raw(style_features, combination_features):
    """Calculates the raw squared Gram Matrix distance (S-C)^2 before normalization."""
    S = gram_matrix(style_features)
    C = gram_matrix(combination_features)
    return tf.reduce_sum(tf.square(S - C))

def compute_style_loss_mixed(styleA_feats, styleB_feats, comb_feats, comb_size, mask_tensor):
    loss_style = 0.0
    for layer_name in STYLE_LAYER_NAMES:
        styleA_f = styleA_feats[layer_name][0]   # (Hf,Wf,C)
        styleB_f = styleB_feats[layer_name][0]
        comb_f   = comb_feats[layer_name][0]

        h_feat = tf.shape(styleA_f)[0]
        w_feat = tf.shape(styleA_f)[1]

        # (1,hf,wf,1)
        m_feat = resize_mask_to_feature(mask_tensor, (h_feat, w_feat))
        # make (hf,wf,1) for broadcasting
        m_feat3 = tf.reshape(m_feat, (h_feat, w_feat, 1))

        # masked features
        styleA_masked = styleA_f * m_feat3
        styleB_masked = styleB_f * (1.0 - m_feat3)
        combA_masked   = comb_f   * m_feat3
        combB_masked   = comb_f   * (1.0 - m_feat3)

        baseA = style_loss(styleA_masked, combA_masked, comb_size)
        baseB = style_loss(styleB_masked, combB_masked, comb_size)

        w = LAYER_WEIGHTS.get(layer_name, 1.0)
        loss_style += w * (baseA + baseB)

    total_w = sum(LAYER_WEIGHTS.get(l,1.0) for l in STYLE_LAYER_NAMES)
    return loss_style / (total_w + 1e-12)

def total_variation_loss(x):
    a = tf.square(x[:, :-1, :-1, :] - x[:, 1:, :-1, :])
    b = tf.square(x[:, :-1, :-1, :] - x[:, :-1, 1:, :])
    return tf.reduce_sum(tf.pow(a + b, 1.25))

def ssim_loss(content_tensor, generated_tensor):
    def to_unit(x):
        x = x + tf.constant([103.939, 116.779, 123.68])[None, None, None, :]
        x = x[..., ::-1]  # BGR->RGB
        x = x / 255.0
        return x
    c = to_unit(content_tensor)
    g = to_unit(generated_tensor)
    return tf.reduce_mean(1.0 - tf.image.ssim(c, g, max_val=1.0))

def adaptive_tv(generated, iter_idx, total_iters, base_tv=1e-5):
    decay = 1.0 - (iter_idx / float(max(1, total_iters)))
    factor = decay ** 0.6
    return base_tv * factor * total_variation_loss(generated)

def compute_loss(feature_extractor, combination_image, content_features, style_features,
                 iter_idx=None, total_iters=None, styleB_features=None, mask_tensor=None):
    combination_features = feature_extractor(combination_image)

    # content loss
    loss_content = compute_content_loss(content_features, combination_features)

    # adaptive style weight schedule
    if iter_idx is not None and total_iters is not None and total_iters > 0:
        ramp = (iter_idx / float(total_iters)) ** 0.8
        style_w = STYLE_WEIGHT * ramp
    else:
        style_w = STYLE_WEIGHT

    # style loss: normal single-style or mixed two-style using mask
    if styleB_features is not None and mask_tensor is not None:
        loss_style = compute_style_loss_mixed(style_features, styleB_features, combination_features,
                                              combination_image.shape[1] * combination_image.shape[2],
                                              mask_tensor)
    else:
        loss_style = compute_style_loss_weighted(style_features, combination_features,
                                                 combination_image.shape[1] * combination_image.shape[2])

    loss_ssim = ssim_loss(_CONTENT_TENSOR_GLOBAL, combination_image) if '_CONTENT_TENSOR_GLOBAL' in globals() else 0.0

    loss_tv = adaptive_tv(combination_image, iter_idx if iter_idx is not None else 0,
                          total_iters if total_iters is not None else 1, base_tv=1e-5)

    return CONTENT_WEIGHT * loss_content + style_w * loss_style + 0.6 * loss_ssim + loss_tv

def make_progress_montage(intermediate_pattern, grid_size=3, thumb_size=(256,256), out_path="result/progress.png"):
    files = sorted(glob.glob(intermediate_pattern))
    if not files:
        return None
    n = grid_size * grid_size
    files = files[-n:]
    imgs = []
    for f in files:
        try:
            im = Image.open(f).convert("RGB").resize(thumb_size, Image.LANCZOS)
            imgs.append(im)
        except Exception:
            continue
    if not imgs:
        return None
    cols = grid_size
    rows = math.ceil(len(imgs) / cols)
    W = thumb_size[0] * cols
    H = thumb_size[1] * rows
    grid = Image.new("RGB", (W, H), color=(0,0,0))
    for idx, im in enumerate(imgs):
        x = (idx % cols) * thumb_size[0]
        y = (idx // cols) * thumb_size[1]
        grid.paste(im, (x, y))
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    grid.save(out_path)
    return out_path

def format_time(seconds):
    seconds = int(seconds)
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h}h{m:02d}m{s:02d}s"
    if m > 0:
        return f"{m}m{s:02d}s"
    return f"{s}s"

def run_optimization_on_tensors(feature_extractor, generated_var, content_features, style_features,
                                optimizer, iters, print_every=10, save_every=0, result_height=None, result_width=None,
                                save_prefix=None, show_progress=False, progress_grid=3,
                                styleB_features=None, mask_tensor=None):

    start_time = time.time()

    for i in range(1, iters + 1):

        with tf.GradientTape() as tape:
            loss = compute_loss(
                feature_extractor,
                generated_var,
                content_features,
                style_features,
                iter_idx=i,
                total_iters=iters,
                styleB_features=styleB_features,
                mask_tensor=mask_tensor
            )

        grads = tape.gradient(loss, generated_var)
        grads = grads / (tf.math.reduce_std(grads) + 1e-8)

        optimizer.apply_gradients([(grads, generated_var)])
        generated_var.assign(tf.clip_by_value(generated_var, -150.0, 150.0))


        if i % print_every == 0 or i == iters:
            elapsed = time.time() - start_time
            avg_step = elapsed / i
            remaining = avg_step * (iters - i)

            percent = (i / iters) * 100
            bar_len = 30
            filled = int(percent / (100 / bar_len))
            bar = "[" + "#" * filled + "-" * (bar_len - filled) + "]"

            print(f"{bar} {i}/{iters} ({percent:.1f}%)  loss={float(loss):.4f}  "
                  f"elapsed={format_time(elapsed)}  eta={format_time(remaining)}",
                  flush=True)


        if save_every and (i % save_every == 0):
            if save_prefix and result_height and result_width:
                fname = os.path.join(save_prefix, f"generated_at_iter_{i}.png")
                save_result(generated_var, result_height, result_width, fname)
                print(f"    Saved intermediate -> {fname}", flush=True)

            # montage
            if show_progress and save_prefix:
                try:
                    montage_in = os.path.join(save_prefix, "generated_at_iter_*.png")
                    montage_out = os.path.join(save_prefix, "progress.png")
                    make_progress_montage(montage_in, grid_size=progress_grid, thumb_size=(256,256), out_path=montage_out)
                    print(f"    Updated progress montage -> {montage_out}", flush=True)
                except Exception as e:
                    print(f"    Warning: could not update progress montage: {e}", flush=True)


    if show_progress and save_prefix:
        try:
            montage_in = os.path.join(save_prefix, "generated_at_iter_*.png")
            montage_out = os.path.join(save_prefix, "progress.png")
            make_progress_montage(montage_in, grid_size=progress_grid, thumb_size=(256,256), out_path=montage_out)
            print(f"Final montage saved -> {montage_out}", flush=True)
        except Exception as e:
            print(f"Warning: could not update final montage: {e}", flush=True)

    return generated_var

def stylize_with_mask(content_path, style_path, mask_path, model, base_optimizer,
                      full_iters=200, region_iters=500, init="content", feather_radius=15,
                      result_height=None, result_width=None, output_dir="result", show_progress=False, progress_grid=3, save_every=50):
    os.makedirs(output_dir, exist_ok=True)

    content_tensor_full = preprocess_image(content_path, result_height, result_width)
    style_tensor_full   = preprocess_image(style_path, result_height, result_width)

    if init == "content":
        generated_full = tf.Variable(tf.identity(content_tensor_full))
    elif init == "style":
        generated_full = tf.Variable(tf.identity(style_tensor_full))
    else:
        generated_full = tf.Variable(tf.random.uniform(content_tensor_full.shape, dtype=tf.float32, minval=-20.0, maxval=20.0))

    print("Running quick full-image stylization (coarse)...", flush=True)
    content_features_full = model(content_tensor_full)
    style_features_full = model(style_tensor_full)
    generated_full = run_optimization_on_tensors(model, generated_full, content_features_full, style_features_full,
                                                 base_optimizer, full_iters, print_every=20,
                                                 result_height=result_height, result_width=result_width,
                                                 save_prefix=output_dir if save_every else None, save_every=save_every,
                                                 show_progress=show_progress, progress_grid=progress_grid)

    full_img_arr = deprocess_image(generated_full, result_height, result_width)
    full_pil = Image.fromarray(full_img_arr).convert("RGB")

    mask_pil = Image.open(mask_path).convert("L")
    mask_pil = mask_pil.resize((result_width, result_height), Image.NEAREST)
    mask_np = np.array(mask_pil)
    mask_bin = (mask_np > 128).astype(np.uint8) * 255

    if mask_bin.sum() == 0:
        print("Mask is empty — returning full-image stylization.", flush=True)
        out_path = os.path.join(output_dir, "mask_stylized_fullonly.png")
        full_pil.save(out_path)
        return out_path

    ys, xs = np.where(mask_bin > 0)
    y1, y2 = ys.min(), ys.max()
    x1, x2 = xs.min(), xs.max()
    pad = int(max(10, min(result_height, result_width) * 0.02))
    y1 = max(0, y1 - pad); y2 = min(result_height - 1, y2 + pad)
    x1 = max(0, x1 - pad); x2 = min(result_width - 1, x2 + pad)

    print(f"Mask bbox -> x:[{x1},{x2}] y:[{y1},{y2}]  (pad {pad})", flush=True)

    content_img = Image.open(content_path).convert("RGB").resize((result_width, result_height), Image.LANCZOS)
    style_img   = Image.open(style_path).convert("RGB").resize((result_width, result_height), Image.LANCZOS)
    crop_box = (x1, y1, x2 + 1, y2 + 1)
    content_crop = content_img.crop(crop_box)
    style_crop   = style_img.crop(crop_box)

    crop_w, crop_h = content_crop.size  # PIL size: (width, height)
    print(f"Cropped region size: {crop_w}x{crop_h}", flush=True)

    content_arr = np.expand_dims(np.array(content_crop).astype("float32"), axis=0)
    content_arr = vgg19.preprocess_input(content_arr)
    content_tensor_region = tf.convert_to_tensor(content_arr, dtype=tf.float32)

    style_arr = np.expand_dims(np.array(style_crop).astype("float32"), axis=0)
    style_arr = vgg19.preprocess_input(style_arr)
    style_tensor_region = tf.convert_to_tensor(style_arr, dtype=tf.float32)

    generated_region = tf.Variable(tf.identity(content_tensor_region))

    content_features_region = model(content_tensor_region)
    style_features_region = model(style_tensor_region)

    region_optimizer = get_optimizer()

    print("Running region stylization (high detail) on the cropped area...", flush=True)
    generated_region = run_optimization_on_tensors(model, generated_region,
                                                   content_features_region, style_features_region,
                                                   region_optimizer, region_iters, print_every=20,
                                                   result_height=crop_h, result_width=crop_w,
                                                   save_prefix=output_dir if save_every else None, save_every=save_every,
                                                   show_progress=show_progress, progress_grid=progress_grid)

    region_img_arr = deprocess_image(generated_region, crop_h, crop_w)
    region_pil = Image.fromarray(region_img_arr).convert("RGB")

    mask_crop = Image.fromarray(mask_bin).convert("L").crop(crop_box)
    if feather_radius > 0:
        mask_crop = mask_crop.filter(ImageFilter.GaussianBlur(radius=feather_radius))
    mask_crop = mask_crop.convert("L")

    full_pil.paste(region_pil, box=(x1, y1), mask=mask_crop)

    out_name = os.path.join(output_dir, "mask_stylized.png")
    full_pil.save(out_name)
    print(f"Saved mask-guided stylized image -> {out_name}", flush=True)
    return out_name

def load_boundary_mask(mask_path, target_h, target_w, feather=15):
    
    m = Image.open(mask_path).convert("L")

    if feather and feather > 0:
        m = m.filter(ImageFilter.GaussianBlur(radius=feather))

    m = m.resize((target_w, target_h), Image.LANCZOS)

    arr = np.array(m).astype("float32") / 255.0

    arr = np.expand_dims(arr, axis=(0, -1))  # shape -> (1, H, W, 1)

    return tf.convert_to_tensor(arr, dtype=tf.float32)


def run_style_transfer_cli(args):
    path = os.path.abspath(os.getcwd())
    dataset_dir = os.path.join(path, "dataset")
    os.makedirs(dataset_dir, exist_ok=True)
    content_fname = "gentlecat.png"
    style_fname = "abstraction.jpg"
    content_local_path = os.path.join(dataset_dir, content_fname)
    style_local_path = os.path.join(dataset_dir, style_fname)

    if os.path.exists(FALLBACK_UPLOADED_CONTENT):
        content_local_path = FALLBACK_UPLOADED_CONTENT


    result_height, result_width = get_result_image_size(content_local_path, RESIZE_HEIGHT)
    print("result resolution: (%d, %d)" % (result_height, result_width), flush=True)

    content_tensor = preprocess_image(content_local_path, result_height, result_width)
    style_tensor = preprocess_image(style_local_path, result_height, result_width)

    if args.init == "content":
        init_arr = tf.identity(content_tensor)
    else:
        init_arr = tf.random.uniform(style_tensor.shape, dtype=tf.float32, minval=-20.0, maxval=20.0)
    generated_image = tf.Variable(init_arr)

    model = get_model()
    optimizer = get_optimizer()

    content_features = model(content_tensor)
    style_features = model(style_tensor)
    styleB_features = None
    mask_tensor = None

    try:
        use_two = input("Enable two-style blending (mask inside=styleA, outside=styleB)? (y/N): ").strip().lower().startswith('y')
    except Exception:
        # non-interactive environment -> default to CLI flag
        use_two = getattr(args, "two_styles", False)

    if use_two:
        styleA_path = args.styleA if hasattr(args, "styleA") and args.styleA else style_local_path
        styleB_path = args.styleB if hasattr(args, "styleB") and args.styleB else input("Path to style B (outside mask): ").strip()

        if not styleB_path or not os.path.exists(styleB_path):
            raise FileNotFoundError("styleB path is required and must exist when using two-style mode.")

        if styleA_path != style_local_path:
            styleA_tensor = preprocess_image(styleA_path, result_height, result_width)
            style_features = model(styleA_tensor)  # override style_features to be styleA
        else:
            pass

        styleB_tensor = preprocess_image(styleB_path, result_height, result_width)
        styleB_features = model(styleB_tensor)

        bm_path = args.boundary_mask if hasattr(args, "boundary_mask") and args.boundary_mask else input("Path to boundary mask (white=inside styleA): ").strip()
        if not bm_path or not os.path.exists(bm_path):
            raise FileNotFoundError("boundary mask path is required for two-style mode and must exist.")

        mask_tensor = load_boundary_mask(bm_path, result_height, result_width, feather=getattr(args, "boundary_feather", 20))
        print("Two-style mode: styleA=%s styleB=%s mask=%s" % (styleA_path, styleB_path, bm_path))

    os.makedirs(args.output_dir, exist_ok=True)

    start_time = time.time()
    global _CONTENT_TENSOR_GLOBAL
    _CONTENT_TENSOR_GLOBAL = content_tensor  # content_tensor is VGG-preprocessed pixel tensor (1,H,W,3)

    generated_image = run_optimization_on_tensors(model, generated_image, content_features, style_features,
                                              optimizer, args.iters, print_every=args.print_every,
                                              save_every=args.save_every,
                                              result_height=result_height, result_width=result_width,
                                              save_prefix=args.output_dir if args.save_every else None,
                                              show_progress=args.show_progress, progress_grid=args.progress_grid,
                                              styleB_features=styleB_features, mask_tensor=mask_tensor)

    final_name = os.path.join(args.output_dir, f"result_{args.iters}_cw{CONTENT_WEIGHT}_sw{STYLE_WEIGHT}.png")
    color_preserve_final_and_save(generated_image, result_height, result_width, final_name, content_path=content_local_path)
    print(f"Done. Final result saved to: {final_name}", flush=True)
    if args.show_progress:
        print(f"Progress montage saved to: {os.path.join(args.output_dir, 'progress.png')}", flush=True)

def parse_args():
    p = argparse.ArgumentParser(description="Neural Style Transfer with optional mask-guided refinement and progress montage")
    p.add_argument("--iters", type=int, default=NUM_ITER, help="Number of optimization iterations for full run")
    p.add_argument("--output-dir", type=str, default="result", help="Directory to save generated images")
    p.add_argument("--save-every", type=int, default=SAVE_EVERY_DEFAULT, help="Save intermediate image every N iterations (0 to disable)")
    p.add_argument("--print-every", type=int, default=10, help="Print loss every N iterations")
    p.add_argument("--init", choices=["content", "random", "noise", "hybrid"], default="content",
                   help="Initialization for generated image")
    p.add_argument("--mask", type=str, default=None, help="Path to binary mask image (white=region to stylize)")
    p.add_argument("--region-iters", type=int, default=500, help="Iterations for the masked region (higher for better quality)")
    p.add_argument("--full-iters", type=int, default=200, help="Iterations for the full-image quick stylize (coarse)")
    p.add_argument("--feather", type=int, default=15, help="Feather radius (pixels) for mask blending")
    p.add_argument("--quick", action="store_true", help="Quick preview mode (low iters)")
    p.add_argument("--style-weight", type=float, default=STYLE_WEIGHT, help="Style weight (beta)")
    p.add_argument("--content-weight", type=float, default=CONTENT_WEIGHT, help="Content weight (alpha)")
    p.add_argument("--show-progress", action="store_true", help="Save & update a progress montage (result/progress.png) each time intermediate images are saved")
    p.add_argument("--progress-grid", type=int, default=PROGRESS_GRID_DEFAULT, help="Grid size N for NxN progress montage")

    p.add_argument("--two-styles", action="store_true", help="Enable two-style blending using a boundary mask")
    p.add_argument("--styleA", type=str, default=None, help="Path to style A image (inside mask). If omitted, CLI uses default style image.")
    p.add_argument("--styleB", type=str, default=None, help="Path to style B image (outside mask). Required when --two-styles is used.")
    p.add_argument("--boundary-mask", type=str, default=None, help="Path to a boundary mask (white=inside for styleA, black=outside for styleB)")
    p.add_argument("--boundary-feather", type=int, default=20, help="Feather radius (pixels) to smooth the mask boundary")

    return p.parse_args()

if __name__ == "__main__":
    args = parse_args()

    if args.quick:
        args.iters = 50
        args.full_iters = 50
        args.region_iters = 150
        args.save_every = max(10, args.save_every)

    STYLE_WEIGHT = args.style_weight
    CONTENT_WEIGHT = args.content_weight

    print("Starting Neural Style Transfer (patched). If running on CPU this may be slow.", flush=True)

    if args.mask:
        path = os.path.abspath(os.getcwd())
        dataset_dir = os.path.join(path, "dataset")
        os.makedirs(dataset_dir, exist_ok=True)
        content_fname = "gentlecat.jpg"
        content_local_path = os.path.join(dataset_dir, content_fname)
        
        result_height, result_width = get_result_image_size(content_local_path, RESIZE_HEIGHT)

        model = get_model()
        base_opt = get_optimizer()
        stylize_with_mask(
            content_path=content_local_path,
            style_path=os.path.join(dataset_dir, "abstraction.jpg"),
            mask_path=args.mask,
            model=model,
            base_optimizer=base_opt,
            full_iters=args.full_iters,
            region_iters=args.region_iters,
            init=args.init,
            feather_radius=args.feather,
            result_height=result_height,
            result_width=result_width,
            output_dir=args.output_dir,
            show_progress=args.show_progress,
            progress_grid=args.progress_grid,
            save_every=args.save_every
        )
    else:
        run_style_transfer_cli(args)