from typing import Optional, Literal
from pathlib import Path
import numpy as np
from matplotlib import colormaps
import cv2

def save_image(filename: str | Path, image: np.ndarray) -> None:
    image = (image * 255 + 0.5).clip(0, 255).astype(np.uint8)
    # image = (np.clip(image, 0, 1) * 255).astype(np.uint8)
    if image.ndim == 2:
        image = image[..., None]
    assert image.ndim == 3, f"error shape: {image.shape}"
    if image.shape[-1] == 4:
        image = cv2.cvtColor(image, cv2.COLOR_RGBA2BGRA)
    elif image.shape[-1] == 3:
        image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)
    elif image.shape[-1] == 1:
        image = np.repeat(image, 3, -1)
    else:
        raise ValueError(f"error shape: {image.shape}")
    cv2.imwrite(str(filename), image)


def weighted_percentile(x, w, ps, assume_sorted=False):
    """Compute the weighted percentile(s) of a single vector."""
    x = x.reshape([-1])
    w = w.reshape([-1])
    if not assume_sorted:
        sortidx = np.argsort(x)
        x, w = x[sortidx], w[sortidx]
    acc_w = np.cumsum(w)
    return np.interp(np.array(ps) * (acc_w[-1] / 100), acc_w, x)

def matte(vis, acc, dark=0.8, light=1.0, width=8):
    """Set non-accumulated pixels to a Photoshop-esque checker pattern."""
    bg_mask = np.logical_xor(
        (np.arange(acc.shape[0]) % (2 * width) // width)[:, None],
        (np.arange(acc.shape[1]) % (2 * width) // width)[None, :])
    bg = np.where(bg_mask, light, dark)
    return vis * acc[:, :, None] + (bg * (1 - acc))[:, :, None]

def visualize_cmap(value: np.ndarray,
                   weight: np.ndarray,
                   minval: Optional[float] = None,
                   maxval: Optional[float] = None,
                   percentile: float = 99.,
                   colormap = colormaps["turbo"],
                   curve_fn = lambda x: x,
                   modulus = None,
                   matte_background: bool = True):
    # Identify the values that bound the middle of `value' according to `weight`.
    minval_auto, maxval_auto = weighted_percentile(
        value, weight, [50 - percentile / 2, 50 + percentile / 2]
    )
    # If `minval` or `maxval` are None, use the automatically-computed bounds above.
    eps = np.finfo(np.float32).eps
    minval = minval or (minval_auto - eps)
    maxval = maxval or (maxval_auto + eps)

    # Curve all values.
    value, minval, maxval = curve_fn(value), curve_fn(minval), curve_fn(maxval)

    # Wrap the values around if requested. Otherwise, just scale to [0, 1].
    value = np.mod(value, modulus) / modulus if modulus else np.nan_to_num(
        np.clip((value - np.minimum(minval, maxval)) / np.abs(maxval - minval), 0, 1)
    )
    colorized = colormap(value)[..., :3] if colormap else value
    assert len(colorized.shape) == 3 and colorized.shape[-1] == 3, \
        f"value must have 3 dims with 3 channels in the last dim but has shape {colorized.shape}"

    return matte(colorized, weight) if matte_background else colorized
