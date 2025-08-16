import numpy as np
import cv2
import matplotlib.pyplot as plt
# ---------- helpers: kernel builders ----------

def mean_kernel(ksize: int = 3) -> np.ndarray:
    """
    Returns a ksize×ksize mean (box) kernel normalized to sum=1.
    ksize must be odd.
    """
    if ksize % 2 == 0 or ksize < 1:
        raise ValueError("ksize must be a positive odd integer")
    k = np.full((ksize, ksize), 1.0 / (ksize * ksize), dtype=np.float32)
    return k

def gaussian_kernel(ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    """
    Returns a ksize×ksize 2D Gaussian kernel (weighted) normalized to sum=1.
    ksize must be odd; sigma > 0.
    """
    if ksize % 2 == 0 or ksize < 1:
        raise ValueError("ksize must be a positive odd integer")
    if sigma <= 0:
        raise ValueError("sigma must be > 0")
    rad = ksize // 2
    ax = np.arange(-rad, rad + 1, dtype=np.float32)
    xx, yy = np.meshgrid(ax, ax, indexing="xy")
    g = np.exp(-(xx**2 + yy**2) / (2.0 * sigma**2))
    g /= g.sum()  # normalize to sum=1
    return g.astype(np.float32)

# ---------- helper: manual zero padding ----------

# --- precise 2D zero padding (handles non-square kernels) ---
def zero_pad2d(img_u8: np.ndarray, pad_h: int, pad_w: int) -> np.ndarray:
    """
    Pads a 2D uint8 image with zeros (top/bottom = pad_h, left/right = pad_w).
    Returns float32 for accurate convolution math.
    """
    if pad_h < 0 or pad_w < 0:
        raise ValueError("pad_h and pad_w must be >= 0")
    H, W = img_u8.shape
    out = np.zeros((H + 2*pad_h, W + 2*pad_w), dtype=np.float32)
    out[pad_h:pad_h+H, pad_w:pad_w+W] = img_u8.astype(np.float32)
    return out


# ---------- main API: my_imfilter ----------
def my_imfilter(s: np.ndarray, filt) -> np.ndarray:
    """
    r = my_imfilter(s, filter)

    Applies a custom 2D filter to a grayscale 256×256 image using manual
    zero padding and direct correlation (no kernel flip). Output keeps the
    raw float32 values (negatives allowed) — no clipping.

    Parameters
    ----------
    s : np.ndarray
        Input image, grayscale, shape (256, 256), dtype uint8.
    filt : str | np.ndarray
        - "mean"     -> mean (box) kernel, ksize=3
        - "gaussian" -> Gaussian kernel, ksize=5, sigma=1.0
        - 2D ndarray -> custom kernel (float32 recommended). No normalization applied.

    Returns
    -------
    np.ndarray
        Filtered image, shape (256, 256), dtype float32 (signed!).

    Notes
    -----
    - Correlation semantics (common in image processing); symmetric kernels
      (mean/gaussian/laplacian) are unaffected by flip choice.
    - For display or saving, map/clip outside this function.
    """
    # ---- validate input image ----
    if not isinstance(s, np.ndarray):
        raise TypeError("s must be a NumPy array")
    if s.ndim != 2:
        raise ValueError("s must be a 2D grayscale image")
    if s.shape != (256, 256):
        raise ValueError("s must be of shape (256, 256)")
    if s.dtype != np.uint8:
        raise TypeError("s must be dtype uint8")

    # ---- build/select kernel ----
    if isinstance(filt, str):
        name = filt.lower()
        if name == "mean":
            k = mean_kernel(ksize=3)
        elif name == "gaussian":
            k = gaussian_kernel(ksize=5, sigma=1.0)
        else:
            raise ValueError(f"Unknown filter name '{filt}'. Use 'mean', 'gaussian', or a custom kernel.")
    elif isinstance(filt, np.ndarray):
        if filt.ndim != 2:
            raise ValueError("Custom kernel must be a 2D array")
        k = filt.astype(np.float32)
    else:
        raise TypeError("filt must be a string ('mean'/'gaussian') or a 2D NumPy array kernel")

    kH, kW = k.shape
    if kH % 2 == 0 or kW % 2 == 0:
        raise ValueError("Kernel dimensions must be odd")

    pad_h, pad_w = kH // 2, kW // 2

    # ---- pad image (manual zero padding) ----
    H, W = s.shape
    sp = zero_pad2d(s, pad_h=pad_h, pad_w=pad_w)  # precise 2D padding

    # ---- manual correlation (nested loops) ----
    out = np.empty((H, W), dtype=np.float32)
    for i in range(H):
        for j in range(W):
            roi = sp[i:i+kH, j:j+kW]        # kH x kW neighborhood
            out[i, j] = float((roi * k).sum())

    # ---- return raw signed float32 (no clipping) ----
    return out


if __name__ == "__main__":

    # --- Load and prepare the image (grayscale 256×256) ---
    img_path = "Lena_grayscale.png"
    img = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"Image not found: {img_path}")

    img_resized = cv2.resize(img, (256, 256))

    # --- Apply filters ---
    r_mean = my_imfilter(img_resized, "mean")  # 3×3 mean filter
    padded = zero_pad2d(img, 3,3)
    r_gaussian = my_imfilter(img_resized, "gaussian")  # 5×5 Gaussian filter

    # --- Display results ---
    fig, axs = plt.subplots(1, 4, figsize=(12, 3))

    axs[0].imshow(img_resized, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    axs[0].set_title("Original (256×256)")
    axs[0].axis("off")

    axs[1].imshow(padded, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    axs[1].set_title("Zero Pad")
    axs[1].axis("off")

    axs[2].imshow(r_mean, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    axs[2].set_title("Mean Filter")
    axs[2].axis("off")

    axs[3].imshow(r_gaussian, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    axs[3].set_title("Gaussian Filter")
    axs[3].axis("off")

    plt.tight_layout()
    plt.show()
