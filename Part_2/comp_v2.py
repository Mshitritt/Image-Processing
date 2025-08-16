# compare_like_opencv.py
import numpy as np
import cv2
import matplotlib.pyplot as plt

from my_imfilter import my_imfilter
from Laplacian import laplacian_sharpen
from opencv_filters_only import mean_blur_cv, gaussian_blur_cv, laplacian_sharpen_cv


# ---------- Helpers to mimic OpenCV behavior ----------
def to_u8_round(x: np.ndarray) -> np.ndarray:
    """Round-to-nearest then clip to [0,255] → uint8
        (matches OpenCV saturate_cast)."""
    # keep one extra bit to avoid wrap before clipping
    y = np.rint(x).astype(np.int16)
    return np.clip(y, 0, 255).astype(np.uint8)

# ---------- Metrics ----------
def diff_metrics(a_u8: np.ndarray, b_u8: np.ndarray) -> tuple[float, float, float, float]:
    d = (a_u8.astype(np.float32) - b_u8.astype(np.float32))
    max_abs = float(np.max(np.abs(d)))
    mean_abs = float(np.mean(np.abs(d)))
    mse = float(np.mean(d ** 2))
    psnr = 10.0 * np.log10((255.0 ** 2) / (mse + 1e-8))
    return max_abs, mean_abs, mse, psnr


if __name__ == "__main__":
    # --- Load & prep 256×256 grayscale ---
    path = "Lena_grayscale.png"
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(path)
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)

    # ===== Mean blur (3×3) =====
    ours_mean_u8 = to_u8_round(my_imfilter(img, 'mean'))       # our path: cv-like rounding + same kernel form
    cv_mean_u8   = mean_blur_cv(img, ksize=3)                   # OpenCV baseline
    diff_mean    = cv2.absdiff(ours_mean_u8, cv_mean_u8)
    print("\n[Mean 3x3] max/mean diff, MSE, PSNR:",
          tuple(round(x, 3) for x in diff_metrics(ours_mean_u8, cv_mean_u8)))

    # ===== Gaussian blur (5×5, σ=1.0) =====
    ours_gauss_u8 = to_u8_round(my_imfilter(img, 'gaussian'))
    cv_gauss_u8   = gaussian_blur_cv(img, ksize=5, sigma=1.0)
    diff_gauss    = cv2.absdiff(ours_gauss_u8, cv_gauss_u8)
    print("[Gaussian 5x5 σ=1.0] max/mean diff, MSE, PSNR:",
          tuple(round(x, 3) for x in diff_metrics(ours_gauss_u8, cv_gauss_u8)))

    # ===== Laplacian sharpen (no pre-blur, α=1) =====
    ours_sharp_f  = laplacian_sharpen(img, blur=None, alpha=1.0)  # float32 signed
    ours_sharp_u8 = to_u8_round(ours_sharp_f)
    cv_sharp_u8, _ = laplacian_sharpen_cv(img, blur=None, alpha=1.0)
    diff_sharp    = cv2.absdiff(ours_sharp_u8, cv_sharp_u8)
    print("[Sharpen α=1.0] max/mean diff, MSE, PSNR:",
          tuple(round(x, 3) for x in diff_metrics(ours_sharp_u8, cv_sharp_u8)))

    # ------ Plot results: 3 rows × 3 cols (ours, OpenCV, |Δ|) ------
    PANEL_SCALE = 2.0
    DPI = 100
    ROWS, COLS = 3, 3
    FIG_W = COLS * 256 * PANEL_SCALE / DPI
    FIG_H = ROWS * 256 * PANEL_SCALE / DPI
    common = dict(vmin=0, vmax=255, cmap="gray", interpolation="nearest")

    fig, axs = plt.subplots(ROWS, COLS, figsize=(FIG_W, FIG_H), dpi=DPI, constrained_layout=True)

    # Row 1: Mean
    axs[0,0].imshow(ours_mean_u8, **common); axs[0,0].set_title("Mean (ours, CV-like)"); axs[0,0].axis("off")
    axs[0,1].imshow(cv_mean_u8,   **common); axs[0,1].set_title("Mean (OpenCV)");         axs[0,1].axis("off")
    axs[0,2].imshow(diff_mean, cmap="magma", vmin=0, vmax=int(max(1, diff_mean.max()))); axs[0,2].set_title("|Δ| Mean"); axs[0,2].axis("off")

    # Row 2: Gaussian
    axs[1,0].imshow(ours_gauss_u8, **common); axs[1,0].set_title("Gaussian (ours, CV-like)"); axs[1,0].axis("off")
    axs[1,1].imshow(cv_gauss_u8,   **common); axs[1,1].set_title("Gaussian (OpenCV)");        axs[1,1].axis("off")
    axs[1,2].imshow(diff_gauss, cmap="magma", vmin=0, vmax=int(max(1, diff_gauss.max()))); axs[1,2].set_title("|Δ| Gaussian"); axs[1,2].axis("off")

    # Row 3: Sharpen
    axs[2,0].imshow(ours_sharp_u8, **common); axs[2,0].set_title("Sharpen (ours)");  axs[2,0].axis("off")
    axs[2,1].imshow(cv_sharp_u8,   **common); axs[2,1].set_title("Sharpen (OpenCV)");axs[2,1].axis("off")
    axs[2,2].imshow(diff_sharp, cmap="magma", vmin=0, vmax=int(max(1, diff_sharp.max()))); axs[2,2].set_title("|Δ| Sharpen"); axs[2,2].axis("off")

    plt.show()
"""
[Mean 3x3] max/mean diff, MSE, PSNR: (0.0, 0.0, 0.0, np.float64(128.131))
[Gaussian 5x5 σ=1.0] max/mean diff, MSE, PSNR: (1.0, 0.025, 0.025, np.float64(64.113))
[Sharpen α=1.0] max/mean diff, MSE, PSNR: (0.0, 0.0, 0.0, np.float64(128.131))

What you’re seeing

They’re 1-LSB speckles (differences of 1 gray level, sometimes 2) scattered across the image.

They happen where our result lands just below an integer while OpenCV’s lands just above (or vice-versa). With millions of multiplies/adds, a small change in rounding pathway flips a few pixels across that threshold.

Why Gaussian still differs (but Mean doesn’t)

Mean (3×3): with our “round-to-nearest” and identical uniform kernel, we now match OpenCV’s integer path → |Δ| ≈ 0 everywhere.

Gaussian (5×5): even though we used OpenCV’s exact weights and round-to-nearest,
OpenCV’s GaussianBlur is separable and uses fixed-point arithmetic.
That means it does:

horizontal pass  (quantizes intermediate)
→ vertical pass  (quantizes again)
→ final cast to uint8


Our path does a single 2-D float accumulation then rounds once.
Two-pass quantization vs one-pass float → tiny divergences wherever values are right on a rounding boundary.

(You already set borders the same, so this isn’t a border effect; the speckles are not near edges only.)

Quick checks (to confirm)
vals, cnt = np.unique(diff_gauss, return_counts=True)
print(dict(zip(vals.tolist(), cnt.tolist())))  # you'll see {0: ..., 1: ..., maybe 2: ...}

If you want perfect agreement with OpenCV’s Gaussian

You’d need to mimic its separable + fixed-point pipeline, including rounding after the horizontal pass. A simple approximation (often exact) is to do two float passes but round after each pass:

g1d = cv2.getGaussianKernel(5, 1.0).astype(np.float32).ravel()

def sep_gaussian_round_like(img_u8):
    pad = len(g1d)//2
    # horizontal
    tmp = np.zeros_like(img_u8, dtype=np.float32)
    p = np.pad(img_u8, ((0,0), (pad,pad)), mode='constant')
    H, W = img_u8.shape
    for y in range(H):
        for x in range(W):
            tmp[y, x] = np.sum(p[y, x:x+2*pad+1] * g1d)
    tmp_u8 = np.clip(np.rint(tmp), 0, 255).astype(np.uint8)   # round after pass 1
    # vertical
    out = np.zeros_like(tmp_u8, dtype=np.float32)
    p2 = np.pad(tmp_u8, ((pad,pad), (0,0)), mode='constant')
    for y in range(H):
        for x in range(W):
            out[y, x] = np.sum(p2[y:y+2*pad+1, x] * g1d)
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)      # final round


That should collapse the |Δ| speckles to near zero. (To match exactly, you’d go full fixed-point like OpenCV does; usually unnecessary for reports.)

Bottom line

The speckles are benign rounding/implementation differences from separable fixed-point vs single 2-D float.

Mean blur matches exactly now; Gaussian is off by ~1 LSB at scattered pixels.

If you need bit-exact Gaussian to OpenCV, mimic separable with rounding after each pass (or just use OpenCV’s sepFilter2D).
"""