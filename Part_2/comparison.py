# compare_filters.py
import numpy as np
import cv2
import matplotlib.pyplot as plt

# --- Imports from your modules ---
from my_imfilter import my_imfilter
from Laplacian import laplacian_sharpen
from opencv_filters_only import mean_blur_cv, gaussian_blur_cv, laplacian_sharpen_cv


# --- Helpers ---
def to_u8(x: np.ndarray) -> np.ndarray:
    """Clip float array to [0,255] and cast to uint8 (truncates)."""
    return np.clip(x, 0, 255).astype(np.uint8)

def diff_metrics(a_u8: np.ndarray, b_u8: np.ndarray) -> tuple[float, float, float, float]:
    """Return (max_abs, mean_abs, MSE, PSNR dB) between two uint8 images."""
    d = (a_u8.astype(np.float32) - b_u8.astype(np.float32))
    max_abs = float(np.max(np.abs(d)))
    mean_abs = float(np.mean(np.abs(d)))
    mse = float(np.mean(d ** 2))
    psnr = 10.0 * np.log10((255.0 ** 2) / (mse + 1e-8))
    return max_abs, mean_abs, mse, psnr


if __name__ == "__main__":
    # --- Load & prep 256x256 grayscale image ---
    path = "Lena_grayscale.png"
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError(f"{path} not found")
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)

    # ---------- Compute all three tests ----------
    # 1) Mean blur (3x3)
    ours_mean_u8 = to_u8(my_imfilter(img, "mean"))
    cv_mean_u8   = mean_blur_cv(img, ksize=3)
    diff_mean    = cv2.absdiff(ours_mean_u8, cv_mean_u8)

    # 2) Gaussian blur (5x5, σ=1.0)
    ours_gauss_u8 = to_u8(my_imfilter(img, "gaussian"))
    cv_gauss_u8   = gaussian_blur_cv(img, ksize=5, sigma=1.0)
    diff_gauss    = cv2.absdiff(ours_gauss_u8, cv_gauss_u8)

    # 3) Laplacian sharpen (no pre-blur, α=1.0)
    ours_sharp_f  = laplacian_sharpen(img, blur=None, alpha=1.0)  # float32 (signed)
    ours_sharp_u8 = to_u8(ours_sharp_f)
    cv_sharp_u8, _lap = laplacian_sharpen_cv(img, blur=None, alpha=1.0)  # (uint8, float)
    diff_sharp    = cv2.absdiff(ours_sharp_u8, cv_sharp_u8)

    # ---------- Pack tests & print metrics ----------
    tests = [
        ("Mean 3x3",                 ours_mean_u8,  cv_mean_u8,  diff_mean),
        ("Gaussian 5x5, σ=1.0",      ours_gauss_u8, cv_gauss_u8, diff_gauss),
        ("Sharpen (α=1.0, no blur)", ours_sharp_u8, cv_sharp_u8, diff_sharp),
    ]

    for name, ours_u8, cv_u8, diff_u8 in tests:
        max_abs, mean_abs, mse, psnr = diff_metrics(ours_u8, cv_u8)
        print(f"\n[{name}] metrics:")
        print(f" max diff, mean diff, MSE, PSNR(dB): "
              f"({max_abs:.3f}, {mean_abs:.3f}, {mse:.3f}, {psnr:.3f})")

        # ---------- Plot this test only (1×3) ----------
        PANEL_SCALE = 2.0
        DPI = 100
        FIG_W = 3 * 256 * PANEL_SCALE / DPI
        FIG_H = 1 * 256 * PANEL_SCALE / DPI
        common = dict(vmin=0, vmax=255, cmap="gray", interpolation="nearest")

        fig, axs = plt.subplots(1, 3, figsize=(FIG_W, FIG_H), dpi=DPI, constrained_layout=True)
        axs[0].imshow(ours_u8, **common); axs[0].set_title(f"{name} (ours)");   axs[0].axis("off")
        axs[1].imshow(cv_u8,   **common); axs[1].set_title(f"{name} (OpenCV)"); axs[1].axis("off")

        vmax_diff = int(max(1, diff_u8.max()))
        axs[2].imshow(diff_u8, cmap="magma", vmin=0, vmax=vmax_diff)
        axs[2].set_title(f"|Δ| {name}"); axs[2].axis("off")

        plt.show()
"""

[Mean 3x3] metrics:
 max diff, mean diff, MSE, PSNR(dB): (1.0, 0.451, 0.451, np.float64(51.588))

[Gaussian 5x5, σ=1.0] metrics:
 max diff, mean diff, MSE, PSNR(dB): (1.0, 0.503, 0.503, np.float64(51.111))

[Sharpen (Laplacian, α=1.0, no pre-blur)] metrics:
 max diff, mean diff, MSE, PSNR(dB): (0.0, 0.0, 0.0, np.float64(128.131))
 
 Why Mean & Gaussian differ (slightly)
1) Rounding policy

Your pipeline: float -> astype(np.uint8) truncates (floors) the decimal part.

OpenCV (for cv2.blur and cv2.GaussianBlur): does round-to-nearest internally (via saturate_cast / fixed-point arithmetic).
That alone creates ±1 level differences almost everywhere for smooth filters → the “speckled noise” you see in the |Δ| images.

2) Gaussian kernel values

Your gaussian_kernel() samples a continuous Gaussian and normalizes in Python.

OpenCV’s GaussianBlur uses a separable implementation with fixed-point Gaussian weights (cv::getGaussianKernel), normalized slightly differently.

The two kernels are extremely close, but not bit-identical. With rounding differences too, you’ll get tiny deviations everywhere.

3) Internal arithmetic

OpenCV uses separable convolution and fixed-point math for uint8 inputs; your code uses float32 accumulation then casts at the end. Both are correct, just not identical.

"""