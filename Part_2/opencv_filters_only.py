# opencv_filters_only.py
import numpy as np
import cv2
import matplotlib.pyplot as plt

# ----- OpenCV filters -----
def mean_blur_cv(img_u8: np.ndarray, ksize: int = 3) -> np.ndarray:
    if img_u8.dtype != np.uint8 or img_u8.ndim != 2:
        raise ValueError("img_u8 must be uint8 2D")
    if ksize % 2 == 0 or ksize < 1:
        raise ValueError("ksize must be odd and > 0")
    return cv2.blur(img_u8, (ksize, ksize), borderType=cv2.BORDER_CONSTANT)

def gaussian_blur_cv(img_u8: np.ndarray, ksize: int = 5, sigma: float = 1.0) -> np.ndarray:
    if img_u8.dtype != np.uint8 or img_u8.ndim != 2:
        raise ValueError("img_u8 must be uint8 2D")
    if ksize % 2 == 0 or ksize < 1 or sigma <= 0:
        raise ValueError("ksize must be odd; sigma > 0")
    return cv2.GaussianBlur(img_u8, (ksize, ksize), sigmaX=sigma, sigmaY=sigma,
                            borderType=cv2.BORDER_CONSTANT)

def laplacian_sharpen_cv(
    img_u8: np.ndarray,
    blur: str | None = None,
    alpha: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """
    I_sharp = I_original - alpha * Laplacian(I_blur)

    Returns:
      sharp_u8 (uint8)  : clipped sharpened image
      lap_float (float) : signed Laplacian response (for diagnostics/plots)
    """
    if img_u8.dtype != np.uint8 or img_u8.ndim != 2 or img_u8.shape != (256, 256):
        raise ValueError("img_u8 must be uint8, shape (256,256)")

    # optional pre-blur (OpenCV)
    if blur is None:
        base = img_u8
    elif blur.lower() == "mean":
        base = mean_blur_cv(img_u8, ksize=3)
    elif blur.lower() == "gaussian":
        base = gaussian_blur_cv(img_u8, ksize=5, sigma=1.0)
    else:
        raise ValueError("blur must be None, 'mean', or 'gaussian'")

    # 4-connected Laplacian kernel (exact match to your earlier kernel)
    lap_kernel = np.array([[0,  1, 0],
                           [1, -4, 1],
                           [0,  1, 0]], dtype=np.float32)

    # signed Laplacian (float32)
    lap_float = cv2.filter2D(base.astype(np.float32), ddepth=cv2.CV_32F,
                             kernel=lap_kernel, borderType=cv2.BORDER_CONSTANT)

    # sharpen & clip for display
    sharp_float = img_u8.astype(np.float32) - alpha * lap_float
    sharp_u8 = np.clip(sharp_float, 0, 255).astype(np.uint8)
    return sharp_u8, lap_float

# ----- Demo / plotting -----
if __name__ == "__main__":
    # Load & prepare 256×256 grayscale
    img = cv2.imread("Lena_grayscale.png", cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise FileNotFoundError("Lena_grayscale.png not found")
    img = cv2.resize(img, (256, 256), interpolation=cv2.INTER_AREA)

    # OpenCV blurs
    mean3   = mean_blur_cv(img, ksize=3)
    gauss5  = gaussian_blur_cv(img, ksize=5, sigma=1.0)

    # Sharpen variants (OpenCV only)
    sharp_none_u8,  _ = laplacian_sharpen_cv(img, blur=None,     alpha=1.0)
    sharp_mean_u8,  _ = laplacian_sharpen_cv(img, blur="mean",   alpha=1.0)
    sharp_gauss_u8, _ = laplacian_sharpen_cv(img, blur="gaussian", alpha=1.0)

    # Consistent, fair plotting (fixed panel size & range)
    PANEL_SCALE = 2.0
    DPI, COLS = 100, 6
    FIG_W = COLS * 256 * PANEL_SCALE / DPI
    FIG_H =        256 * PANEL_SCALE / DPI
    common = dict(cmap="gray", vmin=0, vmax=255, interpolation="nearest")

    fig, axs = plt.subplots(1, COLS, figsize=(FIG_W, FIG_H), dpi=DPI, constrained_layout=True)
    axs[0].imshow(img, **common);            axs[0].set_title("Original");           axs[0].axis("off")
    axs[1].imshow(mean3, **common);          axs[1].set_title("Mean (3×3)");         axs[1].axis("off")
    axs[2].imshow(gauss5, **common);         axs[2].set_title("Gaussian (5×5, σ=1)");axs[2].axis("off")
    axs[3].imshow(sharp_none_u8, **common);  axs[3].set_title("Sharpen (None)");     axs[3].axis("off")
    axs[4].imshow(sharp_mean_u8, **common);  axs[4].set_title("Sharpen (Mean)");     axs[4].axis("off")
    axs[5].imshow(sharp_gauss_u8, **common); axs[5].set_title("Sharpen (Gaussian)"); axs[5].axis("off")
    plt.show()
