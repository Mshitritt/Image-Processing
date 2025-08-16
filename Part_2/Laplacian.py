import numpy as np
import cv2
import matplotlib.pyplot as plt

from my_imfilter import my_imfilter  # returns float32, expects uint8

def laplacian_sharpen(
    img_u8: np.ndarray,
    blur: str = None,
    alpha: float = 1.0
) -> np.ndarray:
    """
    Laplacian sharpening with signed output:

        I_sharp_float = I_original - alpha * Laplacian(I_blur)

    Parameters
    ----------
    img_u8 : (256,256) uint8
        Grayscale input image.
    blur : None | "mean" | "gaussian"
        Optional pre-blur before the Laplacian (reduces noise amplification).
        Implemented via my_imfilter; outputs are clipped+cast back to uint8 to
        satisfy my_imfilter's uint8 input contract for the Laplacian step.
    alpha : float
        Sharpening strength.

    Returns
    -------
    np.ndarray
        (256,256) float32 — raw, signed sharpened image (NOT clipped).
        Convert/clip to uint8 only for display or saving.
    """
    # --- Validate input ---
    if not isinstance(img_u8, np.ndarray):
        raise TypeError("Input image must be a NumPy array")
    if img_u8.shape != (256, 256):
        raise ValueError("Image must be shape (256, 256)")
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be dtype uint8")

    # --- Optional blur (my_imfilter expects uint8 for its input) ---
    if blur is None:
        base_u8 = img_u8
    elif blur.lower() == "mean":
        sm = my_imfilter(img_u8, "mean")                 # float32
        base_u8 = np.clip(sm, 0, 255).astype(np.uint8)   # back to uint8
    elif blur.lower() == "gaussian":
        sm = my_imfilter(img_u8, "gaussian")             # float32
        base_u8 = np.clip(sm, 0, 255).astype(np.uint8)   # back to uint8
    else:
        raise ValueError("blur must be None, 'mean', or 'gaussian'")

    # --- Laplacian (signed float32) ---
    laplacian_kernel = np.array([[0,  1, 0],
                                       [1, -4, 1],
                                       [0,  1, 0]], dtype=np.float32)
    lap = my_imfilter(base_u8, laplacian_kernel)         # float32, signed

    # --- Raw sharpened (keep negatives; no clipping here) ---
    sharp_float = img_u8.astype(np.float32) - alpha * lap
    return sharp_float

if __name__ == "__main__":
    # Load and resize to 256×256 grayscale
    img_gray = cv2.imread("Lena_grayscale.png", cv2.IMREAD_GRAYSCALE)
    # img_gray = cv2.resize(img_gray, (256, 256))

    # Sharpened images
    sharp_none  = laplacian_sharpen(img_gray, blur=None)
    sharp_none_u8 = np.clip(sharp_none, 0, 255).astype(np.uint8)

    sharp_mean  = laplacian_sharpen(img_gray, blur="mean")
    sharp_mean_u8 = np.clip(sharp_mean, 0, 255).astype(np.uint8)

    sharp_gauss = laplacian_sharpen(img_gray, blur="gaussian")
    sharp_gauss_u8 = np.clip(sharp_gauss, 0, 255).astype(np.uint8)

    # ALSO compute an edge map for display (normalized uint8)
    # --- Edge map (signed Laplacian) for display ---
    laplacian_kernel = np.array([[0, -1, 0],
                                      [-1, 4, -1],
                                      [0, -1, 0]], dtype=np.float32)

    # Zero-centric mapping (keeps polarity; 0 -> 128)
    lap_float = my_imfilter(img_gray, laplacian_kernel)
    M = float(np.max(np.abs(lap_float))) + 1e-8
    lap_edges_u8 = np.clip(128.0 + 127.0 * (lap_float / M), 0, 255).astype(np.uint8)

    # Display results
    fig, axs = plt.subplots(1, 5, figsize=(16, 3))
    axs[0].imshow(img_gray, cmap='gray', vmin=0, vmax=255);      axs[0].set_title("Original");             axs[0].axis("off")
    axs[1].imshow(sharp_none_u8, cmap='gray', vmin=0, vmax=255);    axs[1].set_title("Sharpen (None)");       axs[1].axis("off")
    axs[2].imshow(sharp_mean_u8, cmap='gray', vmin=0, vmax=255);    axs[2].set_title("Sharpen (Mean blur)");  axs[2].axis("off")
    axs[3].imshow(sharp_gauss_u8, cmap='gray', vmin=0, vmax=255);   axs[3].set_title("Sharpen (Gaussian)");   axs[3].axis("off")

    axs[4].imshow(lap_edges_u8, cmap='gray', vmin=0, vmax=255, interpolation='nearest')
    axs[4].set_title("Zero Centric - Edge Mapping");
    axs[4].axis("off")

    plt.tight_layout(); plt.show()


