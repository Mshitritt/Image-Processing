import matplotlib.pyplot as plt
import numpy as np
import cv2


def binarize_lut(
    img_u8: np.ndarray,
    thresh: int,
    maxval: int = 255,
    lut: np.ndarray = None
) -> np.ndarray:
    """
    Applies binary thresholding using a 256-entry lookup table (LUT).

    Formula:
        I_out(x,y) =
            { maxval, if I_in(x,y) >= thresh
            { 0,      otherwise

    Parameters:
        img_u8 (np.ndarray): Input image (uint8, grayscale).
        thresh (int): Threshold value (0–255). Pixels >= thresh → maxval.
        maxval (int): Value assigned to pixels meeting condition (default 255).
        lut (np.ndarray): Optional precomputed LUT of shape (256,), dtype=uint8.
                          If None, the LUT is built inside the function.

    Returns:
        np.ndarray: Binary image (uint8), same shape as input.
    """
    # --- Validation ---
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be of type uint8")
    if img_u8.ndim != 2:
        raise ValueError("Image must be a 2D grayscale array")
    if lut is None:
        if not (0 <= thresh <= 255):
            raise ValueError("Threshold must be in [0, 255]")
        if not (0 <= maxval <= 255):
            raise ValueError("maxval must be in [0, 255]")
        # --- Build LUT ---
        lut = np.zeros(256, dtype=np.uint8)
        lut[thresh:] = maxval
    else:
        if lut.shape != (256,) or lut.dtype != np.uint8:
            raise ValueError("LUT must be shape (256,) and dtype uint8")

    # --- Apply LUT using NumPy indexing ---
    return lut[img_u8]


# ---------- Example usage ----------
if __name__ == "__main__":
    # demo or plotting code here

    # 1) Load color image
    img_color = cv2.imread("arc-mon-3.jpg")  # BGR format
    if img_color is None:
        raise FileNotFoundError("Image not found.")
    img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)  # Convert to RGB for plotting

    # 2) Convert to grayscale
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)
    cv2.imwrite("grayscale.png", img_gray)

    # 3) Apply gamma correction
    g1 = binarize_lut(img_gray, thresh=128)  # gamma > 1 → darken
    g2 = binarize_lut(img_gray, thresh=180)  # gamma < 1 → brighten
    g3 = binarize_lut(img_gray, thresh=80)  # gamma < 1 → brighten

    # 4) Plot results
    fig, axs = plt.subplots(1, 4, figsize=(16, 3))
    axs[0].imshow(img_gray, cmap='gray')
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(g1, cmap='gray')
    axs[1].set_title("thresh=128")
    axs[1].axis("off")

    axs[2].imshow(g2, cmap='gray')
    axs[2].set_title("thresh=180")
    axs[2].axis("off")

    axs[3].imshow(g3, cmap='gray')
    axs[3].set_title("thresh=80")
    axs[3].axis("off")

    plt.tight_layout()
    plt.show()