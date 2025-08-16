import matplotlib.pyplot as plt
import numpy as np
import cv2


def binarize_manual(
    img_u8: np.ndarray,
    thresh: int,
    maxval: int = 255
) -> np.ndarray:
    """
    Applies binary thresholding to a grayscale image using nested loops.

    Formula:
        I_out(x,y) =
            { maxval, if I_in(x,y) >= thresh
            { 0,      otherwise

    Parameters:
        img_u8 (np.ndarray): Input image (uint8, grayscale).
        thresh (int): Threshold value (0–255). Pixels >= thresh are set to maxval.
        maxval (int): Value assigned to pixels that meet the condition (default 255).

    Returns:
        np.ndarray: Binary image (uint8), same shape as input.
    """

    # --- Validation ---
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be of type uint8")
    if img_u8.ndim != 2:
        raise ValueError("Image must be a 2D grayscale array")
    if not (0 <= thresh <= 255):
        raise ValueError("Threshold must be in [0, 255]")
    if not (0 <= maxval <= 255):
        raise ValueError("maxval must be in [0, 255]")

    # --- Initialize output ---
    H, W = img_u8.shape
    out = np.zeros((H, W), dtype=np.uint8)

    # --- Manual thresholding ---
    for i in range(H):
        for j in range(W):
            out[i, j] = maxval if img_u8[i, j] >= thresh else 0

    return out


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
    g1 = binarize_manual(img_gray, thresh=128)  # gamma > 1 → darken
    g2 = binarize_manual(img_gray, thresh=180)  # gamma < 1 → brighten
    g3 = binarize_manual(img_gray, thresh=80)  # gamma < 1 → brighten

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