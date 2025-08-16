import matplotlib.pyplot as plt
import numpy as np
import cv2


# ---------- Gamma correction - manual loops ----------
def gamma_correction_manual(
        img_u8: np.ndarray,
        gamma: float = 1.0,  # power-law exponent
        c: float = 255.0,  # scaling factor
        epsilon: float = 0.0  # small offset to avoid zero issues
) -> np.ndarray:
    """
    Applies gamma correction using the formula:
        s = c * (r + epsilon) ** gamma
    where r is the normalized pixel value in [0,1].

    Parameters:
        img_u8 (np.ndarray): Input grayscale/binary image (uint8).
        gamma (float): Power-law exponent (gamma > 0).
        c (float): Scaling factor (default 255 for full range).
        epsilon (float): Small constant to avoid zero issues.

    Returns:
        np.ndarray: Gamma-corrected image (uint8).
    """

    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be of type uint8")

    H, W = img_u8.shape
    out = np.zeros((H, W), dtype=np.uint8)
    inv_255 = 1.0 / 255.0

    for i in range(H):
        for j in range(W):
            r = img_u8[i, j] * inv_255
            v = c * ((r + epsilon) ** gamma)
            # clamp and round
            out[i, j] = np.clip(v, 0, 255)

    return out


# ---------- Example usage ----------
if __name__ == "__main__":

    # 1) Load color image
    img_color = cv2.imread("arc-mon-3.jpg")  # BGR format
    if img_color is None:
        raise FileNotFoundError("Image not found.")
    img_color = cv2.cvtColor(img_color, cv2.COLOR_BGR2RGB)  # Convert to RGB for plotting

    # 2) Convert to grayscale
    img_gray = cv2.cvtColor(img_color, cv2.COLOR_RGB2GRAY)
    cv2.imwrite("grayscale.png", img_gray)

    # 3) Apply gamma correction
    gamma_dark = gamma_correction_manual(img_gray, gamma=2.2)  # gamma > 1 → darken
    gamma_bright = gamma_correction_manual(img_gray, gamma=0.5)  # gamma < 1 → brighten

    # 4) Plot results
    fig, axs = plt.subplots(1, 4, figsize=(16, 6))
    axs[0].imshow(img_color)
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(img_gray, cmap='gray')
    axs[1].set_title("Grayscale")
    axs[1].axis("off")

    axs[2].imshow(gamma_dark, cmap='gray')
    axs[2].set_title("Gamma > 1 (Darken)")
    axs[2].axis("off")

    axs[3].imshow(gamma_bright, cmap='gray')
    axs[3].set_title("Gamma < 1 (Brighten)")
    axs[3].axis("off")

    plt.tight_layout()
    plt.show()
















