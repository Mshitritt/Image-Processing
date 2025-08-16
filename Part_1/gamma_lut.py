import matplotlib.pyplot as plt
import numpy as np
import cv2




def gamma_correction_lut(
        img_u8: np.ndarray,
        gamma: float = 1.0,  # Power-law exponent
        c: float = 255.0,  # Scaling factor
        epsilon: float = 0.0,  # Small offset to avoid zero issues
        lut: np.ndarray = None  # Optional precomputed LUT
) -> np.ndarray:
    """
    Applies gamma correction using a lookup table (LUT) with pure NumPy.

    Formula:
        I_out(x,y) = c * ( I_in(x,y) / 255 + ε )^γ

    Parameters:
        img_u8 (np.ndarray): Input image (uint8, grayscale or color).
        gamma (float): Power-law exponent (gamma > 0).
        c (float): Scaling constant (default 255 for full range).
        epsilon (float): Small constant to avoid zero for r=0.
        lut (np.ndarray): Optional precomputed LUT (length 256, dtype=uint8).
                          If None, a LUT is built inside the function.

    Returns:
        np.ndarray: Gamma-corrected image (uint8), same shape as input.
    """

    # --- Validation ---
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be of type uint8")
    if lut is None:
        if gamma <= 0:
            raise ValueError("gamma must be > 0")
        x = np.arange(256, dtype=np.float32) / 255.0
        lut = np.clip(c * ((x + epsilon) ** gamma), 0, 255).astype(np.uint8)
    else:
        if lut.shape != (256,) or lut.dtype != np.uint8:
            raise ValueError("LUT must be a NumPy array of shape (256,) and dtype uint8")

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
    gamma_dark = gamma_correction_lut(img_gray, gamma=2.2)  # gamma > 1 → darken
    gamma_bright = gamma_correction_lut(img_gray, gamma=0.5)  # gamma < 1 → brighten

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
