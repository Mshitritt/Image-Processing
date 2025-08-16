import numpy as np
import cv2
import matplotlib.pyplot as plt


# -------- Library baselines (OpenCV) --------
def opencv_gamma_lut_build_each_call(img_u8, gamma=1.0, c=255.0, epsilon=0.0):
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be uint8")
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    x = np.arange(256, dtype=np.float32) / 255.0
    lut = np.clip(c * ((x + epsilon) ** gamma), 0, 255).astype(np.uint8)
    return cv2.LUT(img_u8, lut)

def build_gamma_lut(gamma: float, c: float = 255.0, epsilon: float = 0.0) -> np.ndarray:
    x = np.arange(256, dtype=np.float32) / 255.0
    return np.clip(c * ((x + epsilon) ** gamma), 0, 255).astype(np.uint8)

def opencv_gamma_lut_precomputed(img_u8, lut):
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be uint8")
    if lut.shape != (256,) or lut.dtype != np.uint8:
        raise ValueError("LUT must be shape (256,) and dtype uint8")
    return cv2.LUT(img_u8, lut)

def opencv_gamma_pow(img_u8, gamma=1.0, c=255.0, epsilon=0.0):
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be uint8")
    if gamma <= 0:
        raise ValueError("gamma must be > 0")
    r = img_u8.astype(np.float32) / 255.0
    if epsilon != 0.0:
        r = cv2.add(r, epsilon)      # (I/255) + ε
    r = cv2.pow(r, gamma)            # ^γ
    v = c * r
    return np.clip(v, 0, 255).astype(np.uint8)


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
    g1 = opencv_gamma_lut_build_each_call(img_gray, gamma=0.5)  # gamma > 1 → darken

    lut = build_gamma_lut(0.5)
    g2 = opencv_gamma_lut_precomputed(img_gray, lut)  # gamma < 1 → brighten

    g3 = opencv_gamma_pow(img_gray, gamma=0.5)  # gamma < 1 → brighten

    # 4) Plot results
    fig, axs = plt.subplots(1, 4, figsize=(16, 3))
    axs[0].imshow(img_color)
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(g1, cmap='gray')
    axs[1].set_title("opencv_gamma_lut_build_each_call")
    axs[1].axis("off")

    axs[2].imshow(g2, cmap='gray')
    axs[2].set_title("opencv_gamma_lut_precomputed")
    axs[2].axis("off")

    axs[3].imshow(g3, cmap='gray')
    axs[3].set_title("opencv_gamma_pow")
    axs[3].axis("off")

    plt.tight_layout()
    plt.show()
