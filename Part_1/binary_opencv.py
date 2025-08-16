# binarize_opencv_demo.py
import numpy as np
import cv2
import matplotlib.pyplot as plt


# -------- Library baselines (OpenCV) for BINARIZATION --------
def opencv_binarize_threshold(img_u8: np.ndarray, thresh: int = 128, maxval: int = 255) -> np.ndarray:
    """
    OpenCV built-in binary threshold:
      I_out(x,y) = maxval if I_in(x,y) >= thresh else 0
    """
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be uint8")
    if img_u8.ndim != 2:
        raise ValueError("Image must be 2D grayscale")
    if not (0 <= thresh <= 255) or not (0 <= maxval <= 255):
        raise ValueError("thresh and maxval must be in [0,255]")

    _, out = cv2.threshold(img_u8, thresh, maxval, cv2.THRESH_BINARY)
    return out


def build_binarize_lut(thresh: int, maxval: int = 255) -> np.ndarray:
    """
    Build a 256-entry LUT for binary thresholding.
    """
    if not (0 <= thresh <= 255) or not (0 <= maxval <= 255):
        raise ValueError("thresh and maxval must be in [0,255]")
    lut = np.zeros(256, dtype=np.uint8)
    lut[thresh:] = maxval
    return lut


def opencv_binarize_lut_build_each_call(img_u8: np.ndarray, thresh: int = 128, maxval: int = 255) -> np.ndarray:
    """
    Apply binarization via OpenCV LUT, rebuilding the LUT on each call.
    """
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be uint8")
    if img_u8.ndim != 2:
        raise ValueError("Image must be 2D grayscale")
    lut = build_binarize_lut(thresh, maxval)
    return cv2.LUT(img_u8, lut)


def opencv_binarize_lut_precomputed(img_u8: np.ndarray, lut: np.ndarray) -> np.ndarray:
    """
    Apply binarization via OpenCV LUT using a precomputed LUT.
    """
    if img_u8.dtype != np.uint8:
        raise TypeError("Image must be uint8")
    if img_u8.ndim != 2:
        raise ValueError("Image must be 2D grayscale")
    if lut.shape != (256,) or lut.dtype != np.uint8:
        raise ValueError("LUT must be shape (256,) and dtype uint8")
    return cv2.LUT(img_u8, lut)


# ---------- Example usage ----------
if __name__ == "__main__":
    # 1) Load color image (BGR), convert for display
    img_color_bgr = cv2.imread("arc-mon-3.jpg")
    if img_color_bgr is None:
        raise FileNotFoundError("Image not found: arc-mon-3.jpg")

    img_color = cv2.cvtColor(img_color_bgr, cv2.COLOR_BGR2RGB)  # for matplotlib
    # 2) Convert to grayscale (uint8)
    img_gray = cv2.cvtColor(img_color_bgr, cv2.COLOR_BGR2GRAY)
    cv2.imwrite("grayscale.png", img_gray)

    # 3) Apply binarization with three OpenCV-based methods
    thresh = 128
    maxval = 255

    b1 = opencv_binarize_threshold(img_gray, thresh=thresh, maxval=maxval)

    b2 = opencv_binarize_lut_build_each_call(img_gray, thresh=thresh, maxval=maxval)

    lut_pre = build_binarize_lut(thresh=thresh, maxval=maxval)
    b3 = opencv_binarize_lut_precomputed(img_gray, lut=lut_pre)

    # 4) Plot results
    fig, axs = plt.subplots(1, 4, figsize=(16, 3))
    axs[0].imshow(img_color)
    axs[0].set_title("Original Image")
    axs[0].axis("off")

    axs[1].imshow(b1, cmap='gray')
    axs[1].set_title("cv2.threshold (binary)")
    axs[1].axis("off")

    axs[2].imshow(b2, cmap='gray')
    axs[2].set_title("OpenCV LUT (build each)")
    axs[2].axis("off")

    axs[3].imshow(b3, cmap='gray')
    axs[3].set_title("OpenCV LUT (precomputed)")
    axs[3].axis("off")

    plt.tight_layout()
    plt.show()
