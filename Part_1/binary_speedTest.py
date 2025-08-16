# benchmark_binarize.py
import timeit
import numpy as np
import cv2

from binary_lut import binarize_lut
from binary_direct import binarize_manual
from binary_opencv import (
    opencv_binarize_threshold,
    opencv_binarize_lut_precomputed,
    opencv_binarize_lut_build_each_call,
)

# --- Config (identical for all tests) ---
image_path = "arc-mon-3.jpg"   # set your path
thresh = 128
maxval = 255

# timeit settings
repeat = 5      # how many times to repeat the timing block
number = 20     # how many calls per repeat

# --- Load image once and convert to GRAY (uint8) ---
img_color = cv2.imread(image_path)
if img_color is None:
    raise FileNotFoundError(f"Image not found: {image_path}")
img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

# --- Build a LUT once (shared by NumPy and OpenCV LUT tests) ---
def build_binarize_lut(thresh: int, maxval: int = 255) -> np.ndarray:
    if not (0 <= thresh <= 255) or not (0 <= maxval <= 255):
        raise ValueError("thresh and maxval must be in [0,255]")
    lut = np.zeros(256, dtype=np.uint8)
    lut[thresh:] = maxval
    return lut

lut_pre = build_binarize_lut(thresh=thresh, maxval=maxval)  # shape (256,), uint8

# --- Define callables for timeit (must be no-arg) ---
# 1) Manual loops
def t_manual():
    return binarize_manual(img_gray, thresh=thresh, maxval=maxval)

# 2) NumPy LUT (rebuild each call inside function)
def t_numpy_lut_nopre():
    return binarize_lut(img_gray, thresh=thresh, maxval=maxval, lut=None)

# 3) NumPy LUT (precomputed once)
def t_numpy_lut_pre():
    return binarize_lut(img_gray, thresh=thresh, maxval=maxval, lut=lut_pre)

# 4) OpenCV built-in threshold
def t_cv_threshold():
    return opencv_binarize_threshold(img_gray, thresh=thresh, maxval=maxval)

# 5) OpenCV LUT (rebuild each call)
def t_cv_lut_nopre():
    return opencv_binarize_lut_build_each_call(img_gray, thresh=thresh, maxval=maxval)

# 6) OpenCV LUT (precomputed once)
def t_cv_lut_pre():
    return opencv_binarize_lut_precomputed(img_gray, lut=lut_pre)

tests = [
    ("1) Manual loops",                  t_manual),
    ("2) NumPy LUT (rebuild each)",      t_numpy_lut_nopre),
    ("3) NumPy LUT (precomputed)",       t_numpy_lut_pre),
    ("4) OpenCV threshold",              t_cv_threshold),
    ("5) OpenCV LUT (rebuild each)",     t_cv_lut_nopre),
    ("6) OpenCV LUT (precomputed)",      t_cv_lut_pre),
]

print(f"\nBinarize benchmarking on: {image_path}")
print(f"Params: thresh={thresh}, maxval={maxval}")
print(f"timeit: repeat={repeat}, number={number} (lower is faster)\n")

results = []
for label, func in tests:
    timer = timeit.Timer(func)
    times = timer.repeat(repeat=repeat, number=number)
    best = min(times) / number * 1000.0      # ms per call
    mean = (sum(times) / len(times)) / number * 1000.0
    results.append((label, best, mean))

# --- Pretty print ---
width = max(len(r[0]) for r in results) + 2
print(f"{'Test'.ljust(width)}  {'Best (ms/call)'.rjust(14)}  {'Mean (ms/call)'.rjust(14)}")
print("-" * (width + 31))
for label, best, mean in results:
    print(f"{label.ljust(width)}  {best:14.3f}  {mean:14.3f}")


