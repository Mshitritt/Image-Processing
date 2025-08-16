# benchmark_gamma.py
import timeit
import numpy as np
import cv2

from gamma_lut import gamma_correction_lut
from gamma_direct import gamma_correction_manual
from gamma_opencv import opencv_gamma_pow, opencv_gamma_lut_precomputed, opencv_gamma_lut_build_each_call
from gamma_opencv import build_gamma_lut


# --- Config (identical for all tests) ---
image_path = "arc-mon-3.jpg"   # set your path
gamma = 2.2
c = 255.0
epsilon = 0.0

# timeit settings
repeat = 5      # how many times to repeat the timing block
number = 5     # how many calls per repeat

# --- Load image once and convert to GRAY (uint8) ---
img_color = cv2.imread(image_path)
if img_color is None:
    raise FileNotFoundError(f"Image not found: {image_path}")
img_gray = cv2.cvtColor(img_color, cv2.COLOR_BGR2GRAY)

# --- Precompute LUT once (shared by NumPy and OpenCV LUT tests) ---
lut_pre = build_gamma_lut(gamma=gamma, c=c, epsilon=epsilon)  # shape (256,), uint8

# --- Define callables for timeit (must be no-arg) ---
# 1) Manual loops
def t_manual():
    return gamma_correction_manual(img_gray, gamma=gamma, c=c, epsilon=epsilon)

# 2) NumPy LUT (rebuild each call)
def t_numpy_lut_nopre():
    return gamma_correction_lut(img_gray, gamma=gamma, c=c, epsilon=epsilon, lut=None)

# 3) NumPy LUT (precomputed once)
def t_numpy_lut_pre():
    return gamma_correction_lut(img_gray, lut=lut_pre)

# 4) OpenCV LUT (rebuild each call)
def t_cv_lut_nopre():
    return opencv_gamma_lut_build_each_call(img_gray, gamma=gamma, c=c, epsilon=epsilon)

# 5) OpenCV LUT (precomputed once)
def t_cv_lut_pre():
    return opencv_gamma_lut_precomputed(img_gray, lut=lut_pre)

# 6) OpenCV vectorized pow (no LUT)
def t_cv_pow():
    return opencv_gamma_pow(img_gray, gamma=gamma, c=c, epsilon=epsilon)

tests = [
    ("1) Manual loops",               t_manual),
    ("2) NumPy LUT (rebuild each)",   t_numpy_lut_nopre),
    ("3) NumPy LUT (precomputed)",    t_numpy_lut_pre),
    ("4) OpenCV LUT (rebuild each)",  t_cv_lut_nopre),
    ("5) OpenCV LUT (precomputed)",   t_cv_lut_pre),
    ("6) OpenCV pow (vectorized)",    t_cv_pow),
]

print(f"\nGamma benchmarking on: {image_path}")
print(f"Params: gamma={gamma}, c={c}, epsilon={epsilon}")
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



