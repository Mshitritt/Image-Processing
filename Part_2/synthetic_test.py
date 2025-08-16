# eval_synthetics_minimal.py
from math import exp, pi
import random
import numpy as np
import cv2
import matplotlib.pyplot as plt

# ---- our filters (imports only) ----
from my_imfilter import my_imfilter          # returns float32 (signed), expects (256,256) uint8
from Laplacian import laplacian_sharpen      # returns float32 (signed)

# ====== Utilities (from your snippet; used for synth images) ======
def clamp(v, lo=0, hi=255):
    return lo if v < lo else hi if v > hi else v

def zeros(h, w, val=0.0):
    return [[val for _ in range(w)] for __ in range(h)]

def copy2d(mat):
    return [row[:] for row in mat]

# ====== Synthetic image generators (same as your snippet, but 256×256) ======
def synth_step_edge(H=256, W=256, split=128, low=40, high=200):
    img = zeros(H, W, 0)
    for i in range(H):
        for j in range(W):
            img[i][j] = high if j >= split else low
    return img

def synth_checkerboard(H=256, W=256, tile=16, low=30, high=220):
    img = zeros(H, W, 0)
    for i in range(H):
        for j in range(W):
            block = ((i // tile) + (j // tile)) % 2
            img[i][j] = high if block else low
    return img

def synth_ramp_impulse(H=256, W=256, impulse_val=255):
    img = zeros(H, W, 0)
    for i in range(H):
        for j in range(W):
            img[i][j] = int((j / (W-1)) * 255)  # horizontal ramp
    img[H//2][W//2] = impulse_val
    return img

def synth_disk_noise(H=256, W=256, cx=128, cy=128, r=60, bg=30, fg=200, noise_amp=20, seed=0):
    random.seed(seed)
    img = zeros(H, W, 0)
    for i in range(H):
        for j in range(W):
            d2 = (i - cy)*(i - cy) + (j - cx)*(j - cx)
            base = fg if d2 <= r*r else bg
            n = random.randint(-noise_amp, noise_amp)
            img[i][j] = clamp(base + n)
    return img

# ==============================
# Main: make, filter, measure, plot
# ==============================
if __name__ == "__main__":
    tests = [
        ("Step Edge",        synth_step_edge),
        ("Checkerboard",     synth_checkerboard),
        ("Ramp + Impulse",   synth_ramp_impulse),
        ("Disk + Noise",     synth_disk_noise),
    ]

    for name, make_img in tests:
        # --- Build synthetic (list->numpy uint8) ---
        src_list = make_img()
        s = np.array(src_list, dtype=np.uint8)  # (256,256) uint8

        # --- Apply our filters (float32 signed outputs) ---
        mean_f32  = my_imfilter(s, "mean")
        gauss_f32 = my_imfilter(s, "gaussian")
        sharp_f32 = laplacian_sharpen(s, blur=None, alpha=1.0)

        # --- Local mapping for display: round-to-nearest, clip to [0,255] ---
        mean_u8  = np.clip(np.rint(mean_f32),  0, 255).astype(np.uint8)
        gauss_u8 = np.clip(np.rint(gauss_f32), 0, 255).astype(np.uint8)
        sharp_u8 = np.clip(np.rint(sharp_f32), 0, 255).astype(np.uint8)

        print(f"\n=== {name} ===")

        # --------- Measurements (inline, no helper funcs) ---------
        if name == "Step Edge":
            # 10–90% edge spread on center row
            prof_m = mean_f32[mean_f32.shape[0]//2, :].astype(np.float32)
            prof_g = gauss_f32[gauss_f32.shape[0]//2, :].astype(np.float32)
            for label, p in [("Mean", prof_m), ("Gaussian", prof_g)]:
                lo, hi = p.min(), p.max()
                norm = (p - lo) / (hi - lo + 1e-8)
                i10 = np.argmax(norm >= 0.1)
                i90 = np.argmax(norm >= 0.9)
                print(f"  Edge spread 10–90% ({label}): {i90 - i10:.2f} px")
            gx, gy = np.gradient(sharp_f32.astype(np.float32))
            print(f"  Sharpen: mean gradient magnitude = {np.mean(np.hypot(gx, gy)):.2f}")

        elif name == "Checkerboard":
            std_in = float(np.std(s.astype(np.float32)))
            std_m  = float(np.std(mean_u8.astype(np.float32)))
            std_g  = float(np.std(gauss_u8.astype(np.float32)))
            print(f"  STD(out)/STD(in): Mean={std_m/(std_in+1e-8):.3f}, Gaussian={std_g/(std_in+1e-8):.3f}")

        elif name == "Ramp + Impulse":
            # slope ratio via least-squares on center row
            x = np.arange(s.shape[1], dtype=np.float32)
            y_in  = s[s.shape[0]//2, :].astype(np.float32)
            y_m   = mean_u8[mean_u8.shape[0]//2, :].astype(np.float32)
            y_g   = gauss_u8[gauss_u8.shape[0]//2, :].astype(np.float32)
            A = np.vstack([x, np.ones_like(x)]).T
            m_in, _ = np.linalg.lstsq(A, y_in, rcond=None)[0]
            m_m,  _ = np.linalg.lstsq(A, y_m,  rcond=None)[0]
            m_g,  _ = np.linalg.lstsq(A, y_g,  rcond=None)[0]
            print(f"  Ramp slope ratio: Mean={m_m/(m_in+1e-8):.3f}, Gaussian={m_g/(m_in+1e-8):.3f}")
            # impulse peak after blur at center
            cy, cx = s.shape[0]//2, s.shape[1]//2
            print(f"  Impulse center after blur: Mean={int(mean_u8[cy, cx])}, Gaussian={int(gauss_u8[cy, cx])}")

        elif name == "Disk + Noise":
            var_in = float(np.var(s.astype(np.float32)))
            var_m  = float(np.var(mean_u8.astype(np.float32)))
            var_g  = float(np.var(gauss_u8.astype(np.float32)))
            print(f"  Noise variance: in={var_in:.2f}, mean={var_m:.2f} (x{var_m/(var_in+1e-8):.3f}), "
                  f"gauss={var_g:.2f} (x{var_g/(var_in+1e-8):.3f})")

        # --- Plot (one light row per test) ---
        fig, axs = plt.subplots(1, 4, figsize=(12, 3), constrained_layout=True)
        axs[0].imshow(s,       cmap='gray'); axs[0].set_title("Input"); axs[0].axis("off")
        axs[1].imshow(mean_u8, cmap='gray'); axs[1].set_title("Mean (3×3)"); axs[1].axis("off")
        axs[2].imshow(gauss_u8,cmap='gray'); axs[2].set_title("Gaussian (5×5, σ=1)"); axs[2].axis("off")
        axs[3].imshow(sharp_u8,cmap='gray'); axs[3].set_title("Sharpen (α=1)"); axs[3].axis("off")
        plt.show()
"""

----------------------- New Results using float32 
=== Step Edge ===
  Edge spread 10–90% (Mean): 2.00 px
  Edge spread 10–90% (Gaussian): 3.00 px
  Sharpen: mean gradient magnitude = 4.67

=== Checkerboard ===
  STD(out)/STD(in): Mean=0.893, Gaussian=0.875

=== Ramp + Impulse ===
  Ramp slope ratio: Mean=0.992, Gaussian=0.992
  Impulse center after blur: Mean=142, Gaussian=149

=== Disk + Noise ===
  Noise variance: in=4251.93, mean=4060.86 (x0.955), gauss=4044.45 (x0.951)
  

Short version: everything passes based on what we’d expect from theory and from OpenCV-style behavior. Nice! ✅

Here’s a quick pass/fail by test with the why:

Step edge

Edge spread: Mean = 2 px, Gaussian = 3 px → PASS (Gaussian should blur more than 3×3 mean).

Sharpen gradient (float32) = 4.67 > u8 (2.10) → PASS (pre-clip shows true edge boost; u8 was suppressed by clipping).

Checkerboard

STD(out)/STD(in): Mean = 0.893, Gaussian = 0.875 → PASS (both < 1, Gaussian smooths more).

Ramp + impulse

Slope ratio: both 0.992 → PASS (≈1 within ~1% is excellent; finite support + discreteness explains tiny <1).

Impulse center: Mean = 142, Gaussian = 149 → PASS (Gaussian center weight > mean, so higher center value is expected).

Disk + noise

Variance: in 4251.9 → mean 4060.9 (×0.955), gauss 4044.5 (×0.951) → PASS (scene variance dominated by structure; modest reduction is expected; Gaussian trims a bit more).
-------------------------------------------
-------------------------------------------

Deltas (Gaussian vs Mean, or vs ideal)

Step edge (10–90% width)

Mean: 2.00 px, Gaussian: 3.00 px → Δ = +1.00 px (Gaussian spreads the edge more, as expected).

Checkerboard (energy attenuation)

STD(out)/STD(in): Mean 0.893 (−10.7%), Gaussian 0.875 (−12.5%)
→ Δ attenuation = +1.8 percentage points in favor of Gaussian (more smoothing).

Ramp + impulse

Slope ratio (target = 1.000): Mean 0.992 (−0.8%), Gaussian 0.992 (−0.8%)
→ Δ vs ideal = −0.8% for both; Δ between filters = 0.0% (both preserve slope equally).

Impulse center after blur: Mean 142, Gaussian 149 → Δ = +7 gray levels (Gaussian retains more of the impulse at center—higher central weight).

Disk + noise (variance)

Mean: ×0.955 (−4.5%), Gaussian: ×0.951 (−4.9%)
→ Δ smoothing gain = 0.4 percentage points in favor of Gaussian.

Sharpen (mean gradient magnitude)

Float32 (pre-clip): 4.67.

FYI: the older u8-based value (2.10) was lower due to clipping/quantization.
→ For the report, state the float32 value as the true sharpening effect, and note that u8 display underestimates it.
"""