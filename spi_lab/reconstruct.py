"""Classical compressive-sensing reconstruction demo (numpy only).

Pipeline: image -> 16x16 blocks (default) -> Gaussian measurements y = Phi @ x_block ->
OMP in the 2-D DCT domain (or FISTA with an L1 penalty on DCT coeffs).
This is a teaching baseline, deliberately far below learned methods; its
PSNR-vs-sampling-rate curve shows *why* the field moved to learned sampling.
"""
import math

import numpy as np


def _is_finite_number(value):
    """True for a finite int/float/numpy scalar; bools are not numbers."""
    return (isinstance(value, (int, float, np.integer, np.floating))
            and not isinstance(value, bool)
            and math.isfinite(float(value)))


def _check_peak(peak):
    if not _is_finite_number(peak) or peak <= 0:
        raise ValueError(f"peak must be a finite number > 0, got {peak!r}")


def _as_real_array(value, name):
    """Float array from `value`, rejecting complex input.

    np.asarray(complex_img, float) only warns (ComplexWarning) and drops
    the imaginary part, so psnr(img + 1j*img, img) returned inf and
    ssim returned 1.0 -- claiming different images were identical.
    Grayscale inputs are real; callers with complex data must take
    .real/.imag/abs explicitly instead of losing half of it silently.
    """
    arr = np.asarray(value)
    if np.iscomplexobj(arr):
        raise ValueError(f"{name} must be real-valued, got complex input")
    return arr.astype(float, copy=False)


def _check_finite(a, name):
    if a.size == 0:
        raise ValueError(f"{name} must not be empty")
    if not np.isfinite(a).all():
        raise ValueError(f"{name} must contain only finite values")


def dct_matrix(n):
    """Orthonormal DCT-II basis matrix (n x n)."""
    k = np.arange(n)[:, None]
    i = np.arange(n)[None, :]
    m = np.cos(np.pi * (2 * i + 1) * k / (2 * n)) * np.sqrt(2.0 / n)
    m[0, :] /= np.sqrt(2.0)
    return m


def synthetic_image(size=64):
    """Deterministic phantom: smooth background + sharp shapes, in [0, 1]."""
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    img = 0.25 + 0.2 * np.sin(xx / size * np.pi) * np.cos(yy / size * np.pi)
    img[(yy - size * 0.35) ** 2 + (xx - size * 0.35) ** 2 < (size * 0.18) ** 2] = 0.9
    img[int(size * 0.55):int(size * 0.85), int(size * 0.55):int(size * 0.9)] = 0.65
    img[int(size * 0.1):int(size * 0.2), int(size * 0.6):int(size * 0.95)] = 0.1
    return np.clip(img, 0.0, 1.0)


def psnr(a, b, peak=1.0):
    _check_peak(peak)
    a, b = _as_real_array(a, "a"), _as_real_array(b, "b")
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    _check_finite(a, "a")
    _check_finite(b, "b")
    mse = float(np.mean((a - b) ** 2))
    if mse == 0:
        return float("inf")
    return 10.0 * np.log10(peak ** 2 / mse)


def _omp(A, y, sparsity):
    """OMP via precomputed Gram matrix; A columns assumed unit-norm."""
    G = A.T @ A
    alpha = A.T @ y
    idx, coef = [], np.zeros(0)
    corr = alpha.copy()
    for _ in range(min(sparsity, A.shape[0])):
        j = int(np.argmax(np.abs(corr)))
        if j in idx or abs(corr[j]) < 1e-12:
            break
        idx.append(j)
        coef = np.linalg.solve(G[np.ix_(idx, idx)] + 1e-10 * np.eye(len(idx)),
                               alpha[idx])
        corr = alpha - G[:, idx] @ coef
        corr[idx] = 0.0
    s = np.zeros(A.shape[1])
    if idx:
        s[idx] = coef
    return s


def reconstruct(img, cr, method="omp", block=16, seed=0):
    """Reconstruct `img` from Gaussian block measurements at ratio `cr`.

    method: "omp" (DCT-domain OMP) or "fista" (FISTA, L1 on DCT coeffs).
    `img` must be grayscale with values in [0, 1] (scale 8-bit images by
    1/255 first); returns the reconstruction clipped to [0, 1].
    """
    if not _is_finite_number(cr) or not 0 < cr <= 1:
        raise ValueError(f"cr must be a finite number in (0, 1], got {cr!r}")
    if method not in ("omp", "fista"):
        raise ValueError(f"unknown method {method!r}")
    img = _as_real_array(img, "img")
    if img.ndim != 2:
        raise ValueError("img must be a 2-D grayscale array")
    _check_finite(img, "img")
    # The output is clipped to [0, 1] and FISTA's lambda is tuned for that
    # scale, so an out-of-range input (e.g. a 0-255 8-bit image, or a
    # zero-centred one) used to be silently destroyed by the clip --
    # reconstruct(img * 255) returned a near-white image, PSNR 7.5 dB
    # instead of 22.7 dB, with no error. Reject it; rescaling is the
    # caller's explicit choice. A hair of tolerance covers float
    # round-off in images that are nominally in [0, 1].
    if img.min() < -1e-9 or img.max() > 1.0 + 1e-9:
        raise ValueError(
            f"img values must lie in [0, 1], got range "
            f"[{img.min():g}, {img.max():g}] (scale 8-bit images by 1/255)")
    if (not isinstance(block, (int, np.integer))
            or isinstance(block, bool) or block < 1):
        raise ValueError("block must be a positive int")
    block = int(block)
    h, w = img.shape
    if h % block or w % block:
        raise ValueError("image size must be a multiple of block")
    rng = np.random.default_rng(seed)
    n = block * block
    m = max(1, int(round(cr * n)))
    phi = rng.standard_normal((m, n)) / np.sqrt(m)
    D = dct_matrix(block)
    basis = np.kron(D, D)            # 2-D DCT basis, rows = atoms
    A = phi @ basis.T                # measurements of DCT coefficients
    out = np.zeros_like(img)
    for by in range(0, h, block):
        for bx in range(0, w, block):
            x = img[by:by + block, bx:bx + block].ravel()
            y = phi @ x
            if method == "omp":
                norms = np.linalg.norm(A, axis=0)
                s = _omp(A / norms, y, sparsity=m) / norms
            elif method == "fista":
                s = _fista_l1(A, y)
            else:
                raise ValueError(f"unknown method {method!r}")
            out[by:by + block, bx:bx + block] = (basis.T @ s).reshape(block, block)
    return np.clip(out, 0.0, 1.0)


def _fista_l1(A, y, lam=0.05, iters=1000):
    """FISTA for min 0.5||A s - y||^2 + lam||s||_1 (DCT-domain sparsity)."""
    L = float(np.linalg.norm(A, 2) ** 2) + 1e-9
    s = np.zeros(A.shape[1]); z = s.copy(); t = 1.0
    for _ in range(iters):
        g = A.T @ (A @ z - y)
        s_new = np.sign(z - g / L) * np.maximum(np.abs(z - g / L) - lam / L, 0)
        t_new = (1 + np.sqrt(1 + 4 * t * t)) / 2
        z = s_new + ((t - 1) / t_new) * (s_new - s)
        s, t = s_new, t_new
    return s


def ssim(a, b, peak=1.0):
    """SSIM with 11x11 Gaussian window (sigma=1.5), K1=0.01, K2=0.03."""
    _check_peak(peak)
    a = _as_real_array(a, "a"); b = _as_real_array(b, "b")
    if a.shape != b.shape:
        raise ValueError(f"shape mismatch: {a.shape} vs {b.shape}")
    if a.ndim != 2 or min(a.shape) <= 10:
        raise ValueError("ssim needs a 2-D image larger than the 11x11 window")
    _check_finite(a, "a")
    _check_finite(b, "b")
    ax = np.arange(-5, 6)
    g = np.exp(-ax ** 2 / (2 * 1.5 ** 2)); g /= g.sum()
    def blur(x):
        x = np.apply_along_axis(lambda r: np.convolve(np.pad(r, 5, mode="edge"), g, "valid"), 1, x)
        return np.apply_along_axis(lambda r: np.convolve(np.pad(r, 5, mode="edge"), g, "valid"), 0, x)
    mu_a, mu_b = blur(a), blur(b)
    va = blur(a * a) - mu_a ** 2
    vb = blur(b * b) - mu_b ** 2
    cov = blur(a * b) - mu_a * mu_b
    c1, c2 = (0.01 * peak) ** 2, (0.03 * peak) ** 2
    m = ((2 * mu_a * mu_b + c1) * (2 * cov + c2)
         / ((mu_a ** 2 + mu_b ** 2 + c1) * (va + vb + c2)))
    return float(m[5:-5, 5:-5].mean())


def metrics_curve(ratios=(0.01, 0.04, 0.10, 0.25, 0.50), method="omp", size=64):
    """Measured (cr, PSNR dB, SSIM) of the demo pipeline per ratio."""
    img = synthetic_image(size)
    rows = []
    for cr in ratios:
        rec = reconstruct(img, cr, method=method)
        rows.append((cr, round(psnr(img, rec), 2), round(ssim(img, rec), 4)))
    return rows


def psnr_curve(ratios=(0.01, 0.04, 0.10, 0.25, 0.50), method="omp", size=64):
    """Measured PSNR of the demo pipeline at each sampling ratio."""
    img = synthetic_image(size)
    return [(cr, round(psnr(img, reconstruct(img, cr, method=method)), 2))
            for cr in ratios]
