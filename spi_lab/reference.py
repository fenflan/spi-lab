"""Sampling-ratio -> PSNR/SSIM reference data, grouped by comparable protocol.

Reliability rules enforced here:
- Every literature number carries its source (paper/table), dataset and
  protocol. Numbers copied from another paper's comparison table are marked
  "as reported in ..."; protocols differ between papers, which is why the
  same method (e.g. ISTA-Net+) shows different numbers in different tables.
- The smooth "experience band" has NO single source. It is an empirical
  interval summarising recent block-based learned-sampling results on Set11
  (simulation). Do not cite it as a paper result.
- Groups are internally comparable only. Cross-group comparison is invalid:
  block learned sampling (simulation, trained prior) vs full-frame physical
  sampling (real optics/detector, no training set) measure different things.
- SSIM cells a source did not report are None ("not reported"), never
  estimated.
"""
import math

# --- Empirical experience band: NO single source, do not cite as a result ---
# Set11 grayscale, block-based learned sampling, simulation, recent methods.
EXPERIENCE_BAND = [  # (cr, psnr_low, psnr_high)
    (0.01, 22.0, 23.0), (0.04, 26.5, 27.0), (0.10, 30.5, 31.0),
    (0.25, 35.5, 36.2), (0.50, 40.5, 41.5),
]
# Rule of thumb, also without a single source: a physical system at the same
# ratio typically lands ~2-5 dB below its simulation (optics, detector
# noise, calibration, quantization). Treat as planning margin, not a law.
REAL_SYSTEM_GAP_DB = (2.0, 5.0)

# --- Literature rows: (cr, psnr_db, ssim or None) per method ---
GROUPS = {
    "block_learned_sampling": {
        "label": "Block-based learned sampling (simulation)",
        "protocol": "Set11 (11 grayscale images, average), block CS, learned "
                    "sampling matrix, simulation only, trained reconstruction",
        "comparable_within": True,
        "methods": {
            "CASNet": {
                "source": "as reported in MOSAIC (arXiv:2306.00906), Table 1",
                "rows": [(0.01, 21.97, 0.614), (0.04, 26.41, 0.815),
                         (0.10, 30.36, 0.901), (0.25, 35.67, 0.959),
                         (0.50, 40.93, 0.983)]},
            "OPINE-Net": {
                "source": "as reported in MB-RACS (arXiv:2402.16855), Table 1",
                "rows": [(0.01, 21.40, 0.5795), (0.04, 25.92, 0.7866),
                         (0.10, 29.82, 0.8831), (0.25, 35.26, 0.9518),
                         (0.50, 40.78, 0.9808)]},
            "CSNet": {
                "source": "as reported in MB-RACS (arXiv:2402.16855), Table 1",
                "rows": [(0.01, 20.91, 0.5504), (0.04, 24.89, 0.7492),
                         (0.10, 28.31, 0.8590), (0.25, 33.07, 0.9360),
                         (0.50, 37.92, 0.9723)]},
        },
    },
    "deep_unrolling_fixed_sampling": {
        "label": "Deep unrolling, fixed Gaussian sampling (simulation)",
        "protocol": "Set11 average, 33x33 blocks, Gaussian sensing matrix "
                    "row-orthogonalized, noiseless, simulation only",
        "comparable_within": True,
        "methods": {
            "ISTA-Net+": {
                "source": "as reported in Wang et al., CVPR 2025 (Proximal "
                          "Algorithm Unrolling), Table 2; differs from the "
                          "MB-RACS table value (21.41 @1%) because the "
                          "sampling protocol differs",
                "rows": [(0.01, 17.42, 0.4029), (0.04, 21.32, 0.6037),
                         (0.10, 26.64, 0.8087), (0.25, 32.59, 0.9254),
                         (0.50, 38.11, 0.9707)]},
        },
    },
    "classical_optimization": {
        "label": "Classical optimization (TV / AMP), fixed sampling",
        "protocol": "Set11 average, 33x33 blocks, Gaussian sensing matrix "
                    "row-orthogonalized, noiseless, simulation only",
        "comparable_within": True,
        "methods": {
            "TVAL3": {
                "source": "as reported in Pang et al., Self-supervised "
                          "Bayesian Deep Learning for Image Recovery, Table 2",
                "rows": [(0.04, 17.45, 0.41), (0.10, 21.35, 0.59),
                         (0.25, 26.44, 0.80), (0.40, 30.52, 0.90)]},
            "D-AMP": {
                "source": "as reported in Pang et al., Table 2 (same protocol)",
                "rows": [(0.04, 15.69, 0.35), (0.10, 21.16, 0.60),
                         (0.25, 28.21, 0.85), (0.40, 33.49, 0.93)]},
        },
    },
    "full_frame_physical_spi": {
        "label": "Full-frame physical single-pixel imaging",
        "protocol": "128x128 full frame, Hadamard masks (TV ascending order), "
                    "TVAL3 reconstruction; single test images, not a dataset "
                    "average -- NOT comparable with the block-CS groups above",
        "comparable_within": False,
        "methods": {
            "Hadamard TV-order + TVAL3": {
                "source": "Stantchev et al., Sci Rep 2020, 10:9338 "
                          "(doi:10.1038/s41598-020-66371-5)",
                "rows": [(0.05, 23.8, None),   # SSIM not reported for this point
                         (0.15, 29.06, None),  # natural image, SSIM not reported
                         (0.40, 34.29, None)]},
        },
    },
}


def experience_psnr(cr):
    """(low, high) empirical PSNR band at ratio `cr`. NOT a citable result."""
    if cr <= 0:
        raise ValueError("sampling ratio must be positive")
    pts = EXPERIENCE_BAND
    if cr <= pts[0][0]:
        return pts[0][1], pts[0][2]
    if cr >= pts[-1][0]:
        return pts[-1][1], pts[-1][2]
    for (c0, lo0, hi0), (c1, lo1, hi1) in zip(pts, pts[1:]):
        if c0 <= cr <= c1:
            t = (math.log(cr) - math.log(c0)) / (math.log(c1) - math.log(c0))
            return lo0 + t * (lo1 - lo0), hi0 + t * (hi1 - hi0)
    raise AssertionError("unreachable")


def expected_real_psnr(cr):
    """Experience band minus the 2-5 dB simulation->hardware margin."""
    lo, hi = experience_psnr(cr)
    return lo - REAL_SYSTEM_GAP_DB[1], hi - REAL_SYSTEM_GAP_DB[0]


def curve(ratios=(0.01, 0.04, 0.10, 0.25, 0.50)):
    rows = []
    for cr in ratios:
        lo, hi = experience_psnr(cr)
        rlo, rhi = expected_real_psnr(cr)
        rows.append({"cr": cr, "sim_low": round(lo, 2), "sim_high": round(hi, 2),
                     "real_low": round(rlo, 2), "real_high": round(rhi, 2)})
    return rows
