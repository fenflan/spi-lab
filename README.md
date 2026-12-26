# spi-lab

Sampling-ratio → PSNR/SSIM reference data for single-pixel / compressive
imaging, grouped by comparable protocol, plus a zero-dependency (numpy-only)
classical reconstruction demo.

## Why grouped?

A PSNR number without its protocol is meaningless. Block-based learned
sampling in simulation (trained prior, Set11 average) and full-frame
physical single-pixel sampling (real optics, single test image) measure
different things and **must not be compared directly**. This repo keeps
four groups separate, each with source, dataset and protocol per number:

| Group | Protocol | Example (25% CR) |
|---|---|---|
| Block learned sampling | Set11 avg, learned matrix, simulation | CASNet 35.67 dB / 0.959 |
| Deep unrolling, fixed sampling | Set11 avg, 33×33 blocks, Gaussian orthogonalized | ISTA-Net+ 32.59 dB / 0.925 |
| Classical optimization | Set11 avg, 33×33 blocks, Gaussian orthogonalized | TVAL3 26.44 dB / 0.80 |
| Full-frame physical SPI | 128×128, Hadamard TV-order, TVAL3, single image | 29.06 dB @15% (SSIM 未报告) |

Full tables with per-number sources: `spi_lab/reference.py` (`GROUPS`),
printed by `examples/demo.py`. SSIM cells a source did not report are
marked 未报告 (not reported), never estimated.

## Experience band (no single source)

`EXPERIENCE_BAND` (CR 1%→22–23 dB, 4%→26.5–27, 10%→30.5–31,
25%→35.5–36.2, 50%→~41) is an empirical interval summarising recent
block-based learned-sampling results on Set11 in simulation. **It has no
single citable source** — cite a specific method row instead. A physical
system at the same ratio typically lands ~2–5 dB below simulation
(optics, detector noise, calibration, quantization); that margin is also
a rule of thumb, not a measured constant. Bit-plane/multiplexing schemes
reporting >60 dB use a different measurement model; do not compare.

## Demo protocol (measured numbers)

- Image: deterministic synthetic phantom, 64×64 grayscale, [0,1]
  (sinusoidal background + circle + rectangles). Not a photo, not Set11.
- Sampling: 16×16 non-overlapping blocks, Gaussian Φ ~ N(0, 1/m),
  m = round(CR·256), seed=0, same Φ for all blocks.
- Reconstruction: DCT-domain OMP (sparsity=m); FISTA L1 (λ=0.05, 1000 iters).
- Metrics: PSNR (peak=1.0), SSIM (11×11 Gaussian, σ=1.5).

Measured: OMP 9.61/0.070 @1% → 22.70/0.617 @50%;
FISTA 8.07/0.049 @1% → 24.61/0.717 @50% (PSNR dB / SSIM).
Classical baselines on a synthetic phantom — far below learned methods,
which is the point: they show the gap learned sampling closes.

## Reliability & limitations

- Literature numbers are transcribed from comparison tables of the cited
  papers ("as reported in …"), not re-run. Protocols differ between
  papers: ISTA-Net+ @1% is 17.42 dB in one table and 21.41 dB in another
  because the sampling protocol differs. Always check the protocol column.
- Set11 is 11 grayscale images; averages hide per-image variance, and
  block-CS simulation ignores optics/detector effects entirely.
- The demo phantom is smoother than natural images in some regions and
  sharper in others; its absolute PSNR/SSIM do not transfer to Set11.
- One seed, one image: demo curves are illustrative, not benchmarks.

## Usage

```bash
PYTHONPATH=. python3 examples/demo.py
PYTHONPATH=. python3 -m pytest tests -q   # or run tests/test_spi_lab.py
```

Export the literature table (one row per number, source and protocol
included; SSIM a source did not report stays an empty cell) and validate
the reference data before adding rows:

```python
from spi_lab import (reference_csv, reference_json, reference_markdown,
                     validate_reference)
assert validate_reference() == []
open("reference.csv", "w", newline="").write(reference_csv())
open("reference.json", "w").write(reference_json())
open("reference.md", "w").write(reference_markdown())
```

`reference_json()` is the machine-readable form of the same rows: types
survive the round trip and unreported SSIM stays `null`, never 0.
`reference_markdown()` renders one table per group with its protocol
spelled out above it, so a pasted table keeps the "compare within a
group only" context; unreported SSIM renders as `not reported`.

MIT license. numpy only.
