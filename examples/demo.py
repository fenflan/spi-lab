"""Demo protocol (exactly what the measured numbers below mean):
- Image: deterministic synthetic phantom, 64x64 grayscale, values in [0,1]
  (smooth sinusoidal background + circle + rectangles; NOT a photo, NOT Set11)
- Sampling: non-overlapping 16x16 blocks; per block Gaussian matrix
  Phi ~ N(0, 1/m), m = round(cr*256), seed=0, same Phi for all blocks
- Reconstruction: DCT-domain OMP (sparsity=m) and FISTA L1 (lambda=0.05,
  1000 iters). Classical baselines -- expect far below learned methods.
- Metrics: PSNR (peak=1.0) and SSIM (11x11 Gaussian window, sigma=1.5)
"""
from spi_lab import curve, metrics_curve, GROUPS

omp = {cr: (p, s) for cr, p, s in metrics_curve(method="omp")}
fista = {cr: (p, s) for cr, p, s in metrics_curve(method="fista")}
print("Measured demo (synthetic phantom, see protocol in module docstring)")
print(f"{'CR':>5} {'OMP PSNR':>9} {'OMP SSIM':>9} {'FISTA PSNR':>11} {'FISTA SSIM':>11}")
for cr in omp:
    print(f"{cr:5.0%} {omp[cr][0]:9.2f} {omp[cr][1]:9.4f} "
          f"{fista[cr][0]:11.2f} {fista[cr][1]:11.4f}")

print("\nExperience band (NO single source; Set11 block learned sampling, "
      "simulation) and hardware-margin estimate:")
for row in curve():
    print(f"  CR {row['cr']:5.0%}: sim {row['sim_low']:.1f}-{row['sim_high']:.1f} dB, "
          f"real-system estimate {row['real_low']:.1f}-{row['real_high']:.1f} dB")

print("\nLiterature groups (compare within a group only):")
for g in GROUPS.values():
    print(f"\n[{g['label']}] {g['protocol']}")
    for name, m in g["methods"].items():
        cells = "  ".join(
            f"{cr:.0%}: {p:.2f}dB/{'未报告' if s is None else format(s, '.3f')}"
            for cr, p, s in m["rows"])
        print(f"  {name}: {cells}\n    source: {m['source']}")
