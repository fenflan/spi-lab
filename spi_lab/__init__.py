"""spi-lab: protocol-grouped PSNR/SSIM reference + classical CS demo."""
from .reference import (EXPERIENCE_BAND, GROUPS, experience_psnr,
                        expected_real_psnr, curve, validate_reference,
                        reference_rows, reference_csv, reference_markdown,
                        reference_json)
from .reconstruct import (synthetic_image, reconstruct, psnr, ssim,
                          psnr_curve, metrics_curve)

__version__ = "0.1.0"
__all__ = ["EXPERIENCE_BAND", "GROUPS", "experience_psnr",
           "expected_real_psnr", "curve", "validate_reference",
           "reference_rows", "reference_csv", "reference_markdown",
           "reference_json",
           "synthetic_image", "reconstruct",
           "psnr", "ssim", "psnr_curve", "metrics_curve"]
