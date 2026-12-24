import copy
import csv
import io

import numpy as np
from spi_lab import (GROUPS, experience_psnr, expected_real_psnr,
                     synthetic_image, reconstruct, psnr, ssim, metrics_curve,
                     validate_reference, reference_rows, reference_csv)

def test_experience_band_monotonic_and_anchored():
    assert experience_psnr(0.01) == (22.0, 23.0)
    lo25, hi25 = experience_psnr(0.25)
    assert 35.5 <= lo25 < hi25 <= 36.2
    assert experience_psnr(0.04)[0] < experience_psnr(0.10)[0]

def test_real_system_margin():
    lo, hi = expected_real_psnr(0.25)
    assert (lo, hi) == (35.5 - 5.0, 36.2 - 2.0)

def test_groups_have_sources_and_no_invented_ssim():
    for g in GROUPS.values():
        assert g["protocol"]
        for m in g["methods"].values():
            assert m["source"]
            for cr, p, s in m["rows"]:
                assert 0 < cr <= 1 and p > 0
                assert s is None or 0 <= s <= 1

def test_psnr_ssim_identity():
    img = synthetic_image(32)
    assert psnr(img, img) == float("inf")
    assert abs(ssim(img, img) - 1.0) < 1e-6

def test_reconstruction_improves_with_ratio():
    rows = metrics_curve(ratios=(0.04, 0.50), method="fista")
    assert rows[1][1] > rows[0][1] + 5      # PSNR rises with CR
    assert rows[1][2] > rows[0][2]          # SSIM rises with CR
    img = synthetic_image(64)
    rec = reconstruct(img, 0.25, method="omp")
    assert rec.shape == img.shape and rec.min() >= 0 and rec.max() <= 1


def test_reference_validation_and_csv_export():
    assert validate_reference() == []
    rows = reference_rows()
    expected = sum(len(m["rows"]) for g in GROUPS.values()
                   for m in g["methods"].values())
    assert len(rows) == expected
    assert all(r["source"] and r["protocol"] for r in rows)
    parsed = list(csv.DictReader(io.StringIO(reference_csv())))
    assert len(parsed) == expected
    # SSIM the source did not report must stay empty, never estimated.
    physical = [r for r in parsed if r["group"] == "full_frame_physical_spi"]
    assert physical and all(r["ssim"] == "" for r in physical)
    assert all(r["ssim"] != "" for r in parsed
               if r["group"] == "block_learned_sampling")

def test_reference_validation_catches_bad_rows():
    bad = copy.deepcopy(GROUPS)
    bad["block_learned_sampling"]["methods"]["CASNet"]["source"] = ""
    bad["block_learned_sampling"]["methods"]["CSNet"]["rows"] = [
        (0.25, 33.07, 1.5), (0.10, float("inf"), 0.5)]
    errors = validate_reference(groups=bad)
    assert any("missing source" in e for e in errors)
    assert any("ssim" in e for e in errors)
    assert any("not strictly increasing" in e for e in errors)
    assert any("psnr" in e for e in errors)

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)
