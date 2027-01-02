import copy
import csv
import io
import json

import numpy as np
from spi_lab import (GROUPS, experience_psnr, expected_real_psnr,
                     synthetic_image, reconstruct, psnr, ssim, metrics_curve,
                     validate_reference, reference_rows, reference_csv,
                     reference_markdown, reference_json)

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

def test_reference_markdown_grouped_with_protocols():
    md = reference_markdown()
    # One section per group, protocol spelled out, sources carried along.
    for g in GROUPS.values():
        assert f"## {g['label']}" in md
        assert g["protocol"] in md
        for m in g["methods"].values():
            assert m["source"] in md
    assert "Compare within a group only" in md
    # Every literature number appears exactly once as a table row.
    data_rows = [ln for ln in md.splitlines()
                 if ln.startswith("| ") and "Method" not in ln
                 and "---" not in ln]
    expected = sum(len(m["rows"]) for g in GROUPS.values()
                   for m in g["methods"].values())
    assert len(data_rows) == expected
    # Unreported SSIM renders as text, never an invented number.
    physical = [ln for ln in data_rows if "Hadamard" in ln]
    assert physical and all("not reported" in ln for ln in physical)
    assert "| CASNet | 25% | 35.67 | 0.959 |" in md

def test_reference_markdown_escapes_pipes():
    custom = {"g": {"label": "A|B", "protocol": "p|q",
                    "comparable_within": True,
                    "methods": {"M|x": {"source": "s|t",
                                        "rows": [(0.1, 20.0, None)]}}}}
    md = reference_markdown(groups=custom)
    assert "## A\\|B" in md and "| M\\|x | 10% | 20 | not reported | s\\|t |" in md

def test_reference_json_round_trip_preserves_types_and_null_ssim():
    parsed = json.loads(reference_json())
    # Exact round trip of the flattened rows: no number added or altered.
    assert parsed == reference_rows()
    assert all(isinstance(r["cr"], float) and isinstance(r["psnr_db"], float)
               for r in parsed)
    assert all(isinstance(r["comparable_within"], bool) for r in parsed)
    # SSIM the source did not report is null, never 0 or an estimate.
    physical = [r for r in parsed if r["group"] == "full_frame_physical_spi"]
    assert physical and all(r["ssim"] is None for r in physical)
    assert all(isinstance(r["ssim"], float) for r in parsed
               if r["group"] == "block_learned_sampling")
    assert reference_json().endswith("\n")
    # Custom groups export too, compact form included.
    custom = {"g": {"label": "L", "protocol": "P", "comparable_within": False,
                    "methods": {"M": {"source": "S",
                                      "rows": [(0.1, 20.0, None)]}}}}
    assert json.loads(reference_json(groups=custom, indent=None)) == [
        {"group": "g", "group_label": "L", "comparable_within": False,
         "protocol": "P", "method": "M", "source": "S",
         "cr": 0.1, "psnr_db": 20.0, "ssim": None}]

def test_experience_band_rejects_invalid_ratio():
    # NaN used to fall through to an AssertionError; inf / cr > 1 / True
    # silently clamped to the top of the band. A sampling ratio is a
    # finite number in (0, 1] -- anything else is a caller bug.
    for bad in (float("nan"), float("inf"), 1.5, True, "0.1", None):
        try:
            experience_psnr(bad)
        except ValueError:
            continue
        raise AssertionError(f"experience_psnr({bad!r}) did not raise")
    # Ratios inside (0, 1] but outside the anchored range still clamp.
    assert experience_psnr(0.001) == experience_psnr(0.01)
    assert experience_psnr(1.0) == experience_psnr(0.50)

def test_reference_validation_reports_malformed_structure():
    # The validator is the contributor-facing gate: malformed shapes must
    # come back as error strings, never crash it, and bools are not numbers
    # (a (True, True, True) row used to validate clean).
    cases = [
        ({"groups": [1]}, "groups"),
        ({"groups": {"g": "x"}}, "g"),
        ({"groups": {"g": {"label": "L", "protocol": "P",
                           "comparable_within": True,
                           "methods": {"M": "x"}}}}, "g/M"),
        ({"groups": {"g": {"label": "L", "protocol": "P",
                           "comparable_within": True,
                           "methods": {"M": {"source": "S",
                                             "rows": "abc"}}}}}, "rows"),
        ({"groups": {"g": {"label": "L", "protocol": "P",
                           "comparable_within": True,
                           "methods": {"M": {"source": "S",
                                             "rows": [(True, True, True)]}}}}},
         "cr"),
        ({"band": [(0.1, 20.0)]}, "experience band"),
        ({"band": "nope"}, "experience band"),
        ({"band": [(True, 20.0, 21.0)]}, "experience band"),
    ]
    for kwargs, needle in cases:
        errors = validate_reference(**kwargs)
        assert errors and any(needle in e for e in errors), (kwargs, errors)

def test_metric_and_reconstruct_boundaries():
    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    assert raises(lambda: psnr(np.zeros((4, 4)), np.zeros((4, 1))))
    assert raises(lambda: ssim(np.zeros((8, 8)), np.zeros((8, 8))))
    assert raises(lambda: ssim(np.zeros((32, 32)), np.zeros((32, 16))))
    assert raises(lambda: reconstruct(synthetic_image(64), 0.25, method="bogus"))
    assert raises(lambda: reconstruct(np.zeros((64, 64, 3)), 0.25))
    assert raises(lambda: reconstruct(synthetic_image(64), 0.25, block=0))


def test_reference_csv_neutralises_formula_injection():
    # Contributor text starting with = + - @ executes as a spreadsheet
    # formula when the CSV is opened; it must be forced to text, while
    # the numeric literature values stay exactly as reported.
    custom = {"g": {"label": "=2+5+cmd|' /C calc'!A0",
                    "protocol": " @SUM(1+1)",
                    "comparable_within": True,
                    "methods": {"+evil": {"source": "-2+3",
                                          "rows": [(0.1, 20.0, None)]}}}}
    parsed = list(csv.DictReader(io.StringIO(reference_csv(groups=custom))))
    assert parsed[0]["group_label"].startswith("'=")
    assert parsed[0]["protocol"].startswith("' @")
    assert parsed[0]["method"] == "'+evil"
    assert parsed[0]["source"] == "'-2+3"
    assert parsed[0]["cr"] == "0.1" and parsed[0]["psnr_db"] == "20.0"
    assert parsed[0]["ssim"] == ""  # still empty, never estimated
    # Ordinary text is untouched.
    assert all(not r["source"].startswith("'")
               for r in csv.DictReader(io.StringIO(reference_csv())))

def test_nonfinite_and_invalid_numeric_inputs_raise():
    # NaN/inf pixels used to propagate silently into a NaN reconstruction
    # and NaN metrics; peak=0 made psnr return -inf with only a warning;
    # cr=True was accepted as cr=1 and cr="0.25" raised TypeError, not
    # the ValueError every other bad argument raises.
    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    img = synthetic_image(32)
    nan_img = img.copy(); nan_img[0, 0] = np.nan
    inf_img = np.full((32, 32), np.inf)
    assert raises(lambda: reconstruct(nan_img, 0.25))
    assert raises(lambda: reconstruct(inf_img, 0.25))
    assert raises(lambda: reconstruct(np.zeros((0, 0)), 0.25))
    assert raises(lambda: reconstruct(img, True))
    assert raises(lambda: reconstruct(img, "0.25"))
    assert raises(lambda: reconstruct(img, float("nan")))
    assert raises(lambda: reconstruct(img, 0.25, block=True))
    assert raises(lambda: psnr(nan_img, img))
    assert raises(lambda: psnr(np.zeros((0, 0)), np.zeros((0, 0))))
    assert raises(lambda: psnr(img, img, peak=0))
    assert raises(lambda: psnr(img, img, peak=-1.0))
    assert raises(lambda: psnr(img, img, peak=float("nan")))
    assert raises(lambda: ssim(nan_img, img))
    assert raises(lambda: ssim(img, img, peak=0))
    assert raises(lambda: ssim(img, img, peak=float("inf")))
    # Valid calls are unaffected, numpy scalars included.
    assert np.isfinite(reconstruct(img, np.float64(0.25))).all()
    assert psnr(img, img, peak=np.float64(1.0)) == float("inf")

def test_complex_inputs_raise_instead_of_dropping_imaginary_part():
    # np.asarray(complex_img, float) only warned and discarded the
    # imaginary part: psnr(img + 1j*img, img) was inf and ssim was 1.0,
    # claiming two different images were identical, and reconstruct
    # silently rebuilt only the real part. Grayscale data is real --
    # complex input is a caller bug and must raise ValueError.
    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    img = synthetic_image(32)
    assert raises(lambda: psnr(img + 1j * img, img))
    assert raises(lambda: psnr(img, img + 1j))
    assert raises(lambda: ssim(img + 1j, img))
    assert raises(lambda: reconstruct(img + 5j, 0.25))
    # Even zero imaginary part is rejected: taking .real is the caller's
    # explicit choice, not something to guess at.
    assert raises(lambda: psnr(img.astype(complex), img))
    # Real inputs (arrays and plain lists) are unaffected.
    assert psnr(img, img) == float("inf")
    assert abs(ssim(img, img) - 1.0) < 1e-6
    assert np.isfinite(reconstruct(img.tolist(), 0.25)).all()

def test_reconstruct_rejects_out_of_range_image():
    # The reconstruction is clipped to [0, 1], so a standard 0-255 8-bit
    # image (or a zero-centred one) used to be silently destroyed by the
    # clip: reconstruct(img * 255) returned a near-white image at 7.5 dB
    # instead of the 22.7 dB the same image scores in [0, 1], no error.
    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    img = synthetic_image(64)
    assert raises(lambda: reconstruct(img * 255, 0.5))
    assert raises(lambda: reconstruct(img * 255, 0.5, method="fista"))
    assert raises(lambda: reconstruct(img - 0.5, 0.5))
    assert raises(lambda: reconstruct(img + 0.5, 0.5))
    # In-range inputs are unaffected, endpoints and float round-off
    # included; rescaling an 8-bit image by 1/255 works as before.
    assert np.isfinite(reconstruct(img, 0.5)).all()
    assert np.isfinite(reconstruct(np.zeros((32, 32)), 0.5)).all()
    assert np.isfinite(reconstruct(np.ones((32, 32)), 0.5)).all()
    assert np.isfinite(reconstruct(img * (1 + 1e-12), 0.5)).all()
    rec = reconstruct((img * 255).round() / 255.0, 0.5)
    assert psnr(img, rec) > 20

def test_metrics_do_not_overflow_on_extreme_finite_inputs():
    # The direct formulas squared peak / pixels / differences, so finite
    # but extreme inputs over- or underflowed: a difference equal to
    # peak=1e-308 returned PSNR inf (claiming identical images) instead
    # of 0 dB, peak=1e200 raised OverflowError, identical constant
    # images at 1e200 returned SSIM NaN, and the same pair rescaled by
    # 1e150 or 1e-150 returned NaN instead of the unscaled SSIM.
    img = synthetic_image(32)
    # Overflow / invalid / divide-by-zero must not occur; underflow to
    # zero for values negligible next to the scale is benign and ignored.
    with np.errstate(over="raise", invalid="raise", divide="raise",
                     under="ignore"):
        for scale in (1e-308, 1e-200, 1.0, 1e200, 1e308):
            # Difference == peak at any scale is exactly 0 dB.
            assert abs(psnr(np.zeros((2, 2)), np.full((2, 2), scale),
                            peak=scale)) < 1e-9
        assert abs(psnr(np.zeros((2, 2)), np.ones((2, 2)),
                        peak=1e308) - 6160.0) < 1e-9
        assert abs(psnr(np.full((2, 2), 1e308),
                        np.full((2, 2), -1e308)) + 6166.02059991328) < 1e-9
        assert psnr(np.full((2, 2), 1e308),
                    np.full((2, 2), 1e308)) == float("inf")
        # Identical images score SSIM 1 at any scale / peak.
        for value, peak in ((1e200, 1.0), (1e200, 1e200),
                            (1e-200, 1e-200), (0.0, 1e-308)):
            const = np.full((32, 32), value)
            assert ssim(const, const, peak=peak) == 1.0
        assert ssim(img, img, peak=1e308) == 1.0
        # SSIM is scale-invariant when peak scales with the images.
        base = ssim(img, img + 0.1)
        for scale in (255.0, 1e150, 1e-150):
            assert abs(ssim(img * scale, (img + 0.1) * scale,
                            peak=scale) - base) < 1e-9
    # Ordinary-scale values are unchanged.
    assert abs(psnr(img, img + 0.1) - 20.0) < 1e-9
    assert abs(base - 0.9637710928881748) < 1e-12

def test_synthetic_image_rejects_non_integer_size():
    # A float size used to slip through np.mgrid slicing and silently
    # return an image of a different size than requested
    # (synthetic_image(64.5) was 65x65, synthetic_image(63.5) was 64x64),
    # True meant 1x1, 0 meant an empty image, and "64" raised
    # AttributeError from numpy internals. Size is a positive int, the
    # same contract reconstruct already enforces for `block`.
    def raises(fn):
        try:
            fn()
        except ValueError:
            return True
        return False
    for bad in (64.5, 63.5, 0, -5, True, "64", None, float("nan")):
        assert raises(lambda bad=bad: synthetic_image(bad)), bad
    assert raises(lambda: metrics_curve((0.25,), size=63.5))
    # Valid sizes are unaffected, numpy integers included, and the
    # returned shape is exactly the size asked for.
    assert synthetic_image(32).shape == (32, 32)
    assert synthetic_image(np.int64(16)).shape == (16, 16)
    assert synthetic_image(1).shape == (1, 1)

if __name__ == "__main__":
    for name, fn in sorted(globals().items()):
        if name.startswith("test_"):
            fn(); print("ok", name)

