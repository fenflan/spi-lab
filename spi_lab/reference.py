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
import csv
import io
import json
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


def _is_number(value):
    """True for a finite int/float; bools are not numbers here."""
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value))


def experience_psnr(cr):
    """(low, high) empirical PSNR band at ratio `cr`. NOT a citable result.

    Ratios inside (0, 1] but outside the anchored band clamp to the
    nearest anchor; anything else (NaN, inf, cr > 1, bool, non-number)
    raises ValueError instead of silently returning the top anchor."""
    if not _is_number(cr) or not 0 < cr <= 1:
        raise ValueError(f"sampling ratio must be a finite number in (0, 1], got {cr!r}")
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


def validate_reference(groups=None, band=None):
    """Return a list of data problems (empty when the reference is valid).

    Intended for contributors adding literature rows: it enforces the
    house rules mechanically -- every method needs a source, every group
    a protocol, ratios strictly increasing within (0, 1], finite PSNR,
    and SSIM either None (not reported, never estimated) or in [-1, 1].
    Malformed shapes (non-dict groups/methods, string rows, bool or NaN
    numbers) are reported as errors, never raised.
    """
    groups = GROUPS if groups is None else groups
    band = EXPERIENCE_BAND if band is None else band
    errors = []
    if not isinstance(groups, dict) or not groups:
        errors.append("groups: no groups defined (expected a non-empty dict)")
        groups = groups if isinstance(groups, dict) else {}
    for key, group in groups.items():
        if not isinstance(group, dict):
            errors.append(f"{key}: group is not a dict")
            continue
        for field in ("label", "protocol"):
            value = group.get(field)
            if not isinstance(value, str) or not value.strip():
                errors.append(f"{key}: missing {field}")
        if not isinstance(group.get("comparable_within"), bool):
            errors.append(f"{key}: comparable_within must be a bool")
        methods = group.get("methods")
        if not isinstance(methods, dict) or not methods:
            errors.append(f"{key}: no methods")
            continue
        for name, method in methods.items():
            where = f"{key}/{name}"
            if not isinstance(method, dict):
                errors.append(f"{where}: method is not a dict")
                continue
            source = method.get("source")
            if not isinstance(source, str) or not source.strip():
                errors.append(f"{where}: missing source")
            rows = method.get("rows")
            if not isinstance(rows, (list, tuple)) or not rows:
                errors.append(f"{where}: no rows (expected a list of "
                              "(cr, psnr, ssim) rows)")
                continue
            prev_cr = 0.0
            for row in rows:
                if not isinstance(row, (list, tuple)) or len(row) != 3:
                    errors.append(f"{where}: row {row!r} is not (cr, psnr, ssim)")
                    continue
                cr, psnr_db, ssim = row
                if not (_is_number(cr) and 0 < cr <= 1):
                    errors.append(f"{where}: cr {cr!r} not in (0, 1]")
                elif cr <= prev_cr:
                    errors.append(f"{where}: cr {cr} not strictly increasing")
                else:
                    prev_cr = cr
                if not _is_number(psnr_db):
                    errors.append(f"{where}: psnr {psnr_db!r} is not finite")
                if ssim is not None and not (
                        _is_number(ssim) and -1 <= ssim <= 1):
                    errors.append(f"{where}: ssim {ssim!r} not None or in [-1, 1]")
    if not isinstance(band, (list, tuple)) or not band:
        errors.append("experience band: expected a non-empty list of "
                      "(cr, low, high) anchors")
        return errors
    prev_cr = 0.0
    for anchor in band:
        if not isinstance(anchor, (list, tuple)) or len(anchor) != 3:
            errors.append(f"experience band: anchor {anchor!r} is not "
                          "(cr, low, high)")
            continue
        cr, low, high = anchor
        if not (_is_number(cr) and 0 < cr <= 1) or cr <= prev_cr:
            errors.append(f"experience band: cr {cr!r} not increasing in (0, 1]")
        else:
            prev_cr = cr
        if not (_is_number(low) and _is_number(high) and low <= high):
            errors.append(f"experience band: bad interval ({low!r}, {high!r}) at {cr!r}")
    return errors


def reference_rows(groups=None):
    """Flatten GROUPS to one dict per literature number, source included."""
    groups = GROUPS if groups is None else groups
    rows = []
    for key, group in groups.items():
        for name, method in group["methods"].items():
            for cr, psnr_db, ssim in method["rows"]:
                rows.append({
                    "group": key,
                    "group_label": group["label"],
                    "comparable_within": group["comparable_within"],
                    "protocol": group["protocol"],
                    "method": name,
                    "source": method["source"],
                    "cr": cr,
                    "psnr_db": psnr_db,
                    "ssim": ssim,  # None = not reported by the source
                })
    return rows


def _md_escape(text):
    return str(text).replace("|", "\\|").replace("\r\n", " ").replace("\n", " ")


def reference_markdown(groups=None):
    """Markdown tables of the reference data, one section per group.

    Groups stay in separate sections with their protocol spelled out, so a
    pasted table cannot silently invite cross-group comparison. SSIM a
    source did not report renders as "not reported", never a number.
    """
    groups = GROUPS if groups is None else groups
    lines = ["# spi-lab reference tables", "",
             "Compare within a group only; protocols differ between groups.",
             ""]
    for group in groups.values():
        lines.append(f"## {_md_escape(group['label'])}")
        lines.append("")
        lines.append(f"Protocol: {_md_escape(group['protocol'])}")
        if not group.get("comparable_within"):
            lines.append("")
            lines.append("Note: rows in this group are single test images, "
                         "not a dataset average.")
        lines.append("")
        lines.append("| Method | CR | PSNR (dB) | SSIM | Source |")
        lines.append("|---|---|---|---|---|")
        for name, method in group["methods"].items():
            for cr, psnr_db, ssim in method["rows"]:
                ssim_cell = "not reported" if ssim is None else f"{ssim:g}"
                lines.append(
                    f"| {_md_escape(name)} | {cr * 100:g}% | {psnr_db:g} "
                    f"| {ssim_cell} | {_md_escape(method['source'])} |")
        lines.append("")
    return "\n".join(lines)


def _csv_safe(value):
    """Neutralise spreadsheet formula injection in a text cell.

    Labels/protocols/sources are contributor-supplied text; a cell starting
    with = + - @ (after optional leading whitespace, which spreadsheets
    skip) would execute as a formula when the CSV is opened in Excel or
    Sheets. Prefixing an apostrophe forces text interpretation. Numbers
    and booleans pass through untouched, so no literature value changes.
    """
    if isinstance(value, str) and value.lstrip(" \t\r\n")[:1] in (
            "=", "+", "-", "@", "|", "%"):
        return "'" + value
    return value


def reference_csv(groups=None):
    """CSV text of reference_rows(); unreported SSIM stays an empty cell.

    Text cells are formula-injection-safe (see _csv_safe)."""
    rows = reference_rows(groups)
    out = io.StringIO(newline="")
    writer = csv.DictWriter(out, fieldnames=list(rows[0]) if rows else [
        "group", "group_label", "comparable_within", "protocol", "method",
        "source", "cr", "psnr_db", "ssim"])
    writer.writeheader()
    for row in rows:
        writer.writerow({k: _csv_safe("" if k == "ssim" and v is None else v)
                         for k, v in row.items()})
    return out.getvalue()


def reference_json(groups=None, indent=2):
    """JSON text of reference_rows(), one object per literature number.

    Unlike the CSV export, types survive the round trip: ``cr``/``psnr_db``
    stay numbers, ``comparable_within`` stays a boolean, and SSIM a source
    did not report stays ``null`` -- never 0 and never an estimate.
    """
    return json.dumps(reference_rows(groups), indent=indent,
                      ensure_ascii=False) + "\n"
