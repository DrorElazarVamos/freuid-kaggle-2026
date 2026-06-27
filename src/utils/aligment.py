import numpy as np
import cv2
from dataclasses import dataclass

@dataclass
class AlignmentLines:
    row_t  : np.ndarray
    row_b  : np.ndarray
    col_l  : np.ndarray
    col_r  : np.ndarray
    y_start: int = 0


# ── internal helpers ──────────────────────────────────────────────────────────

def _find_runs(bool_array: np.ndarray, min_run: int) -> list[tuple[int, int]]:
    """
    Return (start, end) of every True-run whose length >= min_run.
    'end' is exclusive (numpy-slice style).
    """
    runs:  list[tuple[int, int]] = []
    in_run = False
    start  = 0

    for i, val in enumerate(bool_array):
        if val and not in_run:
            in_run = True
            start  = i
        elif not val and in_run:
            in_run = False
            if (i - start) >= min_run:
                runs.append((start, i))

    if in_run and (len(bool_array) - start) >= min_run:
        runs.append((start, int(len(bool_array))))

    return runs


def _boundary_first(bool_2d: np.ndarray, axis: int) -> np.ndarray:
    """
    For each slice along `axis`, return the index of the first True value.
    Returns -1 where no True value exists.

    axis=0 → per-column first True row   (used for row_t)
    axis=1 → per-row    first True col   (used for col_l)
    """
    has_any = bool_2d.any(axis=axis)
    idx     = np.argmax(bool_2d, axis=axis)
    return np.where(has_any, idx, -1)


def _boundary_last(bool_2d: np.ndarray, axis: int) -> np.ndarray:
    """
    For each slice along `axis`, return the index of the last True value.
    Returns -1 where no True value exists.

    axis=0 → per-column last True row    (used for row_b)
    axis=1 → per-row    last True col    (used for col_r)
    """
    has_any  = bool_2d.any(axis=axis)
    size     = bool_2d.shape[axis]
    if axis == 0:
        flipped = bool_2d[::-1, :]
    else:
        flipped = bool_2d[:, ::-1]
    idx_from_end = np.argmax(flipped, axis=axis)
    idx          = (size - 1) - idx_from_end
    return np.where(has_any, idx, -1)


# ── main extraction ───────────────────────────────────────────────────────────

def extract_alignment_lines(
    binary_mask      : np.ndarray,
    density_threshold: float = 0.01,
    min_run          : int   = 5,
) -> dict[str, AlignmentLines]:
    """
    Detect all content regions in `binary_mask` and return their alignment
    lines.

    Parameters
    ----------
    binary_mask       : uint8 ndarray, shape (H, W).
                        255 = ink / content pixel, 0 = background.
    density_threshold : A row is considered 'content' when the fraction of
                        non-zero pixels exceeds this value.
    min_run           : Minimum consecutive content rows to constitute a
                        region (filters single-pixel noise rows).

    Returns
    -------
    dict  "region_0", "region_1", ... ordered top-to-bottom.
    Each value is an AlignmentLines instance.
    """
    if binary_mask.ndim != 2:
        raise ValueError("binary_mask must be a 2-D array (H, W).")

    H, W = binary_mask.shape
    bool_mask = binary_mask > 0

    # ── 1. horizontal projection → content bands ─────────────────────────────
    h_proj     = bool_mask.sum(axis=1) / W          # density per row, shape (H,)
    is_content = h_proj > density_threshold
    bands      = _find_runs(is_content, min_run)    # [(y0, y1), ...]

    regions: dict[str, AlignmentLines] = {}

    for idx, (y0, y1) in enumerate(bands):
        band = bool_mask[y0:y1, :]                  # shape (band_H, W)

        # ── 2. row_t / row_b : per-column top and bottom boundary ────────────
        #    These are absolute row indices in the full document.
        row_t = _boundary_first(band, axis=0)
        row_b = _boundary_last (band, axis=0)

        # Shift to absolute document coordinates
        row_t = np.where(row_t >= 0, row_t + y0, -1)
        row_b = np.where(row_b >= 0, row_b + y0, -1)

        # ── 3. col_l / col_r : per-row left and right boundary ───────────────
        #    These are column indices; row position = y0 + array_index.
        col_l = _boundary_first(band, axis=1)
        col_r = _boundary_last (band, axis=1)

        regions[f"region_{idx}"] = AlignmentLines(
            row_t   = row_t,    # shape (W,)
            row_b   = row_b,    # shape (W,)
            col_l   = col_l,    # shape (band_H,)
            col_r   = col_r,    # shape (band_H,)
            y_start = y0,
        )

    return regions


# ── region labelling ──────────────────────────────────────────────────────────

def label_regions(
    regions    : dict[str, AlignmentLines],
    binary_mask: np.ndarray,
) -> dict[str, AlignmentLines]:
    """
    Assign semantic labels to regions extracted by extract_alignment_lines.

    The photo region is identified as the one with the lowest ink density
    (fewest content pixels relative to its area).  All other regions are
    labelled as text bands ordered top-to-bottom.

    Returns
    -------
    dict with keys:
        "photo"    → AlignmentLines of the profile picture region
        "text_0"   → topmost text band
        "text_1"   → next text band
        ...
    """
    bool_mask = binary_mask > 0
    densities : dict[str, float] = {}

    for key, aln in regions.items():
        valid_t = aln.row_t[aln.row_t >= 0]
        valid_b = aln.row_b[aln.row_b >= 0]
        if len(valid_t) == 0 or len(valid_b) == 0:
            densities[key] = 1.0          # treat degenerate region as text
            continue
        y0 = int(valid_t.min())
        y1 = int(valid_b.max()) + 1
        band_area = (y1 - y0) * binary_mask.shape[1]
        if band_area == 0:
            densities[key] = 1.0
            continue
        densities[key] = bool_mask[y0:y1, :].sum() / band_area

    photo_key = min(densities, key=densities.get)

    labeled: dict[str, AlignmentLines] = {"photo": regions[photo_key]}

    text_keys = sorted(k for k in regions if k != photo_key)
    for i, k in enumerate(text_keys):
        labeled[f"text_{i}"] = regions[k]

    return labeled


# ── alignment scoring ─────────────────────────────────────────────────────────

def alignment_score(line: np.ndarray) -> dict:
    """
    Fit a least-squares line to a boundary array and return skew metrics.

    Parameters
    ----------
    line : 1-D ndarray of row or column indices. -1 = no content (ignored).

    Returns
    -------
    dict with:
        slope         : float  pixels/pixel — gradient of the fitted line.
                        Near 0 means straight and horizontal/vertical.
        residual_std  : float  standard deviation of fit residuals in pixels.
                        Low = clean straight edge; high = ragged or skewed.
        n_samples     : int    number of valid (non -1) points used.

    Interpretation of residual_std
    --------------------------------
    < 2    : clean printed boundary, well aligned
    2–8    : minor noise, acceptable
    8–20   : feathered edge, soft border, or slight skew
    > 20   : pasted at angle, non-rectilinear, or heavy distortion
    """
    valid = line[line >= 0]
    if len(valid) < 10:
        return {"slope": None, "residual_std": None, "n_samples": len(valid)}

    x         = np.where(line >= 0)[0].astype(np.float64)
    y         = valid.astype(np.float64)
    slope, intercept = np.polyfit(x, y, 1)
    residuals = y - (slope * x + intercept)

    return {
        "slope"        : float(slope),
        "residual_std" : float(residuals.std()),
        "n_samples"    : int(len(valid)),
    }


# ── cropping ──────────────────────────────────────────────────────────────────

def crop_from_alignment(aln: AlignmentLines, doc_bgr: np.ndarray) -> np.ndarray:
    """
    Derive a tight bounding box from AlignmentLines and return the crop.

    Uses the min/max of all valid (non -1) values across all four boundary
    arrays, so the box is always the tightest rectangle that encloses all
    detected content in the region.
    """
    valid_t = aln.row_t[aln.row_t >= 0]
    valid_b = aln.row_b[aln.row_b >= 0]
    valid_l = aln.col_l[aln.col_l >= 0]
    valid_r = aln.col_r[aln.col_r >= 0]

    if not (len(valid_t) and len(valid_b) and len(valid_l) and len(valid_r)):
        raise ValueError("AlignmentLines contain insufficient valid data to crop.")

    y0 = int(valid_t.min())
    y1 = int(valid_b.max()) + 1
    x0 = int(valid_l.min())
    x1 = int(valid_r.max()) + 1

    return doc_bgr[y0:y1, x0:x1]


# ── binary mask generation (convenience) ─────────────────────────────────────

def make_binary_mask(
    doc_bgr          : np.ndarray,
    morph_kernel_size: int = 2,
) -> np.ndarray:
    """
    Convert a BGR document image to a binary ink mask using Otsu thresholding.

    Returns uint8 array (H, W), 255 = ink, 0 = background.
    """
    gray    = cv2.cvtColor(doc_bgr, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 0, 255,
                            cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    if morph_kernel_size > 1:
        k    = cv2.getStructuringElement(cv2.MORPH_RECT,
                                         (morph_kernel_size, morph_kernel_size))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, k)
    return mask


def extract_photo_crop(
    doc_bgr          : np.ndarray,
    density_threshold: float = 0.01,
    min_run          : int   = 5,
) -> tuple[np.ndarray | None, dict[str, AlignmentLines], dict[str, dict]]:
    """
    End-to-end: BGR document → photo crop + all alignment data.

    Returns
    -------
    crop     : BGR ndarray of the profile photo, or None if not found.
    labeled  : dict of labelled AlignmentLines ("photo", "text_0", ...).
    scores   : dict mapping region_label → {row_t, row_b, col_l, col_r} scores.
               Each score is the output of alignment_score().
    """
    mask    = make_binary_mask(doc_bgr)
    regions = extract_alignment_lines(mask, density_threshold, min_run)

    if not regions:
        return None, {}, {}

    labeled = label_regions(regions, mask)
    scores  : dict[str, dict] = {}

    for label, aln in labeled.items():
        scores[label] = {
            "row_t": alignment_score(aln.row_t),
            "row_b": alignment_score(aln.row_b),
            "col_l": alignment_score(aln.col_l),
            "col_r": alignment_score(aln.col_r),
        }

    try:
        crop = crop_from_alignment(labeled["photo"], doc_bgr)
    except (KeyError, ValueError):
        crop = None

    return crop, labeled, scores

# --- check overall alignment ---------------------------
# if all line are parallel and therefore aligned 
def dry_check(lines: AlignmentLines) -> bool:
    if AlignmentLines.row_b.size() != AlignmentLines.row_t.size() or AlignmentLines.col_l.size != AlignmentLines.col_r.size:
        return False
    return np.equal(AlignmentLines.row_b,AlignmentLines.row_t) and np.equal(AlignmentLines.col_l,AlignmentLines.col_r)

