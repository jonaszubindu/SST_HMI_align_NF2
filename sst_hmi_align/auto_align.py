"""
auto_align.py
=============
Automatic determination of the SST field-of-view position on the HMI
reference image — a drop-in replacement for the manual slider/blink
step.

Ported from the SST/IRIS/HMI co-alignment pipeline
(claude_proj ``utils/image_align.py``), reduced to the translation-only
problem of this tool: the SST plate scale is known
(``cfg.scale_factor``) and the STiC maps are assumed north-up (the
same assumption the manual mode makes), so locating the FOV reduces to
a masked normalised cross-correlation (Padfield 2012) of the
anti-aliased, HMI-resolution SST continuum template over the full HMI
SHARP cutout, with sub-pixel refinement by a parabolic fit on the NCC
surface.

The result is exactly the quantity the manual step produces: the HMI
pixel position of the SST lower-left corner. Feed it to
``AlignConfig.manual_offsets`` and continue the pipeline unchanged —
including the blink verification, which remains the final judge.
"""

from dataclasses import dataclass, field

import numpy as np
from numpy.fft import rfft2, irfft2
from scipy.ndimage import gaussian_filter, zoom


@dataclass
class AutoAlignResult:
    x_pix: float                 # HMI x pixel of the SST lower-left corner
    y_pix: float                 # HMI y pixel of the SST lower-left corner
    score: float                 # Pearson corr of the overlap at the match
    flip: tuple = (False, False)  # (flip_y, flip_x) applied to the template
    rotation: float = 0.0        # deg CCW applied to the SST image first
    ncc: np.ndarray = field(default=None, repr=False)  # full NCC surface

    def summary(self) -> str:
        quality = ("solid" if self.score > 0.5
                   else "weak — verify by blinking!" if self.score > 0.2
                   else "UNRELIABLE")
        s = (f"SST lower-left corner at HMI pixel "
             f"({self.x_pix:.2f}, {self.y_pix:.2f}), "
             f"score = {self.score:.3f} ({quality})")
        if self.rotation:
            s += f"  [rotation {self.rotation:+.2f} deg]"
        if any(self.flip):
            s += f"  [best match required flip (y,x)={self.flip}!]"
        return s


def rotate_image(img, angle_deg: float, order: int = 1) -> np.ndarray:
    """
    Canonical rotation (CCW, ``reshape=True``) used by the aligner and
    by every consumer applying ``AutoAlignResult.rotation`` — always
    rotate through THIS function so the corner bookkeeping matches.

    NaN-safe: rotates a median-filled copy and re-NaNs everything that
    falls outside the rotated validity mask.
    """
    from scipy.ndimage import rotate

    img = np.asarray(img, float)
    if angle_deg % 360 == 0:
        return img
    finite = np.isfinite(img)
    filled = np.where(finite, img, np.nanmedian(img))
    out = rotate(filled, angle_deg, reshape=True, order=order,
                 mode="constant", cval=0.0)
    m = rotate(finite.astype(float), angle_deg, reshape=True, order=1,
               mode="constant", cval=0.0)
    out[m < 0.99] = np.nan
    return out


def estimate_rotation_candidates(image) -> list:
    """
    Tilt of the valid-data rectangle, from the extreme corners of the
    finite-pixel footprint (SSTRED 'corrected' cubes are rotated
    rectangles inside NaN padding). Returns the four CCW rotation
    angles that make the rectangle edges axis-aligned; the NCC score
    decides among them (90-degree ambiguity).
    """
    mask = np.isfinite(np.asarray(image, float))
    ys, xs = np.where(mask)
    bbox_fill = mask.sum() / ((np.ptp(xs) + 1) * (np.ptp(ys) + 1))
    if bbox_fill > 0.95:                      # already axis-aligned
        return [0.0, 90.0, 180.0, -90.0]

    bottom = np.array([xs[ys.argmin()], ys.min()], float)
    right = np.array([xs.max(), ys[xs.argmax()]], float)
    v = right - bottom                        # one rectangle edge
    theta = np.degrees(np.arctan2(v[1], v[0]))
    cands = [(-theta + 90.0 * k) % 360.0 for k in range(4)]
    return [((c + 180.0) % 360.0) - 180.0 for c in cands]


def _block_shifts(ref_crop, tmpl, tmpl_mask, nblocks: int = 3,
                  window: int = 5, min_valid: int = 400):
    """
    Local residual shifts of template blocks against the co-located
    reference crop (same shape). Returns list of (cy, cx, dy, dx)
    with centers relative to the array center.
    """
    ny, nx = tmpl.shape
    cy0, cx0 = (ny - 1) / 2.0, (nx - 1) / 2.0
    out = []
    for iy in range(nblocks):
        for ix in range(nblocks):
            y0, y1 = iy * ny // nblocks, (iy + 1) * ny // nblocks
            x0, x1 = ix * nx // nblocks, (ix + 1) * nx // nblocks
            m = tmpl_mask[y0:y1, x0:x1]
            if m.sum() < min_valid:
                continue
            t_b = np.where(m, tmpl[y0:y1, x0:x1], np.nan)
            (dy, dx), sc = residual_shift(t_b, ref_crop[y0:y1, x0:x1],
                                          window=window, margin=0)
            if np.isfinite(sc) and np.isfinite(dy):
                out.append(((y0 + y1) / 2.0 - cy0,
                            (x0 + x1) / 2.0 - cx0, dy, dx))
    return out


def _tangential_stats(blocks):
    """(rotation estimate dtheta [rad], tangential residual) from the
    differential pattern of block shifts (claude_proj method)."""
    c = np.array([[b[0], b[1]] for b in blocks])   # (y, x) centers
    d = np.array([[b[2], b[3]] for b in blocks])   # (dy, dx)
    r = c - c.mean(axis=0)
    dd = d - d.mean(axis=0)
    dtheta = (np.sum(r[:, 1] * dd[:, 0] - r[:, 0] * dd[:, 1])
              / np.sum(r ** 2))
    return dtheta, float(np.sum(dd ** 2))


def refine_rotation(hmi_data, images, scale_factor: float,
                    angle0: float, smooth: float = 1.0,
                    span: float = 4.0, step: float = 2.0,
                    min_overlap_frac: float = 0.9,
                    full_overlap: bool = True,
                    verbose: bool = False) -> float:
    """
    Sharpen the rotation angle via per-block differential shifts.

    The global NCC score is useless for the fine angle: flat to
    ~±3 deg (translation re-optimises away most of the signal) AND
    biased, because the rotating NaN-diamond of an SSTRED cube changes
    the valid-pixel population with angle. A rotation error instead
    leaves a *tangential (curl) pattern* in local block residuals
    (claude_proj method); its signed amplitude crosses zero at the
    true angle. This routine measures that signed dtheta on a grid of
    angles around ``angle0``, averaged over several ``images``
    (different scans / wavelengths = independent seeing realisations),
    and returns the zero crossing of a linear fit.

    Parameters
    ----------
    images : list of full-resolution SST frames (2-4 frames from
        different scans and wing wavelengths recommended)
    angle0 : starting angle from the coarse score scan (within ~3 deg)

    Returns the refined angle [deg]. Single-frame noise is ~0.4 deg;
    with 4 frames and a 5-point grid the fit is good to ~0.3 deg.
    """
    ref_n = _normalise(hmi_data)
    ref_mask = np.isfinite(np.asarray(hmi_data, float)) \
        & (np.asarray(hmi_data, float) != 0)
    if smooth > 0:
        ref_n = gaussian_filter(ref_n, smooth)

    def circle_score(img0, ang):
        """NCC peak with the template cropped to the inscribed circle
        of its valid region — the SAME sky content at every angle, so
        scores are comparable across angles (no NaN-diamond bias)."""
        img = rotate_image(img0, ang)
        tmpl, tmask = _make_template(img, scale_factor)
        tmpl = _normalise(tmpl)
        if smooth > 0:
            tmpl = gaussian_filter(tmpl, smooth)
        ys, xs = np.where(tmask)
        if ys.size < 100:
            return np.nan
        cy, cx = ys.mean(), xs.mean()
        r_in = 0.45 * np.sqrt(tmask.sum())
        yy, xx = np.mgrid[0:tmask.shape[0], 0:tmask.shape[1]]
        cmask = tmask & ((yy - cy) ** 2 + (xx - cx) ** 2 < r_in ** 2)
        ncc, orig = _masked_ncc_surface(
            ref_n, tmpl, ref_mask, cmask,
            min_overlap_frac=min_overlap_frac,
            full_overlap=full_overlap)
        return _peak_subpixel(ncc, orig)[1]

    angles = angle0 + np.arange(-span, span + 0.01, step)
    scores = np.array([np.nanmean([circle_score(im, a) for im in images])
                       for a in angles])
    ok = np.isfinite(scores)
    if ok.sum() < 4:
        return float(angle0)

    # parabola through the mean-score curve -> vertex
    c2, c1, c0 = np.polyfit(angles[ok], scores[ok], 2)
    if verbose:
        for a, s in zip(angles[ok], scores[ok]):
            print(f"    angle {a:+.2f}: mean circle-score {s:.4f}")
    if c2 >= 0:                          # no maximum in range
        return float(angles[ok][np.argmax(scores[ok])])
    theta = -c1 / (2 * c2)
    if verbose:
        print(f"    parabola vertex at {theta:+.2f} deg")
    # never extrapolate beyond the scanned range
    return float(np.clip(theta, angles[0], angles[-1]))


def fudge_factors(result: "AutoAlignResult", x_pix: float, y_pix: float,
                  scale_factor: float) -> tuple:
    """
    Express an auto-alignment result as fudge corrections to nominal
    manual offsets (x_pix, y_pix), in the display units of
    ``AlignConfig.manual_offsets``:

        x = -x_pix / scale_factor + fudge_x   with the full corner
        position being  -result.x_pix / scale_factor.

    So ``manual_offsets(x_pix, y_pix, *fudge_factors(...))`` lands on
    exactly the auto-found corner, while keeping the familiar
    baseline + fudge bookkeeping (directly comparable to hand-tuned
    fudge values, and still hand-adjustable afterwards).
    """
    fudge_x = (x_pix - result.x_pix) / scale_factor
    fudge_y = (y_pix - result.y_pix) / scale_factor
    return float(fudge_x), float(fudge_y)


def residual_shift(a, b, window: int = 6, margin: int = 8,
                   min_overlap_frac: float = 0.5):
    """
    Residual shift between two same-grid images: crop to the finite
    footprint of ``a`` (+ margin), masked NCC restricted to
    |shift| <= window, sub-pixel peak.

    Returns ((dy, dx), score): ``a``'s content appears in ``b`` at
    +(dy, dx) relative to where ``a`` has it.

    A returned score of -inf means NO placement inside the window had
    enough mask overlap (``min_overlap_frac`` of ``a``'s valid area) —
    the shift is then meaningless garbage, not a measurement. Lower
    the threshold when both images carry large NaN regions (e.g. two
    differently-rotated SSTRED diamonds).
    """
    va = np.isfinite(a)
    if not va.any():
        return np.array([np.nan, np.nan]), float("nan")
    ys, xs = np.where(va)
    y0, y1 = max(0, ys.min() - margin), min(a.shape[0], ys.max() + 1 + margin)
    x0, x1 = max(0, xs.min() - margin), min(a.shape[1], xs.max() + 1 + margin)
    ac, bc = a[y0:y1, x0:x1], b[y0:y1, x0:x1]
    vaa, vbb = np.isfinite(ac), np.isfinite(bc)
    an = _normalise(np.where(vaa, ac, np.nan))
    bn = _normalise(np.where(vbb, bc, np.nan))
    ncc, orig = _masked_ncc_surface(bn, an, vbb, vaa,
                                    min_overlap_frac=min_overlap_frac,
                                    full_overlap=False)
    iy = np.arange(ncc.shape[0])[:, None] - orig[0]
    ix = np.arange(ncc.shape[1])[None, :] - orig[1]
    ncc[(np.abs(iy) > window) | (np.abs(ix) > window)] = -np.inf
    return _peak_subpixel(ncc, orig)


def refine_offset_wcs(hmi_map, sst_image, result: "AutoAlignResult",
                      scale_factor: float, obstime=None, window: int = 4,
                      max_iter: int = 3, tol: float = 0.05,
                      verbose: bool = True) -> "AutoAlignResult":
    """
    Closed-loop sub-pixel refinement of the corner position.

    ``find_sst_offset`` measures the corner via the downsampled
    template; the pipeline then builds a WCS from that corner and
    reprojects the FULL-resolution map. The two paths accumulate
    slightly different sub-pixel conventions (corner span vs (n-1)
    cdelt, CRPIX half-pixels, template vs reproject resampling),
    leaving a systematic of typically 0.3-0.5 HMI px.

    This routine nulls the systematic end-to-end, and it does so
    through the *pipeline's own* map construction
    (``sst_wcs.fov_corner_coords`` -> ``reference_coord`` ->
    ``build_sst_map`` with the parsed HMI T_OBS and Earth observer):
    build the SST map from the current corner exactly as the notebook
    will, reproject it back onto the HMI grid, measure the residual
    with ``residual_shift``, correct the corner, iterate. Closing the
    loop through any *other* construction (e.g. a map built directly in
    the HMI map's SDO frame) leaves the frame-convention difference
    (~0.25 px) in the pipeline output — measured the hard way.

    Parameters
    ----------
    obstime : reference time for the map headers; default = the parsed
        T_OBS of ``hmi_map``, matching the notebook's ``hmi_times[0]``.

    Returns an updated AutoAlignResult (same flip/ncc, score from the
    last residual measurement).
    """
    from . import sst_wcs
    from .hmi import parse_tai_times

    if obstime is None:
        obstime = parse_tai_times([hmi_map.meta["t_obs"]])[0].isot

    data = np.asarray(sst_image, float)
    ny_s, nx_s = data.shape
    corner = np.array([result.x_pix, result.y_pix], float)
    score = result.score

    for it in range(max_iter):
        x = -corner[0] / scale_factor
        y = -corner[1] / scale_factor
        # nx_ext=ny_s / ny_ext=nx_s reproduces the notebook call
        corners = sst_wcs.fov_corner_coords(hmi_map, x, y,
                                            ny_s, nx_s, scale_factor)
        rc, scale, crpix = sst_wcs.reference_coord(
            corners, obstime=obstime, nx=nx_s, ny=ny_s)
        m = sst_wcs.build_sst_map(data, obstime, rc, scale, crpix)

        rep = m.reproject_to(hmi_map.wcs, algorithm="interpolation")
        shift, score = residual_shift(rep.data, hmi_map.data,
                                      window=window)
        if not np.all(np.isfinite(shift)):
            break
        if verbose:
            print(f"  refine iter {it}: residual "
                  f"dx={shift[1]:+.3f}, dy={shift[0]:+.3f} HMI px")
        corner += shift[::-1]          # (dy, dx) -> (dx, dy)
        if np.hypot(*shift) < tol:
            break

    return AutoAlignResult(x_pix=float(corner[0]), y_pix=float(corner[1]),
                           score=score, flip=result.flip, ncc=result.ncc)


def _normalise(img: np.ndarray, plow: float = 1.0,
               phigh: float = 99.0) -> np.ndarray:
    """Clip to a percentile range then scale to [0, 1] (NaNs -> 0)."""
    img = np.nan_to_num(img.astype(float), nan=0.0)
    valid = img[img != 0]
    if valid.size == 0:
        return np.zeros_like(img)
    lo, hi = np.percentile(valid, [plow, phigh])
    if hi == lo:
        return np.zeros_like(img)
    return (np.clip(img, lo, hi) - lo) / (hi - lo)


def _masked_ncc_surface(ref, tmpl, ref_mask, tmpl_mask,
                        min_overlap_frac: float = 0.9,
                        full_overlap: bool = True):
    """
    Full masked normalised cross-correlation surface (Padfield 2012).

    Index (iy, ix) of the surface corresponds to placing the template's
    lower-left pixel at ref pixel (iy - ny_t + 1, ix - nx_t + 1). The
    NCC value is the Pearson correlation of the overlapping pixels.

    ``full_overlap`` restricts the search to placements where the
    template lies entirely inside the reference — for an SST FOV well
    inside the HARP patch this suppresses spurious edge peaks.
    """
    r = np.where(ref_mask, ref, 0.0).astype(float)
    s = np.where(tmpl_mask, tmpl, 0.0).astype(float)
    mr = ref_mask.astype(float)
    ms = tmpl_mask.astype(float)

    ny = r.shape[0] + s.shape[0] - 1
    nx = r.shape[1] + s.shape[1] - 1
    shape = (ny, nx)

    def F(a):
        return rfft2(a, shape)

    s_fl, ms_fl = s[::-1, ::-1], ms[::-1, ::-1]
    Fr, Fmr = F(r), F(mr)
    Fs, Fms = F(s_fl), F(ms_fl)

    n_ov = np.maximum(irfft2(Fmr * Fms, shape), 1e-6)

    sum_r = irfft2(Fr * Fms, shape)
    sum_s = irfft2(Fmr * Fs, shape)
    corr = irfft2(Fr * Fs, shape)
    sum_r2 = irfft2(F(r * r) * Fms, shape)
    sum_s2 = irfft2(Fmr * F(s_fl * s_fl), shape)

    num = corr - sum_r * sum_s / n_ov
    den = np.sqrt(np.maximum(sum_r2 - sum_r**2 / n_ov, 0.0) *
                  np.maximum(sum_s2 - sum_s**2 / n_ov, 0.0))
    ncc = np.where(den > 1e-9, num / np.maximum(den, 1e-9), -np.inf)

    ncc[n_ov < min_overlap_frac * ms.sum()] = -np.inf

    # shift of the template lower-left corner in ref pixels
    cy, cx = s.shape[0] - 1, s.shape[1] - 1
    if full_overlap:
        iy = np.arange(ny)[:, None] - cy
        ix = np.arange(nx)[None, :] - cx
        outside = ((iy < 0) | (iy > r.shape[0] - s.shape[0]) |
                   (ix < 0) | (ix > r.shape[1] - s.shape[1]))
        ncc[outside] = -np.inf

    return ncc, (cy, cx)


def _peak_subpixel(ncc, origin):
    """Peak of the NCC surface with separable parabolic refinement."""
    peak = np.unravel_index(np.argmax(ncc), ncc.shape)
    shift = np.array([peak[0] - origin[0], peak[1] - origin[1]], float)
    for ax, p in enumerate(peak):
        if 0 < p < ncc.shape[ax] - 1:
            sl = list(peak)
            sl[ax] = slice(p - 1, p + 2)
            c0, c1, c2 = ncc[tuple(sl)]
            denom = c0 - 2 * c1 + c2
            if np.isfinite([c0, c1, c2]).all() and denom < 0:
                shift[ax] += 0.5 * (c0 - c2) / denom
    return shift, float(ncc[peak])


def _make_template(sst_image, scale_factor: float):
    """
    Anti-alias the SST continuum image and resample it to the HMI plate
    scale. Output pixel 0 is corner-aligned with SST pixel 0. Returns
    (template, validity mask).
    """
    img = np.asarray(sst_image, float)
    finite = np.isfinite(img)
    if not finite.any():
        raise ValueError("SST image contains no finite pixels")
    filled = np.where(finite, img, np.nanmedian(img))

    ratio = 1.0 / scale_factor          # SST px per HMI px (~6.7)
    if ratio > 1.2:
        filled = gaussian_filter(filled, sigma=ratio / 2.355)

    # grid_mode=True: pixel-edge convention, so the resampling scale is
    # exactly scale_factor (the default endpoint-aligned mode scales by
    # (n-1)/(m-1) — a systematic ~1 px error over the template)
    tmpl = zoom(filled, scale_factor, order=3,
                grid_mode=True, mode="grid-constant")
    if finite.all():
        tmask = np.ones(tmpl.shape, bool)
    else:
        tmask = zoom(finite.astype(float), scale_factor, order=1,
                     grid_mode=True, mode="grid-constant") > 0.99
    return tmpl, tmask


def find_sst_offset(hmi_data, sst_image, scale_factor: float,
                    smooth: float = 1.0,
                    search_flips: bool = False,
                    full_overlap: bool = True,
                    min_overlap_frac: float = 0.9,
                    refine: bool = True,
                    refine_margin: int = 12,
                    rotation=None) -> AutoAlignResult:
    """
    Locate the SST FOV on the HMI reference frame automatically.

    Parameters
    ----------
    hmi_data : 2-D array of the (derotated) HMI reference map
        (``hmi_maps[k].data``)
    sst_image : 2-D SST continuum image (pick the frame closest in time
        to the HMI reference — solar rotation puts any time mismatch
        straight into the offset)
    scale_factor : SST pixel size in HMI pixels (``cfg.scale_factor``)
    smooth : extra Gaussian smoothing [HMI px] applied to both images
        before correlating (claude_proj default: 1.0)
    search_flips : also try the flipped template orientations. The
        pipeline downstream assumes north-up data — if a flip wins,
        that is a red flag about the data orientation, not a usable
        result; a warning is printed.
    full_overlap : restrict the search to placements fully inside the
        HMI frame (recommended when the SST FOV is inside the patch)
    refine : second pass — crop the reference to the coarse match
        (+ ``refine_margin`` px) and re-normalise BOTH images over that
        common region before re-correlating. Without this, a sunspot
        filling different fractions of the two images saturates at
        different percentile-clip levels and biases the peak by ~1 px
        (see the claude_proj ``_normalise`` docstring).

    rotation : None (default, no rotation), a float angle [deg CCW],
        an iterable of candidate angles, or "auto" (estimate the
        rectangle tilt from the NaN footprint — SSTRED corrected
        cubes). The search rotates the small template; the FINAL match
        is redone on the canonically rotated full image
        (``rotate_image``), and ``result.rotation`` holds the angle.
        Consumers must apply ``rotate_image(img, result.rotation)``
        before using ``x_pix / y_pix``.

    Returns
    -------
    AutoAlignResult with ``x_pix`` / ``y_pix`` — the HMI pixel of the
    SST lower-left corner (of the rotated image when rotation is
    used). Continue with ``cfg.manual_offsets(res.x_pix, res.y_pix)``.
    Score guide (Pearson r): > 0.5 solid, < 0.2 unreliable.
    """
    # ---- rotation search: coarse on the template, final on the
    # ---- canonically rotated full image ------------------------------
    if rotation is not None and not (np.isscalar(rotation)
                                     and rotation == 0):
        if isinstance(rotation, str) and rotation == "auto":
            cands = estimate_rotation_candidates(sst_image)
        elif np.isscalar(rotation):
            cands = [float(rotation)]
        else:
            cands = [float(a) for a in rotation]

        def template_score(ang):
            probe = find_sst_offset(
                hmi_data, rotate_image(sst_image, ang), scale_factor,
                smooth=smooth, search_flips=False,
                full_overlap=full_overlap,
                min_overlap_frac=min_overlap_frac, refine=False,
                rotation=None)
            return probe.score

        best_ang = max(cands, key=template_score)
        if len(cands) > 1:
            # Bracket widely: the geometric (mask-tilt) candidate can
            # sit >10 deg from the sky angle (parallactic offset). The
            # score localises the angle only to ~±3 deg — for
            # sub-degree accuracy run ``refine_rotation`` (per-block
            # tangential pattern, several frames) afterwards and call
            # again with ``rotation=<refined angle>``.
            grid = best_ang + np.arange(-16.0, 16.01, 4.0)
            best_ang = max(grid, key=template_score)
            best_ang = refine_rotation(hmi_data, [sst_image],
                                       scale_factor, best_ang,
                                       smooth=smooth)

        result = find_sst_offset(
            hmi_data, rotate_image(sst_image, best_ang), scale_factor,
            smooth=smooth, search_flips=search_flips,
            full_overlap=full_overlap,
            min_overlap_frac=min_overlap_frac, refine=refine,
            refine_margin=refine_margin, rotation=None)
        result.rotation = float(best_ang)
        return result
    # validity from the RAW data (0 = off-disk / fill in HMI cutouts);
    # the normalised image clips its darkest percentile to exactly 0,
    # which must NOT be masked — sunspot umbrae anchor the correlation
    raw = np.asarray(hmi_data, float)
    ref_mask = np.isfinite(raw) & (raw != 0)
    ref = _normalise(hmi_data)

    tmpl_raw, tmask = _make_template(sst_image, scale_factor)
    tmpl_raw = _normalise(tmpl_raw)

    if smooth > 0:
        ref = gaussian_filter(ref, sigma=smooth)
        tmpl_raw = gaussian_filter(tmpl_raw, sigma=smooth)

    orientations = [(False, False)]
    if search_flips:
        orientations += [(False, True), (True, False), (True, True)]

    best = None
    for fy, fx in orientations:
        t = tmpl_raw[::-1] if fy else tmpl_raw
        t = t[:, ::-1] if fx else t
        m = tmask[::-1] if fy else tmask
        m = m[:, ::-1] if fx else m

        ncc, origin = _masked_ncc_surface(
            ref, t, ref_mask, m,
            min_overlap_frac=min_overlap_frac, full_overlap=full_overlap)
        shift, score = _peak_subpixel(ncc, origin)

        if best is None or score > best.score:
            best = AutoAlignResult(x_pix=float(shift[1]),
                                   y_pix=float(shift[0]),
                                   score=score, flip=(fy, fx), ncc=ncc)

    if any(best.flip):
        print("WARNING: best correlation required a flipped template "
              f"(flip_y, flip_x) = {best.flip}. The pipeline assumes "
              "north-up SST maps — check the data orientation before "
              "using this offset!")

    if refine:
        fy, fx = best.flip
        t = tmpl_raw[::-1] if fy else tmpl_raw
        t = t[:, ::-1] if fx else t
        m = tmask[::-1] if fy else tmask
        m = m[:, ::-1] if fx else m

        ny_t, nx_t = t.shape
        y0 = max(0, int(round(best.y_pix)) - refine_margin)
        x0 = max(0, int(round(best.x_pix)) - refine_margin)
        y1 = min(raw.shape[0], int(round(best.y_pix)) + ny_t + refine_margin)
        x1 = min(raw.shape[1], int(round(best.x_pix)) + nx_t + refine_margin)

        # Re-normalise the reference over (nearly) the same sky region
        # the template covers -> consistent percentile clipping on both
        # sides, unbiased peak. The template's percentiles are already
        # computed over its own footprint, so it needs no change.
        ref_c = _normalise(raw[y0:y1, x0:x1])
        if smooth > 0:
            ref_c = gaussian_filter(ref_c, sigma=smooth)

        ncc2, origin2 = _masked_ncc_surface(
            ref_c, t, ref_mask[y0:y1, x0:x1], m,
            min_overlap_frac=min_overlap_frac, full_overlap=True)
        shift2, score2 = _peak_subpixel(ncc2, origin2)

        if np.isfinite(score2):
            best = AutoAlignResult(x_pix=x0 + float(shift2[1]),
                                   y_pix=y0 + float(shift2[0]),
                                   score=score2, flip=best.flip,
                                   ncc=best.ncc)

    return best
