#!/usr/bin/env python
"""
align_chromis.py
================
Automatic alignment of SSTRED/CHROMIS 'corrected' image cubes to HMI,
with AIA overlays following through the shared SDO WCS.

Per cube:
1. rotation-aware auto-alignment of the anchor scan's wing (most
   photospheric wavelength) against the time-nearest HMI ic_45s
   continuum frame, + closed-loop sub-pixel refinement;
2. per-scan pointing drift measured by in-cube cross-correlation
   ('corrected' cubes keep slow telescope drift, ~0.1"/min);
3. alignment saved as JSON (rotation + anchor WCS header + per-scan
   CRVAL offsets) — ``load_alignment``/``scan_map`` rebuild an aligned
   sunpy Map for ANY scan/wavelength on demand;
4. verification: blink gif of the aligned wing over HMI continuum, an
   SST-core-over-AIA overlay figure, and the measured HMI↔AIA
   registration residual (validates the WCS-only AIA path).

Usage
-----
    python align_chromis.py                 # all cubes in SST_GLOB
    python align_chromis.py --cube <path>   # one cube
    python align_chromis.py --aia 1600 0304 # overlay channels
"""

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np

warnings.filterwarnings("ignore")

PROJ = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, PROJ)

from sst_hmi_align import auto_align as aa, sstred_io, aia as aiam, viz  # noqa: E402
from sst_hmi_align import hmi as hmod  # noqa: E402

# ---------------------------------------------------------------------------
# Configuration (2026-06-03 X1.0 / AR 14455 dataset)
# ---------------------------------------------------------------------------
SST_GLOB = os.path.expanduser("~/Desktop/nb_*_2026-06-03T*_corrected_*_im.fits")
IC_DIR = os.path.join(PROJ, "downloads_20260603")
AIA_DIR = os.path.expanduser("~/Desktop/flare-ribbon-precursor/data/raw/aia/cutout")
OUT_DIR = os.path.join(PROJ, "output_20260603")

HMI_SCALE = 0.504  # arcsec/px, ic_45s
CROP_PAD = 120.0  # arcsec margin around the nominal SST box


# ---------------------------------------------------------------------------
def ic_frames():
    """(files, times) of the local hmi.ic_45s cache."""
    files = sorted(glob.glob(os.path.join(IC_DIR, "hmi.ic_45s*.fits")))
    if not files:
        raise FileNotFoundError(f"no hmi.ic_45s files in {IC_DIR}")
    from astropy.time import Time

    toks = [os.path.basename(f).split(".")[2] for f in files]
    times = Time(
        [f"{t[:4]}-{t[4:6]}-{t[6:8]}T{t[9:11]}:{t[11:13]}:{t[13:15]}" for t in toks],
        scale="tai",
    )
    return files, times


def ic_crop_for(info, t, center_arcsec=None):
    """
    Derotated ic_45s submap around the cube's nominal pointing — or,
    when ``center_arcsec`` is given (e.g. a validated anchor position),
    around THAT instead. The nominal WCS-TAB pointing has been
    measured up to ~70" off, so a crop based on it can exclude the
    true position entirely and provoke pseudo-locks.
    """
    import astropy.units as u
    import numpy as np
    from astropy.coordinates import SkyCoord
    from astropy.time import Time
    from sunpy.map import Map

    files, times = ic_frames()
    k = int(np.argmin(np.abs(Time(t) - times)))
    ic = Map(files[k])
    if abs(ic.meta.get("crota2", 0.0)) > 1:
        ic = ic.rotate(order=3)
    x0, y0, x1, y1 = info["bbox_arcsec"][0]
    if center_arcsec is not None:
        cx, cy = center_arcsec
        hx, hy = (x1 - x0) / 2, (y1 - y0) / 2
        x0, x1 = cx - hx, cx + hx
        y0, y1 = cy - hy, cy + hy
    bl = SkyCoord(
        (x0 - CROP_PAD) * u.arcsec,
        (y0 - CROP_PAD) * u.arcsec,
        frame=ic.coordinate_frame,
    )
    tr = SkyCoord(
        (x1 + CROP_PAD) * u.arcsec,
        (y1 + CROP_PAD) * u.arcsec,
        frame=ic.coordinate_frame,
    )
    return ic.submap(bl, top_right=tr), files[k]


def build_anchor_map(ic_crop, wing_rot, corner, scale_factor, obstime):
    """SST map through the standard pipeline construction."""
    from sst_hmi_align import sst_wcs

    ny_s, nx_s = wing_rot.shape
    x = -corner[0] / scale_factor
    y = -corner[1] / scale_factor
    corners = sst_wcs.fov_corner_coords(ic_crop, x, y, ny_s, nx_s, scale_factor)
    rc, scale, crpix = sst_wcs.reference_coord(
        corners, obstime=obstime, nx=nx_s, ny=ny_s
    )
    return sst_wcs.build_sst_map(wing_rot, obstime, rc, scale, crpix)


def chained_geometry(
    path, info, wing, ic_crop, sf, anchor_json, rotation_override=None
):
    """
    Derive this cube's rotation + corner by matching it against an
    already-validated anchor cube (SST-to-SST at high resolution),
    then convert to the ic grid through the anchor's WCS. Immune to
    the two failure modes of the free HMI search: the 90-deg family
    pseudo-match and pseudo-locks outside the (nominal-pointing-based)
    crop window.

    Returns (angle, AutoAlignResult with the corner on ``ic_crop``).
    """
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from sst_hmi_align.auto_align import AutoAlignResult

    anchor = load_alignment(anchor_json)
    amap = scan_map(anchor, anchor["anchor_scan"], anchor["wing_index"])
    b = 4
    ref = np.nan_to_num(amap.data[::b, ::b], nan=0.0)
    sf_rel = info["plate_scale"] / (anchor["plate_scale"] * b)

    if rotation_override is not None:
        angle = float(rotation_override)
        print(f"  rotation fixed externally: {angle:+.2f} deg")
    else:
        best = (-2, None)
        for base in aa.estimate_rotation_candidates(wing):
            for off in (-8, -3, 2, 7, 12):
                r = aa.find_sst_offset(
                    ref,
                    aa.rotate_image(wing, base + off),
                    sf_rel,
                    full_overlap=False,
                    min_overlap_frac=0.4,
                    refine=False,
                )
                if r.score > best[0]:
                    best = (r.score, base + off)
        angle = aa.refine_rotation(
            ref,
            [wing],
            sf_rel,
            best[1],
            span=4.0,
            step=1.5,
            min_overlap_frac=0.4,
            full_overlap=False,
        )
        print(
            f"  relative rotation vs anchor: {angle:+.2f} deg "
            f"(coarse score {best[0]:.3f})"
        )

    # position solve at finer binning (b=2): the coarse b=4 grid is
    # only good to ~2" in position (fine for the rotation stage)
    b2 = 2
    ref2 = np.nan_to_num(amap.data[::b2, ::b2], nan=0.0)
    sf2 = info["plate_scale"] / (anchor["plate_scale"] * b2)
    img_rot = aa.rotate_image(wing, angle)
    r = aa.find_sst_offset(
        ref2, img_rot, sf2, full_overlap=False, min_overlap_frac=0.4, refine=False
    )
    print(f"  relative position score vs anchor: {r.score:.3f}")

    # rotated-frame (0,0) pixel -> world via the anchor map -> ic grid.
    # NOTE: deliberately NO differential-rotation propagation here —
    # the relative-solve noise exceeds the epoch term, and the
    # epoch-aware HMI correction downstream handles both together.
    w = amap.pixel_to_world(r.x_pix * b2 * u.pix, r.y_pix * b2 * u.pix)
    p = ic_crop.wcs.world_to_pixel(SkyCoord(w))
    return angle, AutoAlignResult(float(p[0]), float(p[1]), r.score)


def align_cube(path, aia_channels, rotation_override=None, anchor_json=None):
    from astropy.time import Time
    from sunpy.map import Map

    name = os.path.basename(path)
    tag = name.split("_corrected")[0].replace(":", "")
    print(f"\n=== {name} ===")

    info = sstred_io.cube_info(path)
    wing_idx = sstred_io.wing_wavelength_index(path)
    core_idx = sstred_io.core_wavelength_index(path)
    sf = info["plate_scale"] / HMI_SCALE
    print(
        f"  {info['nt']} scans, {info['nwav']} wavelengths | "
        f'scale {info["plate_scale"]:.4f}"/px | wing idx {wing_idx}, '
        f"core idx {core_idx}"
    )

    # anchor scan: closest to any ic frame
    _, ic_times = ic_frames()
    dts = [np.min(np.abs((t - ic_times).to_value("s"))) for t in info["scan_times"]]
    anchor = int(np.argmin(dts))
    t_anchor = info["scan_times"][anchor]

    center = None
    if anchor_json is not None:
        ah = load_alignment(anchor_json)["anchor_header"]
        center = (ah["crval1"], ah["crval2"])
    ic_crop, ic_file = ic_crop_for(info, t_anchor, center_arcsec=center)
    print(
        f"  anchor scan {anchor} @ {t_anchor.isot[11:19]} | "
        f"ref {os.path.basename(ic_file)} (dt={dts[anchor]:.0f} s)"
    )

    wing = sstred_io.get_frame(path, anchor, wing_idx)
    if anchor_json is not None:
        # geometry chained from a validated anchor cube (SST-to-SST),
        # then corrected against the cube's OWN-epoch HMI frame with a
        # wide window, gated by an epoch-aware tolerance: a large
        # correction is only plausible when the epochs differ (solar
        # rotation ~0.3 ic-px/min). This accepts genuine epoch drift
        # (e.g. a 30-min series gap) while rejecting HMI pseudo-locks
        # (chromospheric wings can correlate treacherously with the
        # continuum — measured: a pseudo-peak 6" away can outscore the
        # true position).
        angle, res0 = chained_geometry(
            path, info, wing, ic_crop, sf, anchor_json, rotation_override
        )
        wing_rot = aa.rotate_image(wing, angle)

        m0 = build_anchor_map(
            ic_crop,
            wing_rot,
            (res0.x_pix, res0.y_pix),
            sf,
            hmod.parse_tai_times([ic_crop.meta["t_obs"]])[0].isot,
        )
        rep = m0.reproject_to(ic_crop.wcs, algorithm="interpolation")
        sh, sc = aa.residual_shift(rep.data, ic_crop.data, window=25)

        anchor_date = load_alignment(anchor_json)["anchor_header"]["date-obs"]
        from astropy.time import Time

        dt_min = abs(
            (
                hmod.parse_tai_times([ic_crop.meta["t_obs"]])[0] - Time(anchor_date)
            ).to_value("min")
        )
        tol = 6.0 + 0.35 * dt_min
        move = float(np.hypot(*sh)) if np.all(np.isfinite(sh)) else np.inf
        if move <= tol:
            res0 = aa.AutoAlignResult(
                res0.x_pix + float(sh[1]), res0.y_pix + float(sh[0]), sc
            )
            print(
                f"  own-epoch HMI correction: dx={sh[1]:+.2f}, "
                f"dy={sh[0]:+.2f} px (tol {tol:.1f}) — applied"
            )
            res_r = aa.refine_offset_wcs(
                ic_crop, wing_rot, res0, sf, window=2, max_iter=2, verbose=False
            )
        else:
            print(
                f"  own-epoch HMI correction wants {move:.1f} px "
                f"(tol {tol:.1f}) — REJECTED as pseudo-lock, "
                f"keeping the chained position"
            )
            res_r = res0
        res_r.rotation = float(angle)
    else:
        if rotation_override is not None:
            # angle fixed externally, e.g. from a cross-cube relative
            # measurement (see README: at HMI resolution the 90-deg
            # family pick can pseudo-match — validate across cubes!)
            angle = float(rotation_override)
            print(f"  rotation fixed externally: {angle:+.2f} deg")
        else:
            # 1a. coarse rotation (orientation family + score scan)
            res_c = aa.find_sst_offset(
                ic_crop.data, wing, sf, rotation="auto", refine=False
            )
            print(f"  coarse: {res_c.summary()}")

            # 1b. sub-degree rotation: circular-mask score parabola
            #     averaged over several frames (independent seeing)
            nt = info["nt"]
            scans = sorted({0, nt // 2, nt - 1})
            frames = [
                sstred_io.get_frame(path, s, w)
                for s in scans
                for w in (0, info["nwav"] - 1)
            ]
            angle = aa.refine_rotation(
                ic_crop.data,
                frames,
                sf,
                res_c.rotation,
                span=6.0,
                step=2.0,
                verbose=True,
            )

        # 1c. final corner at the angle + closed-loop refinement
        wing_rot = aa.rotate_image(wing, angle)
        res_r = aa.find_sst_offset(ic_crop.data, wing_rot, sf, refine=False)
        res_r = aa.refine_offset_wcs(ic_crop, wing_rot, res_r, sf, verbose=False)
        res_r.rotation = float(angle)
    print(f"  final:  {res_r.summary()}")

    # 2. per-scan drift (unrotated frame coords -> rotate the vectors)
    shifts = sstred_io.internal_scan_shifts(path, wing_idx, anchor)
    th = np.deg2rad(res_r.rotation)
    R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])
    # scan content at +s in anchor frame -> corner moves by -R s * sf
    corner_offsets = np.array([-(R @ s[::-1]) * sf for s in shifts])  # (dx, dy) HMI px
    drift = np.hypot(*corner_offsets.T) * HMI_SCALE
    print(f'  per-scan drift: max {drift.max():.2f}" over {info["nt"]} scans')

    # 3. anchor map + saved alignment
    obstime = hmod.parse_tai_times([ic_crop.meta["t_obs"]])[0].isot
    anchor_map = build_anchor_map(
        ic_crop, wing_rot, (res_r.x_pix, res_r.y_pix), sf, obstime
    )

    os.makedirs(OUT_DIR, exist_ok=True)
    align = {
        "cube": path,
        "rotation_deg": res_r.rotation,
        "anchor_scan": anchor,
        "score": res_r.score,
        "corner_hmi_pix": [res_r.x_pix, res_r.y_pix],
        "plate_scale": info["plate_scale"],
        "hmi_scale": HMI_SCALE,
        "reference": ic_file,
        "wing_index": wing_idx,
        "core_index": core_idx,
        "anchor_header": {
            k: anchor_map.meta[k]
            for k in (
                "crval1",
                "crval2",
                "crpix1",
                "crpix2",
                "cdelt1",
                "cdelt2",
                "cunit1",
                "cunit2",
                "ctype1",
                "ctype2",
                "date-obs",
                "rsun_ref",
                "dsun_obs",
                "hgln_obs",
                "hglt_obs",
            )
            if k in anchor_map.meta
        },
        "scan_times": [t.isot for t in info["scan_times"]],
        "scan_crval_offset_arcsec": [
            [float(o[0] * HMI_SCALE), float(o[1] * HMI_SCALE)] for o in corner_offsets
        ],
    }
    # JSONs are the product (small, expensive to recompute) -> tracked
    # alignments/ dir; figures/gifs go to the ignored output dir
    adir = os.path.join(PROJ, "alignments")
    os.makedirs(adir, exist_ok=True)
    jpath = os.path.join(adir, f"alignment_{tag}.json")
    with open(jpath, "w") as fj:
        json.dump(align, fj, indent=1)
    print(f"  saved {jpath}")

    # 4. verification products
    ani = viz.blink_overlay(
        ic_crop,
        anchor_map,
        vlim=None,
        cmap_bottom="gray",
        cmap_top="gray",
        n_blinks=3,
        dpi=150,
        title=f"{tag}: wing <-> HMI ic_45s",
    )
    gif = os.path.join(OUT_DIR, f"blink_wing_vs_hmi_{tag}.gif")
    ani.save(gif, writer="pillow", fps=2, dpi=100)
    print(f"  saved {gif}")

    core_map = scan_map(align, anchor, core_idx)
    for ch in aia_channels:
        am = aiam.nearest_aia_map(AIA_DIR, ch, t_anchor)
        if ch in ("1600", "1700"):
            # registration check only meaningful for UV channels, and
            # against |B| (plage/network bright in both); EUV channels
            # inherit the same SDO master pointing.
            m45 = nearest_m45(t_anchor)
            (dy, dx), score = aiam.hmi_aia_registration(m45, am)
            print(
                f"  HMI<->AIA {ch} registration (vs |B|): "
                f"dx={dx:+.2f}, dy={dy:+.2f} HMI px | corr={score:.3f}"
            )
        xlim, ylim = footprint_window(core_map, am, pad_px=70)
        fig = viz.overlay_maps(
            am,
            core_map,
            vlim=None,
            cmap_bottom="sdoaia" + ch.lstrip("0"),
            cmap_top="gray",
            alpha_top=0.45,
            xlim=xlim,
            ylim=ylim,
            title=f"{tag} core over AIA {ch}",
        )
        png = os.path.join(OUT_DIR, f"overlay_core_AIA{ch}_{tag}.png")
        fig.savefig(png, dpi=150, bbox_inches="tight")
        print(f"  saved {png}")

    return align


def footprint_window(src_map, ref_map, pad_px: int = 70):
    """(xlim, ylim) [ref-map pixels] around the src_map footprint."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord

    ny, nx = src_map.data.shape
    xs, ys = [], []
    for px, py in [(0, 0), (nx - 1, 0), (0, ny - 1), (nx - 1, ny - 1)]:
        w = src_map.pixel_to_world(px * u.pix, py * u.pix)
        p = ref_map.wcs.world_to_pixel(SkyCoord(w))
        xs.append(float(p[0]))
        ys.append(float(p[1]))
    return (
        (max(0, min(xs) - pad_px), min(ref_map.data.shape[1], max(xs) + pad_px)),
        (max(0, min(ys) - pad_px), min(ref_map.data.shape[0], max(ys) + pad_px)),
    )


M45_DIR = os.path.expanduser("~/Desktop/flare-ribbon-precursor/data/raw/hmi/M_45s")


def nearest_m45(t):
    """Nearest HMI 45s magnetogram patch as |B| Map."""
    from astropy.time import Time
    from sunpy.map import Map

    files = sorted(glob.glob(os.path.join(M45_DIR, "*.fits")))
    toks = [os.path.basename(f).split(".")[2] for f in files]
    times = Time(
        [f"{s[:4]}-{s[4:6]}-{s[6:8]}T{s[9:11]}:{s[11:13]}:{s[13:15]}" for s in toks],
        scale="tai",
    )
    k = int(np.argmin(np.abs(Time(t) - times)))
    m = Map(files[k])
    if abs(m.meta.get("crota2", 0.0)) > 1:
        m = m.rotate(order=3)
    return Map(np.abs(m.data), m.meta)


# ---------------------------------------------------------------------------
def load_alignment(json_path):
    with open(json_path) as f:
        return json.load(f)


def scan_map(align, scan, wav_index):
    """Aligned sunpy Map of any scan / wavelength of an aligned cube."""
    from sunpy.map import Map

    frame = sstred_io.get_frame(align["cube"], scan, wav_index)
    frame = aa.rotate_image(frame, align["rotation_deg"])

    meta = dict(align["anchor_header"])
    off = align["scan_crval_offset_arcsec"][scan]
    meta["crval1"] += off[0]
    meta["crval2"] += off[1]
    meta["date-obs"] = align["scan_times"][scan]
    meta["naxis1"], meta["naxis2"] = frame.shape[1], frame.shape[0]
    return Map(frame, meta)


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    import matplotlib

    matplotlib.use("Agg")

    p = argparse.ArgumentParser()
    p.add_argument("--cube", default=None, help="single cube path")
    p.add_argument(
        "--aia",
        nargs="*",
        default=["1600", "0304"],
        help="AIA channels for overlay figures",
    )
    p.add_argument(
        "--rotation",
        type=float,
        default=None,
        help="fix the rotation angle [deg CCW] instead of searching (use with --cube)",
    )
    p.add_argument(
        "--anchor-json",
        default=None,
        help="alignment JSON of a validated anchor cube: "
        "chain rotation + position from it "
        "(SST-to-SST) instead of a free HMI search",
    )
    args = p.parse_args()

    cubes = [args.cube] if args.cube else sorted(glob.glob(SST_GLOB))
    if args.rotation is not None and len(cubes) > 1:
        p.error("--rotation requires --cube")
    print(f"{len(cubes)} cube(s)")
    for c in cubes:
        align_cube(
            c, args.aia, rotation_override=args.rotation, anchor_json=args.anchor_json
        )
    print("\ndone.")
