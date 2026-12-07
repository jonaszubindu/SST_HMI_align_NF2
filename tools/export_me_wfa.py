#!/usr/bin/env python
"""
export_me_wfa.py
================
NF2 input layers from Milne-Eddington (photosphere) and weak-field
(chromosphere) maps, aligned to HMI. Needs only the ME scans
(me_invert.py), the weak-field maps and the HMI SHARP files - no STiC
model and no profile file.

Per series
----------
1. register the ME full field of view to the weak-field grid (scale,
   rotation, shift; one transform for the whole series) and resample the
   ME maps onto that grid. With --grid-ref (a photospheric intensity cube
   on the weak-field grid: the continuum of the STiC profile file, or a
   .npy cut from it) the ME far-wing intensity is registered to it, good
   to ~0.3 ME px. Without it the ME B_los is registered to the weak-field
   B_los, which is only good to ~0.2 arcsec (different heights).
2. align that grid to HMI with the repo's automatic alignment, on the
   --grid-ref cube (else on the resampled ME far-wing intensity)
3. resolve the 180-degree ambiguity of both layers against the HMI
   vector field (potential field of the ME B_los where HMI's horizontal
   field is below --min-hmi-bh), rotate to the local frame (same matrix
   as the STiC exports)
4. reproject to the oversampled HMI CEA grid, write only the campaign
   window (float32, same WCS convention as crop_sst_window.py)

Layers written to --out-dir as ``{tag}_f{frame:02d}_{layer}_{q}.fits``
with q in BHln, BHho, BHazi_nf2 (NF2 los_trv_azi convention):
  me     ME 6302, photosphere
  wfa    weak field Ca II 8542, as delivered
  wfam   the same, NaN outside the region where the field stands out of
         the noise floor of the weak-field transverse field (one mask per
         series, see significance_mask; --mask-k). NF2 drops NaN pixels.
plus, per HMI step, ``{tag}_sharp_{stamp}_{Bp|Bt|Br}_masked.fits`` (SHARP
CEA with the SST footprint set to NaN) and ``{tag}_layers.json`` (window,
centre, times, HMI step per frame, statistics), which
make_nf2_campaign.py reads.

ME maps that are already on the weak-field grid (the pyMilne output of
the STiC pre-processing, one (ny, nx, 9) file per frame: B, inc, azi,
vlos, vdop, eta0, damping, S0, S1) are read with --me-grid instead of
--me-dir. Step 1 is then skipped and S0 + S1 (the continuum of the ME
fit) is the image for step 2 unless --grid-ref is given. Frame times come
from --times-file.

Nothing is rescaled or debiased here. Azimuth convention of the inputs
is STiC's (B_x = -B_t sin(azi), B_y = B_t cos(azi)); ME and weak-field
azimuths were checked against the STiC azimuth for the 08:28 series.

Usage
-----
    python tools/export_me_wfa.py --tag obs_0828 \\
        --me-dir output/me_wfa/me_AR13010 \\
        --wfa 'output/me_wfa/neuralfield_wfa_out_mask2/wfa_obs_0828_*_FRAME_{frame}_mask2.fits' \\
        --times-file ~/Desktop/stic_tools/crisp_times_array_0828.npz \\
        --out-dir output/nf2_me_wfa/sst_mewfa
"""

import argparse
import glob
import json
import os
import sys
import warnings

import numpy as np
from astropy.io import fits

PROJ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJ)

WINDOW = (2190, 3262, 6776, 8098)        # row0, row1, col0, col1 on the oversampled CEA grid
SST_MM = 0.0273319                       # Mm per pixel of that grid
ME_PLANES = dict(Blos=11, Btrans=12, azi=2, I_wing=10)
QUANT = ("BHln", "BHho", "BHazi_nf2")


# ---------------------------------------------------------------------------
# inputs
# ---------------------------------------------------------------------------
def me_scans(me_dir):
    """[(scan, isot, path)] sorted by scan number."""
    out = []
    for f in sorted(glob.glob(os.path.join(me_dir, "me_scan*.fits"))):
        h = fits.getheader(f)
        out.append((int(h["SCAN"]), h["DATE-OBS"], f))
    if not out:
        raise FileNotFoundError(f"no me_scan*.fits in {me_dir}")
    return out


def load_wfa(pattern):
    """(nt, ny, nx, 3) = B_los, B_trv [G], azimuth [rad]. ``pattern`` is one
    cube (nt, ny, nx, 3) or per-frame files with {frame} in the name."""
    if "{frame}" in pattern:
        frames = []
        while True:
            hit = glob.glob(os.path.expanduser(pattern.format(frame=len(frames))))
            if not hit:
                break
            if len(hit) > 1:
                raise ValueError(f"{len(hit)} files match frame {len(frames)}: {hit}")
            frames.append(fits.getdata(hit[0]).astype(np.float64))
        if not frames:
            raise FileNotFoundError(pattern)
        return np.stack(frames)
    d = fits.getdata(os.path.expanduser(pattern)).astype(np.float64)
    return d[None] if d.ndim == 3 else d


def match_scans(scans, n_frames, times_file=None, scan_list=None, tol=3.0):
    """ME scan index (position in ``scans``) for every weak-field frame."""
    if scan_list is not None:
        by_no = {s[0]: i for i, s in enumerate(scans)}
        idx = [by_no[s] for s in scan_list]
    elif times_file is not None:
        t = np.load(os.path.expanduser(times_file))
        t = np.asarray(t[t.files[0]], float)                 # seconds of day
        sod = np.array([(lambda hms: hms[0] * 3600 + hms[1] * 60 + hms[2])(
            [float(x) for x in s[1][11:].split(":")]) for s in scans])
        idx = [int(np.argmin(np.abs(sod - x))) for x in t]
        worst = max(abs(sod[i] - x) for i, x in zip(idx, t))
        if worst > tol:
            raise ValueError(f"frame times and ME scan times differ by up to {worst:.1f} s")
    elif len(scans) == n_frames:
        idx = list(range(n_frames))
    else:
        raise ValueError(f"{len(scans)} ME scans but {n_frames} weak-field frames: "
                         "give --times-file or --scans")
    if len(idx) != n_frames:
        raise ValueError(f"{len(idx)} scans selected for {n_frames} weak-field frames")
    return idx


# ---------------------------------------------------------------------------
# ME full field of view -> weak-field grid
# ---------------------------------------------------------------------------
def warp(full, p, shape):
    """Sample a full-FOV map on the weak-field grid. p = (s, theta_deg, x0, y0):
    grid pixel (x, y) -> full pixel (x0, y0) + rot(theta) (x, y) / s."""
    import cv2
    s, th, x0, y0 = p
    c, sn = np.cos(np.deg2rad(th)), np.sin(np.deg2rad(th))
    M = np.array([[c / s, -sn / s, x0], [sn / s, c / s, y0]])
    return cv2.warpAffine(np.asarray(full, np.float32), M, shape[::-1],
                          flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                          borderValue=np.nan).astype(np.float64)


def warp_valid(full, p, shape, blur=0.5):
    """``warp`` with NaN handling and a light anti-alias blur [full px]."""
    import cv2
    ok = np.isfinite(full).astype(np.float32)
    f = cv2.GaussianBlur(np.nan_to_num(full).astype(np.float32), (0, 0), blur)
    w = cv2.GaussianBlur(ok, (0, 0), blur)
    num, den = warp(f, p, shape), warp(w, p, shape)
    return np.where(den > 0.99, num / np.maximum(den, 1e-6), np.nan)


def coarse_register(full, templ, scales):
    """Orientation (must come out as 'none'), scale and shift by template matching."""
    import cv2
    t = np.nan_to_num(templ).astype(np.float32)
    best = (-1.0,)
    for k in range(8):
        f0 = np.nan_to_num(full[:, ::-1] if k >= 4 else full)
        f0 = np.ascontiguousarray(np.rot90(f0, k % 4)).astype(np.float32)
        for s in scales:
            f = cv2.resize(f0, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
            if f.shape[0] < t.shape[0] or f.shape[1] < t.shape[1]:
                continue
            _, mx, _, loc = cv2.minMaxLoc(cv2.matchTemplate(f, t, cv2.TM_CCOEFF_NORMED))
            if mx > best[0]:
                best = (mx, k, s, loc[0] / s, loc[1] / s)
    if best[1] != 0:
        raise NotImplementedError(f"ME map is rotated/flipped against the weak-field grid "
                                  f"(orientation {best[1]}, corr {best[0]:.2f}); not handled")
    return best


def fine_register(full, templ, p0):
    import cv2
    from scipy.optimize import minimize
    f = cv2.GaussianBlur(np.nan_to_num(full).astype(np.float32), (0, 0), 0.5)

    def cost(p):
        w = warp(f, p, templ.shape)
        ok = np.isfinite(w) & np.isfinite(templ)
        return -np.corrcoef(w[ok], templ[ok])[0, 1]

    simplex = np.array(p0) + np.array([[0, 0, 0, 0], [0.004, 0, 0, 0], [0, 0.3, 0, 0],
                                       [0, 0, 1.5, 0], [0, 0, 0, 1.5]])
    r = minimize(cost, p0, method="Nelder-Mead",
                 options=dict(xatol=1e-4, fatol=1e-7, initial_simplex=simplex))
    return r.x, -r.fun


def load_grid_ref(path, wave_index=0):
    """(nt, ny, nx) photospheric intensity on the weak-field grid: .npy/.npz cube
    or a STiC profile netCDF file (continuum point, as run_alignment reads it)."""
    path = os.path.expanduser(path)
    if path.endswith(".nc"):
        import netCDF4
        with netCDF4.Dataset(path) as ds:
            wi = np.where(ds["weights"][:, 0] < 1e12)[0][wave_index]
            return np.array(ds["profiles"][:, :, :, wi, 0], float)
    d = np.load(path)
    return np.asarray(d[d.files[0]] if hasattr(d, "files") else d, float)


def register_series(scans, idx, templates, plane, scales, n_fit=5):
    """One transform for the series: median over a few frames; prints the scatter.
    ``templates`` (nt, ny, nx) on the weak-field grid, ``plane`` the ME plane to match."""
    shape = templates.shape[1:3]
    first = fits.getdata(scans[idx[0]][2])[ME_PLANES[plane]].astype(np.float64)
    c = coarse_register(first, templates[0], scales)
    print(f"  coarse: scale {c[2]:.3f}, offset ({c[3]:.1f}, {c[4]:.1f}) px, corr {c[0]:.3f}")
    p0 = [c[2], 0.0, c[3], c[4]]
    fits_ = []
    for k in sorted(set(np.linspace(0, len(idx) - 1, n_fit).astype(int))):
        bl = fits.getdata(scans[idx[k]][2])[ME_PLANES[plane]].astype(np.float64)
        p, cc = fine_register(bl, templates[k], p0)
        fits_.append(p)
        print(f"  frame {k:2d} (scan {scans[idx[k]][0]:2d}): scale {p[0]:.4f} rot {p[1]:+.3f} deg "
              f"offset ({p[2]:.2f}, {p[3]:.2f}) corr {cc:.3f}")
    p = np.median(fits_, 0)
    spread = np.ptp(fits_, 0)
    print(f"  adopted: scale {p[0]:.4f} rot {p[1]:+.3f} deg offset ({p[2]:.2f}, {p[3]:.2f}); "
          f"range over frames: {spread[0]:.4f}, {spread[1]:.3f} deg, {spread[2]:.2f}, {spread[3]:.2f} px")
    return p, shape


def me_on_grid(path, p, shape):
    """ME B_los, B_trv, azimuth (0..pi) and far-wing intensity on the weak-field grid."""
    m = fits.getdata(path).astype(np.float64)
    bl, bt, az = (m[ME_PLANES[k]] for k in ("Blos", "Btrans", "azi"))
    blos = warp_valid(bl, p, shape)
    q = warp_valid(bt * np.cos(2 * az), p, shape)          # transverse field as a headless vector
    u = warp_valid(bt * np.sin(2 * az), p, shape)
    return blos, np.hypot(q, u), np.mod(0.5 * np.arctan2(u, q), np.pi), \
        warp_valid(m[ME_PLANES["I_wing"]], p, shape)


def me_from_grid_file(path):
    """ME B_los, B_trv, azimuth (0..pi), continuum from a pyMilne parameter file
    (ny, nx, 9) on the weak-field grid: B, inc, azi, vlos, vdop, eta0, damp, S0, S1."""
    m = fits.getdata(path).astype(np.float64)
    if m.ndim != 3 or m.shape[-1] != 9:
        raise ValueError(f"{path}: expected (ny, nx, 9), got {m.shape}")
    b, inc, azi = m[..., 0], m[..., 1], m[..., 2]
    if np.nanmax(inc) > 2 * np.pi:                       # degrees
        inc, azi = np.deg2rad(inc), np.deg2rad(azi)
    return b * np.cos(inc), b * np.abs(np.sin(inc)), np.mod(azi, np.pi), m[..., 7] + m[..., 8]


def frame_times(times_file, date, n):
    """ISO times of the frames from an npz with seconds of day."""
    t = np.load(os.path.expanduser(times_file))
    t = np.asarray(t[t.files[0]], float)
    if len(t) != n:
        raise ValueError(f"{len(t)} times for {n} frames")
    return [f"{date}T{int(x // 3600):02d}:{int(x % 3600 // 60):02d}:{x % 60:06.3f}" for x in t]


# ---------------------------------------------------------------------------
# disambiguation + local frame
# ---------------------------------------------------------------------------
def potential_azimuth(blos):
    """Azimuth (STiC convention) of the potential field of B_los at z = 0."""
    b = np.nan_to_num(blos)
    b = b - b.mean()
    ky = np.fft.fftfreq(b.shape[0])[:, None]
    kx = np.fft.fftfreq(b.shape[1])[None, :]
    k = np.hypot(kx, ky)
    k[0, 0] = 1.0
    bk = np.fft.fft2(b)
    bx = np.real(np.fft.ifft2(-1j * kx / k * bk))
    by = np.real(np.fft.ifft2(-1j * ky / k * bk))
    return np.arctan2(-bx, by)


def pick_closest(azi, ref):
    d = np.angle(np.exp(1j * (azi - ref)))
    return np.where(np.abs(d) > np.pi / 2, azi + np.pi, azi)


def to_local(blos, btrv, azi, R):
    """Image-frame (B_los, B_trv, disambiguated azimuth) -> BHln, BHho, BHazi_nf2."""
    img = np.stack([-btrv * np.sin(azi), btrv * np.cos(azi), blos])
    loc = np.einsum("ij,jab->iab", R, img)
    bhazi = np.arctan2(-loc[0], loc[1])
    return loc[2], np.hypot(loc[0], loc[1]), np.mod(bhazi + np.pi, 2 * np.pi)


def significance_mask(wfa, quiet, k, sigma=6.0, min_area=800):
    """One mask for the series: True where the weak-field vector is kept.

    The weak-field transverse field has a noise floor (its median over
    photosphere without field, ``quiet`` (nt, ny, nx), is the level). Kept
    are connected regions (>= min_area px, holes filled) where the median
    over the series of the smoothed transverse or |line-of-sight| field
    exceeds k times that level. Returns (keep (ny, nx), level per frame [G])."""
    from scipy import ndimage as ndi
    level = np.array([np.nanmedian(w[..., 1][q]) for w, q in zip(wfa, quiet)])
    trv = np.median([ndi.gaussian_filter(w[..., 1], sigma) / n for w, n in zip(wfa, level)], 0)
    los = np.median([ndi.gaussian_filter(np.abs(w[..., 0]), sigma) / n for w, n in zip(wfa, level)], 0)
    keep = (trv > k) | (los > k)
    lab, n = ndi.label(keep)
    size = ndi.sum(keep, lab, np.arange(1, n + 1))
    keep = ndi.binary_fill_holes(np.isin(lab, 1 + np.flatnonzero(size >= min_area)))
    return keep, level


# ---------------------------------------------------------------------------
# CEA window
# ---------------------------------------------------------------------------
def window_wcs(hmi_cea_map, scale_factor, oversample, window):
    """WCS of the campaign window on the oversampled CEA grid of one HMI step
    (the grid reproject_map_to_cea writes), and the full grid shape."""
    import astropy.units as u
    ny, nx = hmi_cea_map.data.shape
    shape = (int(ny / scale_factor * oversample), int(nx / scale_factor * oversample))
    over = hmi_cea_map.resample((shape[1], shape[0]) * u.pixel)
    r0, r1, c0, c1 = window
    return over.wcs[r0:r1, c0:c1], shape


def footprint_window(sst_map, wcs_full, shape, margin=4):
    """Bounding box (row0, row1, col0, col1) of an SST map on the full oversampled grid."""
    import astropy.units as u
    ny, nx = sst_map.data.shape
    xs = np.r_[np.arange(nx), np.full(ny, nx - 1), np.arange(nx), np.zeros(ny)]
    ys = np.r_[np.zeros(nx), np.arange(ny), np.full(nx, ny - 1), np.arange(ny)]
    w = sst_map.pixel_to_world(xs * u.pix, ys * u.pix)
    px, py = wcs_full.world_to_pixel(w)
    return (max(0, int(np.floor(py.min())) - margin), min(shape[0], int(np.ceil(py.max())) + margin + 1),
            max(0, int(np.floor(px.min())) - margin), min(shape[1], int(np.ceil(px.max())) + margin + 1))


def write_layer(path, data, rep_map, window, extra):
    hdr = rep_map.fits_header.copy()
    for key in ("BLANK", "BSCALE", "BZERO"):
        hdr.remove(key, ignore_missing=True)
    hdr["CROPWIN"] = (" ".join(map(str, window)), "row0 row1 col0 col1 of the full export grid")
    for k, v in extra.items():
        hdr[k] = v
    hdr.add_history("export_me_wfa: local frame, 180-deg ambiguity resolved against HMI SHARP CEA")
    fits.PrimaryHDU(np.asarray(data, np.float32), hdr).writeto(path, overwrite=True,
                                                               output_verify="silentfix")


# ---------------------------------------------------------------------------
def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    p.add_argument("--tag", required=True, help="series name, e.g. obs_0828")
    p.add_argument("--me-dir", help="me_scanNNNN.fits of me_invert.py (full field of view)")
    p.add_argument("--me-grid", help="pyMilne parameter files on the weak-field grid, {frame} in the name")
    p.add_argument("--wfa", required=True, help="cube, or per-frame files with {frame}")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--times-file", help="npz with the frame times [s of day] (frame -> ME scan)")
    p.add_argument("--scans", type=int, nargs="+", help="ME scan number per frame")
    p.add_argument("--frames", type=int, nargs="+", help="frames to export (default all)")
    p.add_argument("--grid-ref", help="photospheric intensity on the weak-field grid: STiC profile "
                                      ".nc or .npy cube (nt, ny, nx); see the module text")
    p.add_argument("--hmi-dir", default=os.path.join(PROJ, "downloads"))
    p.add_argument("--window", nargs="+", default=[str(w) for w in WINDOW],
                   help="row0 row1 col0 col1, or 'auto' (bounding box of the footprint)")
    p.add_argument("--scale-range", type=float, nargs=2, default=(0.70, 0.90),
                   help="search range of the ME -> weak-field grid scale")
    p.add_argument("--l-angle", type=float,
                   help="longitude [deg] of the field of view for the local-frame matrix "
                        "(default: the value in run_alignment.py, valid for 08:28-08:48)")
    p.add_argument("--min-hmi-bh", type=float, default=100.0)
    p.add_argument("--mask-k", type=float, default=1.3,
                   help="wfam: keep where the series-median smoothed field exceeds k x noise level")
    p.add_argument("--algorithm", default="exact", choices=("exact", "interpolation"))
    p.add_argument("--no-write", action="store_true", help="registration + alignment only")
    a = p.parse_args(argv)

    warnings.simplefilter("ignore")
    import astropy.units as u
    from astropy.time import Time
    from sunpy.map import Map
    import run_alignment as ra
    from sst_hmi_align import hmi as hmod
    from sst_hmi_align.field_transform import hmi_reference_azimuth, lrf_matrix
    from sst_hmi_align.reprojection import _reproject_keep_date

    cfg = ra.CFG
    cfg.download_dir = os.path.join(os.path.abspath(a.hmi_dir), "")
    cfg.setup_paths(chdir=False)

    print("[1/5] inputs ...")
    if bool(a.me_dir) == bool(a.me_grid):
        raise SystemExit("give one of --me-dir and --me-grid")
    wfa = load_wfa(a.wfa)
    ref_cube = load_grid_ref(a.grid_ref, cfg.continuum_wave_index) if a.grid_ref else None
    if ref_cube is not None and ref_cube.shape != wfa.shape[:3]:
        raise SystemExit(f"--grid-ref {ref_cube.shape} does not match the weak-field maps {wfa.shape[:3]}")
    if a.me_grid:
        if not a.times_file:
            raise SystemExit("--me-grid needs --times-file (frame times)")
        isot = frame_times(a.times_file, cfg.obs_date, len(wfa))
        scan_no = [-1] * len(wfa)
        files = []
        for k in range(len(wfa)):
            hit = glob.glob(os.path.expanduser(a.me_grid.format(frame=k)))
            if len(hit) != 1:
                raise SystemExit(f"--me-grid: {len(hit)} files for frame {k}")
            files.append(hit[0])
        print(f"  {len(wfa)} weak-field frames {wfa.shape[1:3]}, ME maps on the same grid")
    else:
        scans = me_scans(a.me_dir)
        idx = match_scans(scans, len(wfa), a.times_file, a.scans)
        isot = [scans[i][1] for i in idx]
        scan_no = [scans[i][0] for i in idx]
        print(f"  {len(wfa)} weak-field frames {wfa.shape[1:3]}, {len(scans)} ME scans; "
              f"frame -> scan {scan_no}")
    print(f"  {isot[0][11:19]} .. {isot[-1][11:19]}")

    print("[2/5] ME -> weak-field grid ...")
    tr = None
    if a.me_grid:
        me = [me_from_grid_file(f) for f in files]
        if me[0][0].shape != wfa.shape[1:3]:
            raise SystemExit(f"--me-grid maps {me[0][0].shape} do not match the weak-field maps {wfa.shape[1:3]}")
        cc = [np.corrcoef(m[0].ravel(), w[..., 0].ravel())[0, 1] for m, w in zip(me, wfa)]
        print(f"  no registration needed; B_los ME vs weak field: corr {min(cc):.2f}-{max(cc):.2f}")
    else:
        scales = np.arange(a.scale_range[0], a.scale_range[1] + 1e-9, 0.01)
        if a.grid_ref:
            print("  ME far-wing intensity -> --grid-ref")
            tr, shape = register_series(scans, idx, ref_cube, "I_wing", scales)
        else:
            print("  no --grid-ref: ME B_los -> weak-field B_los (good to ~0.2 arcsec only)")
            tr, shape = register_series(scans, idx, wfa[..., 0], "Blos", scales)
        me = [me_on_grid(scans[i][2], tr, shape) for i in idx]
    if not all(np.isfinite(m[0]).all() for m in me):
        print(f"  note: {100 * np.mean([np.mean(~np.isfinite(m[0])) for m in me]):.2f}% of the grid has no ME data")
    if a.grid_ref:
        cube = ref_cube
    else:
        cube = np.stack([m[3] for m in me])
        cube = np.where(np.isfinite(cube), cube, np.nanmedian(cube))

    print("[3/5] alignment to HMI ...")
    hmi_maps, cea_cont, cea_br = ra.get_hmi_maps(cfg)
    hmi_times = hmod.parse_tai_times(hmod.map_obs_times(hmi_maps))
    print(f"  HMI steps: {[t[11:19] for t in hmi_times.isot]}")
    gap = max(abs((Time(t) - hmi_times[hmod.closest_time_index(t, hmi_times)]).to_value("s")) for t in isot)
    if gap > 420:
        raise SystemExit(f"  nearest HMI step is {gap / 60:.1f} min from an SST frame: "
                         "download the missing SHARP steps first")
    step_results, sst_maps = ra.align(cfg, cube, isot, hmi_maps, hmi_times)
    ra.verify(cfg, sst_maps, isot, cea_cont, hmi_times, all_frames=True)
    if a.no_write:
        return 0

    print("[4/5] disambiguation + local frame ...")
    cea = tuple(hmod.load_cea_maps(cfg.download_dir, c) for c in ("Bp", "Bt", "Br"))
    # local-frame matrix: L = Stonyhurst longitude of the field of view, B = latitude - B0
    from sunpy.coordinates import frames as sframes
    ny_s, nx_s = sst_maps[0].data.shape
    lon = np.mean([m.pixel_to_world((nx_s - 1) / 2 * u.pix, (ny_s - 1) / 2 * u.pix).transform_to(
        sframes.HeliographicStonyhurst(obstime=m.date)).lon.deg for m in (sst_maps[0], sst_maps[-1])])
    if a.l_angle is not None:
        cfg.l_angle_deg = a.l_angle
    print(f"  field of view at longitude {lon:.2f} deg; local-frame matrix uses L = {cfg.l_angle_deg} deg, "
          f"B = {cfg.b_angle_deg} deg")
    if abs(lon - cfg.l_angle_deg) > 0.5:
        raise SystemExit(f"  L differs from the field of view by {abs(lon - cfg.l_angle_deg):.1f} deg: "
                         f"rerun with --l-angle {lon:.1f}")
    R = lrf_matrix(cfg)
    frames = a.frames if a.frames is not None else list(range(len(wfa)))
    step_of = {k: hmod.closest_time_index(isot[k], hmi_times) for k in frames}
    grids = {j: window_wcs(cea[2][j], cfg.scale_factor, cfg.cea_oversample, (0, None, 0, None))
             for j in sorted(set(step_of.values()))}
    if a.window[0] == "auto":
        boxes = np.array([footprint_window(sst_maps[k], *grids[step_of[k]]) for k in frames])
        window = (int(boxes[:, 0].min()), int(boxes[:, 1].max()), int(boxes[:, 2].min()), int(boxes[:, 3].max()))
    else:
        window = tuple(int(w) for w in a.window)
    r0, r1, c0, c1 = window
    full_shape = grids[step_of[frames[0]]][1]
    center = [((c0 + c1) / 2 - full_shape[1] / 2) * SST_MM, ((r0 + r1) / 2 - full_shape[0] / 2) * SST_MM]
    print(f"  window {window} on the {full_shape[1]} x {full_shape[0]} grid, "
          f"centre ({center[0]:.6f}, {center[1]:.6f}) Mm")

    quiet = np.stack([np.hypot(m[0], m[1]) < 200.0 for m in me])
    keep, levels = significance_mask(wfa, quiet, a.mask_k)
    print(f"  weak-field transverse noise level {levels.min():.0f}-{levels.max():.0f} G; "
          f"wfam keeps {100 * keep.mean():.0f}% of the field of view")

    os.makedirs(a.out_dir, exist_ok=True)
    info = dict(tag=a.tag, window=list(window), coordinate_center=center, Mm_per_pixel=SST_MM,
                grid_shape=list(full_shape), me=os.path.abspath(a.me_dir) if a.me_dir else a.me_grid,
                wfa=a.wfa, grid_ref=a.grid_ref,
                me_to_grid=dict(scale=tr[0], rot_deg=tr[1], x0=tr[2], y0=tr[3]) if tr is not None else None,
                lrf=dict(B=cfg.b_angle_deg, L=cfg.l_angle_deg, P=cfg.p_angle_deg, B0=0.0),
                min_hmi_bh=a.min_hmi_bh, mask_k=a.mask_k, layers=["me", "wfa", "wfam"], frames={})

    # SHARP with the SST footprint cut out (the fitted z = 0 boundary next to the SST layers)
    cea_files = {c: sorted(glob.glob(os.path.join(cfg.download_dir, f"hmi.sharp_cea_720s.*_TAI.{c}.fits")))
                 for c in ("Bp", "Bt", "Br")}
    info["hmi_steps"] = {}
    for j in sorted(set(step_of.values())):
        k0 = min(k for k in frames if step_of[k] == j)
        foot = ~np.isnan(_reproject_keep_date(sst_maps[k0], cea[2][j].wcs, "exact").data)
        stamp = os.path.basename(cea_files["Br"][j]).split(".")[3]
        masked = {}
        for i, c in enumerate(("Bp", "Bt", "Br")):
            data = np.array(cea[i][j].data, float)
            data[foot] = np.nan
            masked[c] = f"{a.tag}_sharp_{stamp}_{c}_masked.fits"
            Map(data, cea[i][j].meta).save(os.path.join(a.out_dir, masked[c]), overwrite=True,
                                           output_verify="silentfix")
        info["hmi_steps"][str(j)] = dict(time=hmi_times[j].isot, stamp=stamp, masked=masked,
                                         raw={c: os.path.basename(cea_files[c][j]) for c in cea_files},
                                         masked_px=int(foot.sum()))
        print(f"  HMI step {stamp}: {int(foot.sum())} SHARP pixels under the SST footprint -> *_masked.fits")

    print("[5/5] reprojection + files ...")
    for k in frames:
        j = step_of[k]
        blos, btrv, azi, _ = me[k]
        ref, bh = hmi_reference_azimuth(sst_maps[k], cea[0][j], cea[1][j], cea[2][j], R)
        use = np.isfinite(ref) & (bh >= a.min_hmi_bh)
        ref = np.where(use, ref, potential_azimuth(blos))
        wl, wt, wa = (wfa[k, ..., i] for i in range(3))
        level = float(levels[k])
        layers = {"me": to_local(blos, btrv, pick_closest(azi, ref), R),
                  "wfa": to_local(wl, wt, pick_closest(wa, ref), R)}
        flipped = {"me": float(np.nanmean(np.abs(np.angle(np.exp(1j * (azi - ref)))) > np.pi / 2)),
                   "wfa": float(np.nanmean(np.abs(np.angle(np.exp(1j * (wa - ref)))) > np.pi / 2))}

        wcs_win = grids[j][0][r0:r1, c0:c1]
        meta = sst_maps[k].meta.copy()
        rep = lambda d: _reproject_keep_date(Map(d, meta), wcs_win, a.algorithm)
        keep_cea = rep(keep.astype(float)).data > 0.5
        out = {}
        for name, (ln, ho, az) in layers.items():
            rep_map = rep(ln)
            az_cea = np.mod(np.arctan2(rep(np.sin(az)).data, rep(np.cos(az)).data), 2 * np.pi)
            out[name] = (rep_map.data, rep(ho).data, az_cea)
        out["wfam"] = tuple(np.where(keep_cea, d, np.nan) for d in out["wfa"])
        if a.window[0] != "auto":
            # the window must hold the whole footprint
            box = footprint_window(sst_maps[k], *grids[j], margin=0)
            if box[0] < r0 or box[1] > r1 or box[2] < c0 or box[3] > c1:
                raise SystemExit(f"frame {k}: footprint {box} leaves the window {window}; use --window auto")
        extra = {"FRAME": k, "MESCAN": scan_no[k], "SSTTIME": isot[k],
                 "HMISTEP": hmi_times[j].isot, "DISAMB": "HMI", "AZICONV": "NF2"}
        for name, data in out.items():
            e = dict(extra, LAYER=name)
            if name != "me":
                e["WFALEVEL"] = (round(level, 1), "[G] median B_trv where ME |B| < 200 G")
            for q, d in zip(QUANT, data):
                write_layer(os.path.join(a.out_dir, f"{a.tag}_f{k:02d}_{name}_{q}.fits"), d, rep_map, window, e)
        fin = np.isfinite(out["wfa"][0])
        info["frames"][str(k)] = dict(
            time=isot[k], me_scan=scan_no[k], hmi_step=hmi_times[j].isot, hmi_index=int(j),
            hmi_corner_px=[float(step_results[j].x_pix), float(step_results[j].y_pix)],
            wfa_level=level, wfam_kept=float(np.mean(keep_cea[fin])), flipped=flipped,
            hmi_reference=float(np.mean(use)))
        print(f"  frame {k:2d} {isot[k][11:19]} (HMI {hmi_times[j].isot[11:19]}): HMI reference on "
              f"{100 * np.mean(use):.0f}% of the pixels, flipped ME {100 * flipped['me']:.0f}% / "
              f"WFA {100 * flipped['wfa']:.0f}%, weak-field level {level:.0f} G, wfam keeps "
              f"{100 * info['frames'][str(k)]['wfam_kept']:.0f}%")
    with open(os.path.join(a.out_dir, f"{a.tag}_layers.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(f"wrote {len(frames) * 9} layer files, {3 * len(info['hmi_steps'])} masked SHARP files "
          f"and {a.tag}_layers.json to {a.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
