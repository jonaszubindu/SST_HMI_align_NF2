#!/usr/bin/env python
"""
disambiguate_hmi.py
===================
Re-disambiguate EXISTING SST exports (local-frame BHln / BHho / BHazi on
the HMI CEA grid) against the HMI SHARP CEA vector field — the
post-processing equivalent of the pipeline's ``DISAMBIG_METHOD = "hmi"``,
for files that were exported with the "legacy" disambiguation.

Why all three quantities change
-------------------------------
The 180-degree ambiguity lives in the line-of-sight (image) frame: the
measurement fixes B_LOS and the AXIS of the image-plane transverse field;
the two allowed solutions differ by flipping that transverse component.
Away from disk centre the two solutions differ in ALL local components
(vertical field, horizontal strength and azimuth), so the script rewrites
BHln, BHho and the azimuth, not only the azimuth.

Per pixel
---------
1. local vector A from the files: B_x(west) = -BHho sin(BHazi),
   B_y(north) = BHho cos(BHazi), B_z = BHln
2. image frame: I = R^T A, with R the Gary & Hagyard (1989) matrix the
   export used (B, L, P; B0 = 0 — the pipeline's lrf_matrix). R is
   orthogonal and a single matrix was applied to the whole FOV, so this
   inversion is exact.
3. second allowed solution: I' = (-I_x, -I_y, I_z); A' = R I'
4. HMI vector (Bp, -Bt, Br) at the same position (bilinear from the raw,
   UNMASKED SHARP CEA map of the nearest HMI step), taken to the image
   frame the same way; keep A or A', whichever has the image-plane
   transverse field closer to HMI's (the pipeline's rule). Where HMI's
   horizontal field is below --min-hmi-bh the existing choice is kept.

Outputs (same file names as the pipeline exports, in --out-dir):
``*_BHln_*``, ``*_BHho_*``, ``*_BHazi_nf2_*`` (NF2 convention, ready for
NF2 with ambiguous: false) and optionally ``*_BHazi_*``. Headers carry
DISAMB = 'HMI' plus HISTORY (geometry, HMI file, flipped fraction);
originals are never modified.

Input azimuth may be ``*_BHazi_*`` (pipeline convention) or
``*_BHazi_nf2_*`` (from fix_azi_for_nf2.py, AZICONV = 'NF2'); the plain
one is preferred when both exist.

Caveats: pixels damaged by the old angle-averaging across the 0/2pi wrap
(~0.2 %) are not repaired (neither candidate is right there); re-exporting
with the current pipeline avoids them.

Needs numpy, scipy and astropy (no repo imports — runs on the cluster as
is). The B/L/P defaults are the values the 0828 exports were made with;
the LRF matrix must be the SAME one the export used.

Usage
-----
    python disambiguate_hmi.py --sst-dir sst_obs --hmi-dir hmi_raw --out-dir sst_obs_hmi --dry-run
    python disambiguate_hmi.py --sst-dir sst_obs --hmi-dir hmi_raw --out-dir sst_obs_hmi
"""

import argparse
import datetime
import glob
import os
import re
import sys

import numpy as np
from astropy.io import fits
from astropy.time import Time
from astropy.wcs import WCS


# ---------------------------------------------------------------------------
# geometry: Gary & Hagyard (1989) eq. 1 with B0 = 0 — identical to
# utils_fun_disambig.prep_transformation_grid_matrices(B, 0, B, L, 0, L, P),
# which the export used (verified against an independent sunpy transform)
# ---------------------------------------------------------------------------
def lrf_matrix(B_deg, L_deg, P_deg):
    B, L, P = np.deg2rad([B_deg, L_deg, P_deg])
    B0 = L0 = 0.0
    a11 = -np.sin(B0) * np.sin(P) * np.sin(L - L0) + np.cos(P) * np.cos(L)
    a12 = -np.sin(B0) * np.cos(P) * np.sin(L - L0) - np.sin(P) * np.cos(L)
    a13 = -np.cos(B0) * np.sin(L - L0)
    a21 = (-np.sin(B) * (np.sin(B0) * np.sin(P) * np.cos(L - L0) + np.cos(P) * np.sin(L - L0))
           - np.cos(B) * np.cos(B0) * np.sin(P))
    a22 = (-np.sin(B) * (np.sin(B0) * np.cos(P) * np.cos(L - L0) - np.sin(P) * np.sin(L - L0))
           + np.cos(B) * np.cos(B0) * np.cos(P))
    a23 = -np.cos(B0) * np.sin(B) * np.cos(L - L0) + np.sin(B0) * np.cos(B)
    a31 = (np.cos(B) * (np.sin(B0) * np.sin(P) * np.cos(L - L0) + np.cos(P) * np.sin(L - L0))
           - np.sin(B) * np.cos(B0) * np.sin(P))
    a32 = (-np.cos(B) * (np.sin(B0) * np.cos(P) * np.cos(L - L0) - np.sin(P) * np.sin(L - L0))
           + np.sin(B) * np.cos(B0) * np.cos(P))
    a33 = np.cos(B) * np.cos(B0) * np.cos(L - L0) + np.sin(B) * np.sin(B0)
    R = np.array([[a11, a12, a13], [a21, a22, a23], [a31, a32, a33]])
    # The G&H implementation is only a valid rotation for B0 = 0 AND P = 0
    # (max |RR^T - I| = 0.029 at P = 1 deg, 0.086 at P = 3 deg).
    if not np.allclose(R @ R.T, np.eye(3), atol=1e-10):
        raise ValueError(f"LRF matrix not orthogonal for P = {P_deg} deg: the Gary & "
                         f"Hagyard implementation is only valid for P = 0 (north-up "
                         f"helioprojective data)")
    return R


# ---------------------------------------------------------------------------
# I/O helpers
# ---------------------------------------------------------------------------
def read_image(path):
    """(data, header, hdu_index, hdulist-header-copies) of the image HDU."""
    with fits.open(path, memmap=True) as h:
        idx = next(i for i, x in enumerate(h) if x.data is not None)
        return np.asarray(h[idx].data, dtype=float), h[idx].header.copy(), idx, \
            [x.header.copy() for x in h]


def write_like(template, out_path, data, extra_cards, history, overwrite):
    """Write ``data`` with the HDU layout/header of ``template``."""
    with fits.open(template, memmap=True) as h:
        idx = next(i for i, x in enumerate(h) if x.data is not None)
        hdus = []
        for i, x in enumerate(h):
            if i == idx:
                hd = x.header.copy()
                for k, v in extra_cards.items():
                    hd[k] = v
                for line in history:
                    hd.add_history(line)
                cls = fits.PrimaryHDU if i == 0 else fits.ImageHDU
                hdus.append(cls(data=data.astype(x.data.dtype), header=hd))
            else:
                hdus.append(x.copy())
        fits.HDUList(hdus).writeto(out_path, overwrite=overwrite,
                                   output_verify="silentfix")


def hmi_steps(hmi_dir):
    """{time: {seg: path}} for raw SHARP CEA Bp/Bt/Br files."""
    steps = {}
    for f in glob.glob(os.path.join(hmi_dir, "hmi.sharp_cea_720s.*_TAI.B[ptr].fits")):
        m = re.search(r"\.(\d{8})_(\d{6})_TAI\.(B[ptr])\.fits$", os.path.basename(f))
        d, t, seg = m.groups()
        key = Time(f"{d[:4]}-{d[4:6]}-{d[6:]}T{t[:2]}:{t[2:4]}:{t[4:]}", scale="tai")
        steps.setdefault(key.isot, {})[seg] = f
    out = {Time(k, scale="tai"): v for k, v in steps.items() if len(v) == 3}
    if not out:
        raise FileNotFoundError(f"no complete raw SHARP CEA Bp/Bt/Br sets in {hmi_dir} "
                                f"(masked *_masked files cannot be used: NaN in the footprint)")
    return out


def find_sets(sst_dir):
    """Group exports by (timerange, ltau) -> {BHln, BHho, azi(path, is_nf2)}."""
    sets = {}
    for f in glob.glob(os.path.join(sst_dir, "*_REPROJECTED_TO_HMI_CEA.fits")):
        b = os.path.basename(f)
        m = re.search(r"(.*_ltau_\d+)_(BHln|BHho|BHazi_nf2|BHazi)_REPROJECTED_TO_HMI_CEA\.fits$", b)
        if not m:
            continue
        stem, q = m.groups()
        sets.setdefault(stem, {})[q] = f
    out = []
    for stem, d in sorted(sets.items()):
        if "BHln" in d and "BHho" in d and ("BHazi" in d or "BHazi_nf2" in d):
            azi, nf2 = (d["BHazi"], False) if "BHazi" in d else (d["BHazi_nf2"], True)
            out.append((stem, d["BHln"], d["BHho"], azi, nf2))
    return out


# ---------------------------------------------------------------------------
def stats(ax, ay, hx, hy, mask):
    d = np.degrees(np.angle(np.exp(1j * (np.arctan2(ay, ax) - np.arctan2(hy, hx)))))[mask]
    return np.mean(np.abs(d) < 30), np.mean(np.abs(np.abs(d) - 180) < 30)


def process(stem, f_ln, f_ho, f_az, az_is_nf2, steps, R, out_dir, min_hmi_bh,
            also_bhazi, overwrite, dry_run, geom, strong=150.0):
    ln, h_ln, _, _ = read_image(f_ln)
    ho, _, _, _ = read_image(f_ho)
    az, h_az, _, _ = read_image(f_az)
    if az_is_nf2:
        az = az - np.pi                                   # back to BHazi convention
    if not (ln.shape == ho.shape == az.shape):
        raise ValueError(f"{stem}: BHln/BHho/azi shapes differ")

    fin = np.isfinite(ln) & np.isfinite(ho) & np.isfinite(az)
    ys, xs = np.where(fin)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    sl = (slice(y0, y1), slice(x0, x1))
    f = fin[sl]

    # 1. local vector from the files
    A = np.stack([-ho[sl] * np.sin(az[sl]), ho[sl] * np.cos(az[sl]), ln[sl]])

    # 2./3. image frame, second allowed solution
    I = np.einsum("ji,jab->iab", R, A)                    # R^T A
    I_alt = I * np.array([-1.0, -1.0, 1.0])[:, None, None]
    A_alt = np.einsum("ij,jab->iab", R, I_alt)

    # 4. HMI at the same positions (nearest HMI step to the file's DATE-OBS)
    t_file = Time(h_ln.get("DATE-OBS") or h_ln.get("date-obs"))
    t_step = min(steps, key=lambda t: abs((t - t_file).to_value("s")))
    hp, hhdr, _, _ = read_image(steps[t_step]["Bp"])
    ht, _, _, _ = read_image(steps[t_step]["Bt"])
    hr, _, _, _ = read_image(steps[t_step]["Br"])
    w_sst, w_hmi = WCS(h_ln).celestial, WCS(hhdr).celestial
    yy, xx = np.mgrid[y0:y1, x0:x1]
    lon, lat = w_sst.pixel_to_world_values(xx, yy)
    px, py = w_hmi.world_to_pixel_values(lon, lat)
    from scipy.ndimage import map_coordinates
    samp = lambda a: map_coordinates(a, [py, px], order=1, mode="constant", cval=np.nan)
    H = np.stack([samp(hp), -samp(ht), samp(hr)])         # west, north, up
    H_img = np.einsum("ji,jab->iab", R, H)
    hmi_bh = np.hypot(H[0], H[1])

    use = f & np.isfinite(hmi_bh) & (hmi_bh >= min_hmi_bh)
    flip = use & (I[0] * H_img[0] + I[1] * H_img[1] < 0)
    A_new = np.where(flip[None], A_alt, A)

    # diagnostics in the local frame (strong field in both)
    s = f & np.isfinite(hmi_bh) & (hmi_bh > strong) & (np.hypot(A[0], A[1]) > strong)
    s2 = f & np.isfinite(hmi_bh) & (hmi_bh > strong) & (np.hypot(A_new[0], A_new[1]) > strong)
    before = stats(A[0], A[1], H[0], H[1], s)
    after = stats(A_new[0], A_new[1], H[0], H[1], s2)
    corr_bz = np.corrcoef(A_new[2][s2], H[2][s2])[0, 1] if s2.sum() > 10 else np.nan
    frac = flip[f].mean()
    print(f"{os.path.basename(stem)}: HMI step {t_step.isot[11:19]} TAI | flipped {frac:.1%} of pixels "
          f"({flip[s].mean() if s.any() else np.nan:.1%} of strong-field) | vs HMI aligned/reversed "
          f"{before[0]:.0%}/{before[1]:.0%} -> {after[0]:.0%}/{after[1]:.0%} | corr(B_z, Br) {corr_bz:.2f}")
    if dry_run:
        return

    # outputs
    new_ln, new_ho, new_az = (np.full(ln.shape, np.nan) for _ in range(3))
    new_ln[sl] = np.where(f, A_new[2], np.nan)
    new_ho[sl] = np.where(f, np.hypot(A_new[0], A_new[1]), np.nan)
    new_az[sl] = np.where(f, np.mod(np.arctan2(A_new[1], A_new[0]) - np.pi / 2, 2 * np.pi), np.nan)

    os.makedirs(out_dir, exist_ok=True)
    hist = [f"disambiguate_hmi {datetime.date.today().isoformat()}: 180-deg ambiguity "
            f"re-resolved in the LOS frame against HMI SHARP CEA",
            f"HMI step {t_step.isot} TAI ({os.path.basename(steps[t_step]['Br'])})",
            f"LRF geometry B={geom[0]} L={geom[1]} P={geom[2]} B0=0 deg; min_hmi_bh={min_hmi_bh} G",
            f"flipped {frac:.2%} of pixels"]
    base = os.path.basename(stem)
    cards = {"DISAMB": ("HMI", "180-deg ambiguity resolved against HMI SHARP")}
    outs = [("BHln", new_ln, f_ln, {}), ("BHho", new_ho, f_ho, {}),
            ("BHazi_nf2", np.mod(new_az + np.pi, 2 * np.pi), f_az,
             {"AZICONV": ("NF2", "azi = (BHazi + pi) mod 2pi, NF2 los_trv_azi")})]
    if also_bhazi:
        outs.append(("BHazi", new_az, f_az, {"AZICONV": ("PIPELINE", "B_x=-B sin(azi), B_y=B cos(azi)")}))
    for q, data, tmpl, extra in outs:
        out = os.path.join(out_dir, f"{base}_{q}_REPROJECTED_TO_HMI_CEA.fits")
        if os.path.exists(out) and not overwrite:
            print(f"    exists, skipped: {out}")
            continue
        write_like(tmpl, out, data, {**cards, **extra}, hist, overwrite)
        print(f"    wrote {out}")


def main(argv=None):
    p = argparse.ArgumentParser(description="Re-disambiguate SST exports against HMI")
    p.add_argument("--sst-dir", required=True, help="folder with *_BHln_/*_BHho_/*_BHazi(_nf2)_ exports")
    p.add_argument("--hmi-dir", required=True, help="folder with RAW hmi.sharp_cea_720s.*.{Bp,Bt,Br}.fits")
    p.add_argument("--out-dir", required=True, help="output folder (never the input folder)")
    p.add_argument("--b", type=float, default=-14.5, help="LRF latitude B used in the export [deg]")
    p.add_argument("--l", type=float, default=-32.0, help="LRF longitude L used in the export [deg]")
    p.add_argument("--p", type=float, default=0.0, help="LRF P angle used in the export [deg]")
    p.add_argument("--min-hmi-bh", type=float, default=100.0,
                   help="keep the existing choice where HMI's horizontal field is weaker [G]")
    p.add_argument("--match", default="", help="only process sets whose name contains this")
    p.add_argument("--also-bhazi", action="store_true", help="also write *_BHazi_ (pipeline convention)")
    p.add_argument("--dry-run", action="store_true", help="report only, write nothing")
    p.add_argument("--overwrite", action="store_true")
    args = p.parse_args(argv)

    if os.path.abspath(args.out_dir) == os.path.abspath(args.sst_dir):
        p.error("--out-dir must differ from --sst-dir (originals are never overwritten)")
    R = lrf_matrix(args.b, args.l, args.p)
    steps = hmi_steps(args.hmi_dir)
    sets = [s for s in find_sets(args.sst_dir) if args.match in os.path.basename(s[0])]
    if not sets:
        print("no complete BHln/BHho/BHazi sets found"); return 1
    print(f"{len(sets)} set(s); HMI steps: {[t.isot[11:19] for t in sorted(steps)]} TAI")
    for stem, f_ln, f_ho, f_az, nf2 in sets:
        process(stem, f_ln, f_ho, f_az, nf2, steps, R, args.out_dir, args.min_hmi_bh,
                args.also_bhazi, args.overwrite, args.dry_run, (args.b, args.l, args.p))
    return 0


if __name__ == "__main__":
    sys.exit(main())
