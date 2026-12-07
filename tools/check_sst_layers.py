#!/usr/bin/env python
"""
check_sst_layers.py
===================
Input check for the SST layers of an NF2 campaign, before any run: every
layer written by export_me_wfa.py is averaged to the HMI pixels and
compared with the SHARP CEA vector field of the frame's HMI step (local
frame: x = west, y = north, z = up).

Per frame and layer
    corr x/y/z   correlation of the three components
    Bz slope     regression slope of the layer's Bz on HMI's
    Bh ratio     median horizontal field, layer / HMI   (HMI |B| > 300 G)
    dir          median angle between the horizontal fields, and the
                 share that is more than 90 deg apart   (HMI |B| > 300 G)

The photospheric layer should agree with HMI (it replaces HMI inside the
footprint). The chromospheric layer is a different height: lower |Bz|,
more horizontal field; its numbers describe the difference, not an error.

Usage
-----
    python tools/check_sst_layers.py output/nf2_me_wfa/sst_mewfa/obs_0828_layers.json \\
        --hmi downloads [--frames 0 5 10] [-o check.json]
"""

import argparse
import json
import os
import sys

import numpy as np
from astropy.io import fits

SUB = 0.03 / 0.00225                     # SST CEA pixels per SHARP pixel


def read_layer(d, tag, frame, layer):
    f = os.path.join(d, f"{tag}_f{frame:02d}_{layer}_{{}}.fits")
    ln, ho, az = (fits.getdata(f.format(q)).astype(np.float64) for q in ("BHln", "BHho", "BHazi_nf2"))
    phi = np.pi - az                                         # as NF2 loads it
    return np.stack([ho * np.sin(phi), ho * np.cos(phi), ln], -1)     # (row, col, 3)


def to_hmi_pixels(v, window):
    """Average the layer over each SHARP pixel. Returns (mean vector (n, 3), SHARP row, col)
    for pixels that are > 95 % covered."""
    r0, r1, c0, c1 = window
    iy = ((r0 + np.arange(v.shape[0])) / SUB).astype(int)
    ix = ((c0 + np.arange(v.shape[1])) / SUB).astype(int)
    w = ix.max() - ix.min() + 1
    key = ((iy[:, None] - iy.min()) * w + (ix[None, :] - ix.min())).ravel()
    n = key.max() + 1
    ok = np.all(np.isfinite(v), -1).ravel()
    cnt, good = np.bincount(key, minlength=n), np.bincount(key, weights=ok, minlength=n)
    mean = np.stack([np.bincount(key, weights=np.where(ok, v[..., k].ravel(), 0), minlength=n)
                     / np.maximum(good, 1) for k in range(3)], -1)
    kk = np.flatnonzero((good > 0.95 * cnt) & (cnt > 0.5 * SUB ** 2))
    return mean[kk], kk // w + iy.min(), kk % w + ix.min()


def compare(s, h, strong=300.0):
    hb, sb = np.hypot(h[:, 0], h[:, 1]), np.hypot(s[:, 0], s[:, 1])
    m = np.linalg.norm(h, axis=-1) > strong
    ang = np.degrees(np.arccos(np.clip((s[m, 0] * h[m, 0] + s[m, 1] * h[m, 1])
                                       / (sb[m] * hb[m] + 1e-9), -1, 1)))
    return {"n": int(len(s)), "n_strong": int(m.sum()),
            "corr_Bx": float(np.corrcoef(s[:, 0], h[:, 0])[0, 1]),
            "corr_By": float(np.corrcoef(s[:, 1], h[:, 1])[0, 1]),
            "corr_Bz": float(np.corrcoef(s[:, 2], h[:, 2])[0, 1]),
            "Bz_slope": float(np.polyfit(h[:, 2], s[:, 2], 1)[0]),
            "Bh_ratio": float(np.median(sb[m]) / np.median(hb[m])) if m.sum() else None,
            "dir_median_deg": float(np.median(ang)) if m.sum() else None,
            "dir_gt90_frac": float(np.mean(ang > 90)) if m.sum() else None}


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("layers", help="<tag>_layers.json of export_me_wfa.py")
    p.add_argument("--hmi", required=True, help="folder with the raw SHARP CEA Bp/Bt/Br files")
    p.add_argument("--frames", type=int, nargs="+")
    p.add_argument("-o", "--out")
    a = p.parse_args(argv)
    info = json.load(open(a.layers))
    d = os.path.dirname(os.path.abspath(a.layers))
    frames = a.frames if a.frames is not None else sorted(int(k) for k in info["frames"])
    res = {}
    print(f"{'frame':5s} {'time':8s} {'HMI':5s} {'layer':5s} {'n px':>5s} {'corr x/y/z':>15s} {'Bz slope':>8s} "
          f"{'Bh ratio':>8s} {'dir med':>7s} {'>90 deg':>7s}")
    for k in frames:
        fr = info["frames"][str(k)]
        step = info["hmi_steps"][str(fr["hmi_index"])]
        g = lambda c: fits.getdata(os.path.join(a.hmi, step["raw"][c])).astype(np.float64)
        hmi = np.stack([g("Bp"), -g("Bt"), g("Br")], -1)
        for layer in info["layers"]:
            s, row, col = to_hmi_pixels(read_layer(d, info["tag"], k, layer), info["window"])
            h = hmi[row, col]
            ok = np.all(np.isfinite(h), -1)
            r = compare(s[ok], h[ok])
            res[f"{k}/{layer}"] = r
            print(f"{k:5d} {fr['time'][11:19]} {step['stamp'][9:11]}:{step['stamp'][11:13]} {layer:5s} {r['n']:5d} "
                  f"{r['corr_Bx']:.2f}/{r['corr_By']:.2f}/{r['corr_Bz']:.2f} {r['Bz_slope']:8.2f} "
                  f"{r['Bh_ratio']:8.2f} {r['dir_median_deg']:7.0f} {100 * r['dir_gt90_frac']:6.1f}%")
    print("\nmedian over frames")
    for layer in info["layers"]:
        rows = [res[f"{k}/{layer}"] for k in frames]
        med = lambda key: np.median([r[key] for r in rows])
        print(f"  {layer:5s} corr x/y/z {med('corr_Bx'):.2f}/{med('corr_By'):.2f}/{med('corr_Bz'):.2f}  "
              f"Bz slope {med('Bz_slope'):.2f}  Bh ratio {med('Bh_ratio'):.2f}  "
              f"direction {med('dir_median_deg'):.0f} deg, {100 * med('dir_gt90_frac'):.1f}% > 90 deg")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=1)
    return 0


if __name__ == "__main__":
    sys.exit(main())
