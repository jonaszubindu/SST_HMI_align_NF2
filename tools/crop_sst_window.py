#!/usr/bin/env python
"""
crop_sst_window.py
==================
Cut the SST exports (5960 x 12386 grid, NaN outside the footprint) down to
the window the NF2 campaign reads, so they can be copied off the cluster
for checking: ~6 MB instead of ~590 MB per file. The WCS is kept (CRPIX
shifted), data are written as float32, header gets CROPWIN + HISTORY.
Refuses a file with finite pixels outside the window.

Usage (from the NF2 run directory)
-----
    python crop_sst_window.py sst_obs_hmi sst_obs -o sst_crops
    python crop_sst_window.py sst_obs_hmi -o sst_crops --window 2190 3262 6776 8098
"""

import argparse
import glob
import os
import sys

import numpy as np
from astropy.io import fits

WINDOW = (2190, 3262, 6776, 8098)          # row0, row1, col0, col1 (= make_nf2_campaign.SST_WINDOW)
PATTERNS = ("*_BHln_REPROJECTED_TO_HMI_CEA.fits", "*_BHho_REPROJECTED_TO_HMI_CEA.fits",
            "*_BHazi_nf2_REPROJECTED_TO_HMI_CEA.fits")


def crop(path, out, window):
    r0, r1, c0, c1 = window
    with fits.open(path, memmap=True) as h:
        i = next(k for k, x in enumerate(h) if x.data is not None)
        d = h[i].data
        n_out = sum(int(np.isfinite(p).sum()) for p in (d[:r0], d[r1:], d[r0:r1, :c0], d[r0:r1, c1:]))
        if n_out:
            raise ValueError(f"{n_out} finite pixels outside the window")
        data = np.asarray(d[r0:r1, c0:c1], dtype=np.float32)
        hdr = h[i].header.copy()
    for key in ("BLANK", "BSCALE", "BZERO"):
        hdr.remove(key, ignore_missing=True)
    hdr["CRPIX1"] = hdr["CRPIX1"] - c0
    hdr["CRPIX2"] = hdr["CRPIX2"] - r0
    hdr["CROPWIN"] = (" ".join(map(str, window)), "row0 row1 col0 col1 of the full export")
    hdr.add_history(f"crop_sst_window: cut from {os.path.basename(path)}")
    fits.PrimaryHDU(data, hdr).writeto(out, overwrite=True)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("dirs", nargs="+", help="export folders (e.g. sst_obs_hmi sst_obs)")
    p.add_argument("-o", "--out-dir", required=True)
    p.add_argument("--window", type=int, nargs=4, default=WINDOW)
    a = p.parse_args(argv)
    n = bad = 0
    for d in a.dirs:
        out_dir = os.path.join(a.out_dir, os.path.basename(os.path.normpath(d)))
        os.makedirs(out_dir, exist_ok=True)
        files = sorted(f for pat in PATTERNS for f in glob.glob(os.path.join(d, pat)))
        for f in files:
            out = os.path.join(out_dir, os.path.basename(f))
            try:
                crop(f, out, a.window)
                n += 1
            except Exception as e:
                bad += 1
                print(f"ERROR {f}: {e}")
        print(f"{d}: {len(files)} files -> {out_dir}")
    print(f"{n} cropped, {bad} errors")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
