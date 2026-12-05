#!/usr/bin/env python
"""
fix_azi_for_nf2.py
==================
Convert SST azimuth FITS files to NF2's ``los_trv_azi`` azimuth
convention, so they can be fed to NF2 (with or without NF2's automatic
disambiguation).

Why: our exports (``*_BHazi_*`` from field_transform, and the older
``*_azi_*`` exports of the original notebook) use

    B_x = -B_trv * sin(azi),   B_y = +B_trv * cos(azi)

while NF2 loads a ``los_trv_azi`` boundary as ``pi - azi`` and uses
``B_x = B_trv * sin(.)``, ``B_y = B_trv * cos(.)`` (checked in NF2
v0.3, v0.4.3 ``main`` and ``multi_height_sst``). NF2 therefore reads
our files with every horizontal vector reversed. The fix is

    azi_nf2 = (azi + pi) mod 2 pi

written to a NEW file next to the original (``_BHazi_`` ->
``_BHazi_nf2_``, ``_azi_`` -> ``_azi_nf2_``). Originals are never
modified. NaNs (outside the SST footprint) stay NaN. Converted files
carry ``AZICONV = 'NF2'`` in the header and are skipped on re-runs.

This converts the CONVENTION only; the 180-degree choice inside the file
is unchanged. To also re-resolve the ambiguity against HMI use
disambiguate_hmi.py (which writes *_BHazi_nf2_* itself). NF2 should be
run with ``ambiguous: false``: its Cartesian ambiguous mode flips only
the local horizontal field, which is the real ambiguity only at disk
centre.

Only numpy + astropy are needed (runs on the cluster as is).

Usage
-----
    python fix_azi_for_nf2.py /path/to/sst_obs                # one folder
    python fix_azi_for_nf2.py /sml/zbindenj -r --dry-run      # search tree, list only
    python fix_azi_for_nf2.py file1.fits file2.fits           # explicit files
    python fix_azi_for_nf2.py /path -r --overwrite            # redo existing outputs
"""

import argparse
import datetime
import glob
import os
import sys

import numpy as np
from astropy.io import fits

PATTERNS = ("*_BHazi_REPROJECTED_TO_HMI_CEA.fits",
            "*_azi_REPROJECTED_TO_HMI_CEA.fits")
FLAG = "AZICONV"


def nf2_name(path: str) -> str:
    """Output path: ``_BHazi_`` -> ``_BHazi_nf2_`` (or ``_azi_`` ->
    ``_azi_nf2_``) in the file name, same folder."""
    folder, name = os.path.split(path)
    for token in ("_BHazi_", "_azi_"):
        if token in name:
            return os.path.join(folder,
                                name.replace(token, token[:-1] + "_nf2_", 1))
    raise ValueError(f"not an azimuth file name: {name}")


def fix_azi_file(path: str, out_path: str | None = None,
                 overwrite: bool = False, dry_run: bool = False) -> str:
    """
    Convert one azimuth FITS file to the NF2 convention.

    Returns a one-word status: 'written', 'exists', 'already-nf2',
    'dry-run'. Raises ValueError if the data do not look like radians
    (guards against converting a degree map or a non-azimuth file).
    """
    out_path = out_path or nf2_name(path)
    if os.path.exists(out_path) and not overwrite:
        return "exists"

    with fits.open(path, memmap=True) as hdul:
        idx = next(i for i, h in enumerate(hdul) if h.data is not None)
        header = hdul[idx].header
        if str(header.get(FLAG, "")).upper() == "NF2":
            return "already-nf2"

        data = np.asarray(hdul[idx].data)
        finite = data[np.isfinite(data)]
        if finite.size == 0:
            raise ValueError(f"{path}: no finite pixels")
        lo, hi = float(finite.min()), float(finite.max())
        if lo < -0.05 or hi > 2 * np.pi + 0.05:
            raise ValueError(f"{path}: values {lo:.3g}..{hi:.3g} are not "
                             f"radians in [0, 2pi] — refusing to convert")
        if dry_run:
            return "dry-run"

        new = np.mod(data + np.pi, 2 * np.pi).astype(data.dtype)

        new_header = header.copy()
        new_header[FLAG] = ("NF2", "azi = (orig + pi) mod 2pi, NF2 los_trv_azi")
        new_header.add_history(
            f"fix_azi_for_nf2 {datetime.date.today().isoformat()}: "
            f"azimuth converted to NF2 convention (+pi mod 2pi)")
        new_header.add_history(f"source: {os.path.basename(path)}")

        hdus = []
        for i, h in enumerate(hdul):
            if i == idx:
                cls = fits.PrimaryHDU if i == 0 else fits.ImageHDU
                hdus.append(cls(data=new, header=new_header))
            else:
                hdus.append(h.copy())
        fits.HDUList(hdus).writeto(out_path, overwrite=overwrite,
                                   output_verify="silentfix")

    # verify: every finite pixel differs from the original by exactly pi
    with fits.open(path, memmap=True) as a, fits.open(out_path, memmap=True) as b:
        x = np.asarray(a[idx].data)
        y = np.asarray(b[idx].data)
        ok = np.isfinite(x)
        d = np.abs(np.angle(np.exp(1j * (y[ok] - x[ok]))))
        if not (np.allclose(d, np.pi, atol=1e-4) and np.isnan(y[~ok]).all()):
            raise RuntimeError(f"verification failed for {out_path}")
    return "written"


def find_files(roots, recursive: bool):
    files = []
    for root in roots:
        if os.path.isfile(root):
            files.append(root)
            continue
        for pat in PATTERNS:
            files += glob.glob(os.path.join(root, "**", pat) if recursive
                               else os.path.join(root, pat),
                               recursive=recursive)
    # never feed our own outputs back in
    return sorted({f for f in files if "_nf2_" not in os.path.basename(f)})


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n")[3])
    p.add_argument("paths", nargs="+", help="folders and/or files")
    p.add_argument("-r", "--recursive", action="store_true",
                   help="search folders recursively")
    p.add_argument("--dry-run", action="store_true",
                   help="list what would be converted, write nothing")
    p.add_argument("--overwrite", action="store_true",
                   help="rewrite existing *_nf2_* outputs")
    args = p.parse_args(argv)

    files = find_files(args.paths, args.recursive)
    if not files:
        print("no azimuth files found (patterns: " + ", ".join(PATTERNS) + ")")
        return 1
    n_err = 0
    for f in files:
        try:
            status = fix_azi_file(f, overwrite=args.overwrite,
                                  dry_run=args.dry_run)
        except Exception as e:                      # keep going, report
            status, n_err = f"ERROR: {e}", n_err + 1
        note = ("  [old *_azi_ export: image-frame (LOS) quantities, not "
                "local frame]" if "_azi_" in os.path.basename(f)
                and "_BHazi_" not in os.path.basename(f) else "")
        print(f"{status:12s} {f}{note}")
    print(f"\n{len(files)} file(s), {n_err} error(s)")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
