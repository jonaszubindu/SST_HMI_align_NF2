#!/usr/bin/env python
"""
check_nf2_geometry.py
=====================
Load the boundary datasets of NF2 configs with the INSTALLED NF2's own
dataset classes and check where NF2 puts the SST data relative to SHARP,
against the FITS WCS. Run from the NF2 run directory (config paths are
relative to it).

Per config it reports
* whether the installed NF2 centres each dataset (v0.4.3 ``_center_coords``);
  without it the SST sits ~0.46 HMI px off in x and y
* the SST-vs-SHARP offset in HMI pixels (NF2 coordinates vs WCS truth)
* each SST layer's height (z, z_min, z_max) in TRUE Mm, i.e. converted
  with the WCS pixel size instead of the configured Mm_per_pixel
* the same offset for the validation copies of the SST layers (these use a
  slice window + coordinate_center; diagnostics only, not the fit)
* for a masked SHARP: how well the SST footprint fills the hole
  (hole pixels with <50% SST coverage are unconstrained at z = 0;
  valid SHARP pixels with >=50% coverage are constrained twice)

Series configs: only the first frame of each dataset is checked.
Memory: each SST layer is a 5960 x 12386 grid, so allow ~8 GB, e.g.
    srun --mem=16G --time=00:30:00 python check_nf2_geometry.py nf2_c1/c1_3slice_f00.yaml

Needs the NF2 environment (numpy, astropy, nf2).
"""

import argparse
import copy
import sys
import tempfile
import warnings

import numpy as np
import yaml
from astropy.io import fits
from astropy.wcs import WCS

warnings.simplefilter("ignore")
R_SUN_MM = 696.0


def nf2_classes():
    import nf2
    import nf2.loader.base as base
    from nf2.loader.base import MapDataset
    from nf2.loader.cartesian_datasets import FITSDataset, LosTrvAziFITSDataset

    parent = MapDataset.__mro__[1]                 # TensorsDataset

    def keep(self, tensors, *args, **kwargs):      # keep tensors in memory, no .npy files
        self.tensors = tensors
    parent.__init__ = keep
    version = getattr(nf2, "__version__", "?")
    return FITSDataset, LosTrvAziFITSDataset, hasattr(base, "_center_coords"), version, nf2.__file__


def first_files(ds):
    if "fits_path" in ds:
        return ds["fits_path"]
    files = ds.get("files")
    return files[0] if isinstance(files, list) else files


def header_wcs(path):
    with fits.open(path) as h:
        hdr = [x.header for x in h if x.header.get("NAXIS", 0) > 0][0]
    return hdr, WCS(hdr)


def wcs_mm_per_pixel(hdr):
    r = hdr.get("RSUN_REF", R_SUN_MM * 1e6) / 1e6
    return abs(hdr["CDELT2"]) * np.pi / 180 * r


def load(cls, ds, mm_per_ds, tmp):
    kw = {k: v for k, v in copy.deepcopy(ds).items()
          if k not in ("id", "type", "batch_size", "files", "fits_path")}
    kw["fits_path"] = first_files(ds)
    return cls(**kw, Mm_per_ds=mm_per_ds, plot=False, batch_size=1, work_path=tmp)


def check(cfg_path, classes, n_sample):
    FITSDataset, LosDataset = classes
    cfg = yaml.safe_load(open(cfg_path))
    data = cfg["data"]
    mm_per_ds = data.get("Mm_per_ds", 100.0)
    bounds = data["boundaries"]
    ref = next((d for d in bounds if d["type"] == "fits"), None)
    if ref is None:
        print("  no SHARP ('fits') boundary - nothing to compare")
        return 0
    tmp = tempfile.mkdtemp()
    bad = 0

    ref_files = first_files(ref)
    hdr_r, w_r = header_wcs(ref_files["Br"])
    d_ref = load(FITSDataset, ref, mm_per_ds, tmp)
    c_ref = d_ref.tensors["coords"].reshape(*d_ref.cube_shape, 3)
    x0, dx = c_ref[0, 0, 0], c_ref[1, 0, 0] - c_ref[0, 0, 0]
    y0, dy = c_ref[0, 0, 1], c_ref[0, 1, 1] - c_ref[0, 0, 1]
    true_mm = wcs_mm_per_pixel(hdr_r)
    cfg_mm = dx * mm_per_ds
    scale = true_mm / cfg_mm                       # config Mm -> true Mm
    sharp_bz = fits.getdata(ref_files["Br"])
    for d in bounds:                               # masked SHARP (hole) if there is one
        if d["type"] == "fits" and np.isnan(fits.getdata(first_files(d)["Br"])).any():
            sharp_bz = fits.getdata(first_files(d)["Br"])
    print(f"  SHARP {ref['id']}: NF2 pixel {cfg_mm:.4f} Mm, WCS {true_mm:.4f} Mm"
          f" -> config heights x {scale:.3f} = true Mm")
    if abs(scale - 1) > 0.02:
        print(f"     NOTE: Mm_per_pixel differs from the WCS by {100 * (1 / scale - 1):+.0f}%")

    todo = [(d, "") for d in bounds if d["type"] == "los_trv_azi"]
    todo += [(d, " (validation)") for d in data.get("validation", []) if d.get("type") == "los_trv_azi"]
    for ds, role in todo:
        files = first_files(ds)
        hdr_s, w_s = header_wcs(files["B_los"])
        d = load(LosDataset, ds, mm_per_ds, tmp)
        c = d.tensors["coords"].reshape(*d.cube_shape, 3)
        sst = fits.getdata(files["B_los"])
        rows, cols = np.where(np.isfinite(sst))
        r0, r1, c0, c1 = ds.get("slice") or (0, sst.shape[0], 0, sst.shape[1])
        inside = (rows >= r0) & (rows < r1) & (cols >= c0) & (cols < c1)
        n_out = int((~inside).sum())
        rows, cols = rows[inside], cols[inside]
        rng = np.random.default_rng(0)
        s = rng.choice(rows.size, min(n_sample, rows.size), replace=False)
        lon, lat = w_s.pixel_to_world_values(cols[s], rows[s])
        tx, ty = w_r.world_to_pixel_values(lon, lat)
        px = (c[cols[s] - c0, rows[s] - r0, 0] - x0) / dx
        py = (c[cols[s] - c0, rows[s] - r0, 1] - y0) / dy
        ex, ey = px - tx, py - ty
        off = np.hypot(ex.mean(), ey.mean())
        flag = "OK  " if off < 0.05 else "FAIL"
        bad += off >= 0.05
        z = c[cols[0] - c0, rows[0] - r0, 2] * mm_per_ds
        hm = ds.get("height_mapping") or {}
        rng_txt = (f", range {hm['z_min'] * scale:.2f}-{hm['z_max'] * scale:.2f}"
                   if "z_min" in hm else "")
        if n_out:
            print(f"       NOTE {ds['id']}{role}: {n_out} finite SST pixels lie outside its slice window")
        print(f"  {flag} {ds['id']}{role}: offset vs WCS x {ex.mean():+.3f}, y {ey.mean():+.3f} HMI px"
              f" (spread {ex.std():.3f}/{ey.std():.3f}); height z {z * scale:.2f}{rng_txt} true Mm")

        # footprint vs masked-SHARP hole (photospheric layer only)
        if np.isnan(sharp_bz).any() and not hm and not role:
            jx = np.rint((c[cols, rows, 0] - x0) / dx).astype(int)
            jy = np.rint((c[cols, rows, 1] - y0) / dy).astype(int)
            ny, nx = sharp_bz.shape
            ok = (jx >= 0) & (jx < nx) & (jy >= 0) & (jy < ny)
            cover = np.zeros(sharp_bz.shape)
            np.add.at(cover, (jy[ok], jx[ok]), 1.0)
            cover /= (true_mm / wcs_mm_per_pixel(hdr_s)) ** 2
            hole = np.isnan(sharp_bz)
            print(f"       masked-SHARP hole {hole.sum()} px: {np.sum(hole & (cover < 0.5))} with <50% SST "
                  f"coverage; {np.sum(~hole & (cover >= 0.5))} valid SHARP px with >=50% SST coverage")
        del d, c
    return bad


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="+")
    p.add_argument("--n-sample", type=int, default=20000)
    a = p.parse_args(argv)
    FITSDataset, LosDataset, centred, version, path = nf2_classes()
    print(f"NF2 {version} ({path})")
    print("per-dataset centring (_center_coords): "
          + ("yes" if centred else "NO - SST and SHARP pixel 0 both at coordinate 0"))
    bad = 0
    for c in a.configs:
        print(f"\n{c}")
        bad += check(c, (FITSDataset, LosDataset), a.n_sample)
    print(f"\n{'all SST layers aligned with SHARP' if not bad else f'{bad} misaligned layer(s)'}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
