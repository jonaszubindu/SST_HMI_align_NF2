#!/usr/bin/env python
"""
run_alignment.py
================
Fast, fully automatic SST -> HMI alignment with a final Br vs Bln
blink check. The standard path for routine alignments; use the
notebook (Align_SST_to_HMI_modular.ipynb) for manual tuning or more
complex cases.

What it does
------------
1. download / load HMI SHARP data (CCD continuum + CEA continuum, Br)
2. per-HMI-step auto-alignment (masked NCC + closed-loop refinement)
3. build one WCS per HMI step; all SST frames glued to their step
4. verify: continuum residual vs the CEA maps (anchor frames by
   default, every frame with --verify-all)
5. final blink: SST Bln (chosen frame / ltau index) over HMI Br

Usage
-----
    python run_alignment.py                    # align + verify + blink
    python run_alignment.py --frame 3 --height 36
    python run_alignment.py --verify-all       # residual table, all frames
    python run_alignment.py --save             # write gif + summary, no window

Reads only the data slices it needs (lazy netCDF4) — no full profile /
model load, so a run takes ~1 minute.
"""

import argparse
import glob
import os
import sys

import numpy as np

# ---------------------------------------------------------------------------
# Configuration — edit for a new observation (mirrors the notebook cell)
# ---------------------------------------------------------------------------
PROJ = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.expanduser("~/Desktop/stic_tools")   # big .nc files

sys.path.insert(0, PROJ)
from sst_hmi_align import AlignConfig, auto_align as aa, sst_wcs, \
    hmi as hmod, stic_io, viz  # noqa: E402

CFG = AlignConfig(
    stic_path=os.path.join(PROJ, "external") + "/",
    extra_python_paths=(os.path.join(PROJ, "external"),
                        os.path.join(PROJ, "external", "py2")),
    work_dir=DATA + "/",
    model_file=("atmosout_out_obs_0828_image_no_CHROMIS_ALL_FRAMES_"
                "FULL_FOV_MLPReg_FIXED_CALIBRATION_RERUN_STIC_MLPReg_"
                "EXTRAPOLATED.nc"),
    profile_file=("obs_0828_pixel_sel_FULL_FOV_no_CHROMIS_FULL_LEN_"
                  "RECALIBRATED_2.nc"),
    crisp_times_file="crisp_times_array_0828.npz",
    download_dir=os.path.join(PROJ, "downloads") + "/",
    output_dir=os.path.join(PROJ, "output") + "/",
    obs_date="2022-05-16",
    noaa_ar=13010,
    sharp_query_time="2022.05.16_08:28:00_TAI/24m",
    jsoc_email="jonas.zbinden@aiub.unibe.ch",
)

# sparsetools attribute -> variable name in the model netCDF file
MODEL_VARS = {"Bln": "blong", "Bho": "bhor", "azi": "azi"}


# ---------------------------------------------------------------------------
# Lazy data access (no sparsetools, no full-cube loads)
# ---------------------------------------------------------------------------
def load_continuum_cube(cfg):
    """(nt, ny, nx) Stokes-I continuum cube, read lazily."""
    import netCDF4
    with netCDF4.Dataset(os.path.join(cfg.work_dir, cfg.profile_file)) as ds:
        wave_inds = np.where(ds["weights"][:, 0] < 1e12)[0]
        wi = wave_inds[cfg.continuum_wave_index]
        return np.array(ds["profiles"][:, :, :, wi, 0], float)


def load_model_slice(cfg, quantity, frame, height_index):
    """One 2-D slice of a model quantity (e.g. Bln at ltau index 58)."""
    import netCDF4
    var = MODEL_VARS.get(quantity, quantity)
    with netCDF4.Dataset(os.path.join(cfg.work_dir, cfg.model_file)) as ds:
        return np.array(ds[var][frame, :, :, height_index], float)


def get_hmi_maps(cfg):
    """CCD continuum maps (derotated) + CEA continuum and Br maps.
    Uses the download cache; only contacts JSOC when files are missing."""
    ccd_files = sorted(glob.glob(os.path.join(
        cfg.download_dir, "hmi.sharp_720s.*.continuum.fits")))
    if not ccd_files:
        ccd_files = [f for f in hmod.download_sharp(
            cfg.jsoc_email, cfg.sharp_query_time, cfg.noaa_ar,
            ("continuum",), cfg.download_dir, series="hmi.sharp_720s")]

    have_cea = glob.glob(os.path.join(
        cfg.download_dir, "hmi.sharp_cea_720s.*.Br.fits"))
    if not have_cea:
        hmod.download_sharp(cfg.jsoc_email, cfg.sharp_query_time,
                            cfg.noaa_ar, ("continuum", "Br"),
                            cfg.download_dir, series="hmi.sharp_cea_720s")

    ccd_maps = hmod.load_segment_maps(ccd_files, "continuum", rotate=True)
    cea_cont = hmod.load_cea_maps(cfg.download_dir, "continuum")
    cea_br = hmod.load_cea_maps(cfg.download_dir, "Br")
    return ccd_maps, cea_cont, cea_br


# ---------------------------------------------------------------------------
# Pipeline
# ---------------------------------------------------------------------------
def align(cfg, cube, crisp_isot, hmi_maps, hmi_times):
    """Per-HMI-step auto-alignment; returns step results + SST maps."""
    from astropy.time import Time

    step_results = []
    for j, hm in enumerate(hmi_maps):
        nj = hmod.closest_time_index(hmi_times[j], Time(crisp_isot))
        r = aa.find_sst_offset(hm.data, cube[nj], cfg.scale_factor)
        r = aa.refine_offset_wcs(hm, cube[nj], r, cfg.scale_factor,
                                 verbose=False)
        step_results.append(r)
        print(f"  step {j} ({hmi_times[j].isot[:19]}): "
              f"anchor SST frame {nj} | {r.summary()}")

    sst_maps = sst_wcs.build_sst_maps_per_step(
        cube, crisp_isot, hmi_maps, hmi_times, step_results,
        cfg.scale_factor)
    return step_results, sst_maps


def verify(cfg, sst_maps, crisp_isot, cea_cont, hmi_times, all_frames=False):
    """Continuum residual vs the paired CEA map. <=0.15 px is nominal."""
    from astropy.time import Time
    if all_frames:
        frames = range(len(sst_maps))
    else:
        # one frame per HMI step: the anchor (closest in time)
        frames = sorted({hmod.closest_time_index(hmi_times[j],
                                                 Time(crisp_isot))
                         for j in range(len(hmi_times))})
    print("  frame  paired CEA   residual [native px]")
    worst = 0.0
    for k in frames:
        kk = hmod.closest_time_index(crisp_isot[k], hmi_times)
        rep = sst_maps[k].reproject_to(cea_cont[kk].wcs,
                                       algorithm="interpolation")
        sh, sc = aa.residual_shift(rep.data, cea_cont[kk].data)
        worst = max(worst, float(np.hypot(*sh)))
        print(f"   {k:3d}   {hmi_times[kk].isot[11:19]}   "
              f"dx={sh[1]:+.2f}  dy={sh[0]:+.2f}  corr={sc:.3f}")
    status = "OK" if worst <= 0.15 else "CHECK ALIGNMENT"
    print(f"  worst residual: {worst:.2f} px -> {status}")
    return worst


def bln_blink(cfg, sst_maps, crisp_isot, cea_br, hmi_times,
              frame, height_index, save=False):
    """Final check: SST Bln (frame, ltau index) blinked over HMI Br."""
    import astropy.units as u
    from astropy.coordinates import SkyCoord
    from sunpy.map import Map

    kk = hmod.closest_time_index(crisp_isot[frame], hmi_times)
    br = cea_br[kk]

    bln = load_model_slice(cfg, "Bln", frame, height_index)
    bln_map = Map(bln, sst_maps[frame].meta.copy())

    # quantitative residual (expect ~0.5 px physical LOS-vs-radial offset)
    rep = bln_map.reproject_to(br.wcs, algorithm="interpolation")
    sh, sc = aa.residual_shift(rep.data, br.data)
    print(f"  Bln vs Br residual: dx={sh[1]:+.2f}, dy={sh[0]:+.2f} native px"
          f" | corr={sc:.3f}   (~0.5 px LOS-vs-radial offset is physical)")

    # blink window = SST footprint on the Br map + margin
    ny_s, nx_s = bln.shape
    xs, ys = [], []
    for px, py in [(0, 0), (nx_s - 1, 0), (0, ny_s - 1), (nx_s - 1, ny_s - 1)]:
        w = bln_map.pixel_to_world(px * u.pix, py * u.pix)
        p = br.wcs.world_to_pixel(SkyCoord(w))
        xs.append(float(p[0])); ys.append(float(p[1]))
    m = 15
    xlim = (max(0, min(xs) - m), min(br.data.shape[1], max(xs) + m))
    ylim = (max(0, min(ys) - m), min(br.data.shape[0], max(ys) + m))

    ani = viz.blink_overlay(
        br, bln_map, vlim=1000, xlim=xlim, ylim=ylim, n_blinks=60,
        title=f"HMI Br {hmi_times[kk].isot[11:19]}  <->  "
              f"SST Bln frame {frame}, ltau idx {height_index}")

    if save:
        out = os.path.join(cfg.output_dir, "alignment_blink.gif")
        os.makedirs(cfg.output_dir, exist_ok=True)
        ani.save(out, writer="pillow", fps=2, dpi=120,
                 savefig_kwargs={"facecolor": "white"})
        print(f"  saved {out}")
    else:
        import matplotlib.pyplot as plt
        plt.show()
    return ani


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[2])
    p.add_argument("--frame", type=int, default=0,
                   help="SST frame for the Bln blink (default 0)")
    p.add_argument("--height", type=int, default=58,
                   help="ltau/depth index for Bln (default 58 ~ ltau 0.19)")
    p.add_argument("--verify-all", action="store_true",
                   help="residual table for every frame (slower)")
    p.add_argument("--save", action="store_true",
                   help="save the blink as a gif instead of showing it")
    args = p.parse_args()

    if args.save:
        import matplotlib
        matplotlib.use("Agg")

    cfg = CFG
    cfg.setup_paths(chdir=False)

    print("[1/4] HMI data ...")
    hmi_maps, cea_cont, cea_br = get_hmi_maps(cfg)
    hmi_times = hmod.parse_tai_times(hmod.map_obs_times(hmi_maps))
    print(f"  {len(hmi_maps)} HMI steps: "
          f"{[t[11:19] for t in hmi_times.isot]}")

    print("[2/4] SST data ...")
    crisp_isot = stic_io.crisp_isot_times(cfg, stic_io.load_crisp_times(cfg))
    cube = load_continuum_cube(cfg)
    print(f"  {cube.shape[0]} SST frames, {crisp_isot[0][11:19]} .. "
          f"{crisp_isot[-1][11:19]}")

    print("[3/4] Auto-alignment (per HMI step) ...")
    step_results, sst_maps = align(cfg, cube, crisp_isot,
                                   hmi_maps, hmi_times)

    print("[4/4] Verification ...")
    verify(cfg, sst_maps, crisp_isot, cea_cont, hmi_times,
           all_frames=args.verify_all)

    print(f"\nFinal Br vs Bln blink (frame {args.frame}, "
          f"ltau idx {args.height}) ...")
    bln_blink(cfg, sst_maps, crisp_isot, cea_br, hmi_times,
              args.frame, args.height, save=args.save)


if __name__ == "__main__":
    main()
