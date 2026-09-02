"""
aia.py
======
AIA alignment support.

Design: SST is aligned to **HMI** (continuum — same photosphere, same
spacecraft as AIA), and AIA overlays then follow **through the WCS**:
HMI and AIA share the SDO master pointing solution, so an SST map with
an HMI-anchored helioprojective WCS overlays any AIA channel via
``autoalign`` / ``reproject`` with no separate alignment step. That is
the "through the HMI coordinate objects" path, and it is unambiguous
to within the HMI↔AIA co-registration (typically ≲ 0.5 AIA px ≈ 0.3").

Because that residual is instrument-level, this module also provides
the measurement (``hmi_aia_registration``) so the claim can be checked
per dataset, and an optional *separate* refinement step
(``refine_vs_aia`` + ``shift_map``) for when sub-AIA-pixel registration
against a specific channel matters (e.g. ribbon astrometry in 1600).
"""

import glob
import os

import numpy as np
from astropy.time import Time
from sunpy.map import Map


# ---------------------------------------------------------------------------
# Loading JSOC AIA cutouts (aia.lev1_*.<isot>Z.<wave>.image.fits)
# ---------------------------------------------------------------------------
def list_aia_files(aia_dir: str, channel: str) -> tuple:
    """
    (files, times) for one channel directory, times parsed from the
    filenames. ``channel`` like "1600", "1700", "0304", "0171".
    """
    files = sorted(glob.glob(os.path.join(aia_dir, channel, "*.fits")))
    if not files:
        raise FileNotFoundError(f"no AIA files for channel {channel} "
                                f"in {aia_dir}")
    toks = [os.path.basename(f).split(".")[2].rstrip("Z") for f in files]
    # '2026-06-03T085947' -> '2026-06-03T08:59:47'
    times = Time([f"{t[:11]}{t[11:13]}:{t[13:15]}:{t[15:17]}"
                  for t in toks])
    return files, times


def nearest_aia_map(aia_dir: str, channel: str, t,
                    derotate: bool = True) -> Map:
    """AIA map of ``channel`` closest in time to ``t``."""
    files, times = list_aia_files(aia_dir, channel)
    k = int(np.argmin(np.abs(Time(t) - times)))
    m = Map(files[k])
    if derotate and abs(m.meta.get("crota2", 0.0)) > 0.1:
        m = m.rotate(order=3)
    return m


# ---------------------------------------------------------------------------
# Registration checks / optional refinement
# ---------------------------------------------------------------------------
def hmi_aia_registration(hmi_map, aia_map, window: int = 6):
    """
    Measure the HMI↔AIA co-registration by reprojecting the AIA map
    onto the HMI grid and cross-correlating (absolute values — spots /
    plage anchor both). Small (≲ 0.5 HMI px), this validates the
    WCS-only AIA overlay path for the dataset.

    Returns ((dy, dx) [HMI px], score).
    """
    from .auto_align import residual_shift

    rep = aia_map.reproject_to(hmi_map.wcs, algorithm="interpolation")
    return residual_shift(np.abs(rep.data), np.abs(hmi_map.data),
                          window=window)


def refine_vs_aia(sst_map, aia_map, window: int = 8):
    """
    Optional separate alignment step: residual shift of an (already
    HMI-aligned) SST map against one AIA channel, measured on the AIA
    grid. Returns ((dy, dx) [AIA px], (dx_arcsec, dy_arcsec), score).
    Apply with ``shift_map`` ONLY when registration against this
    specific channel matters more than the HMI anchor — chromospheric
    structure differs from UV/EUV emission, so treat low scores as
    "do not apply".
    """
    from .auto_align import residual_shift

    rep = sst_map.reproject_to(aia_map.wcs, algorithm="interpolation")
    (dy, dx), score = residual_shift(rep.data, aia_map.data,
                                     window=window)
    cd1 = abs(aia_map.meta.get("cdelt1", 0.6))
    cd2 = abs(aia_map.meta.get("cdelt2", 0.6))
    return (dy, dx), (dx * cd1, dy * cd2), score


def shift_map(smap, dx_arcsec: float, dy_arcsec: float):
    """
    Return a copy of ``smap`` with its CRVALs shifted by the given
    world offset [arcsec] (claude_proj-style pointing correction).
    """
    import astropy.units as u

    new = Map(smap.data, smap.meta.copy())
    u1 = u.Unit(new.meta.get("cunit1", "arcsec"))
    u2 = u.Unit(new.meta.get("cunit2", "arcsec"))
    new.meta["crval1"] += (dx_arcsec * u.arcsec).to_value(u1)
    new.meta["crval2"] += (dy_arcsec * u.arcsec).to_value(u2)
    return new
