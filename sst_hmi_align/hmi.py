"""
hmi.py
======
JSOC/drms download of HMI SHARP data (CCD and CEA series), loading the
FITS files into sunpy Maps, and the time-matching helpers used
throughout the pipeline.

Modelled on utils/hmi_download.py of the claude_proj SST/IRIS/HMI
co-alignment pipeline, extended to multiple segments and both SHARP
series.
"""

import os
from pathlib import Path

import numpy as np
from astropy.io import fits
from astropy.time import Time
from sunpy.map import Map


# ---------------------------------------------------------------------------
# Download
# ---------------------------------------------------------------------------
def download_sharp(email: str,
                   query_time: str,
                   noaa_ar: int,
                   segments: tuple,
                   download_dir: str,
                   series: str = "hmi.sharp_720s") -> list:
    """
    Download HMI SHARP segments from JSOC, skipping files already on disk.

    Parameters
    ----------
    email : registered JSOC e-mail
    query_time : e.g. "2022.05.16_08:28:00_TAI/24m"  (start / duration)
    noaa_ar : NOAA active-region number
    segments : tuple of segment names, e.g. ("continuum", "field", ...)
    series : "hmi.sharp_720s" (CCD frame) or "hmi.sharp_cea_720s"

    Returns
    -------
    list of local file paths (one per record x segment)
    """
    import drms

    seg_str = ",".join(segments)
    qstr = f"{series}[][{query_time}][?(NOAA_AR={noaa_ar})?]{{{seg_str}}}"
    print(f"JSOC query: {qstr}")

    client = drms.Client(email=email)
    # protocol='fits' merges the DB keywords (incl. WCS) into the FITS
    # headers — 'as-is' segment files carry almost no header.
    req = client.export(qstr, method="url", protocol="fits", email=email)

    Path(download_dir).mkdir(parents=True, exist_ok=True)
    filenames = list(req.urls["filename"])
    local = [os.path.join(download_dir, f) for f in filenames]

    if all(os.path.exists(f) for f in local):
        print("Files already downloaded.")
        return local

    downloaded = req.download(download_dir)
    return list(downloaded["download"])


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_segment_maps(files: list, segment: str = "continuum",
                      rotate: bool = True) -> list:
    """
    Build a list of sunpy Maps for a single SHARP segment.

    Selects the files whose name contains ``.<segment>.fits`` (robust
    against download order, unlike indexing every N-th HDU), reads
    HDU 1 and optionally derotates the CCD-frame images (CROTA2 ~ 180
    deg for SDO) with bicubic interpolation.
    """
    seg_files = sorted(f for f in files
                       if f".{segment}.fits" in os.path.basename(f))
    if not seg_files:
        raise FileNotFoundError(
            f"No files matching segment '{segment}' in the download list.")

    maps = []
    for f in seg_files:
        with fits.open(f) as hdul:
            idx = next(i for i, h in enumerate(hdul) if h.data is not None)
            m = Map(hdul[idx].data, hdul[idx].header)
        if rotate:
            m = m.rotate(order=3)
        maps.append(m)
    return maps


def load_cea_maps(download_dir: str, segment: str,
                  pattern: str = "hmi.sharp_cea_720s.*_TAI") -> list:
    """
    Load all downloaded SHARP CEA maps of one segment, sorted by time.
    CEA maps are already in the heliographic frame — no rotation needed.
    """
    import glob
    files = sorted(glob.glob(
        os.path.join(download_dir, f"{pattern}.{segment}.fits")))
    if not files:
        raise FileNotFoundError(
            f"No CEA '{segment}' files found in {download_dir}")
    return [Map(f) for f in files]


# ---------------------------------------------------------------------------
# Time handling
# ---------------------------------------------------------------------------
def map_obs_times(maps: list) -> list:
    """Raw T_OBS strings ('2022.05.16_08:24:42_TAI') of a list of Maps."""
    return [m.meta["t_obs"] for m in maps]


def parse_tai_times(t_strs: list) -> Time:
    """
    Parse JSOC-style time strings 'YYYY.MM.DD_HH:MM:SS[.sss]_TAI' into a
    single astropy Time array (kept on the TAI scale).
    """
    isos, scale = [], "tai"
    for t_str in t_strs:
        date, rest = t_str.split("_", 1)
        time_part, scale = rest.rsplit("_", 1)
        isos.append(f"{date.replace('.', '-')} {time_part}")
    return Time(np.array(isos), scale=scale.lower())


def closest_time_index(target, times: Time) -> int:
    """Index of the entry in ``times`` closest to ``target``."""
    target = Time(target) if not isinstance(target, Time) else target
    return int(np.argmin(np.abs(target - times)))


def closest_hmi_time(obstime, hmi_times: Time):
    """
    (isot string, index) of the HMI frame closest to ``obstime``.
    ``hmi_times`` must already be parsed with ``parse_tai_times`` —
    parse once outside any loop, not per call (the original notebook
    re-parsed and *accumulated* the list on every call).
    """
    kk = closest_time_index(obstime, hmi_times)
    return hmi_times[kk].isot, kk
