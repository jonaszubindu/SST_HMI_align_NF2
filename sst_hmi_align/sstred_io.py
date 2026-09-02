"""
sstred_io.py
============
Lazy access to SSTRED/CHROMIS 'corrected' image cubes
(``nb_<line>_<date>_..._corrected_*_im.fits``).

Cube layout (FITS order): (nx, ny, nwav, nstokes, nt) with tabular WCS
(HPLN-TAB/HPLT-TAB + WAVE + TIME in the ``WCS-TAB`` extension). The
data of a 'corrected' cube is derotated by a reduction-chosen angle:
the valid FOV is a rotated rectangle inside NaN padding, and the WCS
tab stores only its nominal axis-aligned bounding box (pointing good
to a few arcsec at best) — hence the rotation-aware auto-alignment.

Everything reads through memmap; a single frame (~40 MB) is the
largest thing ever pulled into memory.
"""

import numpy as np
from astropy.io import fits
from astropy.time import Time


def cube_info(path: str) -> dict:
    """
    Header-level summary of an SSTRED cube.

    Returns dict with: shape (nt, nstokes, nwav, ny, nx), wavelengths
    [nm], per-scan DATE-AVG times (astropy Time), the nominal pointing
    bounding box [arcsec] per scan, and the plate scale derived from
    bbox span / pixel count (valid also for rotated FOVs, since bbox
    and data rotate together).
    """
    with fits.open(path, memmap=True) as hdul:
        h = hdul[0].header
        nt, nstokes = h["NAXIS5"], h["NAXIS4"]
        nwav, ny, nx = h["NAXIS3"], h["NAXIS2"], h["NAXIS1"]

        coords = np.array(hdul["WCS-TAB"].data[0][0])  # (nt,nwav,2,2,4)
        wav = coords[0, :, 0, 0, 2]                    # nm
        hpln = coords[..., 0]
        hplt = coords[..., 1]
        bbox = np.array([[hpln[t].min(), hplt[t].min(),
                          hpln[t].max(), hplt[t].max()]
                         for t in range(nt)])          # per-scan box

        davg = np.array(hdul["VAR-EXT-DATE-AVG"].data[0][0])
        # shape (nt, 1, nwav, 1, 1): first wavelength ~ scan start
        scan_times = Time([str(s) for s in
                           davg.reshape(nt, -1)[:, 0]])

    scale = float((bbox[0, 2] - bbox[0, 0]) / nx)      # arcsec / px
    return {"path": path, "nt": nt, "nstokes": nstokes, "nwav": nwav,
            "ny": ny, "nx": nx, "wavelengths_nm": wav,
            "scan_times": scan_times, "bbox_arcsec": bbox,
            "plate_scale": scale}


def get_frame(path: str, scan: int, wav_index: int,
              stokes: int = 0) -> np.ndarray:
    """One 2-D frame (ny, nx) as float, read lazily."""
    with fits.open(path, memmap=True) as hdul:
        return np.array(hdul[0].data[scan, stokes, wav_index], float)


def wing_wavelength_index(path: str, scan: int = 0) -> int:
    """
    Index of the most photospheric (continuum-like) wavelength of the
    scan: the one with the highest median intensity (line-core frames
    are darker). Robust for both Ca II K 3950 and H-beta 4846 scans.
    """
    with fits.open(path, memmap=True) as hdul:
        nwav = hdul[0].header["NAXIS3"]
        ny = hdul[0].header["NAXIS2"]
        row = ny // 2
        # sample a stripe instead of full frames (fast on 20 GB cubes)
        stripe = np.array(hdul[0].data[scan, 0, :,
                                       row - 100:row + 100, :], float)
    med = np.nanmedian(stripe.reshape(nwav, -1), axis=1)
    return int(np.nanargmax(med))


def core_wavelength_index(path: str, scan: int = 0) -> int:
    """Line-core index: darkest median intensity (chromospheric)."""
    with fits.open(path, memmap=True) as hdul:
        nwav = hdul[0].header["NAXIS3"]
        ny = hdul[0].header["NAXIS2"]
        row = ny // 2
        stripe = np.array(hdul[0].data[scan, 0, :,
                                       row - 100:row + 100, :], float)
    med = np.nanmedian(stripe.reshape(nwav, -1), axis=1)
    return int(np.nanargmin(med))


def internal_scan_shifts(path: str, wav_index: int, anchor_scan: int,
                         window: int = 60, binning: int = 2) -> np.ndarray:
    """
    Per-scan (dy, dx) drift [SST px] of each scan relative to the
    anchor scan, from in-cube cross-correlation of the given
    wavelength. 'Corrected' cubes are seeing-registered but keep slow
    telescope pointing drift (~0.1"/min); this measures it without any
    external reference.

    ``binning`` subsamples the frames before correlating (default 2:
    4x faster, accuracy ~binning/2 SST px ≈ 0.04" — plenty).
    """
    from .auto_align import residual_shift

    info = cube_info(path)
    b = max(1, int(binning))
    anchor = get_frame(path, anchor_scan, wav_index)[::b, ::b]
    shifts = np.zeros((info["nt"], 2))
    for t in range(info["nt"]):
        if t == anchor_scan:
            continue
        sh, sc = residual_shift(
            get_frame(path, t, wav_index)[::b, ::b], anchor,
            window=max(2, window // b), margin=0)
        shifts[t] = sh * b      # frame t content sits at +sh in anchor
    return shifts
