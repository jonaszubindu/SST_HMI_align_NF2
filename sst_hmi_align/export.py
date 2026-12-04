"""
export.py
=========
FITS export for the NF2 extrapolation:

* ``export_disambiguated_frame``   reproject Bln / Bho / azi (+ mask) of
                                   one SST frame at one ltau height to
                                   the HMI CEA grid and save FITS files
* ``apply_mask_to_map``            NaN-out the SST FOV in an HMI map
* ``save_mapsequence_as_single_fits``  MapSequence -> single 3D FITS
                                   cube with a TIMES table extension
"""

import os

import numpy as np
from astropy.io import fits
from astropy.time import Time
from sunpy.map import Map

from .reprojection import reproject_map_to_cea
from .sst_wcs import build_sst_map
from .hmi import closest_time_index


def export_disambiguated_frame(model, hmi_cea_maps, hmi_cea_times,
                               frame: int, height_index: int,
                               scale_factor: float, out_dir: str,
                               template_map=None,
                               obstime=None, ref_coord=None,
                               scale=None, crpix=None,
                               tag: str = "obs",
                               oversample: float = 2.0,
                               quantities=("BHln", "BHho", "BHazi"),
                               save: bool = True):
    """
    Reproject the disambiguated field components of one SST frame at
    one depth index onto the HMI CEA grid, plus the coverage mask.

    Parameters
    ----------
    model : disambiguated sparsetools model (attributes BHln, BHho, BHazi
        or whatever is listed in ``quantities``; shape nt,ny,nx,ndep)
    hmi_cea_maps / hmi_cea_times : CEA reference maps + parsed times
    frame : SST time index
    height_index : depth (ltau) index to export
    template_map : PREFERRED — the continuum SST Map of this frame
        (from sst_wcs.build_sst_maps). Its WCS/meta is reused verbatim,
        so the exported quantities land on *exactly* the same geometry
        as the coverage masks built from the same maps. Without it the
        header is rebuilt from ``obstime / ref_coord / scale / crpix``,
        which risks a differential-rotation offset between mask and
        data if the two paths use different reference times.
    obstime, ref_coord, scale, crpix : legacy header inputs, only used
        when ``template_map`` is None (see sst_wcs.reference_coord)
    tag : output filename prefix, e.g. "obs_0828"

    Returns
    -------
    dict {quantity: reprojected Map, "mask": mask Map}
    """
    if template_map is not None:
        obstime = template_map.date.isot
    elif obstime is None:
        raise ValueError("Provide either template_map or "
                         "obstime/ref_coord/scale/crpix.")

    kk = closest_time_index(obstime, hmi_cea_times)
    hmi_cea = hmi_cea_maps[kk]

    def to_cea(data):
        if template_map is not None:
            sst_map = Map(data, template_map.meta.copy())
        else:
            sst_map = build_sst_map(data, obstime, ref_coord, scale, crpix)
        return reproject_map_to_cea(sst_map, hmi_cea, scale_factor,
                                    oversample=oversample)

    out = {}
    for q in quantities:
        data = getattr(model, q)[frame, :, :, height_index]
        if "azi" in q.lower():
            # Angles must not be averaged directly: across the 0/2pi
            # wrap the "exact" (area-weighted) reprojection averages
            # e.g. 0.1 and 6.2 rad into ~pi, a REVERSED vector. Reproject
            # the unit vector (cos, sin) and recombine instead.
            rep_c, mask = to_cea(np.cos(data))
            rep_s, _ = to_cea(np.sin(data))
            rep = Map(np.mod(np.arctan2(rep_s.data, rep_c.data), 2 * np.pi),
                      rep_c.meta)
        else:
            rep, mask = to_cea(data)
        out[q] = rep
        out["mask"] = mask   # identical for all quantities

    if save:
        os.makedirs(out_dir, exist_ok=True)
        suffix = f"timerange{frame}:{frame + 1}_ltau_{height_index}"
        for q in quantities:
            out[q].save(
                os.path.join(
                    out_dir,
                    f"{tag}_{suffix}_{q}_REPROJECTED_TO_HMI_CEA.fits"),
                overwrite=True, output_verify="silentfix")
        out["mask"].save(
            os.path.join(
                out_dir,
                f"mask_hmi_timerange{frame}:{frame + 1}_REPROJECTED.fits"),
            overwrite=True, output_verify="silentfix")

    return out


def apply_mask_to_map(hmi_map, mask, out_path: str | None = None):
    """
    Set the masked (SST-covered) pixels of an HMI map to NaN, so the
    NF2 boundary condition uses the SST data there instead.

    ``mask`` may be a Map or a bool/uint8 array on the same grid.
    """
    mask_arr = mask.data if hasattr(mask, "data") else mask
    hmi_map.data[mask_arr.astype(bool)] = np.nan
    if out_path is not None:
        hmi_map.save(out_path, overwrite=True, output_verify="silentfix")
    return hmi_map


def save_mapsequence_as_single_fits(map_seq, outpath: str,
                                    data_unit: str | None = None):
    """
    Save a SunPy MapSequence (or list of Maps) as one FITS file:
      - Primary HDU: 3D data cube (nt, ny, nx), spatial WCS on axes 1-2
      - Extension HDU 'TIMES': binary table with exact frame timestamps
    """
    maps = list(map_seq.maps if hasattr(map_seq, "maps") else map_seq)
    if len(maps) == 0:
        raise ValueError("Empty map sequence.")

    shapes = {m.data.shape for m in maps}
    if len(shapes) != 1:
        raise ValueError(f"Not all map shapes match: {shapes}")

    cube = np.stack([np.asarray(m.data) for m in maps], axis=0)

    hdr = maps[0].fits_header.copy()
    hdr["NAXIS"] = 3
    hdr["NAXIS1"] = cube.shape[2]
    hdr["NAXIS2"] = cube.shape[1]
    hdr["NAXIS3"] = cube.shape[0]

    # Shift any existing axis>=3 WCS keywords up by one so the spatial
    # WCS stays on axes 1-2 and axis 3 becomes time.
    for key_base in ["CTYPE", "CUNIT", "CRPIX", "CRVAL", "CDELT",
                     "CROTA", "NAXIS"]:
        for i in range(9, 2, -1):
            old, new = f"{key_base}{i}", f"{key_base}{i + 1}"
            if old in hdr:
                hdr[new] = hdr[old]
                del hdr[old]

    times = Time([m.date for m in maps])
    hdr["CTYPE3"] = ("TIME", "Time axis")
    hdr["CUNIT3"] = ("s", "Seconds")
    hdr["CRPIX3"] = (1.0, "Reference pixel on time axis")
    hdr["CRVAL3"] = (0.0, "Offset in seconds at first frame")
    hdr["CDELT3"] = (1.0, "Dummy spacing; exact times in TIMES extension")

    hdr["DATE-BEG"] = (times[0].isot, "First frame time")
    hdr["DATE-END"] = (times[-1].isot, "Last frame time")
    hdr["NTIMES"] = (len(times), "Number of frames in time axis")

    if data_unit is not None:
        hdr["BUNIT"] = data_unit

    for i, t in enumerate(times):
        hdr[f"HIERARCH FRAME{i:04d}_TIME"] = t.isot

    primary_hdu = fits.PrimaryHDU(data=cube, header=hdr)

    cols = fits.ColDefs([
        fits.Column(name="FRAME", format="J",
                    array=np.arange(len(times), dtype=np.int32)),
        fits.Column(name="TIME_ISOT", format="26A",
                    array=np.array(times.isot, dtype="U26")),
        fits.Column(name="TIME_MJD", format="D",
                    array=times.mjd.astype(np.float64)),
    ])
    times_hdu = fits.BinTableHDU.from_columns(cols, name="TIMES")

    fits.HDUList([primary_hdu, times_hdu]).writeto(
        outpath, overwrite=True, output_verify="silentfix")
