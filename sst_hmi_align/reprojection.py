"""
reprojection.py
===============
WCS reprojections between the SST and HMI grids.

* ``reproject_hmi_to_sst``     HMI (CCD frame) -> SST helioprojective
                               grid, for visual verification
* ``reproject_map_to_cea``     one SST map -> HMI SHARP CEA grid
                               (oversampled target for the data, native
                               resolution for the coverage mask)
* ``reproject_series_to_cea``  full time series with nearest-in-time
                               HMI frame matching
"""

import warnings

import astropy.units as u
import numpy as np
from sunpy.coordinates import propagate_with_solar_surface
from sunpy.map import GenericMap, Map

from .hmi import closest_time_index


def reproject_hmi_to_sst(hmi_maps: list, hmi_times, sst_maps: list,
                         sst_times) -> list:
    """
    Reproject every HMI map onto the WCS of the SST frame closest in
    time, tracking the solar surface (differential rotation).

    Parameters
    ----------
    hmi_maps  : list of (derotated) HMI Maps
    hmi_times : astropy Time array of the HMI frames (parse_tai_times)
    sst_maps  : list of SST Maps (build_sst_maps)
    sst_times : astropy Time array / list of ISOT strings of SST frames

    Returns
    -------
    list of reprojected HMI Maps, one per input HMI map
    """
    from astropy.time import Time
    sst_times = Time(sst_times)

    aligned = []
    for k, m in enumerate(hmi_maps):
        kk = closest_time_index(hmi_times[k], sst_times)
        with propagate_with_solar_surface():
            aligned.append(m.reproject_to(sst_maps[kk].wcs))
    return aligned


def _reproject_keep_date(src_map, target_wcs, algorithm: str):
    """
    ``src_map.reproject_to`` keeping the *source* observation time.

    Newer/older sunpy versions differ: some accept a
    ``preserve_date_obs`` keyword, others forward it to the reproject
    backend which rejects it. Try the keyword first; otherwise
    reproject plainly and restore the date keywords by hand.
    """
    try:
        return src_map.reproject_to(target_wcs, algorithm=algorithm,
                                    preserve_date_obs=True)
    except TypeError:
        rep = src_map.reproject_to(target_wcs, algorithm=algorithm)
        for key in ("date-obs", "date-beg", "date-avg", "date-end"):
            if key in src_map.meta:
                rep.meta[key] = src_map.meta[key]
        return rep


def reproject_map_to_cea(sst_map, hmi_cea_map, scale_factor: float,
                         oversample: float = 2.0,
                         algorithm: str = "exact"):
    """
    Reproject one SST map onto the grid of an HMI SHARP CEA map.

    Two targets are used:
    1. an *oversampled* CEA grid (native / scale_factor * oversample)
       for the SST data itself — the CEA projection stretches the map,
       so the target must oversample to preserve SST resolution;
    2. the *native* CEA grid for a binary coverage mask (1 where SST
       data exists), used later to cut the SST FOV out of the HMI
       magnetograms.

    Returns
    -------
    sst_on_cea : reprojected SST Map (oversampled CEA grid)
    mask_map   : uint8 Map on the native CEA grid
    """
    ny_hmi, nx_hmi = hmi_cea_map.data.shape

    nx_over = int(nx_hmi / scale_factor * oversample)
    ny_over = int(ny_hmi / scale_factor * oversample)

    target_over = hmi_cea_map.resample((nx_over, ny_over) * u.pixel)
    sst_on_cea = _reproject_keep_date(sst_map, target_over.wcs, algorithm)

    target_native = hmi_cea_map.resample((nx_hmi, ny_hmi) * u.pixel)
    mask_rep = _reproject_keep_date(sst_map, target_native.wcs, algorithm)

    mask = (~np.isnan(mask_rep.data)).astype(np.uint8)
    mask_map = Map(mask, hmi_cea_map.meta)

    return sst_on_cea, mask_map


def reproject_series_to_cea(sst_maps, sst_obstimes, hmi_cea_maps,
                            hmi_cea_times, scale_factor: float,
                            oversample: float = 2.0,
                            algorithm: str = "exact",
                            quiet: bool = True):
    """
    Reproject a series of SST maps onto the nearest-in-time HMI CEA map.

    Parameters
    ----------
    sst_maps : list of SST Maps (or a single Map)
    sst_obstimes : list of ISOT strings, one per SST map
    hmi_cea_maps : list / MapSequence of HMI CEA Maps
    hmi_cea_times : astropy Time array of the CEA frames

    Returns
    -------
    sst_on_cea, mask_on_cea : lists of Maps
    """
    # sunpy's Map is a factory, not a class — single maps are GenericMap
    if isinstance(sst_maps, GenericMap) or not hasattr(sst_maps, "__len__"):
        sst_maps = [sst_maps]
        sst_obstimes = [sst_obstimes] if isinstance(sst_obstimes, str) \
            else list(sst_obstimes)

    ctx = warnings.catch_warnings()
    ctx.__enter__()
    if quiet:
        warnings.simplefilter("ignore")

    try:
        sst_on_cea, mask_on_cea = [], []
        for k, sst_m in enumerate(sst_maps):
            kk = closest_time_index(sst_obstimes[k], hmi_cea_times)
            rep, mask = reproject_map_to_cea(
                sst_m, hmi_cea_maps[kk], scale_factor,
                oversample=oversample, algorithm=algorithm)
            sst_on_cea.append(rep)
            mask_on_cea.append(mask)
    finally:
        ctx.__exit__(None, None, None)

    return sst_on_cea, mask_on_cea
