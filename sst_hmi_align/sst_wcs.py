"""
sst_wcs.py
==========
Build helioprojective WCS headers for the SST maps from the manually
determined pixel offset on the HMI reference image.

Workflow (was cells 6-10 of the original notebook):

1. ``fov_corner_coords``  manual (x, y) offset -> world coordinates of
   the SST field-of-view corners on the HMI reference map
2. ``reference_coord``    corners -> reference SkyCoord + pixel scales
3. ``make_sst_header``    per-frame FITS/WCS header, differentially
   rotated to the frame's obstime with propagate_with_solar_surface
4. ``build_sst_maps``     full time series of sunpy Maps
"""

import astropy.units as u
from astropy.coordinates import SkyCoord
from sunpy.coordinates import frames, propagate_with_solar_surface
from sunpy.map import Map, make_fitswcs_header

from .hmi import closest_time_index


def fov_corner_coords(hmi_map, x: float, y: float,
                      nx_ext: int, ny_ext: int, scale_factor: float):
    """
    World coordinates (Tx, Ty) of the SST FOV lower-left and upper-right
    corners on the HMI reference map.

    Parameters
    ----------
    hmi_map : the (derotated) HMI reference Map
    x, y : manual offsets in overlay display coordinates, exactly as in
        the original notebook (e.g. x = -413/scale_factor - 5)
    nx_ext, ny_ext : SST FOV extent in SST pixels along x and y.
        NOTE: the original notebook passed shape[1] (=ny) as the
        x-extent and shape[2] (=nx) as the y-extent; for a square FOV
        this is identical, otherwise double-check the axis order.
    scale_factor : SST pixel size in HMI pixels (cfg.scale_factor)

    Returns
    -------
    (x_ll, y_ll, x_ur, y_ur) : world coordinates as Quantities
    """
    x_ll_pix = -x * scale_factor * u.pix
    y_ll_pix = -y * scale_factor * u.pix
    x_ur_pix = x_ll_pix + nx_ext * scale_factor * u.pix
    y_ur_pix = y_ll_pix + ny_ext * scale_factor * u.pix

    ll = hmi_map.pixel_to_world(x_ll_pix, y_ll_pix)
    ur = hmi_map.pixel_to_world(x_ur_pix, y_ur_pix)
    return ll.Tx, ll.Ty, ur.Tx, ur.Ty


def reference_coord(corners, obstime, nx: int, ny: int,
                    observer: str = "earth"):
    """
    Reference SkyCoord at the FOV centre plus pixel scales and CRPIX.

    Parameters
    ----------
    corners : (x_ll, y_ll, x_ur, y_ur) from ``fov_corner_coords``
    obstime : time attached to the reference coordinate (the original
        notebook used the first HMI frame time for the NF2 export and
        the first CRISP time for the verification reprojection)
    nx, ny : SST image dimensions in pixels

    Returns
    -------
    ref_coord : SkyCoord (Helioprojective)
    scale : Quantity [arcsec/pix, arcsec/pix]
    crpix : [float, float]  (1-based FITS convention, image centre)
    """
    x_ll, y_ll, x_ur, y_ur = corners

    cdelt_x = (x_ur - x_ll) / (nx - 1)
    cdelt_y = (y_ur - y_ll) / (ny - 1)
    scale = u.Quantity([cdelt_x, cdelt_y]) / u.pix

    crpix = [nx / 2 + 0.5, ny / 2 + 0.5]

    ref_coord = SkyCoord(
        (x_ll + x_ur) / 2,
        (y_ll + y_ur) / 2,
        frame=frames.Helioprojective(observer=observer, obstime=obstime),
    )
    return ref_coord, scale, crpix


def make_sst_header(data2d, obstime, ref_coord0, scale, crpix,
                    telescope: str = "SST", instrument: str = "CRISP"):
    """
    FITS/WCS header for one SST frame at ``obstime``.

    The frame-0 reference coordinate is differentially rotated to
    ``obstime`` with ``propagate_with_solar_surface`` so that the SST
    FOV tracks the solar surface through the time series.
    """
    target_frame = frames.Helioprojective(observer="earth", obstime=obstime)
    with propagate_with_solar_surface():
        ref_coord_t = ref_coord0.transform_to(target_frame)

    header = make_fitswcs_header(
        data2d,
        ref_coord_t,
        scale=scale,
        rotation_angle=0 * u.deg,
        telescope=telescope,
        instrument=instrument,
        observatory=f"{telescope} Observatory",
    )
    # make_fitswcs_header usually sets CRPIX to the image centre
    # already, but force it for reproducibility.
    header["CRPIX1"] = crpix[0]
    header["CRPIX2"] = crpix[1]
    return header


def build_sst_map(data2d, obstime, ref_coord0, scale, crpix, **kw):
    """Single SST sunpy Map (2D frame)."""
    return Map(data2d, make_sst_header(data2d, obstime, ref_coord0,
                                       scale, crpix, **kw))


def build_sst_maps_per_step(cube, obstimes, hmi_ccd_maps, hmi_times,
                            align_results, scale_factor, **kw) -> list:
    """
    SST Map time series with ONE WCS per HMI time step, each step
    anchored by its own (auto-)alignment result.

    Why: propagating a single reference coordinate across HMI steps
    with ``propagate_with_solar_surface`` relies on a differential-
    rotation model; measured against real data the model misses the
    region's actual motion by ~0.36 native px per 12-min step. Aligning
    each step independently replaces the model with the measurement, so
    every frame's residual stays at the anchor level (~0.1 px).

    Parameters
    ----------
    cube : (nt, ny, nx) SST data
    obstimes : ISOT strings per frame (actual observation times)
    hmi_ccd_maps : derotated CCD-frame HMI maps, one per time step
    hmi_times : parsed HMI times (astropy Time array)
    align_results : one AutoAlignResult per HMI step
        (auto_align.find_sst_offset + refine_offset_wcs against that
        step's HMI map, using the SST frame closest to it)
    scale_factor : SST pixel size in HMI pixels

    Frames are glued to their nearest HMI step (same convention as
    ``build_sst_maps(snap_to_times=...)``) and share that step's WCS.
    """
    from .hmi import closest_time_index

    ny_s, nx_s = cube.shape[1:3]
    step_geom = []
    for j, res in enumerate(align_results):
        x = -res.x_pix / scale_factor
        y = -res.y_pix / scale_factor
        # nx_ext=ny_s / ny_ext=nx_s reproduces the original notebook call
        corners = fov_corner_coords(hmi_ccd_maps[j], x, y,
                                    ny_s, nx_s, scale_factor)
        rc, scale, crpix = reference_coord(
            corners, obstime=hmi_times[j].isot, nx=nx_s, ny=ny_s)
        step_geom.append((rc, scale, crpix))

    maps = []
    for k in range(cube.shape[0]):
        j = closest_time_index(obstimes[k], hmi_times)
        rc, scale, crpix = step_geom[j]
        maps.append(build_sst_map(cube[k], hmi_times[j].isot,
                                  rc, scale, crpix, **kw))
    return maps


def build_sst_maps(cube, obstimes, ref_coord0, scale, crpix,
                   snap_to_times=None, **kw) -> list:
    """
    SST Map time series from a (nt, ny, nx) cube.

    Parameters
    ----------
    cube : ndarray (nt, ny, nx)
    obstimes : list of ISOT strings, one per frame
    snap_to_times : optional astropy Time array (e.g. parsed HMI times).
        If given, each frame's header time is replaced by the closest
        entry — this reproduces the original notebook, which stamped the
        SST maps with the nearest HMI time so that reproject_to matches
        exactly.

    Returns
    -------
    list of sunpy Maps
    """
    maps = []
    for k in range(cube.shape[0]):
        obstime_k = obstimes[k]
        if snap_to_times is not None:
            kk = closest_time_index(obstime_k, snap_to_times)
            obstime_k = snap_to_times[kk].isot
        maps.append(build_sst_map(cube[k], obstime_k, ref_coord0,
                                  scale, crpix, **kw))
    return maps
