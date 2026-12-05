"""
field_transform.py
==================
Magnetic-field azimuth disambiguation and transformation of the field
vector to the local reference frame (LRF), following
G. Allen Gary & M. J. Hagyard (1989), eq. 1.

Pipeline (was cell 2 of the original notebook):

1. ``compute_field_geometry``    Bln/Bho -> B_strength, inclination
2. 180-degree disambiguation, three options (``method=``):

   * ``"legacy"``     exactly the original notebook / vetted exports.
     NOTE: compares the STiC azimuth (radians) with a potential-field
     reference in DEGREES against a pi/2 threshold, so it flips ~99 %
     of pixels — i.e. it is effectively "raw STiC azimuth + 180 deg
     everywhere", not a potential-field disambiguation. Kept so old
     products can be reproduced bit for bit.
   * ``"potential"``  the potential-field method with consistent units
     (radians) and a wrapped angle difference — what "legacy" was
     meant to do.
   * ``"hmi"``        disambiguate against the HMI SHARP CEA vector field
     (Bp, Bt, Br), mapped into the SST image frame pixel by pixel. For
     the 2022-05-16 data this matched HMI best (73 % within 30 deg,
     0 % reversed; legacy 70 % / 2 %, potential 57 % / 11 %).

3. ``to_local_reference_frame``  build the B vector, rotate it to the
                                 LRF, convert back to spherical and to
                                 BHln / BHho

Azimuth conventions (all radians):
* STiC ``azi`` and ``BHazi``: B_x = -B_h sin(azi), B_y = B_h cos(azi)
  (x = west, y = north; counter-clockwise from north).
* NF2 ``los_trv_azi`` FITS input: NF2 loads ``pi - azi`` and uses
  B_x = B_h sin(.), B_y = B_h cos(.), i.e. it expects ``BHazi + pi``.
  Feeding BHazi directly reverses every SST horizontal vector relative
  to SHARP. ``to_local_reference_frame`` therefore also attaches
  ``BHazi_nf2 = (BHazi + pi) mod 2 pi`` — export THAT for NF2.

All the heavy lifting (``potential_extrapolation``, ``get_acute_angle``,
``prep_transformation_grid_matrices``, ``transform_to_LRF``,
``to_sphr``) comes from ``utils_fun_disambig`` on the server.
"""

from copy import deepcopy

import numpy as np

METHODS = ("legacy", "potential", "hmi")


def compute_field_geometry(model):
    """
    Attach ``B_strength`` [G] and ``inc`` [deg] to a sparsetools model,
    derived from its line-of-sight (Bln) and horizontal (Bho) components.
    """
    model.inc = np.rad2deg(np.arctan2(model.Bho, model.Bln))
    model.B_strength = np.sqrt(model.Bln**2 + model.Bho**2)
    return model


def _pick_closest(observed, reference):
    """Per pixel, ``observed`` or ``observed + pi``, whichever is closer
    to ``reference`` (radians, wrapped difference)."""
    diff = np.angle(np.exp(1j * (observed - reference)))
    return np.where(np.abs(diff) > np.pi / 2, observed + np.pi, observed)


def disambiguate_azimuth(model, pixel_scale: float,
                         phot_height_index: int = 56,
                         extrap_height_index: int = 0,
                         azimuth_offset: float = 0.0,
                         method: str = "legacy") -> np.ndarray:
    """
    Resolve the 180-degree azimuth ambiguity with a potential-field
    extrapolation of the photospheric longitudinal field.

    Parameters
    ----------
    model : sparsetools.model with Bln and azi (radians) attributes
    pixel_scale : arcsec/pixel of the SST maps (isotropic)
    phot_height_index : depth index taken as the photosphere for the
        extrapolation seed (original notebook: 56)
    extrap_height_index : height slice of the extrapolation to compare
        against (original notebook: 0)
    azimuth_offset : constant offset [radians] added to the observed
        azimuth before the comparison
    method : "legacy" (original notebook, see module docstring — flips
        ~99 % of pixels) or "potential" (consistent units)

    Returns
    -------
    new_azimuth : ndarray [radians], same shape as ``model.azi``
    """
    from utils_fun_disambig import potential_extrapolation, get_acute_angle

    if method not in ("legacy", "potential"):
        raise ValueError(f"method must be 'legacy' or 'potential' here, "
                         f"got {method!r} (use disambiguate_azimuth_hmi "
                         f"for 'hmi')")

    Bz = model.Bln[..., phot_height_index]
    Bp = potential_extrapolation(Bz, zz=[0.0],
                                 pixel=[pixel_scale, pixel_scale])

    # sign flip on Bx makes the azimuth increase counter-clockwise
    Bx = -Bp[:, :, :, extrap_height_index, 0]
    By = Bp[:, :, :, extrap_height_index, 1]
    potential_rad = np.arctan2(Bx, By)

    observed = model.azi + azimuth_offset

    if method == "legacy":
        # bit-for-bit the original notebook: reference in degrees,
        # threshold (inside get_acute_angle) pi/2, no wrap-around
        tiled = np.tile(np.expand_dims(potential_rad * 180.0 / np.pi,
                                       axis=-1), (1, 1, 1, model.ndep))
        return get_acute_angle(observed, tiled)

    tiled = np.tile(np.expand_dims(potential_rad, axis=-1),
                    (1, 1, 1, model.ndep))
    return _pick_closest(observed, tiled)


def lrf_matrix(cfg) -> np.ndarray:
    """Gary & Hagyard (1989) eq. 1 rotation matrix image -> LRF, from
    the cfg geometry (B, L, P), with B0 = 0 as in the original notebook.

    ``utils_fun_disambig.prep_transformation_grid_matrices`` reproduces
    an independent sunpy-based transform exactly for B0 = 0, but is NOT
    orthogonal for B0 != 0 (max |R R^T - I| = 0.045 at B0 = -2.53 deg),
    i.e. its B0 terms contain a transcription error. Non-zero B0 is
    therefore refused. Using B0 = 0 with the region's latitude relative
    to disk centre costs < 1.5 deg for 2022-05-16 (tilt 0.21 deg, azimuth
    spin -1.34 deg vs the exact geometry)."""
    from utils_fun_disambig import prep_transformation_grid_matrices

    if getattr(cfg, "b0_angle_deg", 0.0) != 0.0:
        raise ValueError("prep_transformation_grid_matrices is not a valid "
                         "rotation for B0 != 0; keep b0_angle_deg = 0")
    if cfg.p_angle_deg != 0.0:
        # also not orthogonal for P != 0 with B0 = 0
        # (max |R R^T - I| = 0.029 at P = 1 deg, 0.086 at P = 3 deg)
        raise ValueError("prep_transformation_grid_matrices is not a valid "
                         "rotation for P != 0; the SST maps are north-up "
                         "helioprojective, so P = 0 is the correct value")
    B = np.deg2rad(cfg.b_angle_deg)
    L = np.deg2rad(cfg.l_angle_deg)
    P = np.deg2rad(cfg.p_angle_deg)
    B0 = 0.0
    L0 = np.deg2rad(0.0)
    # Bc / Lc (map centre) = B / L, as in the original notebook
    R_eq1, _ = prep_transformation_grid_matrices(B, B0, B, L, L0, L, P)
    return R_eq1


def hmi_reference_azimuth(sst_map, hmi_bp, hmi_bt, hmi_br, R):
    """
    HMI vector field mapped onto the pixels of one SST map, expressed
    as an azimuth in the SST *image* frame (same convention as STiC's
    ``azi``), ready to disambiguate against.

    Pixel mapping is done explicitly (SST pixel -> world -> HMI CEA
    pixel, bilinear sampling). Note: ``Map.reproject_to`` from the CEA
    grid onto the helioprojective SST grid silently returns all-NaN, so
    it is deliberately not used here.

    Returns (reference azimuth [radians], HMI horizontal field [G]),
    both (ny, nx), NaN outside the HMI map.
    """
    import astropy.units as u
    from scipy.ndimage import map_coordinates

    ny, nx = sst_map.data.shape
    yy, xx = np.mgrid[0:ny, 0:nx]
    world = sst_map.pixel_to_world(xx * u.pix, yy * u.pix)
    cx, cy = hmi_br.wcs.world_to_pixel(
        world.transform_to(hmi_br.coordinate_frame))

    def sample(a):
        return map_coordinates(np.asarray(a, float), [cy, cx], order=1,
                               mode="constant", cval=np.nan)

    # HMI CEA local frame: Bp = west, -Bt = north, Br = up
    local = np.stack([sample(hmi_bp.data), -sample(hmi_bt.data),
                      sample(hmi_br.data)])
    img = np.einsum("ji,jab->iab", R, local)            # R^T: LRF -> image
    ref = np.arctan2(-img[0], img[1])                    # build_b_vector conv.
    return ref, np.hypot(local[0], local[1])


def disambiguate_azimuth_hmi(model, sst_maps, hmi_cea, hmi_times, R,
                             azimuth_offset: float = 0.0,
                             min_hmi_bh: float = 100.0,
                             fallback=None) -> np.ndarray:
    """
    Option 3: resolve the 180-degree ambiguity against HMI.

    For every frame k the HMI CEA vector field nearest in time to
    ``sst_maps[k]`` is mapped into the SST image frame
    (``hmi_reference_azimuth``) and each pixel takes ``azi`` or
    ``azi + pi``, whichever is closer. The same choice is applied at all
    depths (HMI is photospheric; the ambiguity axis comes from the
    inversion at each depth).

    Parameters
    ----------
    model : sparsetools.model with ``azi`` (nt, ny, nx, ndep), radians
    sst_maps : list of the SST Maps per frame (geometry only; e.g. the
        continuum maps from ``sst_wcs.build_sst_maps(_per_step)``)
    hmi_cea : (bp_maps, bt_maps, br_maps) — lists of HMI SHARP CEA Maps,
        one per HMI time step
    hmi_times : astropy Time array of the HMI steps
    R : LRF matrix (``lrf_matrix(cfg)``), the same one used afterwards
    min_hmi_bh : below this HMI horizontal field [G] the reference is
        noise-dominated; those pixels take ``fallback`` instead
    fallback : azimuth array like ``model.azi`` used where HMI is weak
        or missing (default: the legacy choice, i.e. azi + pi)

    Returns
    -------
    new_azimuth : ndarray [radians], same shape as ``model.azi``
    """
    from .hmi import closest_time_index

    bp_maps, bt_maps, br_maps = hmi_cea
    observed = model.azi + azimuth_offset
    if fallback is None:
        fallback = observed + np.pi
    out = np.empty_like(observed)

    for k in range(observed.shape[0]):
        j = closest_time_index(sst_maps[k].date, hmi_times)
        ref, bh = hmi_reference_azimuth(sst_maps[k], bp_maps[j],
                                        bt_maps[j], br_maps[j], R)
        use = np.isfinite(ref) & (bh >= min_hmi_bh)
        picked = _pick_closest(observed[k], np.where(use, ref, 0.0)[..., None])
        out[k] = np.where(use[..., None], picked, fallback[k])
    return out


def build_b_vector(Bstr, Binc, Bazi):
    """
    Cartesian field vector from strength / inclination / azimuth.

    NOTE: reproduces the original notebook exactly — ``Bazi`` enters
    sin/cos *without* a deg2rad conversion, while ``Binc`` is converted.
    Double-check the units of the azimuth produced by
    ``get_acute_angle`` before changing this.

    Returns (Bvect, Binc_clamped); inclination is nudged away from
    exactly 0 / 180 deg to avoid singular trigonometry downstream.
    """
    Binc = Binc.copy()
    Binc[Binc == 180.0] = 180.0 / 1.0001
    Binc[Binc == 0.0] = 0.0001

    inc_rad = np.deg2rad(Binc)
    Bvect = np.array([
        Bstr * np.sin(inc_rad) * np.sin(-Bazi),
        Bstr * np.sin(inc_rad) * np.cos(Bazi),
        Bstr * np.cos(inc_rad),
    ])
    return Bvect, Binc


def to_local_reference_frame(model, cfg,
                             azimuth: np.ndarray | None = None,
                             method: str = "legacy",
                             sst_maps=None, hmi_cea=None, hmi_times=None,
                             min_hmi_bh: float = 100.0):
    """
    Full disambiguation + LRF transform.

    Parameters
    ----------
    model : sparsetools.model (modified in place with B_strength / inc)
    cfg : AlignConfig — provides B/L/P angles, pixel scale and the
        photospheric height index
    azimuth : optionally pass a precomputed disambiguated azimuth to
        skip the disambiguation step (``method`` is then ignored)
    method : "legacy" | "potential" | "hmi" — see module docstring.
        "legacy" reproduces the original notebook and existing exports.
    sst_maps, hmi_cea, hmi_times : required for method="hmi" — the SST
        Maps per frame (geometry), (bp_maps, bt_maps, br_maps) HMI SHARP
        CEA Maps and their times. See ``disambiguate_azimuth_hmi``.
    min_hmi_bh : method="hmi" only — HMI horizontal field [G] below
        which a pixel keeps the legacy choice

    Returns
    -------
    disambig : deepcopy of ``model`` with BHstr, BHinc, BHazi, BHln,
        BHho (LRF quantities), ``BHazi_nf2`` (azimuth in NF2's
        los_trv_azi input convention — export this one for NF2) and
        ``azi_disambiguated`` (image-frame azimuth actually used)
    Bvect, Bhvect : the field vector before / after rotation, useful
        for quiver diagnostics
    """
    from utils_fun_disambig import transform_to_LRF, to_sphr

    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}, got {method!r}")

    model = compute_field_geometry(model)
    R_eq1 = lrf_matrix(cfg)
    offset = np.deg2rad(cfg.azimuth_offset_deg)

    if azimuth is None:
        kw = dict(pixel_scale=cfg.resol_crisp,
                  phot_height_index=cfg.phot_height_index,
                  azimuth_offset=offset)
        if method == "hmi":
            if sst_maps is None or hmi_cea is None or hmi_times is None:
                raise ValueError("method='hmi' needs sst_maps, hmi_cea "
                                 "(bp, bt, br map lists) and hmi_times")
            fallback = disambiguate_azimuth(model, method="legacy", **kw)
            azimuth = disambiguate_azimuth_hmi(
                model, sst_maps, hmi_cea, hmi_times, R_eq1,
                azimuth_offset=offset, min_hmi_bh=min_hmi_bh,
                fallback=fallback)
        else:
            azimuth = disambiguate_azimuth(model, method=method, **kw)

    Bvect, Binc = build_b_vector(model.B_strength, model.inc, azimuth)
    model.inc = Binc

    Bhvect = transform_to_LRF(Bvect, R_eq1)
    Bhstr, Bhinc, Bhazi = to_sphr(Bhvect)

    disambig = deepcopy(model)
    disambig.BHstr = Bhstr
    disambig.BHinc = Bhinc
    disambig.BHazi = Bhazi
    disambig.BHazi_nf2 = np.mod(Bhazi + np.pi, 2 * np.pi)
    disambig.BHln = Bhstr * np.cos(np.deg2rad(Bhinc))
    disambig.BHho = Bhstr * np.sin(np.deg2rad(Bhinc))
    disambig.azi_disambiguated = azimuth
    disambig.disambiguation_method = method

    return disambig, Bvect, Bhvect
