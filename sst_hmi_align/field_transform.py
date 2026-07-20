"""
field_transform.py
==================
Magnetic-field azimuth disambiguation and transformation of the field
vector to the local reference frame (LRF), following
G. Allen Gary & M. J. Hagyard (1989), eq. 1.

Pipeline (was cell 2 of the original notebook):

1. ``compute_field_geometry``    Bln/Bho -> B_strength, inclination
2. ``disambiguate_azimuth``      potential-field extrapolation of the
                                 photospheric Bln, then acute-angle fix
                                 of the observed azimuth
3. ``to_local_reference_frame``  build the B vector, rotate it to the
                                 LRF, convert back to spherical and to
                                 Bhln / Bhho

All the heavy lifting (``potential_extrapolation``, ``get_acute_angle``,
``prep_transformation_grid_matrices``, ``transform_to_LRF``,
``to_sphr``) comes from ``utils_fun_disambig`` on the server.
"""

from copy import deepcopy

import numpy as np


def compute_field_geometry(model):
    """
    Attach ``B_strength`` [G] and ``inc`` [deg] to a sparsetools model,
    derived from its line-of-sight (Bln) and horizontal (Bho) components.
    """
    model.inc = np.rad2deg(np.arctan2(model.Bho, model.Bln))
    model.B_strength = np.sqrt(model.Bln**2 + model.Bho**2)
    return model


def disambiguate_azimuth(model, pixel_scale: float,
                         phot_height_index: int = 56,
                         extrap_height_index: int = 0,
                         azimuth_offset: float = 0.0) -> np.ndarray:
    """
    Resolve the 180-degree azimuth ambiguity with a potential-field
    extrapolation of the photospheric longitudinal field.

    Parameters
    ----------
    model : sparsetools.model with Bln and azi attributes
    pixel_scale : arcsec/pixel of the SST maps (isotropic)
    phot_height_index : depth index taken as the photosphere for the
        extrapolation seed (original notebook: 56)
    extrap_height_index : height slice of the extrapolation to compare
        against (original notebook: 0)
    azimuth_offset : constant offset added to the observed azimuth
        before the acute-angle comparison

    Returns
    -------
    new_azimuth : ndarray, same shape as ``model.azi``
    """
    from utils_fun_disambig import potential_extrapolation, get_acute_angle

    Bz = model.Bln[..., phot_height_index]
    Bp = potential_extrapolation(Bz, zz=[0.0],
                                 pixel=[pixel_scale, pixel_scale])

    # sign flip on Bx makes the azimuth increase counter-clockwise
    Bx = -Bp[:, :, :, extrap_height_index, 0]
    By = Bp[:, :, :, extrap_height_index, 1]
    potential_azimuth = np.arctan2(Bx, By) * 180.0 / np.pi

    observed = model.azi + azimuth_offset
    tiled = np.tile(np.expand_dims(potential_azimuth, axis=-1),
                    (1, 1, 1, model.ndep))
    return get_acute_angle(observed, tiled)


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
                             azimuth: np.ndarray | None = None):
    """
    Full disambiguation + LRF transform.

    Parameters
    ----------
    model : sparsetools.model (modified in place with B_strength / inc)
    cfg : AlignConfig — provides B/L/P angles, pixel scale and the
        photospheric height index
    azimuth : optionally pass a precomputed disambiguated azimuth to
        skip the potential-field step

    Returns
    -------
    disambig : deepcopy of ``model`` with Bhstr, Bhinc, Bhazi,
        Bhln, Bhho attached (LRF quantities)
    Bvect, Bhvect : the field vector before / after rotation, useful
        for quiver diagnostics
    """
    from utils_fun_disambig import (prep_transformation_grid_matrices,
                                    transform_to_LRF, to_sphr)

    model = compute_field_geometry(model)

    if azimuth is None:
        azimuth = disambiguate_azimuth(
            model,
            pixel_scale=cfg.resol_crisp,
            phot_height_index=cfg.phot_height_index,
            azimuth_offset=cfg.azimuth_offset_deg,
        )

    Bvect, Binc = build_b_vector(model.B_strength, model.inc, azimuth)
    model.inc = Binc

    B = np.deg2rad(cfg.b_angle_deg)
    L = np.deg2rad(cfg.l_angle_deg)
    P = np.deg2rad(cfg.p_angle_deg)
    B0 = np.deg2rad(0.0)
    L0 = np.deg2rad(0.0)
    # Bc / Lc: coordinates of the map centre; the original notebook
    # used Bc = B and Lc = L.
    R_eq1, R_eq2 = prep_transformation_grid_matrices(B, B0, B, L, L0, L, P)

    Bhvect = transform_to_LRF(Bvect, R_eq1)
    Bhstr, Bhinc, Bhazi = to_sphr(Bhvect)

    disambig = deepcopy(model)
    disambig.Bhstr = Bhstr
    disambig.Bhinc = Bhinc
    disambig.Bhazi = Bhazi
    disambig.Bhln = Bhstr * np.cos(np.deg2rad(Bhinc))
    disambig.Bhho = Bhstr * np.sin(np.deg2rad(Bhinc))

    return disambig, Bvect, Bhvect
