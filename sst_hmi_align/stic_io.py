"""
stic_io.py
==========
Loading of STiC inversion products (sparsetools model / profile) and the
CRISP frame timestamps.

The STiC python tools (``sparsetools``, ``utils_fun_disambig``) live on
the server and are put on sys.path by ``AlignConfig.setup_paths()`` —
they are imported lazily inside the functions so this module can be
imported anywhere.
"""

import os

import numpy as np


def load_model(cfg):
    """Load the STiC atmosphere model (sparsetools.model)."""
    import sparsetools as sp
    return sp.model(os.path.join(cfg.work_dir, cfg.model_file))


def load_profile(cfg, verbose: bool = False):
    """Load the STiC observed/synthetic profile (sparsetools.profile)."""
    import sparsetools as sp
    return sp.profile(os.path.join(cfg.work_dir, cfg.profile_file),
                      verbose=verbose)


def load_crisp_times(cfg) -> list:
    """
    Return the CRISP frame times as a list of 'HH:MM:SS.sss' strings.

    Uses ``double2time`` from utils_fun_disambig to convert the stored
    float timestamps.
    """
    from utils_fun_disambig import double2time
    arr = np.load(os.path.join(cfg.work_dir, cfg.crisp_times_file))["arr_0"]
    return [double2time(t) for t in arr]


def crisp_isot_times(cfg, crisp_times: list) -> list:
    """Prefix the HH:MM:SS strings with the observation date -> ISOT."""
    return [f"{cfg.obs_date}T{t}" for t in crisp_times]


def continuum_wavelength_indices(profile) -> np.ndarray:
    """Indices of wavelengths actually fitted (weight < 1e12)."""
    return np.where(profile.weights[:, 0] < 1e12)[0]


def continuum_image_cube(profile, cfg) -> np.ndarray:
    """
    Continuum-like intensity cube (nt, ny, nx) used for alignment:
    Stokes I at the configured continuum wavelength index.
    """
    wave_inds = continuum_wavelength_indices(profile)
    return profile.dat[:, :, :, wave_inds[cfg.continuum_wave_index], 0]
