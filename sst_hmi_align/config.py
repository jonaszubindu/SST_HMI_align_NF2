"""
config.py
=========
Single place for every observation-specific setting.

For a new observation you should only have to edit (or subclass) the
``AlignConfig`` defaults below — no function in the package hard-codes
paths, dates, AR numbers or plate scales.
"""

import os
import sys
from dataclasses import dataclass


@dataclass
class AlignConfig:
    # ------------------------------------------------------------------
    # Server / STiC environment
    # ------------------------------------------------------------------
    stic_path: str = "/sml/zbindenj/STIC_vers_2025/stic/"
    extra_python_paths: tuple = (
        "/sml/zbindenj/STIC/test1/postprocess_with_chromis",
    )
    work_dir: str = "/sml/zbindenj/STIC/test1/"

    # ------------------------------------------------------------------
    # STiC inversion products
    # ------------------------------------------------------------------
    model_file: str = (
        "atmosout_maps/atmosout_out_obs_0828_image_no_CHROMIS_ALL_FRAMES_"
        "FULL_FOV_MLPReg_FIXED_CALIBRATION_RERUN_STIC_MLPReg_EXTRAPOLATED.nc"
    )
    profile_file: str = (
        "obs_maps/obs_0828_pixel_sel_FULL_FOV_no_CHROMIS_FULL_LEN_"
        "RECALIBRATED_2.nc"
    )
    crisp_times_file: str = "crisp_times_array_0828.npz"

    # Index into the low-weight (continuum-like) wavelength list used to
    # pick the continuum image for alignment.
    continuum_wave_index: int = 16

    # ------------------------------------------------------------------
    # Observation
    # ------------------------------------------------------------------
    obs_date: str = "2022-05-16"          # ISO date of the SST series
    noaa_ar: int = 13010
    jsoc_email: str = "jonas.zbinden@aiub.unibe.ch"
    # JSOC time window: start time + duration
    sharp_query_time: str = "2022.05.16_08:28:00_TAI/24m"
    sharp_segments: tuple = (
        "continuum", "field", "inclination", "azimuth",
        "field_err", "inclination_err", "azimuth_err",
    )
    cea_segments: tuple = ("continuum", "Bp", "Bt", "Br")

    download_dir: str = "/sml/zbindenj/idl/SST_alignment/nf2_13010/downloads/"
    output_dir: str = "/sml/zbindenj/idl/SST_alignment/NF2_SST/"

    # ------------------------------------------------------------------
    # Plate scales [arcsec / pixel]
    # ------------------------------------------------------------------
    resol_hmi: float = 0.5
    resol_crisp: float = 0.0375 * 2       # 2022-05-16 obs was 2x-binned
    resol_chromis: float = 0.0375

    # ------------------------------------------------------------------
    # Disambiguation geometry (Gary & Hagyard 1989, eq. 1)
    # Heliographic position of the region; update per observation
    # (careful: these change with time during long series).
    # ------------------------------------------------------------------
    b_angle_deg: float = -14.5            # latitude B
    l_angle_deg: float = -32.0            # longitude L
    p_angle_deg: float = 0.0              # solar P angle
    phot_height_index: int = 56           # depth index used as "photosphere"
    azimuth_offset_deg: float = 0.0       # extra constant azimuth offset

    # ltau/depth indices exported for the NF2 extrapolation
    export_height_indices: tuple = (58, 36, 20)   # ltau ~ 0.19 / -2.46 / -4.38

    # ------------------------------------------------------------------
    # Manual alignment result (set from the notebook after the
    # interactive overlay step). These are the same 'x' / 'y' values the
    # original notebook used for the overlay extent, i.e. the position of
    # the SST lower-left corner in HMI display coordinates.
    # ------------------------------------------------------------------
    manual_x: float | None = None
    manual_y: float | None = None

    # Oversampling factor of the CEA target grid relative to
    # HMI-resolution/scale_factor (the original notebook used 2).
    cea_oversample: float = 2.0

    # ------------------------------------------------------------------
    @property
    def scale_factor(self) -> float:
        """SST(CRISP) pixel size expressed in HMI pixels."""
        return self.resol_crisp / self.resol_hmi

    def manual_offsets(self, x_pix: float, y_pix: float,
                       fudge_x: float = 0.0, fudge_y: float = 0.0):
        """
        Convert a manual SST->HMI pixel offset (found by blinking) into
        the (x, y) display coordinates used by the overlay and by
        ``sst_wcs.fov_corner_coords``.

        Reproduces the original notebook:  x = -413/scale_factor - 5
        """
        x = -x_pix / self.scale_factor + fudge_x
        y = -y_pix / self.scale_factor + fudge_y
        self.manual_x, self.manual_y = x, y
        return x, y

    def setup_paths(self, chdir: bool = True):
        """Add STiC python tools to sys.path and cd to the work dir."""
        paths = [self.stic_path, self.stic_path + "pythontools/py2",
                 *self.extra_python_paths]
        for p in paths:
            if p not in sys.path:
                sys.path.append(p)
        if chdir and os.path.isdir(self.work_dir):
            os.chdir(self.work_dir)
