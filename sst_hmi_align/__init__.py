"""
sst_hmi_align
=============
Modular pipeline to align SST/CRISP (STiC inversion) maps to HMI SHARP
data and export magnetic boundary conditions for NF2 extrapolations.

Modules
-------
config          AlignConfig — all observation-specific settings
stic_io         STiC model / profile / CRISP time loading
sstred_io       lazy SSTRED/CHROMIS image-cube access (memmap)
aia             AIA cutouts, WCS overlays, registration checks
field_transform azimuth disambiguation + local-reference-frame transform
hmi             JSOC download, map loading, time matching
auto_align      automatic FOV location by masked cross-correlation
sst_wcs         manual offset -> helioprojective WCS for the SST maps
reprojection    HMI<->SST and SST->CEA reprojections + coverage masks
export          FITS export (NF2 boundary data, masked HMI, 3D cubes)
viz             overlays, blink animations, movies, quick looks
"""

from .config import AlignConfig
from . import stic_io, field_transform, hmi, sst_wcs, reprojection, \
    export, viz, auto_align, sstred_io, aia

__all__ = ["AlignConfig", "stic_io", "field_transform", "hmi",
           "sst_wcs", "reprojection", "export", "viz", "auto_align",
           "sstred_io", "aia"]
