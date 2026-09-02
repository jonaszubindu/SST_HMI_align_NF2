"""
viz.py
======
All diagnostic and verification plots / animations:

* ``plot_field_maps`` / ``plot_ln_ho``   disambiguation diagnostics
* ``interactive_overlay``                plotly HMI-vs-SST overlay with
                                         opacity sliders — the manual
                                         alignment tool
* ``blink_arrays`` / ``blink_maps``      blinking animations
* ``make_wcs_movie``                     single map-sequence movie
* ``make_overlay_wcs_movie``             SST + HMI overlay movie with
                                         nearest-in-time matching
* ``show_map``                           quick imshow of a Map / array

All animation functions return the FuncAnimation object; display it in
a notebook with ``HTML(ani.to_jshtml())`` and keep a reference so it is
not garbage-collected.
"""

import astropy.units as u
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import numpy as np
from astropy.coordinates import SkyCoord

from .hmi import closest_time_index


# ---------------------------------------------------------------------------
# Disambiguation diagnostics
# ---------------------------------------------------------------------------
def plot_field_maps(Bstr, Binc, Bazi, frame: int = 0, depth: int = 56,
                    Bvect=None, quiver_step: int = 2,
                    azi_range=(0, 2 * np.pi), title_prefix: str = ""):
    """Strength / inclination / azimuth maps of one frame and depth."""
    fig = plt.figure(figsize=(30, 7))

    plt.subplot(131)
    plt.imshow(Bstr[frame, ..., depth], origin="lower", cmap="binary")
    plt.colorbar()
    plt.title(f"{title_prefix}B strength")

    plt.subplot(132)
    plt.imshow(Binc[frame, ..., depth], origin="lower", cmap="turbo",
               vmin=0, vmax=180)
    if Bvect is not None:
        s = quiver_step
        ny, nx = Binc.shape[1:3]
        U, V = np.meshgrid(np.arange(0, nx, s), np.arange(0, ny, s))
        plt.quiver(U, V, Bvect[0, frame, ::s, ::s, depth],
                   Bvect[1, frame, ::s, ::s, depth])
    plt.colorbar()
    plt.title(f"{title_prefix}B inclination")

    plt.subplot(133)
    plt.imshow(Bazi[frame, ..., depth], origin="lower", cmap="twilight",
               vmin=azi_range[0], vmax=azi_range[1])
    plt.colorbar()
    plt.title(f"{title_prefix}B azimuth")
    plt.show()
    return fig


def plot_ln_ho(Bln, Bho, frame: int = 0, depth: int = 56,
               vlim: float = 1000.0):
    """Longitudinal / horizontal field maps of one frame and depth."""
    fig = plt.figure(figsize=(30, 7))
    plt.subplot(121)
    plt.imshow(Bln[frame, ..., depth], origin="lower", cmap="RdGy_r",
               vmin=-vlim, vmax=vlim)
    plt.colorbar()
    plt.title("B longitudinal")

    plt.subplot(122)
    plt.imshow(Bho[frame, ..., depth], origin="lower", cmap="binary",
               vmin=0, vmax=vlim)
    plt.colorbar()
    plt.title("B horizontal")
    plt.show()
    return fig


# ---------------------------------------------------------------------------
# Manual alignment
# ---------------------------------------------------------------------------
def interactive_overlay(hmi_data, sst_image, x: float, y: float,
                        scale_factor: float,
                        width: int = 2000, height: int = 1200,
                        xrange=None, yrange=None):
    """
    Plotly overlay of the HMI reference and one SST image with opacity
    sliders — tune ``x`` / ``y`` until the granulation/sunspots match.

    ``x``/``y`` are the display coordinates of the SST lower-left
    corner, exactly as in the original notebook.
    """
    import plotly.graph_objects as go

    x_hmi = np.linspace(0, hmi_data.shape[1], hmi_data.shape[1])
    y_hmi = np.linspace(0, hmi_data.shape[0], hmi_data.shape[0])
    x_sst = np.linspace(x, x + sst_image.shape[1] * scale_factor,
                        sst_image.shape[1])
    y_sst = np.linspace(y, y + sst_image.shape[0] * scale_factor,
                        sst_image.shape[0])

    fig = go.Figure()
    fig.add_trace(go.Heatmap(z=hmi_data, x=x_hmi, y=y_hmi,
                             colorscale="Gray", showscale=False,
                             opacity=0.5, name="HMI"))
    fig.add_trace(go.Heatmap(z=sst_image, x=x_sst, y=y_sst,
                             colorscale="Viridis", showscale=False,
                             opacity=0.5, name="SST"))

    alphas = np.round(np.linspace(0, 1, 6), 2)

    def slider(trace_idx, label, pad_t):
        steps = [{"method": "restyle", "label": f"{a:.2f}",
                  "args": [{"opacity": [a, None] if trace_idx == 0
                            else [None, a]}, [0, 1]]}
                 for a in alphas]
        return {"active": 2, "currentvalue": {"prefix": f"{label} alpha: "},
                "pad": {"t": pad_t}, "steps": steps}

    layout = dict(width=width, height=height,
                  xaxis_title="x [HMI pix]", yaxis_title="y [HMI pix]",
                  sliders=[slider(0, "HMI", 50), slider(1, "SST", 130)])
    if xrange is not None:
        layout["xaxis"] = dict(range=list(xrange))
    if yrange is not None:
        layout["yaxis"] = dict(range=list(yrange))
    fig.update_layout(**layout)
    fig.show()
    return fig


def blink_arrays(im_a, im_b, extent_a=None, extent_b=None,
                 cmap_a="gist_gray", cmap_b="viridis",
                 n_frames: int = 10, wait: float = 0.6,
                 figsize: float = 12):
    """
    Blink two images (with optional imshow extents) to judge the manual
    alignment by eye.
    """
    fig, ax = plt.subplots(figsize=(figsize, figsize))
    im1 = ax.imshow(im_a, cmap=cmap_a, interpolation="nearest",
                    origin="lower", alpha=0.0, extent=extent_a)
    im2 = ax.imshow(im_b, cmap=cmap_b, interpolation="nearest",
                    origin="lower", alpha=0.0, extent=extent_b)
    plt.close(fig)

    def update(frame):
        on = frame % 2 == 0
        im1.set_alpha(0.0 if on else 1.0)
        im2.set_alpha(1.0 if on else 0.0)
        return im1, im2

    return animation.FuncAnimation(fig, update, frames=range(n_frames),
                                   interval=int(wait * 1000), blit=True)


def blink_maps(map_a, map_b, xlim_arcsec, ylim_arcsec,
               n_blinks: int = 20, interval: int = 500,
               alphas=(0.3, 0.7), clip=(1, 99.999)):
    """
    Blink two co-registered sunpy Maps (e.g. an SST map and a
    reprojected HMI map) inside a world-coordinate window.
    """
    fig = plt.figure(figsize=(10, 4), dpi=250)
    ax = fig.add_subplot(111, projection=map_b)

    im1 = map_a.plot(axes=ax, clip_interval=clip * u.percent,
                     cmap="binary_r", alpha=1.0)
    im2 = map_b.plot(axes=ax, clip_interval=clip * u.percent,
                     cmap="gray", alpha=0.0)

    p0 = map_b.world_to_pixel(SkyCoord(xlim_arcsec[0], ylim_arcsec[0],
                                       frame=map_b.coordinate_frame))
    p1 = map_b.world_to_pixel(SkyCoord(xlim_arcsec[1], ylim_arcsec[1],
                                       frame=map_b.coordinate_frame))
    ax.set_xlim(p0.x.value, p1.x.value)
    ax.set_ylim(p0.y.value, p1.y.value)
    ax.set_title("Blinking alignment check")

    def update(frame):
        a, b = alphas if frame % 2 == 0 else alphas[::-1]
        im1.set_alpha(a)
        im2.set_alpha(b)
        return im1, im2

    return animation.FuncAnimation(fig, update, frames=2 * n_blinks,
                                   interval=interval, blit=True)


# ---------------------------------------------------------------------------
# Movies
# ---------------------------------------------------------------------------
def make_wcs_movie(map_sequence, interval: int = 100,
                   filename: str | None = None, cmap: str = "gray"):
    """Movie of a single map sequence with WCS axes."""
    m0 = map_sequence[0]

    fig = plt.figure()
    ax = fig.add_subplot(projection=m0.wcs)
    im = ax.imshow(m0.data, origin="lower", cmap=cmap,
                   vmin=m0.data.min(), vmax=m0.data.max())
    ax.set_xlabel("Solar X (arcsec)")
    ax.set_ylabel("Solar Y (arcsec)")

    def update(i):
        m = map_sequence[i]
        im.set_data(m.data)
        ax.reset_wcs(m.wcs)          # WCS changes frame to frame
        ax.set_title(f"{m.date.isot}")
        return [im]

    ani = animation.FuncAnimation(fig, update, frames=len(map_sequence),
                                  interval=interval, blit=False)
    if filename is not None:
        ani.save(filename, writer="ffmpeg", dpi=150)
    plt.close(fig)
    return ani


def make_overlay_wcs_movie(sst_map_seq, hmi_map_seq, sst_times, hmi_times,
                           submap_corners=None, interval: int = 100,
                           filename: str | None = None,
                           clip=(1, 99.999), xlim=None, ylim=None):
    """
    Overlay movie: each SST frame plotted over the HMI frame closest in
    time.

    Parameters
    ----------
    sst_times : list of ISOT strings, one per SST frame
    hmi_times : astropy Time array (hmi.parse_tai_times)
    submap_corners : optional (bottom_left, top_right) SkyCoords to crop
        both maps (e.g. Carrington coordinates for CEA maps)
    xlim, ylim : optional pixel ranges on the HMI map grid, e.g. the
        same window as the blink checks
    """
    def crop(m):
        if submap_corners is None:
            return m
        bl, tr = submap_corners
        return m.submap(bl, top_right=tr)

    kk0 = closest_time_index(sst_times[0], hmi_times)
    m0, m1 = crop(hmi_map_seq[kk0]), crop(sst_map_seq[0])

    fig = plt.figure()
    ax = fig.add_subplot(projection=m0.wcs)

    im1 = m0.plot(axes=ax, clip_interval=clip * u.percent,
                  cmap="gray", autoalign=True, alpha=0.5)
    im2 = m1.plot(axes=ax, clip_interval=clip * u.percent,
                  cmap="binary_r", autoalign=True, alpha=0.5)
    ax.set_xlabel("Solar X")
    ax.set_ylabel("Solar Y")

    def apply_limits():
        if xlim is not None:
            ax.set_xlim(*xlim)
        if ylim is not None:
            ax.set_ylim(*ylim)

    apply_limits()

    def update(i):
        kk = closest_time_index(sst_times[i], hmi_times)
        m_h, m_s = crop(hmi_map_seq[kk]), crop(sst_map_seq[i])
        im1.set_data(m_h.data)
        im2.set_data(m_s.data)
        ax.reset_wcs(m_h.wcs)      # resets the axis limits too
        apply_limits()
        ax.set_title(f"{m_h.date.isot}")
        return [im1, im2]

    ani = animation.FuncAnimation(fig, update, frames=len(sst_map_seq),
                                  interval=interval, blit=False)
    if filename is not None:
        ani.save(filename, writer="ffmpeg", dpi=150)
    return ani


def overlay_maps(map_bottom, map_top, cmap_bottom: str = "RdGy_r",
                 cmap_top: str = "RdGy_r", vlim: float | None = 1000.0,
                 alpha_top: float = 1.0, xlim=None, ylim=None,
                 dpi: int = 250, title: str | None = None):
    """
    Plot ``map_top`` over ``map_bottom`` on the bottom map's WCS axes.

    ``autoalign`` reprojects the top map for display, so the two maps
    may live on different pixel grids (e.g. exported SST Bln on the
    oversampled CEA grid over the native-resolution HMI Br).

    With a *masked* HMI map as bottom and the SST map opaque on top,
    the SST data should fill the NaN hole seamlessly — any visible rim
    or offset means the alignment (or mask) is off.

    ``vlim`` sets symmetric color limits (magnetograms); ``vlim=None``
    uses per-map percentile scaling (1-99.5%). ``xlim`` / ``ylim`` are
    pixel ranges on the bottom map.
    """
    kw = {"clip_interval": (1, 99.5) * u.percent} if vlim is None \
        else {"vmin": -vlim, "vmax": vlim}

    fig = plt.figure(figsize=(10, 5), dpi=dpi)
    ax = fig.add_subplot(projection=map_bottom.wcs)
    map_bottom.plot(axes=ax, cmap=cmap_bottom, **kw)
    map_top.plot(axes=ax, cmap=cmap_top, alpha=alpha_top,
                 autoalign=True, **kw)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    if title is not None:
        ax.set_title(title)
    plt.show()
    return fig


def blink_overlay(map_bottom, map_top, cmap_bottom: str = "RdGy_r",
                  cmap_top: str = "RdGy_r", vlim: float | None = 1000.0,
                  xlim=None, ylim=None, n_blinks: int = 20,
                  interval: int = 500, dpi: int = 250,
                  title: str | None = None):
    """
    Blink ``map_top`` on/off over ``map_bottom`` on the bottom map's
    WCS axes (autoaligned, so the maps may live on different grids).

    With a *masked* HMI magnetogram as bottom and the exported SST map
    on top, the patch should snap exactly into the NaN hole — any rim
    or jumping structure at the seam reveals a mask/data offset.

    ``xlim`` / ``ylim`` (pixel ranges on the *bottom* map) crop both
    maps BEFORE plotting. This is essential when the top map is on the
    oversampled CEA grid: rendering such a map full-size for every
    animation frame exhausts memory and can kill the kernel.

    ``vlim=None`` uses per-map percentile scaling (1-99.5%) instead of
    raw min/max, so outliers don't flatten the display.

    Display with ``HTML(ani.to_jshtml())`` and keep a reference.
    """
    if xlim is not None and ylim is not None:
        bl = map_bottom.pixel_to_world(xlim[0] * u.pix, ylim[0] * u.pix)
        tr = map_bottom.pixel_to_world(xlim[1] * u.pix, ylim[1] * u.pix)
        map_bottom = map_bottom.submap(bl, top_right=tr)
        map_top = map_top.submap(bl, top_right=tr)
        xlim = ylim = None          # already cropped

    kw = {"clip_interval": (1, 99.5) * u.percent} if vlim is None \
        else {"vmin": -vlim, "vmax": vlim}

    fig = plt.figure(figsize=(10, 5), dpi=dpi)
    ax = fig.add_subplot(projection=map_bottom.wcs)
    map_bottom.plot(axes=ax, cmap=cmap_bottom, **kw)
    im_top = map_top.plot(axes=ax, cmap=cmap_top, alpha=1.0,
                          autoalign=True, **kw)
    if title is not None:
        ax.set_title(title)

    def update(frame):
        im_top.set_alpha(1.0 if frame % 2 == 0 else 0.0)
        return [im_top]

    # blit=False: autoalign may return a QuadMesh, which blitting
    # handles poorly
    return animation.FuncAnimation(fig, update, frames=2 * n_blinks,
                                   interval=interval, blit=False)


# ---------------------------------------------------------------------------
# Quick looks
# ---------------------------------------------------------------------------
def show_map(map_or_array, cmap: str = "binary_r", xlim=None, ylim=None,
             colorbar: bool = True, dpi: int = 250, **imshow_kw):
    """Quick imshow of a sunpy Map or a bare array."""
    data = map_or_array.data if hasattr(map_or_array, "data") \
        else map_or_array

    fig = plt.figure(figsize=(10, 4), dpi=dpi)
    ax = fig.add_subplot(111)
    im = ax.imshow(data, cmap=cmap, origin="lower", aspect="equal",
                   **imshow_kw)
    if colorbar:
        plt.colorbar(im, ax=ax)
    if xlim is not None:
        ax.set_xlim(*xlim)
    if ylim is not None:
        ax.set_ylim(*ylim)
    plt.show()
    return fig
