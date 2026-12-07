#!/usr/bin/env python
"""
nf2_quality.py
==============
Quality checks for finished NF2 runs (campaigns c1 / c2, NF2 v0.4.3 .nf2 files),
evaluated directly from the trained model:

1. boundary fit per SST layer, at the SST pixel positions NF2 trained on
   (incl. the learned height of each pixel): vector residual, per-component
   correlation, B_h ratio, fraction of strong-B_h pixels whose horizontal
   direction is reversed (> 90 deg off)
2. resolution: coherence between model and observed B_z / B_h vs.
   wavelength in the largest fully observed rectangle -> smallest scale
   the model reproduces (coherence >= 0.5)
3. learned heights: median / 5-95 % range and the fraction of pixels piled
   up at z_min or z_max (range too narrow)
4. HMI fit at z = 0 on the SHARP grid, inside / outside the SST footprint
5. held-out SST layers: layers the run was NOT trained on (e.g. layer 36 in
   a 2slice run) are compared with the model at the heights where that
   log tau surface is expected (FALC) -> an independent test of the field
   between / above the fitted layers
6. force-freeness above the SST field of view: current-weighted angle
   theta_J between J and B per height band, and |div B| (zero by
   construction for the vector-potential model, a numerical sanity check)

The SST input is read from the cropped copies (crop_sst_window.py); the
config paths ./sst_obs_hmi/ and ./sst_obs/ are mapped to <crops>/<dir>/.

Usage
-----
    python nf2_quality.py RUN_DIR/extrapolation_result.nf2 ... \
        --crops output/nf2_c1/sst_crops --hmi output/nf2_c1/hmi_obs -o qc.json

Campaigns c3 - c6 (layers from export_me_wfa.py): --crops is the folder that
holds sst_mewfa/ (c3) or sst_mewfa2/ (c4 - c6), --layers the <tag>_layers.json
of the series, --hmi a folder with the raw SHARP Br/Bt/Bp of its HMI steps, e.g.
        --crops output/nf2_me_wfa --hmi downloads \
        --layers output/nf2_me_wfa/sst_mewfa2/obs_0839_layers.json -o qc_c5.json
"""

import argparse
import json
import os
import re
import sys
import time

import numpy as np
import torch
from astropy.io import fits


def load_state(path, device):
    return torch.load(path, map_location=device, weights_only=False)


def eval_b(model, coords, device, batch=16384, jacobian=False):
    """B [G] (and optionally dB_i/dx_j [G per model unit]) at model coords (N, 3)."""
    out_b, out_j = [], []
    for k in range(0, len(coords), batch):
        c = torch.tensor(coords[k:k + batch], dtype=torch.float32, device=device, requires_grad=True)
        r = model(c, compute_jacobian=jacobian)
        out_b.append(r["b"].detach().cpu().numpy())
        if jacobian:
            out_j.append(r["jac_matrix"].detach().cpu().numpy())
    b = np.concatenate(out_b) * 1000.0                      # Gauss_per_dB
    return (b, np.concatenate(out_j) * 1000.0) if jacobian else b


def transform_for(state, ds_id):
    for t in state["transforms"]:
        if ds_id in (t.ds_id if isinstance(t.ds_id, list) else [t.ds_id]):
            return t
    return None


def grid(ds):
    (x0, x1), (y0, y1) = ds["coord_range"]
    nx, ny = ds["cube_shape"]
    x = np.linspace(x0, x1, nx, dtype=np.float32)
    y = np.linspace(y0, y1, ny, dtype=np.float32)
    return np.stack(np.meshgrid(x, y, indexing="ij"), -1)   # (nx, ny, 2)


def crop_path(cfg_path, crops):
    d, name = cfg_path.split("/")[-2:]
    return os.path.join(crops, d, name)


def read_obs(fits_path, crops):
    los = fits.getdata(crop_path(fits_path["B_los"], crops)).astype(np.float64).T
    trv = fits.getdata(crop_path(fits_path["B_trv"], crops)).astype(np.float64).T
    azi = fits.getdata(crop_path(fits_path["B_azi"], crops)).astype(np.float64).T
    phi = np.pi - azi                                        # as NF2 loads it
    return np.stack([trv * np.sin(phi), trv * np.cos(phi), los], -1)   # (nx, ny, 3)


def largest_finite_rect(mask):
    """largest axis-aligned all-True rectangle (histogram method)"""
    nx, ny = mask.shape
    h = np.zeros(ny, int)
    best = (0, None)
    for i in range(nx):
        h = np.where(mask[i], h + 1, 0)
        stack = []
        for j in range(ny + 1):
            cur = h[j] if j < ny else 0
            start = j
            while stack and stack[-1][1] >= cur:
                s, hh = stack.pop()
                area = hh * (j - s)
                if area > best[0]:
                    best = (area, (i - hh + 1, i + 1, s, j))
                start = s
            stack.append((start, cur))
    return best[1]


def coherence_scale(a, b, mm_per_px, thresh=0.5):
    """smallest wavelength [Mm] down to which coherence(a, b) >= thresh,
    and the model/obs power ratio there"""
    win = np.outer(np.hanning(a.shape[0]), np.hanning(a.shape[1]))
    fa, fb = np.fft.fft2((a - a.mean()) * win), np.fft.fft2((b - b.mean()) * win)
    kx = np.fft.fftfreq(a.shape[0]); ky = np.fft.fftfreq(a.shape[1])
    k = np.hypot(*np.meshgrid(kx, ky, indexing="ij"))
    edges = np.linspace(0, 0.5, 41)[1:]
    idx = np.digitize(k, edges)
    res = []
    for i in range(1, len(edges)):
        m = idx == i
        if m.sum() < 10:
            continue
        cab = np.abs(np.sum(fa[m] * np.conj(fb[m])))
        paa, pbb = np.sum(np.abs(fa[m]) ** 2), np.sum(np.abs(fb[m]) ** 2)
        kc = 0.5 * (edges[i - 1] + edges[i])
        res.append((mm_per_px / kc, cab / np.sqrt(paa * pbb), pbb / paa))  # (lambda, coh, P_model/P_obs)
    good = [r for r in res if r[1] >= thresh]
    lam = min(r[0] for r in good) if good else np.inf
    ratio = next((r[2] for r in res if r[0] == lam), np.nan)
    return lam, ratio, res


def boundary_fit(state, model, device, crops, mm_per_ds, strong=300.0):
    out = {}
    for ds_id, ds in state["data"]["datasets"]["training"].items():
        if not ds.get("los_trv_azi"):
            continue
        obs = read_obs(ds["config"]["fits_path"], crops)
        ok = np.all(np.isfinite(obs), -1)
        xy = grid(ds)[ok]
        hm = ds["height_mapping"]
        z = np.full(len(xy), (hm["z"] if hm else 0.0) / mm_per_ds, np.float32)
        coords = np.concatenate([xy, z[:, None]], -1)
        t = transform_for(state, ds_id)
        z_learned = None
        if t is not None:
            hr = np.tile(np.array([[hm["z_min"], hm["z_max"]]], np.float32) / mm_per_ds, (len(xy), 1))
            with torch.no_grad():
                tc = []
                for k in range(0, len(coords), 65536):
                    r = t({"coords": torch.tensor(coords[k:k + 65536], device=device),
                           "height_range": torch.tensor(hr[k:k + 65536], device=device)})
                    tc.append(r["coords"].cpu().numpy())
            coords = np.concatenate(tc)
            z_learned = coords[:, 2] * mm_per_ds
        b = eval_b(model, coords, device)
        bo = obs[ok]
        d = np.linalg.norm(b - bo, axis=-1)
        bh_o, bh_m = np.hypot(bo[:, 0], bo[:, 1]), np.hypot(b[:, 0], b[:, 1])
        s = bh_o > strong
        cosang = (b[s, 0] * bo[s, 0] + b[s, 1] * bo[s, 1]) / (bh_m[s] * bh_o[s] + 1e-9)
        r = {
            "n_pix": int(ok.sum()),
            "mean_abs_dB": float(d.mean()),
            "rel_residual": float(d.sum() / np.linalg.norm(bo, axis=-1).sum()),
            "corr_Bx": float(np.corrcoef(b[:, 0], bo[:, 0])[0, 1]),
            "corr_By": float(np.corrcoef(b[:, 1], bo[:, 1])[0, 1]),
            "corr_Bz": float(np.corrcoef(b[:, 2], bo[:, 2])[0, 1]),
            "Bh_ratio_median_strong": float(np.median(bh_m[s] / bh_o[s])),
            "reversed_frac_strong": float(np.mean(cosang < 0)),
            "n_strong": int(s.sum()),
        }
        # resolution in the largest fully observed rectangle
        rect = largest_finite_rect(ok)
        full_b = np.full(obs.shape, np.nan); full_b[ok] = b
        i0, i1, j0, j1 = rect
        mm_px = ds["ds_per_pixel"] * mm_per_ds
        for comp, f in (("Bz", lambda v: v[..., 2]), ("Bh", lambda v: np.hypot(v[..., 0], v[..., 1]))):
            lam, ratio, _ = coherence_scale(f(obs[i0:i1, j0:j1]), f(full_b[i0:i1, j0:j1]), mm_px)
            r[f"resolved_lambda_{comp}_Mm"] = float(lam)
            r[f"power_ratio_at_lambda_{comp}"] = float(ratio)
        r["rect_Mm"] = [round((i1 - i0) * mm_px, 2), round((j1 - j0) * mm_px, 2)]
        if z_learned is not None:
            lo, hi = hm["z_min"], hm["z_max"]
            tol = 0.02 * (hi - lo)
            r["height"] = {
                "range": [lo, hi], "start": hm["z"],
                "median": float(np.median(z_learned)),
                "p05": float(np.percentile(z_learned, 5)), "p95": float(np.percentile(z_learned, 95)),
                "at_min_frac": float(np.mean(z_learned < lo + tol)),
                "at_max_frac": float(np.mean(z_learned > hi - tol)),
            }
        out[ds_id] = r
    return out


def hmi_fit(state, model, device, hmi_dir, mm_per_ds, layers=None, layers_dir=None):
    """``layers``: <tag>_layers.json of export_me_wfa.py (campaigns c3, c4): frame ->
    HMI step and the masked SHARP in ``layers_dir``. Without it: the c1/c2 rules."""
    tr = state["data"]["datasets"]["training"]
    ref = next(ds for ds in tr.values() if ds["class"] == "FITSDataset")
    fp = ref["config"]["fits_path"]
    def sharp_file(c):
        name = os.path.basename(fp[c])
        m = re.match(r"frame_(\d+)\.(B[prt])\.fits", name)   # series link -> SHARP of that HMI step
        if m and layers:
            name = layers["hmi_steps"][str(layers["frames"][str(int(m.group(1)))]["hmi_index"])]["raw"][m.group(2)]
        elif m:
            step = "082400" if int(m.group(1)) == 0 else "083600"
            name = f"hmi.sharp_cea_720s.8229.20220516_{step}_TAI.{m.group(2)}.fits"
        return os.path.join(hmi_dir, name)
    get = lambda c: fits.getdata(sharp_file(c)).astype(np.float64).T
    obs = np.stack([get("Bp"), -get("Bt"), get("Br")], -1)
    # SST footprint = hole of the masked SHARP of the same HMI step (exists for every run)
    raw_br = os.path.basename(sharp_file("Br"))
    if layers:
        step = next(v for v in layers["hmi_steps"].values() if v["raw"]["Br"] == raw_br)
        mpath = os.path.join(layers_dir, step["masked"]["Br"])
    else:
        stamp = "082405.585" if "082400" in raw_br else "083605.585"
        mpath = os.path.join(hmi_dir, f"sharp_cea_720s_13010_20220516_{stamp}_TAI_Br_masked.fits")
    hole = ~np.isfinite(fits.getdata(mpath).T)
    ok = np.all(np.isfinite(obs), -1)
    xy = grid(ref)
    coords = np.concatenate([xy, np.zeros((*xy.shape[:2], 1), np.float32)], -1)
    sel = ok & (np.linalg.norm(np.nan_to_num(obs), axis=-1) > 50)       # skip noise
    b = eval_b(model, coords[sel], device)
    res = {}
    for name, m in (("outside_SST", ~hole[sel]), ("inside_SST_footprint", hole[sel])):
        if m.sum() < 10:
            continue
        bo, bm = obs[sel][m], b[m]
        res[name] = {"n_pix": int(m.sum()),
                     "mean_abs_dB": float(np.linalg.norm(bm - bo, axis=-1).mean()),
                     "corr_Bz": float(np.corrcoef(bm[:, 2], bo[:, 2])[0, 1]),
                     "corr_Bh_vec": float(np.corrcoef(np.r_[bm[:, 0], bm[:, 1]], np.r_[bo[:, 0], bo[:, 1]])[0, 1])}
    return res


# heights [Mm] above layer 58 (log tau +0.19) at which a held-out layer is
# compared: FALC height of that log tau surface, with a lower / upper bound
# ME + weak-field layers (c3, c4): ME at z = 0, Ca II 8542 core at log tau -4 ... -5
HELDOUT_HEIGHTS = {58: (0.0,), 36: (0.25, 0.38, 0.5), 20: (0.5, 0.7, 1.0),
                   "me": (0.0,), "wfam": (0.5, 0.7, 1.0), "wfa": (0.5, 0.7, 1.0)}


def layer_of(ds_id):
    """'SST_ltau_58' -> 58, 'SST_me' -> 'me'"""
    tail = ds_id.split("SST_", 1)[1]
    return int(tail[5:]) if tail.startswith("ltau_") else tail


def layer_id(layer):
    return f"SST_{layer}" if isinstance(layer, str) else f"SST_ltau_{layer}"


def swap_layer(path, l0, layer):
    if isinstance(l0, str):
        return path.replace(f"_{l0}_BH", f"_{layer}_BH")
    return path.replace(f"_ltau_{l0}_", f"_ltau_{layer}_")


def heldout_fit(state, model, device, crops, mm_per_ds, step=5):
    """Layers the run was not fitted to, against the model at their expected
    heights. In a run fitted to 'wfam' (weak field where significant) the complete
    map 'wfa' is compared on the pixels outside that region only."""
    tr = state["data"]["datasets"]["training"]
    sst = {layer_of(k): ds for k, ds in tr.items() if ds.get("los_trv_azi")}
    if not sst:
        return {}
    l0, ds = next(iter(sst.items()))
    out = {}
    for layer, heights in HELDOUT_HEIGHTS.items():
        if layer in sst or type(layer) is not type(l0):
            continue
        fp = {k: swap_layer(v, l0, layer) for k, v in ds["config"]["fits_path"].items()}
        if not all(os.path.exists(crop_path(v, crops)) for v in fp.values()):
            continue
        obs = read_obs(fp, crops)
        key = layer_id(layer)
        if layer == "wfa" and "wfam" in sst:
            fitted = read_obs(sst["wfam"]["config"]["fits_path"], crops)
            obs[np.all(np.isfinite(fitted), -1)] = np.nan
            key += "_outside"
        idx = np.flatnonzero(np.all(np.isfinite(obs), -1).ravel())[::step]
        xy, bo = grid(ds).reshape(-1, 2)[idx], obs.reshape(-1, 3)[idx]
        r = {"z_Mm": list(heights), "mean_abs_dB": [], "corr_Bz": [], "corr_Bh_vec": [],
             "obs_mean_B": float(np.linalg.norm(bo, axis=-1).mean())}
        for z in heights:
            b = eval_b(model, np.concatenate([xy, np.full((len(xy), 1), z / mm_per_ds, np.float32)], -1),
                       device, batch=65536)
            r["mean_abs_dB"].append(float(np.linalg.norm(b - bo, axis=-1).mean()))
            r["corr_Bz"].append(float(np.corrcoef(b[:, 2], bo[:, 2])[0, 1]))
            r["corr_Bh_vec"].append(float(np.corrcoef(np.r_[b[:, 0], b[:, 1]], np.r_[bo[:, 0], bo[:, 1]])[0, 1]))
        out[key] = r
    return out


def force_free(state, model, device, mm_per_ds, step_mm=0.2, z_max=10.0):
    tr = state["data"]["datasets"]["training"]
    sst = [ds for ds in tr.values() if ds.get("los_trv_azi")]
    ref = sst[0] if sst else next(ds for ds in tr.values() if ds["class"] == "FITSDataset")
    if not sst:     # HMI only: use the SST window of the campaign (same region)
        ref = {"coord_range": [[0.15948166, 0.52053607], [-0.21578535, 0.07693928]]}
    (x0, x1), (y0, y1) = ref["coord_range"]
    st = step_mm / mm_per_ds
    x = np.arange(x0, x1, st); y = np.arange(y0, y1, st); z = np.arange(0, z_max / mm_per_ds, st) + st / 2
    c = np.stack(np.meshgrid(x, y, z, indexing="ij"), -1).reshape(-1, 3).astype(np.float32)
    b, jac = eval_b(model, c, device, batch=8192, jacobian=True)
    j = np.stack([jac[:, 2, 1] - jac[:, 1, 2], jac[:, 0, 2] - jac[:, 2, 0], jac[:, 1, 0] - jac[:, 0, 1]], -1)
    div = jac[:, 0, 0] + jac[:, 1, 1] + jac[:, 2, 2]
    bn, jn = np.linalg.norm(b, axis=-1), np.linalg.norm(j, axis=-1)
    sig = np.linalg.norm(np.cross(j, b), axis=-1) / (bn * jn + 1e-12)
    zz = c[:, 2] * mm_per_ds
    out = {}
    for lo, hi in ((0, 0.5), (0.5, 2), (2, 5), (5, z_max), (0, z_max)):
        m = (zz >= lo) & (zz < hi)
        th = np.degrees(np.arcsin(np.clip(np.sum(sig[m] * jn[m]) / np.sum(jn[m]), 0, 1)))
        out[f"theta_J_{lo}-{hi}Mm"] = float(th)
    # |div B| relative to |J| (both per model unit): dimensionless
    out["div_over_J"] = float(np.mean(np.abs(div)) / np.mean(jn))
    out["box_Mm"] = [round((x1 - x0) * mm_per_ds, 1), round((y1 - y0) * mm_per_ds, 1), z_max]
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("results", nargs="+", help=".nf2 files")
    p.add_argument("--crops", required=True)
    p.add_argument("--hmi", required=True)
    p.add_argument("--layers", help="<tag>_layers.json of export_me_wfa.py (campaigns c3 - c6)")
    p.add_argument("-o", "--out", required=True)
    p.add_argument("--device", default="cpu")
    p.add_argument("--skip-ff", action="store_true", help="skip the force-free cube (slowest part)")
    a = p.parse_args(argv)
    dev = torch.device(a.device)
    allres = json.load(open(a.out)) if os.path.exists(a.out) else {}
    layers = json.load(open(a.layers)) if a.layers else None
    layers_dir = os.path.dirname(os.path.abspath(a.layers)) if a.layers else None
    for f in a.results:
        key = os.path.join(os.path.basename(os.path.dirname(os.path.abspath(f))), os.path.basename(f))
        t0 = time.time()
        st = load_state(f, dev)
        model = st["model"].to(dev).eval()
        mm = st["data"]["Mm_per_ds"]
        r = {"boundary": boundary_fit(st, model, dev, a.crops, mm),
             "hmi": hmi_fit(st, model, dev, a.hmi, mm, layers, layers_dir),
             "heldout": heldout_fit(st, model, dev, a.crops, mm)}
        if not a.skip_ff:
            r["force_free"] = force_free(st, model, dev, mm)
        r["eval_s"] = round(time.time() - t0)
        allres[key] = r
        json.dump(allres, open(a.out, "w"), indent=1)
        print(f"{key}: {r['eval_s']} s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
