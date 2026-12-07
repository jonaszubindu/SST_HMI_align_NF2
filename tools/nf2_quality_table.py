#!/usr/bin/env python
"""Print compact tables from nf2_quality.py JSON output.

    python nf2_quality_table.py qc_first.json [qc_series.json]
"""
import json
import re
import sys


def f(x, n=2):
    return "-" if x is None else f"{x:.{n}f}"


def short(layer_id):
    """'SST_ltau_58' -> '58', 'SST_wfam' -> 'wfam'"""
    return layer_id.replace("SST_", "").replace("ltau_", "")


PHOT = ("SST_ltau_58", "SST_me")
CHRO = ("SST_ltau_20", "SST_wfam", "SST_wfa")


def first_frame(d):
    print("\nBOUNDARY FIT (per SST layer)   corr = Bx/By/Bz correlation, Bh = model/obs median (B_h>300 G),"
          " rev = reversed horizontal direction (B_h>300 G), lam = smallest resolved wavelength Bz/Bh [Mm]")
    print(f"{'run':24s} {'layer':6s} {'|dB| G':>7s} {'corr x/y/z':>15s} {'Bh':>5s} {'rev%':>5s} {'lam Bz/Bh':>10s}"
          f" {'height med [p05-p95] Mm':>24s} {'@min/@max %':>12s}")
    for run, r in sorted(d.items()):
        name = run.split("/")[0]
        for lay, b in r["boundary"].items():
            h = b.get("height")
            hs = f"{f(h['median'])} [{f(h['p05'])}-{f(h['p95'])}]" if h else "fixed"
            hp = f"{100*h['at_min_frac']:.0f}/{100*h['at_max_frac']:.0f}" if h else ""
            print(f"{name:24s} {short(lay):6s} {b['mean_abs_dB']:7.0f} "
                  f"{f(b['corr_Bx'])}/{f(b['corr_By'])}/{f(b['corr_Bz'])} "
                  f"{f(b['Bh_ratio_median_strong']):>5s} {100*b['reversed_frac_strong']:5.1f} "
                  f"{f(b['resolved_lambda_Bz_Mm'])}/{f(b['resolved_lambda_Bh_Mm']):>4s} {hs:>24s} {hp:>12s}")
    print("\nHMI FIT AT z = 0 and FORCE-FREENESS above the SST field of view (theta_J in deg)")
    print(f"{'run':24s} {'HMI |dB| out/in':>16s} {'corr Bz out':>11s} "
          f"{'thJ 0-0.5':>9s} {'0.5-2':>6s} {'2-5':>6s} {'5-10':>6s} {'div/J':>8s}")
    for run, r in sorted(d.items()):
        name = run.split("/")[0]
        h = r["hmi"]; o = h.get("outside_SST", {}); i = h.get("inside_SST_footprint", {})
        ff = r.get("force_free", {})
        print(f"{name:24s} {f(o.get('mean_abs_dB'),0):>7s}/{f(i.get('mean_abs_dB'),0):<8s} "
              f"{f(o.get('corr_Bz')):>11s} {f(ff.get('theta_J_0-0.5Mm'),1):>9s} {f(ff.get('theta_J_0.5-2Mm'),1):>6s} "
              f"{f(ff.get('theta_J_2-5Mm'),1):>6s} {f(ff.get('theta_J_5-10.0Mm'),1):>6s} "
              f"{ff.get('div_over_J', float('nan')):8.1e}")


# Acceptance limits for a run that is used for the analysis. (value, "min" | "max")
# Fit: photosphere tight, chromosphere looser (weaker signal, node interpolation).
# theta_J: non-force-free field is expected where plasma beta >~ 1 (photosphere,
# below ~0.5 Mm) and must fade out above; published NLFFF / NF2 fields reach
# 10-20 deg in the corona.
ACCEPT = {
    "phot corr Bz": (0.95, "min"), "phot corr Bh": (0.85, "min"), "phot Bh ratio": (0.85, "min"),
    "phot rev %": (1.0, "max"),
    "chro corr Bz": (0.85, "min"), "chro corr Bh": (0.75, "min"), "chro Bh ratio": (0.75, "min"),
    "chro rev %": (1.0, "max"),
    "HMI out |dB|": (125.0, "max"), "HMI out corr Bz": (0.88, "min"),
    "thJ 0-0.5": (40.0, "max"), "thJ 0.5-2": (30.0, "max"), "thJ 2-5": (20.0, "max"), "thJ 5-10": (15.0, "max"),
}


def measures(r):
    m = {}
    for key, ids in (("phot", PHOT), ("chro", CHRO)):
        b = next((r["boundary"][i] for i in ids if i in r["boundary"]), None)
        if b:
            m[f"{key} corr Bz"] = b["corr_Bz"]
            m[f"{key} corr Bh"] = min(b["corr_Bx"], b["corr_By"])
            m[f"{key} Bh ratio"] = b["Bh_ratio_median_strong"]
            m[f"{key} rev %"] = 100 * b["reversed_frac_strong"]
    o = r["hmi"].get("outside_SST", {})
    if o:
        m["HMI out |dB|"], m["HMI out corr Bz"] = o["mean_abs_dB"], o["corr_Bz"]
    ff = r.get("force_free", {})
    for k, j in (("thJ 0-0.5", "theta_J_0-0.5Mm"), ("thJ 0.5-2", "theta_J_0.5-2Mm"),
                 ("thJ 2-5", "theta_J_2-5Mm"), ("thJ 5-10", "theta_J_5-10.0Mm")):
        if j in ff:
            m[k] = ff[j]
    return m


def acceptance(d):
    print("\nACCEPTANCE   limits: " + ", ".join(f"{k} {'>=' if s == 'min' else '<='} {v:g}" for k, (v, s) in ACCEPT.items()))
    for run, r in sorted(d.items()):
        m = measures(r)
        bad = [f"{k} {m[k]:.2f}" for k, (v, s) in ACCEPT.items()
               if k in m and (m[k] < v - 5e-3 if s == "min" else m[k] > v + 5e-3)]
        n = sum(k in m for k in ACCEPT)
        print(f"{run.split('/')[0] if run.endswith('extrapolation_result.nf2') else run:36s} "
              + (f"PASS ({n} checks)" if not bad else f"FAIL {len(bad)}/{n}: " + ", ".join(bad)))


def heldout(d):
    rows = [(run, lay, h) for run, r in sorted(d.items()) for lay, h in r.get("heldout", {}).items()]
    if not rows:
        return
    print("\nHELD-OUT LAYERS (not fitted): model at the expected height of the layer, |dB| G (corr Bz / corr Bh)")
    for run, lay, h in rows:
        name = run.split("/")[0] if run.endswith("extrapolation_result.nf2") else run
        print(f"{name:36s} {short(lay):12s} obs <|B|> {h['obs_mean_B']:4.0f} G   " + "   ".join(
            f"z={z:.2f}: {a:4.0f} ({cz:.2f}/{ch:.2f})"
            for z, a, cz, ch in zip(h["z_Mm"], h["mean_abs_dB"], h["corr_Bz"], h["corr_Bh_vec"])))


def series(d):
    print("\nSERIES (per frame): |dB| [G] per layer and learned median height [Mm] of the top layer")
    runs = {}
    for k, r in d.items():
        run, fr = k.split("/")
        runs.setdefault(run, {})[int(re.search(r"frame_(\d+)", fr).group(1))] = r
    for run, frames in sorted(runs.items()):
        layers = list(next(iter(frames.values()))["boundary"])
        print(f"\n{run}")
        print("  frame " + " ".join(f"{short(l):>6s}" for l in layers) + "   top-layer height   @max%")
        for fr in sorted(frames):
            b = frames[fr]["boundary"]
            top = b[layers[-1]].get("height")
            print(f"  {fr:5d} " + " ".join(f"{b[l]['mean_abs_dB']:6.0f}" for l in layers)
                  + (f"   {top['median']:6.2f}           {100*top['at_max_frac']:4.0f}" if top else ""))


if __name__ == "__main__":
    first = json.load(open(sys.argv[1]))
    first_frame(first)
    heldout(first)
    acceptance(first)
    if len(sys.argv) > 2:
        series(json.load(open(sys.argv[2])))
