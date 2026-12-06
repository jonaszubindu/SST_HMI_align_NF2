#!/usr/bin/env python
"""
make_nf2_campaign.py
====================
Write one harmonized set of NF2 (v0.4.3) configs for AR 13010
(SST/CRISP + STiC, 2022-05-16 08:28:39-08:37:37, 11 frames) plus a job
helper script that builds the Slurm job scripts from one of your existing
job scripts and submits everything with the right dependencies.

All runs share ONE standard. Variants differ only in the tested setting.

First frame (nf2.extrapolate)
    SST 1.0 per layer, SHARP 1.0, potential boundary 10, force-free 1e-3,
    potential 1e-3 -> 0 (step at 5000), 30 epochs.
Series (nf2.extrapolate_series, starts from the matching f00 run)
    SST 5.0 per layer, SHARP 1.0, potential boundary 1.0, force-free 1e-3,
    potential 0. SHARP frame 0 -> 08:24, frames 1-10 -> 08:36 TAI.
Both
    z_range [0, 100] Mm, b_height loss scaling (detach false), height
    loss 1e-5, vector-potential model, sampler batch 16384.

Pixel scales are taken from the FITS WCS:
    SHARP 0.03 deg CEA = 0.364425 Mm
    SST   CEA grid = SHARP grid subdivided 13.333x with the SAME outer
          edges -> 0.0273319 Mm
The old configs used 0.6667 / 0.05: the same ratio (so the horizontal
SST-SHARP alignment is unchanged, checked with NF2's own loader), but
every height given in Mm (layer z, z_min/z_max, z_range) landed at 0.55x
its intended physical height.

Layers (STiC depth index -> log tau500):
    58 -> +0.19  z = 0 fixed
    36 -> -2.46  learned in [0.1, 0.8] Mm, start 0.35   (wide: [0.05, 1.5])
    20 -> -4.39  learned in [0.4, 1.6] Mm, start 0.8    (wide: [0.2, 3.0])

Runs (prefix c1_)
    ladder, f00 = 08:28:39 (+ series over all 11 frames)
        hmi_only_f00, 1slice_f00, 1.5slice_f00, 2slice_f00, 3slice_f00
        1slice_series, 1.5slice_series, 2slice_series, 3slice_series
    sensitivity, f10 = 08:37:37 (positive flux patch > 100 G, paper
    Sect. 4.3-4.4), single frame from scratch
        3slice_f10          baseline (also: compare with series frame 10)
        3slice_f10_legacy   legacy disambiguation (./sst_obs/, the paper's
                            published field)
        3slice_f10_ff1e-4   force-free weight 1e-4
        3slice_f10_ff1e-2   force-free weight 1e-2
        3slice_f10_fixedh   no learned heights (layers fixed at z)
        3slice_f10_wideh    wide height ranges
        hmi_only_f10        HMI 08:36 alone (no SST)

Usage
-----
    python make_nf2_campaign.py -o nf2_configs/campaign_c1
then copy the folder to the NF2 run directory as ./nf2_c1/ (see the
README in the output folder).
"""

import argparse
import os
import sys

import yaml

PREFIX = "c1_"
CFG_DIR = "nf2_c1"                       # folder name on the cluster
SHARP_MM = 0.364425                      # 0.03 deg * pi/180 * 696 Mm
SST_MM = round(SHARP_MM / (0.03 / 0.00225), 7)   # 0.0273319
N_FRAMES = 11
N_CPUS = 16                              # --cpus-per-task of the job scripts
FRAME_TIME = {0: "08:28:39", 10: "08:37:37"}

# SST export grid (SHARP 929 x 447 subdivided 13.333x) and the window read
# from it: [row0, row1, col0, col1] around the SST footprint (rows
# 2291-3160, cols 6876-7997) + ~100 px. The exports are 74-million-pixel
# grids that are NaN outside the footprint; without the window NF2 loads,
# plots and (in validation) evaluates all of it for every layer.
# check_nf2_inputs.py verifies that no finite pixel lies outside the window.
SST_NX, SST_NY = 12386, 5960
SST_WINDOW = [2190, 3262, 6776, 8098]


def window_center():
    """NF2 centres each dataset on its own array; a windowed dataset must be
    put back with coordinate_center = offset of the window centre from the
    full-grid centre, in Mm ([x, y]; x = columns)."""
    r0, r1, c0, c1 = SST_WINDOW
    return [round(((c0 + c1 - 1) / 2 - (SST_NX - 1) / 2) * SST_MM, 6),
            round(((r0 + r1 - 1) / 2 - (SST_NY - 1) / 2) * SST_MM, 6)]

LAYERS_STD = {58: None, 36: (0.35, 0.1, 0.8), 20: (0.8, 0.4, 1.6)}
LAYERS_WIDE = {58: None, 36: (0.35, 0.05, 1.5), 20: (0.8, 0.2, 3.0)}

SCHEMES = {                    # SST layers, SHARP variant at z = 0
    "hmi_only": ([], "raw"),
    "1slice": ([58], "masked"),
    "1.5slice": ([20], "raw"),
    "2slice": ([58, 20], "masked"),
    "3slice": ([58, 36, 20], "masked"),
}


def hmi_step(frame):
    return "0824" if frame == 0 else "0836"


def sharp_files(frame, kind):
    s = hmi_step(frame)
    if kind == "masked":
        stamp = {"0824": "082405.585", "0836": "083605.585"}[s]
        f = "./hmi_obs/sharp_cea_720s_13010_20220516_{}_TAI_{}_masked.fits"
        return {c: f.format(stamp, c) for c in ("Br", "Bt", "Bp")}
    f = "./hmi_obs/hmi.sharp_cea_720s.8229.20220516_{}00_TAI.{}.fits"
    return {c: f.format(s, c) for c in ("Br", "Bt", "Bp")}


LINK_DIR = "hmi_obs_frames"


def sharp_frame_links(frame):
    """Per-frame link names for the raw SHARP (created by c1_jobs.sh make).
    NF2 names every series output <id>.nf2 with the id taken from the Br
    file name of the FIRST boundary dataset; frames 1-10 share one SHARP
    file, so without unique names they would overwrite each other."""
    return {c: f"./{LINK_DIR}/frame_{frame:02d}.{c}.fits" for c in ("Br", "Bt", "Bp")}


def series_id(files):
    """NF2's nf2.loader.cartesian._series_id rule"""
    stem = os.path.basename(files.get("Br") or files.get("B_los") or next(iter(files.values())))
    stem = stem[:-5] if stem.endswith(".fits") else stem
    for suffix in (".Br", ".Bt", ".Bp", ".B_los", ".B_trv", ".B_azi",
                   "_Br", "_Bt", "_Bp", "_B_los", "_B_trv", "_B_azi"):
        if stem.endswith(suffix):
            return stem[:-len(suffix)]
    return stem


def sst_files(frame, layer, sst_dir):
    f = "./{}/obs_0828_timerange{}:{}_ltau_{}_{}_REPROJECTED_TO_HMI_CEA.fits"
    return {"B_los": f.format(sst_dir, frame, frame + 1, layer, "BHln"),
            "B_trv": f.format(sst_dir, frame, frame + 1, layer, "BHho"),
            "B_azi": f.format(sst_dir, frame, frame + 1, layer, "BHazi_nf2")}


def sst_dataset(layer, frames, sst_dir, heights, fixed, series):
    ds = {"id": f"SST_ltau_{layer}", "type": "los_trv_azi",
          "Mm_per_pixel": SST_MM}
    h = heights[layer]
    if h is not None:          # fixed: keep the start height, no range
        z, z_min, z_max = h
        ds["height_mapping"] = {"z": z} if fixed else {"z": z, "z_min": z_min, "z_max": z_max}
    ds["ambiguous_azimuth"] = False
    ds["load_map"] = False
    ds["slice"] = list(SST_WINDOW)          # footprint window, see SST_WINDOW
    ds["coordinate_center"] = window_center()
    if series:
        ds["files"] = [sst_files(f, layer, sst_dir) for f in frames]
    else:
        ds["fits_path"] = sst_files(frames[0], layer, sst_dir)
    return ds


def build(name, scheme, frame=None, series=False, sst_dir="sst_obs_hmi",
          ff=1.0e-3, heights="std", iterations=10000, epochs=30,
          n_frames=N_FRAMES, meta=None, val_every=5):
    layers, sharp_kind = SCHEMES[scheme]
    hmap = {"std": LAYERS_STD, "wide": LAYERS_WIDE, "fixed": LAYERS_STD}[heights]
    frames = list(range(n_frames)) if series else [frame]
    fixed = heights == "fixed"
    learned = [] if fixed else [l for l in layers if hmap[l] is not None]
    sst = [sst_dataset(l, frames, sst_dir, hmap, fixed, series) for l in layers]

    def sharp_ds(ds_id, kind, first=False):
        ds = {"id": ds_id, "type": "fits", "Mm_per_pixel": SHARP_MM, "load_map": False}
        if series:        # first dataset: per-frame link names (see sharp_frame_links)
            ds["files"] = [sharp_frame_links(f) if first else sharp_files(f, kind)
                           for f in frames]
        else:
            ds["fits_path"] = sharp_files(frame, kind)
        return ds

    # NF2 computes the potential top/side boundary (and the grid scale) from
    # the FIRST boundary dataset, so that must be the complete SHARP map.
    #   raw schemes:    [sharp (raw, fitted), SST layers]
    #   masked schemes: [sharp_full (raw, NO loss: reference only),
    #                    SST layers, sharp (masked, fitted)]
    sharp = sharp_ds("sharp", sharp_kind, first=sharp_kind == "raw")
    if sharp_kind == "raw":
        boundaries = [sharp] + sst
    else:
        ref = sharp_ds("sharp_full", "raw", first=True)
        ref["batch_size"] = 512             # evaluated but not fitted
        boundaries = [ref] + sst + [sharp]
    for ds in sst + [sharp]:                # 8192 shared by the fitted datasets
        ds["batch_size"] = 8192 // (len(sst) + 1)

    run = f"./{PREFIX}{name}"
    cfg = {"path": run, "work_path": run}
    if series:
        cfg["meta_path"] = f"./{PREFIX}{meta or scheme + '_f00'}/last.ckpt"
    cfg["logging"] = {"project": "AR 13010", "name": PREFIX + name}

    if series:            # guard: one distinct output name per frame
        ids = [series_id(f) for f in boundaries[0]["files"]]
        assert len(set(ids)) == len(frames), f"series step ids not unique: {ids}"
    data = {"geometry": "cartesian", "boundaries": boundaries}
    if series:
        data["validation"] = [{"id": "sharp_valid", "type": "fits",
                               "Mm_per_pixel": SHARP_MM, "load_map": False,
                               "batch_size": 4096,
                               "fits_path": sharp_files(0, sharp_kind)}]
    else:
        data["validation"] = ([{k: v for k, v in d.items() if k != "batch_size"} for d in sst]
                              + [{"id": "cube", "type": "cube"},
                                 {"id": "slices", "type": "slices"}])
    data["sampler"] = {"type": "height", "batch_size": 16384}
    data["potential_boundary"] = {"id": "potential", "type": "potential", "strides": 4}
    # NF2 starts num_workers processes for EVERY dataset (boundaries + random
    # + potential). 16 each gave 112 workers and "Too many open files";
    # keep the total within the 16 CPUs of the job.
    data["num_workers"] = max(2, N_CPUS // (len(boundaries) + 2))
    data["iterations"] = iterations
    data["z_range"] = [0, 100]
    cfg["data"] = data

    cfg["model"] = {"field": "vector_potential"}
    cfg["training"] = {"check_val_every_n_epoch": val_every} if series else {"epochs": epochs}

    w_sst = 5.0 if series else 1.0
    losses = [{"type": "boundary_los_trv_azi", "name": f"boundary_sst_ltau{l}",
               "weight": w_sst, "datasets": [f"SST_ltau_{l}"], "ambiguous": False}
              for l in layers]
    losses += [
        {"type": "boundary", "name": "boundary_sharp", "weight": 1.0, "datasets": ["sharp"]},
        {"type": "boundary", "name": "potential_boundary",
         "weight": 1.0 if series else 10.0, "datasets": "potential"},
        {"type": "force_free", "name": "force_free", "weight": ff, "datasets": ["random"]},
        {"type": "potential", "name": "potential",
         "weight": 0.0 if series else {"type": "step", "steps": 5000,
                                       "start": 1.0e-3, "end": 0.0},
         "datasets": ["random"]},
    ]
    if learned:
        losses.append({"type": "height", "name": "height", "weight": 1.0e-5,
                       "datasets": [f"SST_ltau_{l}" for l in learned]})
    cfg["losses"] = losses
    cfg["loss_scaling"] = [{"type": "b_height", "name": "b_height",
                            "loss_ids": ["force_free", "potential"], "detach": False}]
    cfg["transforms"] = [{"type": "height_range", "datasets": [f"SST_ltau_{l}"]}
                         for l in learned]
    cfg["callbacks"] = ([] if series else
                        [{"type": "los_trv_azi_boundary", "dataset": f"SST_ltau_{l}"}
                         for l in layers])
    return cfg


RUNS = [
    # name,                 scheme,     kwargs,                                   purpose
    ("hmi_only_f00",        "hmi_only", dict(frame=0),                            "ladder: HMI only, 08:24"),
    ("1slice_f00",          "1slice",   dict(frame=0),                            "ladder: + SST photosphere"),
    ("1.5slice_f00",        "1.5slice", dict(frame=0),                            "ladder: HMI photosphere + SST chromosphere"),
    ("2slice_f00",          "2slice",   dict(frame=0),                            "ladder: SST photosphere + chromosphere"),
    ("3slice_f00",          "3slice",   dict(frame=0),                            "ladder: all three SST layers"),
    ("1slice_series",       "1slice",   dict(series=True),                        "series from 1slice_f00"),
    ("1.5slice_series",     "1.5slice", dict(series=True),                        "series from 1.5slice_f00"),
    ("2slice_series",       "2slice",   dict(series=True),                        "series from 2slice_f00"),
    ("3slice_series",       "3slice",   dict(series=True),                        "series from 3slice_f00"),
    ("3slice_f10",          "3slice",   dict(frame=10),                           "sensitivity baseline 08:37:37; vs series frame 10"),
    ("3slice_f10_legacy",   "3slice",   dict(frame=10, sst_dir="sst_obs"),        "disambiguation: legacy (paper) instead of HMI"),
    ("3slice_f10_ff1e-4",   "3slice",   dict(frame=10, ff=1.0e-4),                "force-free weight 1e-4 (closer to data)"),
    ("3slice_f10_ff1e-2",   "3slice",   dict(frame=10, ff=1.0e-2),                "force-free weight 1e-2 (closer to force-free)"),
    ("3slice_f10_fixedh",   "3slice",   dict(frame=10, heights="fixed"),          "heights fixed at 0.35 / 0.8 Mm"),
    ("3slice_f10_wideh",    "3slice",   dict(frame=10, heights="wide"),           "wide height ranges"),
    ("hmi_only_f10",        "hmi_only", dict(frame=10),                           "HMI 08:36 alone at the emergence time"),
]


# short end-to-end test of the whole chain (load, train, validate, callbacks,
# save, series restart): a few minutes instead of hours
SMOKE = [
    ("smoke_f00",    "3slice", dict(frame=0, iterations=200, epochs=1),
     "smoke test: 200 iterations, 1 epoch"),
    ("smoke_series", "3slice", dict(series=True, iterations=200, n_frames=2,
                                    meta="smoke_f00", val_every=1),
     "smoke test: 2-frame series from smoke_f00"),
]


class _NoAliasDumper(yaml.SafeDumper):
    """write repeated blocks out in full (no &id001 anchors)"""
    def ignore_aliases(self, data):
        return True


def header(name, purpose, cfg, series):
    first = "nf2.extrapolate_series" if series else "nf2.extrapolate"
    lines = [f"# {PREFIX}{name}: {purpose}",
             "# generated by tools/make_nf2_campaign.py (harmonized campaign c1)",
             f"# run from the NF2 run directory: python -m {first} --config {CFG_DIR}/{PREFIX}{name}.yaml",
             f"# Mm_per_pixel from the FITS WCS: SHARP {SHARP_MM}, SST {SST_MM} (13.333x subgrid,",
             "#   same outer edges; NF2 v0.4.3 centres each dataset, so SST and SHARP line up)",
             "# SST azimuth: *_BHazi_nf2_* (NF2 convention), pre-disambiguated -> ambiguous false",
             "# first boundary = complete SHARP: NF2 takes the potential top/side boundary from it",
             "# SST layers are read through a window around the footprint (slice + coordinate_center)"]
    if series:
        lines.append(f"# first dataset uses ./{LINK_DIR}/frame_NN.* links (c1_jobs.sh make): NF2 names")
        lines.append("#   each step's output after that file -> frame_00.nf2 ... frame_10.nf2")
    if series:
        lines.append("# SHARP per frame: frame 0 -> 08:24, frames 1-10 -> 08:36 TAI")
    return "\n".join(lines) + "\n"


def validate(cfg):
    try:
        from nf2.train.config import normalize_config
    except Exception:
        return False
    import copy
    normalize_config(copy.deepcopy(cfg))
    return True


JOBS_SH = r"""#!/bin/bash
# Campaign c1 job helper (generated by tools/make_nf2_campaign.py).
# Run from the NF2 run directory (configs in ./{cfg_dir}/).
#
#   bash {cfg_dir}/c1_jobs.sh make jobs_NF2_SST_3slice_first.sh   # write jobs_c1_*.sh
#   bash {cfg_dir}/c1_jobs.sh smoke                               # ~10 min end-to-end test
#   bash {cfg_dir}/c1_jobs.sh submit                              # sbatch, series after first frame
#
# submit is safe to re-run: queued/running runs are left alone, runs whose
# last Slurm job COMPLETED are skipped, everything else (never run, timed
# out, failed) is submitted. NF2 resumes from ./<run>/last.ckpt by itself.
set -euo pipefail
CFG_DIR={cfg_dir}
FIRST="{first}"
SERIES="{series}"          # run:first-frame-run it starts from

mk() {{  # $1 run, $2 module, $3 template, $4 optional time limit
  local out="jobs_$1.sh"
  awk -v cmd="srun python -m $2 --config $CFG_DIR/$1.yaml" '
      /^ulimit -n / {{ next }}
      /^srun / {{ print "ulimit -n \"$(ulimit -Hn)\" 2>/dev/null || true   # open-file limit for the DataLoader workers"
                 print cmd; next }}
      {{ print }}' "$3" |
  sed -E \
         -e "s|^#SBATCH --job-name=.*|#SBATCH --job-name=$1|" \
         -e "s|^#SBATCH -J .*|#SBATCH -J $1|" \
         -e "s|^#SBATCH --output=.*|#SBATCH --output=%x_%j.out|" \
         -e "s|^#SBATCH --error=.*|#SBATCH --error=%x_%j.err|" \
         -e "s|^#SBATCH --gres=gpu:h100:[0-9]+|#SBATCH --gres=gpu:h100:1|" \
         ${{4:+-e "s|^#SBATCH --time=.*|#SBATCH --time=$4|"}} \
         > "$out"
  echo "  $out -> $(grep '^srun ' "$out")"
}}
queued() {{ squeue -u "$USER" -h -n "$1" -o %i | head -n 1; }}
reason() {{ squeue -u "$USER" -h -n "$1" -o %r | head -n 1; }}
state()  {{ sacct -X -n -u "$USER" --name="$1" -S now-60days -o State 2>/dev/null | tail -n 1 | tr -d ' '; }}

case "${{1:-}}" in
  make)
    T="${{2:?give an existing job script as template}}"
    case "$(basename "$T")" in jobs_c1_*) echo "use one of your own job scripts as template, not a generated jobs_c1_* file"; exit 1;; esac
    n=$(grep -c '^srun ' "$T" || true)
    [ "$n" = 1 ] || {{ echo "template must have exactly one uncommented 'srun' line (has $n)"; exit 1; }}
    echo "template SBATCH lines:"; grep '^#SBATCH' "$T" | sed 's/^/  /'
    if grep -Eq '^#SBATCH (--ntasks|--ntasks-per-node|--gpus|--gpus-per-node|--gpus-per-task)=([2-9]|[1-9][0-9])' "$T"; then
      echo "WARNING: template asks for >1 task/GPU; with gpu:h100:1 set those to 1 as well"
    fi
    # per-frame names for the raw SHARP (frame 0 -> 08:24, 1-10 -> 08:36):
    # NF2 names each series output after the first dataset's file
    mkdir -p {link_dir}
    for f in $(seq -w 0 {last_frame}); do
      if [ "$f" = 00 ]; then s=082400; else s=083600; fi
      for c in Br Bt Bp; do
        src="hmi_obs/hmi.sharp_cea_720s.8229.20220516_${{s}}_TAI.$c.fits"
        [ -f "$src" ] || {{ echo "missing $src"; exit 1; }}
        ln -sfn "../$src" "{link_dir}/frame_$f.$c.fits"
      done
    done
    echo "  {link_dir}/: $(ls {link_dir} | wc -l) links"
    for r in $FIRST; do mk "$r" nf2.extrapolate "$T"; done
    for rd in $SERIES; do mk "${{rd%%:*}}" nf2.extrapolate_series "$T"; done
    mk c1_smoke_f00 nf2.extrapolate "$T" 01:00:00
    mk c1_smoke_series nf2.extrapolate_series "$T" 01:00:00
    ;;
  smoke)
    rm -rf ./c1_smoke_f00 ./c1_smoke_series
    j=$(sbatch --parsable jobs_c1_smoke_f00.sh); echo "c1_smoke_f00: $j"
    k=$(sbatch --parsable --dependency=afterok:$j --kill-on-invalid-dep=yes jobs_c1_smoke_series.sh); echo "c1_smoke_series: $k (after $j)"
    echo "passed when both jobs are COMPLETED:  sacct -X -j $j,$k -o JobName%20,State,Elapsed"
    ;;
  submit)
    ids=""
    for r in $FIRST; do
      j=$(queued "$r")
      if [ -n "$j" ]; then echo "$r: already queued ($j)"
      elif [ "$(state "$r")" = COMPLETED ]; then echo "$r: completed, not resubmitted"; j=done
      else
        j=$(sbatch --parsable "jobs_$r.sh")
        if [ -f "./$r/last.ckpt" ]; then echo "$r: $j (resumes from last.ckpt)"; else echo "$r: $j"; fi
      fi
      ids="$ids $r:$j"
    done
    for rd in $SERIES; do
      r=${{rd%%:*}}; dep=${{rd#*:}}
      dj=""; for x in $ids; do if [ "${{x%%:*}}" = "$dep" ]; then dj=${{x#*:}}; fi; done
      [ -n "$dj" ] || {{ echo "no job id for $dep"; exit 1; }}
      j=$(queued "$r")
      if [ -n "$j" ] && [ "$(reason "$r")" = DependencyNeverSatisfied ]; then
        scancel "$j"; echo "$r: cancelled $j (its first-frame job failed)"; j=""
      fi
      if [ -n "$j" ]; then echo "$r: already queued ($j)"
      elif [ "$(state "$r")" = COMPLETED ]; then echo "$r: completed, not resubmitted"
      elif [ "$dj" = done ]; then j=$(sbatch --parsable "jobs_$r.sh"); echo "$r: $j ($dep completed)"
      else j=$(sbatch --parsable --dependency=afterok:$dj --kill-on-invalid-dep=yes "jobs_$r.sh"); echo "$r: $j (after $dep $dj)"; fi
    done
    ;;
  *) echo "usage: bash $0 make <template_job.sh> | smoke | submit"; exit 1 ;;
esac
"""


def write_config(out_dir, name, scheme, kw, purpose):
    is_series = kw.get("series", False)
    cfg = build(name, scheme, **kw)
    ok = validate(cfg)
    text = header(name, purpose, cfg, is_series) + yaml.dump(
        cfg, Dumper=_NoAliasDumper, sort_keys=False, default_flow_style=None, width=200)
    yaml.safe_load(text)
    out = os.path.join(out_dir, f"{PREFIX}{name}.yaml")
    open(out, "w").write(text)
    print(out)
    return is_series, ok


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("-o", "--out-dir", required=True)
    a = p.parse_args(argv)
    os.makedirs(a.out_dir, exist_ok=True)

    first, series, n_valid = [], {}, 0
    with open(os.path.join(a.out_dir, "campaign_c1.tsv"), "w") as man:
        man.write("run\tentry\tdepends_on\tpurpose\n")
        for name, scheme, kw, purpose in RUNS:
            is_series, ok = write_config(a.out_dir, name, scheme, kw, purpose)
            n_valid += ok
            run = PREFIX + name
            dep = f"{PREFIX}{scheme}_f00" if is_series else ""
            if is_series:
                series[run] = dep
            else:
                first.append(run)
            man.write(f"{run}\t{'nf2.extrapolate_series' if is_series else 'nf2.extrapolate'}"
                      f"\t{dep}\t{purpose}\n")
    for name, scheme, kw, purpose in SMOKE:
        n_valid += write_config(a.out_dir, name, scheme, kw, purpose)[1]

    jobs = JOBS_SH.format(cfg_dir=CFG_DIR, link_dir=LINK_DIR, last_frame=N_FRAMES - 1,
                          first=" ".join(first),
                          series=" ".join(f"{k}:{v}" for k, v in series.items()))
    path = os.path.join(a.out_dir, "c1_jobs.sh")
    open(path, "w").write(jobs)
    os.chmod(path, 0o755)
    n = len(RUNS) + len(SMOKE)
    print(f"{path}\n{len(RUNS)} run configs + {len(SMOKE)} smoke configs"
          + (f", {n_valid}/{n} checked with nf2 normalize_config" if n_valid else
             " (nf2 not importable: normalize_config check skipped)"))


if __name__ == "__main__":
    sys.exit(main())
