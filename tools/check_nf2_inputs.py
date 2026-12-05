#!/usr/bin/env python
"""
check_nf2_inputs.py
===================
Preflight check for NF2 configs, run from the NF2 run directory (paths in
the configs are relative to it):

* every FITS file referenced by a boundary / validation dataset exists
* SST azimuth files are in the NF2 convention (header AZICONV = 'NF2')
  and, if disambiguated with disambiguate_hmi.py, carry DISAMB = 'HMI'
* los_trv_azi datasets and boundary_los_trv_azi losses use the expected
  ambiguity flags (default: false, i.e. pre-disambiguated input)
* series runs: the meta_path checkpoint exists (or will be produced by a
  first-frame config in the same check, which is then reported as
  "run first")

Needs pyyaml + astropy.

Usage
-----
    python check_nf2_inputs.py configs/*.yaml
    python check_nf2_inputs.py run.yaml --expect-ambiguous true
"""

import argparse
import os
import sys

import yaml
from astropy.io import fits

FILE_KEYS = ("B_azi", "B_los", "B_trv", "Bp", "Bt", "Br", "Bp_err", "Bt_err", "Br_err")


def iter_file_entries(ds):
    """Yield (key, path) for every file referenced by one dataset config."""
    for block in ("fits_path", "files", "error_path", "errors"):
        val = ds.get(block)
        entries = val if isinstance(val, list) else [val] if isinstance(val, dict) else []
        for e in entries:
            for k, v in e.items():
                if k in FILE_KEYS and isinstance(v, str):
                    yield k, v


def header_of(path):
    with fits.open(path, memmap=True) as h:
        i = next((i for i, x in enumerate(h) if x.data is not None), 0)
        return h[i].header


def check(cfg_path, expect_amb, produced_runs):
    cfg = yaml.safe_load(open(cfg_path))
    problems, notes, n_files = [], [], 0
    data = cfg.get("data", {})
    datasets = list(data.get("boundaries", [])) + list(data.get("validation", []))

    for ds in datasets:
        if ds.get("type") == "los_trv_azi" and ds.get("ambiguous_azimuth", False) != expect_amb:
            problems.append(f"{ds.get('id')}: ambiguous_azimuth = {ds.get('ambiguous_azimuth')}")
        for key, path in iter_file_entries(ds):
            n_files += 1
            if not os.path.exists(path):
                problems.append(f"missing: {path}")
                continue
            if key == "B_azi":
                h = header_of(path)
                if str(h.get("AZICONV", "")).upper() != "NF2":
                    problems.append(f"azimuth not in NF2 convention (no AZICONV='NF2'): {path}")
                if str(h.get("DISAMB", "")).upper() != "HMI":
                    notes.append(f"azimuth not HMI-disambiguated (no DISAMB='HMI'): {os.path.basename(path)}")

    for loss in cfg.get("losses", []):
        if loss.get("type") == "boundary_los_trv_azi" and loss.get("ambiguous", False) != expect_amb:
            problems.append(f"loss {loss.get('name')}: ambiguous = {loss.get('ambiguous')}")

    meta = cfg.get("meta_path")
    if meta and not os.path.exists(meta):
        run_dir = os.path.normpath(os.path.dirname(meta))
        if run_dir in produced_runs:
            notes.append(f"run first: {produced_runs[run_dir]} (produces {meta})")
        else:
            problems.append(f"meta_path checkpoint missing: {meta}")
    return problems, notes, n_files


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("configs", nargs="+")
    p.add_argument("--expect-ambiguous", choices=("true", "false"), default="false")
    a = p.parse_args(argv)
    expect = a.expect_ambiguous == "true"

    produced = {}
    for c in a.configs:
        run = yaml.safe_load(open(c)).get("path")
        if run:
            produced[os.path.normpath(run)] = os.path.basename(c)

    bad = 0
    for c in a.configs:
        problems, notes, n = check(c, expect, produced)
        status = "OK  " if not problems else "FAIL"
        bad += bool(problems)
        print(f"{status} {os.path.basename(c)} ({n} files)")
        for x in problems:
            print(f"     PROBLEM: {x}")
        for x in sorted(set(notes)):
            print(f"     note: {x}")
    print(f"\n{len(a.configs) - bad}/{len(a.configs)} configs ready")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
