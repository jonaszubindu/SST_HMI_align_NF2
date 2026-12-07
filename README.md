# SST → HMI alignment & NF2 export tool

Modular version of `Align_SST_to_HMI_AIA.ipynb` with two entry points:

* **`run_alignment.py`** — the standard fast path: fully automatic
  per-step alignment, quantitative verification, final Br↔Bln blink.
  No interaction, ~90 s per run.
* **`Align_SST_to_HMI_modular.ipynb`** — the full pipeline cell by
  cell (disambiguation, reprojections, NF2 export, movies), including
  the interactive *manual* alignment mode for complex cases.

All logic lives in the importable package `sst_hmi_align/` (shared by
script and notebook — one implementation), following the layout of the
earlier SST/IRIS/HMI co-alignment project (`claude_proj`).

```
SST_HMI_alignment_tool/
├── run_alignment.py                 ← fast automatic alignment + blink (STiC/NF2 use case)
├── align_chromis.py                 ← SSTRED/CHROMIS cube alignment + AIA overlays
├── Align_SST_to_HMI_modular.ipynb   ← full pipeline driver notebook
├── README.md
├── external/                        ← vendored STiC tools (py2/, utils_fun_disambig)
├── downloads/                       ← HMI SHARP cache (auto-filled via JSOC)
├── output/                          ← exported FITS, gifs, movies
└── sst_hmi_align/
    ├── __init__.py
    ├── config.py           ← AlignConfig: ALL observation settings
    ├── stic_io.py          ← STiC model/profile, CRISP times
    ├── sstred_io.py        ← lazy SSTRED/CHROMIS cube access (memmap)
    ├── field_transform.py  ← disambiguation + LRF (Gary & Hagyard 1989)
    ├── hmi.py              ← JSOC/drms download, map loading, time matching
    ├── aia.py              ← AIA cutout loading, WCS overlays, registration checks
    ├── auto_align.py       ← automatic FOV location (masked NCC) + rotation + refinement
    ├── sst_wcs.py          ← corner offset → helioprojective WCS (per-step)
    ├── reprojection.py     ← HMI↔SST, SST→CEA (+ coverage masks)
    ├── export.py           ← NF2 FITS export, masked HMI, 3D cubes
    └── viz.py              ← plotly overlay, blinks, movies, quick looks
```

## Quick start

```bash
conda activate sunpy_env
python run_alignment.py                    # align + verify + interactive blink
python run_alignment.py --frame 3 --height 36
python run_alignment.py --verify-all       # residual table for every frame
python run_alignment.py --save             # headless; writes output/alignment_blink.gif
```

The script prints the per-step anchors (with correlation scores), a
continuum-residual table checked against a 0.15 px threshold
(`OK` / `CHECK ALIGNMENT`), and the Bln-vs-Br residual, then blinks the
Bln patch over HMI Br in a window around the SST footprint. It reads
only the data slices it needs (lazy netCDF4 — no sparsetools, no full
9 GB profile load).

For a **new observation** edit the `CFG` block at the top of
`run_alignment.py` (or the identical `AlignConfig(...)` cell in the
notebook): dates, AR number, paths, plate scales, disambiguation
angles B/L/P, export heights. In auto mode no manual step is needed;
the manual slider/blink mode remains available in the notebook
(`AUTO_ALIGN = False`).

## Old notebook cell → new function

| Original cell(s) | What it did | Now |
|---|---|---|
| 0–1 | sys.path setup, load STiC model/profile | `AlignConfig.setup_paths`, `stic_io.load_model/load_profile` |
| 2 | disambiguation + LRF transform + plots | `field_transform.to_local_reference_frame`, `viz.plot_field_maps/plot_ln_ho` |
| 3 | drms SHARP download with cache check | `hmi.download_sharp` |
| 4 | FITS → rotated sunpy maps, crisp times | `hmi.load_segment_maps`, `stic_io.load_crisp_times` |
| 5 | manual alignment: plotly sliders + blink | `viz.interactive_overlay`, `viz.blink_arrays`, `AlignConfig.manual_offsets` — or `auto_align.find_sst_offset` (see below) |
| 6–7, 10 | offset → world corners → SST WCS/maps | `sst_wcs.fov_corner_coords / reference_coord / build_sst_maps` |
| 10 (2nd half) | HMI → SST reprojection | `reprojection.reproject_hmi_to_sst` |
| 11–14, 18, 30 | blink/movie verification | `viz.blink_maps`, `viz.make_wcs_movie`, `viz.make_overlay_wcs_movie` |
| 15–16 | SST → CEA (+ mask at native res) | `reprojection.reproject_map_to_cea / reproject_series_to_cea` |
| 20 | per-frame/height Bln/Bho/azi export loop | `export.export_disambiguated_frame` |
| 21 | MapSequence → single 3D FITS + TIMES table | `export.save_mapsequence_as_single_fits` |
| 22–24 | mask HMI CEA Br/Bt/Bp, save | `export.apply_mask_to_map` |

## Bugs fixed during modularisation

1. **Accumulating time list** — `get_closest_hmi_time` appended to a
   *global* `ts` list on every call, so the parsed HMI time array grew
   with each loop iteration (correct result, but O(N²) and fragile).
   Times are now parsed once with `hmi.parse_tai_times`.
2. **HDU-order segment selection** — cell 4 built continuum maps by
   taking every 7th HDU of the download list; `hmi.load_segment_maps`
   selects files by segment name instead.
3. **3D data into `make_fitswcs_header`/`Map`** — cell 20's
   `create_map(mode="single")` passed a `(1, ny, nx)` cube; the export
   now always builds per-frame 2D maps.
4. Variable shadowing (`scale` reused for both the time scale string
   and the WCS pixel scale) removed.
5. **Half-pixel extent in the manual blink** — the quick-look overlay
   drew HMI with `extent=[x, x+n/sf]`, but imshow extents address pixel
   *edges* while the corner convention addresses pixel *centers*: the
   HMI layer sat half an HMI pixel (~0.25") up/right. Display-only
   (the WCS pipeline never used this math); fixed in the notebook cell.

## Azimuth disambiguation options and the NF2 azimuth convention

`field_transform.to_local_reference_frame(model, cfg, method=...)`
(notebook: `DISAMBIG_METHOD` in section 2, HMI option runs in 7b):

| method | what it does | vs HMI, 2022-05-16 frame 0, ltau idx 20 (aligned / reversed) |
|---|---|---|
| `"legacy"` | original notebook, bit for bit. Compares STiC `azi` (radians) with a potential-field reference in **degrees** against a π/2 threshold → flips ~99 % of pixels, i.e. effectively raw azimuth + 180° everywhere | 70 % / 2 % |
| `"potential"` | the same potential-field method with consistent units and a wrapped angle difference | 57 % / 11 % |
| `"hmi"` | each pixel takes `azi` or `azi + π`, whichever is closer to the HMI SHARP CEA vector field mapped into the SST image frame; weak-HMI pixels (< `min_hmi_bh`, default 100 G) keep the legacy choice | 73 % / 0 % |

The degree/radian mix-up comes from adapting ISPy's
`inv/disambiguation.py` (all degrees, threshold 90°) to STiC's radian
azimuth: `utils_fun_disambig.get_acute_angle` got a π/2 default, while
some notebooks kept the `*180/π` on the reference.

**NF2 convention.** NF2's `los_trv_azi` loader (v0.3 and v0.4.x, all
branches checked) loads `π − azi` and uses `B_x = B_trv sin(·)`,
`B_y = B_trv cos(·)`. Our `BHazi` means `B_x = −B_trv sin`,
`B_y = +B_trv cos`, so NF2 reads a plain `BHazi` file with **every SST
horizontal vector reversed** relative to SHARP (measured: 70 % of
strong-field pixels opposite to HMI for the v02 NF2 input files).
`to_local_reference_frame` therefore also returns `BHazi_nf2 =
(BHazi + π) mod 2π`; the notebook exports that by default. Azimuths
are now reprojected as (cos, sin) pairs — the old direct reprojection
averaged angles across the 0/2π wrap into reversed values (~0.2 % of
pixels).

**NF2 settings: pre-disambiguated input, `ambiguous: false`.** The
180° ambiguity lives in the line-of-sight frame: the measurement fixes
B_LOS and the *axis* of the image-plane transverse field, and the two
allowed solutions differ by flipping that transverse component. Off
disk centre they differ in **all** local components (2022-05-16 at
34.7°: median |ΔB_z| ≈ 400 G where B_trv > 300 G). NF2's Cartesian
`ambiguous: true` mode only flips the local horizontal field with B_z
fixed — exact only at disk centre — and NF2 has per-pixel LOS
transforms only in spherical geometry. So the ambiguity is resolved
*before* NF2 (pipeline `method="hmi"` or `tools/disambiguate_hmi.py`)
and the configs use `ambiguous_azimuth: false` / `ambiguous: false`
with the `*_BHazi_nf2_*` files.

**Gary & Hagyard matrix.** `utils_fun_disambig.prep_transformation_grid_matrices`
reproduces an independent sunpy-based transform exactly for B0 = 0 and
P = 0, but is not a rotation otherwise (max |RRᵀ − I| = 0.045 at
B0 = −2.53°, 0.086 at P = 3°). `lrf_matrix()` refuses non-zero B0 / P;
for 2022-05-16 the B0 = 0 simplification costs < 1.5° (tilt 0.21°,
azimuth spin −1.34°).

### Fixing existing exports and NF2 configs (`tools/`)

* `tools/disambiguate_hmi.py` — re-disambiguates existing exports
  (`*_BHln_` / `*_BHho_` / `*_BHazi(_nf2)_`) against the raw SHARP CEA
  vector field: per pixel back to the LOS frame with the export's G&H
  matrix, build the second allowed solution, keep the one closer to HMI,
  write all three quantities (+ `DISAMB='HMI'`, HISTORY) to a new
  folder. Verified on frame 0 / ltau 20: 8 % of strong-field pixels
  flipped, vs HMI 68 %/3 % → 71 %/0 % (aligned/reversed), idempotent,
  98.9 % same direction as the pipeline's `"hmi"` method from raw STiC.
  Needs the *unmasked* SHARP; cannot repair the ~0.2 % old wrap pixels.
* `tools/fix_azi_for_nf2.py` — standalone (numpy + astropy), runs on
  the cluster. Writes `*_BHazi_nf2_*` (or `*_azi_nf2_*`) next to every
  `*_BHazi_*` / `*_azi_*` export: `(azi + π) mod 2π`, NaNs kept,
  header `AZICONV='NF2'`, originals never modified, each output
  verified, refuses non-radian data. `--dry-run`, `-r`, `--overwrite`.
  Converts the convention only — it does not change the disambiguation.
* `tools/make_disambiguated_config.py` — turns an SST NF2 config into
  its pre-disambiguated-input version (`ambiguous_azimuth` /
  `ambiguous: false`, `B_azi` → `_nf2_`, SST folder → `sst_obs_hmi`,
  `_disambiguated` run paths, tabs fixed); refuses configs using the old
  line-of-sight `*_azi_` exports. Validated with NF2 v0.4.3's
  `normalize_config` and a semantic diff against the originals. The
  hand-finished run configs (learned heights, masked-SHARP scheme) live
  in `nf2_configs/disambiguated/` (not versioned).
* `tools/check_nf2_inputs.py` — preflight: input files exist, azimuth
  convention/disambiguation headers, ambiguity flags, `meta_path`
  checkpoints, and `Mm_per_pixel` vs the FITS pixel size (> 2 % off is a
  problem).
* `tools/check_nf2_geometry.py` — loads the boundaries of a config with
  the *installed* NF2's own dataset classes and compares the SST position
  with the FITS WCS (offset in HMI px), prints each layer's height in
  true Mm and the masked-SHARP hole coverage. Needs ~8 GB RAM.
* `tools/make_nf2_campaign.py` — writes the harmonized campaign `c1`
  (16 configs: HMI-only/1/1.5/2/3-slice ladder at 08:28 + series, and
  physics sensitivity runs at 08:37:37, plus a 2-config smoke test) and
  `c1_jobs.sh`: `make <template>` builds the Slurm scripts from an
  existing job script, `smoke` runs a ~10 min end-to-end test, `submit`
  queues everything with `afterok` dependencies and is safe to re-run
  (skips queued and COMPLETED runs, resubmits timed-out ones — NF2
  resumes from `last.ckpt`). `--campaign c2` writes the reruns (see
  below) into `nf2_c2/` with `c2_jobs.sh`.
* `tools/export_me_wfa.py`, `tools/check_sst_layers.py` — NF2 layers
  from Milne-Eddington and weak-field maps (campaigns c3 – c6) and their
  comparison with HMI, see "Campaigns c3 – c6" below.
* `tools/crop_sst_window.py` — cuts the SST exports to the window the
  campaign reads (~6 MB instead of ~590 MB per file) for local checks.
* `tools/nf2_quality.py`, `tools/nf2_quality_table.py` — quality checks
  of finished runs from the `.nf2` files: fit per SST layer, smallest
  reproduced scale, learned heights, HMI fit, layers the run was not
  trained on, θ_J per height band, and a PASS/FAIL line per run against
  the acceptance limits in `nf2_quality_table.py`.

### Campaign c2 (reruns after the c1 quality checks)

What the c1 checks showed and what c2 changes:

| c1 finding | c2 setting |
|---|---|
| chromospheric layer went to whatever upper limit it was given (1.6 Mm, 2.9 of 3.0 Mm) | layer 20 (log τ −4.39) learned in 0.5–1.0 Mm, start 0.7; FALC: log τ −4 / −4.39 / −4.5 / −5 lie 0.60 / 0.69 / 0.72 / 1.00 Mm above log τ +0.19. Control with the layer fixed at 0.7 Mm |
| θ_J 35–50° with force-free weight 1e-3, fit too poor with 1e-2 | baseline 3e-3; 1e-3 and 1e-2 repeated at 08:37:37 with the new heights |
| series drifted away from HMI and from force-freeness (SST 5.0, potential boundary 1.0) | series use the first-frame weights (SST 1.0, potential boundary 10); from-scratch controls at frames 5 and 10 |
| middle layer (36): 77 % of its variance is a fixed mix of layers 58 and 20, NF2 could not place it in height, it raised θ_J | left out of the baseline (2slice), used as an independent test (`heldout` in the quality check); one control run keeps it in 0.25–0.5 Mm |
| 1.5slice (HMI photosphere + SST chromosphere) | dropped |

The STiC profiles are two straight lines in log τ for B∥ and B⊥ (nodes
at log τ −6.8, −2.46, +2.0) and one straight line for the azimuth, so
the three exported layers already hold everything the inversion
returned; further height cuts would be exact linear combinations.

### Campaigns c3 – c6: Milne-Eddington + weak-field layers

At HMI resolution the STiC field is the outlier: at log τ +0.19 its
vertical field is 0.73× HMI's and its horizontal field 0.63×, with 15 %
of the strong pixels pointing more than 90° away from HMI (frame 0); at
log τ −4.39 its line-of-sight field is 0.2× the weak-field value. The
Milne-Eddington maps agree with HMI (table below). c3 – c6 therefore use
other SST layers, with the settings of c2:

| layer | source | height |
|---|---|---|
| `me` | Milne-Eddington, Fe I 6302 | z = 0, with HMI |
| `wfam` | weak field, Ca II 8542 core (neural-field version, wing mask), only where the field stands out of the noise | learned in 0.5–1.0 Mm, start 0.7 (log τ −4 … −5) |
| `wfa` | the same, complete map (control run `2slice_f00_wfafull`) | as `wfam` |

| campaign | series | frames | ME maps | inputs | runs |
|---|---|---|---|---|---|
| c3 | 08:28:39 – 08:37:37 | 11 | `me_invert.py` scans (full field of view, registered) | `sst_mewfa/` | 12, superseded by c4 |
| c4 | 08:28:39 – 08:37:37 | 11 | pyMilne maps of the STiC pre-processing | `sst_mewfa2/` | 12 |
| c5 | 08:39:25 – 08:48:24 | 20 | same | `sst_mewfa2/` | 6 |
| c6 | 12:19:48, 12:21:42 | 2 | same | `sst_mewfa2/` | 6 |

c4 – c6 use one inversion for all three series: the pyMilne maps
`Milne_out/modelout_prepped_dataobs_<series>_*_FRAME_<k>.fits`
((400, 400, 9): B, inclination, azimuth, …), which are already on the
weak-field grid, so no registration is needed (`--me-grid`). Against the
`me_invert.py` maps at 08:28: B_los correlation 0.987 (slope 0.87),
B_trv ratio 1.02, azimuth offset −0.5°, same grid within 0.25 px.

Layers averaged to the HMI pixels against the SHARP field
(`tools/check_sst_layers.py`, median over the frames; Bh and direction
for HMI |B| > 300 G):

| | layer | corr x/y/z | Bz slope | Bh ratio | direction | > 90° apart |
|---|---|---|---|---|---|---|
| 08:28 (c3 maps) | `me` | 0.83/0.94/0.94 | 1.14 | 0.92 | | 4.7 % |
| 08:28 | `me` | 0.86/0.94/0.94 | 1.07 | 1.00 | 11° | 3.4 % |
| | `wfam` | 0.55/0.79/0.77 | 0.56 | 1.21 | 24° | 4.8 % |
| 08:39 | `me` | 0.85/0.95/0.94 | 1.06 | 0.99 | 10° | 3.9 % |
| | `wfam` | 0.52/0.76/0.75 | 0.55 | 1.19 | 23° | 5.4 % |
| 12:16 | `me` | 0.88/0.94/0.94 | 1.02 | 1.00 | 12° | 5.5 % |
| | `wfam` | 0.70/0.32/0.80 | 0.66 | 1.19 | 35° | 23.4 % |

The weak-field transverse field has a floor of 620–690 G (its median
where the photosphere has no field), which also leaks into the local
vertical component at μ = 0.83. `wfam` keeps the connected region where
the series-median of the smoothed transverse or line-of-sight field
exceeds 1.3× that level (23 % of the field of view at 08:28, 26 % at
08:39, 13 % at 12:16; one mask per series); NF2 drops the NaN pixels.
Nothing is rescaled.

The floor is not only noise: in pixels without photospheric field the
weak-field azimuth has a preferred direction, 118–137° in both morning
series and 177–11° at 12:16 (coherence 0.2–0.55). At 12:16 the
weak-field azimuth also agrees much less with the ME azimuth (coherence
0.26–0.31 instead of 0.55–0.60, same sense, no offset) and with HMI
(table). The 12:16 chromospheric direction is therefore the least
certain input; the `1slice` runs of c6 do not use it.

```
M=output/me_wfa/Milne_out/modelout_prepped_dataobs
W=output/me_wfa/neuralfield_wfa_out_mask2/wfa_obs
S=pixel_sel_FULL_FOV_no_CHROMIS_FULL_LEN_RECALIBRATED_FRAME
python tools/export_me_wfa.py --tag obs_0828 --me-grid "${M}_0828_${S}_{frame}.fits" \
    --wfa "${W}_0828_${S}_{frame}_mask2.fits" --times-file output/me_wfa/crisp_times_array_0828.npz \
    --window 2190 3262 6776 8098 --out-dir output/nf2_me_wfa/sst_mewfa2
python tools/export_me_wfa.py --tag obs_0839 --me-grid "${M}_0839_${S}_{frame}.fits" \
    --wfa "${W}_0839_${S}_{frame}_mask2.fits" --times-file output/me_wfa/crisp_times_array_0839.npz \
    --window auto --out-dir output/nf2_me_wfa/sst_mewfa2
python tools/export_me_wfa.py --tag obs_1216 --me-grid "${M}_1216_${S}_{frame}.fits" \
    --wfa "${W}_1216_${S}_{frame}_mask2.fits" --times-file output/me_wfa/crisp_times_array_1216.npz \
    --window auto --l-angle -29.7 --out-dir output/nf2_me_wfa/sst_mewfa2
python tools/check_sst_layers.py output/nf2_me_wfa/sst_mewfa2/obs_0839_layers.json --hmi downloads
python tools/make_nf2_campaign.py --campaign c5 -o nf2_configs/campaign_c5      # c4, c6 alike
```

`export_me_wfa.py` puts the ME maps on the weak-field grid (`--me-grid`:
already there; `--me-dir`: registers the `me_invert.py` full field of
view, 0828: scale 0.7796, rotation 0.25°), aligns that grid to HMI
(residual ≤ 0.13 px in all three series), resolves the ambiguity of both
layers against HMI, rotates to the local frame and writes the campaign
window directly (6 MB per file, no `slice` in the configs), the SHARP
maps with the footprint cut out and `<tag>_layers.json`, from which the
generator takes frame times, HMI steps and file names. The local-frame
matrix needs the longitude of the field of view (`--l-angle`, default
−32.0 for the morning; the tool stops and names the value if it is more
than 0.5° off, 12:16: −29.7). SHARP steps: 08:28 series 08:24 / 08:36,
08:39 series 08:36 (frames 0–4) / 08:48, 12:16 series 12:24.

ME and weak-field azimuths follow the STiC convention (checked against
the STiC azimuth). Against HMI the ME axis is rotated by +2.5°, STiC's
by −1°, the weak field's by ±2.5°: within the accuracy of the reference,
not corrected.

On the cluster, per campaign and in this order: `bash nf2_cN/cN_jobs.sh
make <template>` (writes the job scripts and the `hmi_frames_<series>/`
links), `python check_nf2_inputs.py nf2_cN/*.yaml`, `bash
nf2_cN/cN_jobs.sh smoke`, `bash nf2_cN/cN_jobs.sh submit`. `hmi_obs/`
must hold the raw SHARP Br/Bt/Bp of every step used (08:24, 08:36, 08:48,
12:24). Quality checks after the runs: `nf2_quality.py ... --crops
output/nf2_me_wfa --hmi <folder with those raw SHARP files> --layers
output/nf2_me_wfa/sst_mewfa2/<tag>_layers.json`.

Not corrected: the chromospheric layer is seen 34° from the vertical, so
a structure at 0.7 Mm appears 0.5 Mm (0.65") limbward of its footpoint.

### NF2 dataset order and SST window

NF2 takes the potential top/side boundary, the grid scale and (in series
runs) the name of every step's output file from the **first** entry of
`data.boundaries`. With an SST layer first (as in the earlier configs)
the potential boundary is computed from the SST footprint alone, on the
74-million-pixel export grid with zeros outside the footprint: wrong
(the rest of the active region is ignored) and very expensive. The
campaign configs therefore

* put the complete, unmasked SHARP first (`sharp_full`, no loss attached,
  when the fitted SHARP is the masked one),
* give that dataset one link name per frame in series runs
  (`hmi_obs_frames/frame_NN.*`, created by `c1_jobs.sh make`), because
  frames 1-10 share one SHARP file and would otherwise overwrite each
  other's output,
* read the SST layers through a `slice` window around the footprint plus
  `coordinate_center` (NF2 centres each dataset on its own array).

`check_nf2_inputs.py` flags finite pixels outside a window and repeated
first-dataset file names.

### NF2 pixel scale (`Mm_per_pixel`)

The exports sit on the SHARP CEA grid (0.03° = 0.3644 Mm) or on a
13.333× subdivision of it with the same outer edges (0.02733 Mm). The
earlier configs used 0.6667 / 0.05 Mm: the right ratio, so the SST still
lands on SHARP to within 0.005 HMI px (checked with NF2 v0.4.3's loader,
which centres every dataset on its array centre). But NF2 converts every
height given in Mm with this scale, so layer heights, height ranges and
`z_range` ended up at 0.55× the intended physical value (an `z: 0.8` layer
sat at 0.44 Mm), and output lengths/heights must be multiplied by 0.547.
An NF2 *without* per-dataset centring would shift the SST by +0.46 HMI px
in x and y (pixel centre 0 of both grids at coordinate 0) — check the
installed version with `check_nf2_geometry.py`.

## Quirks preserved on purpose (flagged, please verify once)

- **Azimuth units in `build_b_vector`** — resolved: STiC stores `azi`
  in radians (0…π, verified on the 0828 model; `sparsetools` does not
  convert), so `sin(-Bazi)` / `cos(Bazi)` without `deg2rad` is
  correct. The unit problem was in the disambiguation step instead
  (see "Azimuth disambiguation options" above).
- **Corner-extent axis order**: the notebook used `shape[1]` (ny) for
  the x-extent and `shape[2]` (nx) for the y-extent of the FOV corners.
  Harmless for the (square) 0828 FOV; the notebook calls
  `fov_corner_coords(nx_ext=ny, ny_ext=nx)` to reproduce it, with a
  comment at the call site.
- SST frame headers are stamped with the *nearest HMI time*
  (`snap_to_times=hmi_times`), exactly as the notebook did — HMI does
  not evolve between its 12-min steps, so SST frames are glued to the
  HMI timestamps rather than differentially rotated within a step.

## Geometry consistency (changed vs. the original notebook)

The original hard-coded `hmi_times[0]` as the export reference time
while the verification maps used the first CRISP time — harmless there
because masks and data were rebuilt together, but split into modules it
produced a ~0.7" (≈2 CEA px) differential-rotation offset between mask
and exported data. Now: the manual-alignment reference coordinate is
declared at `hmi_times[0]` (the map it was measured on), and
`export.export_disambiguated_frame(template_map=...)` reuses the exact
WCS of the continuum SST map of the same frame, so masks and exported
quantities share their geometry by construction.

## Automatic alignment mode

`auto_align.find_sst_offset(hmi_data, sst_image, cfg.scale_factor)`
replaces the manual slider/blink step (toggle `AUTO_ALIGN` in notebook
section 4). Ported from the SST/IRIS/HMI co-alignment pipeline
(claude_proj `utils/image_align.py`), reduced to the translation-only
problem here (known plate scale, north-up maps):

1. anti-alias the SST continuum image and resample it to the HMI plate
   scale (pixel-edge `zoom` convention — the default endpoint-aligned
   mode has a systematic ~1 px scale error over the template);
2. masked normalised cross-correlation (Padfield 2012) of the template
   over the full HMI cutout, restricted to fully-overlapping
   placements, with parabolic sub-pixel refinement;
3. second pass: crop the reference to the coarse match and
   re-normalise over that common region — without this, a sunspot
   filling different fractions of the two images clips at different
   percentile levels and biases the peak by ~1 px;
4. returns the HMI pixel of the SST lower-left corner + a Pearson
   score (> 0.5 solid, < 0.2 unreliable); after refinement the per-step
   results feed `sst_wcs.build_sst_maps_per_step` directly (equivalent
   fudge factors are printed for bookkeeping / comparison with
   hand-tuned values).

Verified on synthetic scenes: recovery to ≤ 0.01 HMI px (clean),
~0.1 px with NaN borders; optional `search_flips=True` detects flipped
data orientation (warning only — the pipeline assumes north-up).
Correlate the SST frame *closest in time* to the HMI reference; any
time mismatch puts solar rotation straight into the offset.

`refine_offset_wcs` (called after `find_sst_offset` in the notebook)
closes the loop: it builds the SST map from the current corner
**through the pipeline's own construction** (`fov_corner_coords` →
`reference_coord` → `build_sst_map`), reprojects it back onto the HMI
grid, measures the residual with `residual_shift`, corrects the corner
and iterates. This nulls the ~0.3–0.5 px sub-pixel systematic that
accumulates between the template-correlation measurement and the
corner→WCS conventions (measured end-to-end on real data: continuum
residual on the CEA grid −0.63 px → +0.06 px). Hard-won lesson: the
loop must be closed through the *same* map construction the pipeline
uses — closing it through a map built in the HMI map's SDO frame
instead of the pipeline's Earth/T_OBS frame left a uniform ~0.25 px
shift imprinted on every pipeline product.

**Per-step anchoring**: propagating a single alignment anchor across
HMI time steps with `propagate_with_solar_surface` relies on a
differential-rotation model. Measured with HMI-only data (CCD 08:24
propagated onto the CEA 08:36 grid), the model misses the region's
actual 12-min motion by ~0.36 native px, and the pipeline inherited
~0.6 px on every frame paired with the non-anchor step. In auto mode
the notebook therefore aligns *each HMI step independently*
(`sst_wcs.build_sst_maps_per_step`) — the measurement replaces the
model, and all frames verify at ≤0.08 px.

**Geometry consistency guarantee**: the alignment is measured once per
HMI step *before* any map is built; `build_sst_maps_per_step` is the
only place WCS headers are created, and every downstream product
(masks, Bln/Bho/azi exports via `template_map=`, masked Br/Bt/Bp,
movies, blinks) is a pure consumer of those headers. In auto mode the
fudge factors are bookkeeping/display only — to impose your own
offsets use `AUTO_ALIGN = False` in the notebook, where the fudges
become the single geometry source through the same construction path.

**Alignment error budget** (measured on the 2022-05-16 data): plotting
via `viz.blink_overlay`/autoalign is exact to ~0.002 px (verified at
the rendered-pixel level with real data); mask hole vs data patch
agree to ~0.05 px; per-step continuum alignment is good to ~0.08
native CEA px on all frames; the *remaining* ~0.5 px (~0.25") apparent
offset between SST Bln and HMI Br when blinking is physical —
line-of-sight vs radial field components at μ≈0.83 plus
formation-height differences displace the apparent magnetic structures
even under perfect geometric alignment. On top of that, blinking a
0.16"-sharp SST image against ~1"-resolution HMI *reads* as an extra
0.5–1 px shift (blurred-edge perception); the PSF-matched (downsampled)
comparison and the rendered-pixel cross-correlation both show the
layers are coincident.

## SSTRED/CHROMIS cubes + AIA (`align_chromis.py`)

Extends the tool to SSTRED 'corrected' image cubes (tabular WCS,
nominal pointing only — measured up to ~70" off — and a derotated FOV
that is a *rotated rectangle* inside NaN padding) and to AIA:

1. **Rotation-aware auto-alignment.** `auto_align` gained
   `rotate_image` (canonical rotation for aligner + consumers),
   `estimate_rotation_candidates` (rectangle tilt from the NaN
   footprint — the 90°-ambiguous *chip* angle; the sky angle can sit
   >10° away due to the parallactic offset), a coarse score scan, and
   `refine_rotation`: the fine angle comes from a parabola through the
   *inscribed-circle* NCC score averaged over several frames. The
   circle crop is essential — with the full diamond footprint the
   score is biased by the angle-dependent valid-pixel population;
   cropped, two independent estimates agree to ~0.3-0.5°.
2. **Anchor + per-scan drift.** The anchor scan (nearest an
   `hmi.ic_45s` continuum frame, downloaded at 3-min cadence) is
   aligned with the standard corner + closed-loop refinement;
   remaining scans get their pointing drift (measured in-cube by
   cross-correlation — 'corrected' cubes keep ~0.1"/min telescope
   drift) as per-scan CRVAL offsets.
3. **Alignment saved as JSON** (`output_20260603/alignment_*.json`):
   rotation, anchor WCS header, per-scan offsets and times.
   `align_chromis.scan_map(align, scan, wav)` rebuilds an aligned
   sunpy Map for any scan/wavelength on demand — the 13-20 GB cubes
   are never rewritten.
4. **AIA through the WCS.** SST is anchored to HMI; AIA shares the SDO
   master pointing, so overlays on any AIA channel follow from the
   coordinate objects alone (no separate alignment step). The residual
   HMI↔AIA co-registration is *measured* per dataset
   (`aia.hmi_aia_registration`, |B| vs 1600/1700; EUV inherits the
   same pointing) so the "unambiguous" claim is checked, not assumed;
   `aia.refine_vs_aia` + `aia.shift_map` exist as an optional separate
   step when sub-AIA-pixel registration against one channel matters.

**⚠ Free HMI search has two failure modes — chain from an anchor.**
Measured on the 2026-06-03 data: (i) *90°-family pseudo-matches* — at
HMI resolution a roughly round sunspot plus scattered pores matched at
a 90°-rotated orientation with a "solid-looking" score (wrong vs right
family indistinguishable on the HMI side, 0.66 vs 0.89 when checked
SST-against-SST at native resolution); three of four cubes initially
locked into the wrong family. (ii) *Pseudo-locks outside the crop* —
the ic search window is built around the cube's nominal WCS-TAB
pointing, which was up to ~70" off; when the true position falls
outside, the solver picks the best available lookalike elsewhere in
the AR complex (caught by a ~120" cross-cube inconsistency).

The robust procedure, built into the script: align ONE cube freely,
**validate its orientation visually** (light-bridge / pore
constellation), then align every other cube with
`align_chromis.py --cube <path> --anchor-json alignments/<anchor>.json`
— rotation and position are then measured SST-against-SST at native
resolution against the validated anchor (immune to both failure
modes), and HMI only polishes the final sub-pixel. Cubes of one series
agree to ~0.3° this way; a cube reduced with a different SSTRED
`direction` shows up as a genuinely different angle (here +33.9° vs
+143° for the others). `--rotation <deg>` alone fixes just the angle.

## Requirements

Python ≥ 3.10, `numpy`, `astropy`, `sunpy`, `drms`, `reproject`,
`matplotlib`, `plotly`, `tqdm`, `netCDF4`, `pillow` (gif export).
Locally: the `sunpy_env` conda environment has everything; the big
STiC `.nc` files live in `~/Desktop/stic_tools/`. The STiC tools
(`sparsetools`, `utils_fun_disambig`) are vendored in `external/` and
put on `sys.path` by `AlignConfig.setup_paths()`; `run_alignment.py`
reads the netCDF files directly and does not need `sparsetools` at
all.
