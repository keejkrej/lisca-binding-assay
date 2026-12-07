# binding (`lisca-binding-assay`)

CLI tools and analysis scripts for **2D LNP membrane-binding** on LISCA ROI crops:
Spotiflow detection → filter → per-cell counts → figures, plus presentation
asset exporters.

This repo is **analysis only** (movies → \(N(t)\), \(I(t)\), tracks, filters,
Fig. 5 pipeline). Theory + RD simulations →
[`keejkrej/lnpbinding-paper`](https://github.com/keejkrej/lnpbinding-paper)
(`theory-binding.md`, `code/rd-binding/`).

> **3D volumetric particle / membrane workflows** (watershed, `analyze-membrane`,
> multi-z Spotiflow seeds, …) were removed from `main`. They remain on branch
> [`3d`](https://github.com/keejkrej/lisca-binding-assay/tree/3d) if needed.

## Install

```bash
uv sync
```

The `binding` entry point is available in the project virtual environment
(`.venv/bin/binding`).

## Input layout

Most commands expect a LiSCA Workspace whose Image source is a templated image folder
(converted from ND2 or similar), with ROI crops in `roi/`:

```text
workspace/
  Pos0/
    img_channel000_position000_time000000000_z000.tif
    ...
  roi/
    Pos0/
      index.json
      Roi0.tif
      ...
  bbox/
    Pos0.csv
```

Filename pattern: `img_channel{C}_position{P}_time{T}_z{Z}.tif`

## Workflows

### 1. LNP spot counting per cell (2D Spotiflow) — primary

```text
spotiflow --roi-stacks -> filter-spots -> spot-counts -> plot-lnp
```

```bash
DATA=~/data/lisca_review/fig5/20260324_1

binding spotiflow "$DATA" \
  --roi-stacks --all-rois --all-times \
  -p 0 -c 1 \
  --model general --estimate-params \
  -o "$DATA/results/spotiflow"

binding filter-spots "$DATA/results/spotiflow" -o "$DATA/results/filtered" \
  --min-intensity 4000 \
  --min-fwhm 2.0 --max-fwhm 6.0 \
  --min-probability 0.4

binding spot-counts "$DATA/results/filtered" -o "$DATA/results/" \
  --time-interval 40 --cumulative

binding plot-lnp "$DATA" "$DATA/results/spot_counts_position000_channel001.csv" \
  --filtered-dir "$DATA/results/filtered" \
  -o "$DATA/results/fig5_panels.png" \
  -c 1 --roi 2 --time 72 --time-unit min
```

**Time axis:** `spot-counts` stores the Frame index in `time` and the
Timepoint in `time_real` (seconds). `plot-lnp` displays
minutes by default. For subsampled ND2 where every 10th Frame was kept from
a 4 s acquisition, use `--time-interval 40` (the Interval in seconds).

### 2. Square-region intensity Traces

Mean intensity of fixed square regions across Frames (not LiSCA ROIs, not spot counting):

```bash
binding traces DATA -p 0 -c 1 \
  --sizes 8,16,32,64,128 \
  --center-y 128 --center-x 128 \
  --time-map time_map.csv \
  -o traces/

binding show-traces traces/traces_position000_channel001.csv \
  --use-time-real -o traces/traces_position000_channel001.png
```

### 3. Inspect a full-field stack

```bash
binding show DATA -p 0 -c 1 -t 0
```

## Command reference

| Command | Role |
|---|---|
| `spotiflow` | 2D spot detection (ROI batch or single plane) |
| `filter-spots` | Filter Spotiflow CSVs by intensity / size / prob |
| `spot-counts` | Per-cell spot counts over time |
| `plot-lnp` | LNP three-panel figure |
| `traces` | Square-region mean intensity Traces over Frames |
| `show-traces` | Plot intensity Traces |
| `show` | View a raw stack in napari |

## Scripts

| Path | Role |
|------|------|
| `scripts/run_fig5_4s_pipeline.sh` | Full fig5 4 s reanalysis pipeline |
| `scripts/track_spots.py` | Spot tracking / merges |
| `scripts/plot_lnp_early.py` | Fig. 5 layout from experimental traces (not the RD solver) |
| `scripts/export_ppt_binding_clean.py` | PPT-clean Onpattro vs aiLNP movies + plots → `../ailnp-paper/ppt` |
| `scripts/export_binding_assets.py` | Deck binding stills/movies + `kinetics-real.ts` |
| `scripts/rebuild_roi_stacks.py` | Rebuild ROI crops from full-field stacks |
| `scripts/render_figb_movies.py` / `render_merge_movies.py` | Binding / merge movies |

```bash
.venv/bin/python scripts/export_ppt_binding_clean.py --plots-only
# override output dir: AILNP_PPT=/path/to/ppt
```

Theory + RD simulations (√t / Ward–Tordai, unit-cell RD solver, fits) live in
[`keejkrej/lnpbinding-paper`](https://github.com/keejkrej/lnpbinding-paper)
(`theory-binding.md`, `code/rd-binding/`). Do not re-add them here.

## Spotiflow models

| Mode | Default model | Notes |
|---|---|---|
| 2D ROI batch (`--roi-stacks`) | `general` | Point detections; optional `--estimate-params` |
| Single 2D plane | `general` | Full-field single plane |

Multi-z volumetric Spotiflow (`smfish_3d`) lives on branch `3d` only.

## Exploratory unpatterned LNP tracking

Full-field ND2 detection, tracking, annotated movies and intensity-distribution plots are documented in [scripts/exploratory/unpatterned_lnp](scripts/exploratory/unpatterned_lnp/README.md). These dataset-specific scripts preserve the Spotiflow, Picasso and btrack analysis runs; they are separate from the patterned ROI workflow above.

For reviewed cell regions, see [four-metric cell-body traces](scripts/exploratory/unpatterned_lnp/region_traces/README.md) for the non-punctum background measurement and plotting from acquisition timestamps.

## Workspace trace colors

Samples take a technical ink from the zero-based `assay.json` sample order.
The cycle wraps after eight samples. In order, the inks are `#007C9A`,
`#A86400`, `#BA3F2B`, `#007A64`, `#4056A6`, `#64751D`, `#9B426B`,
and `#4D687C`. Individual traces use 35% opacity. The summary uses a 24%
IQR band in the sample ink, an opaque solid median in a darker shade, and
an opaque dashed mean in the ink two positions ahead in the cycle.
