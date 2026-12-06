# Four-metric cell-body traces

Use these commands with reviewed cell-region masks, punctum detections, and per-region traces. The scripts use the binding assay's Python dependencies. Run the existing full-field workflow for [Spotiflow detection](../README.md) before constructing the trace table.

## Add non-punctum fluorescence

Prepare one fluorescence channel of raw, single-plane TIFFs per recording. Name the files `0.tif`, `1.tif`, and so on using the zero-based acquisition frame. Supply integer label TIFFs with the same dimensions, with 0 for background and positive IDs for the regions. Name each label TIFF by its reference frame, such as `180.tif`. For a static mask, use `0.tif`.

From this directory, run the following command using the repository Python environment.

```sh
python background.py run_traces.csv --frames raw_tiffs --labels label_tiffs \
  --detections detections.csv.gz --shifts frame_qc.csv --output run_four_metrics.csv
```

The detection CSV needs `frame,x_raw,y_raw` in original image pixels. The trace CSV needs `recording,frame,cell_id` and optionally `mask_reference_frame`. The latter selects one reviewed label image per acquisition frame. With no reference-frame column, the static mask is used. Supply a shift CSV with `frame,shift_x_px,shift_y_px` when the labels are in drift-corrected reference coordinates. The shifts map raw coordinates into the reference coordinates. Omit the option for masks in raw coordinates.

The metric is the median raw fluorescence in each region after excluding 8-pixel disks around all detected puncta in the same frame and channel. The CSV adds `background_median_adu`, `background_n_pixels`, and `region_n_observed_pixels`. The metric includes diffuse fluorescence, unresolved signal, and the camera offset. Sample counts help distinguish an empty measurement from a low background.

## Make the dated plots

Use one channel per plot. For successive recordings of the same field, combine their four-metric tables into one CSV and keep region IDs consistent across recordings. In addition to the identifiers above, the plot expects these columns:

| Column | Meaning |
| --- | --- |
| `time_s` | Seconds since the recording's first frame |
| `puncta_count` | Detected puncta in the region |
| `mean_punctum_intensity_adu` | Mean raw punctum center intensity |
| `mean_apparent_radius_um` | Mean apparent radius over valid isolated fits |
| `background_median_adu` | Median raw fluorescence outside the punctum exclusions |

Supply `recording,start_julian_day` from the acquisition metadata for each recording. For an ND2, use the absolute Julian day of the first frame from the ND2 reader. The title uses that timestamp in the supplied time zone, including the end date for overnight runs.

```sh
python plot.py series_four_metrics.csv --timing recording_summary.csv \
  --timezone Europe/Berlin --label 'A549 · AF647' \
  --uncertain 6 7 --output results/dated_cell_body_traces
```

The output is a four-panel PDF and PNG. Shading marks recording gaps, dotted lines mark reference-mask changes, and dashed traces flag the supplied uncertain region IDs.
