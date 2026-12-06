"""Median raw intensity outside 8 px disks around each detected punctum."""
import numpy as np
from functools import cached_property

RADIUS_PX = 8
_y, _x = np.mgrid[-RADIUS_PX:RADIUS_PX+1,-RADIUS_PX:RADIUS_PX+1]
_disk = _x**2 + _y**2 <= RADIUS_PX**2
DX, DY = _x[_disk], _y[_disk]


class Regions:
    def __init__(self, labels):
        self.labels = labels
        self.height, self.width = labels.shape

    @cached_property
    def coords(self):
        return {int(cell): np.where(self.labels == cell) for cell in np.unique(self.labels) if cell > 0}

    def summarize(self, signal, spots, dx, dy, full_field=True):
        assert signal.shape == self.labels.shape
        y = np.rint(spots.y_raw.to_numpy()).astype(int)[:,None] + DY
        x = np.rint(spots.x_raw.to_numpy()).astype(int)[:,None] + DX
        valid = (x >= 0) & (x < self.width) & (y >= 0) & (y < self.height)
        exclusion = np.zeros(signal.shape, dtype=bool)
        exclusion[y[valid], x[valid]] = True
        if full_field:
            yield self.stats(0, signal[~exclusion], signal.size)
        off_y, off_x = round(dy), round(dx)
        for cell, (ref_y,ref_x) in self.coords.items():
            raw_y,raw_x = ref_y-off_y,ref_x-off_x
            valid = (raw_x>=0) & (raw_x<self.width) & (raw_y>=0) & (raw_y<self.height)
            coords = raw_y[valid],raw_x[valid]
            kept = ~exclusion[coords]
            yield self.stats(cell, signal[coords][kept], int(valid.sum()))

    @staticmethod
    def stats(cell, kept, observed):
        return dict(cell_id=cell, background_median_adu=float(np.median(kept)) if len(kept) else np.nan,
                    background_n_pixels=len(kept), region_n_observed_pixels=observed)


def main():
    import argparse
    from pathlib import Path

    import pandas as pd
    import tifffile

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, help="Trace CSV for one recording and channel")
    parser.add_argument("--frames", type=Path, required=True,
                        help="Directory of raw single-channel TIFFs named by zero-based frame number")
    parser.add_argument("--labels", type=Path, required=True,
                        help="Directory of reference label TIFFs named by zero-based reference frame")
    parser.add_argument("--detections", type=Path, required=True,
                        help="Spot CSV with frame, x_raw, y_raw columns")
    parser.add_argument("--shifts", type=Path, help="CSV with frame, shift_x_px, shift_y_px")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    traces = pd.read_csv(args.traces)
    if traces.empty:
        parser.error("trace table must contain at least one region row")
    detections = pd.read_csv(args.detections)
    if traces.recording.nunique() != 1 or ("channel" in traces and traces.channel.nunique() != 1):
        parser.error("supply one recording and one fluorescence channel at a time")
    if traces.duplicated(["frame", "cell_id"]).any() or (traces.cell_id <= 0).any():
        parser.error("trace rows need unique frame/region pairs and positive region IDs")
    if "mask_reference_frame" not in traces:
        traces["mask_reference_frame"] = 0
    shifts = None if args.shifts is None else pd.read_csv(args.shifts).set_index("frame", verify_integrity=True)
    spots = dict(iter(detections.groupby("frame", sort=False)))
    references, results = {}, []
    for frame, rows in traces.groupby("frame", sort=False):
        reference, = rows.mask_reference_frame.unique()
        if reference not in references:
            references[reference] = Regions(tifffile.imread(args.labels / f"{reference}.tif"))
        image = tifffile.imread(args.frames / f"{frame}.tif")
        dx, dy = (0, 0) if shifts is None else shifts.loc[frame, ["shift_x_px", "shift_y_px"]]
        active = set(rows.cell_id)
        region = references[reference]
        if active - region.coords.keys():
            parser.error(f"frame {frame} has region IDs missing from reference {reference}")
        for result in region.summarize(image, spots.get(frame, detections.iloc[:0]), dx, dy, full_field=False):
            if result["cell_id"] in active:
                results.append(dict(frame=frame, **result))

    background = pd.DataFrame(results)
    traces = traces.drop(columns=background.columns.difference(["frame", "cell_id"]), errors="ignore")
    output = traces.merge(background, on=["frame", "cell_id"], validate="one_to_one")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)


if __name__ == "__main__":
    main()
