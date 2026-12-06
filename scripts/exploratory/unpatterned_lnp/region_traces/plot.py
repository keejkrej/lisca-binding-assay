"""Plot four metrics from reviewed cell-region trace tables."""

import argparse
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import pandas as pd

METRICS = (
    ('puncta_count','Detected puncta','Count'),
    ('mean_punctum_intensity_adu','Mean punctum center intensity','Camera intensity (ADU)'),
    ('mean_apparent_radius_um','Mean apparent punctum radius','Radius (µm), valid isolated fits'),
    ('background_median_adu','Median non-punctum fluorescence','Camera intensity (ADU)'),
)


def draw(table, title, stem, full_field=False, uncertain=()):
    plt.style.use('default')
    fig, axes = plt.subplots(1,4,figsize=(20,5),sharex=True,layout='constrained')
    table = table.assign(plot_segment=0 if full_field else table.mask_reference_frame)
    cells = sorted(table.cell_id.unique())
    palette = plt.get_cmap('tab10')
    starts = table.groupby('recording',sort=False).elapsed_min.agg(['min','max']).to_numpy()
    for ax, (measure, label, unit) in zip(axes.flat, METRICS):
        for (_, _, cell), g in table.groupby(['recording','plot_segment','cell_id'],sort=False):
            singleton = len(g)==1
            ax.plot(g.elapsed_min,g[measure],color=palette(max(0,cell-1)),lw=1.05,alpha=.9,
                    ls='none' if singleton else '--' if cell in uncertain else '-',
                    marker='.' if singleton else None)
        for previous,current in zip(starts,starts[1:]):
            ax.axvspan(previous[1],current[0],color='#565e68',alpha=.12,lw=0)
        if not full_field:
            for _, recording in table.groupby('recording',sort=False):
                boundaries = recording.groupby('mask_reference_frame').elapsed_min.min().sort_values().iloc[1:]
                for t in boundaries:
                    ax.axvline(t,color='#727272',ls=':',lw=.8)
        ax.set(title=label,xlabel='Time since start of acquisition series (min)',ylabel=unit)
        ax.grid(axis='y',alpha=.15)
        ax.margins(y=.10)
    axes[0].set_ylim(bottom=0)
    if not full_field:
        handles = [Line2D([],[],color=palette(c-1),ls='--' if c in uncertain else '-',label=f'Region {c}') for c in cells]
        axes[0].legend(handles=handles,ncol=4,frameon=False,loc='lower left',bbox_to_anchor=(0,1.10),fontsize=8)
    fig.suptitle(title,fontsize=12)
    for ext in ('pdf','png'):
        fig.savefig(stem.parent / f'{stem.name}.{ext}',dpi=180)
    plt.close(fig)



def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path)
    parser.add_argument("--timing", type=Path, required=True,
                        help="CSV with recording and start_julian_day columns from acquisition metadata")
    parser.add_argument("--output", type=Path, required=True, help="Output filename stem")
    parser.add_argument("--timezone", required=True, help="IANA timezone, e.g. Europe/Berlin")
    parser.add_argument("--label", required=True, help="Sample and channel label")
    parser.add_argument("--uncertain", type=int, nargs="*", default=[])
    args = parser.parse_args()
    table = pd.read_csv(args.traces)
    if "channel" in table and table.channel.nunique() != 1:
        parser.error("supply one fluorescence channel at a time")
    table = table.loc[table.cell_id > 0].copy()
    if table.empty:
        parser.error("trace table must contain positive region IDs")
    if "mask_reference_frame" not in table:
        table["mask_reference_frame"] = 0
    timing = pd.read_csv(args.timing, usecols=["recording", "start_julian_day"])
    table = table.drop(columns="start_julian_day", errors="ignore").merge(
        timing, on="recording", how="left", validate="many_to_one",
    )
    if table.start_julian_day.isna().any():
        parser.error("each recording needs an acquisition start timestamp")
    if table.duplicated(["recording", "frame", "cell_id"]).any():
        parser.error("trace table has duplicate recording/frame/region rows")
    first = table.start_julian_day.min()
    table["elapsed_min"] = (table.start_julian_day - first) * 1440 + table.time_s / 60
    table = table.sort_values(["elapsed_min", "cell_id"])
    timezone = ZoneInfo(args.timezone)
    start = datetime.fromtimestamp((first - 2440587.5) * 86400, timezone)
    end = datetime.fromtimestamp(start.timestamp() + table.elapsed_min.max() * 60, timezone)
    title = f"{args.label} · {start:%d %b %Y, %H:%M %Z} to {end:%d %b %Y, %H:%M %Z}"
    args.output.parent.mkdir(parents=True, exist_ok=True)
    draw(table, title, args.output, uncertain=args.uncertain)


if __name__ == "__main__":
    main()
