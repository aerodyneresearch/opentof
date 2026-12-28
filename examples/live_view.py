"""
AutoOpenTof Live Viewer
-----------------------
Shows the results of examples/watch_folder.py in a window that updates by itself.
Start it with the same configuration file as the watcher:

    python examples/live_view.py --config my_config.yaml

The viewer only reads the results. It can be opened and closed at any time without affecting
the processing. It shows the CSV files as well as the _p.h5 files from --raw-output.

Values in ppb and uncalibrated values (ions/s) are never drawn in the same panel.
Zooming in stops the view from following new data; the autoX and autoY buttons resume it.

The "Diagnostics" menu opens windows with the mass calibration, peak width, peak shape and
baseline of all files, and the graphs that opentof saved for a single file.

A right-click on the peak list saves the selected peaks as a "peak set" with a name. The sets
are kept in <config name>_peak_sets.json next to the configuration file.
"""

import argparse
import json
import os
import sys
import time
import tkinter as tk
import zipfile
from collections import namedtuple
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tkinter import filedialog, font, messagebox, simpledialog, ttk

import h5py
import matplotlib.dates as mdates
import numpy as np
import pandas as pd
import yaml
from matplotlib import colormaps
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg, NavigationToolbar2Tk
from matplotlib.figure import Figure
from PIL import Image

# Note: opentof itself is not imported on purpose. Importing it raises the process
# priority, which could disturb data acquisition, and nothing from it is needed here.

# Line colors that stay distinguishable with color vision deficiencies, in this order.
# There are eight, so at most eight peaks can be shown at once.
COLORS = ("#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
PARAM_COLORS = ("#ff0000", "#000000", "#0000ff")  # p1, p2, p3 as in Tofware
INK, MUTED, GRID = "#191919", "#666666", "#e7e7e7"

CUSTOM = "Last x hours"  # x is typed into the field next to the menu
RANGES = {CUSTOM: None, "Last hour": "1h", "Last 6 hours": "6h", "Last 24 hours": "24h",
          "Last 7 days": "7D", "Everything": None}
AVERAGES = {"None": None, "10 s": "10s", "1 min": "1min", "10 min": "10min"}

# Ending of the CSV column names -> axis label. The order is the order of the panels.
UNITS = {"ppb": "ppb", "uncalibrated": "Uncalibrated (ions/s)"}

# The watcher updates its heartbeat file every 10 s. If it is older than this many
# seconds, the watcher is not running.
HEARTBEAT_LIMIT = 45


# Shown at the end of --help
HELP_EPILOG = """\
examples:
  python examples/live_view.py --config my_config.yaml
  python examples/live_view.py --config my_config.yaml --refresh 30

Everything else is chosen in the window itself: peaks (up to eight), time range,
averaging, log scale, stacked axes, and hiding zeros and calibrations. The Diagnostics
menu shows mass calibration, peak width, peak shape and baseline of all files.
Right-click the peak list to save the selected peaks as a peak set.

The viewer only reads the results, so it can be opened and closed at any time.
To choose the options in a window instead, run examples/start_panel.py.
"""


# ------------------------------------------------------------------------------
# Reading result files
# ------------------------------------------------------------------------------
def read_csv(path):
    """Read a quantified CSV file. Columns become (peak, unit) pairs. It has no other details."""
    df = pd.read_csv(path, parse_dates=["timestamp"]).set_index("timestamp")
    # 1 = normal sampling, 0 = zero, calibration or invalid spectrum
    ambient = df["std_acq_data"].to_numpy() == 1
    columns = {}
    for name in df.columns:
        peak, _, unit = name.rpartition("_")
        if unit in UNITS:
            columns[(peak, unit)] = df[name].to_numpy(dtype="float32")
    return pd.DataFrame(columns, index=df.index), ambient, {}


def to_ions_per_second(h5):
    """
    The factor that converts the peak areas in a _p.h5 file to ions/s.

    Same rules as in opentof (Deployment._p_file_to_ions_per_second): the files contain ions per
    extraction, except for those written by earlier versions of opentof, which contain ions/s.
    """
    def as_text(value):
        value = np.ravel(value)[0]
        return value.decode("utf-8", "replace") if isinstance(value, bytes) else str(value)

    unit = as_text(h5["PeakData/PeakData"].attrs.get("Signal Unit", ""))
    if not unit:
        # Tofware writes the path of the raw file with colons, earlier versions of opentof only its name
        version = float(np.ravel(h5["PeakData"].attrs.get("hS_kVersion", 0))[0])
        old_opentof = ":" not in as_text(h5.attrs.get("TofwareDataFileRef", ":")) and version == 1.0
        unit = "ions per second" if old_opentof else "ions per extraction"
    if unit == "ions per second":
        return 1.0
    if unit == "ions per extraction":
        return 1e9 / float(np.ravel(h5["TimingData"].attrs["TofPeriod"])[0])  # TofPeriod is in ns
    raise ValueError(f"Unknown unit: {unit}")


def read_processed_h5(path):
    """Read the peak areas from a _p.h5 file, in ions/s. These are always uncalibrated."""
    with h5py.File(path, "r") as h5:
        timing = h5["TimingData"]
        seconds = timing["BufTimes"][:].ravel()
        # Start time: number of 100 ns steps since January 1, 1601
        zero = int(np.ravel(timing.attrs["AcquisitionTimeZero"])[0])
        table = h5["PeakData/PeakTable"][:]
        peaks = [label.decode() for label in table["label"]]
        mz = table["mass"].astype(float)
        details = {"peak_mz": dict(zip(peaks, mz))}
        # OpenTof sets the limits to the peak center +/- 1.5 times the peak width (FWHM), so the
        # line "width = slope * m/z + intercept" can be calculated back from them
        width = (table["upper integration limit"].astype(float) - table["lower integration limit"]) / 3
        if len(np.unique(mz)) > 1:
            slope, intercept = np.polyfit(mz, width, 1)
            details["peak_width"] = {"slope": slope, "intercept": intercept}
        # Stored as (writes, bufs, segments, peaks); OpenTof fills the first segment
        areas = h5["PeakData/PeakData"][:, :, 0, :].reshape(len(seconds), len(peaks))
        areas = areas * to_ions_per_second(h5)

    # Spectra that were never written have time 0, but so can the very first one
    valid = seconds > 0
    valid[0] = True
    start = pd.Timestamp("1601-01-01").to_datetime64().astype("datetime64[us]") \
        + np.timedelta64(zero // 10, "us")
    times = start + (seconds[valid] * 1e6).astype("timedelta64[us]")
    df = pd.DataFrame(areas[valid], index=pd.DatetimeIndex(times),
                      columns=pd.MultiIndex.from_tuples([(p, "uncalibrated") for p in peaks]))
    # The file does not say which spectra are zeros or calibrations
    return df, np.ones(len(df), dtype=bool), details


# What the Diagnostics windows need to know about one processed file
FileInfo = namedtuple("FileInfo", "name time folder details shape")


def plot_folder(config_path, start):
    """
    Folder with opentof's plots for a file that was processed before the watcher recorded it.

    opentof names the folder after the first spectrum. The place is in the configuration that
    the watcher saved for this file.
    """
    try:
        config = yaml.safe_load(config_path.read_text(encoding="utf-8"))
        base = (config.get("data_outputs") or {}).get("plot_dir") or Path.home() / "OpenTof"
    except (OSError, ValueError, AttributeError, yaml.YAMLError):
        return None
    return Path(base) / start.strftime("%Y%m%d_%H%M%S")


def read_shape(folder):
    """Read the peak shape that opentof saved. Returns (x, y), or None if there is none."""
    try:
        with np.load(folder / "custom_shape.npz") as stored:
            return stored["x_common"], stored["y_mean"]
    except (OSError, KeyError, ValueError, EOFError, zipfile.BadZipFile):
        return None


class Results:
    """Keeps the results of the files that are needed for the selected time range."""

    def __init__(self, work_dir):
        self.work_dir = work_dir
        self.cache = {}  # output path -> (when it was changed, data, ambient, FileInfo)

    def read(self, raw, start, end, output, details_name):
        """Read one result file, and everything the Diagnostics windows show about it."""
        data, ambient, details = (read_processed_h5 if output.endswith(".h5") else read_csv)(output)
        if details_name:
            try:
                details.update(json.loads((self.work_dir / details_name).read_text(encoding="utf-8")))
            except (OSError, ValueError):
                pass  # the results can be shown without it
        folder = (Path(details["folder"]) if "folder" in details
                  else plot_folder(self.work_dir / f"{Path(raw).stem}.yaml", start))
        info = FileInfo(Path(raw).name, start + (end - start) / 2, folder, details,
                        read_shape(folder) if folder else None)
        return data, ambient, info

    def update(self, time_range):
        """Read the watcher's file list and load what is new. Returns a dict for the window."""
        state_path = self.work_dir / "state.json"
        files = json.loads(state_path.read_text(encoding="utf-8"))["files"] if state_path.exists() else {}

        # Finished files with a known result, sorted by the time of the measurement
        done = sorted((pd.Timestamp(e["start"]), pd.Timestamp(e["end"]), raw, e["output"], e.get("details", ""))
                      for raw, e in files.items() if e["status"] == "done" and "output" in e)
        # "Last 24 hours" counts back from the newest data, not from the current time
        newest = max((end for _, end, *_ in done), default=None)
        since = newest - pd.Timedelta(time_range) if done and time_range else None

        loaded, unreadable = {}, []
        for start, end, raw, output, details in done:
            if since is not None and end < since:
                continue
            try:
                changed = (Path(output).stat().st_mtime, details)
                if output in self.cache and self.cache[output][0] == changed:
                    loaded[output] = self.cache[output]
                else:
                    loaded[output] = (changed, *self.read(raw, start, end, output, details))
            except (OSError, KeyError, ValueError):
                unreadable.append(Path(output).name)  # moved, deleted or not readable
        self.cache = loaded  # files outside the time range are dropped to save memory

        try:
            age = time.time() - (self.work_dir / "heartbeat").stat().st_mtime
        except OSError:
            age = None
        return {
            "files": files,
            "data": [item[1:3] for item in loaded.values()],
            "infos": [item[3] for item in loaded.values()],
            "peak_mz": {peak: mz for item in loaded.values()
                        for peak, mz in item[3].details.get("peak_mz", {}).items()},
            "version": tuple((name, item[0]) for name, item in loaded.items()),
            "since": since,
            "unreadable": unreadable,
            "running": age is not None and age < HEARTBEAT_LIMIT,
        }


def join_pieces(pieces):
    """
    Join the times and values of several files to one line, with a gap (NaN) where the
    recordings don't follow each other directly. Returns None if there are no data.
    """
    times, values = [], []
    for t, y in pieces:
        if not len(t):
            continue
        if times:
            spacing = np.median(np.diff(t)) if len(t) > 1 else np.timedelta64(1, "s")
            # Files with only one point (short recordings) are compared to the previous file
            if len(t) == 1 and len(times[-1]) > 1:
                spacing = np.median(np.diff(times[-1]))
            if t[0] - times[-1][-1] > 3 * spacing:
                times.append(times[-1][-1:])
                values.append([np.nan])
        times.append(t)
        values.append(y)
    return (np.concatenate(times), np.concatenate(values)) if times else None


def build_series(data, column, since, average, hide_nonambient):
    """Join one peak's data from all files. Returns times and values for one line."""
    pieces = []
    for df, ambient in data:
        if column not in df.columns:
            continue
        y = df[column]
        if hide_nonambient:
            y = y.where(ambient)  # leaves a gap where zeros and calibrations were
        if since is not None:
            y = y[y.index >= since]
        if average and not y.empty:
            y = y.groupby(y.index.floor(average)).mean()
        pieces.append((y.index.to_numpy(), y.to_numpy()))
    return join_pieces(pieces)


# ------------------------------------------------------------------------------
# A plot with one or more panels above each other
# ------------------------------------------------------------------------------
# infos: the FileInfo that belongs to each point, for lines with one point per file
Line = namedtuple("Line", "name times values color style mz infos", defaults=("-", None, None))
# right_of: draw on a right axis of the panel with this key instead of in a panel of its own.
# Several panels can have the same right_of; each gets its own axis, further to the right.
Panel = namedtuple("Panel", "key label lines height legend marker zero_line right_of",
                   defaults=(1, True, None, False, None))


def same_limits(a, b):
    """True if two pairs of axis limits agree, apart from rounding."""
    return max(abs(a[0] - b[0]), abs(a[1] - b[1])) <= 1e-6 * abs(b[1] - b[0])


class Plot(ttk.Frame):
    """
    The graph with its toolbar, the autoY/autoX buttons and the Info box.

    Each axis is either "auto" (follows new data) or keeps the limits the user has zoomed
    to. There is no switch for this: an axis whose limits are no longer the ones that we
    set must have been changed by the user.
    """

    def __init__(self, parent):
        super().__init__(parent)
        self.figure = Figure(layout="constrained", facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self)

        # Same look and place as in Tofware: yellow buttons at the lower left of the graph
        controls = ttk.Frame(self, padding=(4, 2))
        controls.pack(side="bottom", fill="x")
        for text, command in (("autoY", self.auto_y), ("autoX", self.auto_x)):
            tk.Button(controls, text=text, command=command, bg="#ffff99", relief="groove",
                      padx=6, pady=0).pack(side="left", padx=(0, 4))
        self.info = tk.BooleanVar(value=False)
        ttk.Checkbutton(controls, text="Info", variable=self.info,
                        command=self.hide_info).pack(side="left", padx=4)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)

        self.panels = {}   # key -> Panel
        self.axes = {}     # key -> matplotlib axes
        self.full_x = None  # x limits that show everything
        self.full_y = {}   # key -> y limits that show everything
        self.set_y = {}    # key -> y limits set by us last (full or fitted to the visible part)
        self.log = False
        self.clicked = None  # function to call with the FileInfo of a point that was clicked

        self.note = None   # the info box; drawn on top of a stored image of the graph
        self.dot = None
        self.background = None
        self.canvas.mpl_connect("draw_event", self.on_draw)
        self.canvas.mpl_connect("motion_notify_event", self.on_move)
        self.canvas.mpl_connect("button_release_event", self.on_click)

    # --- Drawing --------------------------------------------------------------
    def draw(self, panels, log=False, empty_text=""):
        # Remember where the user has zoomed in
        keep_x = None if self.x_is_auto() else next(iter(self.axes.values())).get_xlim()
        # A linear zoom makes no sense on a log scale
        keep_y = {} if log != self.log else {
            key: ax.get_ylim() for key, ax in self.axes.items() if not self.y_is_auto(key)}
        self.log = log

        self.figure.clear()
        self.note = self.dot = None
        self.panels = {p.key: p for p in panels}
        self.axes, self.full_x, self.full_y, self.set_y = {}, None, {}, {}
        if not panels:
            self.figure.text(0.5, 0.5, empty_text, ha="center", color=MUTED, fontsize=12)
        else:
            rows = [p for p in panels if p.right_of is None]
            axes = self.figure.subplots(len(rows), 1, sharex=True, squeeze=False,
                                        height_ratios=[p.height for p in rows])[:, 0]
            for ax, panel in zip(axes, rows):
                self.axes[panel.key] = ax
                self.draw_panel(ax, panel)
            for left in rows:
                right = [p for p in panels if p.right_of == left.key]
                if right:
                    self.draw_right_axes(left, right)
            axes[-1].set_xlabel("Time (UTC)", color=MUTED)
            times = np.concatenate([line.times for p in panels for line in p.lines])
            if times.min() == times.max():
                # For a single time, matplotlib would show several years
                hour = np.timedelta64(1, "h")
                axes[0].set_xlim(times[0] - hour, times[0] + hour)
            self.full_x = axes[0].get_xlim()
            self.full_y = {key: ax.get_ylim() for key, ax in self.axes.items()}
            self.set_y = dict(self.full_y)

        # Let "Home" lead to the full view, then go back to where the user had zoomed in
        self.toolbar.update()
        self.toolbar.push_current()
        # The time zoom also stays when peaks are added or the axes are stacked. A y zoom only
        # makes sense for a panel that was there before.
        if self.axes and (keep_x or keep_y):
            if keep_x:
                next(iter(self.axes.values())).set_xlim(keep_x)
            for key, ax in self.axes.items():
                if key in keep_y:
                    ax.set_ylim(keep_y[key])
                elif keep_x:
                    self.fit_y(key)
            self.toolbar.push_current()
        self.canvas.draw_idle()

    def draw_right_axes(self, left, right):
        """Draw the panels in the list `right` on right axes of the panel `left`."""
        lines = list(left.lines)
        for i, panel in enumerate(right):
            self.axes[panel.key] = ax = self.axes[left.key].twinx()
            self.draw_panel(ax, panel, tuple(lines))  # a copy, because the list still grows
            lines += panel.lines
            ax.spines["left"].set_visible(False)  # would cover the colored left axis
            # The first one is at the edge of the graph, each further one 75 points more to the right
            ax.spines["right"].set_position(("outward", 75 * i))

        group = [left, *right]
        for i, panel in enumerate(group):
            ax, color = self.axes[panel.key], panel.lines[0].color
            # The whole axis has the color of its line, to show which belongs to which
            ax.yaxis.label.set_color(color)
            ax.tick_params(axis="y", colors=color)
            ax.spines["left" if i == 0 else "right"].set_color(color)
            # Move the first line up a little and the last one down. Otherwise lines that change
            # in the same way, or single points, would hide each other.
            down = i / (len(group) - 1)
            below, above = 0.25 - 0.2 * down, 0.05 + 0.2 * down
            y = np.concatenate([line.values for line in panel.lines])
            low, high = np.nanmin(y), np.nanmax(y)
            span = (high - low) or 0.1 * abs(high) or 1.0
            ax.set_ylim(low - below * span, high + above * span)

    def draw_panel(self, ax, panel, left_lines=()):
        """Draw one panel. left_lines: the other lines in the same place if this is a right axis."""
        for line in panel.lines:
            # A single point has no line, so it needs a marker to be visible
            single = np.isfinite(line.values).sum() == 1
            label = line.name if line.mz is None or not panel.marker else f"{line.name} ({line.mz:.3f})"
            ax.plot(line.times, line.values, color=line.color, ls=line.style, lw=1.5, label=label,
                    marker="o" if single else panel.marker, ms=6 if single else 3)
        if panel.zero_line:
            ax.axhline(0, color=INK, lw=0.8, zorder=1)
        ax.set_yscale("log" if self.log else "linear", **({"nonpositive": "mask"} if self.log else {}))
        ax.set_ylabel(panel.label, color=MUTED)
        if panel.right_of is None:  # one grid is enough for both axes
            ax.grid(True, color=GRID, lw=0.8)
        ax.set_axisbelow(True)
        ax.tick_params(colors=MUTED)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(panel.right_of is not None)
        ax.spines[["left", "right", "bottom"]].set_color("#c2c2c2")
        if not self.log:
            # Full numbers instead of a small "+2.702e3" in the corner of the graph
            ax.ticklabel_format(axis="y", useOffset=False)
        locator = mdates.AutoDateLocator()
        ax.xaxis.set_major_locator(locator)
        ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))
        if panel.legend:
            # Outside the plot, so it never covers data; long lists get more columns
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor=INK,
                      ncols=1 + (len(panel.lines) - 1) // 12)

        def readout(x, y):
            """Text in the toolbar: time and value of each line at the mouse position."""
            when = np.datetime64(mdates.num2date(x).replace(tzinfo=None))
            found = []
            for line in (*left_lines, *panel.lines):
                i = min(np.searchsorted(line.times, when), len(line.times) - 1)
                if i > 0 and when - line.times[i - 1] < line.times[i] - when:
                    i -= 1
                found.append(f"{line.name} {line.values[i]:.6g}")
            # More would not fit in the toolbar
            return f"{pd.Timestamp(when):%Y-%m-%d %H:%M:%S}   " + "   ".join(found[:8])
        ax.format_coord = readout

    # --- Automatic scaling ----------------------------------------------------
    def x_is_auto(self):
        return not self.axes or same_limits(next(iter(self.axes.values())).get_xlim(), self.full_x)

    def y_is_auto(self, key):
        now = self.axes[key].get_ylim()
        return same_limits(now, self.full_y[key]) or same_limits(now, self.set_y[key])

    def auto_x(self):
        """Show the whole time range again. The y axes stay as they are if the user set them."""
        if not self.axes:
            return
        auto = [key for key in self.axes if self.y_is_auto(key)]
        next(iter(self.axes.values())).set_xlim(self.full_x)
        for key in auto:
            self.fit_y(key)
        self.toolbar.push_current()
        self.canvas.draw_idle()

    def auto_y(self):
        """Scale the y axis of every panel to the data in the visible time range."""
        for key in self.axes:
            self.fit_y(key)
        if self.axes:
            self.toolbar.push_current()
            self.canvas.draw_idle()

    def fit_y(self, key):
        ax = self.axes[key]
        limits = self.full_y[key]
        if not self.x_is_auto():
            start, end = ax.get_xlim()
            seen = [np.zeros(1)] if self.panels[key].zero_line else []
            for line in self.panels[key].lines:
                x = mdates.date2num(line.times)
                seen.append(line.values[(x >= start) & (x <= end)])
            y = np.concatenate(seen)
            y = y[np.isfinite(y) & (y > 0 if self.log else True)].astype(float)
            if len(y):
                low, high = (np.log10([y.min(), y.max()]) if self.log else (y.min(), y.max()))
                margin = 0.05 * (high - low) or 0.05 * abs(high) or 1.0
                limits = (low - margin, high + margin)
                if self.log:
                    limits = (10 ** limits[0], 10 ** limits[1])
        ax.set_ylim(limits)
        self.set_y[key] = ax.get_ylim()

    # --- Info box -------------------------------------------------------------
    # The box follows the mouse. Drawing the whole graph for every movement would be too
    # slow, so an image of the graph is kept and only the box is drawn again on top of it.
    def on_draw(self, event):
        if self.canvas.is_saving():
            return
        self.background = self.canvas.copy_from_bbox(self.figure.bbox)
        self.draw_info()

    def draw_info(self):
        if self.note is not None:
            self.dot.axes.draw_artist(self.dot)
            self.note.axes.draw_artist(self.note)

    def hide_info(self):
        if self.note is not None:
            self.note.remove()
            self.dot.remove()
            self.note = self.dot = None
            self.canvas.draw_idle()

    def on_move(self, event):
        if not self.info.get() or event.inaxes is None or self.background is None or self.toolbar.mode:
            return
        found = self.find_point(event)
        if found is None:
            return  # the box stays at the last point, so it can be read in peace
        key, line, i = found
        ax = self.axes[key]
        good = np.isfinite(line.values)  # without the gaps between recordings
        text = (line.name + (f"  (m/z {line.mz:.4f})" if line.mz is not None else "")
                + f"\nPnt={good[:i].sum()}, total pnts={good.sum()}, "
                f"Min={np.nanmin(line.values):.6g}, Max={np.nanmax(line.values):.6g}"
                f"\n{pd.Timestamp(line.times[i]):%Y-%m-%d %H:%M:%S}, Y={line.values[i]:.6g}"
                + (f"\n{line.infos[i].name}" if line.infos else ""))

        if self.note is not None:
            self.note.remove()
            self.dot.remove()
        point = (mdates.date2num(line.times[i]), line.values[i])
        # "animated" keeps matplotlib from drawing these itself
        self.dot, = ax.plot(*point, "o", mfc="white", mec=INK, ms=6, animated=True,
                            scalex=False, scaley=False)
        # Put the box on the side of the point where there is more space
        x, y = self.figure.transFigure.inverted().transform(ax.transData.transform(point))
        self.note = ax.annotate(
            text, point, xytext=(30 if x < 0.5 else -30, 25 if y < 0.5 else -25),
            textcoords="offset points", ha="left" if x < 0.5 else "right",
            va="bottom" if y < 0.5 else "top", fontsize=9, color=INK, animated=True, zorder=10,
            bbox={"fc": "white", "ec": INK}, arrowprops={"arrowstyle": "-|>", "fc": INK, "ec": INK})
        self.note.set_in_layout(False)
        self.dot.set_in_layout(False)
        self.canvas.restore_region(self.background)
        self.draw_info()
        self.canvas.blit(self.figure.bbox)

    def on_click(self, event):
        # Not while zooming or panning with the toolbar
        if self.clicked and event.button == 1 and event.inaxes is not None and not self.toolbar.mode:
            found = self.find_point(event)
            if found is not None and found[1].infos:
                self.clicked(found[1].infos[found[2]])

    def find_point(self, event):
        """The point next to the mouse as (panel key, line, index), or None."""
        found = []
        for key, ax in self.axes.items():
            # A left and a right axis have the same place, so look at the lines of both
            if ax.bbox.bounds == event.inaxes.bbox.bounds:
                best = self.find_line(key, event.x, event.y)
                if best is not None:
                    found.append((best[0], key, *best[1:]))
        return min(found, key=lambda f: f[0])[1:] if found else None

    def find_line(self, key, x, y, reach=15):
        """
        The line closest to a position on the screen (pixels) and its nearest point, as
        (distance, line, index). None if there is no line nearby.
        """
        ax, best = self.axes[key], None
        start, end = (ax.transData.inverted().transform((x + d, y))[0] for d in (-reach, reach))
        for line in self.panels[key].lines:
            # Only look at the part of the line near the mouse, plus one point on each side
            first, last = np.searchsorted(line.times, [np.datetime64(mdates.num2date(t).replace(tzinfo=None))
                                                       for t in (start, end)])
            first, last = max(first - 1, 0), min(last + 1, len(line.times))
            with np.errstate(all="ignore"):  # values <= 0 have no place on a log scale
                p = ax.transData.transform(np.column_stack(
                    [mdates.date2num(line.times[first:last]), line.values[first:last]])) - (x, y)
                points = np.hypot(p[:, 0], p[:, 1])
                # Distance to the straight lines between the points, not only to the points
                step = np.diff(p, axis=0)
                along = np.clip(-(p[:-1] * step).sum(1) / (step ** 2).sum(1), 0, 1)
                between = np.hypot(*(p[:-1] + along[:, None] * step).T)
            points[~np.isfinite(points)] = np.inf
            distance = min(points.min(initial=np.inf), np.nanmin(between, initial=np.inf))
            if distance <= reach and np.isfinite(points).any() and (best is None or distance < best[0]):
                best = distance, line, first + int(np.argmin(points))
        return best


# ------------------------------------------------------------------------------
# Diagnostics windows
# ------------------------------------------------------------------------------
class MassCalWindow:
    """Mass calibration parameters and the error of every calibrant as a function of time."""

    def __init__(self, root):
        self.window = tk.Toplevel(root)
        self.window.title("AutoOpenTof Live Viewer - Mass calibration")
        self.window.geometry("1100x750")
        self.text = ttk.Label(self.window, padding=(8, 6), wraplength=1050, justify="left")
        self.text.pack(side="bottom", fill="x")
        self.plot = Plot(self.window)
        self.plot.pack(fill="both", expand=True)
        self.styles = {}  # calibrant -> (color, line style)

    def is_open(self):
        return bool(self.window.winfo_exists())

    def show_all(self):
        """Another time range was chosen in the main window."""
        self.plot.auto_x()

    def show(self, latest):
        since = latest["since"]
        cals = [info.details["mass_cal"] for info in latest["infos"] if info.details.get("mass_cal")]
        names = {}      # calibrant -> m/z
        rejected = {}   # calibrant -> number of files
        params, errors = {}, {}  # name -> pieces of a line, one per file
        for cal in cals:
            times = np.array(cal["times"], dtype="datetime64[ns]")
            keep = times >= since.to_datetime64() if since is not None else np.ones(len(times), bool)
            for i, values in enumerate(np.array(cal["params"], dtype=float).T):
                params.setdefault(i, []).append((times[keep], values[keep]))
            for name, mz, values in zip(cal["calibrants"], cal["calibrant_mz"],
                                        np.array(cal["ppm"], dtype=float).T):
                names[name] = mz
                errors.setdefault(name, []).append((times[keep], values[keep]))
            for name in cal["rejected"]:
                rejected[name] = rejected.get(name, 0) + 1

        # Same order as in Tofware's plot: p3 at the top, then p2, p1 and the errors
        panels = []
        for i in sorted(params, reverse=True):
            series = join_pieces(params[i])
            if series is not None:
                unit = " (ns)" if cals[-1]["in_ns"] and i < 2 else ""
                line = Line(f"p{i + 1}", *series, PARAM_COLORS[i % len(PARAM_COLORS)])
                panels.append(Panel(line.name, line.name + unit, [line], legend=False, marker="o"))
        lines = []
        for name in sorted(names, key=names.get):
            # More than eight calibrants: use the colors again with another line style
            n = len(self.styles)
            style = self.styles.setdefault(
                name, (COLORS[n % len(COLORS)], ("-", "--", ":", "-.")[n // len(COLORS) % 4]))
            series = join_pieces(errors[name])
            if series is not None:
                lines.append(Line(name, *series, *style, names[name]))
        if lines:
            panels.append(Panel("ppm", "Mass error (ppm)", lines, height=3, marker="o", zero_line=True))

        missing = len(latest["infos"]) - len(cals)
        notes = []
        if rejected:
            notes.append("Rejected by opentof: " + ", ".join(
                name + (f" (in {n} of {len(cals)} files)" if len(cals) > 1 else "")
                for name, n in rejected.items()))
        elif cals:
            notes.append("No calibrants were rejected.")
        if missing:
            notes.append(f"No mass calibration stored for {missing} file(s), which an older version of "
                         "the watcher processed. Process them again to see it.")
        self.text.config(text="\n".join(notes))
        # The mass calibration has one point every few minutes, so a short range may have none
        self.plot.draw(panels, empty_text="No mass calibration in this time range" if cals
                       else "No mass calibration results yet")


class ImageWindow:
    """
    Shows a graph that opentof saved as a picture, with buttons for the previous and next file.

    The picture is drawn with matplotlib, because its toolbar allows to zoom in.
    """

    def __init__(self, root, title, image, infos, info):
        self.title, self.image, self.infos = title, image, infos
        self.position = next(i for i, other in enumerate(infos) if other is info)
        self.window = tk.Toplevel(root)
        width = min(1300, int(0.9 * root.winfo_screenwidth()))
        height = min(700, int(0.8 * root.winfo_screenheight()))
        self.window.geometry(f"{width}x{height}")
        top = ttk.Frame(self.window, padding=(8, 6))
        top.pack(fill="x")
        self.back = ttk.Button(top, text="< Previous file", command=lambda: self.step(-1))
        self.back.pack(side="left")
        self.forward = ttk.Button(top, text="Next file >", command=lambda: self.step(1))
        self.forward.pack(side="left", padx=8)
        self.label = ttk.Label(top)
        self.label.pack(side="left")
        self.figure = Figure(facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.window)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.window)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.step(0)

    def step(self, by):
        self.position += by
        info = self.infos[self.position]
        self.window.title(f"{self.title} - {info.name}")
        self.label.config(text=f"{info.name}   ({self.position + 1} of {len(self.infos)})")
        self.back.state(["disabled" if self.position == 0 else "!disabled"])
        self.forward.state(["disabled" if self.position == len(self.infos) - 1 else "!disabled"])

        self.figure.clear()
        try:
            if info.folder is None:
                raise FileNotFoundError("The folder with opentof's plots is not known.")
            with Image.open(info.folder / self.image) as picture:
                pixels = np.asarray(picture.convert("RGB"))
        except OSError as e:
            text = (f"No picture found:\n{info.folder / self.image}\n\nopentof only saves it with "
                    "save_plots: true in the configuration file."
                    if isinstance(e, FileNotFoundError) and info.folder else str(e))
            self.figure.text(0.5, 0.5, text, ha="center", va="center", color=MUTED, wrap=True)
        else:
            ax = self.figure.add_axes((0, 0, 1, 1))
            ax.imshow(pixels)
            ax.axis("off")
            ax.format_coord = lambda x, y: ""  # pixel positions would only be confusing
            ax.format_cursor_data = None
        self.toolbar.update()  # forget the zoom of the picture before
        self.toolbar.push_current()
        self.canvas.draw_idle()


class FileWindow:
    """
    Common part of the windows with one result per file: a graph with all files, and a menu
    to choose one file and open the graph that opentof saved for it.
    """
    title = image = image_title = ""

    def __init__(self, root):
        self.root = root
        self.infos = []
        self.window = tk.Toplevel(root)
        self.window.title(f"AutoOpenTof Live Viewer - {self.title}")
        self.window.geometry("1000x600")
        self.text = ttk.Label(self.window, padding=(8, 6), wraplength=960, justify="left")
        self.text.pack(side="bottom", fill="x")
        # Break the lines to fit the window when its width changes
        self.text.bind("<Configure>", lambda event: self.text.config(wraplength=event.width - 20))
        self.top = ttk.Frame(self.window, padding=(8, 8, 8, 4))
        self.top.pack(fill="x")
        ttk.Label(self.top, text="File:").pack(side="left")
        self.files = ttk.Combobox(self.top, state="readonly", width=42)
        self.files.bind("<<ComboboxSelected>>", lambda event: self.file_chosen())
        self.files.pack(side="left", padx=4)
        self.button = ttk.Button(self.top, text=f"Show {self.image_title}", command=self.open_image)
        self.button.pack(side="left", padx=4)
        self.build()

    def is_open(self):
        return bool(self.window.winfo_exists())

    def chosen(self):
        """The FileInfo of the file in the menu, or None if there are no files."""
        return self.infos[self.files.current()] if self.infos else None

    def show(self, latest):
        before, was_newest = self.chosen(), self.files.current() == len(self.infos) - 1
        self.infos = latest["infos"]
        self.files.config(values=[info.name for info in self.infos])
        self.button.state(["!disabled" if self.infos else "disabled"])
        # Follow the newest file, unless the user has chosen another one
        position = len(self.infos) - 1
        if before is not None and not was_newest:
            position = next((i for i, info in enumerate(self.infos)
                             if (info.name, info.time) == (before.name, before.time)), position)
        if self.infos:
            self.files.current(position)
        else:
            self.files.set("")
        self.draw()

    def open_image(self, info=None):
        """Every call opens a new window, so that files can be compared next to each other."""
        info = info or self.chosen()
        # Compared by identity: the entries contain arrays, which have no simple "equal"
        self.files.current(next(i for i, other in enumerate(self.infos) if other is info))
        self.file_chosen()
        ImageWindow(self.root, self.image_title.capitalize(), self.image, self.infos, info)

    def file_chosen(self):
        pass

    def missing_text(self, what, count):
        return (f"No {what} stored for {count} file(s), which an older version of the watcher "
                "processed. Process them again to see it.") if count else ""


class TimeWindow(FileWindow):
    """A few numbers per file as a function of time, each with its own axis."""
    section = ""
    note = ""
    # (key, name, axis label, color) of each line. The first one is on the left axis.
    lines = ()

    def build(self):
        self.plot = Plot(self.window)
        self.plot.clicked = self.open_image
        self.plot.pack(fill="both", expand=True)

    def show_all(self):
        """Another time range was chosen in the main window."""
        self.plot.auto_x()

    def curves(self, infos):
        """What to draw: a list of (key, name, axis label, color, one value per file)."""
        return [(*line, [info.details[self.section][line[0]] for info in infos]) for line in self.lines]

    def draw(self):
        infos = [info for info in self.infos if info.details.get(self.section)]
        panels, missing = [], [self.missing_text(self.section.replace("_", " "), len(self.infos) - len(infos))]
        if infos:
            times = np.array([info.time.to_datetime64() for info in infos])
            for key, name, label, color, values in self.curves(infos):
                values = np.array(values, dtype=float)
                missing.append(self.missing_text(name.lower(), np.isnan(values).sum()))
                if np.isfinite(values).any():
                    panels.append(Panel(key, label, [Line(name, times, values, color, infos=infos)],
                                        legend=False, marker="o",
                                        right_of=panels[0].key if panels else None))
        self.text.config(text="\n".join(filter(None, (
            f"Click on a point to see the {self.image_title} of that file. {self.note}" if infos else "",
            *missing))))
        self.plot.draw(panels, empty_text=f"No {self.section.replace('_', ' ')} results in this time range")


class PeakWidthWindow(TimeWindow):
    title, section = "Peak width", "peak_width"
    image, image_title = "peak_width.png", "peak width and resolving power graphs"
    note = ("Peak width (FWHM) = slope * m/z + intercept. The resolving power is from opentof's own fit, the "
            "red line in the right one of these graphs, so it differs a little from m/z divided by this width.")
    lines = (("intercept", "Intercept", "Intercept (m/z)", COLORS[1]),
             ("slope", "Slope", "Slope (FWHM per m/z)", COLORS[0]))

    def curves(self, infos):
        # opentof shows the resolving power at the highest m/z of each file. That m/z can differ
        # between files, so take the one of the first file for all of them.
        widths = [info.details[self.section] for info in infos]
        mz = next((w["rp_mz"] for w in widths if "rp_mz" in w), None)
        power = [w["rp_a"] * mz ** w["rp_b"] if "rp_a" in w else np.nan for w in widths]
        return [("power", "Resolving power", f"Resolving power at m/z {mz}", COLORS[2], power),
                *super().curves(infos)]


class BaselineWindow(TimeWindow):
    title, section = "Baseline", "baseline"
    image, image_title = "baseline_subtraction.png", "baseline graph"
    note = ("Both values are from the reference spectrum of each file. The baseline is a curve along "
            "the spectrum; shown is its average. It includes the noise level, which opentof adds to "
            "the smoothed minimum of the signal.")
    lines = (("mean", "Average baseline", "Average baseline (ions/s)", COLORS[0]),
             ("noise", "Noise level", "Noise level (ions/s)", COLORS[1]))


class PeakShapeWindow(FileWindow):
    """The peak shapes of all files on top of each other, with the chosen file highlighted."""
    title = "Peak shape"
    image, image_title = "peak_shape.png", "peak shape graphs"

    def build(self):
        self.log = tk.BooleanVar(value=False)
        ttk.Checkbutton(self.top, text="Log scale", variable=self.log,
                        command=self.draw).pack(side="left", padx=12)
        self.figure = Figure(layout="constrained", facecolor="white")
        self.canvas = FigureCanvasTkAgg(self.figure, master=self.window)
        self.toolbar = NavigationToolbar2Tk(self.canvas, self.window)
        self.canvas.get_tk_widget().pack(fill="both", expand=True)
        self.view = None  # axis limits and scale after drawing, to notice a zoom by the user

    def show_all(self):
        pass  # the x axis is not the time

    def file_chosen(self):
        self.draw()

    def draw(self):
        # Keep the part the user has zoomed to, unless the scale was changed
        keep = None
        if self.view and self.figure.axes:
            old = self.figure.axes[0]
            if self.view[2] == self.log.get() and not (
                    same_limits(old.get_xlim(), self.view[0]) and same_limits(old.get_ylim(), self.view[1])):
                keep = old.get_xlim(), old.get_ylim()
        self.figure.clear()
        self.view = None
        infos = [info for info in self.infos if info.shape is not None]
        chosen = self.chosen()
        if not infos:
            self.figure.text(0.5, 0.5, "No peak shapes in this time range", ha="center",
                             color=MUTED, fontsize=12)
        else:
            ax = self.figure.subplots()
            # Light to dark blue from the oldest to the newest file. With many files, only some
            # of them are named in the legend, always including the first and the last one.
            named = set(np.linspace(0, len(infos) - 1, min(len(infos), 10)).round().astype(int))
            for i, info in enumerate(infos):
                color = colormaps["Blues"](0.35 + 0.65 * i / max(len(infos) - 1, 1))
                ax.plot(*info.shape, color=color, lw=1.2,
                        label=f"{info.time:%Y-%m-%d %H:%M}" if i in named else None)
            if chosen.shape is not None:
                ax.plot(*chosen.shape, color=COLORS[1], lw=2, ls="--",
                        label=f"{chosen.time:%Y-%m-%d %H:%M} (chosen file)")
            ax.set_xlabel("Distance from the peak center (standard deviations)", color=MUTED)
            ax.set_ylabel("Normalized signal", color=MUTED)
            ax.set_xlim(infos[0].shape[0][[0, -1]])
            if self.log.get():
                ax.set_yscale("log", nonpositive="mask")
            ax.grid(True, color=GRID, lw=0.8)
            ax.set_axisbelow(True)
            ax.tick_params(colors=MUTED)
            ax.spines[["top", "right"]].set_visible(False)
            ax.spines[["left", "bottom"]].set_color("#c2c2c2")
            ax.legend(loc="upper left", bbox_to_anchor=(1.0, 1.0), frameon=False, labelcolor=INK,
                      title="Middle of the file (UTC)")
            self.view = ax.get_xlim(), ax.get_ylim(), self.log.get()
        self.toolbar.update()
        self.toolbar.push_current()
        if keep:
            ax = self.figure.axes[0]
            ax.set_xlim(keep[0])
            ax.set_ylim(keep[1])
            self.toolbar.push_current()
        missing = len(self.infos) - len(infos)
        self.text.config(text="\n".join(filter(None, (
            "Light to dark blue: oldest to newest file. The log scale shows differences in the tails.",
            f"No peak shape found in the results folder of {missing} file(s)." if missing else ""))))
        self.canvas.draw_idle()


# Entries of the Diagnostics menu
DIAGNOSTICS = {"Mass cal": MassCalWindow, "Peak width": PeakWidthWindow,
               "Peak shape": PeakShapeWindow, "Baseline": BaselineWindow}


# ------------------------------------------------------------------------------
# The main window
# ------------------------------------------------------------------------------
class LiveView:
    def __init__(self, root, config_path, refresh):
        self.root = root
        self.refresh = int(refresh * 1000)  # tkinter counts in milliseconds
        config_path = Path(config_path).resolve()
        # The watcher keeps its files here, see watch_folder.py
        self.results = Results(config_path.parent / f"{config_path.stem}_watcher")

        # Files are read in a background thread, so the window never freezes. Only one
        # thread, because the files are kept in one shared cache.
        self.pool = ThreadPoolExecutor(max_workers=1)
        self.job = None
        self.job_range = None    # time range that is being loaded
        self.shown_range = None  # time range that is on display
        self.latest = None
        self.next_check = 0

        self.peaks = []       # all peaks, in the order of the peak list file
        self.peak_mz = {}     # peak -> m/z
        self.sort_by = None   # column of the list that was clicked last, and whether reversed
        self.colors = {}      # selected peak -> color; kept for as long as it is selected
        self.diagnostics = {}  # name in the Diagnostics menu -> window, if it was opened

        # Peak sets: name -> list of peaks. Next to the configuration file, because the
        # names of the peaks depend on the peak list that it uses.
        self.sets_path = config_path.with_name(f"{config_path.stem}_peak_sets.json")
        self.sets = {}

        root.title(f"AutoOpenTof Live Viewer - {config_path.name}")
        root.geometry("1200x750")
        self.build_window()
        try:
            self.sets = self.read_sets()
        except (OSError, ValueError) as e:
            self.set_note.config(text=f"Could not read {self.sets_path.name}: {e}")
        self.fill_sets()
        self.poll()

    def build_window(self):
        top = ttk.Frame(self.root, padding=(8, 8, 8, 4))
        top.pack(fill="x")
        self.range = self.add_menu(top, "Show:", RANGES, "Last 24 hours", self.reload)
        # Number of hours for "Last x hours". Fractions are allowed, e.g. 0.5 for 30 minutes.
        self.hours = 0.5
        self.hours_text = tk.StringVar(value="0.5")
        self.hours_box = ttk.Entry(top, textvariable=self.hours_text, width=6, justify="right")
        self.hours_box.pack(side="left")
        # A new number is used after pressing Enter or clicking somewhere else in the window
        self.hours_box.bind("<Return>", lambda event: self.set_hours(True))
        self.hours_box.bind("<FocusOut>", lambda event: self.set_hours(False))
        ttk.Label(top, text="hours").pack(side="left", padx=(4, 16))
        self.average = self.add_menu(top, "Average:", AVERAGES, "1 min", self.draw)
        self.hide = tk.BooleanVar(value=True)
        self.hide_box = ttk.Checkbutton(top, text="Hide zeros and cals", variable=self.hide,
                                        command=self.draw)
        self.hide_box.pack(side="left", padx=(0, 16))
        self.log = tk.BooleanVar(value=False)
        ttk.Checkbutton(top, text="Log scale", variable=self.log, command=self.draw).pack(side="left")
        self.stacked = False
        self.stack_button = ttk.Button(top, text="Stack axes", width=14, command=self.toggle_stack)
        self.stack_button.pack(side="left", padx=16)
        button = ttk.Menubutton(top, text="Diagnostics")
        menu = tk.Menu(button, tearoff=False)
        for name in DIAGNOSTICS:
            menu.add_command(label=name, command=lambda n=name: self.open_diagnostics(n))
        button.config(menu=menu)
        button.pack(side="right")

        # Status lines at the bottom
        bottom = ttk.Frame(self.root, padding=(8, 2, 8, 8))
        bottom.pack(side="bottom", fill="x")
        self.dot = tk.Label(bottom, text="\u25cf", font=("Segoe UI", 12))
        self.dot.pack(side="left")
        self.status = ttk.Label(bottom, text="Loading...")
        self.status.pack(side="left", padx=4)
        self.problems = ttk.Label(self.root, padding=(8, 0), foreground="#b02a2b")
        self.problems.pack(side="bottom", fill="x")

        # On the left: the peak sets, and the list of all peaks below them
        side = ttk.Frame(self.root, padding=(8, 0))
        side.pack(side="left", fill="y")
        ttk.Label(side, text="Peak sets").pack(anchor="w")
        upper = ttk.Frame(side)
        upper.pack(fill="x")
        scroll = ttk.Scrollbar(upper)
        scroll.pack(side="right", fill="y")
        self.set_list = ttk.Treeview(upper, columns=("name",), show="tree", selectmode="none",
                                     height=5, yscrollcommand=scroll.set)
        self.set_list.column("#0", width=0, stretch=False)  # not needed, there are no sub-items
        self.set_list.column("name", width=210)
        self.set_list.tag_configure("hint", foreground=MUTED)
        self.set_list.pack(side="left", fill="x", expand=True)
        scroll.config(command=self.set_list.yview)
        self.set_list.bind("<Button-1>", lambda event: self.use_set(self.set_list.identify_row(event.y)))
        # For example: which peaks of a set are not in the data
        self.set_note = ttk.Label(side, foreground="#b02a2b", wraplength=220, justify="left")
        self.set_note.pack(anchor="w", pady=(0, 4))
        # Kept up to date by mark_selection; useful because the selected peaks may be far apart
        row = ttk.Frame(side)
        row.pack(fill="x", pady=(0, 8))
        self.selected = ttk.Label(row, text="Peaks selected: 0")
        self.selected.pack(side="left")
        self.clear_button = ttk.Button(row, text="Clear selection", command=self.clear_selection)
        self.clear_button.pack(side="right")

        left = ttk.Frame(side)
        left.pack(fill="y", expand=True)
        ttk.Label(left, text=f"Peaks (up to {len(COLORS)})").pack(anchor="w")
        scroll = ttk.Scrollbar(left)
        scroll.pack(side="right", fill="y")
        # Rows as high as the font needs; the default is too low on high-resolution screens
        ttk.Style().configure("Treeview", rowheight=font.nametofont("TkDefaultFont").metrics("linespace") + 4)
        # selectmode "none": the selection is done in on_click, so that every click switches
        # one peak on or off without having to hold down the Ctrl key
        self.list = ttk.Treeview(left, columns=("peak", "mz"), show="headings", selectmode="none",
                                 yscrollcommand=scroll.set)
        for column, title, width, anchor in (("peak", "Peak", 130, "w"), ("mz", "m/z", 80, "e")):
            self.list.heading(column, text=title, anchor=anchor, command=lambda c=column: self.sort(c))
            self.list.column(column, width=width, anchor=anchor)
        self.list.pack(side="left", fill="y", expand=True)
        scroll.config(command=self.list.yview)
        self.list.bind("<Button-1>", self.on_click)
        self.list.bind("<space>", lambda event: self.toggle(self.list.focus()))
        # The right mouse button has a different number on a Mac
        right_click = "<Button-2>" if sys.platform == "darwin" else "<Button-3>"
        self.list.bind(right_click, self.peak_menu)
        self.set_list.bind(right_click, self.set_menu)

        self.plot = Plot(self.root)
        self.plot.pack(side="left", fill="both", expand=True)

    def add_menu(self, parent, label, options, default, command):
        ttk.Label(parent, text=label).pack(side="left")
        box = ttk.Combobox(parent, values=list(options), state="readonly", width=14)
        box.set(default)
        box.bind("<<ComboboxSelected>>", lambda event: command())
        box.pack(side="left", padx=(4, 16))
        return box

    # --- Getting new data -----------------------------------------------------
    def reload(self):
        self.next_check = 0
        self.status.config(text="Loading...")

    def set_hours(self, enter):
        """Use the number of hours that was typed in, and switch the menu to "Last x hours"."""
        try:
            hours = float(self.hours_text.get().replace(",", "."))
            if not 0 < hours <= 100000:  # also excludes "nan" and "inf"
                raise ValueError
        except ValueError:
            # Not a usable number: show it in red and keep the range that was shown before
            self.hours_box.config(foreground="#dc3c3d")
            return
        self.hours_box.config(foreground="")
        # Leaving the field without a change must not switch the menu, but Enter always does
        if hours != self.hours or (enter and self.range.get() != CUSTOM):
            self.hours = hours
            self.range.set(CUSTOM)
            self.reload()

    def time_range(self):
        """The selected time range, or None for everything."""
        name = self.range.get()
        return pd.Timedelta(hours=self.hours) if name == CUSTOM else RANGES[name]

    def poll(self):
        """Runs five times per second: starts the background reading and collects its result."""
        try:
            if self.job is not None and self.job.done():
                job, self.job = self.job, None
                # Skip a result for a time range that is no longer selected
                if self.job_range == self.time_range():
                    self.show(job.result())
            if self.job is None and time.monotonic() >= self.next_check:
                self.next_check = time.monotonic() + self.refresh / 1000
                self.job_range = self.time_range()
                self.job = self.pool.submit(self.results.update, self.job_range)
        except (OSError, ValueError) as e:
            # For example a network drive that is briefly gone; the next check may work
            self.dot.config(fg="#dc3c3d")
            self.status.config(text=f"Could not read the watcher's files: {e}")
        self.root.after(200, self.poll)

    def show(self, new):
        """Display a result of Results.update()."""
        old, self.latest = self.latest, new
        self.show_status(new)
        # Another time range was chosen: show all of it, even if the user had zoomed in before
        if self.job_range != self.shown_range:
            self.shown_range = self.job_range
            self.plot.auto_x()
            for window in self.open_windows():
                window.show_all()
        # Drawing again without new data would only cost time
        if old is None or old["version"] != new["version"] or old["since"] != new["since"]:
            self.update_peak_list()
            self.draw()
            for window in self.open_windows():
                window.show(new)

    def open_windows(self):
        return [window for window in self.diagnostics.values() if window.is_open()]

    def open_diagnostics(self, name):
        """Open a window of the Diagnostics menu, or bring it to the front if it is open."""
        window = self.diagnostics.get(name)
        if window is None or not window.is_open():
            window = self.diagnostics[name] = DIAGNOSTICS[name](self.root)
            if self.latest is not None:
                window.show(self.latest)
        window.window.lift()
        window.window.focus_set()

    def show_status(self, new):
        entries = [(Path(name).name, e) for name, e in new["files"].items()]
        count = {s: [n for n, e in entries if e["status"] == s]
                 for s in ("done", "failed", "retry", "processing", "skipped")}
        # Files processed before the watcher started to record where the results are
        unknown = [n for n, e in entries if e["status"] == "done" and "output" not in e]
        parts = ["Watcher running" if new["running"] else "Watcher not running"]
        if new["running"] and count["processing"]:
            parts.append(f"processing {count['processing'][-1]}")
        parts.append(f"{len(count['done'])} processed")
        finished = [(e["changed"], n) for n, e in entries if e["status"] == "done" and "changed" in e]
        if finished:
            when, name = max(finished)
            parts.append(f"last: {name} at {when.replace('T', ' ')}")
        self.dot.config(fg="#0aac23" if new["running"] else "#dc3c3d")
        self.status.config(text="   |   ".join(parts))

        def names(items):
            return ", ".join(items[-3:]) + (f" and {len(items) - 3} more" if len(items) > 3 else "")
        problems = [f"{text}: {names(items)}" for text, items in (
            ("Failed", count["failed"]), ("Failed once, will be tried again", count["retry"]),
            ("Result not found or not readable", new["unreadable"]),
            ("Not shown, a _p.h5 file already existed", count["skipped"]),
            ("Not shown, processed by an older watcher version", unknown)) if items]
        self.problems.config(text="     ".join(problems))

    # --- Choosing peaks -------------------------------------------------------
    def update_peak_list(self):
        """Fill the list with the peaks found in the loaded files. Keeps the selection."""
        # dict.fromkeys removes duplicates but keeps the order of the peak list
        peaks = list(dict.fromkeys(p for df, _ in self.latest["data"] for p, _ in df.columns))
        peak_mz = self.latest["peak_mz"]
        if not peaks or (peaks == self.peaks and peak_mz == self.peak_mz):
            return
        if not self.peaks:  # first data: start with a few peaks
            self.colors = dict(zip(peaks[:3], COLORS))
        self.peaks, self.peak_mz = peaks, peak_mz
        self.colors = {p: c for p, c in self.colors.items() if p in peaks}
        self.fill_list()

    def fill_list(self):
        """Write the peaks to the list in the chosen order, at the same scroll position."""
        order = list(range(len(self.peaks)))
        if self.sort_by:
            column, backwards = self.sort_by
            if column == "mz":  # peaks without m/z always go to the end
                sign = -1 if backwards else 1
                order.sort(key=lambda i: sign * self.peak_mz.get(self.peaks[i], sign * np.inf))
            else:
                order.sort(key=lambda i: self.peaks[i], reverse=backwards)
        position = self.list.yview()[0]
        self.list.delete(*self.list.get_children())
        for i in order:
            mz = self.peak_mz.get(self.peaks[i])
            # The row's name (iid) is the peak's position in self.peaks
            self.list.insert("", "end", iid=str(i), values=(self.peaks[i], "" if mz is None else f"{mz:.4f}"))
        self.list.yview_moveto(position)
        self.mark_selection()

    def sort(self, column):
        """Sort by the clicked column; clicking it again reverses the order."""
        self.sort_by = (column, self.sort_by == (column, False))
        self.fill_list()
        self.list.yview_moveto(0)

    def mark_selection(self):
        """Make the lists show exactly the peaks in self.colors, and the set they belong to."""
        self.selected.config(text=f"Peaks selected: {len(self.colors)}")
        self.clear_button.state(["!disabled" if self.colors else "disabled"])
        self.list.selection_set([str(i) for i, p in enumerate(self.peaks) if p in self.colors])
        # Peaks of a set that are not in the data can't be selected, so they don't count here
        self.set_list.selection_set([str(i) for i, peaks in enumerate(self.sets.values())
                                     if self.colors and set(peaks) & set(self.peaks) == set(self.colors)])

    def on_click(self, event):
        if self.list.identify_region(event.x, event.y) == "cell":
            row = self.list.identify_row(event.y)
            self.list.focus_set()
            self.list.focus(row)
            self.toggle(row)

    def toggle(self, row):
        """Switch one peak on or off."""
        if not row:
            return
        peak = self.peaks[int(row)]
        if peak in self.colors:
            del self.colors[peak]
        else:
            # The other peaks keep their color; the new one gets the first free color
            free = [c for c in COLORS if c not in self.colors.values()]
            if not free:
                return
            self.colors[peak] = free[0]
        self.set_note.config(text="")
        self.mark_selection()
        self.draw()

    def clear_selection(self):
        """Switch all peaks off, to start again with an empty graph."""
        self.colors = {}
        self.set_note.config(text="")
        self.mark_selection()
        self.draw()

    # --- Peak sets ------------------------------------------------------------
    def read_sets(self):
        """Read the saved peak sets. Raises ValueError if the file is not usable."""
        if not self.sets_path.exists():
            return {}
        sets = json.loads(self.sets_path.read_text(encoding="utf-8"))
        if not isinstance(sets, dict) or not all(
                isinstance(peaks, list) and all(isinstance(p, str) for p in peaks)
                for peaks in sets.values()):
            raise ValueError("it does not contain peak sets")
        return self.sorted_sets(sets)

    @staticmethod
    def sorted_sets(sets):
        """In alphabetical order, without regard to upper and lower case."""
        return dict(sorted(sets.items(), key=lambda item: item[0].lower()))

    def change_sets(self, name, peaks):
        """Save a peak set, or delete it if peaks is None."""
        try:
            # Read again first: another viewer may have saved sets in the meantime. If the file
            # is damaged, this stops here instead of replacing it.
            sets = self.read_sets()
            if peaks is None:
                sets.pop(name, None)
            else:
                sets[name] = peaks
            sets = self.sorted_sets(sets)
            # Write to a second file first, so a crash can't leave a half-written file
            tmp = self.sets_path.with_suffix(".tmp")
            tmp.write_text(json.dumps(sets, indent=2, ensure_ascii=False), encoding="utf-8")
            os.replace(tmp, self.sets_path)
        except (OSError, ValueError) as e:
            messagebox.showerror("AutoOpenTof Live Viewer", f"Could not save the peak sets in\n"
                                 f"{self.sets_path}\n\n{e}", parent=self.root)
            return
        self.sets = sets
        self.fill_sets()

    def fill_sets(self):
        self.set_list.delete(*self.set_list.get_children())
        for i, (name, peaks) in enumerate(self.sets.items()):
            # The row's name (iid) is the position of the set
            self.set_list.insert("", "end", iid=str(i), values=(f"{name} ({len(peaks)})",))
        if not self.sets:
            self.set_list.insert("", "end", iid="hint", values=("Right-click a peak to add",), tags="hint")
        self.mark_selection()

    def use_set(self, row):
        """Select the peaks of a set instead of the current ones."""
        if row in ("", "hint") or not self.peaks:
            return
        wanted = list(self.sets.values())[int(row)]
        found = [p for p in wanted if p in self.peaks]
        missing = [p for p in wanted if p not in self.peaks]
        self.set_note.config(text="Not in the data: " + ", ".join(missing) if missing else "")
        if found:
            # Colors in the order of the set, so a set always looks the same
            self.colors = dict(zip(found, COLORS))
            self.mark_selection()
            self.draw()

    def peak_menu(self, event):
        """Right-click on the peak list."""
        menu = tk.Menu(self.root, tearoff=False)
        menu.add_command(label="Save selected peaks as peak set...", command=self.save_set,
                         state="normal" if self.colors else "disabled")
        menu.tk_popup(event.x_root, event.y_root)

    def set_menu(self, event):
        """Right-click on a peak set."""
        row = self.set_list.identify_row(event.y)
        if row in ("", "hint"):
            return
        name = list(self.sets)[int(row)]
        menu = tk.Menu(self.root, tearoff=False)
        menu.add_command(label=f'Replace "{name}" with selected peaks',
                         command=lambda: self.save_set(name),
                         state="normal" if self.colors else "disabled")
        menu.add_command(label=f'Delete "{name}"', command=lambda: self.delete_set(name))
        menu.tk_popup(event.x_root, event.y_root)

    def save_set(self, name=None):
        """Save the selected peaks. Asks for a name if none is given."""
        peaks = list(self.colors)
        if name is None:
            name = simpledialog.askstring("Save peak set", "Name for these peaks:\n" + ", ".join(peaks),
                                          parent=self.root)
            name = (name or "").strip()
            if not name:
                return
        if name in self.sets and not messagebox.askokcancel(
                "Save peak set", f'Replace the peaks in "{name}"?\n\n'
                f'Now: {", ".join(self.sets[name])}\nNew: {", ".join(peaks)}', parent=self.root):
            return
        self.change_sets(name, peaks)

    def delete_set(self, name):
        if messagebox.askokcancel("Delete peak set", f'Delete the peak set "{name}"?', parent=self.root):
            self.change_sets(name, None)

    # --- Drawing --------------------------------------------------------------
    def toggle_stack(self):
        """Switch between one axis for all peaks and a separate axis for each peak."""
        self.stacked = not self.stacked
        self.stack_button.config(text="Unstack axes" if self.stacked else "Stack axes")
        self.draw()

    def draw(self):
        if self.latest is None:
            return
        data, since = self.latest["data"], self.latest["since"]
        # The zeros/cals switch has no effect if no loaded file marks any
        can_hide = any(not ambient.all() for _, ambient in data)
        self.hide_box.state(["!disabled" if can_hide else "disabled"])

        panels = []
        for unit, label in UNITS.items():
            lines = []
            for peak, color in self.colors.items():
                series = build_series(data, (peak, unit), since, AVERAGES[self.average.get()],
                                      self.hide.get())
                if series is not None:
                    lines.append(Line(peak, *series, color, mz=self.peak_mz.get(peak)))
            if self.stacked:
                # One panel per peak. They are low, so only the short unit fits next to them
                short = "ions/s" if unit == "uncalibrated" else label
                panels += [Panel((unit, line.name), short, [line]) for line in lines]
            elif lines:
                panels.append(Panel(unit, label, lines))
        self.plot.draw(panels, self.log.get(),
                       "Select one or more peaks on the left" if data else "No results yet")


def main():
    # add_help=False: the help option is defined below, so that --options shows it as well
    parser = argparse.ArgumentParser(
        description="Show the results of watch_folder.py in a window that updates by itself.",
        epilog=HELP_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False,
    )
    parser.add_argument("--help", "--options", "-h", action="help",
                        help="Show this overview and exit")
    parser.add_argument("--config", "-c", metavar="FILE",
                        help="Configuration file (.yaml), the same one as for the watcher. "
                             "If left out, a window opens to select it")
    parser.add_argument("--refresh", type=float, default=5, metavar="SECONDS",
                        help="How often to check for new results (default: %(default)s)")
    args = parser.parse_args()

    if sys.platform == "win32":
        # Without this, Windows enlarges the window on high-resolution screens and blurs it
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)

    root = tk.Tk()
    config = args.config or filedialog.askopenfilename(
        title="Select the watcher's configuration file", filetypes=[("YAML files", "*.yaml *.yml")])
    if not config:
        return
    try:
        with open(config, "r", encoding="utf-8") as f:
            if "data_inputs" not in yaml.safe_load(f):
                raise ValueError("there is no data_inputs section in it")
    except (OSError, ValueError, TypeError, yaml.YAMLError) as e:
        messagebox.showerror("AutoOpenTof Live Viewer", f"Not a usable configuration file:\n{config}\n\n{e}")
        return

    LiveView(root, config, args.refresh)
    root.mainloop()


if __name__ == "__main__":
    main()
