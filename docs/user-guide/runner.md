# Three ways of calling "do-it" file
opentof-doit --config path/to/my_config.yaml
python examples/run_do_it.py --config path/to/my_config.yaml
ot.run_do_it("path/to/my_config.yaml")

# Raw output: uncalibrated data
Set `raw_output: true` under `data_outputs` in the configuration file to ignore zeros and
calibrations. The fitted peak areas are then written to Tofware-style `_p.h5` files in a
`Processed` folder next to the raw data, or inside `processed_dir` if that is set. No CSV is
written, and the OpenTof state file is only written if `export_ot_h5: true` is set.

# Processing new files automatically
New to this? Start with the [step-by-step tutorial](automatic-processing.md). This section is the
reference.

`examples/watch_folder.py` watches the `directory_path` of a configuration file and processes each
new file by itself as soon as it is finished:

```
python examples/watch_folder.py --config my_config.yaml
python examples/watch_folder.py --config my_config.yaml --raw-output
```

- **Peak list and calibrants can come from Tofware files**, see below.
- **Zeros and calibrations are optional.** They are used if a file contains them. Peaks without a
  usable calibration get a column named `<peak>_uncalibrated` instead of `<peak>_ppb`.
- **`--raw-output`** writes `_p.h5` files as described above. As in Tofware's own files, the areas in them
  are in ions per extraction. Tofware, opentof and the viewer convert them to ions/s. If you read the files
  with your own scripts, multiply `PeakData` by 1e9 / `TofPeriod` (an attribute of `TimingData`). Files with
  no `Signal Unit` attribute that were written by earlier versions of opentof already contain ions/s.
- **Existing `_p.h5` files** are never replaced unless you add `--overwrite`.
- **Files already in the folder** at the very first start are ignored. Add `--process-existing` to
  include them. After a restart, files that arrived in the meantime are processed.
- **A file counts as finished** when its size has not changed for 60 s (`--settle`) and, on
  Windows, no program has it open for writing.
- **A file that fails** is tried twice, then skipped. Settings, logs and the list of processed files
  are in a folder named `<config name>_watcher` next to the configuration file. To process
  all files in the folder again, start the watcher once with `--reprocess-all` (for raw output together
  with `--overwrite`). For a single file, stop the watcher and delete its entry from `state.json`.
- **No OpenTof state file** is saved by default, unlike with a normal `opentof-doit` run. It contains
  an uncompressed copy of all raw spectra, so it can be many times larger than the raw file. Set
  `export_ot_h5: true` under `data_outputs` to save one for each file anyway.

Stop the watcher with Ctrl+C. Run `python examples/watch_folder.py --help` (or `--options`) for all
options and the most important settings of the configuration file.

## Starting from a window
`examples/start_panel.py` opens a small window to choose the options and to start the watcher and
the viewer (see below) with a button. Together they are called OpenTof-NRT (near real time).

**On Windows, double-click `Start OpenTof-NRT.bat`** in the main opentof folder. No knowledge of Python
is needed:

- The first time, it sets everything up in a folder named `.venv_panel` next to it. This takes a few
  minutes and needs an internet connection. If Python is missing, it offers to install it.
- After that, the panel opens right away. The setup is repeated only if the opentof folder was moved
  or a new version of opentof needs other packages.
- If you downloaded opentof as a .zip file, extract it first. Windows may show a warning ("Windows
  protected your PC") because the file comes from the internet.
- To start over, delete the `.venv_panel` folder.

If you already have a Python environment with opentof, you can also start the panel there:

```
python examples/start_panel.py
```

In the panel:

1. Select the configuration file. The panel shows the folder to watch, the peak list and the mass cal
   file, and tells you if something is missing. "Browse..." next to each of them saves another choice
   in the configuration file and leaves the rest of it as it is. "Edit" opens the file in a text editor.
2. Choose the options and click "Start watcher". It opens in its own window, where its messages
   appear. To stop it, click "Stop watcher" or press Ctrl+C in that window. If it could not start, the
   reason is shown there.
3. Click "Open viewer".

The panel can be closed at any time, the watcher and the viewer keep running. It remembers the
choices for the next time, except for replacing existing `_p.h5` files, which has to be chosen again
each time. The "Command" lines show how to do the same without the panel. On systems other than
Windows, the watcher's messages appear in the terminal from which the panel was started.

## Using Tofware peak list and calibrant files
For the watcher, `peak_list` and `calibrants` can be the path of a file instead of a list (this does
not work with `opentof-doit`):

```yaml
workflow_settings:
  peak_fitting:
    peak_list: "D:/my_folder/my_peaklist.txt"     # peak list saved from Tofware

calibrants: "D:/my_folder/my_masscal.cal"         # or a short peak list (.txt)
```

- From a `.cal` file, only the calibrants that are selected for use in the file are taken.
- Entries without a formula, such as `<unknown0001>`, are skipped. The `fit` and `def` columns
  are not considered: opentof fits every peak, also those that Tofware integrates (`def` = 0).
- Only the ions are used. Their masses are calculated from the formulas.
- The files are read when the watcher starts. Restart it after changing them.
- The names in `calibration_tank_concentrations` must be written exactly as in the peak list, for
  example `C3H7O+` and not `C3H6OH+`. The watcher lists the peaks for which no entry was found.
- Large peak lists make the processing much slower.

## If good calibrants are rejected
For each calibrant, opentof takes the tallest peak within a search window. By default the window is
1/1000 of the spectrum length wide, which can include a taller neighboring peak. One wrong peak
distorts the whole fit, so other, good calibrants may be rejected as well. A narrower window helps:

```yaml
workflow_settings:
  mass_calibration:
    search_range: 46     # full width in samples, i.e. 23 on each side
```

The window must still be wide enough to contain the calibrant peak when the mass calibration stored
in the file is slightly off. The log lists the error of each calibrant and any that were rejected.

## Comparing with Tofware: isotope reallocation
After the fit, opentof adds the signal of each ion's own isotopes (mainly from 13C) to its peak area,
so the area represents the whole compound. Tofware does this only if "Reallocate isotope signal" is
ticked. The areas are otherwise a few percent apart, more for ions with more carbon atoms (3.6% for
C3H7O+, 6.7% for C6H7+). To turn it off in opentof:

```yaml
workflow_settings:
  peak_fitting:
    isotope_reallocation: false     # default: true
```

Use the same choice for all files of a dataset, including those with the calibrations. Files that were
already processed keep their values until they are processed again.

# Viewing the results as they come in
`examples/live_view.py` opens a window that shows the watcher's results and updates by itself. Start
it in a second terminal with the same configuration file:

```
python examples/live_view.py --config my_config.yaml
```

- **It only reads the results**, so it can be opened and closed at any time without affecting processing.
- **Peaks** are selected in the list on the left, up to eight at once. Click on "Peak" or "m/z" at the
  top of the list to sort it. Values in ppb and uncalibrated values (ions/s) are shown in separate
  panels.
- **Peak sets**: right-click the peak list to save the selected peaks under a name. The names appear
  in the small list above, with the number of peaks in parentheses; a click on one selects its peaks.
  Peaks that are not in the data, for example after a change of the peak list, are named below the list.
  They stay in the set. Right-click a name to replace its peaks with the current selection or to delete
  it. The sets are saved in `<config name>_peak_sets.json`
  next to the configuration file.
- **"Clear selection"** switches all peaks off.
- **"Stack axes"** gives every peak its own y axis, one above the other, which helps to compare peaks
  of very different size. "Unstack axes" puts them back together.
- **Zeros and calibrations** are hidden by default. This only works for CSV results, because `_p.h5`
  files don't contain the information.
- **"Last 24 hours"** and the other time ranges count back from the newest data. Times are in UTC.
- **"Last x hours"**: type any number into the "hours" field and press Enter, for example 0.5 for the
  last 30 minutes. For short ranges, a shorter "Average" shows more detail.
- **Zooming in** stops the plot from following new data. The buttons below the graph resume it:
  "autoX" shows the whole time range, "autoY" fits the y axis to the data in the visible time range.
- **"Info"** shows the name, m/z, time and value of the point next to the mouse, and the minimum and
  maximum of the line. With averaging, these are the averaged values.
- **"Diagnostics"** opens windows that show how well the processing worked, see
  [Diagnostics](#diagnostics).
- **The bottom of the window** shows whether the watcher is running and which files failed.
- **Delay:** a file is processed only after it is finished, so the length of the recordings
  determines how far the plot is behind.

## Diagnostics
The "Diagnostics" menu of the viewer has four entries. They show all files in the time range that is
selected in the main window, and update by themselves.

- **Mass cal:** the mass calibration parameters and the error of every calibrant over time. It also lists
  the calibrants that opentof rejected. p1 and p2 are given in nanoseconds. p2 can differ from the value
  in Tofware by a constant, because the time of flight may be counted from a different start.
- **Peak width:** resolving power (left axis), and intercept and slope (right axes) of the line that
  opentof fits to the peak widths of each file: FWHM = slope * m/z + intercept. Each axis has the color of
  its line. Slope and intercept often change in opposite directions, so that the peak width itself changes
  much less than either of them. The resolving power is the number in opentof's own graph: the value of
  its resolving power fit (the red line) at the highest m/z. That m/z is taken from the first file and
  used for all files.
- **Peak shape:** the peak shapes of all files on top of each other, from light blue (oldest) to dark blue
  (newest). The file chosen in the menu is shown in orange. "Log scale" makes differences in the tails
  visible.
- **Baseline:** average height of the baseline (left axis) and noise level (right axis). The baseline is a
  curve along the spectrum that follows the smoothed minimum of the signal, raised by the noise level.
  Both numbers are from the reference spectrum of each file.

**Graphs of a single file:** choose a file and click the button next to it, or click directly on a point
in "Peak width" or "Baseline". This opens the graph that opentof saved in the results folder
(`peak_width.png`, `peak_shape.png` or `baseline_subtraction.png`). "Previous file" and "Next file" step
through the files, and the magnifying glass zooms in. Every click on a point opens a new window, so files
can be compared next to each other. The graphs are only available with `save_plots: true` in the
configuration file.

**Files processed by an older version of the watcher** may have no mass calibration, baseline or
resolving power values, and CSV results no peak width. They have to be processed again to be included. The saved graphs are shown
anyway.
