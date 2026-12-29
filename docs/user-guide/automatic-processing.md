# Tutorial: processing new files automatically (OpenTof-NRT)

This tutorial shows how to let OpenTof process new files by itself while an instrument is measuring,
and how to look at the results as they come in. This part of OpenTof is called **OpenTof-NRT**, for
"near real time". Two programs work together:

- The **watcher** looks for new raw `.h5` files in a folder and processes each one as soon as it is
  finished.
- The **viewer** is a window that plots the results and updates by itself.

**How soon you see the results depends on the length of your files.** A file is only processed when its
recording is finished, which then usually takes a few minutes. If the instrument writes a new file every
two hours, the first data of a file appear after a little more than two hours. Shorter files give
faster updates.

Both use the same **configuration file**, which contains the folder to watch and all processing
settings. There are three ways to start them. They do the same thing, so choose the one you like:

| | Way to start | Good for |
|---|---|---|
| [A](#a-double-click) | Double-click `Start OpenTof-NRT.bat` | Everyone. No knowledge of Python needed (Windows only) |
| [B](#b-start-panel-from-powershell) | Start panel from PowerShell | You already use a Python environment, but like to choose the options in a window |
| [C](#c-watcher-and-viewer-directly) | Watcher and viewer directly | Experienced users, and starting them from your own scripts |

## Before you start

### 1. Get OpenTof
Download the repository as a .zip file and **extract it**, or clone it with git. This tutorial assumes
that it is in `C:\OpenTof\opentof`. This is the folder that contains `Start OpenTof-NRT.bat`,
`pyproject.toml` and the folder `examples`.

### 2. Make a configuration file
Copy `examples\config_template.yaml` to a folder of your own, for example to `D:\Data\my_config.yaml`,
and open the copy in a text editor. These are the settings to check first:

```yaml
data_inputs:
  directory_path: "D:/Data/Raw"             # the folder to watch

data_outputs:
  plot_dir: "D:/Data/Results"               # where plots and CSV files go

workflow_settings:
  peak_fitting:
    peak_list: "D:/Data/my_peaklist.txt"    # peak list saved from Tofware

calibrants: "D:/Data/my_masscal.cal"        # mass calibration file saved from Tofware
```

- **You can also choose these files and folders later in the start panel**, except for `plot_dir`. It has
  a "Browse..." button for each and saves your choice in this file.
- **Leave the rest of the file as it is** for a first try.
- **Use forward slashes** (`/`) in paths, also on Windows.
- **The indentation matters.** Use spaces, not tabs.
- **Peak list and calibrants:** the template has a list of ions for each. You can edit these lists, or
  replace them with the path of a file as shown above. In that case, also delete the lines with the
  ions (`- "CH4SH+"` and so on). See
  [Using Tofware peak list and calibrant files](runner.md#using-tofware-peak-list-and-calibrant-files).

### 3. Choose the kind of output

| | Default | Raw output |
|---|---|---|
| **Result** | One CSV file per raw file | Tofware-style `_p.h5` file in a `Processed` folder next to the raw data |
| **Values** | ppb where a calibration is available, otherwise uncalibrated | Uncalibrated peak areas (stored in ions/extraction as in Tofware, shown in ions/s) |
| **Zeros and calibrations** | Used if the file contains them | Ignored |

You choose this when you start the watcher.

**For ppb values, also check the section `quantification`** in the configuration file. It contains the
flows of the zeros and calibrations (`zero_flow`, `cal_flow`) and the concentrations of your calibration
cylinder (`calibration_tank_concentrations`). The names there must be written exactly as in the peak
list, for example `C3H7O+` and not `C3H6OH+`. For peaks that are not listed, `default_tank_conc` is used
(1000 ppb in the template), so their ppb values are wrong unless that happens to be right. The watcher
lists these peaks when it starts.

## A. Double-click
1. Double-click `Start OpenTof-NRT.bat` in the OpenTof folder.
    - If Windows shows "Windows protected your PC", click "More info" and "Run anyway". The warning
      appears because the file was downloaded from the internet.
    - **The first time**, a black window opens and installs everything that is needed. This takes a few
      minutes and needs an internet connection. If Python is missing, it offers to install it.
    - After that, the start panel opens right away.
2. Continue with [Using the start panel](#using-the-start-panel).

## Using the start panel

![Start panel](../assets/images/automatic-processing_md/start_panel.png)

1. **Configuration file:** click "Browse..." and select your file. The panel shows the folder to watch,
   the peak list and the mass cal file. If something is missing, it says so in red.
    - **To change one of the three**, click "Browse..." next to it. Your choice is saved in the
      configuration file right away; the rest of that file stays as it is. If the file contains a typed
      list of ions, the panel asks before replacing it.
    - **If the watcher is running**, stop it and start it again to use the new choice.
2. **Watcher:** choose the options and click "Start watcher". A window opens in which the watcher prints
   its messages. After a while, the panel shows "Running".
    - **Raw output** writes `_p.h5` files instead of CSV files, see above.
    - **Also process files that are already in the folder**: otherwise only files that arrive from now
      on are processed. This only has an effect the first time a folder is watched.
    - **Process all files in the folder again**: use this after changing the settings, for example. It
      only applies to this start. For raw output, also tick "Replace _p.h5 files"; otherwise files that
      already have a `_p.h5` file are left as they are.
3. **Viewer:** click "Open viewer".

You can close the panel, the watcher and the viewer keep running. **To stop the watcher**, click
"Stop watcher", or press Ctrl+C in its window. If a file is being processed, the panel asks whether to
finish it first. Otherwise, that file is processed again after the next start. The panel remembers your choices for the next time.

The "Command" lines show the commands behind the two buttons. You can copy them for way C. If a
path or command does not fit, make the window wider.

## B. Start panel from PowerShell

### Set up the environment (only once)
If you have used `Start OpenTof-NRT.bat` before, there already is an environment in the folder
`.venv_panel` that you can use. Skip this step, and write `.venv_panel` instead of `.venv` below.

Otherwise, open PowerShell and create one (Python 3.12 or newer is needed):

```powershell
cd C:\OpenTof\opentof
py -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -e .
```

If PowerShell says that **running scripts is disabled on this system**, run this line and then activate
the environment again. It only applies to the PowerShell window that is open:

```powershell
Set-ExecutionPolicy -Scope Process RemoteSigned
```

### Start the panel
In every new PowerShell window, go to the OpenTof folder and activate the environment first. The
beginning of the line then shows `(.venv)`:

```powershell
cd C:\OpenTof\opentof
.\.venv\Scripts\Activate.ps1
python examples\start_panel.py
```

To open it with a certain configuration file:

```powershell
python examples\start_panel.py --config D:\Data\my_config.yaml
```

Continue with [Using the start panel](#using-the-start-panel). PowerShell is busy until you close the
panel.

## C. Watcher and viewer directly
You need the same environment as for way B. Open **two PowerShell windows**, because the watcher and
the viewer each keep one busy, and in both run:

```powershell
cd C:\OpenTof\opentof
.\.venv\Scripts\Activate.ps1
```

**In the first window, start the watcher.** Use one of these lines:

```powershell
# CSV files, calibrated where possible
python examples\watch_folder.py --config D:\Data\my_config.yaml

# Raw output: uncalibrated _p.h5 files
python examples\watch_folder.py --config D:\Data\my_config.yaml --raw-output

# The same, and also process the files that are already in the folder
python examples\watch_folder.py --config D:\Data\my_config.yaml --raw-output --process-existing

# Raw output, and process all files in the folder again (replaces the existing _p.h5 files)
python examples\watch_folder.py --config D:\Data\my_config.yaml --raw-output --overwrite --reprocess-all
```

**In the second window, start the viewer** with the same configuration file:

```powershell
python examples\live_view.py --config D:\Data\my_config.yaml
```

Press Ctrl+C in the first window to stop the watcher. The button in the start panel works as well.

- Put paths that contain spaces in quotation marks: `--config "D:\My Data\my_config.yaml"`.
- You can also skip activating the environment and call its Python directly:
  `.\.venv\Scripts\python.exe examples\watch_folder.py --config D:\Data\my_config.yaml`.

### Options
`--help` or `--options` shows all options with explanations:

```powershell
python examples\watch_folder.py --options
python examples\live_view.py --options
```

| Watcher | Meaning | Default |
|---|---|---|
| `--config FILE` | Configuration file, always needed | |
| `--raw-output` | Write uncalibrated `_p.h5` files | off |
| `--process-existing` | Also process files that are already there, only the first time a folder is watched | off |
| `--reprocess-all` | Process all files in the folder again. Leave it out at the next start | off |
| `--overwrite` | Replace existing `_p.h5` files, **including ones written by Tofware** | off |
| `--interval SECONDS` | How often to look for new files | 30 |
| `--settle SECONDS` | How long a file must be unchanged before it is processed | 60 |
| `--timeout MINUTES` | Give up on a file after this time, 0 for never | 120 |

| Viewer | Meaning | Default |
|---|---|---|
| `--config FILE` | Configuration file; a window asks for it if left out | |
| `--refresh SECONDS` | How often to check for new results | 5 |

## What the watcher shows
This is what you see when a file has been processed (dates and paths shortened):

```
10:06:33 [INFO] peak_list: 262 ions from my_peaklist.txt
10:06:33 [INFO] Watching D:\Data\Raw for *.h5, writing uncalibrated _p.h5 files. Ctrl+C to stop.
10:07:33 [INFO] Processing Monitoring_01.h5
10:08:22 [INFO] Took 49 s, details in D:\Data\my_config_watcher\Monitoring_01.log
10:08:22 [INFO] Done: Monitoring_01.h5
```

- **Nothing seems to happen at first.** A file has to be unchanged for 60 s before it is processed, and
  the watcher only looks every 30 s. With an empty folder, it just waits.
- **After a restart**, the watcher continues with the files that arrived in the meantime. Files that
  are done are not processed again.
- **When all files are processed again**, the viewer shows each file's results once it is finished.
- **Logs** are in the folder `my_config_watcher` next to the configuration file.

## Using the viewer

![Live viewer with simulated data](../assets/images/automatic-processing_md/live_view.png)

*The data in this picture are simulated.*

- **Peaks:** click on peaks in the list to show or hide them, up to eight at once.
- **Peak sets:** right-click the peak list to save the selected peaks under a name, for example
  "Aromatics". The names appear in the small list above with the number of peaks in parentheses, and a
  click on one selects its peaks. "Peaks selected" shows how many peaks are selected at the moment.
  Right-click a name to replace or delete the set.
- **Time range:** choose one from the menu, or type a number into the "hours" field and press Enter, for
  example 0.5 for the last 30 minutes.
- **Zoom** with the magnifying glass below the plot. "autoX" and "autoY" go back to the full view.
- **"Clear selection"** switches all peaks off, so you can start again.
- **"Stack axes"** gives every peak its own axis.
- **"Diagnostics"** shows how well the processing worked, for all files at once: mass calibration, peak
  width, peak shape and baseline. A click on a point in "Peak width" or "Baseline" opens the graph that
  opentof saved for that file. See [Diagnostics](runner.md#diagnostics).

![Peak width window with simulated data](../assets/images/automatic-processing_md/diagnostics.png)

*The data in this picture are simulated.*

All functions are described in
[Viewing the results as they come in](runner.md#viewing-the-results-as-they-come-in).

## If something does not work

| Problem | What to do |
|---|---|
| The watcher's window shows "Failed" for a file | The message names a log file. The reason is usually near its end |
| "Skipped ... already exists" | There already is a `_p.h5` file, maybe from Tofware. Move it away, or use `--overwrite`. Skipped files are not tried again by themselves, see the next two lines |
| All files should be processed again | Stop the watcher and start it with "Process all files in the folder again" in the start panel or with `--reprocess-all`. For raw output, also use "Replace _p.h5 files" or `--overwrite` |
| Only one file should be processed again | Stop the watcher, delete the entry of the file from `state.json` in the `my_config_watcher` folder, and start the watcher again. For raw output, also move the old `_p.h5` file away |
| Changes to the configuration file have no effect | Restart the watcher. It only reads the file when it starts |
| Good calibrants are rejected | See [If good calibrants are rejected](runner.md#if-good-calibrants-are-rejected) |
| Peak areas are thousands of times too high in Tofware | The `_p.h5` files are from an older version of OpenTof, which stored another unit. Process them again, see the line "All files should be processed again" |
| Peak areas differ from Tofware | Use the same setting for isotope reallocation in both programs, see [Comparing with Tofware](runner.md#comparing-with-tofware-isotope-reallocation). `mode: "standard"` under `peak_width` can also bring the results closer |
| `python` or `py` is not found | Install Python from [python.org](https://www.python.org/downloads/), then open a new PowerShell window |
| `No module named ...` | The environment is not active. The line in PowerShell must begin with `(.venv)` |
| `Start OpenTof-NRT.bat` does not work any more | Delete the folder `.venv_panel` and double-click the file again |
