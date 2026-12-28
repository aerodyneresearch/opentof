"""
AutoOpenTof Folder Watcher
--------------------------
Watches a folder and processes every new raw .h5 file with the OpenTof DO-IT
workflow, using the settings from a normal DO-IT configuration YAML file.

    python examples/watch_folder.py --config my_config.yaml
    python examples/watch_folder.py --config my_config.yaml --raw-output

Default mode writes a CSV per file. Zeros and calibrations are used if the file
contains them. If it doesn't, the file is still processed, and columns without a
calibration are named "<peak>_uncalibrated" instead of "<peak>_ppb".

--raw-output ignores zeros and calibrations and writes the fitted peak areas to
Tofware-style _p.h5 files in a "Processed" folder.

Stop the watcher with Ctrl+C, or with the button in the start panel. It remembers what it has done, so after a restart
it carries on with the files that arrived in the meantime. To process the files in the
folder again, for example with other settings, start it once with --reprocess-all.

To see the results as they come in, run examples/live_view.py with the same --config.
--help (or --options) lists all options. examples/start_panel.py offers them in a window.
"""

import argparse
import copy
import ctypes
import glob
import json
import logging
import os
import subprocess
import sys
import threading
import time
from datetime import datetime
from pathlib import Path

import h5py
import yaml

# Files written by Tofware or OpenTof, not raw data
IGNORED_ENDINGS = ("_IF.h5", "_p.h5", "opentof_deployment.h5")

# How often a file is tried before the watcher gives up on it
MAX_ATTEMPTS = 2

# Code run in a separate Python process for each file. Importing opentof raises the
# process to HIGH priority. That is set back to normal here, because the watcher may
# run on the instrument computer, where data acquisition has to come first.
# Afterwards it notes where the results went and which time they cover, for the live viewer.
# The "details" file gets the mass calibration of each time interval, the peaks' m/z, and the
# results for peak width and baseline, for the viewer's Diagnostics menu.
CHILD_CODE = """
import json, logging, sys, psutil, yaml
from pathlib import Path
import numpy as np
from opentof.runner import PipelineRunner
psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
config_path, result_path, details_path = sys.argv[1:]
with open(config_path, encoding="utf-8") as f:
    runner = PipelineRunner(yaml.safe_load(f))
deployment = runner.run()
times = deployment.timestamps
paths = runner.run_summary["export_paths"]
result = {"output": paths["csv"] if "csv" in paths else paths["processed_h5"][0],
          "start": str(times.min()), "end": str(times.max())}
with open(result_path, "w", encoding="utf-8") as f:
    json.dump(result, f)

def mass_cal():
    cal, mode = deployment.calibration, int(deployment.calibration["mass_cal_mode"])
    params = np.array(cal["batch_params"], dtype=float)
    # OpenTof fits the sample number. Convert to time of flight in ns, as shown in Tofware.
    # This works for the equations of the form p1 * f(m) + p2 (modes 0 to 2).
    in_ns = mode <= 2
    if in_ns:
        t0, dt = deployment.tof_axis[0], deployment.tof_axis[1] - deployment.tof_axis[0]
        params[:, 0] *= dt
        params[:, 1] = params[:, 1] * dt + t0
    used = cal["calibrants"]["calibrants"].tolist()
    return {
        "mode": mode, "in_ns": in_ns,
        "times": [str(t) for t in cal["midpoint_timestamps"]],
        "params": params.tolist(),
        "calibrants": used,
        "calibrant_mz": cal["calibrants"]["mass"].astype(float).tolist(),
        "ppm": np.array(cal["batch_deviations"], dtype=float).tolist(),
        "rejected": [str(c) for c in runner.cfg.get("calibrants", []) if c not in used],
    }

def peak_mz():
    peaks = deployment.peak_list
    return {str(p): float(m) for p, m in zip(peaks["peaks"], peaks["centers"])}

def folder():
    # Where OpenTof saved its plots; same rule as in PipelineRunner
    base = deployment.plot_dir or Path.home() / "OpenTof"
    return str((Path(base) / deployment.plot_subdir).resolve())

def peak_width():
    # FWHM = slope * m/z + intercept
    slope, intercept = deployment.peak_width_coeffs
    result = {"slope": float(slope), "intercept": float(intercept)}
    # The red line in the right graph of peak_width.png: resolving power = a * (m/z) ** b.
    # OpenTof keeps it as a function, so calculate a and b back from two of its values.
    power = deployment.resolving_power_function
    result["rp_a"] = float(power(1.0))
    result["rp_b"] = float(np.log(power(np.e) / power(1.0)))
    # OpenTof writes the value at this m/z into the graph: the last whole number in the data
    result["rp_mz"] = int(np.floor(deployment.peak_width_scatter["masses"].max()))
    return result

def baseline():
    # The baseline is a curve along the spectrum, so its average stands for its height.
    # It already contains the noise level, which OpenTof adds to the smoothed minimum.
    found = deployment.baseline
    return {"noise": float(found["global_noise_level"]),
            "mean": float(np.mean(found["adjusted_baseline"]))}

# A problem here must not make a file fail that was processed successfully, and a problem
# with one of these must not lose the others
details = {}
for collect in (mass_cal, peak_mz, folder, peak_width, baseline):
    try:
        details[collect.__name__] = collect()
    except Exception:
        logging.exception(f"Could not save {collect.__name__} for the live viewer")
with open(details_path, "w", encoding="utf-8") as f:
    json.dump(details, f)
"""

# Reads a Tofware peak list (.txt) or a calibrant file (.cal) with OpenTof's own functions
# and prints the ions as JSON. Also a separate process, because of the priority (see above).
LIST_CODE = """
import json, sys
from pathlib import Path
from opentof.mass_calibration import load_calibrants
from opentof.utils import load_peak_list, return_mass
path = Path(sys.argv[1])
if path.suffix.lower() == ".cal":
    names, skipped = list(load_calibrants(path)), []  # only the ones selected for use
else:
    _, names, skipped = load_peak_list(path)          # without <unknown...> entries
ions = []
for name in dict.fromkeys(names):                     # removes duplicates, keeps the order
    try:
        ok = (return_mass(name) or 0) > 0
    except Exception:
        ok = False
    (ions if ok else skipped).append(name)
print("RESULT" + json.dumps([ions, skipped]))
"""

# The watcher updates a small "heartbeat" file this often (seconds), so that the live
# viewer can tell whether the watcher is running, even while a long file is processed
HEARTBEAT = 10


class StopRequested(Exception):
    """Raised when the start panel has asked the watcher to stop."""


# Shown at the end of --help. The settings are only the ones that matter most for the watcher.
HELP_EPILOG = """\
examples:
  python examples/watch_folder.py --config my_config.yaml
  python examples/watch_folder.py --config my_config.yaml --raw-output --process-existing
  python examples/watch_folder.py --config my_config.yaml --raw-output --overwrite --reprocess-all

important settings in the configuration file:
  data_inputs:
    directory_path        Folder to watch
    pattern               Which files to process, normally "*.h5"
  data_outputs:
    plot_dir              Folder for the plots and CSV files
    processed_dir         Where to create the "Processed" folder for _p.h5 files
                          (default: next to the raw data)
    raw_output            true: same as --raw-output
  workflow_settings:
    peak_fitting:
      peak_list           Ions to fit: a list, or the path of a Tofware peak list (.txt)
      isotope_reallocation  Tofware's "Reallocate isotope signal", true or false
  calibrants              Ions for the mass calibration: a list, or the path of a .cal file
  All settings are explained in examples/config_template.yaml.

Stop the watcher with Ctrl+C. After a restart it continues where it stopped.
To choose the options in a window instead, run examples/start_panel.py.
"""


# ------------------------------------------------------------------------------
# Is a file finished?
# ------------------------------------------------------------------------------
def is_open_for_writing(path):
    """
    Return True if another program still has the file open for writing.

    Windows only: we ask to open the file while refusing to share it with writers,
    which Windows denies as long as a writer has it open. Other systems have no
    such check, so there we rely on the file size alone.
    """
    if sys.platform != "win32":
        return False

    GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING = 0x80000000, 1, 3
    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel32.CreateFileW.restype = ctypes.c_void_p
    kernel32.CreateFileW.argtypes = [
        ctypes.c_wchar_p, ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
        ctypes.c_uint32, ctypes.c_uint32, ctypes.c_void_p,
    ]
    kernel32.CloseHandle.argtypes = [ctypes.c_void_p]

    handle = kernel32.CreateFileW(
        str(path), GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING, 0, None
    )
    if handle is None or handle == ctypes.c_void_p(-1).value:
        return True  # in use (or not readable right now): try again later
    kernel32.CloseHandle(handle)
    return False


def is_readable_raw_file(path):
    """Return True if the file opens as HDF5 and has the data OpenTof needs."""
    try:
        with h5py.File(path, "r") as h5:
            return "FullSpectra/TofData" in h5 and "TimingData/BufTimes" in h5
    except OSError:
        return False


# ------------------------------------------------------------------------------
# The watcher
# ------------------------------------------------------------------------------
class FolderWatcher:
    def __init__(self, config_path, raw_output=False, settle=60, process_existing=False,
                 overwrite=False, timeout_min=120, reprocess_all=False):
        config_path = Path(config_path).resolve()
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        inputs = self.cfg["data_inputs"]
        self.outputs = self.cfg.get("data_outputs") or {}
        self.folder = Path(inputs["directory_path"]).resolve()
        self.pattern = inputs.get("pattern", "*.h5")
        if not self.folder.is_dir():
            raise SystemExit(f"Folder to watch does not exist: {self.folder}")

        # Instead of typed-in lists, the config may name files exported from Tofware
        fitting = (self.cfg.get("workflow_settings") or {}).get("peak_fitting") or {}
        self.load_list(fitting, "peak_list")
        self.load_list(self.cfg, "calibrants")

        # The command line switch or the config file can turn on raw output
        self.raw_output = raw_output or self.outputs.get("raw_output", False)
        if not self.raw_output:
            self.check_concentrations()
        self.settle = settle
        self.overwrite = overwrite
        self.timeout = timeout_min * 60 if timeout_min else None

        # Everything the watcher keeps for itself goes in a folder next to the config
        self.work_dir = config_path.parent / f"{config_path.stem}_watcher"
        self.work_dir.mkdir(exist_ok=True)
        self.state_path = self.work_dir / "state.json"

        # The start panel creates this file to stop the watcher. Its text is "now", or
        # "after" to finish the current file first.
        self.stop_path = self.work_dir / "stop"

        # path -> (size, time when we first saw that size)
        self.sizes = {}

        # state["files"]: path -> {"status": ..., "attempts": ...}
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text(encoding="utf-8"))
        else:
            self.state = {"folders": [], "files": {}}

        # The first time we watch a folder, only files that arrive from now on count
        # as new. A file still being written at this moment is new as well.
        if str(self.folder) not in self.state["folders"]:
            self.state["folders"].append(str(self.folder))
            if not (process_existing or reprocess_all):
                old = [p for p in self.list_files()
                       if time.time() - p.stat().st_mtime > settle and not is_open_for_writing(p)]
                for path in old:
                    self.state["files"].setdefault(str(path), {"status": "existing", "attempts": 0})
                if old:
                    logging.info(f"Ignoring {len(old)} file(s) that were already there "
                                 "(use --reprocess-all to include them)")
            self.save_state()
        if reprocess_all:
            self.forget_files()

    def forget_files(self):
        """
        Mark all files in the folder as new, so that they are processed (again).

        This happens once, when the watcher starts. The marks are saved right away: if the
        watcher is stopped halfway, a normal restart continues with the remaining files.
        """
        again, kept = 0, 0
        for path in self.list_files():
            # Without --overwrite, existing _p files stay. Their entries must stay as well,
            # otherwise the viewer would no longer show these results.
            if self.raw_output and not self.overwrite and self.processed_path(path).exists():
                kept += 1
                continue
            entry = self.state["files"].setdefault(str(path), {})
            entry.update(status="new", attempts=0)
            if self.raw_output:
                # Remembers that this _p file may be replaced, also after a restart without
                # --overwrite
                entry["replace"] = True
            again += 1
        self.save_state()
        logging.info(f"Processing all files again: {again} file(s)")
        if kept:
            logging.warning(f"{kept} file(s) are not processed again because their _p.h5 file already "
                            "exists (use --overwrite as well to replace such files)")

    def load_list(self, section, key):
        """
        If section[key] is a file path instead of a list, replace it by the ions in that file.

        This happens once, when the watcher starts, so that a problem with the file shows
        up right away and not only when the first recording is processed.
        """
        if not isinstance(section.get(key), str):
            return
        path = Path(section[key]).resolve()
        if not path.is_file():
            raise SystemExit(f"{key}: file not found: {path}")
        run = subprocess.run([sys.executable, "-c", LIST_CODE, str(path)], capture_output=True,
                             text=True, encoding="utf-8", env={**os.environ, "PYTHONUTF8": "1"})
        # OpenTof may print messages of its own, so look for the line marked as the result
        found = [line for line in run.stdout.splitlines() if line.startswith("RESULT")]
        if run.returncode != 0 or not found:
            reason = (run.stderr.strip().splitlines() or ["unknown error"])[-1]
            raise SystemExit(f"{key}: could not read {path}: {reason}")
        ions, skipped = json.loads(found[-1][len("RESULT"):])
        if not ions:
            raise SystemExit(f"{key}: no usable ions found in {path}")
        logging.info(f"{key}: {len(ions)} ions from {path.name}")
        if skipped:
            logging.warning(f"{key}: skipped {len(skipped)} entries without a usable formula: "
                            + ", ".join(skipped[:10]) + (", ..." if len(skipped) > 10 else ""))
        section[key] = ions

    def check_concentrations(self):
        """
        Warn about peaks for which the calibration cylinder concentration is not given.

        OpenTof finds the concentration by the exact name of the peak. The same ion can be
        written in different ways: "C3H7O+" in the peak list does not find "C3H6OH+".
        """
        wf = self.cfg.get("workflow_settings") or {}
        peaks = (wf.get("peak_fitting") or {}).get("peak_list") or []
        quant = wf.get("quantification") or {}
        known = quant.get("calibration_tank_concentrations") or {}
        missing = [str(p) for p in peaks if p not in known]
        if missing:
            logging.warning(
                f"{len(missing)} of {len(peaks)} peaks are not in calibration_tank_concentrations: "
                + ", ".join(missing[:10]) + (", ..." if len(missing) > 10 else "")
                + f". If a file contains calibrations, OpenTof assumes "
                f"{quant.get('default_tank_conc', 1000.0):g} ppb for them, so ppb values are only "
                "right if that is true. The names must be written exactly as in the peak list.")

    def save_state(self):
        # Write to a second file first, so a crash can't leave a half-written state file
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        # Windows refuses to replace a file while another program (such as the live viewer)
        # is reading it. That takes only a moment, so try again for up to 5 seconds.
        for attempt in range(50):
            try:
                os.replace(tmp, self.state_path)
                return
            except PermissionError:
                if attempt == 49:
                    raise
                time.sleep(0.1)

    def list_files(self):
        """All raw data files in the folder, sorted by name (normally also by time)."""
        return sorted(p for p in self.folder.glob(self.pattern)
                      if p.is_file() and not p.name.endswith(IGNORED_ENDINGS))

    def is_finished(self, path):
        """True once the size is unchanged for `settle` seconds and no program writes to it."""
        size = path.stat().st_size
        if path not in self.sizes or self.sizes[path][0] != size:
            self.sizes[path] = (size, time.monotonic())
        if time.monotonic() - self.sizes[path][1] < self.settle:
            return False
        return size > 0 and not is_open_for_writing(path)

    def processed_path(self, path):
        """Where the raw output (_p.h5) of this file goes; same rule as in OpenTof's export."""
        parent = Path(self.outputs.get("processed_dir") or path.parent)
        return parent / "Processed" / f"{path.stem}_p.h5"

    def file_config(self, path):
        """Copy of the user's configuration, changed to process just this one file."""
        cfg = copy.deepcopy(self.cfg)
        # glob.escape: characters like [ ] in a name must not act as wildcards
        cfg["data_inputs"].update(
            directory_path=glob.escape(str(self.folder)),
            pattern=glob.escape(path.name),
            auto_import=False,  # would read the results of all the other files too
        )
        out = cfg["data_outputs"] = cfg.get("data_outputs") or {}
        out["raw_output"] = self.raw_output
        out["label_uncalibrated"] = True
        out["show_plot_flag"] = False
        # OpenTof's state file holds an uncompressed copy of all raw spectra (about 3 GB for
        # a one-hour recording), so only save it if the config explicitly asks for it
        out.setdefault("export_ot_h5", False)
        # A fixed output path would be overwritten by every file, so add the file name
        for key in ("export_csv_path", "export_ot_h5_path"):
            if out.get(key):
                p = Path(out[key])
                out[key] = str(p.with_name(f"{path.stem}_{p.name}"))
        self.fit_windows_to_file(cfg, path)
        return cfg

    def fit_windows_to_file(self, cfg, path):
        """
        Shorten OpenTof's time windows for short files.

        OpenTof stops with an error if a recording is shorter than the reference
        spectrum window, or covers only one mass calibration interval. That happens
        with short recordings, for example after an acquisition was interrupted.
        """
        with h5py.File(path, "r") as h5:
            times = h5["TimingData/BufTimes"][:].ravel()
        # Spectra that were never written have time 0. The very first spectrum can have time 0
        # too, so count the spectra up to the last one with a time.
        written = (times > 0).nonzero()[0]
        if written.size == 0:
            return
        n_spectra = int(written[-1]) + 1
        times = times[written]
        duration = float(times.max() - times.min())  # seconds

        # OpenTof can't save its state file if chunk_size (the number of spectra it reads
        # at a time) is larger than the number of spectra in the recording
        if cfg["data_outputs"]["export_ot_h5"]:
            inputs = cfg["data_inputs"]
            inputs["chunk_size"] = min(inputs.get("chunk_size", 1000), n_spectra)

        wf = cfg["workflow_settings"] = cfg.get("workflow_settings") or {}
        # (section, setting, OpenTof's default, longest useful value for this file)
        for section, key, default, longest in (
            ("reference_spectrum", "window_seconds", 600, duration / 2),
            ("mass_calibration", "averaging_interval", 300, duration / 3),
        ):
            settings = wf[section] = wf.get(section) or {}
            if settings.get(key, default) > longest:
                settings[key] = max(1, int(longest))
                logging.info(f"{path.name} covers only {duration:.0f} s: "
                             f"using {key} = {settings[key]}")

    def process(self, path):
        """Process one file and record the result."""
        entry = self.state["files"].setdefault(str(path), {"status": "new", "attempts": 0})

        # Never replace a _p file we didn't write: it may be the user's own Tofware work.
        # After a failed attempt of our own, an incomplete file may be replaced.
        if (self.raw_output and not self.overwrite and not entry.get("replace")
                and entry["attempts"] == 0
                and self.processed_path(path).exists()):
            logging.warning(f"Skipped {path.name}: {self.processed_path(path)} already exists "
                            "(use --overwrite to replace such files)")
            entry["status"] = "skipped"
            self.save_state()
            return

        # Saved before starting, so a crash or power cut also counts as an attempt
        entry["attempts"] += 1
        entry["status"] = "processing"
        entry["changed"] = datetime.now().isoformat(timespec="seconds")
        self.save_state()

        try:
            if not is_readable_raw_file(path):
                ok, reason = False, "not a readable raw data file"
            else:
                self.show_current(path.name)
                ok, reason = self.run_opentof(path, entry)
        except (KeyboardInterrupt, StopRequested):
            # Stopped by the user, so this is not the file's fault: make sure that at least one
            # attempt is left. The status stays "processing", so the next start repeats the file.
            entry["attempts"] = min(entry["attempts"], MAX_ATTEMPTS - 1)
            self.save_state()
            raise
        finally:
            self.show_current("")

        if ok:
            entry["status"] = "done"
            entry.pop("replace", None)  # the permission was only for this one time
            logging.info(f"Done: {path.name}")
        else:
            entry["status"] = "failed" if entry["attempts"] >= MAX_ATTEMPTS else "retry"
            again = "" if entry["status"] == "failed" else " Will try again."
            logging.error(f"Failed: {path.name}: {reason}.{again}")
        entry["changed"] = datetime.now().isoformat(timespec="seconds")
        self.save_state()

    def run_opentof(self, path, entry):
        """
        Run the DO-IT workflow in its own process. Returns (ok, reason if not ok).

        If it worked, the result's location and time range are added to `entry`.
        """
        cfg_path = self.work_dir / f"{path.stem}.yaml"
        log_path = self.work_dir / f"{path.stem}.log"
        result_path = self.work_dir / f"{path.stem}.result.json"
        details_path = self.work_dir / f"{path.stem}.details.json"
        for old in (result_path, details_path):
            old.unlink(missing_ok=True)  # may be left over from an earlier attempt
        cfg_path.write_text(yaml.safe_dump(self.file_config(path), sort_keys=False, allow_unicode=True),
                            encoding="utf-8")

        env = os.environ.copy()
        env["MPLBACKEND"] = "Agg"   # plots go to files only, no windows
        env["PYTHONUTF8"] = "1"     # OpenTof prints symbols that Windows' default encoding lacks

        logging.info(f"Processing {path.name}")
        start = time.monotonic()
        # A separate process per file frees all memory and closes the raw file afterwards,
        # and a crash in one file can't take the watcher down.
        with open(log_path, "w", encoding="utf-8") as log:
            child = subprocess.Popen(
                [sys.executable, "-c", CHILD_CODE, str(cfg_path), str(result_path),
                 str(details_path)],
                stdout=log, stderr=subprocess.STDOUT, env=env)
            try:
                # Look once per second whether we should stop or have waited too long
                while child.poll() is None:
                    self.check_stop(("now",))
                    if self.timeout and time.monotonic() - start > self.timeout:
                        return False, f"stopped after {self.timeout / 60:g} minutes, see {log_path}"
                    try:
                        child.wait(timeout=1)
                    except subprocess.TimeoutExpired:
                        pass  # still working
                code = child.returncode
            finally:
                # However we got here, never leave OpenTof running on its own
                if child.poll() is None:
                    child.kill()
                    child.wait()
        if code != 0:
            return False, f"OpenTof reported an error, see {log_path}"
        if self.raw_output and not self.processed_path(path).exists():
            return False, f"no _p.h5 file was written, see {log_path}"
        entry.update(json.loads(result_path.read_text(encoding="utf-8")))
        result_path.unlink()
        if details_path.exists():
            entry["details"] = details_path.name
        logging.info(f"Took {time.monotonic() - start:.0f} s, details in {log_path}")
        return True, ""

    def scan(self):
        """Look through the folder once and process every new file that is finished."""
        for path in self.list_files():
            self.check_stop()
            status = self.state["files"].get(str(path), {}).get("status", "new")
            # "processing" here means the watcher was interrupted during that file
            if status == "processing" and self.state["files"][str(path)]["attempts"] >= MAX_ATTEMPTS:
                continue
            if status not in ("new", "retry", "processing"):
                continue
            try:
                if self.is_finished(path):
                    self.process(path)
            except OSError as e:
                # For example a network drive that is briefly gone, or a file moved away
                logging.warning(f"Could not check {path.name}: {e}")

    def check_stop(self, reasons=("now", "after")):
        """Stop the watcher if the start panel has asked for it."""
        try:
            reason = self.stop_path.read_text(encoding="utf-8").strip()
        except OSError:
            return  # no such file: nobody wants us to stop
        if reason in reasons:
            raise StopRequested

    def show_current(self, name):
        """Write the name of the file being processed to the heartbeat file, for the start panel."""
        try:
            (self.work_dir / "heartbeat").write_text(name, encoding="utf-8")
        except OSError:
            pass  # only the start panel's question before stopping depends on this

    def beat(self):
        """Update the heartbeat file again and again (runs in a background thread)."""
        while True:
            try:
                (self.work_dir / "heartbeat").touch()
            except OSError:
                pass  # only the viewer's status display depends on this
            time.sleep(HEARTBEAT)

    def run(self, interval):
        mode = "uncalibrated _p.h5 files" if self.raw_output else "quantified CSV files"
        logging.info(f"Watching {self.folder} for {self.pattern}, writing {mode}. Ctrl+C to stop.")
        self.stop_path.unlink(missing_ok=True)  # may be left over from an earlier watcher
        self.show_current("")
        threading.Thread(target=self.beat, daemon=True).start()
        while True:
            try:
                self.scan()
            except OSError as e:
                logging.warning(f"Could not read the folder: {e}")
            # Wait in short steps, so that the stop button works quickly
            wake = time.monotonic() + interval
            while time.monotonic() < wake:
                self.check_stop()
                time.sleep(min(1, max(0, wake - time.monotonic())))


def main():
    # add_help=False: the help option is defined below, so that --options shows it as well
    parser = argparse.ArgumentParser(
        description="Watch a folder and process every new raw .h5 file with OpenTof.",
        epilog=HELP_EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter, add_help=False,
    )
    parser.add_argument("--help", "--options", "-h", action="help",
                        help="Show this overview and exit")
    parser.add_argument("--config", "-c", required=True, metavar="FILE",
                        help="Configuration file (.yaml). Always needed. It contains the folder to "
                             "watch and all processing settings, see below")
    parser.add_argument("--raw-output", action="store_true",
                        help="Ignore zeros and calibrations and write uncalibrated peak areas (ions/s) "
                             "to Tofware-style _p.h5 files. Without it, a CSV file is written per "
                             "raw file, in ppb where a calibration is available")
    parser.add_argument("--process-existing", action="store_true",
                        help="Also process the files that are already in the folder. Only has an effect "
                             "the first time a folder is watched. Without it, they are ignored")
    parser.add_argument("--reprocess-all", action="store_true",
                        help="Process all files in the folder again, also the ones that are done, for "
                             "example after changing the settings. Applies to every start with this "
                             "option, so leave it out the next time. For raw output, add --overwrite "
                             "to replace the existing _p.h5 files")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace _p.h5 files that already exist, including ones written by "
                             "Tofware. Without it, such raw files are skipped. Only used for raw output")
    parser.add_argument("--interval", type=float, default=30, metavar="SECONDS",
                        help="How often to look for new files (default: %(default)s)")
    parser.add_argument("--settle", type=float, default=60, metavar="SECONDS",
                        help="A file is processed once its size has not changed for this long, so that "
                             "a file still being recorded or copied is left alone (default: %(default)s)")
    parser.add_argument("--timeout", type=float, default=120, metavar="MINUTES",
                        help="Give up on a file if processing takes longer than this; 0 for no limit "
                             "(default: %(default)s)")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    watcher = FolderWatcher(args.config, args.raw_output, args.settle, args.process_existing,
                            args.overwrite, args.timeout, args.reprocess_all)
    # Keep a copy of the messages, since the watcher usually runs unattended
    log_file = logging.FileHandler(watcher.work_dir / "watcher.log", encoding="utf-8")
    log_file.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logging.getLogger().addHandler(log_file)

    try:
        watcher.run(args.interval)
    except (KeyboardInterrupt, StopRequested):
        logging.info("Stopped.")
        for path in (watcher.stop_path, watcher.work_dir / "heartbeat"):
            path.unlink(missing_ok=True)


if __name__ == "__main__":
    main()
