"""
OpenTof Folder Watcher
----------------------
Watches a folder and processes every new raw .h5 file with the OpenTof DO-IT
workflow, using the settings from a normal DO-IT configuration YAML file.

    python examples/watch_folder.py --config my_config.yaml
    python examples/watch_folder.py --config my_config.yaml --raw-output

Default mode writes a CSV per file. Zeros and calibrations are used if the file
contains them. If it doesn't, the file is still processed, and columns without a
calibration are named "<peak>_uncalibrated" instead of "<peak>_ppb".

--raw-output ignores zeros and calibrations and writes the fitted peak areas to
Tofware-style _p.h5 files in a "Processed" folder.

Stop the watcher with Ctrl+C. It remembers what it has done, so after a restart
it carries on with the files that arrived in the meantime.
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
import time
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
CHILD_CODE = """
import sys, psutil
from opentof.runner import main
psutil.Process().nice(psutil.NORMAL_PRIORITY_CLASS if sys.platform == "win32" else 0)
main()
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
                 overwrite=False, timeout_min=120):
        config_path = Path(config_path).resolve()
        with open(config_path, "r", encoding="utf-8") as f:
            self.cfg = yaml.safe_load(f)

        inputs = self.cfg["data_inputs"]
        self.outputs = self.cfg.get("data_outputs") or {}
        self.folder = Path(inputs["directory_path"]).resolve()
        self.pattern = inputs.get("pattern", "*.h5")
        if not self.folder.is_dir():
            raise SystemExit(f"Folder to watch does not exist: {self.folder}")

        # The command line switch or the config file can turn on raw output
        self.raw_output = raw_output or self.outputs.get("raw_output", False)
        self.settle = settle
        self.overwrite = overwrite
        self.timeout = timeout_min * 60 if timeout_min else None

        # Everything the watcher keeps for itself goes in a folder next to the config
        self.work_dir = config_path.parent / f"{config_path.stem}_watcher"
        self.work_dir.mkdir(exist_ok=True)
        self.state_path = self.work_dir / "state.json"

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
            if not process_existing:
                old = [p for p in self.list_files()
                       if time.time() - p.stat().st_mtime > settle and not is_open_for_writing(p)]
                for path in old:
                    self.state["files"].setdefault(str(path), {"status": "existing", "attempts": 0})
                if old:
                    logging.info(f"Ignoring {len(old)} file(s) that were already there "
                                 "(use --process-existing on the first start to include them)")
            self.save_state()

    def save_state(self):
        # Write to a second file first, so a crash can't leave a half-written state file
        tmp = self.state_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(self.state, indent=2), encoding="utf-8")
        os.replace(tmp, self.state_path)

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
            times = h5["TimingData/BufTimes"][:]
        times = times[times > 0]  # spectra that were never written have time 0
        if times.size == 0:
            return
        duration = float(times.max() - times.min())  # seconds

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
        if (self.raw_output and not self.overwrite and entry["attempts"] == 0
                and self.processed_path(path).exists()):
            logging.warning(f"Skipped {path.name}: {self.processed_path(path)} already exists "
                            "(use --overwrite to replace such files)")
            entry["status"] = "skipped"
            self.save_state()
            return

        # Saved before starting, so a crash or power cut also counts as an attempt
        entry["attempts"] += 1
        entry["status"] = "processing"
        self.save_state()

        if not is_readable_raw_file(path):
            ok, reason = False, "not a readable raw data file"
        else:
            ok, reason = self.run_opentof(path)

        if ok:
            entry["status"] = "done"
            logging.info(f"Done: {path.name}")
        else:
            entry["status"] = "failed" if entry["attempts"] >= MAX_ATTEMPTS else "retry"
            again = "" if entry["status"] == "failed" else " Will try again."
            logging.error(f"Failed: {path.name}: {reason}.{again}")
        self.save_state()

    def run_opentof(self, path):
        """Run the DO-IT workflow in its own process. Returns (ok, reason if not ok)."""
        cfg_path = self.work_dir / f"{path.stem}.yaml"
        log_path = self.work_dir / f"{path.stem}.log"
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
            try:
                code = subprocess.run(
                    [sys.executable, "-c", CHILD_CODE, "--config", str(cfg_path)],
                    stdout=log, stderr=subprocess.STDOUT, env=env, timeout=self.timeout,
                ).returncode
            except subprocess.TimeoutExpired:
                return False, f"stopped after {self.timeout / 60:g} minutes, see {log_path}"
        if code != 0:
            return False, f"OpenTof reported an error, see {log_path}"
        if self.raw_output and not self.processed_path(path).exists():
            return False, f"no _p.h5 file was written, see {log_path}"
        logging.info(f"Took {time.monotonic() - start:.0f} s, details in {log_path}")
        return True, ""

    def scan(self):
        """Look through the folder once and process every new file that is finished."""
        for path in self.list_files():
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

    def run(self, interval):
        mode = "uncalibrated _p.h5 files" if self.raw_output else "quantified CSV files"
        logging.info(f"Watching {self.folder} for {self.pattern}, writing {mode}. Ctrl+C to stop.")
        while True:
            try:
                self.scan()
            except OSError as e:
                logging.warning(f"Could not read the folder: {e}")
            time.sleep(interval)


def main():
    parser = argparse.ArgumentParser(
        description="Process new .h5 files in a folder with OpenTof as they appear",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--config", "-c", required=True,
                        help="DO-IT configuration YAML file; directory_path is the folder to watch")
    parser.add_argument("--raw-output", action="store_true",
                        help="Ignore zeros and calibrations; write uncalibrated Tofware-style _p.h5 files")
    parser.add_argument("--process-existing", action="store_true",
                        help="On the first start for a folder, also process files that are already there")
    parser.add_argument("--overwrite", action="store_true",
                        help="Replace _p.h5 files that already exist (raw output only)")
    parser.add_argument("--interval", type=float, default=30,
                        help="Seconds between looks at the folder")
    parser.add_argument("--settle", type=float, default=60,
                        help="Seconds a file's size must stay unchanged before it is processed")
    parser.add_argument("--timeout", type=float, default=120,
                        help="Minutes after which processing of one file is stopped; 0 for no limit")
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
    watcher = FolderWatcher(args.config, args.raw_output, args.settle, args.process_existing,
                            args.overwrite, args.timeout)
    # Keep a copy of the messages, since the watcher usually runs unattended
    log_file = logging.FileHandler(watcher.work_dir / "watcher.log", encoding="utf-8")
    log_file.setFormatter(logging.Formatter("%(asctime)s [%(levelname)s] %(message)s"))
    logging.getLogger().addHandler(log_file)

    try:
        watcher.run(args.interval)
    except KeyboardInterrupt:
        logging.info("Stopped.")


if __name__ == "__main__":
    main()
