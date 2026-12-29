"""
OpenTof-NRT Start Panel
-----------------------
A small window to choose the options for the folder watcher (watch_folder.py) and the
live viewer (live_view.py) and to start them:

    python examples/start_panel.py
    python examples/start_panel.py --config my_config.yaml

On Windows, "Start OpenTof-NRT.bat" in the main folder does this with a double-click. It also
installs everything the first time.

The watcher opens in its own console window, where it prints its messages. The panel can be
closed at any time; the watcher and the viewer keep running.

The "Browse..." buttons for the folder, the peak list and the mass cal file save the choice in the
configuration file. Nothing else in that file is changed. The panel remembers the choices for the next start in
OpenTof/start_panel.json in the user's home folder.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import time
import tkinter as tk
import traceback
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

import yaml

# Note: opentof itself is not imported on purpose. Importing it raises the process
# priority, which could disturb data acquisition, and nothing from it is needed here.

WINDOWS = sys.platform == "win32"
HERE = Path(__file__).resolve().parent
WATCHER, VIEWER = HERE / "watch_folder.py", HERE / "live_view.py"
MEMORY = Path.home() / "OpenTof" / "start_panel.json"

# The watcher updates its heartbeat file every 10 s. If it is older than this many
# seconds, the watcher is not running (same value as in live_view.py).
HEARTBEAT_LIMIT = 45

# Number fields: name -> (label, default, smallest allowed value). The names are the options
# of the two scripts, and the defaults are the same as there.
WATCHER_NUMBERS = {
    "interval": ("Look for new files every (seconds)", "30", 1),
    "settle": ("File must be unchanged for (seconds)", "60", 0),
    "timeout": ("Give up on a file after (minutes, 0 = never)", "120", 0),
}
VIEWER_NUMBERS = {"refresh": ("Check for new results every (seconds)", "5", 1)}

# Settings that can be chosen with a "Browse..." button: label -> (where the setting is in the
# configuration file, file types to choose from; None means that it is a folder)
SETTINGS = {
    "Folder to watch": (("data_inputs", "directory_path"), None),
    "Peak list (Tofware format)": (("workflow_settings", "peak_fitting", "peak_list"),
                                   [("Tofware peak list", "*.txt"), ("All files", "*.*")]),
    "Mass cal file (Tofware format)": (("calibrants",),
                                       [("Tofware mass calibration", "*.cal"),
                                        ("Tofware peak list", "*.txt"), ("All files", "*.*")]),
}

# Shown after the number of ions if they are typed into the configuration file
LISTED = "ions listed in the configuration file"

# Runs the watcher in its console window. If it stops because of a problem, the window would
# close at once and take the error message with it, so wait for the Enter key in that case.
# Windows programs can inherit the setting "ignore Ctrl+C" from the program that started
# them. The first lines turn it off, because Ctrl+C is how the watcher is stopped. They also
# give the window a readable title.
RUN_WATCHER = """
import ctypes, runpy, sys, traceback
ctypes.windll.kernel32.SetConsoleCtrlHandler(None, False)
ctypes.windll.kernel32.SetConsoleTitleW("OpenTof-NRT Watcher")
sys.argv = sys.argv[1:]
try:
    runpy.run_path(sys.argv[0], run_name="__main__")
except KeyboardInterrupt:
    pass
except BaseException as e:
    if isinstance(e, SystemExit):
        print(e, file=sys.stderr)
    else:
        traceback.print_exc()
    input("\\nThe watcher has stopped. Press Enter to close this window.")
"""


def python_exe():
    """The Python to start the scripts with: the same one that runs this panel."""
    exe = Path(sys.executable)
    # pythonw.exe runs without a console, but the watcher needs one for its messages
    if exe.name.lower() == "pythonw.exe":
        exe = exe.with_name("python.exe")
    return str(exe)


def read_config(path):
    """
    Read the configuration file. Returns (facts, raw, problems).

    facts: list of (label, text) to show, in the order of SETTINGS; raw: whether the file turns on raw output;
    problems: reasons why the watcher could not start with this file.
    """
    try:
        with open(path, "r", encoding="utf-8") as f:
            cfg = yaml.safe_load(f)
        folder = Path(cfg["data_inputs"]["directory_path"]).resolve()
        outputs = cfg.get("data_outputs") or {}
        fitting = (cfg.get("workflow_settings") or {}).get("peak_fitting") or {}
        folder_label, peaks_label, cal_label = SETTINGS
        lists = {peaks_label: fitting.get("peak_list"), cal_label: cfg.get("calibrants")}
        raw = bool(outputs.get("raw_output", False))
    except OSError as e:
        return [], False, [f"Cannot read the file: {e.strerror}"]
    except yaml.YAMLError as e:
        mark = getattr(e, "problem_mark", None)
        where = f" near line {mark.line + 1}" if mark else ""
        return [], False, [f"The file has a formatting error{where}."]
    except (KeyError, TypeError, AttributeError, ValueError):
        return [], False, ["This is not an OpenTof configuration file "
                           "(no directory_path under data_inputs)."]

    facts, problems = [(folder_label, str(folder))], []
    if not folder.is_dir():
        problems.append("The folder to watch does not exist.")
    for label, value in lists.items():
        if isinstance(value, str):  # the path of a Tofware file
            facts.append((label, value))
            if not Path(value).is_file():
                problems.append(f"{label}: file not found.")
        else:
            facts.append((label, f"{len(value or [])} {LISTED}"))
    return facts, raw, problems


def change_setting(path, keys, value):
    """
    Replace one setting in the configuration file by a path. Everything else stays as it is.

    Saving the settings with the yaml module would remove all comments. So we only ask it where
    the setting is in the text, and replace that piece. `keys` leads to the setting, for example
    ("data_inputs", "directory_path"). Raises ValueError if it can't be done safely.
    """
    # Work with the bytes, so that the line endings stay the same
    text = path.read_bytes().decode("utf-8")
    start = "\ufeff" if text.startswith("\ufeff") else ""  # invisible mark some editors add
    text = text[len(start):]

    # Go down to the setting. A "node" is a piece of the file together with its position.
    node = yaml.compose(text, Loader=yaml.SafeLoader)
    for key in keys:
        entries = node.value if isinstance(node, yaml.MappingNode) else []
        found = [(k, v) for k, v in entries if k.value == key]
        if not found:
            raise ValueError(f"The file has no setting \"{key}\".")
        name, node = found[-1]

    end = node.end_mark.index
    if isinstance(node, yaml.SequenceNode) and not node.flow_style and node.value:
        # A list with one ion per line: remove up to the end of the last ion's line. (The end
        # given by yaml would include the comments that follow, which belong to the next section.)
        end = node.value[-1].end_mark.index
        while end < len(text) and text[end] not in "\r\n":
            end += 1
    # Forward slashes, because a backslash has a special meaning inside quotation marks
    quoted = json.dumps(Path(value).as_posix(), ensure_ascii=False)
    new = f"{text[:name.end_mark.index]}: {quoted}{text[end:]}"

    # Check that the new text means the same as before, except for this one setting
    expected = yaml.safe_load(text)
    section = expected
    for key in keys[:-1]:
        section = section[key]
    section[keys[-1]] = Path(value).as_posix()
    try:
        same = yaml.safe_load(new) == expected
    except yaml.YAMLError:
        same = False
    if not same:
        raise ValueError("This entry is written in an unusual way.")

    # Write to a second file first, so that a crash can't leave a half-written configuration
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_bytes((start + new).encode("utf-8"))
    try:
        os.replace(tmp, path)
    except OSError:
        tmp.unlink(missing_ok=True)
        raise


class StartPanel:
    def __init__(self, root, config=None):
        self.root = root
        root.title("OpenTof-NRT (near real time) - Start Panel")
        root.resizable(True, False)  # wider for long paths; the height follows from the contents

        self.watchers = {}      # config path -> process of a watcher started from this panel
        self.viewers = []       # (process, file with its error messages)
        self.raw_in_config = False
        self.problems = []
        self.seen = "nothing"   # path and time of change of the configuration file last read
        self.opening = False    # True for a moment after a click on "Open viewer"

        memory = self.load_memory()
        self.config = tk.StringVar(value=str(Path(config).resolve()) if config
                                   else memory.get("config", ""))
        self.raw = tk.BooleanVar(value=bool(memory.get("raw_output", False)))
        self.existing = tk.BooleanVar(value=bool(memory.get("process_existing", False)))
        # Not remembered on purpose, because it can replace the user's Tofware results
        self.overwrite = tk.BooleanVar(value=False)
        # Not remembered either, and switched off after each start: it is meant for one time
        self.again = tk.BooleanVar(value=False)
        self.numbers = {name: tk.StringVar(value=str(memory.get(name, default)))
                        for name, (_, default, _) in {**WATCHER_NUMBERS, **VIEWER_NUMBERS}.items()}

        self.build_window()
        root.update_idletasks()  # calculates the size that the contents need
        root.minsize(root.winfo_reqwidth(), 1)
        try:
            # Same width as last time, but never wider than the screen
            width = min(int(memory["width"]), root.winfo_screenwidth() - 40)
            root.geometry(f"{max(width, root.winfo_reqwidth())}x{root.winfo_reqheight()}")
        except (KeyError, TypeError, ValueError):
            pass  # no width remembered yet
        for var in (self.config, self.raw, self.existing, self.overwrite, self.again,
                    *self.numbers.values()):
            var.trace_add("write", lambda *_: self.refresh())
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.poll()

    # --- Window -----------------------------------------------------------------
    def build_window(self):
        main = ttk.Frame(self.root, padding=12)
        main.pack(fill="x")

        box = ttk.LabelFrame(main, text="1. Configuration file", padding=8)
        box.pack(fill="x")
        row = ttk.Frame(box)
        row.pack(fill="x")
        ttk.Entry(row, textvariable=self.config, width=70).pack(side="left", fill="x", expand=True)
        ttk.Button(row, text="Browse...", command=self.browse).pack(side="left", padx=(6, 0))
        self.edit_button = ttk.Button(row, text="Edit", command=self.edit)
        self.edit_button.pack(side="left", padx=(6, 0))
        # Shown instead of the settings below while no file is selected
        self.hint = ttk.Label(box, justify="left", wraplength=620, text=(
            "Select the configuration file (.yaml). To make one, copy "
            "examples/config_template.yaml and change the copy."))
        # One line per setting: name, current value and button
        self.settings = ttk.Frame(box)
        self.settings.columnconfigure(1, weight=1)
        self.setting_texts = {}
        for i, label in enumerate(SETTINGS):
            ttk.Label(self.settings, text=label + ":").grid(row=i, column=0, sticky="w")
            # Always one line, like the commands below. If the window is too narrow for a path,
            # it can be made wider, or the text can be moved with the mouse or the arrow keys.
            self.setting_texts[label] = tk.StringVar()
            ttk.Entry(self.settings, textvariable=self.setting_texts[label], state="readonly").grid(
                row=i, column=1, sticky="ew", padx=8)
            ttk.Button(self.settings, text="Browse...",
                       command=lambda label=label: self.browse_setting(label)).grid(
                row=i, column=2, pady=1)
        self.problem_text = ttk.Label(box, justify="left", wraplength=620, foreground="#b02a2b")

        box = ttk.LabelFrame(main, text="2. Watcher: processes new files", padding=8)
        box.pack(fill="x", pady=10)
        self.raw_box = ttk.Checkbutton(box, variable=self.raw)
        self.raw_box.pack(anchor="w")
        self.overwrite_box = ttk.Checkbutton(
            box, variable=self.overwrite,
            text="Replace _p.h5 files that already exist, including ones from Tofware")
        self.overwrite_box.pack(anchor="w", padx=(20, 0))
        self.existing_box = ttk.Checkbutton(box, variable=self.existing)
        self.existing_box.pack(anchor="w")
        self.again_box = ttk.Checkbutton(box, variable=self.again)
        self.again_box.pack(anchor="w")
        self.add_numbers(box, WATCHER_NUMBERS)
        self.watcher_command = self.add_command(box)
        row = ttk.Frame(box)
        row.pack(fill="x", pady=(8, 0))
        self.watcher_button = ttk.Button(row, text="Start watcher", command=self.start_watcher)
        self.watcher_button.pack(side="left")
        self.stop_button = ttk.Button(row, text="Stop watcher", command=self.stop_watcher)
        self.stop_button.pack(side="left", padx=(6, 0))
        self.status = ttk.Label(row, wraplength=420, justify="left")
        self.status.pack(side="left", padx=10)

        box = ttk.LabelFrame(main, text="3. Viewer: shows the results", padding=8)
        box.pack(fill="x")
        self.add_numbers(box, VIEWER_NUMBERS)
        self.viewer_command = self.add_command(box)
        self.viewer_button = ttk.Button(box, text="Open viewer", command=self.start_viewer)
        self.viewer_button.pack(anchor="w", pady=(8, 0))

    def add_numbers(self, parent, numbers):
        grid = ttk.Frame(parent)
        grid.pack(anchor="w", pady=(4, 0))
        for i, (name, (label, _, _)) in enumerate(numbers.items()):
            ttk.Label(grid, text=label).grid(row=i, column=0, sticky="w", pady=1)
            ttk.Entry(grid, textvariable=self.numbers[name], width=7, justify="right").grid(
                row=i, column=1, padx=8)

    def add_command(self, parent):
        """A line with the command that the button runs. It can be selected and copied."""
        row = ttk.Frame(parent)
        row.pack(fill="x", pady=(6, 0))
        ttk.Label(row, text="Command:").pack(side="left")
        text = tk.StringVar()
        ttk.Entry(row, textvariable=text, state="readonly").pack(
            side="left", fill="x", expand=True, padx=(6, 0))
        return text

    # --- Current choices --------------------------------------------------------
    def config_path(self):
        # Paths copied from the Windows Explorer have quotation marks around them
        text = self.config.get().strip().strip('"')
        return Path(text).resolve() if text else None

    def work_dir(self):
        """The folder where the watcher keeps its files; same rule as in watch_folder.py."""
        path = self.config_path()
        return path.parent / f"{path.stem}_watcher"

    def number(self, name):
        """The number typed into a field, or None if it is not usable."""
        smallest = {**WATCHER_NUMBERS, **VIEWER_NUMBERS}[name][2]
        try:
            value = float(self.numbers[name].get().replace(",", "."))
        except ValueError:
            return None
        return value if smallest <= value < float("inf") else None

    def number_options(self, names):
        return [part for name in names for part in (f"--{name}", f"{self.number(name):.10g}")]

    def watcher_args(self):
        args = [str(WATCHER), "--config", str(self.config_path())]
        if self.raw.get() or self.raw_in_config:
            args.append("--raw-output")
            if self.overwrite.get():
                args.append("--overwrite")
        if self.watched_before():
            if self.again.get():
                args.append("--reprocess-all")
        elif self.existing.get():
            args.append("--process-existing")
        return args + self.number_options(WATCHER_NUMBERS)

    def viewer_args(self):
        return [str(VIEWER), "--config", str(self.config_path())] + self.number_options(VIEWER_NUMBERS)

    def watched_before(self):
        """True if the watcher already knows this folder; --process-existing then does nothing."""
        try:
            state = json.loads((self.work_dir() / "state.json").read_text(encoding="utf-8"))
            return self.folder in state["folders"]
        except (OSError, ValueError, KeyError, TypeError):
            return False

    # --- Keeping the window up to date ------------------------------------------
    def poll(self):
        """Every 2 s: notice changes to the configuration file and to the watcher's status."""
        self.refresh()
        self.check_viewers()
        self.root.after(2000, self.poll)

    def refresh(self):
        path = self.config_path()
        self.read_config_if_changed(path)
        usable = path is not None and not self.problems

        raw = self.raw.get() or self.raw_in_config
        self.raw_box.config(
            text="Raw output: ignore zeros and calibrations, write Tofware-style _p.h5 files"
                 + (" (set in the configuration file)" if self.raw_in_config else ""),
            state="disabled" if self.raw_in_config else "normal")
        self.overwrite_box.config(state="normal" if raw else "disabled")
        before = usable and self.watched_before()
        self.existing_box.config(
            text="Also process files that are already in the folder"
                 + (" (no effect: folder was watched before)" if before else ""),
            state="disabled" if before else "normal")
        # The two options complement each other: this one is for folders watched before
        kept = before and raw and self.again.get() and not self.overwrite.get()
        self.again_box.config(
            text="Process all files in the folder again, only for this start"
                 + (" (existing _p.h5 files stay, see \"Replace\")" if kept else ""),
            state="normal" if before else "disabled")

        for names, command, button, make_args, label in (
            (WATCHER_NUMBERS, self.watcher_command, self.watcher_button, self.watcher_args, "watcher"),
            (VIEWER_NUMBERS, self.viewer_command, self.viewer_button, self.viewer_args, "viewer"),
        ):
            wrong = [names[n][0] for n in names if self.number(n) is None]
            if wrong:
                command.set(f"Not a usable number: {wrong[0]}")
            else:
                command.set(subprocess.list2cmdline(["python"] + make_args()) if usable else "")
            ready = usable and not wrong
            if label == "watcher":
                running, text = self.watcher_status() if usable else (False, "")
                self.status.config(text=text)
                ready = ready and not running
            else:
                ready = ready and not self.opening
            button.config(state="normal" if ready else "disabled")
        self.stop_button.config(state="normal" if usable and self.is_beating() else "disabled")
        self.root.after(50, self.fit_height)  # once the window has updated its contents

    def fit_height(self):
        """Adjust the height to the contents, for example when a message appears."""
        # Tk does this by itself only until the user has changed the width of the window
        needed = self.root.winfo_reqheight()
        if self.root.winfo_ismapped() and self.root.winfo_height() != needed:
            self.root.geometry(f"{self.root.winfo_width()}x{needed}")

    def read_config_if_changed(self, path):
        try:
            seen = (path, path.stat().st_mtime_ns) if path else None
        except OSError:
            seen = (path, None)
        # If there was a problem, look again: a missing folder may have been created since
        if seen == self.seen and not self.problems:
            return
        self.seen = seen
        if path is None:
            facts, self.raw_in_config, self.problems = [], False, []
        else:
            facts, self.raw_in_config, self.problems = read_config(path)
        for label, text in facts:
            self.setting_texts[label].set(text)
        # Without usable contents there is nothing to show or to change
        self.settings.pack_forget()
        self.hint.pack_forget()
        if facts:
            self.settings.pack(fill="x", pady=(6, 0))
        elif path is None:
            self.hint.pack(anchor="w", pady=(6, 0))
        self.folder = facts[0][1] if facts else None
        self.edit_button.config(state="normal" if path and path.is_file() else "disabled")
        self.problem_text.config(text="\n".join(self.problems))
        self.problem_text.pack_forget()  # and add it again, so that it is always at the bottom
        if self.problems:
            self.problem_text.pack(anchor="w", pady=(4, 0))

    def is_beating(self):
        """True if a watcher is running for this configuration file, no matter who started it."""
        ended = self.watchers.get(self.config_path(), (None, 0))[1]
        try:
            beat = (self.work_dir() / "heartbeat").stat().st_mtime
        except OSError:
            return False
        # A heartbeat from before the end of our own watcher is only a leftover
        return beat > ended and time.time() - beat < HEARTBEAT_LIMIT

    def read_note(self, name):
        """The text of a small file in the watcher's folder, "" if there is no such file."""
        try:
            return (self.work_dir() / name).read_text(encoding="utf-8").strip()
        except (OSError, ValueError):
            return ""

    def watcher_status(self):
        """Returns (True if no other watcher should be started, text to show)."""
        process, ended = self.watchers.get(self.config_path(), (None, 0))
        if process is not None and process.poll() is not None:
            ended = time.time()
            self.watchers[self.config_path()] = (None, ended)
            process = None
        if self.is_beating():
            # The watcher removes the "stop" file when it starts and when it has stopped
            stopping, current = self.read_note("stop"), self.read_note("heartbeat")
            if stopping == "after" and current:
                return True, f"Will stop when {current} is finished."
            if stopping:
                try:
                    waiting = time.time() - (self.work_dir() / "stop").stat().st_mtime
                except OSError:
                    waiting = 0  # it has just stopped
                if waiting > 15:  # normally it takes a second or two
                    return True, ("The watcher does not react, maybe because it was started before an "
                                  "update of OpenTof. Click on its window and press Ctrl+C.")
                return True, "Stopping..."
            return True, f"Processing {current}." if current else "Running, waiting for new files."
        if process is not None:
            return True, ("Starting, this can take up to a minute. "
                          "If this text stays, look for a message in the watcher's window.")
        return False, "Not running."

    # --- Buttons ----------------------------------------------------------------
    def browse(self):
        path = self.config_path()
        chosen = filedialog.askopenfilename(
            title="Select the configuration file", filetypes=[("YAML files", "*.yaml *.yml")],
            initialdir=path.parent if path and path.parent.is_dir() else None)
        if chosen:
            self.config.set(str(Path(chosen)))

    def browse_setting(self, label):
        """Choose the folder to watch, the peak list or the mass cal file, and save the choice."""
        keys, types = SETTINGS[label]
        path = self.config_path()
        facts = dict(read_config(path)[0])  # read again, the file may just have been edited
        if label not in facts:
            self.refresh()  # shows what is wrong with the file
            return

        # Begin where the current file or folder is, or else next to the configuration file
        current = Path(facts[label])
        begin = current if types is None else current.parent
        begin = begin if current.is_absolute() and begin.is_dir() else path.parent
        if types is None:
            chosen = filedialog.askdirectory(title=label, initialdir=begin, mustexist=True)
        else:
            chosen = filedialog.askopenfilename(title=label, initialdir=begin, filetypes=types)
        if not chosen or Path(chosen) == current:
            return
        if facts[label].endswith(LISTED) and not messagebox.askokcancel(
                "OpenTof-NRT Start Panel", f"The configuration file contains a list of ions "
                f"({facts[label].split()[0]}) for this setting. The list will be replaced by the "
                "file you selected. Continue?", icon="warning"):
            return
        try:
            change_setting(path, keys, chosen)
        except (OSError, ValueError, yaml.YAMLError) as e:
            messagebox.showerror("OpenTof-NRT Start Panel", f"The configuration file was not changed: {e}\n\n"
                                 "Please use \"Edit\" to change this setting.")
            return
        self.refresh()
        if self.watcher_status()[0]:
            messagebox.showinfo("OpenTof-NRT Start Panel", "Saved. The watcher that is running still uses "
                                "the previous setting. Stop and start it again to use the "
                                "new one.")

    def edit(self):
        """Open the configuration file in a text editor. The panel notices when it is saved."""
        opener = {"win32": "notepad.exe", "darwin": "open"}.get(sys.platform, "xdg-open")
        try:
            subprocess.Popen([opener, str(self.config_path())])
        except OSError as e:
            messagebox.showerror("OpenTof-NRT Start Panel", f"Could not open an editor: {e}")

    def start_watcher(self):
        self.refresh()  # the situation may have changed since the last look
        if self.watcher_button.instate(["disabled"]):
            return
        if (self.overwrite.get() and "--overwrite" in self.watcher_args() and not messagebox.askokcancel(
                "OpenTof-NRT Start Panel", "Existing _p.h5 files of the processed recordings will be "
                "replaced, including ones written by Tofware. Continue?", icon="warning")):
            return
        if WINDOWS:
            command = [python_exe(), "-c", RUN_WATCHER] + self.watcher_args()
            flags = subprocess.CREATE_NEW_CONSOLE
        else:
            # Other systems: the messages appear in the terminal the panel was started from
            command, flags = [python_exe()] + self.watcher_args(), 0
        self.watchers[self.config_path()] = (subprocess.Popen(command, creationflags=flags), 0)
        self.again.set(False)  # otherwise the next start would process everything once more
        self.save_memory()
        self.refresh()

    def stop_watcher(self):
        """Ask the watcher to stop by writing a small file that it looks for every second."""
        when, current = "now", self.read_note("heartbeat")
        if current:
            finish = messagebox.askyesnocancel(
                "OpenTof-NRT Start Panel", f"{current} is being processed. Finish this file before "
                "stopping?\n\nYes: stop when this file is finished\n"
                "No: stop right away; the file is processed again after the next start")
            if finish is None:
                return
            when = "after" if finish else "now"
        if not self.is_beating():
            self.refresh()  # it has stopped by itself in the meantime
            return
        try:
            (self.work_dir() / "stop").write_text(when, encoding="utf-8")
        except OSError as e:
            messagebox.showerror("OpenTof-NRT Start Panel", f"Could not stop the watcher: {e}\n\n"
                                 "Press Ctrl+C in its window instead.")
        self.refresh()

    def start_viewer(self):
        errors = tempfile.TemporaryFile()  # deleted by itself once nobody uses it any more
        process = subprocess.Popen([python_exe()] + self.viewer_args(), stdout=errors, stderr=errors,
                                   creationflags=subprocess.CREATE_NO_WINDOW if WINDOWS else 0)
        self.viewers.append((process, errors))
        self.save_memory()
        # It takes a few seconds to appear. Prevent a second click in the meantime.
        self.opening = True
        self.viewer_button.config(text="Opening...")
        self.refresh()
        self.root.after(4000, self.viewer_opened)

    def viewer_opened(self):
        self.opening = False
        self.viewer_button.config(text="Open viewer")
        self.refresh()

    def check_viewers(self):
        """Report viewers that stopped with an error; there is no console to show it."""
        for viewer in list(self.viewers):
            process, errors = viewer
            if process.poll() is None:
                continue
            self.viewers.remove(viewer)
            errors.seek(0)
            text = errors.read().decode("utf-8", "replace").strip()
            errors.close()
            if process.returncode != 0:
                messagebox.showerror("OpenTof-NRT Start Panel",
                                     "The viewer stopped with an error:\n\n" + text[-1500:])

    # --- Remembering the choices ------------------------------------------------
    def load_memory(self):
        try:
            memory = json.loads(MEMORY.read_text(encoding="utf-8"))
            return memory if isinstance(memory, dict) else {}
        except (OSError, ValueError):
            return {}

    def save_memory(self):
        memory = {"config": str(self.config_path() or ""), "raw_output": self.raw.get(),
                  "width": self.root.winfo_width(),
                  "process_existing": self.existing.get(),
                  **{name: var.get() for name, var in self.numbers.items() if self.number(name) is not None}}
        try:
            MEMORY.parent.mkdir(exist_ok=True)
            MEMORY.write_text(json.dumps(memory, indent=2), encoding="utf-8")
        except OSError:
            pass  # not important enough to bother the user

    def close(self):
        self.save_memory()
        self.root.destroy()


def main():
    parser = argparse.ArgumentParser(
        description="Choose the options for the folder watcher and the live viewer in a window "
                    "and start them.", add_help=False)
    parser.add_argument("--help", "--options", "-h", action="help",
                        help="Show this overview and exit")
    parser.add_argument("--config", "-c", metavar="FILE",
                        help="Configuration file (.yaml) to begin with. If left out, the last one "
                             "used is shown")
    args = parser.parse_args()

    if WINDOWS:
        # Without this, Windows enlarges the window on high-resolution screens and blurs it
        import ctypes
        ctypes.windll.shcore.SetProcessDpiAwareness(1)

    root = tk.Tk()
    # Started with a double-click there is no console, and errors would go unnoticed
    root.report_callback_exception = lambda *error: messagebox.showerror(
        "OpenTof-NRT Start Panel", "Unexpected error:\n\n" + "".join(traceback.format_exception(*error))[-1500:])
    StartPanel(root, args.config)
    root.mainloop()


if __name__ == "__main__":
    main()
