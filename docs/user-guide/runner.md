# Three ways of calling "do-it" file
opentof-doit --config path/to/my_config.yaml
python examples/run_do_it.py --config path/to/my_config.yaml
ot.run_do_it("path/to/my_config.yaml")

# Raw output: uncalibrated data
Set `raw_output: true` under `data_outputs` in the configuration file to ignore zeros and
calibrations. The fitted peak areas (ions/s) are then written to Tofware-style `_p.h5` files in a
`Processed` folder next to the raw data, or inside `processed_dir` if that is set. No CSV is
written, and the OpenTof state file is only written if `export_ot_h5: true` is set.

# Processing new files automatically
`examples/watch_folder.py` watches the `directory_path` of a configuration file and processes each
new file by itself as soon as it is finished:

```
python examples/watch_folder.py --config my_config.yaml
python examples/watch_folder.py --config my_config.yaml --raw-output
```

- **Zeros and calibrations are optional.** They are used if a file contains them. Peaks without a
  usable calibration get a column named `<peak>_uncalibrated` instead of `<peak>_ppb`.
- **`--raw-output`** writes `_p.h5` files as described above. A `_p.h5` file that already exists is
  never replaced unless you add `--overwrite`.
- **Files already in the folder** at the very first start are ignored. Add `--process-existing` to
  include them. After a restart, files that arrived in the meantime are processed.
- **A file counts as finished** when its size has not changed for 60 s (`--settle`) and, on
  Windows, no program has it open for writing.
- **A file that fails** is tried twice, then skipped. Settings, logs and the list of processed files
  are in a folder named `<config name>_watcher` next to the configuration file. To process a file
  again, stop the watcher and delete that file's entry from `state.json`.
- **Disk space:** without `--raw-output`, an OpenTof state file with all spectra is saved for every
  file. Set `export_ot_h5: false` to turn that off.

Stop the watcher with Ctrl+C. Run `python examples/watch_folder.py --help` for all options.
