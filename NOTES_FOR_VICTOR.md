# opentof: findings for Victor

Collected by Harald with Claude while building a folder watcher and comparing opentof 0.4.1 with
Tofware (PTR data, December 2026). All code changes are on the branch `AutoOpenTof`, not on `master`.

**Status**
- **Fixed**: a bug that is corrected on the branch.
- **Added**: a new option or tool on the branch. Defaults are unchanged.
- **Possible change**: nothing was changed; a suggestion for you to decide on.
- **Question**: we would like to know the reason, or could not explain it.

| # | Topic | What we found | Where | Status |
|---|---|---|---|---|
| 1 | Mass calibration | Crash when `p2` is positive in mode 2: the first samples became NaN | `mass_calibration.py`, `_mode2_inv` | **Fixed** |
| 2 | Reference spectrum | Crash on files with only one mass calibration interval | `mass_calibration.py`, `define_reference_spectrum` | **Fixed** |
| 3 | Config template | Wrong key for the state file path (`export_ot_h5` instead of `export_ot_h5_path`) | `examples/config_template.yaml` | **Fixed** |
| 4 | Mass calibration | Calibrant search window could not be set in the config | `runner.py`, `search_range` | **Added** |
| 5 | Isotopes | Isotope reallocation could not be turned off | `deployment.py`, `FFI_constrained` / `FFI_unconstrained`; `runner.py` | **Added** |
| 6 | Output | Raw output: uncalibrated `_p.h5` files without zeros and cals | `runner.py`, `raw_output` | **Added** |
| 7 | Output | Uncalibrated peaks are labeled `_ppb` in the CSV. Now logged, and optionally named `_uncalibrated` | `runner.py`, `label_uncalibrated` | **Added** |
| 8 | Import | Optional: skip reading existing `_IF.h5` / `_p.h5` files in the folder | `deployment.py`, `from_directory(auto_import=...)` | **Added** |
| 9 | Tools | Folder watcher and live viewer | `examples/watch_folder.py`, `examples/live_view.py` | **Added** |
| 10 | Mass calibration | The default search window can pick a taller neighboring peak | `mass_calibration.py`, `search_range` | **Possible change** |
| 11 | Peak width | RANSAC tolerance is too loose at low m/z, so the widths come out too large | `peak_width_shape.py`, `ransac_peak_width` | **Possible change** |
| 12 | Speed | Isotope subtraction takes most of the fitting time | `peak_fitting.py`, `_constrained_map_worker` | **Possible change** |
| 13 | Speed | Peak shape searches the whole spectrum about 16,000 times | `peak_width_shape.py`, `peak_shape` | **Possible change** |
| 14 | Speed | The spectra are read from disk about 5 times per run | `deployment.py`, spectra reader `__getitem__` | **Possible change** |
| 15 | State file | Reloading with `from_ot_h5()` crashes | `deployment.py`, `_import_ot` | **Possible change** |
| 16 | State file | Saving fails if a recording has fewer spectra than `chunk_size` | `deployment.py`, OT export | **Possible change** |
| 17 | Process priority | `import opentof` sets the whole Python process to high priority | `runner.py`, `elevate_process_priority` | **Possible change** |
| 18 | State file | Why does it store a copy of all spectra? | `runner.py`, `export_ot_h5` | **Question** |
| 19 | Peak shape | Small errors in the tails cause large errors for weak peaks next to strong ones. The runner cannot use a given peak shape | `peak_width_shape.py`, `peak_shape`; `runner.py` | **Possible change** |
| 20 | Peak list | Peaks that Tofware integrates (`def` = 0 in its peak list) are always fitted | `peak_fitting.py` | **Possible change** |
| 21 | Isotopes | After isotope subtraction, negative values are set to zero, which raises weak peaks | `peak_fitting.py`, `_constrained_map_worker` | **Possible change** |
| 22 | Import | Peak widths read from a `_p.h5` file come out twice as large | `deployment.py`, `_import_p` | **Possible change** |
| 23 | Export and import | `_p.h5` files contained ions/s, but Tofware expects ions per extraction. The import did not convert either | `deployment.py`, `_export_p` / `_import_p` | **Fixed** |
| 24 | Import | Values read from a `_p.h5` file are named `_amplitude`, but they are areas | `deployment.py`, `_import_p` | **Possible change** |

## Details

The numbers come from one 2-hour PTR file (720 spectra, 121,376 samples each, 254 peaks) unless noted.

**1. NaN in mode 2.** `((i - p2) / p1)**(1 / p3)` is undefined for samples before `p2`. These samples
are now set to m/z 0.

**2. One calibration interval.** The `sip_dep` criterion needs at least two intervals. With only one,
the reference window is now chosen with the other criteria.

**4 and 10. Calibrant search window.** opentof takes the tallest peak in a window of 1/1000 of the
spectrum (121 samples here). For C3H5+ this was a neighboring peak. It bent the whole fit, so 3 of 7
calibrants were rejected, including good ones. With `search_range: 46` all 7 were kept, at 1 to 8 ppm.
*Suggestion:* a narrower default, or one based on the peak width.

**5. Isotope reallocation.** opentof always divides the area by the monoisotopic fraction. Tofware does
this only if "Reallocate isotope signal" is ticked. The difference is 3.6% for C3H7O+ and 6.7% for
C6H7+. The new setting is `peak_fitting: isotope_reallocation` (default `true`, as before).

**11. RANSAC peak width.** The tolerance is 10% of the median FWHM, the same absolute width at every
m/z. Overlapping peaks at low m/z therefore stay in and pull the line up: about 6% too wide at m/z 59,
compared with Tofware and with isolated peaks measured directly. The `"standard"` mode was closer.
*Suggestion:* a tolerance relative to the width at each m/z.

Comparison with Tofware (59 peaks above 50 ions/s, same reallocation choice in both unless noted):

| opentof run | Median difference |
|---|---|
| RANSAC width, reallocation on in opentof only | +8.6% |
| "standard" width, reallocation on in opentof only | +4.9% |
| "standard" width | +1.1% |
| Tofware's peak width and shape | 0.0% |

**12 and 13. Speed.** Both were tested outside opentof, on this file only and in the constrained mode.
The `_p.h5` values were bit-for-bit identical.

| Step | Now | Tested version |
|---|---|---|
| Peak fitting | 19 s | 5 s |
| Peak width and shape | 12 s | 2 s |
| Whole run | 40 s | 17 s |

- *Fitting:* for each peak, the isotope pattern is calculated and subtracted over the following
  10 m/z in all spectra. Only the samples around the isotope peaks need it. Negative values are also
  set to zero over the whole range each time; once per sample is enough.
- *Peak shape:* `find_peaks` is called again for each small step of the threshold. It can be called
  once with `threshold=(None, None)`, and the returned thresholds compared in the loop.

**14. Reading.** Together about 3 s. Keeping the spectra in memory when they fit would avoid it. Not
tested.

**15. Reloading the state file.** `quantification_flags` is saved as a plain array and read correctly at
first, but it is also in `dict_restore_mappings`, which expects a group:
`AttributeError: 'Dataset' object has no attribute 'keys'`. The code on `master` fails the same way.
Possibly also a problem, not tested: the spectra are loaded lazily, but the file is closed afterwards.

**16. Saving short recordings.** With 400 spectra and the default `chunk_size` of 1000:
`ValueError: Chunk shape must not be greater than data shape in any dimension`. The watcher works around this by lowering `chunk_size` for such files.
A normal `opentof-doit` run can still fail.

**17. Priority.** Several runs at once can slow down other programs, such as data acquisition on the
same computer. *Suggestion:* make it optional, or set it only when a run starts.

**18. Copy of the spectra.** The copy is uncompressed: 317 MB for a 400 s excerpt that is 16 MB in the
original, and by calculation about 2.9 GB for one hour. Would storing the paths of the original files be
enough? The watcher leaves the state file out by default.

**19. Tails of the peak shape.** CHO2+ sits on the tail of C2H5O+, which is about 30 times taller, about
15 sigma away. There, opentof's shape is higher than Tofware's (0.6% instead of 0.4% of the peak height
at -14 sigma), so too much is assigned to C2H5O+ and CHO2+ comes out 12 to 18% too low. In the same way,
C2H3O2+ (next to C3H7O+) and CH4NO+ (next to NO2+) are affected. In five files, using only Tofware's peak
shape brought CHO2+ and CH4NO+ within 0.3% and C2H3O2+ within 5%; with Tofware's width as well, all three
are within 0.3%. The tail of the well isolated peak at m/z 109.03 (0.3% at -14 sigma) also fits Tofware's
shape better. The shape is averaged from only 13 left and 17 right halves in the first file, and it is
determined again for every file.
*Suggestion:* let the runner use a given peak width and shape, for example from an `_IF.h5` file.
`_import_if` can already read the shape, but the runner always calculates a new one.

**20. Integrated peaks.** H5O2+ and H7O3+ have `def` = 0 in the peak list used here. Tofware integrates
them between the limits in the list (37.005 to 37.05 and 55.02 to 55.05). Integrating the raw spectra the
same way gives Tofware's values within about 1%, while opentof's fit differs by -5 to +9%.

**21. Negative values.** Example CH3O2+, which overlaps with an isotope of the very strong NO2+. Without
the setting to zero, the difference from Tofware went from +2.0% to 0.0% (one file, with Tofware's peak
width and shape). The other peaks changed by less than 0.1%.

**22. Imported peak widths.** The export writes the limits as peak center +/- 1.5 x FWHM, so they are 3 x FWHM
apart. The import divides this distance by 1.5 instead of 3. Found by reading the code; not tested whether
the imported widths are used for a fit afterwards.

**23. Unit in `_p.h5` files.** Tofware always takes `PeakData` as ions per extraction and multiplies it with
the extraction frequency (1e9 / `TofPeriod`, 16,396 per second here) to show ions/s. opentof wrote ions/s, so
its results were 16,396 times too high in Tofware. In the other direction, areas from Tofware's files were that much too
low in opentof. Now the export writes ions per extraction and stores this in the attribute `Signal Unit` of
`PeakData` (the name and text that Tofware uses for its fit results), and the import converts to ions/s.
Files from earlier opentof versions have no such attribute. The import recognizes them by
`TofwareDataFileRef` (only a file name, no path) and `hS_kVersion` = 1, and does not convert them.
**This changes the numbers in the files:** other scripts that read `_p.h5` files from opentof directly need to
convert as well.

**24. Name of imported values.** The export takes the `_area` columns, and Tofware's values are areas, too. The
import stores them as `_amplitude`, so code that looks for `_area` does not find them. Found by reading the code.
