# Brutus

Ab initio indexing of powder diffraction patterns, in a browser tab.

You give it a list of peak positions; it works out the unit cell. The name is
honest about the method — it is a brute-force search, and force is not
necessarily smart. But GPUs are very good at doing dumb things quickly, so
Brutus searches every crystal system, from cubic down to triclinic, one after
the other on the GPU, and exhausts search spaces that would be impractical on a
CPU.

Brutus runs entirely on your machine. Nothing is uploaded anywhere, there is no
account, and there is no install step.

---

## Running it

This program can be run by accessing <https://nitad54448.github.io/brutus/>.

If you want, you can copy all these files to a folder of your choice and run it
from there. This is a static site, so any web server will work; you can launch
one in Visual Studio or with:

```bash
cd brutus
python -m http.server 8000
# then open http://localhost:8000/index.html
```

Opening `index.html` straight off the disk (`file://`) will *not* work — the
app fetches the shaders and the space-group database at runtime, and browsers
block that for local files.

You need a browser with **WebGPU** (recent Chrome, Edge, or Safari 18+ with
graphics acceleration set to ON). You probably have a GPU, so if it does not
work it is the settings of your browser rather than the device. I tested this
program on many devices, even on an Android phone. Without WebGPU, cubic,
tetragonal and hexagonal are still indexed, on the CPU in a Web Worker;
orthorhombic, monoclinic and triclinic need the GPU.

---

## How it works

The program reads a data file and you detect the peak positions. Peak positions
are converted to Q-space, where $Q = 1/d^2$, because the relationship between
$Q$ and the Miller indices is linear in the reciprocal cell parameters:

$$Q_{hkl} = Ah^2 + Bk^2 + Cl^2 + Dkl + Ehl + Fhk$$

The assumption underneath everything is that the strongest low-angle
reflections have small integer indices. So the program picks some observed
peaks, guesses an $(hkl)$ for each, solves the linear system, and sees what
falls out. A trial that survives a cheap filter is then refined properly by
weighted least squares — including the zero-point error — and scored against
the whole peak list with M(20) and F(N).

The interesting part is the filtering, because the search generates enormous
numbers of candidates and almost all of them are nonsense. Each GPU thread
solves one system, throws away anything geometrically implausible, and scores
the survivor against the first ten peaks. Very few cells survive this test, but
since the program tests about 10 million cells per second, it will probably
find a valid cell, if the peaks, the volume and the systems are correctly
selected.

The checked systems are searched in order of decreasing symmetry: cubic,
hexagonal, tetragonal, orthorhombic, monoclinic, triclinic. While the GPU works
on one system, the candidates it has already found are refined on the CPU in
parallel. There is no separate rhombohedral search: every R lattice can be
described by its hexagonal triple cell, so the hexagonal search finds it. The
refinement then recognises it, flags it **R**, and counts M(20) on the R lines
only.

The full methodology is in **`brutus_help.html`**: the system
parameterisations, the figure-of-merit definitions, the weighting scheme, the
two-round zero-point strategy and the space-group statistics. It is more
thorough than this file, and it is the place to look if you want to know why
something behaves the way it does.

---

## Quick start

1. **Load a data file** (`File → Load pattern…`). Two-column text (`.xy`, `.xye`, `.csv`, `.txt`, in UTF-8 or
   UTF-16, quoted CSV fields included; a header line such as `Wavelength 0.79764` is picked up, with a
   decimal point or comma (a comma only between digits, so `Wavelength,2.2897` is 2.2897 Å) and in
   Å or, if it says so, nanometres (`nm`, `nanometres`, or `[nm]` before the value), and numbers may be written in
   scientific notation, as `numpy.savetxt` does), `.xrdml`, Bruker `.brml`
   (the first scan) and RawData `.xml` (the XML inside a `.brml`), `.ras`, `.uxd`, `.udf`, GSAS (`.gsa`,
   `.esd`, `.std`, `.xra`, `.fxye`), FullProf `.dat` and pdCIF. When the file records its
   radiation, the matching preset is selected: a Kα doublet gives the Kα-average
   preset (Kα₂ stripping becomes available, but stays off), a monochromated Kα1
   line the Kα1 preset. A header wavelength with no unit that is no tube line in Å, but would be one
   in nm, is flagged. Points with a non-numeric value, points outside 0–180° 2θ and trailing
   zero-intensity points are skipped, and the messages after the load say how many; in GSAS STD/ESD
   and Philips UDF files, whose angles follow from a start and a step, an unreadable value (`******`,
   `NaN`) is skipped in its place, so later points keep their angles. UXD ranges that share an end
   angle are joined. A file that fails
   to load replaces nothing: the current pattern, peaks and solutions are kept. That includes a file
   with fewer than 3 valid points, a file still being read when an indexing run starts, and one whose
   reading ends while the *Re-detect the peaks?* question is open.
2. **Detect peaks** (Peaks tab). Adjust `Min peak (%)`, `Prominence (%)`, `Bkg radius (Å⁻¹)` and
   `Smoothing (Å⁻¹)` until the marks match what you see.
3. **Curate the peak list.** This is the step that decides whether indexing
   works. (Once you have edited the list by hand, changing the 2θ range or the
   radiation no longer re-detects the peaks and discards your edits; only the
   four peak-finding sliders do, and loading another pattern asks first. A change
   that moves the data itself — turning `Strip Kα₂` on or off, or changing the
   radiation or typing a wavelength while the pattern is stripped — asks before it
   re-detects; *Keep my peaks* undoes the change.) Fix positions, delete impurity lines and any Kα₂ peak that was not
   flagged (keep the yellow, flagged ones; see *Kα₂ doublets* below), add
   anything the detector missed with `Ctrl + Click` (`Cmd + Click` on a Mac; on a touch screen: tick
   `Add peak` above the plot and tap). A 2θ typed into the table must be a valid angle that no other
   peak already has; moving a peak re-reads its height. Fifteen to twenty clean
   peaks, with nothing spurious at low angle, is the target.
4. **Set parameters** (radiation on the Data tab, search limits and crystal
   systems on the Indexing tab). Radiation preset, `Strip Kα₂` whenever the Kα
   doublet is resolved in your pattern (see *Kα₂ doublets* below),
   a chemically sensible `Max Volume`, the number of `Impurity Peaks` the list
   may hold (it is also what a lattice centering may carry as lines against
   it), and a `2θ Error` that matches your data
   (≈0.02° synchrotron, ≈0.05° typical lab). Decimal fields take a point or a
   comma. Then pick the crystal systems:
   every checked system is searched, one after the other. All are checked by
   default except triclinic, which is rare and the most expensive. The lines
   under the search parameters show, for each checked system, the HKL basis,
   the number of peaks combined and the number of trials, before you start.
5. **Index.** Press `Index` in the title bar (it becomes a red `Stop`; Esc
   stops too). Sort the solutions by M(20) or volume, either way, and open one
   to overlay its calculated tick marks on your pattern. Of two descriptions of the same
   lattice the more symmetric one is kept; when the less symmetric one fits
   more than twice as well (M(20)), both are listed, marked ≡ with each
   other's system: decide whether the distortion is real, and erase the other.

---

## Kα₂ doublets

With a Kα-average preset and `Strip Kα₂` off, Brutus flags resolved Kα₂
peaks (yellow rows) and keeps them out of indexing. Their Kα₁ parents (rows
marked `*`) are pure Kα₁ lines, so they are indexed and refined with λ(Kα₁);
every other peak uses the wavelength in the `Wavelength (Å)` box, the Kα
average, which is right for an unresolved doublet. The same rule holds in the
Refine MC and Space Group MC dialogs, the absence analysis and the
PDF report, and the plot draws those lines at their Kα₁ positions. Keep the
yellow rows in the list: they are what marks their parents as Kα₁ lines.

Reading those lines at the average instead would make the cell too large by
λ(avg)/λ(Kα₁) − 1 (0.08 % for Cu, 0.20 % for Mo) with a normal M(20). On
synthetic Cu Kα patterns of a cubic cell with a = 5.4309 Å:

| Pattern | Flagged | Stripped |
|---|---|---|
| all doublets resolved, zero 0.06° | 5.4309 | 5.4309 |
| low angle unresolved, high angle resolved, zero 0.04° | 5.4305 | 5.4309 |

Only a peak whose Kα₂ companion was found gets λ(Kα₁). A resolved Kα₁ line
whose companion was not picked, or a partly resolved peak whose maximum sits
between the two lines, stays at the average and shows up as a misfit (a
lower M(20)) instead of scaling the whole cell. Add the missed companion with
`Ctrl + Click` (`Cmd + Click` on a Mac) on its shoulder (`Snap` off) and the pair is recognised.
**Stripping Kα₂ remains the most accurate route**: every peak moves to its Kα₁
position and the wavelength switches to λ(Kα₁). A Kα₁ preset flags nothing, so
with one, delete any Kα₂ peaks by hand.

---

## When it finds nothing

Almost always the problem is the peak list. Check that the first ten to fifteen
lines really do belong to one phase and that their positions are accurate.

After that, the two settings that most often shut the search out:

- **`Max Volume`** (default 2000 Å³). This is a hard cut — a candidate cell
  larger than this is discarded before it is ever scored. A small-molecule
  organic with Z = 4 and thirty non-hydrogen atoms is already around
  2000–2500 Å³, and anything pharmaceutical-sized is well past it. If your
  sample is molecular, try 8000 before changing anything else.
- **`2θ Error`.** The GPU pre-filter has no zero-point freedom — that is
  refined later, on the CPU, for candidates that already survived. A systematic
  zero offset therefore shows up as a uniform error on every peak, and once it
  approaches the stated tolerance nothing gets through.

Since v2026-08-28 the app tells you which of these it was. A run that finds
nothing reports the volume range of the candidates it saw and how many peaks the
best of them kept inside the error budget, so "no solutions" comes with a reason
and a setting to change.

The search parameters are shared by all systems and rarely need touching:

| Setting | Default | Effect |
|---|---|---|
| `HKL Basis (% / unknown)` | 5 | Size of the HKL basis, in percent of each system's full list, per unknown cell parameter: 10 % for tetragonal and hexagonal (2 unknowns), 15 % for orthorhombic, 20 % for monoclinic, 30 % for triclinic. Cubic always searches its whole list (752 hkl, 9,024 trials), which costs next to nothing. Orthorhombic and monoclinic never go below all 36 axial reflections plus 40 mixed ones. Typical range 2–12. |
| `Depth` | 3 | Peaks combined = number of unknowns + Depth: 6 for orthorhombic, 7 for monoclinic, 9 for triclinic. Cubic, tetragonal and hexagonal have only one or two unknowns and use three times that: 12 and 15. Always capped by the peaks you have picked. |
| `FoM Tolerance` | 1.25 | Threshold of the GPU pre-filter. Lower is stricter. |
| `Candidate buffer` | 100 | In thousands of cells, per system. |

If a system fills the candidate buffer, its search stops early and the run moves
on to the next system. The message that ends the run (it stays in the status
bar) and the PDF report then say how much of it was actually searched, for
example `Orthorhombic at 0.67%`. A cell missing
from the part that was never searched means nothing, so make the search more
selective rather than enlarging the buffer: lower `FoM Tolerance` or
`2θ Error`, reduce `Max Volume`, or use a smaller `Depth` or HKL basis.

---

## How many solutions are kept

The list keeps at most 50 solutions (plus the partner of an ≡ pair), best M(20) first, after equivalent
descriptions of one lattice are merged. Every system that has cells keeps a reserved share of those 50
(50 divided by the number of systems present, so 25 each for two, 8 for six); places a system does not fill go
to the best remaining cells. While a run goes on, its own cells are cut the same way, from more than 500 to 400;
cells of earlier runs are not touched until the run ends, since their M(20) was computed on other data. The
run that just finished takes the 50 places first; cells of earlier runs fill what is left. When distinct
cells are dropped by the limit, the closing message and the Log say how many, and the same goes for cells
with no valid volume or M(20), which the final sieve removes. A run that finds nothing says
so, and why, even when solutions of earlier runs are still listed. The
Log gives the count per system after the sieve. Details: `brutus_help.html`, *Evaluating Solutions*.

---

## Space groups

Once you have a cell, Brutus works out which space groups are compatible with
the systematic absences. Two things do this, and they answer different
questions.

The **automatic analysis** runs on every solution and produces a compatibility
list: which settings the observed reflections contradict, and by how many. It is
grouped by violation count, not ranked — it tells you what the data rule out,
not which survivor is likeliest. Every setting with no hard violation is
listed.

**Space Group MC** runs on request, for one cell. It refines the cell under each
hypothesis in turn and ranks *extinction classes* — sets of space groups that
powder data provably cannot separate — by a log-odds score, with a margin over
the runner-up and a "not decisive" note (an `SG?` badge on the solution) when that margin is too small to call.
This is the one that claims a winner, and the PDF report reproduces its
conclusion rather than recomputing anything. A class contradicted by a hard violation never carries a
margin, so it is never called decisive, even when no class survives; nor is a class that no other surviving class
was refined to the same depth as (raise *Refine top classes* to refine more of them). The impurity allowance forgives hard
violations first, then unindexed peaks, then the soft ones (Kα₂, weak, ambiguous), which never rule a class out. A triclinic
cell is not scanned: P1 and P-1 forbid no reflection, so there is a single class; nor is a cell for which every class predicts the same lines in the measured range. Stop takes effect
between classes.

Underneath, absences are computed from the **symmetry operators**, not looked up
from reflection-condition strings. For every operator $(R, \mathbf{t})$ of a
group,

$$F(\mathbf{h}) = \exp(2\pi i\,\mathbf{h}\cdot\mathbf{t})\,F(\mathbf{h}R)$$

so a reflection is extinguished exactly when some operator leaves it fixed
($\mathbf{h}R = \mathbf{h}$) while shifting its phase
($\mathbf{h}\cdot\mathbf{t} \notin \mathbb{Z}$). That single test replaces the
whole business of parsing condition strings, guessing which zone a reflection
belongs to, and reconstructing the conditions the tables leave implied. It is
integer arithmetic throughout, with no tolerance to get wrong.

A powder peak, however, is a *line*, not a single reflection, and every
reflection that falls on it contributes. A line counts as forbidden only if
every reflection on it is: its whole metric orbit (320 and 230 in a cubic cell,
$(h,k,l)$ and $(k,h,l)$ in a hexagonal one), plus any reflection that coincides
with it exactly (cubic 221 and 300). Both routes apply this rule. Testing only
one representative reflection would reject the R groups, Pa-3, Ia-3 and the
cubic c-, n- and d-glide groups on patterns that obey them exactly.

The **Solution** menu works on the open solution. Besides Test Space Group it
offers two tools for choosing a group by hand:

- **Explore Space Group…** attaches any of the 530 settings to the solution and
  draws its allowed reflections (the **Space group** layer of the plot). A solution can hold several groups;
  they are saved in the project, listed in the PDF report and written to the
  pdCIF.
- **Convert…** carries the cell to a maximal **subgroup** (translationengleiche
  or klassengleiche, listed from the operators with
  `sg_subgroups.js`) or to another group related by a change of axes
  (`sg_convert.js`), and adds the result as a new solution. The subgroups are
  named by matching their operators against `sg_ops.json`, from a reduced
  basis of each subgroup's lattice (a fraction of a second for most groups,
  R-centred ones included); *Add as solution* waits until the naming is done. The M(20) of the new
  solution is the parent's: it is not recomputed. The *Current space group* list offers only settings
  in the axes Brutus produces (b-unique monoclinic, R groups in hexagonal axes), and a cell converted to
  an R group in hexagonal axes keeps its R lattice.

The technical guide (`Help` in the title bar) describes both in full.

---

## The space-group database

`sg_ops.json` holds all **530 settings of the 230 space groups** — every
symmetry operator, the zone definitions, and the printed reflection conditions —
in about 240 KB. Rotation matrices are dictionary-encoded against a shared table
of the 64 distinct ones.

`sg_ops.json` is generated directly from [cctbx](https://cctbx.github.io/):

```bash
python scripts/build_sg_db.py --out sg_ops.json
```

You only need this if you want to rebuild the database; a working copy ships
with the repository. It requires a cctbx environment — nothing else in Brutus
does.

The zones and conditions are *derived from* the operators rather than copied
from a table, so they cannot drift out of step with what the application
actually uses. They come out in International Tables form (`00l: l=6n` for
P6₁, `h-hl: h+l=3n, l=2n` for R-3c). The rule strings are then checked against
the operators, read exactly as the app reads them, first per setting and again
on the finished file. The file is written only if every check passes, so a
failed build leaves the previous `sg_ops.json` in place. Three commands let you
check it without trusting me:

```bash
python scripts/build_sg_db.py --self-test         # checks the maths, no cctbx needed
python scripts/build_sg_db.py --check sg_ops.json # re-verifies a finished file
node tests/check_sg_ops.mjs sg_ops.json           # checks the app can consume it
```

`--self-test` builds eleven space groups by closing published generators,
checks each group's order against its published value first (so a typo in a
generator fails loudly rather than quietly testing the wrong group), then
derives the reflection conditions and compares them against the International
Tables. `--limit N` builds only the first N settings, as a smoke test; the
result goes to `sg_ops.partial.json`, so it cannot replace the real database.

`check_sg_ops.mjs` also reports how many settings are actually *reachable*.
About 77 are deliberately excluded: monoclinic settings that are not b-unique,
and settings written on rhombohedral rather than hexagonal axes. That is
correct, not a loss — Brutus produces b-unique monoclinic cells and indexes
R lattices in hexagonal axes, so a condition list written for other axes refers
to different indices, and applying it would be wrong.

---

## Repository layout

**Runtime** — everything below is needed to serve the app:

| File | |
|---|---|
| `index.html` | the application: the markup and the ordered list of scripts, which the loader runs in order with the version from `js/core/version.js` |
| `js/core/version.js` | the single source of truth for the application version (`APP_VERSION`); every script reads it, and the stylesheet links in `index.html` repeat it by hand (a test checks they agree) |
| `js/crystallography/limits.js` | shared runtime limits, numerical policy thresholds, input bounds and defaults; loaded before the application and in both workers |
| `brutus_help.html` | full technical documentation |
| `js/core/workspace.js`, `js/core/shell.js` | the window around the plot: log, history, projects, theme, title-bar menus, Index / Stop and the run lock, plot strip, metadata, status bar |
| `js/convert/`, `js/dialogs/convert.js` | Convert: `sg_subgroups.js` and `sg_convert.js` (maximal subgroups and basis transformations) and the dialog that uses them |
| `js/core/`, `js/data/`, `js/parsers/`, `js/peaks/`, `js/chart/`, `js/dialogs/`, `js/report/`, `js/indexing/`, `js/main.js` | the UI: state, file readers, peak picking, chart, dialogs, exports and report, and the indexing orchestration (`js/indexing/run.js`) |
| `js/crystallography/` | the crystallography: HKL generation, least squares, figures of merit, Niggli reduction, space-group analysis. The same files run on the main thread and in both workers; `manifest.js` lists them in load order |
| `js/workers/` | `index-worker.js` (CPU search of cubic, tetragonal and hexagonal when WebGPU is not available, and post-processing) and `refinement-worker.js` (batch refinement; a pool of these runs alongside the GPU search) |
| `js/gpu/` | `webgpu-engine.js` (device, buffers, dispatch chunking, combinadics), `gpu-setup.js` (the search plan: basis size, peaks and trials for each system) and `gpu-limits.js` (pre-flight checks and the Index button) |
| `shaders/*.wgsl` | the compute kernels: `highsym_solver.wgsl` (cubic, tetragonal, hexagonal), `ortho_solver.wgsl`, `monoclinic_solver.wgsl`, `triclinic_solver.wgsl` |
| `sg_ops.json` | the space-group database |
| `css/` | `styles.css`, `workspace.css`, `dialogs.css`, `inter-font.css`, and `Inter-Variable.ttf` (styling and bundled font) |
| `vendor/` | third-party browser libraries (`chart.umd.js`, `hammer.min.js`, `chartjs-plugin-zoom.min.js`, `jspdf.umd.min.js`), and `vendor/mathjax/tex-svg.js` (MathJax 3.2.2), which typesets the formulas of `brutus_help.html` without a network connection |

**Tooling** — not deployed, not needed to run anything:

| Script | |
|---|---|
| `scripts/build_sg_db.py` | builds `sg_ops.json` from cctbx |
| `tests/check_sg_ops.mjs` | validates the database against the application |
| `tests/check_pipeline.mjs` | verifies the app (`js/indexing/run.js`), the engine and the shaders still agree on how the HKL basis is packed, for all six systems |
| `tests/check_manual_sg.mjs` | checks that all 530 settings calculate, the F extinctions, Pa-3 and the filter restoration |
| `tests/check_workspace_browser.mjs` | real-page tests including project precision, restored PDF analysis, import security and irregular XRDML round trips; `BRUTUS_CHROME` overrides the browser path, and `BRUTUS_TEST_GPU=1` also compiles and dispatches all six GPU solvers, and checks that a search which fills its candidate buffer exactly is not reported as truncated |
| `tests/check_load_order.mjs` | checks that the scripts in `index.html` and the worker manifest load in a safe order (nothing runs before what it uses is defined) and that the two lists agree. Needs `npm install --no-save typescript@5`, or `TYPESCRIPT_PATH` pointing at a TypeScript 5 installed elsewhere |
| `tests/check_ui_regressions.mjs` | checks file-load races, scan sorting, numeric inputs (arrow keys on a blank field), Kα₂ tolerance updates, indexing locks, Save-dialog keyboard behavior, Undo blocked behind an open dialog, Unload clearing the 2θ range, Save project reporting a failure, History skipping a Start that never searched (and closing its Log line), a repeated search failure reported once, the incremental Log, the file:// and missing-database messages, notices shown one at a time and not answered by a held key, the replace-the-session question listing the run History when a project is opened, the large-history offer coming back once the history has doubled and checked when a project opens, Save project refusing a file too large to open again, the Solutions lamp after a restore, closing the tab while History holds runs, the modal overlays outside the controls panel, the stylesheet version, and a session reset cancelling a pending peak re-detection. Run with `node --test tests/check_ui_regressions.mjs`; no dependencies needed |
| `tests/check_parser_regressions.mjs` | malformed input rejection, pdCIF tokenization, explicit-angle exports and consistent space-group identifiers |
| `tests/check_project_regressions.mjs` | lossless project values, absence Sets and infinite margins, a "no margin" (null) kept on reopening, import validation and rollback, escaped solution markup, history size accounting, oversized and malformed projects, and GPU-only systems never ticked without WebGPU |
| `tests/check_science_boundaries.mjs` | exact fits, uncertainty at the monoclinic 90° fold, geometric volumes and bounds after refinement, the line count of M(N), a zero offset larger than the tolerance, fits with no degree of freedom, R/P twins of a cubic lattice, the zero held fixed in Refine, a wavelength of 0, line-list completeness against a full-sphere enumeration, uncertainties with near-zero off-diagonal terms, the volume uncertainty, singular normal equations, Niggli reduction of a cell with no volume, the bound on a fitted zero, the indexed counts of Refine MC and swap cells, refinement round 2 pairing with the round-1 cell's own lines, the 1° zero bound of Refine MC and its zero fitted at the minimum peak count, and monoclinic uncertainties just below β = 150° |
| `tests/check_convert.mjs` | Convert: every maximal subgroup of R-3c, Pnma and C2/c is named, a change of setting keeps the volume, a supergroup needs a metric that has its symmetry, an R subgroup in hexagonal axes keeps the R lattice, the *Current space group* list offers only settings in Brutus's axes, says when the solution's own group is not among them, and opens an R cell on an R setting. Run with `node --test tests/check_convert.mjs` |
| `tests/check_absences.mjs` | systematic-absence analysis on ideal patterns of fourteen space groups: centring, no violation for the true setting, the characteristic reflection conditions, independence of the zero correction. Run with `node --test tests/check_absences.mjs` (a few seconds) |
| `tests/check_device_loss.mjs` | interruption bookkeeping, partial-result analysis, and protection from stale GPU/run callbacks |
| `tests/check_indexing_regressions.mjs` | the per-system share of the solution list, the in-run cut sparing earlier runs, cells the final sieve cannot rank, the run's own settings in the closing explanation (also after a device loss), the in-run cut counted on the run's own cells, systems skipped at the outset left out of the explanation, worker-pool lifecycle (a worker that fails before it is ready stops respawns) and unreadable worker messages, the GPU pre-filter and NaN-safe shader range tests, Stop then Start while a shader compiles, and the 32-bit trial-index bound. Run with `node --test` |
| `tests/check_io_regressions.mjs` | reading, loading and export: small intensities kept, bad points skipped rather than ending the scan, too-short files and loads overtaken by a run replacing nothing, UTF-16 files, header wavelengths (comma, nm), GSAS wavelength and FXYE export, pdCIF ranges without an increment, FullProf detection, export precision, CIF quoting and the volume s.u., a pdCIF that records the Test Space Group verdict whichever way its group was chosen (also a group chosen outside the tested class), header wavelengths set off by a separator or a bracketed unit, quoted CSV, GSAS NaN and overflow fields kept in place and a "Bank" title, UDF bad values kept in place, UXD ranges sharing an end point, a rounded FullProf angle column, an ASCII pdCIF with six-decimal 2θ, small ESD values, the wavelength in a GSAS export's title, and loads refused while a question is open. Run with `node --test` |
| `tests/check_sg_regressions.mjs` | Test Space Group margins: a falsified class is never decisive, a class with no comparably refined runner-up has no margin, the dialog's wording when there is no margin, and the impurity allowance forgives hard violations, then unindexed peaks, then soft violations. Run with `node --test` |
| `tests/check_peaks_report.mjs` | peaks, plot, dialogs and report: asking before hand-edited peaks are re-detected (Strip Kα₂, preset, typed λ; an answer after another pattern was opened changes nothing), a hand edit made while a redraw is pending, a re-detection or redraw still pending when another pattern comes in, close peaks on fine-step data (and the lab window with the prominence filter off), table edits (height, invalid and duplicate 2θ, close pairs kept on purpose), Cmd+click and Ctrl+drag, the panel divider (cursor and lost releases), the d axis, Test Space Group with a single observable class, Convert (an error while naming, the filters), Refine MC duplicates, and the PDF report (a failing analysis, local path, M(n) label, volume esd, overlays and a hover, the peak list as it was when asked for, hard violations after the impurity allowance, changed-since-the-run, concurrent requests). Run with `node --test` |
| `tests/regression_test.mjs` | Node regression tests of the crystallography code: known cubic, tetragonal, hexagonal and orthorhombic cells, Niggli reduction, error propagation against Monte Carlo (orthorhombic, monoclinic, hexagonal and triclinic, the volume included), Kα₁ lines indexed with λ(Kα₁), and the final sieve keeping the most symmetric description of a lattice, or both when a less symmetric one fits clearly better (about three minutes) |

Run the scripts in `tests/` from the app folder, the one holding `index.html`
(for example `node tests/check_pipeline.mjs`): `check_pipeline.mjs`,
`check_sg_ops.mjs` look for the app files in the current directory.

`check_sg_ops.mjs` and `check_pipeline.mjs` are worth running after touching the
code they cover, because both failures are otherwise invisible: the run
completes, every candidate cell is nonsense, and you get no solutions and no
error. Run `check_load_order.mjs` after moving code between files or adding a
script: the scripts share one global scope, and a name used before the script
that defines it has run fails only when that code path executes.

Change application policy in `js/crystallography/limits.js`. Numeric controls
receive their bounds and defaults from that file; CPU refinement, Monte Carlo,
swap fitting and GPU dispatch read the same physical limits. GPU angle bounds
travel in the shared uniform buffer. Matrix dimensions, format widths and other
mathematical/protocol constants remain beside their algorithms.

Project saving retains the measured and fitted numerical precision. Invalid
projects are validated before replacement, with rollback if restoration fails.
UXD, XRDML, GSAS and Bruker RawData XML exports preserve irregular angle
coordinates. Bruker import follows GSAS-II's measured-time/effective-time
scaling and leaves the absorption-factor column unapplied. Rigaku RAS preserves
stored intensities and reports non-unit attenuator factors without applying them.
Recognized invalid or unsupported data files
report their parser error instead of being retried as generic two-column data.

### A note on the browser cache

The page, the two workers and the GPU shaders must all come from the same build:
if the browser serves an old crystallography file to the workers while the page
runs a new one, the result is not an obvious caching error but, for example, a
results table and a PDF report that disagree. The version is therefore written
once, in `js/core/version.js` (`const APP_VERSION = '...'`). `index.html` loads
`js/core/version.js` first, never from the cache (with a `?t=` query unique to each load, so a stale copy
cannot stamp the new build with the old number), starts the other scripts only once it has loaded (or
shows the start-up error banner if it fails), and appends `APP_VERSION_QS` (`?v=<version>`) to each
subsequent script; the same number reaches the workers, the shaders and
`sg_ops.json`, and it is shown at the bottom right of the window and in the PDF
report. The stylesheets load before any script can stamp them, so their four links
in `index.html` carry the same `?v=<version>` written by hand. Edit `APP_VERSION`
in `js/core/version.js` after any change, and the `?v=` of those four links with
it (`tests/check_ui_regressions.mjs` fails while they differ). The app
must be served over HTTP, as `sg_ops.json` already required.

---

## References

Brutus was developed by Nita Dragoe at Université Paris-Saclay (2024–2026), as
a successor to the earlier program *Powder* (1999–2000). If you use it, please
cite [https://doi.org/10.13140/RG.2.2.18182.84806](https://doi.org/10.13140/RG.2.2.18182.84806).

1. **M(20):** de Wolff, P. M. (1968). *J. Appl. Cryst.* **1**, 108–113.
2. **F(N):** Smith, G. S. & Snyder, R. L. (1979). *J. Appl. Cryst.* **12**, 60–65.
3. **Kα₂ elimination in q-space:** Zhang, Z. *et al.* (2026). *Measurement* **276**, 121448. Brutus inverts the doublet exactly, starting from this method, as described in `brutus_help.html`.
4. **cctbx:** Grosse-Kunstleve, R. W., Sauter, N. K., Moriarty, N. W. & Adams, P. D. (2002). *J. Appl. Cryst.* **35**, 126–136.
5. **Earlier program:** Dragoe, N. (2001). *J. Appl. Cryst.* **34**, 535.

Bug reports and awkward patterns that refuse to index are both welcome:
[open an issue](https://github.com/nitad54448/brutus/issues/new?template=bug_report.yml).

---

## License

Original Brutus material is licensed under a
[Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License](http://creativecommons.org/licenses/by-nc-nd/4.0/).

<a rel="license" href="http://creativecommons.org/licenses/by-nc-nd/4.0/">
  <img alt="Creative Commons License" style="border-width:0" src="https://i.creativecommons.org/l/by-nc-nd/4.0/88x31.png" />
</a>

Bundled third-party components keep their own terms; see [LICENCE](LICENCE).

*This document and most of the code porting was done by an AI. Last updated: 18 December 2026.*

## Manual space-group comparison

Open a solution in **Solutions**, then choose **Solution → Explore Space Group…**
(the crystal system filter starts on that of the solution's cell)
and filter by crystal system, centering, international
number, Hermann–Mauguin symbol, Hall symbol or setting. **Add to solution** attaches
the chosen setting to the solution: it is listed under the solution, saved in
the project, and written to the PDF report and the pdCIF.
The database contains 230 space groups in 530 settings. Green reflection ticks
show the chosen setting alongside the observed peaks and the solution's blue
calculated ticks. **Remove from solution** in the same dialog clears them.

This is a fixed-cell extinction comparison. It uses the displayed cell axes,
wavelength and zero correction, without refining the cell or converting its
basis. Alternative monoclinic and rhombohedral settings therefore require a
cell expressed in those axes. Selecting a different solution clears the manual
hypothesis. Groups with identical extinctions cannot be distinguished by this
comparison.


## Workspace and projects

The title bar holds **About** (shown in the right panel), **⇄ Panels**,
the **File** and **Solution** menus, **Report**, **Index** and a sun and moon switch for the light or dark theme.
**File** contains pattern loading, pattern export, project saving/loading and
unloading. **Solution** acts on the solution open in the Solutions tab and is
disabled without one: **Refine** (Monte-Carlo; it reports each restart and can be
stopped, keeping the best cell so far; a cell already listed is selected, not added twice), **Test Space Group** (Space Group
MC), **Convert…** (to a maximal subgroup, translationengleiche or klassengleiche,
or to another group; the subgroup lists come from `sg_subgroups.js` and
`sg_convert.js`, the cell is converted and its M(20) is the parent's),
**Explore Space Group…**, **Export pdCIF** and **Erase** (the message that follows has
an Undo button; Ctrl+Z does the same, except while a dialog is open). **Unload** returns
the window to its opening state, the 2θ range included.

The left panel is **Data** (pattern and its metadata, 2θ range, radiation, search
parameters), **Peaks**, **Indexing** (crystal systems, GPU parameters) and
**Solutions** (one accordion per solution, one open at a time, with symmetry,
cell, volume, M(20), Niggli cell and space group).

While a search runs, **Index** turns into a red **Stop** (Esc does the same) and
everything else is locked until it ends; the plot, Log and History stay readable.

The plot has Linear / √I / log I, then Background, **Data** (the experimental
pattern), **Peaks** (experimentally detected peaks), **Cell** (reflections of the open
solution) and **Space group** (reflections allowed by the space group of the open solution:
the one chosen for it, or the first group Test Space Group proposed), each with the
colour of its layer, then Reset view, Save PNG and a
mouse-help tooltip. Opening a solution shows its Cell and Space group markers; closing it
deselects it, which also switches the Solution menu off. A solution can hold several
space groups; the radio button beside each one picks the group drawn on the plot.
A closed solution row shows the free angles as well (β for monoclinic, all three for
triclinic); an open one gives every refined parameter with its standard deviation (the
volume included), M(N) and F(N).
**Report** prints the open solution only, or all listed solutions when none is open.
Its parameter block is that of the last run (recorded when the search started), and says
so; anything changed since is named on a line of its own (Kα₂ stripping and a peak list
edited without changing its length included). The volume is printed with its standard
deviation, and a report opened from a local copy prints "(local copy)" rather than its file path.
The Log tab narrates each run: parameters, the plan, time and candidate cells of every
crystal system, the sieve and the space-group analysis. During a run a thin bar under the
title bar shows the progress, measured in trials (so the long monoclinic search is not
squeezed into one fifth of it), and the status bar gives the system, its percentage, the
candidates so far and an estimate of the time left. An error message stays until it is
clicked away or replaced. The status bar is one line: the
current status under the controls, the position under the plot pointer where the
plot starts (at the left when the panels are swapped), then the open solution and
the version (right).

The version is written in `js/core/version.js` (`APP_VERSION`).
`index.html` loads it first, never from the cache, and stamps it on every script, worker,
shader and the space-group file, and the window shows it at the bottom right. The
four stylesheet links in `index.html` repeat it by hand.

**Plot**, **Log** and **History** select result views. History records indexing
runs and can restore their pattern, peaks, parameters and solutions (the Restore
button is at the right of each entry). A Start that ends before anything is searched (too
few peaks, no runnable system, Stop during set-up) is not recorded. At 100 MB of history the program offers, once, to remove the oldest runs.
It asks before saving a project larger than 10 MB, and before saving a report of
more than 100 pages (these two only when you save). Every dialog and notice follows the light or dark theme
of the window. Messages
and run summaries appear in Log. Green manual space-group ticks have the same
position/HKL tooltips as blue calculated ticks. In **Snap: Calc** mode, a manual
comparison uses its allowed reflections as snap targets.

**File > Save project** downloads a `.brutus` project containing the original
and working patterns, edited peak list, solutions and selection, input settings,
manual space-group comparison, plot bounds, log and run history. **Open
project** restores it without rerunning peak detection or indexing. Projects
are local JSON files; no data is uploaded. Finish or stop an indexing run before
opening or saving a project. A project larger than 500 MB is refused, as one the browser
cannot read whole; a project that cannot be saved says why. Pattern export remains a separate
File command: an irregular scan saved as GSAS is written as FXYE (`.fxye`), XY/CSV/DAT keep
2θ to six decimals and intensities to ten significant figures, and the pdCIF carries the
volume with its standard uncertainty.
