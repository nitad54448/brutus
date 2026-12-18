// js/indexing/run.js
// Indexing runs: startIndexing (GPU searches, CPU fallback, refinement),
// finalizeIndexing and stopping a run.
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

// What the last run searched with, for the final status line and the report.
// null when the run did not use the GPU (CPU fallback only).
let lastGpuRunSettings = null;
// Every parameter the report prints, as the last run saw it (set when its
// search starts): radiation, tolerances, 2-theta range, peak-search settings,
// number of peaks used. The report used to read the controls as they stand
// when it is written, so changing a field after a run changed what the report
// said the run had used.
let lastRunParameters = null;
// Systems whose GPU search stopped because the candidate buffer filled, as
// { label, fraction } with the fraction of the search space actually visited.
// Reported in the final status line and the PDF report.
let lastTruncatedSystems = [];
// One row per checked system, in search order, for the PDF report and the
// console: basis size, peaks combined, trials searched / planned, candidates
// sent to refinement, time, and a note (truncated, skipped, stopped...).
// `done` is filled in by finalizeIndexing from the same taskProgress the
// overall "Trials:" line uses, so the rows always add up to it.
let lastSystemSearchStats = [];
// Totals of the last run for the PDF report, printed under the per-system
// table: trials searched / planned (planned is null for a CPU-only run),
// wall-clock time, and any failure messages.
let lastRunTotals = null;
// "12%", "3.4%", "0.0089%": enough digits that a search cut off near its start
// does not read as 0.
// Whole minutes and seconds, rounded ONCE: rounding the seconds on their own
// turned 119.6 s into "1 min 60 s".
const minutesAndSeconds = (ms) => {
    const total = Math.round(ms / 1000);
    return { min: Math.floor(total / 60), sec: total % 60 };
};
// Fixed-width text rows (for the Courier font of the PDF report and the
// console): header first, then one line per system.
const formatSystemSearchStats = (rows) => {
    const n = (v) => (v === null || v === undefined) ? '-' : Math.round(v).toLocaleString('en-US');
    const out = ['System         HKL  Peaks          Searched / Planned trials      Cand.    Time  Note'];
    for (const r of rows) {
        const pct = (r.total && r.total > 0) ? ` (${fmtSearchedPercent(Math.min(1, r.done / r.total))})` : '';
        const trials = (r.total === null && r.mode === 'CPU')
            ? `${n(r.done)} (CPU)`
            : `${n(r.done)} / ${n(r.total)}${pct}`;
        const time = (r.timeMs === null) ? '-' : (r.timeMs >= 60000
            ? (({ min, sec }) => `${min}m${String(sec).padStart(2, '0')}s`)(minutesAndSeconds(r.timeMs))
            : `${(r.timeMs / 1000).toFixed(1)}s`);
        out.push(r.label.padEnd(13) + n(r.nHkl).padStart(5) + n(r.nPeaks).padStart(7) + '  ' +
                 trials.padStart(37) + n(r.candidates).padStart(10) + time.padStart(8) +
                 (r.note ? '  ' + r.note : ''));
    }
    return out;
};
// The run is narrated in the Log tab: parameters first, then each system's plan and its time, then the totals.
const runLog = (message) => { if (typeof appendWorkspaceLog === 'function') appendWorkspaceLog(message); };
const fmtDuration = (ms) => ms >= 60000 ? (({ min, sec }) => `${min} min ${sec} s`)(minutesAndSeconds(ms)) : `${(ms / 1000).toFixed(1)} s`;
const fmtCount = (v) => Math.round(v).toLocaleString('en-US');
const fmtSearchedPercent = (fraction) => {
    const pct = fraction * 100;
    if (pct >= 10 || pct === 0) return pct.toFixed(0) + '%';
    if (pct >= 1) return pct.toFixed(1) + '%';
    return pct.toPrecision(2) + '%';
};

// How each system's hkl basis is packed for the GPU.
//
// The shaders do not receive raw [h,k,l,pad]; they receive the PRODUCTS they
// actually consume. Both the matrix rows and the FoM inner loop want them, and
// the FoM used to recompute them for every candidate cell against every basis
// reflection -- which is where nearly all GPU time went. Computing them once
// here removes those multiplies from the innermost loop and turns scalar loads
// into one 16-byte vector load.
//
// This is not an approximation: the indices are small, so every product is a
// small integer, exactly representable in f32. The shader gets bit-for-bit
// what it used to compute.
//
//   cubic          vec4(h^2+k^2+l^2, 0, 0, 0)          highsym_solver.wgsl
//   tetragonal     vec4(h^2+k^2, l^2, 0, 0)            highsym_solver.wgsl
//   hexagonal      vec4(h^2+hk+k^2, l^2, 0, 0)         highsym_solver.wgsl
//   orthorhombic   vec4(h^2, k^2, l^2, 0)              ortho_solver.wgsl
//   monoclinic     vec4(h^2, k^2, l^2, hl)             monoclinic_solver.wgsl
//   triclinic      2 x vec4: (h^2,k^2,l^2,kl), (hl,hk,0,0)   triclinic_solver.wgsl
//
// The engine reads the stride from cfg.hklFloats. Keep this table in sync
// with the @binding(1) comments in the .wgsl files.
//
// HKL_PACKING is stamped onto the returned array and re-checked by the
// engine. Raw indices and packed products have the SAME stride for most
// systems, so a mismatch is otherwise invisible: the run completes and
// silently finds nothing. That is exactly the bug this tag exists to catch.
const HKL_PACKING = 'products/v1';

const HKL_PACKERS = {
    cubic: { floats: 4, pack: (o, i, h, k, l) => {
        const b = i * 4;
        o[b] = h * h + k * k + l * l; o[b + 1] = 0; o[b + 2] = 0; o[b + 3] = 0;
    } },
    tetragonal: { floats: 4, pack: (o, i, h, k, l) => {
        const b = i * 4;
        o[b] = h * h + k * k; o[b + 1] = l * l; o[b + 2] = 0; o[b + 3] = 0;
    } },
    hexagonal: { floats: 4, pack: (o, i, h, k, l) => {
        const b = i * 4;
        o[b] = h * h + h * k + k * k; o[b + 1] = l * l; o[b + 2] = 0; o[b + 3] = 0;
    } },
    orthorhombic: { floats: 4, pack: (o, i, h, k, l) => {
        const b = i * 4;
        o[b] = h * h; o[b + 1] = k * k; o[b + 2] = l * l; o[b + 3] = 0;
    } },
    monoclinic: { floats: 4, pack: (o, i, h, k, l) => {
        const b = i * 4;
        o[b] = h * h; o[b + 1] = k * k; o[b + 2] = l * l; o[b + 3] = h * l;
    } },
    triclinic: { floats: 8, pack: (o, i, h, k, l) => {
        const b = i * 8;
        o[b] = h * h; o[b + 1] = k * k; o[b + 2] = l * l; o[b + 3] = k * l;
        o[b + 4] = h * l; o[b + 5] = h * k; o[b + 6] = 0; o[b + 7] = 0;
    } },
};

// Build the HKL basis array.
//   n_hkl_for_basis  reflections whose K-combinations are searched
//   splitSpecial     axial HKLs (two of h,k,l are 0) are moved to the front of
//                    the list before truncation (ortho, mono)
//   fomFullList      upload the WHOLE list, so the GPU FoM scores against all
//                    of it while the search still uses only the first
//                    n_hkl_for_basis (high-symmetry systems; see
//                    highsym_solver.wgsl). Otherwise only the search basis
//                    is uploaded and both counts are the same, as before.
const buildHklBasis = (system, n_hkl_for_basis, splitSpecial, fomFullList = false) => {
    const hkl_full = get_hkl_search_list(system);
    let ordered;
    if (splitSpecial) {
        const special = [];
        const regular = [];
        for (const hkl of hkl_full) {
            const [h, k, l] = hkl;
            if ((k === 0 && l === 0) || (h === 0 && l === 0) || (h === 0 && k === 0)) {
                special.push(hkl);
            } else {
                regular.push(hkl);
            }
        }
        ordered = [...special, ...regular];
    } else {
        ordered = hkl_full;
    }
    const nSearch = Math.max(0, Math.min(n_hkl_for_basis, ordered.length));
    const hkl_basis_raw = fomFullList ? ordered : ordered.slice(0, nSearch);
    const packer = HKL_PACKERS[system];
    if (!packer) throw new Error(`No HKL packer registered for system '${system}'.`);
    const hklBasisArray = new Float32Array(hkl_basis_raw.length * packer.floats);
    hkl_basis_raw.forEach((hkl, i) => { packer.pack(hklBasisArray, i, hkl[0], hkl[1], hkl[2]); });
    return { nSearch, hkl_basis_raw, hklBasisArray, hklFloats: packer.floats, hklPacking: HKL_PACKING };
};

const startIndexing = async () => {
if (isIndexing) return;
// A Space Group MC scan runs in timer chunks against the current peaks and
// solutions; a run started under it would replace both mid-scan.
if (typeof sgRunning !== 'undefined' && sgRunning) {
    showStatus('Wait for the space-group scan to finish (or stop it) before indexing.', 'info');
    return;
}
// Canonical order (SEARCH_ORDER, highest symmetry first), whatever the order
// of the checkboxes in the markup: it is the order the GPU searches run in.
const checkedValues = new Set(Array.from(ui.systemCheckboxes).filter(cb => cb.checked).map(cb => cb.value));
const systemsToSearch = SEARCH_ORDER.filter(s => checkedValues.has(s));
if (systemsToSearch.length === 0) {
    showStatus("Please select at least one crystal system to search.", "error");
    return;
}
// The systems the post-processing transforms may produce.
const allowedSystems = systemsToSearch;

const mySessionToken = ++indexingRunToken;
const runStopSignal = { stop: false };
gpuStopSignal = runStopSignal;
indexingFailures = [];
// Kept so a Start that ends before searching anything (too few peaks, no
// runnable system) can hand back the stats of the solutions still listed;
// clearing them lost those stats from the report and the saved project.
const previousProvenance = { lastDurationStr, lastIndexingStats, lastRunTotals, lastGpuRunSettings, lastRunParameters,
    lastTruncatedSystems, lastSystemSearchStats, gpuDiagnostics, cpuDiagnostics };
const restoreProvenance = () => {
    pendingProvenanceRestore = null;
    if (mySessionToken !== indexingRunToken) return;
    ({ lastDurationStr, lastIndexingStats, lastRunTotals, lastGpuRunSettings, lastRunParameters,
       lastTruncatedSystems, lastSystemSearchStats, gpuDiagnostics, cpuDiagnostics } = previousProvenance);
};
// Until the search really starts, a Stop has nothing to finalize: it hands the
// previous run's statistics back instead (abortActiveIndexing). Finalizing
// there wrote "Trials: 0, Time: 0.0s" over the provenance of the solutions
// still listed, and the report and the saved project then carried that.
pendingProvenanceRestore = () => {
    ({ lastDurationStr, lastIndexingStats, lastRunTotals, lastGpuRunSettings, lastRunParameters,
       lastTruncatedSystems, lastSystemSearchStats, gpuDiagnostics, cpuDiagnostics } = previousProvenance);
};
runSolutionCount = 0;
// Clear provenance before the first await: device initialization itself can
// be interrupted, and must never reuse the previous run's report totals.
lastDurationStr = '';
lastIndexingStats = '';
lastRunTotals = null;
lastGpuRunSettings = null;
lastRunParameters = null;
lastTruncatedSystems = [];
lastSystemSearchStats = [];
cumulativeTrials = 0;
gpuTotalTrials = 0;
taskProgress = [];
taskTotals = [];
gpuDiagnostics = [];
cpuDiagnostics = [];
let fitContext = null;
const isCurrentRun = () => mySessionToken === indexingRunToken && !runStopSignal.stop;
const failRun = message => recordIndexingFailure(message, mySessionToken);
// The page-lifetime pool, pointed at this run's sinks (see init/release).
const runPool = refinementPool;
runPool.setHandlers(
    sol => { if (isCurrentRun()) handleNewSolution(sol, mySessionToken, fitContext); }, failRun);
indexingStartTime = performance.now();
indexingSearchStarted = false;   // not a History run until the search begins (js/core/state.js)
setUIState(true); // Lock startup before the first await.
try {
let webgpuEngine = null;

// Every system can run on the GPU now. Try the engine whenever WebGPU is
// believed usable; if it is not, fall back to the CPU worker for the systems
// that have a CPU search (cubic, tetragonal, hexagonal) instead of stopping.
if (webGPUSupportsCompute) {
    try {
        // Shared, page-lifetime engine -- not a new GPUDevice per run.
        webgpuEngine = await getWebGPUEngine();
        if (!isCurrentRun()) return;
    } catch (err) {
        if (!isCurrentRun()) return;
        console.warn("WebGPU initialization failed:", err.message);
        showStatus("WebGPU failed unexpectedly. GPU-only systems are disabled; " +
                   "cubic, tetragonal and hexagonal run on the CPU.", "error", 8000);
        releaseWebGPUEngine();
        webgpuEngine = null;
        disableGpuOnlySystems();
    }
}

const tthMinVal = parseFloat(ui.tthMinSlider.value);
const tthMaxVal = parseFloat(ui.tthMaxSlider.value);
// Exclude Ka2-suspect peaks from indexing entirely. They are likely Ka2
// ghosts of stronger Ka1 lines, so feeding them to the cell search would
// either waste time (they don't satisfy the cell) or actively bias the
// fit. The user can right-click a yellow row to mark it real and override
// the exclusion if they suspect mis-tagging.
const filteredPeaks = pickedPeaks.filter(
    p => p.tth >= tthMinVal && p.tth <= tthMaxVal && !p.ka2Suspect
);

if (filteredPeaks.length < BRUTUS_LIMITS.search.minPeaks) {
    showStatus(`Please find at least ${BRUTUS_LIMITS.search.minPeaks} peaks in the selected range.`, 'error');
    restoreProvenance();
    return;
}

const webgpuSystems = [];
const workerSystems = [];
const skippedSystems = [];
for (const system of systemsToSearch) {
    if (webgpuEngine && webGPUSupportsCompute) {
        webgpuSystems.push(system);
    } else if (SEARCH_SYSTEMS[system] && SEARCH_SYSTEMS[system].cpuFallback) {
        workerSystems.push(system);
    } else {
        skippedSystems.push(system);
    }
}
if (skippedSystems.length) {
    console.warn(`Skipping ${skippedSystems.join(', ')} - GPU unavailable and no CPU search for them.`);
    showStatus(`Skipping ${skippedSystems.map(s => SEARCH_SYSTEMS[s].label).join(', ')} (GPU required)`, "error", 4000);
}

if (workerSystems.length === 0 && webgpuSystems.length === 0) {
    showStatus("No tasks to run. Check selections and GPU support.", "info");
    restoreProvenance();
    return;
}

// modif le 16 janvier 2025, garder les mailles trouvées avant
ui.tabButtons.forEach(btn => btn.classList.remove('active'));
ui.tabPanels.forEach(panel => panel.classList.remove('active'));
document.querySelector('.tab-btn[data-tab="solutions"]').classList.add('active');
document.getElementById('solutions-tab-content').classList.add('active');

selectedSolution = null;
currentHklList = [];
activeWorkers = [];
updateSolutionsTable();
updateAllMarkers();
showStatus(`Indexing started...`, 'info');
// The search starts here: from now on a Stop finalizes what was found.
pendingProvenanceRestore = null;
indexingSearchStarted = true;

indexingStartTime = performance.now();
lastSystemSearchStats = systemsToSearch.map(s => ({
    system: s, label: SEARCH_SYSTEMS[s].label,
    mode: webgpuSystems.includes(s) ? 'GPU' : (workerSystems.includes(s) ? 'CPU' : null),
    taskIndex: -1, nHkl: null, nPeaks: null, total: null, done: 0,
    candidates: null, timeMs: null, truncated: null,
    note: skippedSystems.includes(s) ? 'skipped (GPU required)' : '',
}));
const systemStat = (s) => lastSystemSearchStats.find(e => e.system === s) || {};
// One snapshot of the GPU settings for the whole run: every system is planned
// from it (runGpuSystem), and the final status line reports it. The boxes are
// locked while the run lasts as well (setUIState).
const runGpuSettings = readGpuSearchSettings();
lastGpuRunSettings = webgpuSystems.length
    ? { ...runGpuSettings, fom: getFomThreshold(), candidates: getCandidateCells() }
    : null;

const baseParams = {
    peaks: filteredPeaks,
    wavelength: getWavelength(),
    tth_error: getTthError(),
    max_volume: getMaxVolume(),
    impurity_peaks: getImpurityPeaks(),
    refineZero: !!ui.refineZeroCheckbox.checked,
    fom_threshold: getFomThreshold(),
    max_solutions: getCandidateCells(),
    // The same definitions drive CPU refinement and shader uniforms.
    min_axis: BRUTUS_LIMITS.physical.minAxis,
    max_axis: BRUTUS_LIMITS.physical.maxAxis,
    min_volume: BRUTUS_LIMITS.physical.minVolume
};

{
    const preset = ui.wavelengthPreset.options[ui.wavelengthPreset.selectedIndex];
    runLog(`Pattern ${loadedFileName}: ${filteredPeaks.length} peaks used between ${ui.tthMinSlider.value} and ${ui.tthMaxSlider.value}° 2θ ` +
           `(${pickedPeaks.length} picked${pickedPeaks.some(p => p.ka2Suspect) ? ', Kα2 suspects left out' : ''}).`);
    runLog(`Radiation: ${preset ? preset.text : ''}, λ = ${baseParams.wavelength.toFixed(5)} Å; Kα2 ${ui.stripKa2Checkbox.checked ? 'stripped' : 'not stripped'}.`);
    runLog(`Tolerances: 2θ error ${baseParams.tth_error}°, maximum volume ${baseParams.max_volume} Å³, ` +
           `${baseParams.impurity_peaks} impurity peak(s) allowed, zero error ${baseParams.refineZero ? 'refined' : 'fixed'}.`);
    runLog(`Systems, highest symmetry first: ${systemsToSearch.map(s => `${SEARCH_SYSTEMS[s].label} (${webgpuSystems.includes(s) ? 'GPU' : workerSystems.includes(s) ? 'CPU' : 'not run'})`).join(', ')}.`);
    if (lastGpuRunSettings) runLog(`GPU search: HKL basis ${lastGpuRunSettings.perUnknown}% per unknown, depth ${lastGpuRunSettings.depth}, ` +
           `FoM tolerance ${lastGpuRunSettings.fom}, up to ${fmtCount(lastGpuRunSettings.candidates)} candidate cells per system.`);
    const ka2Preset = typeof getActiveKa2Preset === 'function' ? getActiveKa2Preset() : null;
    const shown = (el) => (el && typeof el.textContent === 'string') ? el.textContent : '';
    lastRunParameters = {
        started: new Date().toISOString(),
        file: loadedFileName || '',
        radiation: preset ? preset.text : '',
        wavelength: baseParams.wavelength,
        maxVolume: baseParams.max_volume,
        tthError: baseParams.tth_error,
        impurityPeaks: baseParams.impurity_peaks,
        refineZero: baseParams.refineZero,
        ka2Stripped: ka2Preset ? !!ui.stripKa2Checkbox.checked : null,   // null: no K-alpha2 to strip
        minPeak: shown(ui.peakThresholdValue),
        prominence: shown(ui.peakProminenceValue),
        tthMin: tthMinVal,
        tthMax: tthMaxVal,
        peaksUsed: filteredPeaks.length,
        peaksPicked: pickedPeaks.length,
        // Positions and Ka2 flags of the list searched (js/peaks/peak-table.js):
        // the report tells a moved or replaced peak from an unchanged list,
        // which the count alone cannot.
        peakList: typeof peakListFingerprint === 'function' ? peakListFingerprint() : null
    };
}
// Stable data provenance: repeated searches on identical inputs can share
// results, but changed peaks/wavelength/tolerance cannot suppress each other.
fitContext = JSON.stringify({ peaks: baseParams.peaks, wavelength: baseParams.wavelength,
    tth_error: baseParams.tth_error, impurity_peaks: baseParams.impurity_peaks });

let currentWorkerTaskIndex = 0;
const totalTasks = workerSystems.length + webgpuSystems.length;
taskProgress = new Array(totalTasks).fill(0);
taskTotals = new Array(totalTasks).fill(0);

// Progress is measured in WORK, not in systems. Each task used to get an
// equal share, so with five systems the bar sat at 60% for the whole of the
// monoclinic search, which is nine tenths of the trials. GPU tasks are
// weighted by their planned trials (the numbers the parameter panel shows);
// a run with CPU tasks, whose totals are not known in advance, keeps equal
// shares.
// Declared here, ABOVE planTaskWeights, which reads qObsArray: declared after
// it (where the GPU block fills them in), any progress update that ran first
// would have hit the temporal dead zone and thrown a ReferenceError.
let qTolerancesArray, qObsArray;
let taskWeights = null;
const planTaskWeights = () => {
    if (taskWeights) return taskWeights;
    const equal = new Array(totalTasks).fill(1);
    if (workerSystems.length || !qObsArray) return (taskWeights = equal);
    try {
        const w = webgpuSystems.map(s => Math.max(1, planGpuSearch(s, qObsArray.length, runGpuSettings).trials || 1));
        taskWeights = w.every(Number.isFinite) ? w : equal;
    } catch (_) { taskWeights = equal; }
    return taskWeights;
};
const overallPercent = () => {
    const w = planTaskWeights();
    let sum = 0, total = 0;
    for (let i = 0; i < totalTasks; i++) { sum += (w[i] || 1) * Math.min(100, taskProgress[i] || 0); total += (w[i] || 1); }
    return total > 0 ? sum / total : 0;
};
const updateProgressBar = () => {
    if (!isCurrentRun() || totalTasks === 0) return;
    const pct = Math.min(100, overallPercent());
    ui.progressBar.style.width = `${pct}%`;
    if (ui.progressBarContainer) ui.progressBarContainer.setAttribute('aria-valuenow', pct.toFixed(0));
};
// "about 3 min left", from the pace so far. Shown once there is enough of the
// run behind us for the figure to mean something.
const timeLeftText = (pct) => {
    const elapsed = performance.now() - indexingStartTime;
    if (!(pct >= 3) || !(pct < 99.5) || elapsed < 4000) return '';
    return ` · about ${fmtDuration(elapsed * (100 - pct) / pct)} left`;
};

if (statusTextElement) statusTextElement.textContent = '[0%] Starting...';

const getGpuProgressCallback = (systemName, absoluteTaskIndex) => {
    const cb = (chunkProgress, numFound) => {
        if (!isCurrentRun()) return;
        taskProgress[absoluteTaskIndex] = chunkProgress * 100;
        updateProgressBar();
        const totalPercentage = Math.min(100, overallPercent());
        const total = taskTotals[absoluteTaskIndex];
        const message = `[${totalPercentage.toFixed(0)}%] ${systemName} (${absoluteTaskIndex + 1} of ${totalTasks}): ` +
            `${(chunkProgress * 100).toFixed(0)}%${total ? ` of ${fmtCount(total)} trials` : ''} · ` +
            `${Number(numFound).toLocaleString('en-US')} candidates${timeLeftText(totalPercentage)}`;
        throttledSetStatusText(message);
    };
    // The engine calls this once, before the chunk loop, with the dispatch
    // geometry it actually resolved. checkGpuLimits() estimates the same
    // numbers ahead of time, but this is the ground truth.
    cb.reportPlan = (plan) => {
        console.log(`[perf] GPU plan (${plan.system}): ${plan.totalChunks.toLocaleString('en-US')} dispatches, ` +
                    `${plan.hklsPerChunk} hkl/chunk, ${plan.numPeakCombos} peak combos`);
        if (plan.totalChunks > CHUNK_COUNT_WARN_LIMIT) {
            showStatus(
                `${systemName}: ~${plan.totalChunks.toLocaleString('en-US')} GPU dispatches queued — this run will be slow. ` +
                `Press Stop and lower "Depth" to speed it up.`, 'error', 10000);
        }
    };
    return cb;
};

const taskPromises = [];

// GPU (qTolerancesArray and qObsArray are declared above planTaskWeights)
if (webgpuSystems.length > 0) {
    // Ka1 lines (p.lambda) enter at their 2-theta for this wavelength -- see
    // peaksAtWavelength in js/crystallography/fit.js.
    const { q_obs, original_indices, tth_obs_rad, peaks_sorted_by_q, tth_max_deg } = getSortedPeaks(filteredPeaks, baseParams.wavelength);
    // 32, not 20: the WGSL solvers cap the FoM loop at MAX_FOM_PEAKS and
    // index q_tolerances[i] for i < min(finalFomCount, MAX_FOM_PEAKS). With
    // MAX_FOM_PEAKS unified to 32 across all the shaders, a 20-length
    // buffer was read out of bounds whenever finalFomCount (= max(10,
    // peaks combined)) exceeded 20. Sizing to 32 covers every system; the
    // shader's own min() still caps the actual number of peaks read.
    const n_peaks_for_fom = Math.min(q_obs.length, 32);
    qTolerancesArray = new Float32Array(n_peaks_for_fom);
    for (let i = 0; i < n_peaks_for_fom; i++) {
        qTolerancesArray[i] = get_q_tolerance(
            peaks_sorted_by_q[i].original_index,
            tth_obs_rad,
            baseParams.wavelength,
            baseParams.tth_error
        ) + 1e-9;
    }
    qObsArray = new Float32Array(q_obs);

    // Initialize (or re-initialize) the refinement worker pool with the constants
    // that apply to this whole run. Each worker keeps its own foundSolutionMap;
    // cross-worker duplicates are resolved by applyFinalSieve at the end of the run.
    const N_FOR_M20 = Math.min(BRUTUS_LIMITS.search.meritPeaks, filteredPeaks.length);
    const d_min = baseParams.wavelength / (2 * Math.sin(tth_max_deg * Math.PI / 360));
    const q_max = 1 / (d_min * d_min);
    runPool.init({
        baseParams,
        q_obs,
        original_indices,
        tth_obs_rad,
        peaks_sorted_by_q,
        N_FOR_M20,
        min_m20: BRUTUS_LIMITS.search.minM20,
        q_max,
        d_min,
    });
    // No reset() after it: each worker's 'init' handler rebuilds its ledger.
}

// CPU (fallback only: cubic / tetragonal / hexagonal without WebGPU)
if (workerSystems.length > 0) {
    const workerTask = new Promise((resolve) => {
        resolveWorkerTask = resolve;
        if (!workerURL) {
            showStatus("Error: Indexing engine is not available.", "error");
            resolve();
            return;
        }
        let workersRemaining = workerSystems.length;
        workerSystems.forEach((system) => {
            const absoluteTaskIndex = currentWorkerTaskIndex;
            currentWorkerTaskIndex++;

            taskTotals[absoluteTaskIndex] = 0;
            const stat = systemStat(system);
            stat.taskIndex = absoluteTaskIndex;

            const worker = new Worker(workerURL);
            activeWorkers.push(worker);
            const workerT0 = performance.now();
            runLog(`${SEARCH_SYSTEMS[system].label}: CPU search started.`);

            // Both 'done' and onerror used to decrement workersRemaining and
            // test it against 0 independently. terminate() makes the race
            // unlikely but not impossible, and if the count ever skips past 0
            // the CPU-worker promise never resolves -- startIndexing() then
            // waits forever at its Promise.all and the run hangs with the UI
            // stuck mid-progress. One settle path, guarded, instead.
            let workerSettled = false;
            const settleWorker = () => {
                if (workerSettled) return;
                workerSettled = true;
                try { worker.terminate(); } catch (_) {}
                activeWorkers = activeWorkers.filter(w => w !== worker);
                workersRemaining--;
                if (workersRemaining === 0) {
                    resolveWorkerTask = null;
                    resolve();
                }
            };

            worker.onmessage = (e) => {
                if (!isCurrentRun()) return;
                const { type, payload } = e.data;
                if (type === 'trials_completed_batch') {
                    cumulativeTrials += payload;
                    stat.done += payload;
                    const elapsedTimeSeconds = (performance.now() - indexingStartTime) / 1000;
                    const trialsPerSecond = (elapsedTimeSeconds > 0.1) ? cumulativeTrials / elapsedTimeSeconds : 0;
                    const totalPercentage = taskProgress.reduce((a, b) => a + b, 0) / totalTasks;
                    const message = `[${totalPercentage.toFixed(0)}%] Trials: ${cumulativeTrials.toLocaleString('en-US')} (${trialsPerSecond.toLocaleString('en-US', { maximumFractionDigits: 0 })}/s)`;
                    throttledSetStatusText(message);

                } else if (type === 'solution') {
                 handleNewSolution(payload, mySessionToken, fitContext); //new helper, 20 nov
                } else if (type === 'postProcessSummary') {
                    if (payload && (payload.fatal || payload.solutionErrors || payload.swapErrors))
                        failRun(`Post-processing for ${system} was incomplete.`);
                } else if (type === 'searchDiagnostics') {
                    cpuDiagnostics.push(payload);
                } else if (type === 'progress') {

                    taskProgress[absoluteTaskIndex] = payload;
                    updateProgressBar();
                } else if (type === 'done') {
                    // isCurrentRun() above already dropped every message after a Stop.
                    taskProgress[absoluteTaskIndex] = 100;
                    updateProgressBar();

                    stat.timeMs = performance.now() - workerT0;
                    runLog(`${SEARCH_SYSTEMS[system].label}: CPU search finished after ${fmtDuration(stat.timeMs)}; ${fmtCount(stat.done)} trials.`);
                    console.log(`[perf] CPU worker '${system}': ${(performance.now() - workerT0).toFixed(0)} ms`);
                    settleWorker();
                }
            };

            worker.onerror = (err) => {
        if (!isCurrentRun()) return;
        failRun(`CPU search for ${system} failed.`);
        console.error(`Worker error in indexing task ${absoluteTaskIndex}:`, err);
        taskProgress[absoluteTaskIndex] = 100; // Allow queue to continue
        showStatus(`Warning: An indexing task encountered an error and was skipped. Check console for details.`, 'error');
        updateProgressBar();


                console.error(`Worker for ${system} crashed:`, err.message);
                settleWorker();
            };
            // A message that cannot be deserialized never reaches onmessage. If
            // it was the 'done', nothing else would settle this worker: there is
            // no watchdog on CPU searches, so the run would wait until Stop.
            worker.onmessageerror = () => {
                if (!isCurrentRun()) return;
                failRun(`CPU search for ${system} failed.`);
                console.error(`Worker for ${system} sent a message that could not be read.`);
                taskProgress[absoluteTaskIndex] = 100;
                updateProgressBar();
                settleWorker();
            };
            worker.postMessage({ ...baseParams, systemToSearch: system, allowedSystems });
        });
    });
    taskPromises.push(workerTask);
}


// Per-system GPU configuration: which kernel runs the search. Everything
// else about a system (K, permutations, labels, basis options) lives in
// SEARCH_SYSTEMS (js/gpu/gpu-setup.js), shared with the pre-flight checks.
//
// The three high-symmetry systems share shaders/highsym_solver.wgsl through
// three entry points; ortho, mono and tri keep their own solvers.
const HIGHSYM_SHADER = 'shaders/highsym_solver.wgsl' + APP_VERSION_QS;
const GPU_SYSTEM_CONFIG = {
    cubic:        { shader: HIGHSYM_SHADER, entryPoint: 'main_cubic',        engineMethod: 'runCubicSolver' },
    hexagonal:    { shader: HIGHSYM_SHADER, entryPoint: 'main_hexagonal',    engineMethod: 'runHexagonalSolver' },
    tetragonal:   { shader: HIGHSYM_SHADER, entryPoint: 'main_tetragonal',   engineMethod: 'runTetragonalSolver' },
    orthorhombic: { shader: 'shaders/ortho_solver.wgsl' + APP_VERSION_QS,      entryPoint: 'main_3p', engineMethod: 'runOrthoSolver' },
    monoclinic:   { shader: 'shaders/monoclinic_solver.wgsl' + APP_VERSION_QS, entryPoint: 'main_4p', engineMethod: 'runMonoclinicSolver' },
    triclinic:    { shader: 'shaders/triclinic_solver.wgsl' + APP_VERSION_QS,  entryPoint: 'main',    engineMethod: 'runTriclinicSolver' },
};

// Build the peak-combo flat Uint32Array using the already-present createCombinationGenerator.
// Previously these were hand-written nested for-loops (3, 4, and 6 levels deep).
const buildPeakCombos = (max_p, K) => {
    const numCombos = combinations(max_p, K);
    const peakCombos = new Uint32Array(numCombos * K);
    let offset = 0;
    for (const combo of createCombinationGenerator(max_p, K)) {
        peakCombos.set(combo, offset);
        offset += K;
    }
    return peakCombos;
};

// One GPU search. Run strictly one system at a time (see the loop below): the
// engine holds a single current pipeline, and loadShader/createPipeline for
// the next system would otherwise replace it under a search still running --
// which the old Promise.all launch of all three GPU tasks did.
const runGpuSystem = async (system, absoluteTaskIndex) => {
    const sys = SEARCH_SYSTEMS[system];
    const cfg = GPU_SYSTEM_CONFIG[system];
    if (!sys || !cfg) return;
    const K_VALUE = sys.K;

    // Basis size and peak count come from the two global settings (HKL
    // basis % per unknown, Depth); planGpuSearch is the same function the
    // parameter panel and the pre-flight check use, so what was shown is
    // what runs. The basis is already capped at hklBasisMax (supply and
    // u32 combinadic limit), so no run-time clamp is needed.
    const plan = planGpuSearch(system, qObsArray.length, runGpuSettings);
    const minPeaks = Math.max(K_VALUE, MIN_PEAKS_FOR_SYSTEM[system] || K_VALUE);
    const stat = systemStat(system);
    if (filteredPeaks.length < minPeaks || plan.nPeaks < K_VALUE) {
        stat.note = `skipped (needs ${minPeaks} peaks)`;
        runLog(`${sys.label}: skipped, ${filteredPeaks.length} peaks available and ${minPeaks} needed.`);
        showStatus(`${sys.label} search requires at least ${minPeaks} peaks. Skipping.`, "error");
        taskProgress[absoluteTaskIndex] = 100;
        updateProgressBar();
        return;
    }

    const tGpuStart = performance.now();
    let cellsDispatchedToRefine = 0;
    try {
        showStatus(`GPU search: ${sys.label.toLowerCase()}...`, 'info');
        const engine = webgpuEngine;
        await engine.loadShader(cfg.shader);
        if (!isCurrentRun()) return;
        // By url as well as entry point, and the pair is handed to the engine
        // below (shaderUrl / entryPoint in baseParams): the engine's "current
        // shader" and "current pipeline" are shared with a stopped run that may
        // still be finishing its own loadShader or createPipeline.
        await engine.createPipeline(cfg.entryPoint, cfg.shader);
        if (!isCurrentRun()) return;

        // 1. HKL basis (+ the full FoM list for the high-symmetry systems)
        const { nSearch, hklBasisArray, hklPacking } =
            buildHklBasis(system, plan.nHkl, sys.splitSpecialHkls, sys.fomFullList);

        // 2. Peak combinations, over the lowest-angle plan.nPeaks peaks
        // (peakFactor x (K + Depth): 3x for the systems with 1-2 unknowns)
        const max_p = plan.nPeaks;
        const peakCombos = buildPeakCombos(max_p, K_VALUE);
        if (peakCombos.length === 0) throw new Error(`Not enough peaks to generate ${K_VALUE}-peak combinations.`);

        // 3. Stats
        const totalHklCombos = combinations(nSearch, K_VALUE);
        const taskTotalTrials = totalHklCombos * combinations(max_p, K_VALUE) * sys.permutations;
        gpuTotalTrials += taskTotalTrials;
        taskTotals[absoluteTaskIndex] = taskTotalTrials;
        Object.assign(stat, { taskIndex: absoluteTaskIndex, nHkl: nSearch, nPeaks: max_p, total: taskTotalTrials });
        console.log(`[perf] GPU task '${sys.label}': ${nSearch} hkl (${plan.percent.toFixed(1)}% of ${plan.max}), ` +
                    `${max_p} peaks, ${taskTotalTrials.toLocaleString('en-US')} trials`);
        runLog(`${sys.label}: GPU search started. ${nSearch} hkl (${plan.percent.toFixed(1)}% of ${plan.max}), lowest ${max_p} peaks, ${fmtCount(taskTotalTrials)} trials planned.`);

        // 4. Execution
        const progressCallback = getGpuProgressCallback(sys.shortLabel, absoluteTaskIndex);
        let dispatchMs = 0;
        const handleIntermediateResults = (newCells) => {
            if (!isCurrentRun()) return;
            cellsDispatchedToRefine += newCells.length;
            // Kept on the row as it grows: a Stop abandons this call before its
            // own bookkeeping runs, and the stopped system used to show "-".
            stat.candidates = cellsDispatchedToRefine;
            const t0 = performance.now();
            // Send the whole GPU-chunk's worth of cells as a single batched
            // call to the pool. The pool splits across workers round-robin,
            // sending at most N messages per batch (N = pool size) regardless
            // of how many cells are in the chunk.
            runPool.refineBatch(newCells);
            dispatchMs += performance.now() - t0;
        };

        const engineFn = engine[cfg.engineMethod];
        if (typeof engineFn !== 'function') {
            throw new Error(`Engine missing method ${cfg.engineMethod}`);
        }
        const tEngineStart = performance.now();
        stat.startedAt = tEngineStart;
        const engineResult = await engineFn.call(
            engine,
            qObsArray,
            hklBasisArray,
            peakCombos,
            null,
            qTolerancesArray,
            progressCallback,   // pass directly: an arrow wrapper would drop .reportPlan
            runStopSignal,
            // hklPacking, n_hkl_search and gpu_peaks_count ride in baseParams
            // rather than as more positional arguments -- this list is long
            // enough that inserting one shifts everything after it. Spread
            // rather than stored on baseParams, so the values report what was
            // ACTUALLY built for this system. gpu_peaks_count sets how many
            // peaks the GPU FoM scores (max(10, it)): K + Depth, NOT the 3x
            // combination count of the high-symmetry systems, so that their
            // extra seed peaks do not also make the FoM stricter.
            // (One line: tests/check_pipeline.mjs counts the arguments by line.)
            { ...baseParams, hklPacking, n_hkl_search: nSearch, gpu_peaks_count: plan.fomPeaks, shaderUrl: cfg.shader, entryPoint: cfg.entryPoint },
            handleIntermediateResults
        );
        if (!isCurrentRun()) return;
        const engineMs = performance.now() - tEngineStart;
        console.log(`[perf]   engineFn('${sys.label}') wall time: ${engineMs.toFixed(0)} ms  |  ` +
                    `dispatch: ${dispatchMs.toFixed(0)} ms  |  cells: ${cellsDispatchedToRefine}`);
        // taskProgress drives BOTH the progress bar and the "Trials: done /
        // total" line in finalizeIndexing. A run cut short by a full
        // candidate buffer must therefore record the fraction it actually
        // searched -- setting 100 here made a truncated search report every
        // trial as done. searchedFraction comes from the shaders' first
        // incomplete HKL-combination index: an exact lower bound.
        if (engineResult?.stoppedEarly && !runStopSignal.stop) {
            const fraction = Number.isFinite(engineResult.searchedFraction) ? engineResult.searchedFraction : 0;
            taskProgress[absoluteTaskIndex] = fraction * 100;
            lastTruncatedSystems.push({ label: sys.label, fraction });
            stat.truncated = fraction;
            console.warn(`[perf]   ${sys.label}: candidate buffer full (${baseParams.max_solutions}) after ` +
                         `${fmtSearchedPercent(fraction)} of the search -- the rest was not visited.`);
            showStatus(`${sys.label}: candidate limit reached after ${fmtSearchedPercent(fraction)} of the search. ` +
                       `Lower FoM Tolerance or raise Candidates.`, 'error', 8000);
        } else {
            taskProgress[absoluteTaskIndex] = 100;
        }
        updateProgressBar();
        if (engineResult?.diagnostics) {
            gpuDiagnostics.push(engineResult.diagnostics);
            console.log('[perf]   ' + describeGpuDiagnostics(engineResult.diagnostics));
        }
    } catch (err) {
        if (!isCurrentRun()) return;
        stat.note = 'failed';
        failRun(`${sys.label} GPU search failed: ${err.message}`);
        console.error(`WebGPU Error (${sys.label}):`, err);
        showStatus(`${sys.shortLabel} GPU Error: ${err.message}`, 'error');
    } finally {
        if (mySessionToken === indexingRunToken) {
            const tGpuEnd = performance.now();
            stat.candidates = cellsDispatchedToRefine;
            stat.timeMs = tGpuEnd - tGpuStart;
            {
                const searched = taskTotals[absoluteTaskIndex] ? taskTotals[absoluteTaskIndex] * ((taskProgress[absoluteTaskIndex] || 0) / 100) : 0;
                runLog(`${sys.label}: ${stat.note === 'failed' ? 'FAILED' : runStopSignal.stop ? 'stopped' : 'finished'} after ${fmtDuration(stat.timeMs)}. ` +
                       `${fmtCount(searched)} of ${fmtCount(taskTotals[absoluteTaskIndex] || 0)} trials searched` +
                       `${stat.truncated !== null && stat.truncated !== undefined ? ` (candidate buffer full at ${fmtSearchedPercent(stat.truncated)})` : ''}; ` +
                       `${fmtCount(cellsDispatchedToRefine)} candidate cells sent to refinement.`);
            }
            console.log(`[perf] GPU task '${sys.label}': ${(tGpuEnd - tGpuStart).toFixed(0)} ms (${cellsDispatchedToRefine} candidate cells sent to refinement)`);
            updateProgressBar();
        }
    }
};

// GPU systems run SEQUENTIALLY in SEARCH_ORDER (highest symmetry first).
// Refinement of one system's candidates on the CPU pool overlaps the GPU
// search of the next; the pool is drained once, after the last system.
if (webgpuSystems.length > 0) {
    const gpuSequence = (async () => {
        const poolMark = runPool.mark();
        for (let t = 0; t < webgpuSystems.length; t++) {
            if (!isCurrentRun()) return;
            await runGpuSystem(webgpuSystems[t], currentWorkerTaskIndex + t);
        }
        if (!isCurrentRun()) return;
        // Wait for the refinement pool to finish processing the backlog of
        // cells dispatched during the GPU runs. If the GPU produced cells
        // faster than the workers could refine them, drainMs > 0.
        if (statusTextElement) statusTextElement.textContent = 'Refining candidate cells...';
        // The search itself is over (a truncated system leaves the bar short).
        if (ui.progressBar) ui.progressBar.style.width = '100%';
        const tDrainStart = performance.now();
        await runPool.drain(BRUTUS_LIMITS.workers.stallMs, poolMark);
        if (!isCurrentRun()) return;
        console.log(`[perf] pool-drain after the last GPU system: ${(performance.now() - tDrainStart).toFixed(0)} ms  |  workers: ${REFINE_POOL_SIZE}`);
    })();
    taskPromises.push(gpuSequence);
}

// final
await Promise.all(taskPromises);
if (!isCurrentRun()) return;

// --- Send GPU solutions through the post-processing worker ---
if (webgpuSystems.length > 0 && solutions.length > 0 && !runStopSignal.stop) {
    if (statusTextElement) statusTextElement.textContent = 'Post-processing GPU cells...';
    const bestOfSolutionsBefore = solutions.reduce((m, s) => (s && isFinite(s.m20) && s.m20 > m) ? s.m20 : m, 0);

    // De-duplicate BEFORE post-processing, not only after it. The candidate
    // list arriving here is overwhelmingly redundant -- a real PbSO4 run
    // produced 49 solutions that the sieve collapsed to 2, i.e. ~24 copies
    // of each distinct lattice -- and relabelling all 49 does the same work
    // two dozen times over to reach the same two answers. Measured on that
    // run: 2291 ms over 40 parents versus 132 ms over the sieved set, same
    // final cell. `solutions` itself is left intact; this only decides which
    // cells are worth handing to the search.
    // quiet, unmarked: this call only chooses parents. Nothing leaves the list,
    // so it must not announce "Sieve discarded N" or rewrite the ≡ marks.
    const postParents = applyFinalSieve(solutions.filter(s => s._fitContext === fitContext &&
        hasRefinedZero(s) === baseParams.refineZero), { quiet: true, mark: false });

    // Spend the saving on a deeper search instead of pocketing it. With a
    // handful of genuinely distinct parents the per-parent budget can be
    // several times the default and still cost a fraction of the old pass.
    const nP = postParents.length;
    const swapCfg = BRUTUS_LIMITS.postProcessBudgets.find(budget => nP <= budget.maxParents)?.config || {};
    console.log(`[post-process] ${solutions.length} solutions -> ${nP} distinct parents ` +
                `(budget: ${swapCfg.MAX_FITS || 'default'} fits/round)`);
    if (nP > 0) await new Promise(resolve => {
        const worker = new Worker(workerURL);
        // Register with activeWorkers, like every other worker. Without this
        // abortActiveIndexing() cannot reach it, so pressing Stop during
        // post-processing left it running to completion -- holding a core and
        // its own copy of the crystallography scripts -- and, worse, still posting
        // 'solution' messages. abortActiveIndexing() has already bumped
        // indexingRunToken by then, so handleNewSolution() stamped those late
        // cells with the NEXT run's token: results from an aborted run filed
        // as belonging to the following one.
        activeWorkers.push(worker);
        let ppSettled = false;
        const settlePostProcess = () => {
            if (ppSettled) return;
            ppSettled = true;
            try { worker.terminate(); } catch (_) {}
            activeWorkers = activeWorkers.filter(w => w !== worker);
            resolvePostProcessTask = null;
            resolve();
        };
        resolvePostProcessTask = settlePostProcess;
        worker.onmessage = (e) => {
            if (!isCurrentRun()) return;
            if (e.data.type === 'solution') handleNewSolution(e.data.payload, mySessionToken, fitContext);
            else if (e.data.type === 'postProcessSummary') {
                const st = e.data.payload || {};
                if (st.solutionErrors || st.swapErrors) failRun('Some post-processing candidates failed.');
                if (st.fatal) { failRun('Post-processing failed.'); console.error('[post-process] ABORTED:', st.fatal, st.stack); }
                else console.log(`[post-process] ${st.parents} parents | swap search ran on ` +
                    `${st.swapRan}/${st.swapEligible} | ${st.swapPosted} swap solutions posted | ` +
                    `${st.solutionErrors} solution errors, ${st.swapErrors} swap errors | ` +
                    `best M20 ${(+st.bestBefore).toFixed(2)} -> ${(+st.bestAfter).toFixed(2)}`);
            }
            else if (e.data.type === 'done') { settlePostProcess(); }
        };
        // Never swallow this. A throw inside the post-process worker used to
        // resolve the promise in complete silence, so a run that lost every
        // transformed and swapped solution looked exactly like a run that
        // simply found nothing better.
        worker.onerror = (err) => {
            if (!isCurrentRun()) return;
            failRun('Post-processing failed.');
            console.error('[post-process] worker crashed:',
                          err && err.message, err && err.filename, err && err.lineno);
            showStatus('Post-processing failed: ' + ((err && err.message) || 'worker error') +
                       ' - results are pre-post-processing only.', 'error', 10000);
            settlePostProcess();
        };
        // An unreadable message (possibly the 'done') would otherwise leave
        // this promise pending until Stop.
        worker.onmessageerror = () => {
            if (!isCurrentRun()) return;
            failRun('Post-processing failed.');
            console.error('[post-process] worker sent a message that could not be read.');
            settlePostProcess();
        };
        worker.postMessage({
            ...baseParams,
            systemToSearch: 'post_process',
            gpuSolutions: postParents,
            allowedSystems,
            swapCfg
        });
    });
    if (!isCurrentRun()) return;
    console.log(`[post-process] main thread: best M20 ${bestOfSolutionsBefore.toFixed(2)} -> ` +
                `${solutions.reduce((m, s) => (s && isFinite(s.m20) && s.m20 > m) ? s.m20 : m, 0).toFixed(2)}`);
}
// ------------------------------------------------------------------

await new Promise(resolve => setTimeout(resolve, 250));
if (isCurrentRun()) finalizeIndexing(false, mySessionToken);
} catch (err) {
    if (isCurrentRun()) {
        failRun(err.message || String(err));
        runStopSignal.stop = true;
        activeWorkers.forEach(w => w.terminate());
        activeWorkers = [];
        if (resolveWorkerTask) { resolveWorkerTask(); resolveWorkerTask = null; }
        if (resolvePostProcessTask) { resolvePostProcessTask(); resolvePostProcessTask = null; }
        finalizeIndexing(false, mySessionToken);
    }
} finally {
    if (mySessionToken === indexingRunToken) pendingProvenanceRestore = null;
    // Only the CURRENT run may release the page-lifetime pool. A run that was
    // stopped reaches this block late -- after its GPU chunk or a pending await
    // returns -- and by then Stop has already terminated the pool and the user
    // may have started a new run on it. Releasing it here un-initialised that
    // new run's pool: its in-flight batches were dropped and every later
    // refineBatch() became a no-op, so the new run silently refined nothing.
    if (mySessionToken === indexingRunToken) runPool.release();
    if (mySessionToken === indexingRunToken && isIndexing) setUIState(false);
}
};
// `runToken` identifies which solutions were produced BY this run (see
// handleNewSolution). It is normally the same as sessionToken, but the abort
// path bumps indexingRunToken before finalizing, so it passes the pre-bump
// value explicitly. Solutions carrying any other token came from an earlier
// run, possibly under a different wavelength or peak selection.
const finalizeIndexing = (stoppedByUser = false, sessionToken = null, runToken = undefined) => {
if (runToken === undefined) runToken = sessionToken;
// A manual Stop or a new file load bumps indexingRunToken via
// abortActiveIndexing(), which already re-enabled the UI. If that
// happened after this run started, this is a stale tail from an
// abandoned run — bail out instead of overwriting fresher state
// (or a fresher run's in-progress state) with old results.
if (sessionToken !== null && sessionToken !== indexingRunToken) {
    console.log('[perf] Discarding stale finalizeIndexing() call (superseded by a newer run or a reset).');
    return;
}
const statusTextElement = document.getElementById('status-text');

// 1. Calculate Duration with seconds
const durationMs = performance.now() - indexingStartTime;
console.log(`[perf] === Total indexing time: ${durationMs.toFixed(0)} ms ===`);
const durationSec = (durationMs / 1000).toFixed(1);
const durationStr = durationMs > 60000 
    ? (({ min, sec }) => `${min}m ${sec}s`)(minutesAndSeconds(durationMs))
    : `${durationSec}s`;
lastDurationStr = durationStr; 

// 2. Calculate Real GPU Trials based on actual progress %
let gpuActualTrials = 0;
if (taskTotals && taskProgress) {
    taskTotals.forEach((total, i) => {
        const progress = taskProgress[i] || 0;
        gpuActualTrials += total * (progress / 100.0);
    });
}

// 3. Compile Totals
const totalCpuTrials = cumulativeTrials; 
const totalActualTrials = totalCpuTrials + gpuActualTrials;
const totalMaxTrials = totalCpuTrials + gpuTotalTrials; 

const fmtActual = totalActualTrials.toLocaleString('en-US', {maximumFractionDigits: 0});
const fmtMax = totalMaxTrials.toLocaleString('en-US', {maximumFractionDigits: 0});

// What the run ACTUALLY used (captured when it started), not what the boxes
// say now: the user may have edited them while the search ran.
const gpuSettings = lastGpuRunSettings;

// 4. Construct Report String
let finalStatus = "";
if (gpuSettings) {
    // Format: Trials: Actual / Max
    finalStatus = `Trials: ${fmtActual} / ${fmtMax}    Time: ${durationStr}    ` +
                  `HKL: ${gpuSettings.perUnknown}%/unknown    Depth: ${gpuSettings.depth}    ` +
                  `FoM: ${gpuSettings.fom}    Cand.: ${Math.round(gpuSettings.candidates / 1000)}k`;
} else {
    finalStatus = `CPU Trials: ${fmtActual}    Time: ${durationStr}`;
}

// A full candidate buffer ends a system's search early. The trial count above
// already reflects it; name the systems too, since "done < total" alone does
// not say why.
if (gpuSettings && lastTruncatedSystems.length) {
    finalStatus += ' | TRUNCATED (candidate buffer full): ' +
        lastTruncatedSystems.map(t => `${t.label} at ${fmtSearchedPercent(t.fraction)}`).join(', ');
}
if (indexingFailures.length) finalStatus += ' | INCOMPLETE: ' + indexingFailures.join(' ');

// Per-system rows. GPU rows take `done` from taskTotals x taskProgress, the
// very numbers summed into the line above, so the rows add up to it.
for (const st of lastSystemSearchStats) {
    if (st.mode === 'GPU' && st.taskIndex >= 0 && taskTotals[st.taskIndex]) {
        st.done = taskTotals[st.taskIndex] * ((taskProgress[st.taskIndex] || 0) / 100);
    }
    if (!st.note && st.truncated !== null) st.note = `truncated at ${fmtSearchedPercent(st.truncated)} (buffer full)`;
    if (!st.note && st.mode === 'GPU' && st.total === null) st.note = stoppedByUser ? 'not reached (stopped)' : 'not run';
    if (!st.note && stoppedByUser && st.total !== null && st.done < st.total) st.note = 'stopped';
    if (st.timeMs == null && Number.isFinite(st.startedAt)) st.timeMs = performance.now() - st.startedAt;
    delete st.startedAt;
}
if (lastSystemSearchStats.length) {
    console.log('[indexing] per system:\n' + formatSystemSearchStats(lastSystemSearchStats).join('\n'));
}
lastIndexingStats = finalStatus; 
lastRunTotals = { done: totalActualTrials, total: gpuSettings ? totalMaxTrials : null,
                  time: durationStr, failures: indexingFailures.slice() };
runLog(`Search ${indexingFailures.length ? 'interrupted' : stoppedByUser ? 'stopped' : 'complete'}: ${fmtCount(totalActualTrials)}${gpuSettings ? ' of ' + fmtCount(totalMaxTrials) : ''} trials in ${fmtDuration(durationMs)}; ` +
       `${fmtCount(solutions.length)} candidate cells reached the list before the final sieve.`);


try {
// Update screen status temporarily
if (statusTextElement) statusTextElement.textContent = 'Applying final sieve...';

// Apply Sieve
const _perfSieveEnd = perfStart('applyFinalSieve');
const _nBeforeSieve = solutions.length;
// The run that just finished takes the result cap first (see applyFinalSieve).
const _runContext = (solutions.find(s => s && s._runToken === runToken && s._fitContext != null) || {})._fitContext ?? null;
solutions = applyFinalSieve(solutions, { currentContext: _runContext });
const _sieveReport = (typeof lastSieveReport !== 'undefined' && lastSieveReport) || { capped: 0 };
_perfSieveEnd(`(${_nBeforeSieve} -> ${solutions.length})`);
// A solution opened during the run may have been sieved away. Left selected,
// its ticks stayed on the plot and the Solution menu stayed enabled while
// every action on it silently did nothing (it is no longer in any list).
if (selectedSolution && !solutions.includes(selectedSolution)) applySolutionSelection(null);
{
    const perSystem = {};
    for (const x of solutions) perSystem[x.system] = (perSystem[x.system] || 0) + 1;
    runLog(`Final sieve: ${_nBeforeSieve} cells -> ${solutions.length} distinct solutions (` +
           `${Object.entries(perSystem).map(([k, n]) => `${k} ${n}`).join(', ') || 'none'}).` +
           (_sieveReport.capped ? ` ${_sieveReport.capped} further distinct cells were dropped by the ${BRUTUS_LIMITS.solutions.finalCount}-solution cap.` : '') +
           (_sieveReport.invalid ? ` ${_sieveReport.invalid} cell(s) without a valid volume or M(20) were removed.` : ''));
}

// Space Group Analysis
if (statusTextElement) statusTextElement.textContent = 'Analyzing space groups...';
const _tSgStart = performance.now();

// What the run itself used (lastRunParameters, taken when its search started),
// not what the controls say now. The controls are locked during a run, but a
// GPU device loss unchecks the GPU-only systems (disableGpuOnlySystems, in the
// engine's onDeviceLost, js/gpu/gpu-setup.js) before it stops the run and so
// before this finalization, and the explanation then named the wrong
// systems. The controls are only a fallback for a run that ended before its
// parameters were recorded.
const runParam = (key, read) => (lastRunParameters && Number.isFinite(lastRunParameters[key])) ? lastRunParameters[key] : read();
const tthMinVal = runParam('tthMin', () => parseFloat(ui.tthMinSlider.value));
const tthMaxVal = runParam('tthMax', () => parseFloat(ui.tthMaxSlider.value));
const runWavelength = runParam('wavelength', getWavelength);
const runTthError = runParam('tthError', getTthError);
const runImpurityPeaks = runParam('impurityPeaks', getImpurityPeaks);
const runMaxVolume = runParam('maxVolume', getMaxVolume);
// Not the systems the run decided at the outset not to search: GPU-only ones
// without a GPU (mode null) and ones with too few peaks. Listed, they read as
// searched and found empty. A system the run set out to search and did not
// reach (a device loss, a Stop) is still one of its settings, and stays.
const runSkippedSystem = (s) => s.mode === null || /^skipped\b/.test(s.note || '');
const runSystems = lastSystemSearchStats.length
    ? lastSystemSearchStats.filter(s => !runSkippedSystem(s)).map(s => s.system)
    : Array.from(ui.systemCheckboxes).filter(cb => cb.checked).map(cb => cb.value);
// Ka2 suspects stay in for the absence analysis (see below), but the search
// left them out: the explanation of an empty run counts the peaks it searched.
const filteredPeaks = pickedPeaks.filter(p => p.tth >= tthMinVal && p.tth <= tthMaxVal);
const runPeakCount = runParam('peaksUsed', () => filteredPeaks.filter(p => !p.ka2Suspect).length);

// analyzeSystematicAbsences (js/crystallography/absences.js) is now Ka2-aware:
// each peak's `ka2Suspect` flag is propagated into the indexed-hkl
// records, and downstream centering/extinction/ranking logic counts
// hard (real) and soft (Ka2-suspect) violations separately. A space
// group disqualified only by Ka2-suspect peaks ends up with
// hardViolations === 0 and is shown alongside the truly viable groups.
// Only (re)analyse cells belonging to this run. `solutions` intentionally
// survives across runs, and re-running the absence analysis on a solution
// found under a previous wavelength / 2-theta window / peak list would
// silently re-label it against data it was never fitted to -- and pay for
// the analysis again every subsequent run. A solution keeps whatever
// analysis it was given when it was found.
const needsAnalysis = (sol) =>
    !sol.analysis || runToken === null || sol._runToken === runToken;
let _analysisFailures = 0;
const _nStale = solutions.filter(s => !needsAnalysis(s)).length;
if (_nStale > 0) {
    console.log(`[perf] spaceGroupAnalysis: keeping ${_nStale} analysis result(s) from earlier run(s).`);
}

const _perfSgEnd = perfStart('spaceGroupAnalysis');
if (spaceGroupData) {
    solutions.forEach(sol => {
        if (!needsAnalysis(sol)) return;
        // One cell whose analysis throws must not take the whole run down
        // with it: on the Stop path nothing else would ever unlock the UI.
        try {
            sol.analysis = analyzeSystematicAbsences(
                sol,
                filteredPeaks,
                spaceGroupData,
                runWavelength,
                runTthError,
                tthMaxVal,
                runImpurityPeaks,
                tthMinVal
            );
        } catch (error) {
            console.error('Systematic-absence analysis failed for a solution:', error);
            sol.analysis = null;
            _analysisFailures++;
        }
    });
} else {
    console.warn('Space group data not available');
    const lambda = runWavelength;
    
    solutions.forEach(sol => {
        if (!needsAnalysis(sol)) return;
        const basicHklList = generateHKL_for_analysis(sol, lambda, tthMaxVal);
        sol.analysis = {
            centering: 'Unknown (data not loaded)',
            rankedSpaceGroups: [],
            detectedExtinctions: [],
            hklList: basicHklList 
        };
    });
}
_perfSgEnd(`(${solutions.length} solutions)`);
runLog(`Systematic-absence analysis of ${solutions.length} solutions took ${fmtDuration(performance.now() - _tSgStart)}.` +
       ` Best M(20): ${solutions.length ? Math.max(...solutions.map(x => x.m20 || 0)).toFixed(1) : '-'}.`);
                            
// Clear status text on screen
if (statusTextElement) statusTextElement.textContent = '';

setUIState(false);    

// Sort and Update Table
setSolutionSort('m20', 'desc');
sortSolutions(); 

displayedSolutions = listedSolutions(); 
updateSolutionsTable(); 

// Final Toast Message / LED
// What the user must not miss, appended to whichever message ends the run and
// left in the status bar: a system whose candidate buffer filled was only
// partly searched. It used to appear for 8 s mid-run and in the Log only.
const truncationNote = lastTruncatedSystems.length
    ? 'Search TRUNCATED (candidate buffer full): ' +
      lastTruncatedSystems.map(t => `${t.label} at ${fmtSearchedPercent(t.fraction)}`).join(', ') +
      '. Lower FoM Tolerance or raise Candidates to search the rest.'
    : '';
const analysisNote = _analysisFailures
    ? ` The systematic-absence analysis failed for ${_analysisFailures} solution(s) (see the console).` : '';
// `solutions` survives across runs: what THIS run found is runSolutionCount.
const foundThisRun = runSolutionCount > 0;
if (solutions.length > 0 && foundThisRun) {
    const message = indexingFailures.length ? 'Indexing interrupted.' : stoppedByUser ?
        'Indexing stopped by user.' : 
        'Indexing complete.';
    showStatus(`${message} ${solutions.length} potential solution(s) listed.` +
               (truncationNote ? ' ' + truncationNote : '') + analysisNote,
               (truncationNote || analysisNote) ? 'info' : 'success', (truncationNote || analysisNote) ? 15000 : undefined);
    ui.solutionsLed.className = 'led-indicator green';
} else if (solutions.length > 0) {
    // Nothing from this run; the rows listed are from earlier runs, fitted to
    // whatever peaks and settings those had. Do not call that a success.
    const earlier = `The ${solutions.length} solution(s) still listed are from earlier runs.`;
    if (stoppedByUser) {
        showStatus(`Indexing stopped by user. This run found no cell in the part of the search that ran. ${earlier}`, 'info', 10000);
    } else {
        const why = explainNoSolutions(gpuDiagnostics, cpuDiagnostics, {
            nPeaks: runPeakCount,
            tthMin: tthMinVal,
            tthMax: tthMaxVal,
            lambda: runWavelength,
            tthError: runTthError,
            maxVolume: runMaxVolume,
            systems: runSystems,
        });
        showStatus(`This run found no cell. ${earlier} ${why.join(' | ')}` + (truncationNote ? ' ' + truncationNote : ''), 'error', 20000);
        for (const r of why) console.log(`[indexing] no solutions this run — ${r}`);
    }
} else {
    const message = indexingFailures.length ? 'Indexing interrupted.' : stoppedByUser ? 'Indexing stopped by user.' : 'Indexing finished.';
    // Say WHY. A bare "no solutions" leaves the user guessing between Max
    // Volume, 2θ Error, the peak list and the FoM threshold, and those are
    // not guessable. A stopped run is the one case with a known reason, so
    // it does not need the diagnostics.
    if (stoppedByUser) {
        showStatus(`${message} No valid solutions were found in the part of the search that ran.`, 'info', 8000);
    } else {
        const why = explainNoSolutions(gpuDiagnostics, cpuDiagnostics, {
            nPeaks: runPeakCount,
            tthMin: tthMinVal,
            tthMax: tthMaxVal,
            lambda: runWavelength,
            tthError: runTthError,
            maxVolume: runMaxVolume,
            systems: runSystems,
        });
        // explainNoSolutions never returns an empty list, so this branch
        // always has something to show.
        showStatus(`${message} No valid solutions were found. ${why.join(' | ')}`, 'error', 20000);
        for (const r of why) console.log(`[indexing] no solutions — ${r}`);
    }
    ui.solutionsLed.className = 'led-indicator red';
}
if (indexingFailures.length) {
    const warning = 'Search incomplete: ' + indexingFailures.join(' ');
    if (statusTextElement) statusTextElement.textContent = warning;
    showStatus(warning, 'error', 20000);
} else if (truncationNote && statusTextElement) {
    statusTextElement.textContent = truncationNote;
}
} finally {
    // Whatever happened above, the run is over: never leave the UI locked.
    if (isIndexing) setUIState(false);
}
};
ui.startIndexingButton.addEventListener('click', startIndexing);
 const abortActiveIndexing = (shouldFinalize = false) => {
    activeWorkers.forEach(w => w.terminate());
    activeWorkers = [];
    gpuStopSignal.stop = true;

    // Kill the refinement pool too. Any in-flight cells are dropped.
    refinementPool.terminate();

    if (typeof resolveWorkerTask === 'function') {
        resolveWorkerTask(); // Unblock the CPU-worker await, if any
        resolveWorkerTask = null;
    }

    // Same for the post-processing stage. The forEach above already
    // terminated its worker (it is in activeWorkers now), and a terminated
    // worker fires neither 'done' nor onerror, so nothing else would ever
    // settle that promise.
    if (typeof resolvePostProcessTask === 'function') {
        const settle = resolvePostProcessTask;
        resolvePostProcessTask = null;
        settle();
    }

    // Token of the run we are stopping. Its solutions carry this value, so
    // finalizeIndexing needs it to recognise them as belonging to the
    // current run -- comparing against the post-bump token would classify
    // every cell this run just found as stale and skip its analysis.
    const abortedRunToken = indexingRunToken;

    indexingRunToken++; // invalidate any background startIndexing() loop

    // Stopped before the search began (device initialisation): there is
    // nothing to sieve or report. Hand back the previous run's statistics.
    if (typeof pendingProvenanceRestore === 'function') {
        const restore = pendingProvenanceRestore;
        pendingProvenanceRestore = null;
        restore();
        setUIState(false);
        if (shouldFinalize) showStatus('Indexing stopped before the search started.', 'info');
        return;
    }

    if (shouldFinalize) {
        // Immediately run final sieve and space group check on solutions found so far
        finalizeIndexing(true, indexingRunToken, abortedRunToken);
    } else {
        setUIState(false);
    }
};
ui.reportButton.addEventListener('click', () => {
    if (isIndexing) {
        abortActiveIndexing(true); // Pass true to trigger space group check & sieve
    } else { 
        generatePDFReport(); 
    }
});
