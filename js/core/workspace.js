// Workspace chrome and portable, versioned local projects.
const workspaceLog = [];
let workspaceHistory = [];
let workspaceRunStarted = null;
let workspaceView = 'plot';
const workspaceNode = id => document.getElementById(id);
// The status bar: what the program is doing or last did (left), the open solution (right).
let workspaceStateMessage = '';
function setWorkspaceState(message) { workspaceStateMessage = message || ''; renderWorkspaceState(); }
function renderWorkspaceState() {
    const el = workspaceNode('workspace-state');
    if (!el) return;
    let text = workspaceStateMessage;
    if (isIndexing) text = (statusTextElement && statusTextElement.textContent) || 'Indexing…';
    else if (!text) text = loadedFileName
        ? `Pattern loaded · ${pickedPeaks.length} peaks · ${solutions.length} solution${solutions.length === 1 ? '' : 's'}`
        : 'Ready. Load a pattern with File → Load pattern.';
    el.textContent = text; el.title = text;
}
function refreshWorkspaceStatus() {
    renderWorkspaceState();
    const sol = selectedSolution;
    if (typeof manualSG !== 'undefined' && manualSG.owner !== sol) { manualSG.lines = []; manualSG.owner = sol; manualSGSelect.value = defaultSimSetting(sol); }
    workspaceNode('workspace-solution').textContent = sol ?
        `${sol.system} · a ${sol.a.toFixed(4)} b ${(sol.b ?? sol.a).toFixed(4)} c ${(sol.c ?? sol.a).toFixed(4)} Å · α ${(sol.alpha ?? 90).toFixed(2)} β ${(sol.beta ?? 90).toFixed(2)} γ ${(sol.gamma ?? (sol.system === 'hexagonal' ? 120 : 90)).toFixed(2)}° · M(${Number.isFinite(sol.n_20) ? sol.n_20 : 20}) ${Number(sol.m20 || 0).toFixed(1)}` : 'No solution selected';
}
function workspaceLogItem(entry) {
    const li = document.createElement('li');
    li.textContent = `${new Date(entry.time).toLocaleTimeString()} · ${entry.message}`;
    li.dataset.type = entry.type;
    return li;
}
// One line is added, and the oldest dropped at the cap. Every status message
// lands here, and rebuilding up to 1000 lines for each one was wasted work,
// with the Log tab usually not even on screen.
function appendWorkspaceLog(message, type = 'info') {
    const entry = { time: new Date().toISOString(), message: String(message), type };
    workspaceLog.push(entry);
    if (workspaceLog.length > BRUTUS_LIMITS.workspace.logEntries) workspaceLog.shift();
    const list = workspaceNode('workspace-log');
    if (list) {
        list.append(workspaceLogItem(entry));
        while (list.childElementCount > workspaceLog.length) list.firstElementChild.remove();
    }
    refreshWorkspaceStatus();
}
// The whole list, for a log replaced at once (a project opened).
function renderWorkspaceLog() {
    workspaceNode('workspace-log').replaceChildren(...workspaceLog.map(workspaceLogItem));
}
function workspaceControls() {
    return [...document.querySelectorAll('#controls-panel input[id], #controls-panel select[id], #chart-toolbar select[id], #chart-toolbar input[id]')]
        .filter(el => !['file', 'search'].includes(el.type) && !el.id.startsWith('manual-sg') && el.id !== 'solutions-sort' &&
            !el.id.startsWith('mode-'));   // pointer modes of the plot belong to the sitting, not to the project
}
// JSON has no Set or infinite-number values. Keep the project format portable
// while retaining the MC's meaningful "only surviving class" infinite margin.
function workspaceJsonReplacer(key, value) {
    if (value instanceof Set) return [...value];
    if (key === 'sgMargin' && (value === Infinity || value === -Infinity)) return String(value);
    return value;
}
function workspaceJsonReviver(key, value) {
    if (key === 'sgMargin' && (value === 'Infinity' || value === '-Infinity')) return Number(value);
    return value;
}
// Solutions as read back from a project or a history entry, made ready for use.
function normalizeRestoredSolutions(list) {
    // Run tokens restart at 0 with each page load, so a token saved in a
    // project can equal a later run's and get its cells re-analysed against
    // that run's peaks. Restored cells belong to no run of this session.
    for (const sol of list) delete sol._runToken;
    for (const sol of list) if (sol.analysis) {
        const ambiguous = sol.analysis.ambiguousHkls;
        sol.analysis.ambiguousHkls = ambiguous instanceof Set ? ambiguous : new Set(Array.isArray(ambiguous) ? ambiguous : []);
    }
    // JSON writes a non-finite number as null. Leave such a value unavailable
    // rather than letting a formatter read it as zero.
    //
    // NOT sgMargin: there null is a value -- Test Space Group ran and no other
    // surviving class was refined to the same depth, so no margin can be stated
    // (sgRowMargin) -- and deleting it dropped the "not decisive" note from the
    // report and the pdCIF of every reopened project. Its infinite values are
    // written as strings by workspaceJsonReplacer (every version-2 project has
    // been), so a stored null cannot be a lost Infinity.
    for (const sol of list) for (const key of ['sgScore','zero_correction']) {
        if (sol[key] === null) delete sol[key];
    }
    return list;
}
function captureWorkspace() {
    // Persist the measured/fitted numbers unchanged. Rounding belongs in the
    // display, and Sets used by absence analysis need an explicit JSON form.
    return JSON.parse(JSON.stringify({ filename: loadedFileName, fileMeta: loadedFileMeta, full: fullExperimentalData,
        working: workingExperimentalData, peaks: pickedPeaks, edited: peaksManuallyEdited,
        solutions, selected: solutions.indexOf(selectedSolution), background: calculatedBackground,
        controls: Object.fromEntries(workspaceControls().map(el => [el.id, { value: el.value, checked: el.checked }])),
        systems: [...ui.systemCheckboxes].map(el => ({ value: el.value, checked: el.checked })),
        manualSetting: manualSGSelect.value, xAxisMode, yAxisMode,
        stats: { lastDurationStr, lastIndexingStats, lastGpuRunSettings, lastRunParameters, lastTruncatedSystems, lastSystemSearchStats, lastRunTotals },
        view: xrdChart ? { xMin: xrdChart.scales.x.min, xMax: xrdChart.scales.x.max,
            yMin: xrdChart.scales.y.min, yMax: xrdChart.scales.y.max } : null },
        workspaceJsonReplacer), workspaceJsonReviver);
}
// --- Shared pattern arrays ------------------------------------------------
// captureWorkspace() deep-copies the session, so every history entry used to
// hold its own copy of the raw pattern, the working pattern and the background
// -- for a file indexed ten times, ten identical copies in memory and ten more
// in the saved project. The arrays of a loaded pattern are never modified in
// place (a new file, a strip or a peak search replaces them), so states can
// share one array wherever the numbers are the same.
const WORKSPACE_ARRAY_SLOTS = [['full', 'tth'], ['full', 'intensity'], ['working', 'tth'], ['working', 'intensity'], [null, 'background']];
const workspaceArraySlot = (state, [owner, key]) => owner ? state && state[owner] : state;
const sameNumberArrays = (a, b) => {
    if (a === b) return true;
    if (a.length !== b.length) return false;
    for (let i = 0; i < a.length; i++) if (a[i] !== b[i]) return false;
    return true;
};
// Point the pattern arrays of `state` at equal arrays already in `pool`
// (an array of arrays, extended with the ones that are new). Returns `state`.
function shareWorkspaceArrays(state, pool) {
    for (const slot of WORKSPACE_ARRAY_SLOTS) {
        const holder = workspaceArraySlot(state, slot), array = holder && holder[slot[1]];
        if (!Array.isArray(array)) continue;
        const hit = pool.find(held => sameNumberArrays(held, array));
        if (hit) holder[slot[1]] = hit; else pool.push(array);
    }
    return state;
}
// The distinct pattern arrays the given states hold.
function workspaceArrayPool(states) {
    const pool = new Set();
    for (const state of states) for (const slot of WORKSPACE_ARRAY_SLOTS) {
        const holder = workspaceArraySlot(state, slot), array = holder && holder[slot[1]];
        if (Array.isArray(array)) pool.add(array);
    }
    return [...pool];
}
// Size of the history as held in memory (and as saved): a shared array counts once.
function workspaceHistoryBytes(history) {
    const pool = workspaceArrayPool(history.map(entry => entry.state)), shared = new Set(pool);
    const rest = JSON.stringify(history, function (key, value) {
        return shared.has(value) ? 0 : workspaceJsonReplacer(key, value);
    }).length;
    return pool.reduce((bytes, array) => bytes + JSON.stringify(array).length, rest);
}
// What one entry adds to workspaceHistoryBytes(): its JSON with the pooled
// pattern arrays (`shared`, a Set of them) left out.
function workspaceEntryBytes(entry, shared) {
    return JSON.stringify(entry, function (key, value) {
        return shared.has(value) ? 0 : workspaceJsonReplacer(key, value);
    }).length;
}
// Append a captured state to `history`, its pattern arrays shared with the runs
// already there. Returns the bytes it adds: its own JSON and any new array.
function appendWorkspaceHistory(history, started, state) {
    const pool = workspaceArrayPool(history.map(entry => entry.state)), known = pool.length;
    const entry = { started, state: shareWorkspaceArrays(state, pool) };
    history.push(entry);
    return workspaceEntryBytes(entry, new Set(pool)) +
        pool.slice(known).reduce((bytes, array) => bytes + JSON.stringify(array).length, 0);
}
// Drop the oldest entries of `history` (in place) until about `targetBytes`
// are left, always keeping the latest; returns the size left. Each entry and
// each pattern array is measured once: re-measuring the whole history after
// every removal (a JSON.stringify of up to 100 MB per removed run) froze the
// page for seconds. An array a later run still holds stays counted.
function pruneWorkspaceHistory(history, targetBytes) {
    const pool = workspaceArrayPool(history.map(entry => entry.state)), shared = new Set(pool);
    const arrayBytes = new Map(pool.map(array => [array, JSON.stringify(array).length]));
    const arraysOf = entry => workspaceArrayPool([entry.state]);
    const holders = new Map();
    for (const entry of history) for (const array of arraysOf(entry)) holders.set(array, (holders.get(array) || 0) + 1);
    const own = history.map(entry => workspaceEntryBytes(entry, shared));
    let bytes = own.reduce((sum, n) => sum + n, 0) + pool.reduce((sum, array) => sum + arrayBytes.get(array), 0);
    while (history.length > 1 && bytes > targetBytes) {
        const entry = history.shift();
        bytes -= own.shift();
        for (const array of arraysOf(entry)) {
            const left = holders.get(array) - 1;
            holders.set(array, left);
            if (!left) bytes -= arrayBytes.get(array);
        }
    }
    return bytes;
}
// Project file (version 2, the only one read): the pattern arrays are written once, in `arrays`,
// and each state refers to them as { $array: index }.
function packWorkspaceProject(state, history, log) {
    const pool = workspaceArrayPool(history.map(entry => entry.state));
    shareWorkspaceArrays(state, pool);
    const index = new Map(pool.map((array, i) => [array, i]));
    const json = JSON.stringify({ format: 'brutus-project', version: 2, arrays: pool, state, history, log },
        function (key, value) {
            // `arrays` itself is written in full; everywhere else a pooled array becomes a reference.
            if (index.has(value) && this !== pool) return { $array: index.get(value) };
            return workspaceJsonReplacer(key, value);
        });
    return json;
}
// Resolve the array references of a project in place. Throws on a file of any
// other format or version, and on a reference that is not valid.
function unpackWorkspaceProject(project) {
    if (!project || project.format !== 'brutus-project' || project.version !== 2) throw Error('Unsupported project format or version.');
    const arrays = project.arrays;
    if (!Array.isArray(arrays) || !arrays.every(a => Array.isArray(a) && a.every(Number.isFinite))) throw Error('Invalid project arrays.');
    if (!Array.isArray(project.history)) throw Error('Invalid project history.');
    const resolve = state => {
        for (const slot of WORKSPACE_ARRAY_SLOTS) {
            const holder = workspaceArraySlot(state, slot), ref = holder && holder[slot[1]];
            // Absent, or not an object at all: validateWorkspace reports it (the
            // `in` operator threw "Cannot use 'in' operator..." on a string).
            if (!holder || typeof holder !== 'object' || !(slot[1] in holder)) continue;
            if (!ref || typeof ref !== 'object' || Array.isArray(ref) || !Number.isInteger(ref.$array) || ref.$array < 0 || ref.$array >= arrays.length) throw Error('Invalid project array reference.');
            holder[slot[1]] = arrays[ref.$array];
        }
    };
    resolve(project.state);
    for (const entry of project.history) if (entry) resolve(entry.state);
    return project;
}
function validateWorkspace(data) {
    const record = value => value !== null && typeof value === 'object' && !Array.isArray(value);
    const invalid = field => { throw Error(`Invalid project ${field}.`); };
    const numbers = (object, keys) => keys.forEach(key => {
        if (object[key] != null && !Number.isFinite(object[key])) invalid(key);
    });
    const strings = (object, keys) => keys.forEach(key => {
        if (object[key] != null && typeof object[key] !== 'string') invalid(key);
    });
    const arrays = (object, keys, check = () => true) => keys.forEach(key => {
        if (object[key] != null && (!Array.isArray(object[key]) || !object[key].every(check))) invalid(key);
    });
    const systems = ['triclinic','monoclinic','orthorhombic','tetragonal','hexagonal','cubic'];
    const patternValid = pattern => pattern && Array.isArray(pattern.tth) && Array.isArray(pattern.intensity) &&
        pattern.tth.length === pattern.intensity.length && pattern.tth.every((t, i) =>
            Number.isFinite(t) && (i === 0 || t >= pattern.tth[i - 1])) && pattern.intensity.every(Number.isFinite);
    if (!data || !patternValid(data.full) || !patternValid(data.working) || typeof data.filename !== 'string' ||
        !Array.isArray(data.peaks) || !data.peaks.every(p => p && Number.isFinite(p.tth) && p.tth > 0 && p.tth < 180 &&
            Number.isFinite(p.height) && Number.isFinite(p.d) && p.d > 0 && Number.isFinite(p.q) && p.q >= 0) ||
        !Array.isArray(data.solutions) || !data.solutions.every(s => s &&
            ['triclinic','monoclinic','orthorhombic','tetragonal','hexagonal','cubic'].includes(s.system) &&
            Number.isFinite(s.a) && s.a > 0 && Number.isFinite(s.volume) && s.volume > 0 && Number.isFinite(s.m20) &&
            (s.system === 'cubic' || (Number.isFinite(s.c) && s.c > 0)) &&
            (!['orthorhombic','monoclinic','triclinic'].includes(s.system) || (Number.isFinite(s.b) && s.b > 0)) &&
            (!['monoclinic','triclinic'].includes(s.system) || (Number.isFinite(s.beta) && s.beta > 0 && s.beta < 180)) &&
            (s.system !== 'triclinic' || ['alpha','gamma'].every(key => Number.isFinite(s[key]) && s[key] > 0 && s[key] < 180))) ||
        !Array.isArray(data.background) || !data.background.every(Number.isFinite) ||
        (data.background.length && data.background.length !== data.working.tth.length)) throw Error('Invalid project data.');
    if (!Number.isInteger(data.selected) || data.selected < -1 || data.selected >= data.solutions.length) throw Error('Invalid selected solution.');
    data.peaks.forEach(p => {
        numbers(p, ['lambda', 'ka2ParentIdx']);
        if (p.lambda != null && p.lambda <= 0) invalid('peak wavelength');
        if (p.ka2ParentIdx != null && (!Number.isInteger(p.ka2ParentIdx) || p.ka2ParentIdx < 0 || p.ka2ParentIdx >= data.peaks.length)) invalid('peak parent');
    });
    const checkGroup = group => {
        if (!record(group) || typeof group.label !== 'string') invalid('space group');
        strings(group, ['symbol', 'hall', 'setting_id', 'source']);
        if (group.number != null && (!Number.isInteger(group.number) || group.number < 1 || group.number > 230)) invalid('space-group number');
    };
    const checkCellNumbers = cell => {
        if (!record(cell) || !systems.includes(cell.system)) invalid('cell');
        numbers(cell, ['a','b','c','alpha','beta','gamma','volume','m20']);
        for (const key of ['a', 'b', 'c']) if (cell[key] != null && cell[key] <= 0) invalid(key);
        for (const key of ['alpha','beta','gamma']) if (cell[key] != null && (cell[key] <= 0 || cell[key] >= 180)) invalid(key);
    };
    data.solutions.forEach(sol => {
        checkCellNumbers(sol);
        numbers(sol, ['zero_correction','fN_20','fN_all','m_all','n_20','n_all','sgScore']);
        if (sol.sgMargin != null && !Number.isFinite(sol.sgMargin) && sol.sgMargin !== Infinity && sol.sgMargin !== -Infinity) invalid('space-group margin');
        strings(sol, ['sgClass','sgHall','sgSettingId','simSG','lattice']);
        arrays(sol, ['sgMembers','sgConditions'], value => typeof value === 'string');
        arrays(sol, ['_symAlt','_symAltOf'], cell => { checkCellNumbers(cell); return true; });
        if (sol.spaceGroups != null) {
            if (!Array.isArray(sol.spaceGroups)) invalid('space groups');
            sol.spaceGroups.forEach(checkGroup);
        }
        for (const key of ['errors','mcFrom','convertedFrom','sgEvidence','analysis','_niggli']) {
            if (sol[key] != null && !record(sol[key])) invalid(key);
        }
        if (sol.mcFrom) numbers(sol.mcFrom, ['m20']);
        if (sol.errors && !Object.values(sol.errors).every(value => value == null || Number.isFinite(value))) invalid('uncertainties');
        if (sol.analysis) {
            strings(sol.analysis, ['centering']);
            arrays(sol.analysis, ['detectedExtinctions'], value => typeof value === 'string');
            arrays(sol.analysis, ['hklList','compatibleSettings','rankedSpaceGroups'], record);
            for (const reflection of sol.analysis.hklList || []) {
                if (!['h','k','l','tth','d','q'].every(key => Number.isFinite(reflection[key]))) invalid('reflection');
            }
            for (const group of sol.analysis.compatibleSettings || sol.analysis.rankedSpaceGroups || []) {
                strings(group, ['symbol','settingId','standardSymbol','pointGroup']);
                numbers(group, ['number','hardViolations','softViolations','extinctionsTotal','extinctionsExplained']);
                arrays(group, ['extinctionsUnexplained','violatedReflectionsHard','violatedReflectionsSoft'], value => typeof value === 'string');
            }
            if (sol.analysis.centeringViolationDetails != null) {
                if (!record(sol.analysis.centeringViolationDetails)) invalid('centering details');
                for (const list of Object.values(sol.analysis.centeringViolationDetails)) {
                    if (!Array.isArray(list) || !list.every(record)) invalid('centering details');
                    for (const reflection of list) if (!['h','k','l','tth'].every(key => Number.isFinite(reflection[key]))) invalid('centering reflection');
                }
            }
            const ambiguous = sol.analysis.ambiguousHkls;
            // A Set in memory (run history), an array of reflection keys in a file.
            if (ambiguous != null && !(ambiguous instanceof Set) &&
                !(Array.isArray(ambiguous) && ambiguous.every(value => typeof value === 'string'))) invalid('ambiguous reflections');
        }
    });
    if (data.controls != null) {
        if (!record(data.controls)) invalid('controls');
        Object.values(data.controls).forEach(saved => {
            if (!record(saved) || typeof saved.value !== 'string' ||
                (saved.checked != null && typeof saved.checked !== 'boolean')) invalid('control value');
        });
    }
    arrays(data, ['systems'], value => record(value) && systems.includes(value.value) && typeof value.checked === 'boolean');
    strings(data, ['manualSetting','xAxisMode','yAxisMode']);
    if (data.fileMeta != null) {
        if (!record(data.fileMeta)) invalid('file metadata');
        numbers(data.fileMeta, ['size']);
        if (data.fileMeta.radiation != null) {
            if (!record(data.fileMeta.radiation)) invalid('radiation');
            numbers(data.fileMeta.radiation, ['single','ka1','ka2','ratio']);
        }
    }
    if (data.stats != null) {
        if (!record(data.stats)) invalid('run statistics');
        strings(data.stats, ['lastDurationStr','lastIndexingStats']);
        arrays(data.stats, ['lastTruncatedSystems','lastSystemSearchStats'], record);
        for (const key of ['lastGpuRunSettings','lastRunTotals','lastRunParameters']) if (data.stats[key] != null && !record(data.stats[key])) invalid(key);
        if (data.stats.lastRunParameters) {
            numbers(data.stats.lastRunParameters, ['wavelength','maxVolume','tthError','impurityPeaks','tthMin','tthMax','peaksUsed','peaksPicked']);
            strings(data.stats.lastRunParameters, ['started','file','radiation','minPeak','prominence','peakList']);
            for (const key of ['refineZero','ka2Stripped']) {
                const flag = data.stats.lastRunParameters[key];
                if (flag != null && typeof flag !== 'boolean') invalid(key);
            }
        }
        if (data.stats.lastGpuRunSettings) numbers(data.stats.lastGpuRunSettings, ['perUnknown','depth','fom','candidates']);
        if (data.stats.lastRunTotals) {
            numbers(data.stats.lastRunTotals, ['done','total']);
            strings(data.stats.lastRunTotals, ['time']);
            arrays(data.stats.lastRunTotals, ['failures'], value => typeof value === 'string');
        }
        for (const row of data.stats.lastSystemSearchStats || []) {
            if (typeof row.label !== 'string') invalid('system label');
            strings(row, ['system','mode','note']);
            numbers(row, ['nHkl','nPeaks','total','done','candidates','timeMs','truncated']);
        }
    }
    if (data.view != null && (!record(data.view) ||
        !['xMin','xMax','yMin','yMax'].every(key => Number.isFinite(data.view[key])) ||
        data.view.xMin >= data.view.xMax || data.view.yMin >= data.view.yMax)) invalid('plot bounds');
}
function restoreWorkspace(data) {
    validateWorkspace(data);
    const previous = captureWorkspace();
    try { applyWorkspace(structuredClone(data)); }
    catch (error) {
        // Rendering or GPU/browser failures must not turn a failed import into
        // a partially replaced session. The previous state is already trusted.
        try { applyWorkspace(previous); } catch (restoreError) { console.error('Could not restore previous workspace:', restoreError); }
        throw error;
    }
}
function applyWorkspace(data) {
    fileLoadToken++;
    resetSessionState();
    loadedFileName = data.filename;
    loadedFileMeta = data.fileMeta || null;
    fullExperimentalData = data.full;
    // Unstripped data is ONE object in a live session (updateWorkingData), and
    // debouncedUpdateAndRedraw relies on that identity to tell "only the
    // wavelength moved" from "the data changed". Two equal but distinct
    // objects read as "changed", and the next preset change re-detected the
    // peaks, discarding hand edits of a reopened project.
    workingExperimentalData = (sameNumberArrays(data.working.tth, data.full.tth) &&
                               sameNumberArrays(data.working.intensity, data.full.intensity))
        ? data.full : data.working;
    pickedPeaks = data.peaks;
    peaksManuallyEdited = !!data.edited;
    calculatedBackground = data.background;
    for (const el of workspaceControls()) {
        const saved = data.controls?.[el.id];
        if (!saved) continue;
        el.value = saved.value;
        // A saved option this build does not have leaves selectedIndex at -1,
        // and later readers of options[selectedIndex] (the report) throw.
        if (el.tagName === 'SELECT' && el.selectedIndex < 0) {
            el.value = ([...el.options].find(o => o.defaultSelected) || el.options[0] || {}).value ?? '';
        }
        if (el.type === 'checkbox') el.checked = !!saved.checked;
    }
    for (const el of ui.systemCheckboxes) {
        // Without WebGPU the GPU-only systems stay unticked and disabled
        // (disableGpuOnlySystems): a project saved on a GPU machine ticked a
        // box the user could not untick, and the next run warned about it.
        if (typeof webGPUSupportsCompute !== 'undefined' && !webGPUSupportsCompute &&
            typeof isGpuOnlySystem === 'function' && isGpuOnlySystem(el.value)) continue;
        const saved = data.systems?.find(s => s.value === el.value);
        if (saved) el.checked = !!saved.checked;
    }
    xAxisMode = Object.hasOwn(AXIS_X, data.xAxisMode) ? data.xAxisMode : 'tth';
    yAxisMode = Object.hasOwn(AXIS_Y, data.yAxisMode) ? data.yAxisMode : 'sqrt';
    ui.xAxisMode.value = xAxisMode; ui.yAxisMode.value = yAxisMode;
    if (data.stats) {
        lastDurationStr = data.stats.lastDurationStr || '';
        lastIndexingStats = data.stats.lastIndexingStats || '';
        lastGpuRunSettings = data.stats.lastGpuRunSettings || null;
        lastRunParameters = data.stats.lastRunParameters || null;
        lastTruncatedSystems = data.stats.lastTruncatedSystems || [];
        lastSystemSearchStats = data.stats.lastSystemSearchStats || [];
        lastRunTotals = data.stats.lastRunTotals || null;
    }
    solutions = normalizeRestoredSolutions(data.solutions);
    displayedSolutions = listedSolutions();
    ui.peakControls.classList.toggle('hidden', !data.full.tth.length);
    ui.indexingControls.classList.toggle('hidden', !data.full.tth.length);
    ui.saveAsButton.disabled = !data.full.tth.length;
    ui.reportButton.disabled = !solutions.length;
    ui.stripKa2Checkbox.disabled = !ka2StripAllowed();
    for (const [slider, label, digits] of [[ui.peakProminenceSlider, ui.peakProminenceValue, 0],
        [ui.ballRadiusSlider, ui.ballRadiusValue, 3], [ui.smoothingWidthSlider, ui.smoothingWidthValue, 3]]) {
        label.textContent = Number(slider.value).toFixed(digits);
    }
    ui.peakThresholdValue.textContent = logSliderToValue(Number(ui.peakThresholdSlider.value)).toFixed(1);
    renderFileChip(loadedFileName);
    if (data.working.tth.length) {
        initializeChart(); setupTthSliders();
        // setupTthSliders resets range controls: restore their saved values.
        for (const el of [ui.tthMinSlider, ui.tthMaxSlider]) {
            if (data.controls?.[el.id]) el.value = data.controls[el.id].value;
        }
        ui.tthMinValue.textContent = Number(ui.tthMinSlider.value).toFixed(2); ui.tthMaxValue.textContent = Number(ui.tthMaxSlider.value).toFixed(2);
        if (typeof syncTthEntries === 'function') syncTthEntries();
    } else {
        if (xrdChart) { xrdChart.destroy(); xrdChart = null; }
        // No pattern: the 2θ range goes back to its opening state (js/data/session.js).
        if (typeof resetTthRangeControls === 'function') resetTthRangeControls();
    }
    updatePeakTable(); updateSolutionsTable();
    // resetSessionState() turned the Solutions lamp gray ("No solutions yet");
    // a project or run with solutions has them.
    ui.solutionsLed.className = 'led-indicator ' + (solutions.length ? 'green' : 'gray');
    applySolutionSelection(solutions[data.selected] || null);
    manualSGSelect.value = data.manualSetting || '';
    rebuildManualSG();
    if (xrdChart && data.view && Object.values(data.view).every(Number.isFinite)) {
        Object.assign(xrdChart.options.scales.x, { min: data.view.xMin, max: data.view.xMax });
        Object.assign(xrdChart.options.scales.y, { min: data.view.yMin, max: data.view.yMax });
        xrdChart.update('none');
    }
    updateAllMarkers(); updateStartIndexingButtonState();
    if (typeof toggleGpuParamsVisibility === 'function') toggleGpuParamsVisibility();
    if (typeof renderFileMeta === 'function') renderFileMeta();
    refreshWorkspaceStatus(); showWorkspaceView('plot');
    if (typeof syncPlotTools === 'function') syncPlotTools();
    if (typeof syncSolutionAccordion === 'function') syncSolutionAccordion();
}
// The run history is kept in memory. Once, when it reaches this size, the user is offered to prune the oldest runs
// (a history this large can exhaust the browser's memory). A saved project larger than the second limit is confirmed.
const HISTORY_WARN_BYTES = BRUTUS_LIMITS.workspace.historyWarnBytes;
const PROJECT_WARN_BYTES = BRUTUS_LIMITS.workspace.projectWarnBytes;
// The size at which the offer is made next. It used to be made once per page:
// after either answer the history grew without limit and without a word. Kept
// (all runs), it comes back once the history has doubled; pruned, at the limit
// again. A project open starts over.
let historyWarnAt = HISTORY_WARN_BYTES;
let historyAsking = false;
// workspaceHistoryBytes(workspaceHistory), kept up to date as runs are added,
// pruned or loaded: measuring the whole history after every run meant a
// JSON.stringify of up to 100 MB on the main thread each time.
let workspaceHistorySize = 0;
const formatMB = bytes => (bytes / (1024 * 1024)).toFixed(1) + ' MB';
async function checkHistorySize() {
    if (historyAsking) return;
    if (workspaceHistorySize <= historyWarnAt) return;
    historyAsking = true;
    let prune;
    try {
        prune = await showNotice('Large history', `The run history now takes about ${formatMB(workspaceHistorySize)}. A history this large can exhaust the browser's memory. Remove the oldest runs now (the most recent ones are kept)?`, { confirmLabel: 'Remove oldest', cancelLabel: 'Keep all' });
    } finally { historyAsking = false; }
    if (!prune) { historyWarnAt = Math.max(HISTORY_WARN_BYTES, 2 * workspaceHistorySize); return; }
    pruneHistoryForSize();
    historyWarnAt = HISTORY_WARN_BYTES;
}
// Drop the oldest runs until half the warning size is left, always keeping
// the latest. A pattern shared with a later run stays.
function pruneHistoryForSize() {
    workspaceHistorySize = pruneWorkspaceHistory(workspaceHistory, HISTORY_WARN_BYTES / 2);
    renderWorkspaceHistory();
    appendWorkspaceLog(`History pruned to ${workspaceHistory.length} run(s), about ${formatMB(workspaceHistorySize)}.`);
}
function recordWorkspaceRun(indexing) {
    if (indexing && !workspaceRunStarted) {
        workspaceRunStarted = new Date().toISOString();
        appendWorkspaceLog(`Indexing started: ${loadedFileName}`);
    } else if (!indexing && workspaceRunStarted) {
        const started = workspaceRunStarted; workspaceRunStarted = null;
        // A Start that gave up before searching (its reason is already in the
        // Log) is not a run: it used to add a copy of the unchanged session.
        // Its "Indexing started" line is closed all the same.
        if (typeof indexingSearchStarted !== 'undefined' && indexingSearchStarted === false) {
            appendWorkspaceLog('Indexing ended before searching: no run recorded.');
            return;
        }
        // Capture after finalization and the last solutions-table update.
        queueMicrotask(() => {
            try {
                // The pattern arrays are shared with the runs already recorded (same file, same numbers).
                workspaceHistorySize += appendWorkspaceHistory(workspaceHistory, started, captureWorkspace());
                renderWorkspaceHistory();
                checkHistorySize().catch(error => showStatus(`Could not check the size of the run history: ${error.message}`, 'error'));
                appendWorkspaceLog(`Indexing finished: ${solutions.length} solutions.`);
            } catch (error) {
                showStatus(`Could not record this run in History: ${error.message}`, 'error');
            }
        });
    }
}
function renderWorkspaceHistory() {
    const area = workspaceNode('workspace-history'); area.replaceChildren();
    if (!workspaceHistory.length) { area.textContent = 'No indexing runs recorded yet.'; return; }
    workspaceHistory.forEach((entry, index) => {
        const row = document.createElement('article');
        const text = document.createElement('p');
        text.textContent = `${new Date(entry.started).toLocaleString()} · ${entry.state.filename} · ${entry.state.solutions.length} solutions`;
        const button = document.createElement('button'); button.textContent = 'Restore run';
        button.disabled = isIndexing;
        button.addEventListener('click', () => {
            if (isIndexing) return;
            guardSessionLoss('Restoring this run', () => {
                if (isIndexing) return;
                // The entry this row shows, not whatever sits at its index by now.
                try { restoreWorkspace(entry.state); }
                catch (error) { showStatus(`Could not restore run: ${error.message}`, 'error'); return; }
                appendWorkspaceLog(`Restored run from ${entry.started}.`);
            });
        });
        row.append(text, button); area.append(row);
    });
}
function showWorkspaceView(view) {
    workspaceView = view;
    workspaceNode('log-view').hidden = view !== 'log';
    workspaceNode('history-view').hidden = view !== 'history';
    workspaceNode('about-view').hidden = view !== 'about';
    workspaceNode('btn-about').setAttribute('aria-pressed', String(view === 'about'));
    ui.resultsContainer.style.display = view === 'plot' && workingExperimentalData.tth.length ? 'flex' : 'none';
    ui.placeholder.style.display = view === 'plot' && !workingExperimentalData.tth.length ? '' : 'none';
    const viewTabs = [...workspaceNode('workspace-views').querySelectorAll('button')];
    const anyActive = viewTabs.some(button => button.dataset.view === view);
    viewTabs.forEach((button, i) => {
        const active = button.dataset.view === view;
        button.setAttribute('aria-selected', String(active));
        // With no tab selected (the About view) the first one keeps the tab
        // stop, or the whole list drops out of the keyboard order.
        button.tabIndex = (active || (!anyActive && i === 0)) ? 0 : -1;
    });
    if (view === 'history') renderWorkspaceHistory();
    if (view === 'plot' && xrdChart) xrdChart.resize();
}
function updateWorkspaceDatasets() {
    refreshWorkspaceStatus();
    if (!xrdChart) return;
    const min = xrdChart.scales.y.min, span = xrdChart.scales.y.max - min;
    const active = selectedSolution && manualSG.owner === selectedSolution;
    xrdChart.data.datasets[3].data = active ? manualSG.lines.map(line => ({ x: xF(line.tth),
        y: [min + span * .055, min + span * .075], tth: line.tth })) : [];
    const dark = document.documentElement.dataset.theme === 'dark';
    // One definition of the plot colours, in the stylesheet (--plot-*): the
    // tool strip shows the same values as the key of the plot.
    const themeStyle = getComputedStyle(document.documentElement);
    const plotVar = (name, fallback) => themeStyle.getPropertyValue(name).trim() || fallback;
    xrdChart.data.datasets[0].borderColor = xrdChart.data.datasets[0].pointBackgroundColor = plotVar('--plot-data', dark ? '#c9ced3' : '#626b73');
    xrdChart.data.datasets[1].backgroundColor = plotVar('--plot-exp', dark ? '#ff8a80' : '#c0271f');
    xrdChart.data.datasets[2].backgroundColor = plotVar('--plot-sol', dark ? '#7fb0ff' : '#1d5fd1');
    xrdChart.data.datasets[3].backgroundColor = plotVar('--plot-sim', dark ? '#80c9bc' : '#15716a');
    xrdChart.data.datasets[4].borderColor = plotVar('--plot-bkg', dark ? '#d9b56b' : '#885d18');
    xrdChart.data.datasets[4].order = -1;
    xrdChart.data.datasets[4].borderWidth = 1.5;
    xrdChart.data.datasets[0].hidden = !workspaceNode('show-data').checked;
    xrdChart.data.datasets[1].hidden = !workspaceNode('show-exp').checked;
    xrdChart.data.datasets[2].hidden = !workspaceNode('show-sol').checked;
    xrdChart.data.datasets[3].hidden = !workspaceNode('show-sim').checked;
    const visible = workspaceNode('show-background').checked;
    xrdChart.data.datasets[4].hidden = !visible;
    xrdChart.data.datasets[4].data = visible && calculatedBackground.length === workingExperimentalData.tth.length ?
        calculatedBackground.map((intensity, i) => ({ x: xF(workingExperimentalData.tth[i]), y: yF(intensity), I: intensity, tth: workingExperimentalData.tth[i] })) : [];
}
function setWorkspaceTheme(dark) {
    document.documentElement.dataset.theme = dark ? 'dark' : 'light';
    workspaceNode('theme-toggle').checked = dark;
    try { localStorage.setItem('brutus-theme', dark ? 'dark' : 'light'); } catch (_) {}
    Chart.defaults.color = dark ? '#c9ced3' : '#3f464d';
    Chart.defaults.borderColor = dark ? '#3c4247' : '#dde1e4';
    Chart.defaults.plugins.tooltip.backgroundColor = dark ? '#e9ecef' : '#202327';
    Chart.defaults.plugins.tooltip.titleColor = dark ? '#1b1f23' : '#fff';
    Chart.defaults.plugins.tooltip.bodyColor = dark ? '#1b1f23' : '#fff';
    if (xrdChart) {
        const view = { xMin: xrdChart.scales.x.min, xMax: xrdChart.scales.x.max, yMin: xrdChart.scales.y.min, yMax: xrdChart.scales.y.max };
        rebuildPlot(false);
        Object.assign(xrdChart.options.scales.x, { min: view.xMin, max: view.xMax });
        Object.assign(xrdChart.options.scales.y, { min: view.yMin, max: view.yMax });
        xrdChart.update('none'); updateAllMarkers();
    }
}
workspaceNode('theme-toggle').addEventListener('change', e => setWorkspaceTheme(e.target.checked));
let initialDark = false;
try { initialDark = localStorage.getItem('brutus-theme') === 'dark'; } catch (_) {}
setWorkspaceTheme(initialDark);
workspaceNode('swap-panels').addEventListener('click', e => {
    const swapped = document.body.classList.toggle('panels-swapped');
    e.currentTarget.setAttribute('aria-pressed', String(swapped));
    if (xrdChart) xrdChart.resize();
});
workspaceNode('workspace-views').addEventListener('click', e => { if (e.target.dataset.view) showWorkspaceView(e.target.dataset.view); });
workspaceNode('workspace-views').addEventListener('keydown', e => {
    const tabs = [...e.currentTarget.querySelectorAll('[role="tab"]')];
    const index = tabs.indexOf(e.target);
    if (index < 0 || !['ArrowLeft', 'ArrowRight', 'Home', 'End'].includes(e.key)) return;
    e.preventDefault();
    const next = e.key === 'Home' ? 0 : e.key === 'End' ? tabs.length - 1 :
        (index + (e.key === 'ArrowRight' ? 1 : -1) + tabs.length) % tabs.length;
    showWorkspaceView(tabs[next].dataset.view);
    tabs[next].focus();
});
['show-background', 'show-data', 'show-exp', 'show-sol', 'show-sim'].forEach(id => workspaceNode(id).addEventListener('change', updateAllMarkers));
workspaceNode('menu-unload').addEventListener('click', openUnloadDialog);
workspaceNode('save-project').addEventListener('click', async () => {
    if (isIndexing) { showStatus('Wait for indexing to finish before saving a project.'); return; }
    // A failure here used to be an unhandled rejection and nothing on screen.
    // The likely one is the browser's limit on the length of one string, which
    // a very long run history can pass ("Invalid string length").
    try {
        const pack = () => new Blob([packWorkspaceProject(captureWorkspace(), workspaceHistory, workspaceLog)], { type: 'application/json' });
        let blob = pack();
        // Open refuses a project above projectMaxMB, so a larger one could be
        // written (once confirmed) and never opened again. The run history is
        // what makes it large: offer to prune it, and refuse if still too large.
        const maxMB = BRUTUS_LIMITS.workspace.projectMaxMB, maxBytes = maxMB * 1024 * 1024;
        if (blob.size > maxBytes) {
            const prune = await showNotice('Project too large to open again',
                `This project file would be ${formatMB(blob.size)}, and a project larger than ${maxMB} MB cannot be opened again. ` +
                `Most of it is run history: remove the oldest runs (the most recent ones are kept) and save?`,
                { confirmLabel: 'Remove oldest and save', cancelLabel: 'Cancel' });
            if (!prune) return;
            pruneHistoryForSize();
            blob = pack();
            if (blob.size > maxBytes) {
                showStatus(`Could not save the project: even without the older runs it would be ${formatMB(blob.size)}, more than the ${maxMB} MB a project can have to be opened again.`, 'error');
                return;
            }
        }
        if (blob.size > PROJECT_WARN_BYTES && !await showNotice('Large project', `This project file will be ${formatMB(blob.size)} (more than ${formatMB(PROJECT_WARN_BYTES)}), mostly run history. Save it anyway?`, { confirmLabel: 'Save', cancelLabel: 'Cancel' })) return;
        const url = URL.createObjectURL(blob);
        const link = document.createElement('a'); link.href = url;
        link.download = (loadedFileName || 'untitled').replace(/\.[^.]+$/, '') + '.brutus';
        link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
        appendWorkspaceLog('Project saved.');
    } catch (error) {
        showStatus(error instanceof RangeError
            ? 'Could not save the project: it is too large for the browser to write as one file, mostly because of the run history.'
            : `Could not save the project: ${error.message}`, 'error');
    }
});
workspaceNode('open-project').addEventListener('click', () => {
    if (isIndexing) return;
    guardSessionLoss('Opening a project', () => { if (!isIndexing) workspaceNode('project-input').click(); }, { history: true });
});
workspaceNode('project-input').addEventListener('change', async e => {
    const file = e.target.files[0]; if (!file) return;
    let token = null;
    try {
        // Past this the browser cannot hold the file as one string: say so,
        // instead of its own "Invalid string length".
        const maxMB = BRUTUS_LIMITS.workspace.projectMaxMB;
        if (file.size > maxMB * 1024 * 1024) throw Error(`the file is ${formatMB(file.size)}; a project larger than ${maxMB} MB cannot be read by the browser.`);
        // Taken after the size check, as a pattern load does: a file refused
        // at once is not a read, and must not cancel a pattern read in progress.
        token = ++fileLoadToken;
        const project = JSON.parse(await file.text(), workspaceJsonReviver);
        if (token !== fileLoadToken) return;   // superseded by a newer selection or an unload
        if (isIndexing) { showStatus('Wait for indexing to finish before opening a project.'); return; }
        unpackWorkspaceProject(project);
        validateWorkspace(project.state);
        if (!Array.isArray(project.history) || !Array.isArray(project.log)) throw Error('Invalid project history.');
        project.history.forEach(entry => { if (!entry || !Number.isFinite(Date.parse(entry.started))) throw Error('Invalid history entry.'); validateWorkspace(entry.state); });
        if (!project.log.every(entry => entry && typeof entry.message === 'string' && Number.isFinite(Date.parse(entry.time)))) throw Error('Invalid project log.');
        restoreWorkspace(project.state);
        workspaceHistory = project.history;   // its runs already share the file's arrays
        workspaceHistorySize = workspaceHistoryBytes(workspaceHistory);
        historyWarnAt = HISTORY_WARN_BYTES;
        workspaceLog.splice(0, workspaceLog.length, ...project.log.slice(-BRUTUS_LIMITS.workspace.logEntries));
        renderWorkspaceHistory(); renderWorkspaceLog();
        appendWorkspaceLog(`Opened project ${file.name}.`);
        // A history already past the warning size is offered pruning now, not
        // after the next run.
        checkHistorySize().catch(error => showStatus(`Could not check the size of the run history: ${error.message}`, 'error'));
    } catch (error) { showStatus(`Could not open project: ${error.message}`, 'error'); }
    finally { e.target.value = ''; }
});

// Space group browser: filters, a list of settings, and explanation.
let browserSetting = null;
function renderSGBrowser() {
    browserSetting = null;
    workspaceNode('sg-browser-apply').disabled = true;
    workspaceNode('sg-browser-detail').textContent = 'Select a setting to inspect its symmetry and reflection conditions.';
    const query = workspaceNode('sg-browser-query').value.toLowerCase().replace(/\s/g, '');
    const system = workspaceNode('sg-filter-system').value;
    const centering = workspaceNode('sg-filter-centering').value;
    // "hexagonal axes" is the hexagonal FAMILY: Brutus indexes trigonal
    // lattices (R ones included) on hexagonal axes and calls the cell hexagonal.
    const systemMatches = (crystalSystem) => !system || crystalSystem === system ||
        (system === 'hexagonal+trigonal' && (crystalSystem === 'hexagonal' || crystalSystem === 'trigonal'));
    const entries = manualSG.entries.filter(entry => systemMatches(entry.group.crystal_system) &&
        (!centering || entry.setting.centering === centering) &&
        (entry.label + entry.setting.hall).toLowerCase().replace(/\s/g, '').includes(query));
    workspaceNode('sg-browser-count').textContent = `${entries.length} settings`;
    workspaceNode('sg-browser-list').replaceChildren(...entries.map(entry => {
        const button = document.createElement('button'); button.type = 'button';
        button.textContent = entry.label; button.setAttribute('aria-pressed', String(browserSetting === entry));
        button.addEventListener('click', () => {
            browserSetting = entry;
            const conditions = Object.entries(entry.setting.conditions || {}).map(([zone, rules]) => `${zone}: ${rules.join(', ')}`).join('\n');
            workspaceNode('sg-browser-detail').textContent = `${entry.label}\n\n${entry.group.crystal_system} · ${entry.setting.centering} centered\nPoint group: ${entry.group.point_group}\nHall: ${entry.setting.hall}\n\nReflection conditions\n${conditions || 'No systematic absences.'}\n\nUse a cell expressed in this setting’s axes. No basis conversion is applied.`;
            workspaceNode('sg-browser-apply').disabled = false;
            workspaceNode('sg-browser-list').querySelectorAll('button').forEach(b => b.setAttribute('aria-pressed', String(b === button)));
        }); return button;
    }));
}
workspaceNode('browse-sg').addEventListener('click', () => {
    if (!selectedSolution) { showStatus('Select a solution first.'); return; }
    // Its own message: "Select a solution first" with a solution open sent
    // the user looking for a mistake that was not theirs.
    if (!spaceGroupData) { showStatus('The space-group database (sg_ops.json) is not loaded, so there is nothing to explore.', 'error'); return; }
    browserSetting = null; workspaceNode('sg-browser-apply').disabled = true;
    // The crystal system opens on that of the proposed cell (a value the list does not have leaves All systems).
    // A hexagonal cell opens on the whole hexagonal family: with "hexagonal"
    // alone every trigonal group was hidden, and an R cell found none of its
    // own groups in the list. An R cell also opens on the R settings.
    const systemFilter = workspaceNode('sg-filter-system');
    const wanted = selectedSolution.system === 'hexagonal' ? 'hexagonal+trigonal' : (selectedSolution.system || '');
    systemFilter.value = wanted;
    if (systemFilter.value !== wanted) systemFilter.value = '';
    workspaceNode('sg-filter-centering').value = (selectedSolution.system === 'hexagonal' && selectedSolution.lattice === 'R') ? 'R' : '';
    workspaceNode('sg-browser-detail').textContent = 'Select a setting to inspect its symmetry and reflection conditions.';
    renderSGBrowser(); workspaceNode('sg-browser').showModal(); workspaceNode('sg-browser-query').focus();
});
['sg-browser-query', 'sg-filter-system', 'sg-filter-centering'].forEach(id => workspaceNode(id).addEventListener('input', renderSGBrowser));
workspaceNode('sg-browser-reset').addEventListener('click', () => {
    ['sg-browser-query','sg-filter-system','sg-filter-centering'].forEach(id => workspaceNode(id).value = ''); renderSGBrowser();
});
workspaceNode('sg-browser-cancel').addEventListener('click', () => workspaceNode('sg-browser').close());
workspaceNode('sg-browser-apply').addEventListener('click', () => {
    if (!browserSetting) return;
    manualSGSearch.value = ''; filterManualSG();
    manualSGSelect.value = browserSetting.setting.setting_id;
    // The chosen group becomes part of the solution: it is listed under the
    // solution, saved with the project, and written to the report and pdCIF.
    const chosen = browserSetting;
    addSolutionSG(selectedSolution, { label: chosen.label, symbol: chosen.setting.hm || chosen.setting.symbol,
        number: Number(chosen.group.number), hall: chosen.setting.hall, setting_id: chosen.setting.setting_id,
        system: chosen.group.crystal_system, source: 'explored' });
    rebuildManualSG(); updateAllMarkers(); updateSolutionsTable();
    appendWorkspaceLog(`Space group ${chosen.label} added to the selected solution.`);
    workspaceNode('sg-browser').close();
});
workspaceNode('sg-browser-clear').addEventListener('click', () => {
    if (selectedSolution) {
        const list = solutionSGs(selectedSolution), at = list.findIndex(x => x.setting_id === manualSGSelect.value);
        if (at >= 0) removeSolutionSG(selectedSolution, at);
        manualSGSelect.value = defaultSimSetting(selectedSolution);
        updateSolutionsTable();
    }
    rebuildManualSG(); updateAllMarkers(); workspaceNode('sg-browser').close();
});
refreshWorkspaceStatus(); renderWorkspaceHistory();
