// Run with: node --test tests/check_ui_regressions.mjs
// Exercise actual event handlers in isolated browser-like contexts, without
// a GPU or dependencies. Numerical crystallography has its own regression suite.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8');

function harness() {
    const elements = new Map();
    const documentEvents = new Map();
    const document = {
        activeElement: null,
        getElementById(id) {
            if (!elements.has(id)) elements.set(id, new Element());
            return elements.get(id);
        },
        createElement: tag => new Element(tag),
        createDocumentFragment: () => new Element('fragment'),
        querySelector: () => null,
        querySelectorAll: () => [],
        addEventListener(type, fn) {
            if (!documentEvents.has(type)) documentEvents.set(type, []);
            documentEvents.get(type).push(fn);
        },
        removeEventListener(type, fn) {
            documentEvents.set(type, (documentEvents.get(type) || []).filter(f => f !== fn));
        },
        contains: () => true,
        // Over a copy, as the DOM does: a listener added while an event is
        // dispatched does not receive that event.
        emit(type, event) {
            for (const fn of [...(documentEvents.get(type) || [])]) fn(event);
        }
    };
    class Element {
        constructor(tag = 'div') {
            this.tagName = tag.toUpperCase();
            this.value = this.defaultValue = this.min = this.max = '';
            this.disabled = this.checked = false;
            this.isConnected = true;
            this.children = [];
            this.dataset = {};
            this.style = {};
            this.events = new Map();
            const classes = new Set();
            this.classList = {
                add: (...names) => names.forEach(name => classes.add(name)),
                remove: (...names) => names.forEach(name => classes.delete(name)),
                contains: name => classes.has(name),
                toggle(name, force = !classes.has(name)) {
                    if (force) classes.add(name); else classes.delete(name);
                    return force;
                }
            };
        }
        addEventListener(type, fn) {
            if (!this.events.has(type)) this.events.set(type, []);
            this.events.get(type).push(fn);
        }
        removeEventListener(type, fn) {
            this.events.set(type, (this.events.get(type) || []).filter(f => f !== fn));
        }
        click() {}
        async emit(type, event = {}) {
            event.target ||= this;
            for (const fn of [...(this.events.get(type) || [])]) await fn(event);
        }
        focus() {
            document.activeElement = this;
            document.emit('focusin', { target: this });
        }
        contains(target) {
            return target === this || this.children.some(child => child.contains(target));
        }
        appendChild(child) {
            const added = child.tagName === 'FRAGMENT' ? child.children : [child];
            for (const node of added) node.parent = this;
            this.children.push(...added);
        }
        append(...nodes) { nodes.forEach(node => this.appendChild(node)); }
        replaceChildren(...nodes) { this.children = []; this.append(...nodes); }
        remove() {
            if (this.parent) this.parent.children = this.parent.children.filter(child => child !== this);
            this.parent = null;
        }
        get firstElementChild() { return this.children[0] || null; }
        get childElementCount() { return this.children.length; }
        closest(selector) {
            return selector === 'input, button' && ['INPUT', 'BUTTON'].includes(this.tagName) ? this : null;
        }
        querySelectorAll(selector) {
            assert.equal(selector, 'input, button');
            return this.children.flatMap(child => [
                ...(['INPUT', 'BUTTON'].includes(child.tagName) ? [child] : []),
                ...child.querySelectorAll(selector)
            ]);
        }
        set innerHTML(html) {
            this.children = [];
            for (const match of html.matchAll(/<(input|button)\b([^>]*)>/g)) {
                const child = new Element(match[1]);
                const attrs = match[2];
                for (const name of (attrs.match(/class="([^"]*)"/)?.[1] || '').split(' ').filter(Boolean)) child.classList.add(name);
                child.dataset.index = attrs.match(/data-index="([^"]*)"/)?.[1];
                child.value = attrs.match(/value="([^"]*)"/)?.[1] || '';
                child.disabled = /\bdisabled\b/.test(attrs);
                this.appendChild(child);
            }
        }
        getBoundingClientRect() { return { left: 0 }; }
    }
    document.documentElement = new Element('html');
    const ui = new Proxy({}, {
        get(target, name) { return target[name] ||= new Element(); }
    });
    for (const [key, id] of Object.entries({
        saveMenuOverlay: 'save-menu-overlay', saveFormatSelect: 'save-format-select',
        saveMenuCancel: 'save-menu-cancel', saveMenuConfirm: 'save-menu-confirm'
    })) ui[key] = document.getElementById(id);
    ui.systemCheckboxes = [];
    const modal = document.getElementById('save-menu-modal');
    for (const control of [ui.saveFormatSelect, ui.saveMenuCancel, ui.saveMenuConfirm]) modal.appendChild(control);
    ui.saveMenuOverlay.appendChild(modal);
    ui.wavelength.value = ui.wavelength.defaultValue = '1.54184';
    ui.wavelengthPreset.value = 'Cu_avg';
    ui.tthError.value = ui.tthError.defaultValue = '0.04';
    ui.saveFormatSelect.value = 'xy';
    const statuses = [];
    const context = vm.createContext({
        document, ui, console: { log() {}, warn() {}, error() {} },
        window: { innerWidth: 1200, addEventListener() {} },
        getComputedStyle: () => ({ minWidth: '300px', maxWidth: '700px' }),
        debounce: fn => fn,
        showStatus: message => statuses.push(message), perfStart: () => () => {},
        isIndexing: false, pickedPeaks: [], peaksManuallyEdited: false,
        selectedPeakIndex: null, fullExperimentalData: { tth: [], intensity: [] },
        workingExperimentalData: { tth: [], intensity: [] }, loadedFileName: '',
        getWavelength: () => 1.54184, getLambda: () => 1.54184,
        updatePeakTable() {}, updateAllMarkers() {}, updateKa2Banner() {},
        rebuildHklList() {}, updateStartIndexingButtonState() {}, updateSolutionsTable() {},
        recalculatePeakValues() {}, abortActiveIndexing() {}, handleWavelengthPresetChange() {},
        ka2StripAllowed: () => true,
        updateWorkingData() {}, setExperimentalTrace() {}, setupTthSliders() {}, findPeaks() {},
        xInv: value => value,
        xrdChart: { canvas: new Element('canvas'), chartArea: { left: 0, right: 100 },
            scales: { x: { getValueForPixel: value => value } },
            data: { datasets: [] }, update() {}, resetZoom() {} }
    });
    vm.runInContext(read('js/crystallography/limits.js'), context);
    return {
        context, ui, document, statuses,
        load: path => vm.runInContext(read(path), context, { filename: path }),
        evaluate: expression => vm.runInContext(expression, context),
        value: expression => JSON.parse(vm.runInContext('JSON.stringify(' + expression + ')', context))
    };
}

test('number inputs accept exponents, truncate integers, clamp and preserve empty-field defaults', () => {
    const h = harness();
    h.load('js/core/inputs.js');
    const input = (value, defaultValue = '100') => ({ value, defaultValue, min: '1', max: '500' });
    const readNumber = h.evaluate('readNumberInput');
    for (const [value, expected] of [['1e2', 100], ['1.5e2', 150], ['3.9', 3], ['1e4', 500], ['-2', 1], ['', 100], ['bad', 100]]) {
        assert.equal(readNumber(input(value), { integer: true }), expected, value);
    }
    assert.equal(readNumber(input('', '2e2'), { integer: true }), 200);
    assert.equal(readNumber(input('0', '100'), { integer: true }), 1);
    assert.equal(readNumber(input('1e-2'), {}), 1);
});

test('tolerance changes refresh Ka2 exclusions and parent wavelengths without replacing hand edits', async () => {
    const h = harness();
    h.load('js/core/inputs.js');
    h.load('js/data/wavelength.js');
    h.load('js/peaks/peak-finder.js');
    h.ui.tthError.value = '0.1';
    h.evaluate(`pickedPeaks = [{ tth: 60, height: 100 },
        { tth: expectedKa2TthDeg(60, WAVELENGTH_PRESETS.Cu) + 0.06, height: 50 },
        { tth: 80, height: 10, userConfirmedReal: true }]; recalculatePeakValues();`);
    assert.equal(h.value('pickedPeaks[1].ka2Suspect'), true);
    assert.equal(h.value('pickedPeaks[0].lambda'), 1.54056);
    h.ui.tthError.value = '0.01';
    await h.ui.tthError.emit('change');
    assert.equal(h.value('pickedPeaks[1].ka2Suspect'), false);
    assert.equal(h.evaluate('pickedPeaks[0].lambda'), undefined);
    assert.equal(h.value('pickedPeaks[2].userConfirmedReal'), true);
    assert.equal(h.value('pickedPeaks.length'), 3);
});

test('indexing locks chart additions, table mutations, rebuilt controls and deferred peak finding', async () => {
    const h = harness();
    h.load('js/chart/interaction.js');
    h.load('js/peaks/peak-table.js');
    h.evaluate('pickedPeaks = [{ tth: 30, d: 3, q: 1/9, height: 100 }]; isIndexing = true; updatePeakTable();');
    const controls = h.ui.peakListBody.querySelectorAll('input, button');
    assert.ok(controls.every(control => control.disabled));
    await h.ui.chartCanvas.emit('click', { ctrlKey: true, clientX: 40 });
    await h.ui.peakListBody.emit('change', { target: controls[0] });
    await h.ui.peakListBody.emit('click', { target: controls[2] });
    await h.ui.peakListBody.emit('contextmenu', { target: controls[0] });
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [30]);
    h.evaluate('isIndexing = false; setPeakTableLocked(false);');
    assert.equal(controls[0].disabled, false);
    assert.equal(controls[1].disabled, true, 'derived d-spacing stays disabled after unlocking');
    assert.equal(controls[2].disabled, false);
    await h.ui.chartCanvas.emit('click', { ctrlKey: true, clientX: 40 });
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [30, 40]);
    h.load('js/peaks/peak-finder.js');
    h.evaluate('isIndexing = true; workingExperimentalData = {tth: [1,2,3,4,5], intensity: [0,1,5,1,0]}; findPeaks();');
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [30, 40]);
});

function fileHarness() {
    const h = harness();
    h.load('js/core/state.js');
    h.load('js/parsers/generic.js');
    h.evaluate('xrdChart = { resetZoom() {}, update() {}, data: { datasets: [] } };');
    h.context.detectAndParseFile = (name, text) => h.evaluate('parseDataFile')(text, name);
    h.context.classifyFileWavelength = () => ({});
    h.load('js/data/session.js');
    h.load('js/data/file-load.js');
    h.select = (name, text) => h.ui.fileInput.emit('change', {
        target: { files: [{ name, size: 100, text: typeof text === 'function' ? text : async () => text }] }
    });
    return h;
}

test('file selection order wins over read completion order, including stale errors and unloads', async () => {
    const h = fileHarness();
    let finishOld;
    const oldRead = h.select('old.xy', () => new Promise(resolve => { finishOld = resolve; }));
    await h.select('new.xy', '10 1\n20 2\n30 3');
    finishOld('10 100\n20 200\n30 300');
    await oldRead;
    assert.equal(h.value('loadedFileName'), 'new.xy');
    assert.deepEqual(h.value('fullExperimentalData.intensity'), [1, 2, 3]);

    let failOld;
    const failedRead = h.select('old-error.xy', () => new Promise((_, reject) => { failOld = reject; }));
    await h.select('latest.xy', '10 4\n20 5\n30 6');
    const statusCount = h.statuses.length;
    failOld(new Error('stale read error'));
    await failedRead;
    assert.equal(h.statuses.length, statusCount);
    assert.equal(h.ui.fileInputLabel.classList.contains('error'), false);

    let finishSuperseded;
    const superseded = h.select('superseded.xy', () => new Promise(resolve => { finishSuperseded = resolve; }));
    await h.select('invalid.xy', 'no data');
    finishSuperseded('10 100\n20 200\n30 300');
    await superseded;
    assert.equal(h.value('loadedFileName'), 'latest.xy', 'a failed new selection preserves the installed pattern');
    assert.deepEqual(h.value('fullExperimentalData.intensity'), [4, 5, 6]);

    let finishPending;
    const pending = h.select('pending.xy', () => new Promise(resolve => { finishPending = resolve; }));
    h.evaluate('clearLoadedFile()');
    finishPending('10 7\n20 8\n30 9');
    await pending;
    assert.equal(h.value('loadedFileName'), '');
    assert.deepEqual(h.value('fullExperimentalData.tth'), []);
});

test('file normalization sorts all unordered scans and keeps intensity paired with angle', async () => {
    const h = fileHarness();
    for (const data of ['10 100\n30 300\n20 200\n40 400', '40 400\n30 300\n20 200\n10 100', '10 100\n20 200\n30 300\n40 400']) {
        await h.select('unordered.xy', data);
        assert.deepEqual(h.value('fullExperimentalData.tth'), [10, 20, 30, 40]);
        assert.deepEqual(h.value('fullExperimentalData.intensity'), [100, 200, 300, 400]);
    }
    h.evaluate('workingExperimentalData = fullExperimentalData;');
    h.load('js/chart/interaction.js');
    assert.equal(h.evaluate('workingExperimentalData.tth[nearestDataIndex(20)]'), 20);
});

test('Save dialog traps focus, skips disabled buttons and returns focus on Escape or Cancel', async () => {
    const h = harness();
    h.context.workingExperimentalData = { tth: [10, 20, 30], intensity: [1, 2, 3] };
    h.load('js/data/export.js');
    h.ui.saveAsButton.focus();
    await h.ui.saveAsButton.emit('click');
    assert.equal(h.document.activeElement, h.ui.saveFormatSelect);
    const key = (key, shiftKey = false) => {
        const event = { key, shiftKey, prevented: false, preventDefault() { this.prevented = true; } };
        h.document.emit('keydown', event);
        return event;
    };
    assert.equal(key('Tab', true).prevented, true);
    assert.equal(h.document.activeElement, h.ui.saveMenuConfirm);
    assert.equal(key('Tab').prevented, true);
    assert.equal(h.document.activeElement, h.ui.saveFormatSelect);
    h.ui.saveMenuConfirm.disabled = true;
    key('Tab', true);
    assert.equal(h.document.activeElement, h.ui.saveMenuCancel);
    h.ui.wavelength.focus();
    assert.equal(h.document.activeElement, h.ui.saveFormatSelect);
    key('Escape');
    assert.equal(h.ui.saveMenuOverlay.classList.contains('open'), false);
    assert.equal(h.document.activeElement, h.ui.saveAsButton);
    await h.ui.saveAsButton.emit('click');
    await h.ui.saveMenuCancel.emit('click');
    assert.equal(h.document.activeElement, h.ui.saveAsButton);
});

test('what a reader left out is the last thing the status box says after a load', async () => {
    const h = fileHarness();
    h.context.detectAndParseFile = () => ({ tth: [10, 20, 30], intensity: [1, 2, 3], notes: ['range 2 was not loaded'] });
    h.context.classifyFileWavelength = () => ({ wavelength: 0.7, presetMatch: null });
    await h.select('notes.xy', 'ignored');
    assert.match(h.statuses.at(-1), /range 2 was not loaded/);
    assert.ok(h.statuses.some(message => /wavelength/.test(message)));
});

test('an emptied number field keeps its last valid value, not the factory default', () => {
    const h = harness();
    h.load('js/core/inputs.js');
    const readNumber = h.evaluate('readNumberInput');
    // Mo K-alpha1 typed or set by a preset, then the field is cleared.
    const field = { value: '0.7093', defaultValue: '1.54184', min: '0.1', max: '10', dataset: {} };
    assert.equal(readNumber(field), 0.7093);
    field.value = '';
    assert.equal(readNumber(field), 0.7093, 'a cleared Wavelength must not become Cu K-alpha');
    field.value = 'abc';
    assert.equal(readNumber(field), 0.7093);
    field.value = '1.5406';
    assert.equal(readNumber(field), 1.5406);
    field.value = '';
    assert.equal(readNumber(field), 1.5406);
    // A field that never held a valid value still falls back to its default.
    assert.equal(readNumber({ value: '', defaultValue: '2000', min: '1', max: '50000', dataset: {} }), 2000);
});

test('a recorded doublet outranks the intended-wavelength hint of a diffractometer file', () => {
    const h = harness();
    h.load('js/core/inputs.js');
    h.load('js/data/wavelength.js');
    const classify = radiation => h.value(`classifyFileWavelength(${JSON.stringify(radiation)})`);
    // What a PANalytical instrument without a monochromator writes: intended="K-Alpha 1", both lines, ratio 0.5.
    const tube = classify({ intended: 'K-Alpha 1', ka1: 1.540598, ka2: 1.544426, ratio: 0.5 });
    assert.equal(tube.presetMatch, 'Cu_avg');
    assert.match(tube.note, /doublet/);
    // A doublet with no hint needs no note.
    assert.equal(classify({ ka1: 1.540598, ka2: 1.544426, ratio: 0.5 }).note, null);
    // Monochromated: a zero ratio, or the hint with no second line.
    assert.equal(classify({ intended: 'K-Alpha 1', ka1: 1.540598, ka2: 1.544426, ratio: 0 }).presetMatch, 'Cu_ka1');
    assert.equal(classify({ intended: 'K-Alpha 1', ka1: 1.540598 }).presetMatch, 'Cu_ka1');
    // A wavelength the Wavelength field would clamp is not announced as loaded.
    const hard = classify({ single: 0.0728 });
    assert.equal(hard.wavelength, null);
    assert.match(hard.note, /outside/);
});

// The workspace (Log, History, projects) loaded whole, on the harness DOM.
function workspaceHarness() {
    const h = harness();
    h.context.queueMicrotask = queueMicrotask;
    h.context.Chart = { defaults: { plugins: { tooltip: {} } } };
    h.load('js/core/state.js');
    h.load('js/data/session.js');
    h.load('js/core/workspace.js');
    return h;
}

test('Ctrl+Z does not restore an erased solution behind an open dialog', async () => {
    const h = harness();
    h.load('js/core/state.js');
    h.load('js/dialogs/context-menu.js');
    h.context.applySolutionSelection = () => {};
    h.evaluate(`solutions = [{ system: 'cubic', a: 5, volume: 125, m20: 20 }, { system: 'cubic', a: 6, volume: 216, m20: 10 }];
        displayedSolutions = solutions.slice(); ctxMenuTargetIndex = 0;`);
    await h.document.getElementById('ctx-erase').emit('click');
    assert.equal(h.value('solutions.length'), 1);
    const ctrlZ = () => {
        const event = { key: 'z', ctrlKey: true, target: { tagName: 'BUTTON' }, prevented: false, preventDefault() { this.prevented = true; } };
        h.document.emit('keydown', event);
        return event;
    };
    // Explore Space Group open, focus on one of its buttons.
    h.document.querySelector = selector => /dialog\[open\]/.test(selector) ? {} : null;
    assert.equal(ctrlZ().prevented, false);
    assert.equal(h.value('solutions.length'), 1, 'the restore (and its selection) waits for the dialog to close');
    h.document.querySelector = () => null;
    assert.equal(ctrlZ().prevented, true);
    assert.equal(h.value('solutions.length'), 2);
});

test('a search failure repeated by every batch is reported once', () => {
    const h = harness();
    h.load('js/core/state.js');
    const before = h.statuses.length;
    h.evaluate(`recordIndexingFailure('GPU device lost', indexingRunToken); recordIndexingFailure('GPU device lost', indexingRunToken);`);
    assert.equal(h.statuses.length - before, 1);
    assert.deepEqual(h.value('indexingFailures'), ['GPU device lost']);
});

test('the Log adds one line per message and keeps its cap', () => {
    const h = workspaceHarness();
    const limit = h.value('BRUTUS_LIMITS.workspace.logEntries');
    h.evaluate(`for (let i = 0; i < ${limit + 5}; i++) appendWorkspaceLog('message ' + i);`);
    const list = h.document.getElementById('workspace-log');
    assert.equal(h.value('workspaceLog.length'), limit);
    assert.equal(list.childElementCount, limit);
    assert.match(list.firstElementChild.textContent, /· message 5$/);
    assert.match(list.children.at(-1).textContent, new RegExp(`· message ${limit + 4}$`));
});

test('a Start that never searched is not recorded in History; a real run is, with its size', async () => {
    const h = workspaceHarness();
    h.evaluate(`captureWorkspace = () => ({ filename: 'a.xy', solutions: [], full: { tth: [10, 20], intensity: [1, 2] } });`);
    const settle = () => new Promise(resolve => setTimeout(resolve, 0));
    h.evaluate('indexingSearchStarted = false; recordWorkspaceRun(true); recordWorkspaceRun(false);');
    await settle();
    assert.equal(h.value('workspaceHistory.length'), 0);
    assert.ok(!h.value('workspaceLog').some(entry => /Indexing finished/.test(entry.message)));
    // Its "Indexing started" line is closed all the same.
    assert.equal(h.value('workspaceLog').at(-1).message, 'Indexing ended before searching: no run recorded.');
    h.evaluate('indexingSearchStarted = true; recordWorkspaceRun(true); recordWorkspaceRun(false);');
    await settle();
    assert.equal(h.value('workspaceHistory.length'), 1);
    assert.ok(h.value('workspaceLog').some(entry => /Indexing finished/.test(entry.message)));
    assert.ok(h.evaluate('Math.abs(workspaceHistorySize - workspaceHistoryBytes(workspaceHistory)) <= workspaceHistory.length + 1'));
});

test('Save project reports a failure instead of rejecting silently', async () => {
    const h = workspaceHarness();
    h.context.Blob = Blob;
    h.evaluate(`captureWorkspace = () => { throw new RangeError('Invalid string length'); };`);
    await h.document.getElementById('save-project').emit('click');
    assert.match(h.statuses.at(-1), /too large for the browser/);
});

test('Open project refuses an oversized file and says why it waits during a run', async () => {
    const h = workspaceHarness();
    const input = h.document.getElementById('project-input');
    const open = (size) => input.emit('change', { target: { value: 'x', files: [{ name: 'p.brutus', size, text: async () => '{}' }] } });
    const token = h.value('fileLoadToken');
    await open(600 * 1024 * 1024);
    assert.match(h.statuses.at(-1), /Could not open project: .*500 MB/);
    assert.equal(h.value('fileLoadToken'), token, 'a file refused at once does not cancel a pattern read in progress');
    h.evaluate('isIndexing = true');
    await open(10);
    assert.match(h.statuses.at(-1), /Wait for indexing to finish/);
});

test('Explore Space Group names a missing database instead of asking for a solution', async () => {
    const h = workspaceHarness();
    h.context.spaceGroupData = null;
    h.evaluate(`selectedSolution = { system: 'cubic' };`);
    await h.document.getElementById('browse-sg').emit('click');
    assert.match(h.statuses.at(-1), /database/);
    assert.doesNotMatch(h.statuses.at(-1), /Select a solution/);
});

test('a project never ticks a GPU-only system without WebGPU, and one without a pattern clears the 2θ range', () => {
    const h = workspaceHarness();
    Object.assign(h.context, { AXIS_X: { tth: {} }, AXIS_Y: { sqrt: {} }, logSliderToValue: () => 2,
        manualSGSelect: { value: '' }, rebuildManualSG() {}, applySolutionSelection() {}, webGPUSupportsCompute: false,
        isGpuOnlySystem: system => ['orthorhombic', 'monoclinic', 'triclinic'].includes(system) });
    h.document.getElementById('workspace-views').querySelectorAll = () => [];
    h.document.getElementById('btn-about').setAttribute = () => {};
    const box = value => ({ value, checked: false, disabled: false });
    h.ui.systemCheckboxes = [box('cubic'), box('orthorhombic')];
    h.ui.tthMinSlider.disabled = false; h.ui.tthMinValue.textContent = '10.00';
    h.evaluate(`applyWorkspace({ filename: '', full: { tth: [], intensity: [] }, working: { tth: [], intensity: [] },
        peaks: [], solutions: [], selected: -1, background: [],
        systems: [{ value: 'cubic', checked: true }, { value: 'orthorhombic', checked: true }] })`);
    assert.equal(h.ui.systemCheckboxes[0].checked, true);
    assert.equal(h.ui.systemCheckboxes[1].checked, false, 'a box the user cannot untick stays unticked');
    assert.equal(h.ui.tthMinSlider.disabled, true);
    assert.equal(h.ui.tthMinValue.textContent, '-');
});

test('Unload returns the 2θ range to its opening state', async () => {
    const h = fileHarness();
    await h.select('range.xy', '10 1\n20 2\n30 3');
    h.ui.tthMinSlider.disabled = h.ui.tthMaxSlider.disabled = false;
    h.ui.tthMinValue.textContent = '10.00'; h.ui.tthMaxValue.textContent = '30.00';
    h.evaluate('clearLoadedFile()');
    assert.equal(h.ui.tthMinSlider.disabled, true);
    assert.equal(h.ui.tthMaxSlider.disabled, true);
    assert.equal(h.ui.tthMinValue.textContent, '-');
    assert.equal(h.ui.tthMaxValue.textContent, '-');
});

test('arrow keys step a decimal field but leave a blank one alone', () => {
    const h = harness();
    h.context.Event = class { constructor(type) { this.type = type; } };
    h.load('js/core/inputs.js');
    const field = value => ({ value, step: '0.01', min: '0', max: '180', disabled: false, readOnly: false,
        matches: () => true, dispatchEvent() {} });
    const press = el => {
        const event = { key: 'ArrowUp', target: el, prevented: false, preventDefault() { this.prevented = true; } };
        h.document.emit('keydown', event);
        return event;
    };
    const blank = field('');
    assert.equal(press(blank).prevented, false);
    assert.equal(blank.value, '', 'a blank field used to jump to its minimum');
    const typed = field('5.5');
    assert.equal(press(typed).prevented, true);
    assert.equal(typed.value, '5.51');
});

test('sg_ops.json unreadable over file:// says to serve over HTTP', async () => {
    const h = harness();
    h.context.location = { protocol: 'file:' };
    h.context.fetch = async () => { throw new TypeError('Failed to fetch'); };
    h.context.APP_VERSION_QS = '?v=test';
    h.load('js/core/sg-database.js');
    await h.evaluate('loadSpaceGroupData()');
    assert.match(h.statuses.at(-1), /served over HTTP/);
    assert.doesNotMatch(h.statuses.at(-1), /build_sg_db/);
});

test('uncertainties keep their leading digit and combinations of more than n end at once', () => {
    const h = harness();
    h.load('js/core/utils.js');
    assert.equal(h.evaluate('formatWithError(5.4321, 0.3)'), '5.4(3)', '0.3 / 0.1 is 2.9999...: a 3 was read as a 2');
    assert.equal(h.evaluate('formatWithError(5.4321, 0.0012)'), '5.4321(12)');
    assert.equal(h.evaluate('formatWithError(5.4321, 1e-12)'), '5.43210000', 'no "(0)" claiming an exact value');
    assert.equal(h.evaluate('[...createCombinationGenerator(3, 5)].length'), 0);
    assert.equal(h.evaluate('[...createCombinationGenerator(4, 2)].length'), 6);
});

const settleUi = () => new Promise(resolve => setTimeout(resolve, 0));
const noticeKey = (h, key, repeat = false) => {
    const event = { key, repeat, prevented: false, preventDefault() { this.prevented = true; } };
    h.document.emit('keydown', event);
    return event;
};

test('notices wait their turn, and a held key does not answer one', async () => {
    const h = harness();
    h.load('js/core/state.js');
    h.load('js/data/session.js');
    const node = id => h.document.getElementById(id);
    const answers = [];
    const first = h.evaluate(`showNotice('First', 'one')`).then(ok => answers.push(['first', ok]));
    const second = h.evaluate(`showNotice('Second', 'two', { confirmLabel: 'Yes', cancelLabel: 'No' })`).then(ok => answers.push(['second', ok]));
    // Both used to listen to the same buttons: the second was shown at once and one click answered both.
    assert.equal(node('notice-title').textContent, 'First');
    await node('notice-confirm').emit('click');
    await first;
    assert.deepEqual(answers, [['first', true]]);
    assert.equal(node('notice-title').textContent, 'Second');
    assert.equal(node('notice-confirm').textContent, 'Yes');
    assert.equal(node('notice-overlay').classList.contains('open'), true);
    // An auto-repeated Escape (held to stop a run) does not answer the question that opened under it.
    assert.equal(noticeKey(h, 'Escape', true).prevented, true);
    assert.equal(noticeKey(h, 'Enter', true).prevented, true);
    await settleUi();
    assert.equal(answers.length, 1);
    noticeKey(h, 'Escape');
    await second;
    assert.deepEqual(answers, [['first', true], ['second', false]]);
    assert.equal(node('notice-overlay').classList.contains('open'), false);
    // A second answer to an answered notice opens nothing.
    await node('notice-confirm').emit('click');
    assert.equal(h.value('noticeOpen'), false);
});

test('Open project asks before replacing the run History; the question lists every loss, and a failure is reported', async () => {
    const h = workspaceHarness();
    const node = id => h.document.getElementById(id);
    let picked = 0;
    node('project-input').click = () => { picked++; };
    h.evaluate(`workspaceHistory.push({ started: '2026-12-18T10:00:00.000Z', state: {} });`);
    await node('open-project').emit('click');
    assert.equal(picked, 0, 'the file picker waits for the answer');
    assert.match(node('notice-text').textContent, /^Opening a project replaces 1 recorded run in History, with the Log\./);
    await node('notice-confirm').emit('click');
    await settleUi();
    assert.equal(picked, 1);
    // A pattern load keeps the History: with nothing else to lose it goes ahead at once.
    let loaded = 0;
    h.context.proceedLoad = () => { loaded++; };
    h.evaluate(`guardSessionLoss('Loading a pattern', proceedLoad)`);
    assert.equal(loaded, 1);
    // Three losses read "a, b and c"; an error after the answer is reported, not left unhandled.
    h.evaluate(`solutions = [{}, {}]; peaksManuallyEdited = true;
        guardSessionLoss('Opening a project', () => { throw new Error('boom'); }, { history: true });`);
    assert.match(node('notice-text').textContent,
        /^Opening a project replaces 2 solutions, the hand-edited peak list and 1 recorded run in History, with the Log\./);
    await node('notice-confirm').emit('click');
    await settleUi();
    assert.match(h.statuses.at(-1), /Opening a project failed: boom/);
});

test('the large-history offer returns once the kept history has doubled, and a project is checked on opening', async () => {
    const h = workspaceHarness();
    const node = id => h.document.getElementById(id);
    const limit = h.value('BRUTUS_LIMITS.workspace.historyWarnBytes');
    const asked = () => node('notice-overlay').classList.contains('open');
    const answer = async ok => { await node(ok ? 'notice-confirm' : 'notice-cancel').emit('click'); await settleUi(); };
    h.evaluate(`workspaceHistorySize = ${limit + 1}; checkHistorySize();`);
    assert.ok(asked());
    h.evaluate('checkHistorySize()');
    assert.equal(h.value('noticeQueue.length'), 0, 'one offer at a time');
    await answer(false);                                     // Keep all
    h.evaluate('checkHistorySize()');
    assert.ok(!asked(), 'not again at the same size');
    h.evaluate(`workspaceHistorySize = ${2 * (limit + 1) + 1}; checkHistorySize();`);
    assert.ok(asked(), 'again once the history has doubled (it used to be once per page)');
    await answer(true);                                      // Remove oldest
    assert.equal(h.value('historyWarnAt'), limit);
    assert.ok(h.value('workspaceLog').some(entry => /^History pruned to/.test(entry.message)));
    // Opening a project whose history is already past the size offers pruning at once.
    h.evaluate(`unpackWorkspaceProject = () => {}; validateWorkspace = () => {}; restoreWorkspace = () => {};
        workspaceHistoryBytes = () => ${limit + 5};`);
    const project = JSON.stringify({ state: {}, history: [{ started: '2026-12-18T10:00:00.000Z', state: { filename: 'a.xy', solutions: [] } }], log: [] });
    await node('project-input').emit('change', { target: { value: 'x', files: [{ name: 'p.brutus', size: project.length, text: async () => project }] } });
    await settleUi();
    assert.ok(asked());
    assert.match(node('notice-title').textContent, /Large history/);
    await answer(false);
});

test('Save project will not write a file too large to open again: it offers to prune the history, and refuses if that is not enough', async () => {
    const h = workspaceHarness();
    const node = id => h.document.getElementById(id);
    const MB = 1024 * 1024;
    let sizes = [];
    h.context.Blob = class { constructor() { this.size = sizes.shift(); } };
    h.context.URL = { createObjectURL: () => 'blob:x', revokeObjectURL() {} };
    h.context.setTimeout = () => {};
    h.evaluate(`captureWorkspace = () => ({}); packWorkspaceProject = () => '';`);
    const saved = () => h.value('workspaceLog').filter(entry => entry.message === 'Project saved.').length;
    const save = async (...answers) => {
        const click = node('save-project').emit('click');
        for (const ok of answers) { await settleUi(); await node(ok ? 'notice-confirm' : 'notice-cancel').emit('click'); }
        await click;
    };
    sizes = [600 * MB];
    const first = node('save-project').emit('click');
    await settleUi();
    assert.equal(node('notice-title').textContent, 'Project too large to open again');
    await node('notice-cancel').emit('click');
    await first;
    assert.equal(saved(), 0);
    // Pruned, and still too large: refused, with the reason.
    sizes = [600 * MB, 550 * MB];
    await save(true);
    assert.match(h.statuses.at(-1), /even without the older runs it would be 550\.0 MB/);
    assert.equal(saved(), 0);
    // Pruned to a size that opens: saved, after the ordinary large-project question.
    sizes = [600 * MB, 20 * MB];
    await save(true, true);
    assert.equal(saved(), 1);
});

test('a project or run with solutions lights the Solutions lamp', () => {
    const h = workspaceHarness();
    Object.assign(h.context, { AXIS_X: { tth: {} }, AXIS_Y: { sqrt: {} }, logSliderToValue: () => 2,
        manualSGSelect: { value: '' }, rebuildManualSG() {}, applySolutionSelection() {}, webGPUSupportsCompute: true,
        isGpuOnlySystem: () => false });
    h.document.getElementById('workspace-views').querySelectorAll = () => [];
    h.document.getElementById('btn-about').setAttribute = () => {};
    const apply = solutions => h.evaluate(`applyWorkspace({ filename: '', full: { tth: [], intensity: [] }, working: { tth: [], intensity: [] },
        peaks: [], solutions: ${JSON.stringify(solutions)}, selected: 0, background: [], systems: [] })`);
    apply([{ system: 'cubic', a: 5, b: 5, c: 5, alpha: 90, beta: 90, gamma: 90, volume: 125, m20: 20 }]);
    assert.equal(h.ui.solutionsLed.className, 'led-indicator green');
    apply([]);
    assert.equal(h.ui.solutionsLed.className, 'led-indicator gray');
});

test('closing the tab asks while the run History holds runs', () => {
    const source = read('js/main.js').replace(/\r\n/g, '\n');
    const handler = source.match(/window\.addEventListener\('beforeunload', (\(e\) => \{[\s\S]*?\n\})\);/);
    assert.ok(handler, 'the beforeunload handler');
    const context = vm.createContext({ isIndexing: false, solutions: [], peaksManuallyEdited: false, workspaceHistory: [] });
    const ask = () => {
        const event = { prevented: false, preventDefault() { this.prevented = true; } };
        vm.runInContext(handler[1], context)(event);
        return event.prevented;
    };
    assert.equal(ask(), false);
    context.workspaceHistory = [{}];
    assert.equal(ask(), true);
});

test('the modal overlays sit outside the controls panel, and the stylesheets carry the app version', () => {
    const html = read('index.html').replace(/\r\n/g, '\n');
    // The end of #controls-panel: the </div> that closes it.
    const start = html.indexOf('<div id="controls-panel"');
    assert.ok(start > 0);
    let depth = 0, end = -1;
    for (const tag of html.slice(start).matchAll(/<(\/?)div\b[^>]*>/g)) {
        depth += tag[1] ? -1 : 1;
        if (depth === 0) { end = start + tag.index; break; }
    }
    assert.ok(end > start);
    // A position:fixed overlay inside the panel was trapped in its stacking context (and its overflow).
    for (const id of ['save-menu-overlay', 'notice-overlay', 'unload-overlay', 'sg-overlay']) {
        const at = html.indexOf(`<div id="${id}"`);
        assert.ok(at > end, `${id} is not inside #controls-panel`);
    }
    const version = read('js/core/version.js').match(/const APP_VERSION = '([^']+)'/)[1];
    const sheets = [...html.matchAll(/<link\b[^>]*rel="stylesheet"[^>]*>/g)].map(m => m[0].match(/href="([^"]+)"/)[1]);
    assert.equal(sheets.length, 4);
    for (const href of sheets) assert.ok(href.endsWith(`?v=${version}`), `${href} carries ?v=${version}`);
});

test('a session reset cancels a peak re-detection still pending from the old session', () => {
    const h = fileHarness();
    let cancelled = 0;
    h.context.cancelPendingFindPeaks = () => { cancelled++; };
    h.evaluate('resetSessionState()');
    assert.equal(cancelled, 1);
});
