// Run with: node --test tests/check_peaks_report.mjs
// Peak list, plot interaction, Refine MC and PDF report regressions, run on
// the real handlers in an isolated browser-like context (the harness of
// tests/check_ui_regressions.mjs, with timers, querySelector and a body).
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8');
const tick = (ms = 0) => new Promise(resolve => setTimeout(resolve, ms));

function harness() {
    const elements = new Map();
    const documentEvents = new Map();
    const document = {
        activeElement: null,
        getElementById(id) {
            if (!elements.has(id)) elements.set(id, new Element());
            return elements.get(id);
        },
        querySelector(selector) { return this.getElementById('query:' + selector); },
        createElement: tag => new Element(tag),
        createDocumentFragment: () => new Element('fragment'),
        addEventListener(type, fn) {
            if (!documentEvents.has(type)) documentEvents.set(type, []);
            documentEvents.get(type).push(fn);
        },
        emit(type, event) {
            for (const fn of documentEvents.get(type) || []) fn(event);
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
        async emit(type, event = {}) {
            event.target ||= this;
            event.preventDefault ||= () => {};
            for (const fn of this.events.get(type) || []) await fn(event);
        }
        focus() {
            document.activeElement = this;
            document.emit('focusin', { target: this });
        }
        getClientRects() { return [1]; }
        querySelector(selector) {
            const name = selector.replace(/^\./, '');
            return this.querySelectorAll().find(el => el.classList.contains(name)) || null;
        }
        contains(target) {
            return target === this || this.children.some(child => child.contains(target));
        }
        appendChild(child) {
            if (child.tagName === 'FRAGMENT') this.children.push(...child.children);
            else this.children.push(child);
        }
        closest(selector) {
            return selector === 'input, button' && ['INPUT', 'BUTTON'].includes(this.tagName) ? this : null;
        }
        querySelectorAll() {
            return this.children.flatMap(child => [
                ...(['INPUT', 'BUTTON'].includes(child.tagName) ? [child] : []),
                ...child.querySelectorAll()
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
    document.body = new Element('body');
    const ui = new Proxy({}, {
        get(target, name) { return target[name] ||= new Element(); }
    });
    ui.systemCheckboxes = [];
    ui.wavelength.value = ui.wavelength.defaultValue = '1.54184';
    ui.wavelengthPreset.value = 'Cu_avg';
    ui.tthError.value = ui.tthError.defaultValue = '0.04';
    const statuses = [];
    const calls = { findPeaks: 0, notices: [] };
    const context = vm.createContext({
        document, ui, console: { log() {}, warn() {}, error() {} },
        window: { innerWidth: 1200, addEventListener() {} },
        setTimeout, clearTimeout, performance,
        getComputedStyle: () => ({ minWidth: '300px', maxWidth: '700px', getPropertyValue: () => '' }),
        debounce: fn => fn,
        showStatus: message => statuses.push(message), perfStart: () => () => {},
        isIndexing: false, pickedPeaks: [], peaksManuallyEdited: false,
        selectedPeakIndex: null, fullExperimentalData: { tth: [], intensity: [] },
        workingExperimentalData: { tth: [], intensity: [] }, loadedFileName: '',
        calculatedBackground: [], xAxisMode: 'tth',
        getWavelength: () => 1.54184, getLambda: () => 1.54184,
        updatePeakTable() {}, updateAllMarkers() {}, updateKa2Banner() {},
        rebuildHklList() {}, updateStartIndexingButtonState() {}, updateSolutionsTable() {},
        recalculatePeakValues() {}, rebuildPlot() {},
        setExperimentalTrace() {}, setupTthSliders() {},
        findPeaks() { calls.findPeaks++; },
        showNotice: (title, message) => { calls.notices.push(message); return Promise.resolve(calls.answer); },
        xInv: value => value,
        xrdChart: { canvas: new Element('canvas'), chartArea: { left: 0, right: 100 },
            scales: { x: { getValueForPixel: value => value } },
            data: { datasets: [] }, update() {}, resetZoom() { calls.resetZoom = (calls.resetZoom || 0) + 1; } }
    });
    vm.runInContext(read('js/crystallography/limits.js'), context);
    return {
        context, ui, document, statuses, calls,
        load: path => vm.runInContext(read(path), context, { filename: path }),
        evaluate: expression => vm.runInContext(expression, context),
        value: expression => JSON.parse(vm.runInContext('JSON.stringify(' + expression + ')', context))
    };
}

// ---- Hand-edited peaks and the Ka2 strip ---------------------------------

function radiationHarness() {
    const h = harness();
    h.load('js/core/inputs.js');
    h.load('js/data/wavelength.js');
    h.load('js/data/kalpha2-strip.js');
    h.load('js/peaks/peak-controls.js');
    const tth = Array.from({ length: 200 }, (_, i) => 20 + i * 0.05);
    h.context.tthData = tth;
    h.evaluate(`fullExperimentalData = { tth: tthData, intensity: tthData.map(t => 10 + 1000 * Math.exp(-(((t - 25) / 0.05) ** 2))) };
        workingExperimentalData = fullExperimentalData;
        pickedPeaks = [{ tth: 25, d: 3.56, q: 0.08, height: 1000 }, { tth: 27.5, d: 3.24, q: 0.09, height: 30 }];
        peaksManuallyEdited = true;`);
    h.ui.stripKa2Checkbox.disabled = false;
    return h;
}

test('ticking Strip Ka2 asks before replacing hand-edited peaks, and Cancel leaves everything as it was', async () => {
    const h = radiationHarness();
    h.calls.answer = false;
    h.ui.stripKa2Checkbox.checked = true;          // the user ticks it
    await h.ui.stripKa2Checkbox.emit('change');
    await tick();
    assert.equal(h.calls.notices.length, 1);
    assert.equal(h.ui.stripKa2Checkbox.checked, false, 'the box is unticked again');
    assert.equal(h.ui.wavelength.value, '1.54184', 'the wavelength is not switched to Ka1');
    assert.equal(h.evaluate('workingExperimentalData === fullExperimentalData'), true, 'the data are not stripped');
    assert.equal(h.calls.findPeaks, 0);
    assert.equal(h.value('peaksManuallyEdited'), true);

    h.calls.answer = true;
    h.ui.stripKa2Checkbox.checked = true;
    await h.ui.stripKa2Checkbox.emit('change');
    await tick();
    assert.equal(h.ui.stripKa2Checkbox.checked, true);
    assert.equal(h.ui.wavelength.value, '1.54056');
    assert.equal(h.evaluate('workingExperimentalData === fullExperimentalData'), false);
    assert.equal(h.calls.findPeaks, 1);
});

test('without hand edits the strip toggle re-detects at once, without a question', async () => {
    const h = radiationHarness();
    h.evaluate('peaksManuallyEdited = false;');
    h.ui.stripKa2Checkbox.checked = true;
    h.ui.stripKa2Checkbox.emit('change');          // not awaited: the change is synchronous
    assert.equal(h.calls.notices.length, 0);
    assert.equal(h.calls.findPeaks, 1);
    assert.equal(h.ui.wavelength.value, '1.54056');
});

test('a preset change that switches stripping off asks first; Cancel puts the preset back', async () => {
    const h = radiationHarness();
    h.evaluate('peaksManuallyEdited = false;');
    h.ui.stripKa2Checkbox.checked = true;
    h.ui.stripKa2Checkbox.emit('change');          // stripped, lambda = Cu Ka1
    h.evaluate('peaksManuallyEdited = true;');
    h.calls.findPeaks = 0;
    h.calls.answer = false;
    h.ui.wavelengthPreset.value = 'Mo_avg';
    await h.ui.wavelengthPreset.emit('change');
    await tick();
    assert.equal(h.calls.notices.length, 1);
    assert.equal(h.ui.wavelengthPreset.value, 'Cu_avg');
    assert.equal(h.ui.stripKa2Checkbox.checked, true);
    assert.equal(h.ui.wavelength.value, '1.54056');
    assert.equal(h.evaluate('workingExperimentalData === fullExperimentalData'), false, 'still stripped');
    assert.equal(h.calls.findPeaks, 0);

    h.calls.answer = true;
    h.ui.wavelengthPreset.value = 'Mo_avg';
    await h.ui.wavelengthPreset.emit('change');
    await tick();
    assert.equal(h.ui.wavelengthPreset.value, 'Mo_avg');
    assert.equal(h.ui.stripKa2Checkbox.checked, false);
    assert.equal(h.ui.wavelength.value, '0.71073');
    assert.equal(h.calls.findPeaks, 1, 're-detected on the unstripped data');
});

test('a preset change on unstripped data keeps hand edits without asking', async () => {
    const h = radiationHarness();
    h.ui.wavelengthPreset.value = 'Mo_avg';
    await h.ui.wavelengthPreset.emit('change');
    assert.equal(h.calls.notices.length, 0);
    assert.equal(h.ui.wavelength.value, '0.71073');
    assert.equal(h.calls.findPeaks, 0);
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [25, 27.5]);
});

test('a typed wavelength that would un-strip asks once; Cancel restores the Ka1 value', async () => {
    const h = radiationHarness();
    h.evaluate('peaksManuallyEdited = false;');
    h.ui.stripKa2Checkbox.checked = true;
    h.ui.stripKa2Checkbox.emit('change');
    h.evaluate('peaksManuallyEdited = true;');
    h.calls.findPeaks = 0;
    let answer;
    h.context.showNotice = (title, message) => { h.calls.notices.push(message); return new Promise(resolve => { answer = resolve; }); };
    h.ui.wavelength.value = '1.5';
    h.evaluate('handleWavelengthValueChange()');
    h.evaluate('handleWavelengthValueChange()');   // the blur 'change' while the question is open
    assert.equal(h.calls.notices.length, 1, 'one question, not two');
    answer(false);
    await tick();
    assert.equal(h.ui.wavelength.value, '1.54056');
    assert.equal(h.ui.wavelengthPreset.value, 'Cu_avg');
    assert.equal(h.ui.stripKa2Checkbox.checked, true);
    assert.equal(h.calls.findPeaks, 0);
    assert.match(h.statuses.at(-1), /kept/);
});

test('an answer given after another pattern was opened changes nothing; any answer redraws the file panel', async () => {
    const h = radiationHarness();
    let answer, panel = 0;
    h.context.renderFileMeta = () => { panel++; };
    h.context.showNotice = (title, message) => { h.calls.notices.push(message); return new Promise(resolve => { answer = resolve; }); };
    h.ui.stripKa2Checkbox.checked = true;
    await h.ui.stripKa2Checkbox.emit('change');
    // A project is opened while the question is open: new pattern, controls reset by the load.
    h.evaluate(`fullExperimentalData = { tth: [10, 11, 12], intensity: [1, 2, 3] }; workingExperimentalData = fullExperimentalData;
        pickedPeaks = [{ tth: 11, d: 8, q: 0.01, height: 2 }];`);
    h.ui.stripKa2Checkbox.checked = false;
    h.ui.wavelength.value = '0.71073';
    answer(true);
    await tick();
    assert.equal(h.calls.findPeaks, 0, 'the new pattern is not re-detected');
    assert.equal(h.evaluate('workingExperimentalData === fullExperimentalData'), true, 'nor stripped');
    assert.equal(h.ui.wavelength.value, '0.71073');
    assert.equal(h.ui.stripKa2Checkbox.checked, false);
    // The question is closed for good: the next change is asked about again.
    h.evaluate('peaksManuallyEdited = true;');
    h.ui.stripKa2Checkbox.checked = true;
    await h.ui.stripKa2Checkbox.emit('change');
    assert.equal(h.calls.notices.length, 2);
    answer(false);
    await tick();
    assert.equal(h.ui.stripKa2Checkbox.checked, false, 'Cancel unticks it');
    assert.equal(panel, 1, 'the file panel is drawn again after the answer');
});

test('Cancel on a preset change puts back the preset shown when the list was pressed, not the one it was focused on', async () => {
    const h = radiationHarness();
    h.evaluate('peaksManuallyEdited = false;');
    h.ui.stripKa2Checkbox.checked = true;
    h.ui.stripKa2Checkbox.emit('change');          // stripped, Cu
    h.evaluate('peaksManuallyEdited = true;');
    await h.ui.wavelengthPreset.emit('focus');     // remembered: Cu_avg
    h.ui.wavelengthPreset.value = 'Co_avg';        // set by a project opened while the list kept focus
    await h.ui.wavelengthPreset.emit('keydown');   // the key press that changes it
    h.ui.wavelengthPreset.value = 'Mo_avg';
    h.calls.answer = false;
    await h.ui.wavelengthPreset.emit('change');
    await tick();
    assert.equal(h.calls.notices.length, 1);
    assert.equal(h.ui.wavelengthPreset.value, 'Co_avg');
});

test('a hand edit cancels a re-detection still pending from a range change', async () => {
    const h = harness();
    h.load('js/peaks/peak-controls.js');
    h.load('js/peaks/peak-table.js');
    h.evaluate('debouncedFindPeaks()');
    h.evaluate('markPeaksEdited()');
    await tick(300);
    assert.equal(h.calls.findPeaks, 0);
    h.evaluate('debouncedFindPeaks()');
    await tick(300);
    assert.equal(h.calls.findPeaks, 1, 'without an edit it still fires');
});

test('a hand edit made while a radiation redraw is pending keeps the redraw but not its re-detection', async () => {
    const h = harness();
    // The real 250 ms debounce, not the immediate one of the harness.
    h.context.debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
    h.load('js/peaks/peak-controls.js');
    h.load('js/peaks/peak-table.js');
    let redraws = 0;
    h.context.countRedraw = () => { redraws++; };
    h.evaluate(`fullExperimentalData = { tth: [10, 11, 12], intensity: [1, 2, 3] }; workingExperimentalData = fullExperimentalData;
        pickedPeaks = [{ tth: 11, d: 8, q: 0.01, height: 2 }];
        // Stripping switched off: the working data change.
        updateWorkingData = () => { workingExperimentalData = { tth: fullExperimentalData.tth, intensity: [2, 4, 6] }; };
        setExperimentalTrace = () => countRedraw();`);
    h.evaluate('debouncedUpdateAndRedraw()');
    h.evaluate('pickedPeaks[0] = { tth: 11.5, d: 7.7, q: 0.02, height: 2 }; markPeaksEdited();');
    await tick(300);
    assert.equal(redraws, 1, 'the plot still follows the new data');
    assert.equal(h.calls.findPeaks, 0, 'the edit is not replaced');
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [11.5]);
    assert.match(h.statuses.at(-1), /edits were kept/);
    // Without an edit in between, the same redraw re-detects as before.
    h.evaluate(`workingExperimentalData = fullExperimentalData; peaksManuallyEdited = false;`);
    h.evaluate('debouncedUpdateAndRedraw()');
    await tick(300);
    assert.equal(h.calls.findPeaks, 1);
    // An edit made BEFORE the request does not suppress it: the caller asked about that one.
    h.evaluate(`workingExperimentalData = fullExperimentalData; markPeaksEdited();`);
    h.evaluate('debouncedUpdateAndRedraw()');
    await tick(300);
    assert.equal(h.calls.findPeaks, 2);
});

test('a re-detection or redraw still pending when another pattern comes in is dropped', async () => {
    const h = harness();
    h.context.debounce = (fn, ms) => { let t; return (...a) => { clearTimeout(t); t = setTimeout(() => fn(...a), ms); }; };
    h.load('js/peaks/peak-controls.js');
    let redraws = 0;
    h.context.countRedraw = () => { redraws++; };
    const install = values => h.evaluate(`fullExperimentalData = { tth: [10, 11, 12], intensity: ${JSON.stringify(values)} };
        workingExperimentalData = fullExperimentalData;`);
    h.evaluate('setExperimentalTrace = () => countRedraw(); updateWorkingData = () => {};');
    install([1, 2, 3]);
    // A typed limit whose change fires on the blur of the click that opens a file, a project or a run.
    h.evaluate('debouncedFindPeaks(); debouncedUpdateAndRedraw();');
    install([3, 2, 1]);
    await tick(300);
    assert.equal(h.calls.findPeaks, 0, 'the new session keeps its own peaks');
    assert.equal(redraws, 0, 'and its own plot');
    // On the pattern they were asked for, both still run.
    h.evaluate('debouncedFindPeaks()');
    await tick(300);
    assert.equal(h.calls.findPeaks, 1);
    h.evaluate('debouncedUpdateAndRedraw()');
    await tick(300);
    assert.equal(redraws, 1);
});

// ---- Peak finder ----------------------------------------------------------

function finderHarness(step, centres, sigma, span = 10, presetValue = 'custom') {
    const h = harness();
    h.ui.wavelengthPreset.value = presetValue;
    h.load('js/core/utils.js');
    h.load('js/core/inputs.js');
    h.load('js/data/wavelength.js');
    h.load('js/peaks/peak-controls.js');
    h.load('js/peaks/peak-finder.js');
    h.ui.ballRadiusSlider.value = '0.1';
    h.ui.smoothingWidthSlider.value = '0';
    h.ui.peakProminenceSlider.value = '25';
    h.context.spec = { step, centres, sigma, span };
    h.evaluate(`{
        const n = Math.round(spec.span / spec.step) + 1;
        const tth = Array.from({ length: n }, (_, i) => Number((35 + i * spec.step).toFixed(6)));
        const intensity = tth.map(t => 20 + spec.centres.reduce((s, [c, a]) => s + a * Math.exp(-0.5 * ((t - c) / spec.sigma) ** 2), 0));
        fullExperimentalData = workingExperimentalData = { tth, intensity };
        findPeaks();
    }`);
    return h;
}

test('fine-step data keep two resolved reflections that the lab-sized merge window swallowed', () => {
    // 0.004-degree steps, lines 0.035 deg apart at 40 deg: the old window there was 0.06 deg.
    const h = finderHarness(0.004, [[38, 800], [40, 1000], [40.035, 700], [42, 600]], 0.006);
    const found = h.value('pickedPeaks.map(p => p.tth)');
    assert.equal(found.length, 4, JSON.stringify(found));
    assert.ok(Math.abs(found[1] - 40) < 0.004 && Math.abs(found[2] - 40.035) < 0.004, JSON.stringify(found));
});

test('with the prominence filter off, fine-step data keep the lab-sized merge window', () => {
    // The same pattern as above at prominence 0: nothing else separates a resolved
    // line from a maximum a few channels off a real one, so the window stays wide.
    const h = finderHarness(0.004, [[38, 800], [40, 1000], [40.035, 700], [42, 600]], 0.006);
    h.ui.peakProminenceSlider.value = '0';
    h.evaluate('findPeaks()');
    const found = h.value('pickedPeaks.map(p => p.tth)');
    assert.equal(found.length, 3, JSON.stringify(found));
    assert.ok(Math.abs(found[1] - 40) < 0.004, 'the stronger of the two is kept: ' + JSON.stringify(found));
});

test('lab-step data merge exactly as before (two maxima 0.05 deg apart stay one peak)', () => {
    // 0.01-degree steps: at or above the fine-step limit nothing changes. The
    // two lines at 38 deg are separate maxima after smoothing, 0.05 deg apart,
    // inside the 0.058-degree window there: the stronger is kept, as before.
    const h = finderHarness(0.01, [[36, 800], [38, 1000], [38.05, 700], [39.5, 600]], 0.008, 5);
    const found = h.value('pickedPeaks.map(p => p.tth)');
    assert.equal(found.length, 3, JSON.stringify(found));
    assert.ok(Math.abs(found[1] - 38) < 0.01, JSON.stringify(found));
});

// ---- Peak table and plot --------------------------------------------------

function tableHarness() {
    const h = harness();
    h.load('js/core/inputs.js');
    h.load('js/peaks/peak-table.js');
    h.load('js/chart/interaction.js');
    h.evaluate(`workingExperimentalData = { tth: [29.99, 30, 30.01, 34.99, 35, 35.01, 39.99, 40, 40.01], intensity: [90, 110, 90, 400, 520, 400, 50, 60, 50] };
        calculatedBackground = workingExperimentalData.tth.map(() => 20);
        pickedPeaks = [{ tth: 30, d: 2.98, q: 0.11, height: 90 }, { tth: 40, d: 2.25, q: 0.2, height: 40 }];
        updatePeakTable();`);
    h.edit = async (row, text) => {
        const input = h.ui.peakListBody.querySelectorAll().filter(el => el.classList.contains('peak-tth-input'))[row];
        input.value = text;
        await h.ui.peakListBody.emit('change', { target: input });
        await tick();   // the focus restore after the table is rebuilt
        return input;
    };
    return h;
}

test('a peak moved onto another line takes that line\'s net height; a small correction keeps its own', async () => {
    const h = tableHarness();
    await h.edit(0, '35');
    assert.deepEqual(h.value('pickedPeaks.map(p => [p.tth, p.height])'), [[35, 500], [40, 40]]);
    await h.edit(0, '35.005');
    assert.deepEqual(h.value('pickedPeaks.map(p => [p.tth, p.height])'), [[35.005, 500], [40, 40]]);
});

test('typed 2-theta: trailing garbage, out of range and duplicates are refused without marking the list edited', async () => {
    const h = tableHarness();
    for (const text of ['32abc', '', '0', '180', '40.01']) {
        const input = await h.edit(0, text);
        assert.equal(input.value, '30.0000', text);
    }
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [30, 40]);
    assert.equal(h.value('peaksManuallyEdited'), false);
    assert.match(h.statuses.at(-1), /already listed at 40\.000/);
    await h.edit(0, '32,5');
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [32.5, 40]);
    assert.equal(h.value('peaksManuallyEdited'), true);
});

test('a close pair kept on purpose can still be corrected, but not pushed closer or onto each other', async () => {
    const h = tableHarness();     // duplicate distance here: 0.04 deg (the 2-theta error)
    h.evaluate(`pickedPeaks = [{ tth: 30, d: 2.98, q: 0.11, height: 90 }, { tth: 30.02, d: 2.98, q: 0.11, height: 80 }, { tth: 40, d: 2.25, q: 0.2, height: 40 }]; updatePeakTable();`);
    // Away from its partner: applied (the old rule refused every edit of either peak).
    await h.edit(0, '29.99');
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [29.99, 30.02, 40]);
    await h.edit(1, '30.025');
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [29.99, 30.025, 40]);
    // Toward it: refused, list unchanged.
    let input = await h.edit(1, '30.0');
    assert.equal(input.value, '30.0250');
    assert.match(h.statuses.at(-1), /already listed at 29\.990/);
    // Onto it: refused.
    input = await h.edit(1, '29.99');
    assert.equal(input.value, '30.0250');
    // Into a different neighbour's duplicate distance: refused even though it moves away from its partner.
    input = await h.edit(1, '39.98');
    assert.equal(input.value, '30.0250');
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [29.99, 30.025, 40]);
    // Retyping the displayed (rounded) value of a peak is not a move toward its partner.
    h.evaluate(`pickedPeaks = [{ tth: 30, d: 2.98, q: 0.11, height: 90 }, { tth: 30.01234, d: 2.98, q: 0.11, height: 80 }]; updatePeakTable();`);
    await h.edit(1, '30.0123');
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [30, 30.0123]);
    // A peak just outside the duplicate distance moved just inside it, by less
    // than the last digit: refused, as every entry into it is.
    h.evaluate(`pickedPeaks = [{ tth: 30, d: 2.98, q: 0.11, height: 90 }, { tth: 30.04005, d: 2.98, q: 0.11, height: 80 }]; updatePeakTable();`);
    input = await h.edit(1, '30.03996');
    assert.equal(input.value, '30.0401');
    assert.deepEqual(h.value('pickedPeaks.map(p => p.tth)'), [30, 30.04005]);
});

test('Cmd+click adds a peak, a Ctrl+drag does not, and Ctrl+right-click keeps the zoom', async () => {
    const h = tableHarness();
    h.evaluate('pickedPeaks = []; ui.snapMode.value = "off";');
    await h.ui.chartCanvas.emit('click', { metaKey: true, clientX: 35 });
    assert.deepEqual(h.value('pickedPeaks.map(p => [p.tth, p.height])'), [[35, 500]]);
    await h.ui.chartCanvas.emit('pointerdown', { clientX: 10, clientY: 10 });
    await h.ui.chartCanvas.emit('click', { ctrlKey: true, clientX: 60, clientY: 10 });
    assert.equal(h.value('pickedPeaks.length'), 1, 'the click that ends a zoom box adds nothing');
    await h.ui.chartCanvas.emit('contextmenu', { ctrlKey: true });
    assert.equal(h.calls.resetZoom, undefined);
    await h.ui.chartCanvas.emit('contextmenu', {});
    assert.equal(h.calls.resetZoom, 1);
});

test('the panel divider follows pointer events and leaves the cursor the page state calls for', async () => {
    const h = harness();
    h.load('js/chart/interaction.js');
    const handle = h.document.getElementById('drag-handle');
    const panel = h.document.getElementById('controls-panel');
    // A run in progress: 'wait' after the drag.
    h.evaluate('isIndexing = true;');
    h.document.body.style.cursor = 'wait';
    await handle.emit('pointerdown', { button: 0, pointerId: 1 });
    assert.equal(h.document.body.style.cursor, 'col-resize');
    await handle.emit('pointermove', { clientX: 420, buttons: 1 });
    assert.equal(panel.style.width, '420px');
    // The run ends during the drag: its reset is overwritten by the drag cursor...
    h.evaluate('isIndexing = false;');
    await handle.emit('pointerup', {});
    // ...and the release must not put the stale 'wait' back.
    assert.equal(h.document.body.style.cursor, 'default');
    await handle.emit('lostpointercapture', {});   // fired after every release: harmless
    assert.equal(h.document.body.style.cursor, 'default');
    await handle.emit('pointermove', { clientX: 500, buttons: 1 });
    assert.equal(panel.style.width, '420px', 'no longer listening after the release');
    // A release lost outside the window: the next move without a button ends the drag.
    await handle.emit('pointerdown', { button: 0, pointerId: 2 });
    await handle.emit('pointermove', { clientX: 450, buttons: 1 });
    await handle.emit('pointermove', { clientX: 600, buttons: 0 });
    assert.equal(panel.style.width, '450px');
    assert.equal(h.document.body.style.cursor, 'default');
    await handle.emit('pointermove', { clientX: 500, buttons: 1 });
    assert.equal(panel.style.width, '450px', 'the drag ended');
    // So does a capture taken away.
    await handle.emit('pointerdown', { button: 0, pointerId: 3 });
    await handle.emit('lostpointercapture', {});
    await handle.emit('pointermove', { clientX: 480, buttons: 1 });
    assert.equal(panel.style.width, '450px');
});

test('the d axis starts at the first measured point, not at the floored slider minimum', () => {
    const h = harness();
    h.load('js/chart/axes.js');
    h.load('js/peaks/peak-controls.js');
    h.evaluate(`xAxisMode = 'd'; workingExperimentalData = { tth: [0.005, 1, 2], intensity: [1, 2, 3] };
        xrdChart = { options: { scales: { x: {}, y: {} } }, update() {} };
        ui.tthMinSlider.value = '0'; ui.tthMaxSlider.value = '2'; updatePlotRange();`);
    const lam = 1.54184;
    assert.ok(Math.abs(h.value('xrdChart.options.scales.x.max') - lam / (2 * Math.sin(0.005 * Math.PI / 360))) < 1e-6);
});

// ---- Test Space Group dialog ------------------------------------------------

function sgDialogHarness(mergedCount) {
    const h = harness();
    let scored = 0;
    Object.assign(h.context, {
        spaceGroupData: {}, getTthError: () => 0.04, getImpurityPeaks: () => 0, getMaxVolume: () => 5000,
        getSortedPeaks: (pk) => ({ q_obs: pk.map(p => p.q), original_indices: pk.map((_, i) => i), tth_obs_rad: pk.map(p => p.tth * Math.PI / 180),
            peaks_sorted_by_q: pk, tth_max_deg: Math.max(...pk.map(p => p.tth)) }),
        readNumberInput: () => 10, cellWithinPhysicalLimits: () => true,
        sgExtinctionClasses: () => [{ label: 'P' }, { label: 'I' }, { label: 'F' }],
        sgLatticeFrame: () => ({}),
        sgObservableMerge: (classes) => classes.slice(0, mergedCount),
        sgIntensityContext: () => ({}), sgWilsonContext: () => null,
        sgScoreClass: () => { scored++; return { label: 'x', score: 0, nHardEff: 0, mode: 'ls' }; },
    });
    h.load('js/dialogs/space-group-mc.js');
    h.evaluate(`pickedPeaks = Array.from({ length: 8 }, (_, i) => ({ tth: 20 + 5 * i, d: 1, q: 0.1 * (i + 1), height: 10 }));
        ui.tthMinSlider.value = '10'; ui.tthMaxSlider.value = '80';
        sgParent = { system: 'cubic', a: 5, b: 5, c: 5, alpha: 90, beta: 90, gamma: 90, volume: 125, m20: 30 };`);
    h.scored = () => scored;
    return h;
}

test('Test Space Group does not scan when every class predicts the same lines', async () => {
    const h = sgDialogHarness(1);
    await h.document.getElementById('sg-run').emit('click');
    assert.match(h.document.getElementById('sg-msg').textContent, /Nothing to test: .*all 3 extinction classes of the cubic system predict the same lines/);
    assert.equal(h.scored(), 0, 'no class refined');
    assert.equal(h.value('sgRunning'), false);
    assert.equal(h.value('sgRows.length'), 0);
    // The violations column sorts on the count it shows: after the impurity allowance.
    assert.ok(h.evaluate('SG_SORT.viol({ nHardEff: 0, hardViolations: 2 }) > SG_SORT.viol({ nHardEff: 1, hardViolations: 1 })'));
    assert.equal(h.evaluate('SG_SORT.viol({ hardViolations: 2 })'), -2, 'a row without the effective count falls back to the raw one');
});

// ---- Convert dialog -----------------------------------------------------------

function convertHarness() {
    const h = harness();
    h.document.querySelectorAll = () => [];
    const proto = Object.getPrototypeOf(h.document.getElementById('convert-results'));
    proto.replaceChildren = function (...children) {
        this.children = children;
        if (this.tagName === 'DIV' && children.every(c => c && 'value' in c && 'text' in c)) this.value = children.length ? children[0].value : '';
    };
    const id3 = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    const entries = [['016_01', 'P 2 2 2'], ['019_01', 'P 21 21 21'], ['062_01', 'P n m a']].map(([id, label]) =>
        ({ label, group: { crystal_system: 'orthorhombic', number: Number(id.slice(0, 3)) }, setting: { setting_id: id, hall: label, ops: [], centering: 'P' } }));
    Object.assign(h.context, {
        Option: class { constructor(text, value) { this.text = text; this.value = value; } },
        manualSG: { entries }, sgSettingAxesMatch: () => true, spaceGroupData: { rotations: [] }, defaultSimSetting: () => '',
        selectedSolution: { system: 'orthorhombic', a: 5, b: 6, c: 7 }, getVolumeTriclinic: () => 210,
        primitiveTransformByCentering: { A: id3, B: id3, C: id3, I: id3, F: id3, R: id3 },
        Subgroups: { enumerate: () => [{ kind: 't', index: 2, ops: [], B: [1, 0, 0, 0, 1, 0, 0, 0, 1], nrep: 0 }] },
        SGConvert: { transformCell: c => ({ ...c, alpha: 90, beta: 90, gamma: 90 }), formatBasis: () => 'a,b,c', signature: () => null,
            inv3: m => m, mul3: a => a, mulv: a => a, candidates: () => [],
            findTransforms: () => { throw new Error('transform search broke'); } },
    });
    const dlg = h.document.getElementById('convert-dialog');
    dlg.open = false;
    dlg.showModal = () => { dlg.open = true; };
    dlg.close = () => { dlg.open = false; dlg.emit('close'); };
    h.load('js/dialogs/convert.js');
    return h;
}

test('Convert: an error while naming subgroups ends the naming, says so, and leaves the rows usable', async () => {
    const h = convertHarness();
    h.evaluate('openConvertDialog()');
    await tick();
    assert.match(h.document.getElementById('convert-status').textContent, /The search stopped on an error \(transform search broke\); the rows found so far are listed\./);
    assert.equal(h.value('convertState.naming'), false);
    assert.equal(h.value('convertState.rows.length'), 1);
    h.evaluate('convertState.picked = 0; convertRender();');
    assert.equal(h.document.getElementById('convert-apply').disabled, false, 'Add as solution is usable again');
});

test('Convert: a filter re-runs the search only when the chosen group changes, once typing pauses, and never after closing', async () => {
    const h = convertHarness();
    h.evaluate('openConvertDialog(); var runs = 0; convertRun = () => { runs++; };');
    await tick();
    const type = async (id, text) => { const el = h.document.getElementById(id); el.value = text; await el.emit('input'); };
    // "from": the chosen group is always kept in the list, so typing changes nothing to search.
    for (const text of ['P', 'P2', 'P21']) await type('convert-from-filter', text);
    await tick(400);
    assert.equal(h.value('runs'), 0, 'the subgroup naming is not restarted per keystroke');
    // "to" in subgroup mode: no search to redo.
    h.evaluate(`convertEl('convert-to').value = ''`);
    await type('convert-to-filter', 'Pnma');
    await tick(400);
    assert.equal(h.value('runs'), 0);
    // "to" in the other mode: the change made by the first keystroke survives a second one that changes nothing.
    h.evaluate(`convertState.mode = 'other'; convertEl('convert-to').value = ''`);
    await type('convert-to-filter', 'P2');
    await type('convert-to-filter', 'P21');
    await tick(400);
    assert.equal(h.value('runs'), 1);
    // Closed with a re-run pending: nothing runs.
    h.evaluate(`convertEl('convert-to').value = ''`);
    await type('convert-to-filter', 'P');
    h.document.getElementById('convert-dialog').close();
    await tick(400);
    assert.equal(h.value('runs'), 1);
});

// ---- Refine MC --------------------------------------------------------------

test('Refine MC run twice on the same cell lists the identical child once', async () => {
    const h = harness();
    const parent = { system: 'cubic', a: 5, m20: 10, volume: 125 };
    h.context.parentCell = parent;
    h.evaluate(`
        var solutions = [parentCell], displayedSolutions = [parentCell], spaceGroupData = null, selected = null;
        var contextMenu = document.getElementById('context-menu');
        var ctxTargetSolution = () => parentCell, listedSolutions = () => solutions.slice();
        var monteCarloRefineCell = () => ({ system: 'cubic', a: 5.0012, volume: 125.09, m20: 20, m_all: 15, mcFrom: { m20: 10 } });
        var MC_NPAR = { cubic: 1 };
        var getSortedPeaks = () => ({ tth_max_deg: 60, q_obs: [], original_indices: [], tth_obs_rad: [], peaks_sorted_by_q: [] });
        var getImpurityPeaks = () => 0, getMaxVolume = () => 2000, getTthError = () => 0.04;
        var analyzeSystematicAbsences = () => null, applySolutionSelection = s => { selected = s; };
        pickedPeaks = [20, 25, 30, 35, 40].map(tth => ({ tth }));
        ui.tthMinSlider.value = '10'; ui.tthMaxSlider.value = '60';`);
    for (const [id, value, min, max] of [['mc-iterations', '200', '200', '20000'], ['mc-restarts', '1', '1', '20']]) {
        Object.assign(h.document.getElementById(id), { value, min, max });
    }
    const overlay = h.document.getElementById('mc-overlay');
    for (const id of ['mc-iterations', 'mc-restarts', 'mc-apply', 'mc-cancel']) overlay.appendChild(h.document.getElementById(id));
    h.load('js/dialogs/refine-mc.js');
    for (let run = 0; run < 2; run++) {
        await h.document.getElementById('ctx-mc').emit('click');
        await h.document.getElementById('mc-apply').emit('click');
        await tick(50);
    }
    assert.equal(h.value('solutions.length'), 2);
    assert.equal(h.evaluate('selected === solutions[0]'), true, 'the listed child is selected instead');
    assert.match(h.statuses.at(-1), /already listed/);
});

// ---- PDF report -------------------------------------------------------------

class FakePDF {
    constructor() {
        this.texts = []; this.pages = 1; this.saved = null;
        this.internal = { pageSize: { getWidth: () => 210, getHeight: () => 297 } };
        FakePDF.last = this;
    }
    text(t, x, y) { (Array.isArray(t) ? t : [t]).forEach(s => this.texts.push({ s: String(s), x, y, page: this.pages })); return this; }
    splitTextToSize(t) { return [String(t)]; }
    setFont() { return this; }
    setFontSize() { return this; }
    setTextColor() { return this; }
    setDrawColor() { return this; }
    line() { return this; }
    addPage() { this.pages++; return this; }
    getNumberOfPages() { return this.pages; }
    save(name) { this.saved = name; }
    getTextWidth(s) { return String(s).length * 1.7; }
    getImageProperties() { return { width: 1000, height: 600 }; }
    addImage() { return this; }
    all() { return this.texts.map(t => t.s).join('\n'); }
}

function reportHarness(solutionsList) {
    const h = harness();
    h.load('js/core/utils.js');
    h.load('js/peaks/peak-table.js');
    h.context.solutionsList = solutionsList;
    h.context.FakePDF = FakePDF;
    const dataset = () => ({ borderColor: 'x', backgroundColor: 'x' });
    const scale = () => ({ title: {}, ticks: {}, grid: {} });
    h.context.xrdChartStub = {
        data: { datasets: [dataset(), dataset(), dataset(), dataset(), dataset()] },
        options: { scales: { x: scale(), y: scale() } },
        $selectedPeakTth: 30, $snapTth: 31, seen: null,
        update() {},
        toBase64Image() { this.seen = [this.$selectedPeakTth, this.$snapTth]; return 'data:image/png;base64,'; }
    };
    h.evaluate(`
        var solutions = solutionsList, displayedSolutions = solutionsList.slice(), spaceGroupData = {};
        var APP_VERSION_LABEL = 'test', lastRunParameters = null, lastGpuRunSettings = null, lastSystemSearchStats = [], lastRunTotals = null;
        var getImpurityPeaks = () => 0, getMaxVolume = () => 2000, getTthError = () => 0.04, getActiveKa2Preset = () => null;
        var analyzeSystematicAbsences = () => { throw new Error('analysis failed'); };
        var solutionSGs = () => [], sgMarginSummary = () => ({ text: '' });
        var reduceToNiggliCell = () => { throw new Error('not needed here'); };
        var generateHKL_for_analysis = () => [], peakTthAtWavelength = p => p.tth;
        var ctxTargetSolution = () => null;
        xrdChart = xrdChartStub;
        window.jspdf = { jsPDF: FakePDF };
        window.location = { protocol: 'file:', href: 'file:///C:/Users/someone/brutus/index.html', origin: 'null', pathname: '/C:/Users/someone/brutus/index.html' };
        ui.wavelengthPreset.options = [{ text: 'Cu Ka' }]; ui.wavelengthPreset.selectedIndex = 0;
        ui.tthMinSlider.value = '10'; ui.tthMaxSlider.value = '60';
        pickedPeaks = [{ tth: 20, d: 4.4 }, { tth: 30, d: 2.98 }];
        loadedFileName = 'pattern.xy';`);
    h.load('js/report/pdf-report.js');
    return h;
}

test('a failing absence analysis no longer kills the report silently', async () => {
    const sol = { system: 'cubic', a: 5.4309, volume: 160.19, m20: 25, n_20: 12 };
    const h = reportHarness([sol]);
    await h.evaluate('generatePDFReport()');
    assert.equal(sol.analysis, null);
    assert.ok(FakePDF.last.saved, 'the report is saved');
});

test('the report hides a local path, labels with the reported solution, prints the volume esd and leaves the plot overlays out', async () => {
    const first = { system: 'cubic', a: 5, volume: 125, m20: 9, n_20: 20 };
    const sol = { system: 'cubic', a: 5.4309, volume: 160.1937, m20: 25, n_20: 12, errors: { s_a: 0.0002, s_V: 0.0177 } };
    const h = reportHarness([first, sol]);
    await h.evaluate('generatePDFReport(solutionsList[1])');
    const text = FakePDF.last.all();
    assert.ok(!/someone/.test(text), 'no user name from the file path');
    assert.match(text, /\(local copy\)/);
    assert.match(text, /^M\(12\)$/m, 'column label from the reported solution');
    assert.ok(!/^M\(20\)$/m.test(text));
    assert.match(text, /^160\.194\(18\)$/m, 'volume with its esd in the summary');
    assert.match(text, /^= 160\.194\(18\) A\^3$/m, 'and in the details');
    assert.deepEqual(h.context.xrdChartStub.seen, [undefined, undefined]);
    assert.equal(h.context.xrdChartStub.$selectedPeakTth, 30, 'restored afterwards');
    assert.equal(h.context.xrdChartStub.$snapTth, 31);
});

test('the report notices a peak list edited since the run even when the count is unchanged', async () => {
    const sol = { system: 'cubic', a: 5.4309, volume: 160.19, m20: 25, n_20: 12, analysis: null };
    const h = reportHarness([sol]);
    h.evaluate(`lastRunParameters = { wavelength: 1.54184, tthError: 0.04, tthMin: 10, tthMax: 60, impurityPeaks: 0,
        maxVolume: 2000, refineZero: false, ka2Stripped: null, peaksPicked: 2, peakList: peakListFingerprint() };`);
    await h.evaluate('generatePDFReport()');
    assert.ok(!/Changed since that run/.test(FakePDF.last.all()));
    h.evaluate('pickedPeaks[1].tth = 31;');
    await h.evaluate('generatePDFReport()');
    assert.match(FakePDF.last.all(), /positions or Ka2 flags edited/);
});

test('the report describes the peak list as it was when asked for, not as edited while it was being built', async () => {
    const sol = { system: 'cubic', a: 5.4309, volume: 160.19, m20: 25, n_20: 12, analysis: null };
    const h = reportHarness([sol]);
    h.evaluate(`lastRunParameters = { wavelength: 1.54184, tthError: 0.04, tthMin: 10, tthMax: 60, impurityPeaks: 0,
        maxVolume: 2000, refineZero: false, ka2Stripped: null, peaksPicked: 2, peakList: peakListFingerprint() };`);
    const pending = h.evaluate('generatePDFReport()');
    // A table edit lands while the report yields to paint "Generating...".
    h.evaluate(`pickedPeaks.push({ tth: 40, d: 2.25 }); pickedPeaks[0].tth = 21;`);
    await pending;
    assert.ok(!/Changed since that run/.test(FakePDF.last.all()), FakePDF.last.all().match(/Changed since[^\n]*/)?.[0]);
});

test('a hover left on the plot is not printed into the report figure', async () => {
    const sol = { system: 'cubic', a: 5.4309, volume: 160.19, m20: 25, n_20: 12, analysis: null };
    const h = reportHarness([sol]);
    h.evaluate(`
        xrdChartStub.active = [{ index: 3 }];
        xrdChartStub.tooltip = { active: [{ index: 3 }], setActiveElements(a) { this.active = a; } };
        xrdChartStub.setActiveElements = function (a) { this.active = a; };
        const capture = xrdChartStub.toBase64Image;
        xrdChartStub.toBase64Image = function () { this.hoverSeen = [this.active.length, this.tooltip.active.length]; return capture.call(this); };`);
    await h.evaluate('generatePDFReport()');
    assert.deepEqual(h.value('xrdChartStub.hoverSeen'), [0, 0]);
});

test('the report quotes hard violations after the impurity allowance, and an older project\'s raw count', async () => {
    const base = { system: 'cubic', a: 5.4309, volume: 160.19, m20: 25, n_20: 12, analysis: null, sgClass: 'P---', sgMargin: 5 };
    const evidence = { clean: 3, informative: 5, hardViolations: 2, softViolations: 1, unindexed: 0, pHat: 0.5, mode: 'mc' };
    const h = reportHarness([{ ...base, sgEvidence: { ...evidence, hardAfterAllowance: 0 } }]);
    await h.evaluate('generatePDFReport()');
    assert.match(FakePDF.last.all(), /Evidence: 3\/5 forbidden lines clean, 0 hard violation\(s\) \(2 more within the impurity allowance\) \(\+1 soft\)/);
    const old = reportHarness([{ ...base, sgEvidence: evidence }]);
    await old.evaluate('generatePDFReport()');
    assert.match(FakePDF.last.all(), /Evidence: 3\/5 forbidden lines clean, 2 hard violation\(s\) \(\+1 soft\)/);
});

test('a second report request while one is being generated is refused', async () => {
    const sol = { system: 'cubic', a: 5.4309, volume: 160.19, m20: 25, n_20: 12, analysis: null };
    const h = reportHarness([sol]);
    const first = h.evaluate('generatePDFReport()');
    await h.evaluate('generatePDFReport()');
    assert.match(h.statuses.at(-1), /already being generated/);
    await first;
    assert.ok(FakePDF.last.saved);
});
