// Run with: node --test tests/check_io_regressions.mjs
// Reading, loading and exporting patterns: the fixes of the I/O review.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

const read = file => readFileSync(new URL('../' + file, import.meta.url), 'utf8');
const plain = value => JSON.parse(JSON.stringify(value));

function harness(extra = {}) {
    let downloaded;
    const classes = () => { const set = new Set(); return { add: c => set.add(c), remove: c => set.delete(c), contains: c => set.has(c) }; };
    const node = () => ({ addEventListener() {}, click() {}, classList: classes(), style: {} });
    const statuses = [];
    const context = vm.createContext({
        console, Blob, TextDecoder, setTimeout: fn => fn(), performance,
        document: { getElementById: node, createElement: node, addEventListener() {}, body: { appendChild() {}, removeChild() {} } },
        URL: { createObjectURL: blob => { downloaded = blob; return 'blob:test'; }, revokeObjectURL() {} },
        ui: { wavelengthPreset: { value: 'custom' }, stripKa2Checkbox: { checked: false, addEventListener() {} },
            tthMinSlider: { value: '0' }, tthMaxSlider: { value: '180' } },
        WAVELENGTH_PRESETS: { Cu: { ka1: 1.54056, ka2: 1.54439, ka_avg: 1.54184, ratio: 0.497 } },
        getWavelength: () => 1.54056,
        solutionSGs: sol => sol.spaceGroups || [],
        fullExperimentalData: { tth: [10, 11], intensity: [100, 200] },
        loadedFileName: 'test.xy', showStatus: (message, type) => statuses.push({ message, type }), window: {},
        ...extra
    });
    const load = file => vm.runInContext(read(file), context, { filename: file });
    load('js/crystallography/limits.js');
    load('js/core/utils.js');
    for (const file of ['fullprof', 'generic', 'xml-utils', 'bruker-xml', 'xrdml', 'rigaku-ras', 'gsas', 'uxd', 'philips-udf', 'pdcif', 'detect']) load(`js/parsers/${file}.js`);
    return { call: name => vm.runInContext(name, context), load, context, statuses, downloaded: () => downloaded, node, classes };
}

test('UTF-16 files are decoded by their byte-order mark', () => {
    const h = harness();
    const decode = h.call('decodePatternBytes');
    const body = '10 100\r\n10.02 200\r\n';
    const le = Buffer.concat([Buffer.from([0xFF, 0xFE]), Buffer.from(body, 'utf16le')]);
    const be = Buffer.from(le); for (let i = 0; i < be.length; i += 2) [be[i], be[i + 1]] = [be[i + 1], be[i]];
    assert.equal(decode(le), body);
    assert.equal(decode(be), body);
    assert.equal(decode(Buffer.concat([Buffer.from([0xEF, 0xBB, 0xBF]), Buffer.from(body)])), body);
    assert.deepEqual(plain(h.call('detectAndParseFile')('u.xy', decode(le)).tth), [10, 10.02]);
});

test('generic reader: Infinity is not data, and letter-free date headers are not points', () => {
    const parse = harness().call('parseDataFile');
    const inf = plain(parse('10 100\n10.02 Infinity\n10.04 300\n10.06 1e999\n10.08 500\n', 'a.xy'));
    assert.deepEqual(inf.tth, [10, 10.04, 10.08]);
    for (const header of ['15.01.2024 10:30', '2024-01-15 10:30:00']) {
        assert.deepEqual(plain(parse(`${header}\n5 100\n5.02 200\n`, 'a.xy')).tth, [5, 5.02], header);
    }
    // Ordinary data, exponents and decimal commas still start the data at once.
    assert.deepEqual(plain(parse('1.0e+01 2.3e+03\n1.002e+01 2.4e+03\n', 'a.xy')).tth, [10, 10.02]);
    assert.deepEqual(plain(parse('10,02 1234,5\n10,04 1250,5\n', 'a.xy')).tth, [10.02, 10.04]);
});

test('generic header wavelengths: decimal commas, "nanometers", and a hint for unitless nm', () => {
    const h = harness({ nearestPresetLine: wl => Math.abs(wl - 1.54056) < 3e-4 ? { element: 'Cu', line: 'ka1' } : null });
    const parse = h.call('parseDataFile');
    const get = header => plain(parse(header + '\n10 1\n11 2\n', 'a.xy'));
    assert.equal(get('# wavelength = 1,5406').radiation.single, 1.5406);
    assert.equal(get('# wavelength 0.15406 nanometers').radiation.single, 1.5406);
    const unitless = get('# Wavelength 0.15406');
    assert.equal(unitless.radiation.single, 0.15406);
    assert.match(unitless.notes.join(' '), /If it is in nm, set 1\.54060 Å/);
    assert.equal(get('# Wavelength 0.15406 nm').notes, undefined);
    assert.equal(get('# Wavelength 0.4959').notes, undefined);
});

test('a multi-column table under a start/step/end line is not FullProf, a packed file still is', () => {
    const detect = harness().call('detectAndParseFile');
    const table = plain(detect('a.csv', '10.0, 0.02, 10.1\n10.00,123.4,120.1,50.2\n10.02,124.4,121.1,50.2\n10.04,125.4,122.1,50.2\n10.06,126.4,123.1,50.2\n'));
    assert.deepEqual(table.intensity.slice(1), [123.4, 124.4, 125.4, 126.4]);
    // Genuine packed counts, including steadily rising ones, stay FullProf.
    const rising = Array.from({ length: 4 }, (_, j) => [0, 1, 2, 3].map(k => 100 + 10 * (4 * j + k)).join(' ')).join('\n');
    const packed = plain(detect('a.dat', `10.0 0.5 30\n${rising}\n`));
    assert.equal(packed.tth.length, 16);
    assert.deepEqual(packed.intensity.slice(0, 5), [100, 110, 120, 130, 140]);
    assert.deepEqual(plain(detect('fap.xra', read('test_files/FAP.XRA'))).tth.length, 5753);
});

test('GSAS wavelength comes from the header, not from a comment after the data', () => {
    const parse = harness().call('parseGsasFile');
    const r = parse('Wavelength 0.4959 sample\nBANK 1 3 3 CONST 1000 2 0 0 FXYE\n1000 100 10\n1002 200 14\n1004 300 17\n# wavelength 1.5406 calibration\n');
    assert.equal(r.wavelength, 0.4959);
    assert.equal(parse('title\nBANK 1 2 2 CONST 1000 2 0 0 FXY\n1000 1\n1002 2\n# wavelength 1.5406\n').wavelength, null);
});

test('a pdCIF range given by min and max needs no increment', () => {
    const parse = harness().call('parsePdCifFile');
    const r = plain(parse('data_x\n_pd_meas_2theta_range_min 10\n_pd_meas_2theta_range_max 11\nloop_\n_pd_meas_counts_total\n1\n2\n3\n'));
    assert.deepEqual(r.tth, [10, 10.5, 11]);
    assert.deepEqual(r.intensity, [1, 2, 3]);
});

test('exports keep the loaded precision and a GSAS file reads back whatever its length', () => {
    const h = harness();
    h.load('js/data/export.js');
    const build = h.call('buildExportContent'), detect = h.call('detectAndParseFile'), irregular = h.call('patternStepIsIrregular');
    const tth = Array.from({ length: 400 }, (_, i) => Number((5 + i * 0.0131303).toFixed(6)));
    const intensity = tth.map((t, i) => Number((1e-4 * (1 + Math.sin(i)) + 1e-7).toPrecision(10)));
    assert.equal(irregular({ tth, intensity }), false);
    for (const fmt of ['xy', 'csv', 'dat']) {
        const out = build(fmt, { tth, intensity });
        const back = plain(detect('x.' + out.ext, out.text));
        assert.deepEqual(back.tth, tth, fmt);
        assert.deepEqual(back.intensity, intensity, fmt);
        assert.equal(irregular(back), false, fmt);
    }
    const uneven = build('gsas', { tth: [10, 10.02, 10.05, 10.07], intensity: [1, 2, 3, 4] });
    assert.equal(uneven.ext, 'fxye');
    assert.match(uneven.text, /FXYE/);
    const single = build('gsas', { tth: [10], intensity: [100] });
    assert.deepEqual(plain(detect('s.' + single.ext, single.text)), { tth: [10], intensity: [100], wavelength: null });
    assert.match(build('xrdml', { tth: [10, 11], intensity: [1.234567e-7, 2] }).text, /<intensities unit="counts">1\.234567e-7 2<\/intensities>/);
});

test('the save dialog names the doublet it will write', () => {
    const h = harness();
    h.context.ui = { ...h.context.ui, wavelengthPreset: { value: 'Cu_avg' }, saveFormatSelect: { value: 'xrdml', addEventListener() {} },
        saveMenuConfirm: { addEventListener() {} }, saveMenuMsg: {} };
    h.context.workingExperimentalData = { tth: [10, 11, 12], intensity: [1, 2, 3] };
    h.context.visibleTthRange = () => null;
    h.load('js/data/export.js');
    h.call('updateSaveInfo')();
    assert.match(h.context.ui.saveMenuMsg.innerHTML, /Kα1 1\.54056 Å, Kα2 1\.54439 Å, ratio 0\.497/);
    h.context.ui.wavelengthPreset.value = 'custom';
    h.call('updateSaveInfo')();
    assert.match(h.context.ui.saveMenuMsg.innerHTML, /wavelength box \(1\.54056 Å\)/);
});

test('pdCIF export quotes a value by the quote it lacks and gives the volume its s.u.', async () => {
    const h = harness();
    h.load('js/data/export.js');
    h.load('js/report/pdcif-export.js');
    const generate = h.call('generatePdCIF');
    const solution = { a: 5, b: 5, c: 5, volume: 125, errors: { s_a: 0.0002, s_V: 0.0150 }, simSG: 'x',
        spaceGroups: [{ symbol: "P 3 2'", number: 149, hall: 'P 3 2"', label: 'P 3 1 2', setting_id: 'x' }] };
    generate(solution);
    const text = await h.downloaded().text();
    assert.match(text, /_space_group_name_H-M_alt\s+"P 3 2'"/);
    assert.match(text, /_space_group_name_Hall\s+'P 3 2"'/);
    assert.match(text, /_cell_volume\s+125\.000\(15\)/);
    delete solution.errors.s_V;
    generate(solution);
    assert.match(await h.downloaded().text(), /_cell_volume\s+125\.000\n/);
});

test('pdCIF: a status line that says "the file records that" is true whichever way the group was chosen', async () => {
    const h = harness();
    h.load('js/data/export.js');
    h.load('js/crystallography/sg-score.js');
    h.load('js/report/pdcif-export.js');
    const generate = h.call('generatePdCIF');
    const chosen = { symbol: 'P 21/c', number: 14, hall: '-P 2ybc', label: 'P 1 21/c 1', setting_id: 'x' };
    const cases = [
        // [description, solution extras, note expected in the file, status expected]
        ['chosen group, MC not decisive', { spaceGroups: [chosen], simSG: 'x', sgClass: 'P 1 21/c 1', sgMargin: 1.0 }, /# NOT DECISIVE: only 1\.0 nats ahead/, /NOT decisive/],
        ['chosen group, MC with no margin', { spaceGroups: [chosen], simSG: 'x', sgClass: 'P 1 21/c 1', sgMargin: null }, /# NOT DECISIVE: no other surviving class/, /NOT decisive/],
        ['chosen group, MC decisive', { spaceGroups: [chosen], simSG: 'x', sgClass: 'P 1 21/c 1', sgMargin: 5 }, /# Margin over the runner-up: 5\.0 nats \(decisive\)/, null],
        ['chosen group, MC sole survivor', { spaceGroups: [chosen], simSG: 'x', sgClass: 'P 1 21/c 1', sgMargin: Infinity }, null, null],
        ['chosen group, no MC', { spaceGroups: [chosen], simSG: 'x' }, null, null],
        ['MC class only, falsified', { sgClass: 'P 1 21/c 1', sgMembers: ['P2_1/c (14)'], sgMargin: -Infinity }, /# NOT DECISIVE: ruled out/, /NOT decisive/],
        ['MC class only, no margin', { sgClass: 'P 1 21/c 1', sgMembers: ['P2_1/c (14)'], sgMargin: null }, /# NOT DECISIVE: no other surviving class/, /NOT decisive/],
    ];
    for (const [what, extra, note, status] of cases) {
        h.statuses.length = 0;
        generate({ a: 5, b: 6, c: 7, beta: 100, volume: 200, system: 'monoclinic', ...extra });
        const text = await h.downloaded().text();
        const notDecisive = /NOT DECISIVE/.test(text);
        if (note) assert.match(text, note, what); else assert.ok(!notDecisive && !/Margin over/.test(text), what);
        const said = h.statuses.map(s => s.message).join(' | ');
        if (status) {
            assert.match(said, status, what);
            assert.ok(notDecisive, `${what}: the status says the file records it, so the file must`);
        } else assert.ok(!/NOT decisive/.test(said), what);
    }
});

test('Ka2 stripping keeps patterns recorded in small units', () => {
    const h = harness();
    h.load('js/data/kalpha2-strip.js');
    const tth = Array.from({ length: 200 }, (_, i) => 20 + i * 0.01);
    const out = h.call('stripZhang')(tth, tth.map(() => 3e-7), 1.54056, 1.54439, 0.497);
    assert.ok(out.every(v => v > 1.9e-7 && v < 2.1e-7), 'a flat 3e-7 background strips to 3e-7/(1+r), not to zero');
});

// file-load.js against stubs of what it calls.
function loader() {
    const h = harness();
    const listeners = {};
    const element = () => ({ addEventListener(type, fn) { listeners[type] = fn; }, classList: h.classes(), style: {}, value: '' });
    Object.assign(h.context, {
        isIndexing: false, fileLoadToken: 0, xrdChart: { resetZoom() {} }, loadedFileName: '', loadedFileMeta: null,
        fullExperimentalData: { tth: [1, 2, 3], intensity: [7, 8, 9] },
        renderFileChip() {}, resetSessionState() {}, updateWorkingData() {}, setExperimentalTrace() {}, setupTthSliders() {},
        findPeaks() {}, classifyFileWavelength: () => ({ wavelength: null, presetMatch: null }),
    });
    h.context.ui = { ...h.context.ui, fileInput: element(), fileInputLabel: element(), wavelength: { value: '' }, placeholder: element(),
        resultsContainer: element(), peakControls: element(), indexingControls: element() };
    h.load('js/data/file-load.js');
    h.select = (name, content, extra = {}) => listeners.change({ target: { files: [{ name, size: 100,
        text: typeof content === 'function' ? content : async () => content, ...extra }] } });
    return h;
}

test('the loader skips bad points instead of stopping, keeps small intensities, and says what it dropped last', async () => {
    const h = loader();
    await h.select('a.xy', '10 0\n10.02 1.234567e-7\n10.04 NaN\n10.06 200\n200 5\n10.08 300\n10.10 0\n10.12 0\n');
    assert.deepEqual(plain(h.context.fullExperimentalData), { tth: [10, 10.02, 10.06, 10.08], intensity: [0, 1.234567e-7, 200, 300] });
    const last = h.statuses.at(-1).message;
    assert.match(last, /1 point outside 0–180° 2θ was skipped/);
    assert.match(last, /2 trailing zero-intensity points were trimmed/);
    // A reader that lets a non-finite value through (UDF takes "Infinity"):
    // that point goes, the points after it stay.
    await h.select('a.udf', 'DataAngleRange,10.0,12.0,/\nScanStepSize,0.5,/\nRawScan\n1,Infinity,3,4,5\n');
    assert.deepEqual(plain(h.context.fullExperimentalData), { tth: [10, 11, 11.5, 12], intensity: [1, 3, 4, 5] });
    assert.match(h.statuses.at(-1).message, /1 point with a non-numeric \(NaN\/Inf\) value was skipped/);
});

test('a file with too few points, or read while a run started, replaces nothing', async () => {
    const h = loader();
    await h.select('two.xy', '10 1\n11 2\n');
    assert.equal(h.context.loadedFileName, '');
    assert.match(h.statuses.at(-1).message, /only 2 valid points/);
    let finish;
    const pending = h.select('slow.xy', () => new Promise(resolve => { finish = resolve; }));
    h.context.isIndexing = true;
    finish('10 1\n11 2\n12 3\n');
    await pending;
    assert.equal(h.context.loadedFileName, '');
    assert.match(h.statuses.at(-1).message, /indexing run started/);
    h.context.isIndexing = false;
    // A file refused for its size does not cancel a read still in progress.
    const inFlight = h.select('ok.xy', () => new Promise(resolve => { finish = resolve; }));
    await h.select('huge.xy', '', { size: 1e12 });
    finish('10 1\n11 2\n12 3\n');
    await inFlight;
    assert.equal(h.context.loadedFileName, 'ok.xy');
});

test('the loader decodes a UTF-16 file that Blob.text() read as UTF-8', async () => {
    const h = loader();
    const bytes = Buffer.concat([Buffer.from([0xFF, 0xFE]), Buffer.from('10 1\r\n11 2\r\n12 3\r\n', 'utf16le')]);
    await h.select('u16.txt', new TextDecoder('utf-8').decode(bytes), { arrayBuffer: async () => bytes });
    assert.deepEqual(plain(h.context.fullExperimentalData.tth), [10, 11, 12]);
});
