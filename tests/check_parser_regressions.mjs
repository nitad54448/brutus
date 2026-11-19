// Run with: node --test tests/check_parser_regressions.mjs
import assert from 'node:assert/strict';
import { readFileSync, readdirSync } from 'node:fs';
import test from 'node:test';
import vm from 'node:vm';

function harness() {
    let downloaded;
    const node = () => ({ addEventListener() {}, click() {}, classList: { contains: () => false } });
    const context = vm.createContext({
        console, Blob, setTimeout: fn => fn(),
        document: { getElementById: node, createElement: node, addEventListener() {}, body: { appendChild() {}, removeChild() {} } },
        URL: { createObjectURL: blob => { downloaded = blob; return 'blob:test'; }, revokeObjectURL() {} },
        ui: { wavelengthPreset: { value: 'custom' }, stripKa2Checkbox: { checked: false },
            tthMinSlider: { value: '0' }, tthMaxSlider: { value: '180' } },
        WAVELENGTH_PRESETS: {}, getWavelength: () => 1.54056,
        solutionSGs: sol => sol.spaceGroups || [],
        fullExperimentalData: { tth: [10, 11], intensity: [100, 200] },
        loadedFileName: 'test.xy', showStatus() {}, window: {}
    });
    const load = file => vm.runInContext(readFileSync(new URL('../' + file, import.meta.url), 'utf8'), context, { filename: file });
    load('js/crystallography/limits.js');
    load('js/core/utils.js');
    for (const file of ['fullprof', 'generic', 'xml-utils', 'bruker-xml', 'xrdml', 'rigaku-ras', 'gsas', 'uxd', 'philips-udf', 'pdcif', 'detect']) load(`js/parsers/${file}.js`);
    load('js/data/export.js');
    load('js/report/pdcif-export.js');
    return { call: name => vm.runInContext(name, context), downloaded: () => downloaded };
}
const plain = result => JSON.parse(JSON.stringify(result));
const h = harness();
const parseCif = h.call('parsePdCifFile');
const cifHeader = 'data_test\nloop_\n_pd_meas_2theta_scan\n_pd_meas_intensity_total\n';

test('RAS preserves stored intensities and reports non-unit attenuation factors like GSAS-II', () => {
    const parse = h.call('parseRigakuRasFile');
    const result = plain(parse('*RAS_INT_START\n10 100 1\n11 200 8.3\n12 50 0\n*RAS_INT_END'));
    assert.deepEqual(result.intensity, [100, 200, 50]);
    assert.match(result.notes.join(' '), /stored intensities were preserved/);
    assert.equal(parse('*RAS_INT_START\n10 100 1\n11 200 1\n*RAS_INT_END').notes, undefined);
});

test('pdCIF inline comments preserve loop columns and quoted hashes remain values', () => {
    const result = parseCif(cifHeader + '10 100 # first point\n11 200\n12 300\n13 400\n');
    assert.deepEqual(plain(result.tth), [10, 11, 12, 13]);
    assert.deepEqual(plain(result.intensity), [100, 200, 300, 400]);
    const quoted = parseCif("data_test\n_audit_note 'a # literal comment'\nloop_\n_label\n_pd_meas_2theta_scan\n_pd_meas_intensity_total\n'#one' 10 100\n'_two' 11 200\n'loop_' 12 300\n");
    assert.deepEqual(plain(quoted.tth), [10, 11, 12]);
    assert.deepEqual(plain(quoted.intensity), [100, 200, 300]);
});

test('pdCIF scalar values can follow tags on later lines and text fields do not shift loops', () => {
    const result = parseCif('data_test\n_note\n;A multiline\ncomment # literal\n;\n_pd_meas_2theta_range_min\n10\n_pd_meas_2theta_range_inc # inline comment\n0.5\n_diffrn_radiation_wavelength\n1.54056\nloop_\n_pd_meas_intensity_total\n100\n200\n300\n');
    assert.deepEqual(plain(result.tth), [10, 10.5, 11]);
    assert.equal(result.radiation.single, 1.54056);
    assert.throws(() => parseCif(cifHeader + '10 100\n11\n'), /incomplete data loop row/i);
});

test('pdCIF wavelength weights stay paired when a wavelength is missing', () => {
    const result = parseCif(cifHeader + '10 100\n11 200\nloop_\n_diffrn_radiation_wavelength\n_diffrn_radiation_wavelength_wt\n? 999\n1.54056 1\n1.54439 0.5\n');
    assert.equal(result.radiation.ratio, 0.5);
});

test('UXD rejects invalid channels and incomplete pairs instead of shifting data', () => {
    const parse = h.call('parseUxdFile');
    assert.throws(() => parse('_START=10\n_STEPSIZE=0.02\n_COUNTS\n100 NaN 300 400\n'), /invalid numeric data on line 4/i);
    assert.throws(() => parse('_2THETACOUNTS\n10 100 10.02 NaN 10.04 300\n'), /invalid numeric data/i);
    assert.throws(() => parse('_2THETACOUNTS\n10 100 10.02\n'), /incomplete angle\/intensity pair/i);
    const result = parse('_START=10\n_STEPSIZE=0.02\n_COUNTS\n100 200 300\n');
    assert.deepEqual(plain(result.tth), [10, 10.02, 10.04]);
    assert.deepEqual(plain(result.intensity), [100, 200, 300]);
});

test('recognized unsupported files never fall back to generic two-column data', () => {
    const detect = h.call('detectAndParseFile');
    assert.throws(() => detect('tof.gsa', 'BANK 1 3 3 TOF 1000 50 0 0 FXYE\n1000 100 10\n1050 200 14\n1100 300 17\n'), /not supported/i);
    assert.throws(() => detect('broken.uxd', '_START=10\n_STEPSIZE=0.02\n_COUNTS\n100 NaN 300\n'), /invalid numeric/i);
    assert.deepEqual(plain(detect('ordinary.xy', '10 100\n11 200\n12 300\n').tth), [10, 11, 12]);
    assert.deepEqual(plain(detect('fullprof.dat', '!COMM Test scan\n10 0.5 12\n100 200 300 400 500\n').tth), [10, 10.5, 11, 11.5, 12]);
});

test('bundled UXD fixtures continue to load through format detection', () => {
    const detect = h.call('detectAndParseFile');
    for (const filename of readdirSync(new URL('../test_files/', import.meta.url)).filter(file => /\.uxd$/i.test(file))) {
        const result = detect(filename, readFileSync(new URL('../test_files/' + filename, import.meta.url), 'utf8'));
        assert.ok(result.tth.length > 0, filename);
        assert.equal(result.tth.length, result.intensity.length, filename);
    }
});

test('irregular UXD and GSAS exports round-trip explicit angles without moving intensities', () => {
    const build = h.call('buildExportContent');
    const pattern = { tth: [10, 11, 30], intensity: [100, 200, 300] };
    for (const [format, parser] of [['uxd', 'parseUxdFile'], ['gsas', 'parseGsasFile']]) {
        const result = h.call(parser)(build(format, pattern).text);
        assert.deepEqual(plain(result.tth), pattern.tth, format);
        assert.deepEqual(plain(result.intensity), pattern.intensity, format);
    }
    const xml = build('xrdml', pattern).text;
    assert.match(xml, /<listPositions>10 11 30<\/listPositions>/);
    // Bruker RawData XML carries a 2θ per row: an uneven scan is written as it is.
    assert.match(build('brukerxml', pattern).text, /<Datum>1,1,30,15,300<\/Datum>/);
    const preciseGrid = { tth: Array.from({ length: 1001 }, (_, i) => 10 + i * 0.013130312345), intensity: Array(1001).fill(100) };
    const preciseResult = h.call('parseGsasFile')(build('gsas', preciseGrid).text);
    assert.ok(preciseResult.tth.every((angle, i) => Math.abs(angle - preciseGrid.tth[i]) < 1e-12));
});

test('pdCIF Hall, name and number all belong to the chosen group', async () => {
    const generate = h.call('generatePdCIF');
    const solution = { a: 5, b: 5, c: 5, volume: 125, sgHall: '-P 2ybc', simSG: '001_01',
        spaceGroups: [{ symbol: 'P 1', number: 1, hall: 'P 1', label: 'P 1', setting_id: '001_01' }] };
    generate(solution);
    let text = await h.downloaded().text();
    assert.match(text, /_space_group_name_H-M_alt\s+'P 1'/);
    assert.match(text, /_space_group_IT_number\s+1\b/);
    assert.match(text, /_space_group_name_Hall\s+'P 1'/);
    solution.spaceGroups[0].hall = '';
    generate(solution);
    text = await h.downloaded().text();
    assert.doesNotMatch(text, /_space_group_name_Hall/);
    assert.doesNotMatch(text, /-P 2ybc/);
});

test('a header cannot turn a comma-separated file into decimal commas', () => {
    const parse = h.call('parseDataFile');
    for (const header of ['# Sample: quartz, run 3; operator AB', 'Sample quartz, batch 2; rerun', '# 10,5 200 note']) {
        assert.deepEqual(plain(parse(header + '\n11,120\n12,340\n13,560\n', 't.csv')).tth, [11, 12, 13]);
        assert.deepEqual(plain(parse(header + '\n10.5,100\n11,120\n11.5,150\n12,180\n', 't.csv')).tth, [10.5, 11, 11.5, 12]);
    }
    // Real decimal commas, in data rows, are still recognised file-wide.
    const eu = plain(parse('# Sample: quartz\n10,02 1234,5\n11 1250,5\n12,04 1300\n', 't.csv'));
    assert.deepEqual(eu.tth, [10.02, 11, 12.04]);
    assert.deepEqual(eu.intensity, [1234.5, 1250.5, 1300]);
});

test('header wavelengths honour their unit', () => {
    const parse = h.call('parseDataFile');
    const wl = header => plain(parse(header + '\n10 1\n11 2\n', 'a.xy')).radiation?.single;
    assert.equal(wl('# wavelength = 0.15406 nm'), 1.5406);
    assert.equal(wl('# wavelength (nm): 0.15406'), 1.5406);
    assert.equal(wl('# Lambda(A) 1.5406'), 1.5406);
    assert.equal(wl('# wavelength 0.79764'), 0.79764);
});

test('a reader that leaves data out says so in notes', () => {
    const ras = plain(h.call('parseRigakuRasFile')('*HW_XG_WAVE_LENGTH_ALPHA1 "1.5406"\n*RAS_INT_START\n10 1 1\n11 2 1\n*RAS_INT_END\n' +
        '*HW_XG_WAVE_LENGTH_ALPHA1 "0.7093"\n*RAS_INT_START\n20 3 1\n21 4 1\n*RAS_INT_END\n'));
    assert.deepEqual(ras.tth, [10, 11]);
    assert.equal(ras.radiation.ka1, 1.5406);
    assert.match(ras.notes.join(' '), /2 scans; only the first/);

    const uxd = plain(h.call('parseUxdFile')('_START=10\n_STEPSIZE=0.5\n_COUNTS\n1 2 3\n_START=20\n_COUNTS\n4 5 6\n'));
    assert.deepEqual(uxd.intensity, [1, 2, 3]);
    assert.match(uxd.notes.join(' '), /range 2 of 2 has no _START or _STEPSIZE/);

    const gsas = plain(h.call('parseGsasFile')('t\nBANK 1 2 1 CONST 1000 10 0 0 FXY\n1000 5\n1010 6\nBANK 2 1 1 CONST 1000 10 0 0 FXY\n1000 7\n'));
    assert.deepEqual(gsas.intensity, [5, 6]);
    assert.match(gsas.notes.join(' '), /2 banks; only the first/);

    const fullprof = plain(h.call('parseFullProfDatFile')('10 1 20\n1 2 3 4\n5 6 7 8\n'));
    assert.match(fullprof.notes.join(' '), /declares 11 points/);
});

test('line endings, titled FullProf headers and commented UXD files do not derail format detection', () => {
    const detect = h.call('detectAndParseFile');
    // CR-only line endings used to make the whole file one line: a one-point pattern.
    const cr = plain(detect('old-mac.xy', '10 100\r10.02 110\r10.04 120\r'));
    assert.deepEqual(cr.tth, [10, 10.02, 10.04]);
    assert.deepEqual(cr.intensity, [100, 110, 120]);
    // DBWS / FullProf style: the start-step-end triple followed by a title.
    const counts = Array.from({ length: 10 }, (_, k) => 100 + 10 * k).join(' ');
    const titled = plain(detect('titled.dat', `10.000 0.025 10.225 CPD RRRR PbSO4 Cu Ka X-ray data\n${counts}\n`));
    assert.equal(titled.tth.length, 10);
    assert.ok(Math.abs(titled.tth[9] - 10.225) < 1e-9);
    assert.deepEqual(titled.intensity.slice(0, 3), [100, 110, 120]);
    // A four-number first row is data, not a header with a title.
    const twoColumn = plain(detect('plain.dat', '10 0.02 80 5\n11 0.03 81 6\n'));
    assert.notEqual(twoColumn.tth.length, 10);
    // A UXD file is one whatever it is called, and it may open with a ';' comment.
    const uxd = plain(detect('converted.txt', '; comment\n_FILEVERSION=2\n_STEPSIZE=0.02\n_START=10\n_COUNTS\n100 110 120\n'));
    assert.deepEqual(uxd.tth, [10, 10.02, 10.04]);
});

test('a pdCIF with several data blocks keeps each pattern on its own axis and says there are more', () => {
    const two = plain(parseCif('data_a\n_pd_meas_2theta_range_min 5\n_pd_meas_2theta_range_inc 0.01\nloop_\n_pd_proc_intensity_net\n1\n2\n3\n' +
        'data_b\n_pd_meas_2theta_range_min 50\n_pd_meas_2theta_range_inc 0.05\n_diffrn_radiation_wavelength 0.7093\nloop_\n_pd_meas_counts_total\n7\n8\n9\n'));
    assert.deepEqual(two.tth, [5, 5.01, 5.02]);
    assert.deepEqual(two.intensity, [1, 2, 3]);
    assert.match(two.notes.join(' '), /2 patterns/);
    // The doublet is the two strongest lines, not the two shortest: a K-beta entry is not K-alpha1.
    const kbeta = plain(parseCif('data_x\nloop_\n_diffrn_radiation_wavelength\n_diffrn_radiation_wavelength_wt\n1.540562 1.0\n1.544390 0.5\n1.392220 0.01\n' +
        'loop_\n_pd_meas_2theta_scan\n_pd_meas_counts_total\n10 100\n10.02 110\n'));
    assert.equal(kbeta.radiation.ka1, 1.540562);
    assert.equal(kbeta.radiation.ka2, 1.54439);
    assert.equal(kbeta.radiation.ratio, 0.5);
});

test('the generic reader returns its format warnings as notes', () => {
    const parse = h.call('parseDataFile');
    const rows = Array.from({ length: 60 }, (_, k) => `${(k * 7.5).toFixed(2)} ${100 + k}`).join('\n');
    const odd = plain(parse(rows, 'steps.xy'));
    assert.match((odd.notes || []).join(' '), /step outside the usual/);
    const fine = plain(parse(Array.from({ length: 60 }, (_, k) => `${(10 + k * 0.02).toFixed(2)} ${100 + k}`).join('\n'), 'fine.xy'));
    assert.equal(fine.notes, undefined);
});

test('a GSAS export keeps large counts, and binary Philips files are refused by name', () => {
    const build = h.call('buildExportContent');
    const pattern = { tth: [10, 10.02, 10.04, 10.06], intensity: [12345678, 98765432, 5, 1234567] };
    const back = h.call('parseGsasFile')(build('gsas', pattern).text);
    assert.deepEqual(plain(back.intensity), pattern.intensity);
    const detect = h.call('detectAndParseFile');
    assert.throws(() => detect('scan.rd', '\u0000\u0001binary'), /binary/);
    assert.throws(() => detect('scan.sd', 'whatever'), /\.udf/);
});
