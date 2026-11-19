// Systematic-absence analysis on ideal patterns of known space groups.
// Run: node --test tests/check_absences.mjs
//
// determineCentering, detectExtinctions, rankSpaceGroups and countViolations
// had no test at all, and a change to how exactly coincident reflections are
// counted once removed the n-glide rules of Pn-3m on large cubic cells with
// nothing to notice it. Each case synthesises the peak list of a setting from
// its own operators (every allowed line, none of the forbidden ones) and asks
// the analysis what it sees:
//   - the right lattice centring;
//   - no hard violation for the true setting, and no detected rule it cannot explain;
//   - the reflection conditions that characterise the group, where listed;
//   - the same answer when the whole pattern is shifted and the shift is
//     declared as the zero correction.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8');
const LAMBDA = 1.5406, TOLERANCE = 0.03;

function science() {
    const context = vm.createContext({ console: { log() {}, warn() {}, error() {}, debug() {} }, URL });
    const manifest = read('js/crystallography/manifest.js');
    for (const match of manifest.matchAll(/^\s*'([^']+\.js)',\s*$/gm)) {
        const file = 'js/crystallography/' + match[1];
        vm.runInContext(read(file), context, { filename: file });
    }
    const db = JSON.parse(read('sg_ops.json'));
    const get = name => vm.runInContext(name, context);
    get('sgEnsureDatabase')(db);
    return { db, get };
}
const env = science();
const settingOf = id => {
    for (const group of Object.values(env.db.space_groups)) for (const s of group.settings) if (s.setting_id === id) return s;
    throw Error('no setting ' + id);
};
// Every line the setting allows (a line counts when any of its exactly
// coincident reflections is allowed), as peaks; `zero` shifts them all.
function pattern(cell, settingId, tthMax, { maxPeaks = 0, zero = 0, extra = [] } = {}) {
    const setting = settingOf(settingId);
    const allowed = env.get('sgOpsAllowedFn')(setting, cell.system);
    const lines = env.get('generateHKL_for_analysis')(cell, LAMBDA, tthMax);
    let peaks = lines.filter(L => allowed(L.h, L.k, L.l) || (L.coincident || []).some(c => allowed(c.h, c.k, c.l)))
        .map(L => ({ tth: L.tth + zero, height: 100 }));
    if (maxPeaks) peaks = peaks.slice(0, maxPeaks);
    for (const tth of extra) peaks.push({ tth: tth + zero, height: 100 });
    peaks.sort((a, b) => a.tth - b.tth);
    return { peaks, lines, allowed };
}
const analyse = (cell, peaks, tthMax, zero = 0) =>
    env.get('analyzeSystematicAbsences')({ ...cell, zero_correction: zero }, peaks, env.db, LAMBDA, TOLERANCE, tthMax, [], 5);
const plain = value => JSON.parse(JSON.stringify(value, (k, v) => v instanceof Set ? [...v] : v));

// [name, cell, setting, 2-theta max, centring letter, rules that must be detected, peak limit]
const CASES = [
    ['Fm-3m', { system: 'cubic', a: 5.64 }, '225_01', 120, 'F', ['hkl: h+k, k+l, h+l=2n']],
    ['Fd-3m', { system: 'cubic', a: 8.08 }, '227_02', 120, 'F', ['hkl: h+k, k+l, h+l=2n']],
    ['Ia-3d', { system: 'cubic', a: 11.53 }, '230_01', 90, 'I', ['hkl: h+k+l=2n', 'hhl: 2*h+l=4n']],
    ['Pn-3m, a large cell', { system: 'cubic', a: 10.2 }, '224_02', 80, 'P', ['0kl: k+l=2n', 'h0l: h+l=2n', 'hk0: h+k=2n'], 60],
    ['Pa-3', { system: 'cubic', a: 5.417 }, '205_01', 120, 'P', ['0kl: k=2n', 'h0l: l=2n', 'hk0: h=2n']],
    ['Pm-3m', { system: 'cubic', a: 4.0 }, '221_01', 120, 'P', []],
    ['Im-3m', { system: 'cubic', a: 3.3 }, '229_01', 140, 'I', ['hkl: h+k+l=2n']],
    ['Fddd', { system: 'orthorhombic', a: 10.46, b: 12.87, c: 24.49 }, '070_02', 60, 'F', []],
    ['Pnma', { system: 'orthorhombic', a: 8.48, b: 5.40, c: 6.96 }, '062_01', 70, 'P', ['0kl: k+l=2n', 'hk0: h=2n']],
    ['P2_1/c', { system: 'monoclinic', a: 5.1, b: 8.2, c: 7.3, beta: 103 }, '014_01', 60, 'P', ['h0l: l=2n']],
    ['C2/c', { system: 'monoclinic', a: 9.8, b: 8.9, c: 5.3, beta: 106 }, '015_01', 60, 'C', []],
    ['R-3c', { system: 'hexagonal', a: 4.759, c: 12.99 }, '167_01', 120, 'R', []],
    ['P6_3/mmc', { system: 'hexagonal', a: 3.2, c: 5.2 }, '194_01', 140, 'P', []],
    ['I4_1/amd', { system: 'tetragonal', a: 3.785, c: 9.514 }, '141_02', 120, 'I', []],
];

for (const [name, cell, settingId, tthMax, letter, rules, maxPeaks] of CASES) {
    test(`${name}: centring, the true setting and its reflection conditions`, () => {
        const { peaks } = pattern(cell, settingId, tthMax, { maxPeaks });
        const result = plain(analyse(cell, peaks, tthMax));
        assert.match(result.centering, new RegExp(`\\(${letter}\\)`), `centring reported as "${result.centering}"`);
        const mine = (result.compatibleSettings || []).find(s => s.settingId === settingId);
        assert.ok(mine, 'the true setting is among the compatible ones');
        assert.equal(mine.hardViolations, 0, 'the true setting has no hard violation');
        assert.deepEqual(mine.extinctionsUnexplained || [], [], 'every detected rule is one the true setting has');
        for (const rule of rules) {
            assert.ok(result.detectedExtinctions.includes(rule),
                `"${rule}" not detected; got ${JSON.stringify(result.detectedExtinctions)}`);
        }
    });
}

test('the analysis does not depend on how a shifted pattern is described', () => {
    // Pnma with foreign lines on forbidden positions, so that hard and soft
    // violations exist to be miscounted. The same physical situation at three
    // zero corrections must give the same counts and the same list.
    const cell = { system: 'orthorhombic', a: 8.48, b: 5.40, c: 6.96 };
    const base = pattern(cell, '062_01', 60);
    const forbidden = base.lines.filter(L => !base.allowed(L.h, L.k, L.l) && !(L.coincident || []).some(c => base.allowed(c.h, c.k, c.l)))
        .filter((_, i) => i % 9 === 4).slice(0, 7).map(L => L.tth);
    const summary = zero => {
        const { peaks } = pattern(cell, '062_01', 60, { zero, extra: forbidden });
        const r = plain(analyse(cell, peaks, 60, zero));
        return { centering: r.centering, hard: r.centeringViolationsHard, soft: r.centeringViolationsSoft,
                 detected: r.detectedExtinctions, settings: (r.compatibleSettings || []).map(s => `${s.settingId}:${s.hardViolations}:${s.softViolations}`) };
    };
    const reference = summary(0);
    for (const zero of [0.02, 0.05, -0.1]) assert.deepEqual(summary(zero), reference, `zero ${zero}`);
});

test('an allowed line within the tolerance of the peak makes a violation ambiguous, wherever it lies', () => {
    // Pnma, a = 10.21: forbidden 023 at 51.922 and allowed 502 at 51.873 are 0.049 deg apart. A peak between
    // them is nearer the forbidden line (which is therefore the one assigned) and still inside the tolerance of
    // the allowed one. That is an overlap, not evidence against Pnma.
    const cell = { system: 'orthorhombic', a: 10.21, b: 5.40, c: 6.96 };
    const base = pattern(cell, '062_01', 75);
    const find = (h, k, l) => base.lines.find(L => L.h === h && L.k === k && L.l === l);
    const bad = find(0, 2, 3), good = find(5, 0, 2);
    assert.ok(bad && good && !base.allowed(0, 2, 3) && base.allowed(5, 0, 2), 'the test pair exists in this cell');
    const separation = Math.abs(bad.tth - good.tth);
    assert.ok(separation > 1.5 * TOLERANCE && separation < 2 * TOLERANCE, `separation ${separation}`);
    const between = bad.tth + Math.sign(good.tth - bad.tth) * (separation - 0.0277);
    const peaks = base.peaks.filter(p => Math.abs(p.tth - good.tth) > 1e-6).concat([{ tth: between, height: 100 }]).sort((a, b) => a.tth - b.tth);
    const result = plain(analyse(cell, peaks, 75));
    const mine = result.compatibleSettings.find(s => s.settingId === '062_01');
    assert.equal(mine.hardViolations, 0, JSON.stringify(mine));
});

test('too few indexed peaks still return the calculated lines', () => {
    const cell = { system: 'cubic', a: 3.615 };
    const { peaks } = pattern(cell, '225_01', 92);
    assert.ok(peaks.length < 5);
    const result = plain(analyse(cell, peaks, 92));
    assert.match(result.centering, /too few/);
    assert.ok(result.hklList.length > 0, 'the report needs the line list whatever the verdict');
});

test('an impurity line does not remove a centering when the declared allowance covers it', () => {
    // Immm, with strong foreign lines on I-forbidden positions that have no allowed neighbour.
    const cell = { system: 'orthorhombic', a: 5.2, b: 7.4, c: 9.1 };
    const base = pattern(cell, '071_01', 70);
    const allowedLine = L => base.allowed(L.h, L.k, L.l) || (L.coincident || []).some(c => base.allowed(c.h, c.k, c.l));
    const lonely = base.lines.filter(L => !allowedLine(L) && L.tth > 20 &&
        !base.lines.some(M => M !== L && Math.abs(M.tth - L.tth) < 4 * TOLERANCE)).map(L => L.tth);
    assert.ok(lonely.length >= 2 && base.peaks.length >= 25, `${lonely.length} isolated forbidden lines, ${base.peaks.length} peaks`);
    const run = (nForeign, allowance, maxPeaks = 0) => {
        const { peaks } = pattern(cell, '071_01', 70, { extra: lonely.slice(0, nForeign), maxPeaks });
        return plain(env.get('analyzeSystematicAbsences')({ ...cell, zero_correction: 0 }, peaks, env.db, LAMBDA, TOLERANCE, 70, allowance, 5));
    };
    // One impurity, one allowed: the lattice is still I, and says what it carries.
    const kept = run(1, 1);
    assert.match(kept.centering, /\(I\)/);
    assert.match(kept.centering, /1 line against it/);
    assert.ok(kept.detectedExtinctions.includes('hkl: h+k+l=2n'), JSON.stringify(kept.detectedExtinctions));
    const immm = kept.compatibleSettings.find(s => s.settingId === '071_01');
    assert.ok(immm && immm.hardViolations === 1, JSON.stringify(immm));
    // Declared free of impurities: one hard violation is the answer, as before.
    assert.match(run(1, 0).centering, /\(P\)/);
    // More violations than declared.
    assert.match(run(2, 1).centering, /\(P\)/);
    assert.match(run(2, 2).centering, /\(I\)/);
    // A short list cannot carry one: a tenth of the lines at most.
    assert.match(run(1, 1, 8).centering, /\(P\)/);
    // And a clean pattern is reported plainly, whatever the allowance.
    assert.equal(run(0, 3).centering, 'Body-centered (I)');
});
