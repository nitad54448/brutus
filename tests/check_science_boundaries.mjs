// Numerical boundaries that rounded synthetic fixtures cannot exercise.
// Run: node --test tests/check_science_boundaries.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8');
function science() {
    const context = vm.createContext({ console, URL });
    const manifest = read('js/crystallography/manifest.js');
    for (const match of manifest.matchAll(/^\s*'([^']+\.js)',\s*$/gm)) {
        const file = 'js/crystallography/' + match[1];
        vm.runInContext(read(file), context, { filename: file });
    }
    return context;
}

test('exact and near-exact cubic fits retain large finite merit and survive refinement', () => {
    const context = science();
    const result = vm.runInContext(`(() => {
        const wavelength = 1.54056;
        const cell = {system:'cubic', a:4, b:4, c:4, alpha:90, beta:90, gamma:90};
        const q = [1,2,3,4,5,6,8,9,10,11,12,13].map(n => n / 16);
        const peaks = q.map(q => ({tth: 2 * Math.asin(wavelength * Math.sqrt(q) / 2) * DEG, intensity:100}));
        const sorted = getSortedPeaks(peaks, wavelength);
        const state = {...sorted, N_FOR_M20:20, min_m20:2, q_max:q.at(-1),
            d_min:1 / Math.sqrt(q.at(-1)), foundSolutions:[], foundSolutionMap:new Map(), diag:{}};
        const data = {peaks,wavelength,tth_error:0.03,max_volume:250,impurity_peaks:0,refineZero:false};
        const exact = calculateFiguresOfMerit(q, sorted.peaks_sorted_by_q, 0, () => 0.01, wavelength);
        const near = calculateFiguresOfMerit(q.map(v => v + 1e-13), sorted.peaks_sorted_by_q, 0, () => 0.01, wavelength);
        const posted = [];
        refineAndTestSolution(cell, data, state, m => posted.push(m));
        return {exact,near,solutions:posted.filter(m => m.type === 'solution'),diag:state.diag};
    })()`, context);
    for (const merit of [result.exact, result.near]) {
        assert.ok(Number.isFinite(merit.m20) && merit.m20 > 1e6);
        assert.ok(Number.isFinite(merit.fN) && merit.fN > 1e6);
    }
    assert.ok(result.solutions.length > 0, JSON.stringify(result.diag));
    assert.ok(Math.abs(result.solutions[0].payload.a - 4) < 1e-10);
});

test('monoclinic beta uncertainty is continuous across the 90 degree canonical fold', () => {
    const context = science();
    const result = vm.runInContext(`[-1e-7,0,1e-7].map(D => {
        const solution = [0.04,0.04,0.04,D];
        const covarianceMatrix = solution.map((_,i) => solution.map((_,j) => i === j ? 1e-8 : 0));
        const cell = extractCellFromFit(solution, 'monoclinic');
        return propagateErrors('monoclinic', {solution,covarianceMatrix}, cell).s_beta;
    })`, context);
    const expected = 180 / Math.PI * Math.sqrt(1e-8) / 0.08;
    for (const uncertainty of result) assert.ok(Math.abs(uncertainty - expected) < 1e-6);
});

test('equivalent-cell volumes preserve the full metric despite approximate symmetry', () => {
    const context = science();
    const result = vm.runInContext(`(() => {
        const cell = {a:5,b:5.2,c:5.4,alpha:90,beta:90,gamma:90};
        const equivalent = generateEquivalentCells(cell, 0, 'orthorhombic');
        return [equivalent.primitiveCells[0], ...Object.values(equivalent.centeredCells)]
            .map(c => ({volume:c.volume, geometric:getVolumeTriclinic(c)}));
    })()`, context);
    assert.ok(Math.abs(result[0].volume - 140.4) < 1e-10);
    for (const cell of result) assert.ok(Math.abs(cell.volume - cell.geometric) < 1e-10);
});

test('least-squares refinement rejects final cells that cross axis or volume limits', () => {
    const context = science();
    const result = vm.runInContext(`(() => {
        const wavelength = 1.54056, truth = 5.01;
        const q = [1,2,3,4,5,6,8,9,10,11,12,13].map(n => n / truth ** 2);
        const peaks = q.map(q => ({tth: 2 * Math.asin(wavelength * Math.sqrt(q) / 2) * DEG, intensity:100}));
        const run = overrides => {
            const sorted = getSortedPeaks(peaks, wavelength);
            const state = {...sorted, N_FOR_M20:BRUTUS_LIMITS.search.meritPeaks,
                min_m20:BRUTUS_LIMITS.search.minM20, q_max:q.at(-1),
                d_min:1 / Math.sqrt(q.at(-1)), foundSolutions:[], foundSolutionMap:new Map()};
            const data = {peaks,wavelength,tth_error:0.5,max_volume:1000,min_axis:2,max_axis:5.1,
                min_volume:20,impurity_peaks:0,refineZero:false,...overrides};
            const posted = [];
            // The initial cell is within every tested bound. Only the final
            // fitted cell crosses the tighter axis/volume limits.
            refineAndTestSolution({a:4.99,system:'cubic'}, data, state, message => posted.push(message));
            return posted.filter(message => message.type === 'solution').map(message => message.payload);
        };
        return {control:run({}), axis:run({max_axis:5}), volume:run({max_volume:125})};
    })()`, context);
    assert.ok(result.control.length > 0, 'admissible fitted cell must survive');
    assert.ok(Math.abs(result.control[0].a - 5.01) < 1e-10);
    assert.equal(result.axis.length, 0, 'fitted axis must respect the per-run maximum');
    assert.equal(result.volume.length, 0, 'fitted volume must respect the per-run maximum');
});

test('a cell that omits b, as Convert leaves a tetragonal one, still has a solution key', () => {
    const context = science();
    const keys = vm.runInContext(`[getSolutionKey({system:'tetragonal', a:4, c:6}),
        getSolutionKey({system:'tetragonal', a:4, b:4, c:6})]`, context);
    assert.equal(keys[0], keys[1]);
});

test('the q tolerance at a calculated line is the tolerance at an observed peak', () => {
    const context = science();
    const ratios = vm.runInContext(`[10, 30, 60, 90, 120].map(tth => {
        const wl = 1.54056, t = tth * RAD, q = 4 * Math.sin(t / 2) ** 2 / wl ** 2;
        return qToleranceAtQ(q, wl, 0.04) / get_q_tolerance(0, [t], wl, 0.04);
    })`, context);
    for (const ratio of ratios) assert.ok(Math.abs(ratio - 1) < 1e-4, String(ratio));
});

test('a row added from the Space Group MC table carries its own margin', () => {
    const context = science();
    const r = vm.runInContext(`(() => {
        const lead = {score:40, nHardEff:0, mode:'mc'}, second = {score:30, nHardEff:0, mode:'mc'},
              third = {score:29, nHardEff:0, mode:'mc'}, dead = {score:90, nHardEff:3, mode:'mc'},
              shallow = {score:35, nHardEff:0, mode:'ls'};
        const rows = [lead, second, third, shallow, dead];
        const m = row => sgRowMargin(rows, row);
        return { lead: m(lead), second: m(second), third: m(third),
            deadOut: m(dead) === -Infinity, shallowOut: m(shallow) === -Infinity,
            alone: sgRowMargin([lead, dead], lead) === Infinity,
            decisive: [m(lead), m(second), m(dead), Infinity].map(v => sgMarginSummary(v).decisive),
            behind: sgMarginSummary(m(third)).text };
    })()`, context);
    assert.equal(r.lead, 10);
    assert.equal(r.second, -10);
    assert.equal(r.third, -11);
    assert.ok(r.deadOut && r.shallowOut && r.alone);
    assert.deepEqual(Array.from(r.decisive), [true, false, false, true]);
    assert.match(r.behind, /11\.0 nats behind/);
});

test('permissiveness is positions left open, not rules stated', () => {
    const context = science();
    assert.equal(vm.runInContext('sgOpenness({nAllowedGroups:5, stats:{nAllowedInRange:9}})', context), 5);
    assert.equal(vm.runInContext('sgOpenness({stats:{nAllowedInRange:9}})', context), 9);
    assert.equal(vm.runInContext('sgOpenness({})', context), 0);
});

test('durations carry a rounded minute instead of printing 60 seconds', () => {
    const line = read('js/indexing/run.js').match(/const minutesAndSeconds = [\s\S]*?\n};/)[0];
    const context = vm.createContext({});
    vm.runInContext(line.replace('const minutesAndSeconds', 'globalThis.split'), context);
    assert.deepEqual({ ...vm.runInContext('split(119600)', context) }, { min: 2, sec: 0 });
    assert.deepEqual({ ...vm.runInContext('split(61000)', context) }, { min: 1, sec: 1 });
});

// A state object for refineAndTestSolution, as the workers build it.
const STATE_SETUP = `
    const mkState = (peaks, wavelength) => {
        const sorted = getSortedPeaks(peaks, wavelength);
        const dMin = wavelength / (2 * Math.sin(sorted.tth_max_deg * Math.PI / 360));
        return {...sorted, N_FOR_M20: Math.min(20, peaks.length), min_m20: 2, q_max: 1 / (dMin * dMin),
            d_min: dMin, foundSolutions: [], foundSolutionMap: new Map(), diag: {}};
    };
    const lcg = (seed) => { let s = seed; return () => { s = (s * 1664525 + 1013904223) >>> 0; return s / 4294967296 - 0.5; }; };
`;

test('M(N) and F(N) count the calculated line that indexes the last peak, whichever side of it the peak lies', () => {
    const context = science();
    const result = vm.runInContext(`(() => {
        const wavelength = 1.54056, delta = 2e-5;
        const lines = [1,2,3,4,5,6,8,9,10,11].map(n => n / 100);
        const merit = (lastSign) => {
            const peaks = lines.map((q, i) => {
                const qo = q + (i === lines.length - 1 ? lastSign : 1) * delta;
                return { q: qo, tth: 2 * Math.asin(wavelength * Math.sqrt(qo) / 2) * DEG, original_index: i };
            });
            return { ...calculateFiguresOfMerit(lines, peaks, 0, () => 1e-3, wavelength), qn: peaks.at(-1).q };
        };
        return { above: merit(1), below: merit(-1), delta, n: lines.length };
    })()`, context);
    // Ten lines up to the tenth peak in both cases: only Q_N itself differs.
    for (const m of [result.above, result.below]) {
        assert.ok(Math.abs(m.m20 - m.qn / (2 * result.delta * result.n)) / m.m20 < 1e-9, JSON.stringify(m));
    }
    assert.ok(Math.abs(result.above.fN - result.below.fN) / result.above.fN < 0.02);
});

test('the zero is not fitted without a degree of freedom: seven triclinic peaks do not give an exact fit', () => {
    const context = science();
    const result = vm.runInContext(`(() => { ${STATE_SETUP}
        const wavelength = 1.54056, rnd = lcg(21);
        const truth = {system:'triclinic', a:6.1, b:7.3, c:8.9, alpha:84, beta:99, gamma:105};
        const run = (nPeaks, refineZero) => {
            const rng = lcg(21);
            const peaks = generateHKL_for_analysis(truth, wavelength, 60).slice(0, nPeaks).map(r => ({ tth: r.tth + rng() * 0.06, intensity: 1 }));
            const data = {peaks, wavelength, tth_error: 0.04, max_volume: 3000, impurity_peaks: 0, refineZero};
            const posted = [];
            refineAndTestSolution({...truth}, data, mkState(peaks, wavelength), m => { if (m.type === 'solution') posted.push(m.payload); });
            return posted[0] ? { m20: posted[0].m20, errors: Object.keys(posted[0].errors || {}).length } : null;
        };
        return { sevenZero: run(7, true), sevenFixed: run(7, false), twelveZero: run(12, true) };
    })()`, context);
    assert.ok(result.sevenZero, 'the true cell is still found with seven peaks');
    // Seven unknowns on seven equations fitted exactly: M(20) in the millions and no standard deviations.
    assert.ok(result.sevenZero.m20 < 1e5, `M(20) ${result.sevenZero.m20}`);
    assert.ok(result.sevenZero.errors > 0, 'standard deviations are available');
    assert.ok(result.twelveZero && result.twelveZero.errors > 0);
});

test('a real zero offset is found even when zero = 0 pairs a few peaks by chance', () => {
    const context = science();
    const result = vm.runInContext(`(() => { ${STATE_SETUP}
        const wavelength = 1.54056, zero = 0.118, error = 0.04;
        const truth = {system:'tetragonal', a:5.2642, b:5.2642, c:9.0745, alpha:90, beta:90, gamma:90};
        const rng = lcg(7);
        const peaks = generateHKL_for_analysis(truth, wavelength, 90).slice(0, 25).map(r => ({ tth: r.tth + zero + rng() * 0.012, intensity: 1 }));
        const data = {peaks, wavelength, tth_error: error, max_volume: 2000, impurity_peaks: 0, refineZero: true};
        const posted = [];
        refineAndTestSolution({...truth}, data, mkState(peaks, wavelength), m => { if (m.type === 'solution') posted.push(m.payload); });
        return posted.map(s => ({ a: s.a, c: s.c, zero: s.zero_correction, m20: s.m20 }));
    })()`, context);
    assert.ok(result.length > 0, 'the true cell is not rejected');
    assert.ok(Math.abs(result[0].zero - 0.118) < 0.02, JSON.stringify(result[0]));
    assert.ok(Math.abs(result[0].a - 5.2642) < 0.003);
});

test('a cubic lattice refined as hexagonal posts its R description only, never a primitive twin beside it', () => {
    const context = science();
    const result = vm.runInContext(`(() => { ${STATE_SETUP}
        const wavelength = 1.54056, a = 5.4309, out = [];
        const lines = [...new Set(generateHKL_for_analysis({system:'cubic', a}, wavelength, 120).map(h => h.tth.toFixed(4)))].map(Number).sort((x, y) => x - y);
        for (let seed = 1; seed <= 12; seed++) {
            const rng = lcg(seed);
            const peaks = lines.filter(t => t > 5).slice(0, 30).map(t => ({ tth: t + rng() * 0.008, intensity: 100 }));
            const data = {peaks, wavelength, tth_error: 0.03, max_volume: 3000, impurity_peaks: 0, refineZero: false, min_axis: 2, max_axis: 50, min_volume: 20};
            const posted = [];
            refineAndTestSolution({system:'hexagonal', a: a * Math.SQRT2, c: a * Math.sqrt(3)}, data, mkState(peaks, wavelength),
                                  m => { if (m.type === 'solution') posted.push(m.payload); });
            out.push({ r: posted.filter(s => s.lattice === 'R').length, p: posted.filter(s => s.lattice !== 'R').length });
        }
        return out;
    })()`, context);
    assert.ok(result.every(x => x.r === 1), JSON.stringify(result));
    assert.ok(result.every(x => x.p === 0), 'no primitive hexagonal twin: ' + JSON.stringify(result));
});

test('Refine (Monte-Carlo) with the zero held fixed keeps the zero of its parent', () => {
    const context = science();
    const result = vm.runInContext(`(() => { ${STATE_SETUP}
        const wavelength = 1.54056, zero = 0.04;
        const truth = {system:'orthorhombic', a:8.4782, b:5.3980, c:6.9580, alpha:90, beta:90, gamma:90};
        const rng = lcg(3);
        const peaks = generateHKL_for_analysis(truth, wavelength, 70).slice(0, 28).map(r => ({ tth: r.tth + zero + rng() * 0.012, intensity: 1 }));
        const posted = [];
        refineAndTestSolution({...truth}, {peaks, wavelength, tth_error: 0.05, max_volume: 1000, impurity_peaks: 0, refineZero: true},
                              mkState(peaks, wavelength), m => { if (m.type === 'solution') posted.push(m.payload); });
        const parent = posted[0];
        // The same peaks, zero now held fixed, as the dialog does with "Refine Zero" unticked.
        const data = {peaks, wavelength, tth_error: 0.05, max_volume: 1000, impurity_peaks: 0, refineZero: false};
        const polished = mcLeastSquaresPolish(parent, data, mkState(peaks, wavelength),
            { tolFn: (idx) => get_q_tolerance(idx, mkState(peaks, wavelength).tth_obs_rad, wavelength, 0.05) });
        return { parentZero: parent.zero_correction, parentM20: parent.m20, polishedZero: polished ? polished.zero_correction : null,
                 da: polished ? Math.abs(polished.a - parent.a) : null };
    })()`, context);
    assert.ok(Math.abs(result.parentZero - 0.04) < 0.01, JSON.stringify(result));
    assert.equal(result.polishedZero, result.parentZero, 'the fitted zero is part of the cell');
    // With the zero dropped the axes moved by several milli-angstrom to absorb it.
    assert.ok(result.da < 2e-3, `a moved by ${result.da}`);
});

test('Refine run one restart at a time gives the cell of the single call', () => {
    // The dialog runs one restart per timer tick (so the page stays alive and
    // the run can be stopped): same seeds, same selection rule, same result.
    const context = science();
    const result = vm.runInContext(`(() => { ${STATE_SETUP}
        const wavelength = 1.54056;
        const truth = {system:'orthorhombic', a:8.4782, b:5.3980, c:6.9580, alpha:90, beta:90, gamma:90};
        const rng = lcg(5);
        const peaks = generateHKL_for_analysis(truth, wavelength, 70).slice(0, 26).map(r => ({ tth: r.tth + rng() * 0.02, intensity: 1 }));
        const data = {peaks, wavelength, tth_error: 0.04, max_volume: 1000, impurity_peaks: 0, refineZero: true};
        // A parent slightly off the best cell, so there is something to gain.
        const parent = {...truth, a: 8.4790, b: 5.3975, c: 6.9588, volume: 8.4790 * 5.3975 * 6.9588, zero_correction: 0};
        const restarts = 4, iterations = 300;
        const whole = monteCarloRefineCell(parent, data, mkState(peaks, wavelength), { iterations, restarts });
        let best = null, bestM20 = -Infinity, bestMAll = -Infinity;
        for (let r = 0; r < restarts; r++) {
            const cand = monteCarloRefineCell(parent, data, mkState(peaks, wavelength), { iterations, restarts: 1, seed: 12345 + r * 7919 });
            if (!cand) continue;
            const m = isFinite(cand.m20) ? cand.m20 : -Infinity, ma = isFinite(cand.m_all) ? cand.m_all : -Infinity;
            if (m > bestM20 + 1e-9 || (Math.abs(m - bestM20) <= 1e-9 && ma > bestMAll + 1e-9)) { best = cand; bestM20 = m; bestMAll = ma; }
        }
        const pick = c => c && [c.a, c.b, c.c, c.m20, c.zero_correction || 0];
        return { whole: pick(whole), stepped: pick(best) };
    })()`, context);
    assert.ok(result.whole, 'the refinement improves on the parent');
    assert.deepEqual([...result.stepped], [...result.whole]);
});

test('a wavelength of 0 or a range of 0 gives no lines instead of an endless loop', () => {
    const context = science();
    const counts = vm.runInContext(`['cubic','tetragonal','hexagonal','orthorhombic','monoclinic','triclinic'].flatMap(system => {
        const cell = {system, a:5, b:6, c:7, beta:100, alpha:85, gamma:95};
        return [generateHKL_for_analysis(cell, 0, 60).length, generateHKL_for_analysis(cell, 0, 60, 'q_only').length,
                generateHKL_for_analysis(cell, 1.54, 0).length, generateHKL_for_analysis(cell, -1.54, 60).length];
    })`, context, { timeout: 5000 });
    assert.ok(counts.every(n => n === 0), JSON.stringify(counts));
});

test('every line up to 2-theta max is generated, as a full-sphere enumeration finds it', () => {
    const context = science();
    const result = vm.runInContext(`(() => {
        const wl = 1.54056, out = [];
        const cells = [
            {system:'cubic', a:5.43}, {system:'tetragonal', a:4.59, c:2.96}, {system:'hexagonal', a:3.25, c:5.21},
            {system:'orthorhombic', a:8.48, b:5.40, c:6.96},
            {system:'monoclinic', a:9.1, b:6.2, c:11.4, beta:117}, {system:'monoclinic', a:7.3, b:5.1, c:6.4, beta:93.5},
            {system:'triclinic', a:6.1, b:7.3, c:8.9, alpha:84, beta:99, gamma:105}];
        for (const cell of cells) for (const tthMax of [40, 95, 170]) {
            const full = {b: cell.a, c: cell.a, alpha: 90, beta: 90, gamma: cell.system === 'hexagonal' ? 120 : 90, ...cell};
            const Gs = invert3x3(metricFromCell(full));
            const dMin = wl / (2 * Math.sin(tthMax * Math.PI / 360)), qMax = 1 / (dMin * dMin);
            const H = Math.ceil(Math.max(full.a, full.b, full.c) / dMin) + 2, qs = [];
            for (let h = -H; h <= H; h++) for (let k = -H; k <= H; k++) for (let l = -H; l <= H; l++) {
                if (!h && !k && !l) continue;
                const v = [h, k, l]; let q = 0;
                for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) q += v[i] * Gs[i][j] * v[j];
                if (q <= qMax) qs.push(2 * Math.asin(Math.min(1, wl * Math.sqrt(q) / 2)) * DEG);
            }
            qs.sort((x, y) => x - y);
            let lines = 0, last = -1;
            for (const t of qs) if (lines === 0 || t - last > BRUTUS_LIMITS.hkl.lineMergeToleranceDeg) { lines++; last = t; }
            const generated = generateHKL_for_analysis(cell, wl, tthMax).filter(r => r.tth <= tthMax).length;
            const qOnly = Array.from(generateHKL_for_analysis(cell, wl, tthMax, 'q_only')).filter(q => q <= qMax).length;
            if (generated !== lines || qOnly !== lines) out.push({cell, tthMax, generated, qOnly, lines});
        }
        return JSON.stringify(out);
    })()`, context);
    assert.equal(result, '[]');
});

test('uncertainties do not collapse when an off-diagonal parameter is tiny but not zero', () => {
    const context = science();
    const result = vm.runInContext(`(() => {
        const cov = s => s.map((_, i) => s.map((_, j) => i === j ? 1e-8 : 0));
        const mono = [1e-6, 1e-11, 1e-12, 3e-13, 1e-14, 0].map(D => {
            const solution = [0.04, 0.04, 0.04, D];
            return propagateErrors('monoclinic', {solution, covarianceMatrix: cov(solution)}, extractCellFromFit(solution, 'monoclinic')).s_beta;
        });
        const tri = [1e-6, 1e-12, 1e-13].map(p => {
            const solution = [0.04, 0.03, 0.02, p, p, p];
            const e = propagateErrors('triclinic', {solution, covarianceMatrix: cov(solution)}, extractCellFromFit(solution, 'triclinic'));
            return [e.s_alpha, e.s_beta, e.s_gamma];
        });
        return { mono, tri };
    })()`, context);
    const expected = 180 / Math.PI * Math.sqrt(1e-8) / 0.08;
    for (const s of result.mono) assert.ok(Math.abs(s / expected - 1) < 1e-4, JSON.stringify(result.mono));
    for (const row of result.tri) row.forEach((s, i) => assert.ok(Math.abs(s / result.tri[0][i] - 1) < 1e-3, JSON.stringify(result.tri)));
});

test('the volume uncertainty follows the cell: cubic 3a^2 s(a), and the fit covariance elsewhere', () => {
    const context = science();
    const result = vm.runInContext(`(() => {
        const cov = (n, v) => Array.from({length: n}, (_, i) => Array.from({length: n}, (_, j) => i === j ? v : 0));
        const cubicSol = [1 / 25, 0.001];                       // a = 5, zero column
        const cubicFit = {solution: cubicSol, covarianceMatrix: cov(2, 1e-10)};
        const cubic = propagateErrors('cubic', cubicFit, extractCellFromFit(cubicSol, 'cubic'));
        // Hexagonal: V = (sqrt3/2) a^2 c with a = A^-1/2, c = C^-1/2, so
        // s(V)/V = sqrt((s(A)/A)^2 + (s(C)/2C)^2) for independent A, C.
        const A = 1 / 3.25 ** 2, C = 1 / 5.21 ** 2;
        const hex = propagateErrors('hexagonal', {solution: [A, C], covarianceMatrix: cov(2, 1e-10)},
            extractCellFromFit([A, C], 'hexagonal'));
        const hexV = Math.sqrt(3) / 2 * 3.25 ** 2 * 5.21;
        return { cubic, hex, hexExpected: hexV * Math.sqrt((1e-5 / A) ** 2 + (1e-5 / (2 * C)) ** 2) };
    })()`, context);
    assert.ok(Math.abs(result.cubic.s_V / (3 * 25 * result.cubic.s_a) - 1) < 1e-6, JSON.stringify(result.cubic));
    assert.ok(Number.isFinite(result.cubic.s_zero), 'the zero keeps its own uncertainty');
    assert.ok(Math.abs(result.hex.s_V / result.hexExpected - 1) < 1e-6, JSON.stringify(result));
});

test('an exactly singular normal matrix is singular at any scale of the weights', () => {
    const context = science();
    const result = vm.runInContext(`[1, 216, 1e6].map(scale => {
        // Every pair has h = k: the a* and b* columns are the same column.
        const hkls = [[1,1,0],[1,1,1],[2,2,1],[3,3,2],[4,4,1],[5,5,3],[6,6,2],[7,7,4],[8,8,1],[9,9,2]];
        const q = hkls.map(([h, k, l]) => h * h / 400 + k * k / 400.04 + l * l / 225);
        const rows = hkls.map(x => getLSDesignRow(x, 'orthorhombic'));
        const w = ls_weights_for_2theta(q.map(v => 2 * Math.asin(1.54 * Math.sqrt(v) / 2))).map(x => x * scale);
        return solveLeastSquares(rows, q.map((v, i) => v * (1 + 1e-5 * Math.sin(i))), w);
    })`, context);
    assert.deepEqual([...result], [null, null, null]);
});

test('Niggli reduction of a cell with no volume is reported unconverged, at once', () => {
    const context = science();
    const result = vm.runInContext(`[
        {a:NaN, b:5, c:5, alpha:90, beta:90, gamma:90}, {a:0, b:5, c:5, alpha:90, beta:90, gamma:90},
        {a:5, b:5, c:5, alpha:90, beta:90, gamma:180}, {a:5, b:5, c:5, alpha:120, beta:120, gamma:120},
        {a:5, b:6, c:7, alpha:90, beta:105, gamma:90}].map(cell => {
            const r = niggliReduceFromCell(cell);
            return { converged: r.converged, iterations: r.iterations };
        })`, context);
    assert.deepEqual([...result.slice(0, 4).map(r => r.converged)], [false, false, false, false]);
    assert.ok(result.slice(0, 4).every(r => r.iterations === 0), JSON.stringify(result));
    assert.equal(result[4].converged, true);
});

test('a fitted zero beyond the Refine MC bound is rejected, not posted', () => {
    const context = science();
    const result = vm.runInContext(`(() => { ${STATE_SETUP}
        const wavelength = 1.54056, a = 3.0;
        const lines = generateHKL_for_analysis({system:'cubic', a}, wavelength, 125);
        return [0.8, 1.3].map(zero => {
            const peaks = lines.map(r => ({ tth: r.tth + zero, intensity: 100 })).filter(p => p.tth < 125);
            const state = mkState(peaks, wavelength), posted = [];
            // A 2-theta error wider than the offset, so zero = 0 pairs every line.
            refineAndTestSolution({system:'cubic', a}, {peaks, wavelength, tth_error: 1.5, max_volume: 1000,
                impurity_peaks: 0, refineZero: true}, state, m => { if (m.type === 'solution') posted.push(m.payload); });
            return { zero: posted[0] ? posted[0].zero_correction : null, rejected: state.diag.zeroOutOfRange || 0 };
        });
    })()`, context);
    assert.ok(Math.abs(result[0].zero - 0.8) < 0.02, JSON.stringify(result));
    assert.equal(result[1].zero, null, JSON.stringify(result));
    assert.equal(result[1].rejected, 1);
});

test('Refine MC and swap-search cells carry the indexed counts a refined cell carries', () => {
    const context = science();
    const result = vm.runInContext(`(() => { ${STATE_SETUP}
        const wavelength = 1.54056;
        const truth = {system:'orthorhombic', a:8.4782, b:5.3980, c:6.9580, alpha:90, beta:90, gamma:90};
        const rng = lcg(5);
        const peaks = generateHKL_for_analysis(truth, wavelength, 70).slice(0, 26).map(r => ({ tth: r.tth + rng() * 0.02, intensity: 1 }));
        const data = {peaks, wavelength, tth_error: 0.04, max_volume: 1000, impurity_peaks: 0, refineZero: true};
        const parent = {...truth, a: 8.4790, b: 5.3975, c: 6.9588, volume: 8.4790 * 5.3975 * 6.9588, zero_correction: 0};
        const state = mkState(peaks, wavelength);
        const mc = monteCarloRefineCell(parent, data, state, { iterations: 300, restarts: 4 });
        const tolFn = idx => get_q_tolerance(idx, state.tth_obs_rad, wavelength, 0.04);
        const swap = _swapEvalFoM(truth, { wavelength, qMax: state.q_max, peaks: state.peaks_sorted_by_q,
            N20: 20, impurityPeaks: 0, tolFn });
        return { mc: mc && [mc.idx_20, mc.idx_all, mc.n_20, mc.n_all], swap: swap && [swap.idx_20, swap.idx_all, swap.n_20, swap.n_all] };
    })()`, context);
    for (const counts of [result.mc, result.swap]) {
        assert.ok(counts && counts.every(Number.isFinite), JSON.stringify(result));
        assert.ok(counts[0] <= counts[2] && counts[1] <= counts[3] && counts[0] > 0, JSON.stringify(result));
    }
});

test('round 2 pairs with the lines of the round-1 cell, and falls back to the starting lines when those mislead', () => {
    const context = science();
    // Orthorhombic patterns with a small zero offset, refined from a start
    // about 0.8 % off. Seeds 10 and 14: paired only with the starting cell's
    // lines, round 2 lost lines and the cell was rejected. Seed 313: the
    // round-1 cell has b 0.4 % off, its own lines pair more peaks wrongly,
    // and only the starting lines give the cell.
    const result = vm.runInContext(`[10, 14, 313].map(seed => { ${STATE_SETUP}
        const wavelength = 1.54056, rng = lcg(seed);
        const truth = {system:'orthorhombic', a: 6 + 8 * (rng() + 0.5), b: 6 + 8 * (rng() + 0.5), c: 6 + 8 * (rng() + 0.5), alpha:90, beta:90, gamma:90};
        const zero = 0.3 * rng();
        const peaks = generateHKL_for_analysis(truth, wavelength, 60).slice(0, 25).map(r => ({ tth: r.tth + zero + rng() * 0.03, intensity: 1 }));
        const f = 1 + 0.016 * rng();
        const start = {...truth, a: truth.a * f, b: truth.b / f, c: truth.c * (1 + 0.016 * rng())};
        const data = {peaks, wavelength, tth_error: 0.04, max_volume: 5000, impurity_peaks: 0, refineZero: true};
        const state = mkState(peaks, wavelength);
        const posted = [];
        refineAndTestSolution(start, data, state, m => { if (m.type === 'solution') posted.push(m.payload); });
        const best = posted[0];
        return { seed, found: !!best && ['a', 'b', 'c'].every(k => Math.abs(best[k] - truth[k]) < 0.02),
                 cell: best && [best.a, best.b, best.c, best.m20], diag: state.diag };
    })`, context);
    for (const r of result) assert.ok(r.found, JSON.stringify(r));
});

test('Refine MC keeps the zero within the 1 degree bound, and a parent beyond it only moves toward it', () => {
    const context = science();
    const result = vm.runInContext(`(() => { ${STATE_SETUP}
        // The least-squares polish does not take (as when its fit fails), so
        // the annealed zero is what the result reports.
        mcLeastSquaresPolish = () => null;
        const wavelength = 1.54056, truth = {system:'cubic', a:5.4309, b:5.4309, c:5.4309, alpha:90, beta:90, gamma:90};
        const run = (trueZero, parentZero) => {
            const peaks = generateHKL_for_analysis(truth, wavelength, 120).slice(0, 12).map(r => ({ tth: r.tth + trueZero, intensity: 1 }));
            // A tolerance wide enough that the parent indexes every peak.
            const data = {peaks, wavelength, tth_error: 0.2, max_volume: 1000, impurity_peaks: 0, refineZero: true};
            const out = monteCarloPolish({...truth, zero_correction: parentZero}, data, mkState(peaks, wavelength), { iterations: 600, seed: 7 });
            return out ? out.zero_correction : null;
        };
        return { inside: run(1.1, 0.95), beyond: run(1.5, 1.4) };
    })()`, context);
    // The data pull the zero to 1.1 deg; it stops at the bound.
    assert.ok(result.inside !== null && Math.abs(result.inside) <= 1 + 1e-12, JSON.stringify(result));
    // A parent at 1.4 deg (an old project) is not pinned to 1 deg; it moves toward the bound, never away.
    assert.ok(result.beyond === null || result.beyond <= 1.4 + 1e-12, JSON.stringify(result));
});

test('Refine MC fits the zero by the rule of indexing: four cubic peaks leave it a degree of freedom', () => {
    const context = science();
    const result = vm.runInContext(`(() => { ${STATE_SETUP}
        const wavelength = 1.54056, truth = {system:'cubic', a:5.4309, b:5.4309, c:5.4309, alpha:90, beta:90, gamma:90};
        const peaks = generateHKL_for_analysis(truth, wavelength, 120).slice(0, 4).map(r => ({ tth: r.tth + 0.05, intensity: 1 }));
        const state = mkState(peaks, wavelength);
        const data = {peaks, wavelength, tth_error: 0.1, max_volume: 1000, impurity_peaks: 0, refineZero: true};
        const polished = mcLeastSquaresPolish({...truth, zero_correction: 0}, data, state,
            { tolFn: (idx) => get_q_tolerance(idx, state.tth_obs_rad, wavelength, 0.1) });
        return polished && { zero: polished.zero_correction, a: polished.a, sZero: polished.errors && polished.errors.s_zero };
    })()`, context);
    // Refinement fits the zero with four cubic peaks (cell + zero, two degrees of freedom); the polish used
    // to hold it at 0 and gave a = 5.421. The zero column is linear in the zero, so the fit is close, not exact.
    assert.ok(result && Math.abs(result.zero - 0.05) < 5e-4, JSON.stringify(result));
    assert.ok(Math.abs(result.a - 5.4309) < 1e-4, JSON.stringify(result));
    assert.ok(Number.isFinite(result.sZero), 'the fitted zero has its uncertainty');
});

test('monoclinic uncertainties survive a beta just below the 150 degree search limit', () => {
    const context = science();
    const result = vm.runInContext(`[149.9, 149.9995].map(beta => {
        const a = 7, b = 8, c = 9, s = Math.sin(beta * RAD), co = Math.cos(beta * RAD);
        const solution = [1 / (a * a * s * s), 1 / (b * b), 1 / (c * c * s * s), -2 * co / (a * c * s * s)];
        const covarianceMatrix = solution.map((_, i) => solution.map((_, j) => i === j ? (1e-5 * solution[i]) ** 2 : 0));
        const cell = extractCellFromFit(solution, 'monoclinic');
        return { beta: cell && cell.beta, errors: propagateErrors('monoclinic', { solution, covarianceMatrix }, cell) };
    })`, context);
    for (const r of result) {
        assert.ok(Math.abs(r.beta - 150) < 0.2, JSON.stringify(r));
        for (const key of ['s_a', 's_b', 's_c', 's_beta', 's_V']) {
            assert.ok(Number.isFinite(r.errors[key]) && r.errors[key] > 0, `${key} at beta ${r.beta}: ${JSON.stringify(r.errors)}`);
        }
    }
    // The same cell either side of the limit's edge: the values agree (no jump from the fold or the limit).
    assert.ok(Math.abs(result[0].errors.s_b / result[1].errors.s_b - 1) < 1e-3, JSON.stringify(result));
});
