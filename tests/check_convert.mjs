// Convert: changes of axes between settings, and the naming of maximal subgroups.
// Run: node --test tests/check_convert.mjs
//
// The search (js/convert/sg_convert.js) and the subgroup enumeration
// (js/convert/sg_subgroups.js) are loaded as they ship. The naming loop itself
// lives in the dialog (js/dialogs/convert.js, convertSubgroups) between DOM
// calls; its steps are repeated here around the same functions, and
// convertReducedBasis is taken from the dialog's own source.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8').replace(/\r\n/g, '\n');
const context = vm.createContext({ console });
for (const match of read('js/crystallography/manifest.js').matchAll(/^\s*'([^']+\.js)',\s*$/gm)) {
    vm.runInContext(read('js/crystallography/' + match[1]), context, { filename: match[1] });
}
vm.runInContext(read('js/convert/sg_subgroups.js'), context);
vm.runInContext(read('js/convert/sg_convert.js'), context);
{
    const dialog = read('js/dialogs/convert.js');
    const flat = dialog.match(/const convertFlat = [^\n]*\n/);
    const i0 = dialog.indexOf('function convertReducedBasis'), i1 = dialog.indexOf('async function convertSubgroups');
    assert.ok(flat && i0 > 0 && i1 > i0, 'convertFlat and convertReducedBasis found in js/dialogs/convert.js');
    vm.runInContext(flat[0] + dialog.slice(i0, i1) + '\nglobalThis.__reduce = convertReducedBasis; globalThis.__prim = primitiveTransformByCentering;', context);
}
{
    // The "from" filter and the lattice flag of a converted cell, from the
    // dialog's own source, run against a stand-in for its state.
    const dialog = read('js/dialogs/convert.js');
    const pick = (start, end) => { const i0 = dialog.indexOf(start), i1 = dialog.indexOf(end, i0); assert.ok(i0 >= 0 && i1 > i0, `${start} found in js/dialogs/convert.js`); return dialog.slice(i0, i1); };
    vm.runInContext(pick('const CONVERT_SYSTEMS', 'const CENTRING_MULTIPLICITY') +
        pick('const convertClassify', 'const convertCellText') +
        pick('const convertCompatible', 'function openConvertDialog') +
        pick('function convertLatticeFor', 'function convertApply') +
        '\nvar convertState = { sol: null }, manualSG = { entries: [] }, defaultSimSetting = sol => sol.ownSetting || \'\';' +
        '\nglobalThis.__compatible = (sol, entries) => { convertState.sol = sol; manualSG.entries = entries; return convertCompatible(); };' +
        '\nglobalThis.__defaultFrom = (sol, entries) => { convertState.sol = sol; manualSG.entries = entries; return convertDefaultFrom(sol, convertCompatible()); };' +
        '\nglobalThis.__latticeFor = convertLatticeFor; globalThis.__classify = convertClassify;', context);
}
const SG = context.SGConvert, Subgroups = context.Subgroups, reduceBasis = context.__reduce;
const LIMITS = vm.runInContext('BRUTUS_LIMITS', context);
const db = JSON.parse(read('sg_ops.json'));
const opsOf = s => { const den = Number(s.t_den) || 12; return s.ops.map(o => ({ r: db.rotations[o[0]].slice(), t: [o[1] / den, o[2] / den, o[3] / den] })); };
const setting = id => { for (const g of Object.values(db.space_groups)) for (const s of g.settings) if (s.setting_id === id) return s; throw Error('no setting ' + id); };
const entries = Object.values(db.space_groups).flatMap(group => group.settings.map(s => ({ group, setting: s })));
const flat = m => [m[0][0], m[0][1], m[0][2], m[1][0], m[1][1], m[1][2], m[2][0], m[2][1], m[2][2]];
const MULTIPLICITY = { P: 1, A: 2, B: 2, C: 2, I: 2, F: 4, R: 3 };
// The dialog's matrix lists: the unimodular candidates, and the first
// conversion.matrixCandidates of them times a centring matrix -- the same cut
// convertMatrixList() makes, so the test names what the dialog can name.
const centring = [];
for (const letter of ['A', 'B', 'C', 'I', 'F', 'R']) {
    const prim = flat(context.__prim[letter]);
    centring.push(SG.inv3(prim).map(v => Math.round(v * 1e6) / 1e6)); centring.push(prim);
}
const lists = new Map();
const matrixList = (extra) => {
    const key = JSON.stringify(extra);
    if (!lists.has(key)) { const U = SG.candidates(), list = U.slice(); for (const K of extra) for (const u of U.slice(0, LIMITS.conversion.matrixCandidates)) list.push(SG.mul3(u, K)); lists.set(key, list); }
    return lists.get(key);
};
const det = m => m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]);
const rotations = ops => new Set(ops.map(o => o.r.join(','))).size;
const signatures = new Map();

// Name the maximal subgroups of a setting for a cell, as the dialog does.
function nameSubgroups(settingId, cell) {
    const seen = new Set(), rows = [];
    for (const cand of Subgroups.enumerate(opsOf(setting(settingId)))) {
        const key = `${cand.kind}|${cand.index}|` + cand.ops.map(o => o.r.map(Math.round).join('') + o.t.map(v => v.toFixed(3)).join(',')).sort().join(';') + '|' + cand.B.map(v => v.toFixed(3)).join(',');
        if (seen.has(key)) continue;
        seen.add(key);
        const basis = reduceBasis(cell, cand), subSignature = SG.signature(cand.ops);
        const row = { kind: cand.kind, index: cand.index, name: null, cell: SG.transformCell(cell, basis.B), volumeRatio: null };
        for (const T of entries) {
            const letter = String(T.setting.centering || 'P').charAt(0);
            if (T.setting.ops.length !== cand.nrep * (MULTIPLICITY[letter] || 1)) continue;
            const tOps = opsOf(T.setting);
            if (rotations(tOps) !== cand.nrep) continue;
            if (!signatures.has(T.setting.setting_id)) signatures.set(T.setting.setting_id, SG.signature(tOps));
            const targetSignature = signatures.get(T.setting.setting_id);
            if (subSignature !== null && targetSignature !== null && subSignature !== targetSignature) continue;
            const extra = letter === 'P' ? [] : centring.filter((K, k) => ['A', 'B', 'C', 'I', 'F', 'R'][k >> 1] === letter && k % 2 === 0);
            const found = SG.findTransforms(basis.ops, tOps, SG.transformCell(cell, basis.B), { matrices: matrixList(extra), limit: 1, firstHit: true, maxMisfit: Infinity });
            const hit = found.find(f => f.relation === 'same' || f.relation === 'subgroup');
            if (hit) {
                const P = SG.mul3(basis.B, hit.P);
                row.name = `${T.group.number} ${T.setting.hm || T.setting.symbol}`;
                row.number = T.group.number;
                row.entry = T;
                row.P = P;
                row.volumeRatio = Math.abs(det(P));
                break;
            }
        }
        rows.push(row);
    }
    return rows;
}

test('every maximal subgroup of R-3c is named, from a reduced basis', () => {
    const cell = { a: 4.759, b: 4.759, c: 12.991, alpha: 90, beta: 90, gamma: 120 };
    const rows = nameSubgroups('167_01', cell);
    assert.ok(rows.length >= 13, `${rows.length} subgroups`);
    assert.deepEqual(rows.filter(r => !r.name).map(r => `${r.kind}${r.index}`), [], 'unnamed subgroups');
    const t = rows.filter(r => r.kind === 't').map(r => r.number);
    // The translationengleiche ones are R3c (161), R32 (155), R-3 (148) and three conjugate C2/c (15).
    for (const number of [161, 155, 148, 15]) assert.ok(t.includes(number), `t-subgroup ${number} among ${t.join(', ')}`);
    assert.equal(t.filter(n => n === 15).length, 3);
    // The lattice basis is no longer the oblique one of the row reduction.
    for (const row of rows) assert.ok(Math.min(row.cell.alpha, row.cell.beta, row.cell.gamma) > 50, JSON.stringify(row.cell));
});

test('every maximal subgroup of Pnma and of C2/c is named', () => {
    const pnma = nameSubgroups('062_01', { a: 8.48, b: 5.40, c: 6.96, alpha: 90, beta: 90, gamma: 90 });
    assert.deepEqual(pnma.filter(r => !r.name), []);
    const t2 = pnma.filter(r => r.kind === 't').map(r => r.number).sort((a, b) => a - b);
    assert.deepEqual(t2, [11, 14, 14, 19, 26, 31, 33]);
    const c2c = nameSubgroups('015_01', { a: 9.8, b: 8.9, c: 5.3, alpha: 90, beta: 106, gamma: 90 });
    assert.deepEqual(c2c.filter(r => !r.name), []);
});

test('a change of setting is offered as the same group in the same volume, before anything else', () => {
    const cell = { a: 5.1, b: 8.2, c: 7.3, alpha: 90, beta: 103, gamma: 90 };
    const found = SG.findTransforms(opsOf(setting('014_01')), opsOf(setting('014_02')), cell, { matrices: matrixList(centring), limit: 8, maxMisfit: Infinity });
    assert.ok(found.length > 0);
    // P2_1/c to P2_1/n: a change of axes, never a cell of half the volume called "same".
    assert.equal(found[0].relation, 'same');
    assert.ok(Math.abs(Math.abs(det(found[0].P)) - 1) < 1e-9, `det ${det(found[0].P)}`);
    for (const f of found) if (f.relation === 'same') assert.ok(Math.abs(Math.abs(det(f.P)) - 1) < 1e-9, 'a "same" row keeps the volume');
});

test('a supergroup is offered only to a cell whose metric has its symmetry', () => {
    const p1bar = opsOf(setting('002_01')), p21c = opsOf(setting('014_01'));
    const triclinic = { a: 5.1, b: 6.2, c: 7.4, alpha: 80, beta: 85, gamma: 95 };
    assert.equal(SG.findTransforms(p1bar, p21c, triclinic, { limit: 8, maxMisfit: Infinity }).length, 0);
    // The same request on a cell that IS monoclinic in metric finds the supergroup.
    const monoclinic = { a: 5.1, b: 6.2, c: 7.4, alpha: 90, beta: 105, gamma: 90 };
    const found = SG.findTransforms(p1bar, p21c, monoclinic, { limit: 8, maxMisfit: Infinity });
    assert.ok(found.some(f => f.relation === 'supergroup'));
});

test('the fingerprint is the same for every setting of a group and differs between groups', () => {
    const sig = id => SG.signature(opsOf(setting(id)));
    assert.equal(sig('062_01'), sig('062_03'));           // Pnma, Pbnm
    assert.equal(sig('014_01'), sig('014_02'));           // P2_1/c, P2_1/n
    assert.notEqual(sig('016_01'), sig('019_01'));        // P222, P2_12_12_1
    assert.notEqual(sig('016_01'), sig('017_01'));        // P222, P222_1
});

test('an R subgroup in hexagonal axes keeps the R lattice flag; a decentring does not', () => {
    const cell = { a: 4.759, b: 4.759, c: 12.991, alpha: 90, beta: 90, gamma: 120 };
    const rows = nameSubgroups('167_01', cell);
    const flagOf = row => { const system = context.__classify(SG.transformCell(cell, row.P)); return { system, lattice: context.__latticeFor(system, row.entry) }; };
    // R-3, R32, R3c keep the parent cell and are R cells; so is the index-4 R-3c.
    for (const number of [148, 155, 161, 167]) {
        const row = rows.find(r => r.number === number);
        assert.ok(row, `subgroup ${number} named`);
        assert.deepEqual(flagOf(row), { system: 'hexagonal', lattice: 'R' }, `${row.name}`);
    }
    // P-3c1 (the decentring) and C2/c are primitive.
    assert.equal(flagOf(rows.find(r => r.number === 165)).lattice, null);
    assert.equal(flagOf(rows.find(r => r.number === 15)).lattice, null);
    // A rhombohedral-axes setting is a primitive cell, and only hexagonal cells carry the flag.
    assert.equal(context.__latticeFor('hexagonal', { setting: setting('166_02') }), null);
    assert.equal(context.__latticeFor('triclinic', { setting: setting('166_01') }), null);
});

test('the "from" picker offers only settings in the axes this program produces', () => {
    const offered = system => context.__compatible({ system }, entries).map(e => e.setting);
    const mono = offered('monoclinic');
    assert.ok(mono.length > 0 && mono.every(s => s.hall.includes('2y')), 'monoclinic: b-unique only');
    assert.ok(!mono.some(s => s.hall.trim() === '-P 2'), 'P112/m (c-unique) is not offered');
    assert.ok(mono.some(s => s.setting_id === '010_01'), 'P12/m1 is offered');
    const hex = offered('hexagonal');
    assert.ok(hex.some(s => s.setting_id === '166_01'), 'R-3m in hexagonal axes is offered');
    assert.ok(!hex.some(s => s.hall.includes('3*')), 'no rhombohedral-axes setting is offered');
    assert.equal(offered('orthorhombic').length, entries.filter(e => e.group.crystal_system === 'orthorhombic').length);
});

test('Convert opens on the solution\'s own group, says when it cannot, and puts an R cell on an R setting', () => {
    const from = sol => { const r = context.__defaultFrom(sol, entries.map(e => ({ ...e, label: e.setting.setting_id }))); return { keep: r.keep, note: r.note }; };
    // Its own group, offered: kept, nothing said.
    assert.deepEqual(from({ system: 'hexagonal', ownSetting: '166_01' }), { keep: '166_01', note: '' });
    // Its own group in rhombohedral axes, which this cell is not written in: said, not swapped silently.
    const rhombo = from({ system: 'hexagonal', lattice: 'R', ownSetting: '166_02' });
    assert.match(rhombo.note, /\(166_02\) is written for other axes than this cell's/);
    // ...and, being an R cell, it opens on an R setting in hexagonal axes rather than on P3.
    assert.equal(rhombo.keep, '146_01');
    // An R cell with no group of its own: an R setting too.
    assert.deepEqual(from({ system: 'hexagonal', lattice: 'R' }), { keep: '146_01', note: '' });
    // A primitive hexagonal cell with none: the list's own default (no choice made here).
    assert.deepEqual(from({ system: 'hexagonal' }), { keep: null, note: '' });
    // A c-unique monoclinic group for a b-unique cell: said.
    const mono = from({ system: 'monoclinic', ownSetting: entries.find(e => e.group.crystal_system === 'monoclinic' && e.setting.hall.trim() === '-P 2').setting.setting_id });
    assert.equal(mono.keep, null);
    assert.match(mono.note, /is not offered/);
});
