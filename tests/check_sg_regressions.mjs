// Test Space Group scoring: the margin a cell carries out of the table, and how
// the impurity allowance is spent.
// Run: node --test tests/check_sg_regressions.mjs
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import vm from 'node:vm';
import test from 'node:test';

const read = path => readFileSync(new URL('../' + path, import.meta.url), 'utf8');
const context = vm.createContext({ console, URL });
for (const match of read('js/crystallography/manifest.js').matchAll(/^\s*'([^']+\.js)',\s*$/gm)) {
    const file = 'js/crystallography/' + match[1];
    vm.runInContext(read(file), context, { filename: file });
}
const run = code => vm.runInContext(code, context);

test('when every class is falsified, no row carries a margin, let alone a decisive one', () => {
    const r = run(`(() => {
        const lead = {score:10, nHardEff:3, mode:'mc'}, next = {score:5, nHardEff:4, mode:'mc'};
        const solo = {score:1, nHardEff:2, mode:'mc'};
        const m = sgRowMargin([lead, next], lead), single = sgRowMargin([solo], solo);
        return { m, single, decisive: [m, single].map(v => sgMarginSummary(v).decisive) };
    })()`);
    // The least-bad falsified row led the next by 5 nats and was stamped decisive;
    // alone, it read "the only class the data do not contradict".
    assert.equal(r.m, -Infinity);
    assert.equal(r.single, -Infinity);
    assert.deepEqual(Array.from(r.decisive), [false, false]);
});

test('a lone fully refined class beside stage-1 survivors has no margin, not an infinite one', () => {
    const r = run(`(() => {
        const mc = {score:40, nHardEff:0, mode:'mc'}, ls = {score:20, nHardEff:0, mode:'ls'};
        const rows = [mc, ls];
        return { row: sgRowMargin(rows, mc), table: sgMarginInfo(rows).margin, summary: sgMarginSummary(sgRowMargin(rows, mc)),
                 alone: sgRowMargin([mc], mc) };
    })()`);
    assert.equal(r.row, null);
    assert.equal(r.table, null);
    assert.equal(r.summary.decisive, false);
    assert.match(r.summary.text, /no other surviving class was refined to the same depth/);
    // Genuinely alone (nothing else survives at any depth): still Infinity.
    assert.equal(r.alone, Infinity);
});

test('the dialog note states a missing margin in words, whichever depth the leader was refined to', () => {
    // noteFor() is local to the Run handler: lifted out by its markers and run on its own.
    const dialog = read('js/dialogs/space-group-mc.js');
    const from = dialog.indexOf('const noteFor = (ranked) => {'), to = dialog.indexOf('const finish = (note) => {');
    assert.ok(from > 0 && to > from, 'noteFor() not found in the dialog');
    run('var wilson = null;\n' + dialog.slice(from, to) + '\nglobalThis.__noteFor = noteFor;');
    const note = rows => run(`__noteFor(${rows})`);
    const row = (label, score, mode, hard = 0) =>
        `{label:'${label}', score:${score}, nHardEff:${hard}, mode:'${mode}', nClean:1, nInformative:2, hardViolations:${hard}, pHat:0.5}`;
    // Refine top = 1: one fully refined survivor beside a stage-1 survivor (the falsified row is ignored).
    const mcLead = note(`[${row('P---', 40, 'mc')}, ${row('P-c-', 30, 'ls')}, ${row('I---', 50, 'mc', 4)}]`);
    assert.match(mcLead, /^Best: P--- - no other surviving class was refined to the same depth, so no margin can be stated \(raise "Refine top classes"/);
    assert.match(mcLead, /Compared among the 1 fully refined class\(es\)/);
    assert.ok(!/NaN|null|undefined|Infinity/.test(mcLead), mcLead);
    // A stage-1 row ahead of every refined one: no "refined as far" claim, no Refine top hint.
    const lsLead = note(`[${row('P-c-', 50, 'ls')}, ${row('P---', 40, 'mc')}]`);
    assert.match(lsLead, /^Best: P-c- - no other surviving class was refined to the same depth, so no margin can be stated,/);
    assert.match(lsLead, /refined by least squares only \(stage 1\)/);
    assert.ok(!/Refine top/.test(lsLead), lsLead);
    // A real margin is still printed as one.
    const finite = note(`[${row('P---', 40, 'mc')}, ${row('P-c-', 35, 'mc')}]`);
    assert.match(finite, /ahead of the runner-up by 5\.0 nats/);
});

test('the impurity allowance forgives hard violations, then unindexed peaks, then soft ones', () => {
    const r = run(`(() => {
        const stats = { violations: [ {rel:0.8}, {rel:0.03, weak:true}, {rel:0.2, ambiguous:true}, {rel:0.6, ka2:true} ],
                        unindexed: 2, unindexedRel: [0.5, 0.02] };
        const hard = k => k.violations.filter(v => !v.ka2 && !v.weak && !v.ambiguous).length;
        const at = n => sgApplyImpurityAllowance(stats, n);
        const k1 = at(1), k2 = at(2), k3 = at(3), k4 = at(4), k6 = at(6), k9 = at(9);
        const scored = sgScoreFromStats({ ...stats, indexed: 20, nViolations: 4, nClean: 0, nInformative: 0,
                                         nAllowedInRange: 20, nAllowedObserved: 20 }, 0.5, { impurityAllowance: 1, system: 'cubic' });
        return { hard1: hard(k1), viol1: k1.violations.length, unidx1: k1.nUnindexed,
                 viol2: k2.violations.length, unidx2: k2.nUnindexed,
                 viol3: k3.violations.length, unidx3: k3.nUnindexed,
                 weakDropped4: !k4.violations.some(v => v.weak), viol4: k4.violations.length,
                 left6: k6.violations.length, unidx6: k6.nUnindexed,
                 left9: k9.violations.length, unidx9: k9.nUnindexed,
                 untouched: at(0) === undefined ? null : at(0).violations === stats.violations,
                 nHardEff: scored.nHardEff };
    })()`);
    // One hard line beside three soft ones: an allowance of 1 must take the hard one.
    assert.equal(r.hard1, 0);
    assert.equal(r.viol1, 3);
    assert.equal(r.unidx1, 2);
    assert.equal(r.nHardEff, 0);
    // Then the unindexed peaks (each costs more than any soft violation)...
    assert.equal(r.viol2, 3);
    assert.equal(r.unidx2, 1);
    assert.equal(r.viol3, 3);
    assert.equal(r.unidx3, 0);
    // ...and only then the soft ones, weakest first.
    assert.ok(r.weakDropped4);
    assert.equal(r.viol4, 2);
    assert.equal(r.left6, 0);
    assert.equal(r.unidx6, 0);
    // A budget larger than the pile forgives everything and never goes negative.
    assert.equal(r.left9, 0);
    assert.equal(r.unidx9, 0);
    // No allowance: the input is returned as it is.
    assert.equal(r.untouched, true);
});

test('the allowance spends on what costs most: forgiving an unindexed peak beats forgiving a soft line', () => {
    const r = run(`(() => {
        const base = { indexed: 20, nClean: 0, nInformative: 0, nAllowedInRange: 20, nAllowedObserved: 20 };
        const stats = { ...base, violations: [ {rel:0.02, weak:true, pLocal:0.999} ], nViolations: 1,
                        unindexed: 1, unindexedRel: [0.9] };
        // Allowances 0 and 1 share the same base epsilon (one stray peak is always
        // assumed), so the difference between them is exactly what the unit bought.
        const score = n => sgScoreFromStats(stats, 0.5, { impurityAllowance: n, system: 'cubic' }).score;
        const soft = Math.log(sgViolationEps(stats.violations[0], 0.05) / 0.999);
        return { gain: score(1) - score(0), soft, unidx: Math.log(SG_EPS.unindexed) };
    })()`);
    assert.ok(r.unidx < r.soft, 'an unindexed peak must cost more than the dearest soft line');
    // An allowance of one is spent on the unindexed peak, not on the soft line.
    assert.ok(Math.abs(r.gain + r.unidx) < 1e-9, `gain ${r.gain}, unindexed ${r.unidx}`);
});

test('the allowance copes with unindexed peaks that carry no height, or fewer heights than peaks', () => {
    const r = run(`(() => {
        const a = sgApplyImpurityAllowance({ violations: [], unindexed: 3, unindexedRel: [null, 0.1] }, 2);
        const b = sgApplyImpurityAllowance({ violations: [{rel:null}], unindexed: 2 }, 2);
        return { a: a.nUnindexed, bViol: b.violations.length, bUnidx: b.nUnindexed };
    })()`);
    assert.equal(r.a, 1);
    assert.equal(r.bViol, 0);
    assert.equal(r.bUnidx, 1);
});
