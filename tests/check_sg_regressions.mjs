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
    assert.match(r.summary.text, /no other class was refined as far/);
    // Genuinely alone (nothing else survives at any depth): still Infinity.
    assert.equal(r.alone, Infinity);
});

test('the impurity allowance forgives hard violations before soft ones', () => {
    const r = run(`(() => {
        const stats = { violations: [ {rel:0.8}, {rel:0.03, weak:true}, {rel:0.2, ambiguous:true}, {rel:0.6, ka2:true} ],
                        unindexed: 2, unindexedRel: [0.01, 0.02] };
        const hard = k => k.violations.filter(v => !v.ka2 && !v.weak && !v.ambiguous).length;
        const k1 = sgApplyImpurityAllowance(stats, 1), k2 = sgApplyImpurityAllowance(stats, 2);
        const k6 = sgApplyImpurityAllowance(stats, 6);
        const scored = sgScoreFromStats({ ...stats, indexed: 20, nViolations: 4, nClean: 0, nInformative: 0,
                                         nAllowedInRange: 20, nAllowedObserved: 20 }, 0.5, { impurityAllowance: 1, system: 'cubic' });
        return { hard1: hard(k1), soft1: k1.violations.length, unidx1: k1.nUnindexed,
                 weakDropped2: !k2.violations.some(v => v.weak), unidx2: k2.nUnindexed,
                 left6: k6.violations.length, unidx6: k6.nUnindexed, nHardEff: scored.nHardEff };
    })()`);
    // One hard line beside three soft ones: an allowance of 1 must take the hard one.
    assert.equal(r.hard1, 0);
    assert.equal(r.soft1, 3);
    assert.equal(r.unidx1, 2);
    assert.equal(r.nHardEff, 0);
    // Then the soft ones, weakest first, and the unindexed peaks last.
    assert.ok(r.weakDropped2);
    assert.equal(r.unidx2, 2);
    assert.equal(r.left6, 0);
    assert.equal(r.unidx6, 0);
});
