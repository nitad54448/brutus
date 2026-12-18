// js/dialogs/context-menu.js
// Right-click menu on the solutions table.
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

// Context Menu Logic
const contextMenu = document.getElementById('context-menu');
let ctxMenuTargetIndex = -1;
// Row indices index into displayedSolutions (what is rendered). Resolving
// the object here and then looking it up by identity in `solutions` keeps
// erase / MC / report acting on the row the user actually clicked.
const ctxTargetSolution = () =>
    (ctxMenuTargetIndex > -1 ? (displayedSolutions[ctxMenuTargetIndex] || null) : null);
// 1. The actions are reached from the Solution menu in the header (js/core/shell.js),
// which points ctxMenuTargetIndex at the selected solution and clicks the matching
// ctx-* element below. The element stays hidden: it is only the hook.
const solutionMenuTarget = (id) => {
    if (typeof isIndexing !== 'undefined' && isIndexing) return;
    if (!selectedSolution) return;
    ctxMenuTargetIndex = displayedSolutions.indexOf(selectedSolution);
    document.getElementById(id).click();
};
// 2. Hide Menu on any click elsewhere
document.addEventListener('click', () => {
    contextMenu.style.display = 'none';
});
// 3. Action: Erase Solution
// Erase is immediate, and one slip of the mouse in the Solution menu used to
// cost a solution for good. The last erased solution can be put back: by the
// Undo button of the message that follows, or with Ctrl+Z. It is forgotten as
// soon as the list is rebuilt by something else (a run, a load, a project).
let lastErased = null;   // { solution, index, list, marks }
const undoErase = () => {
    const undo = lastErased;
    lastErased = null;
    if (!undo || isIndexing || solutions !== undo.list || solutions.includes(undo.solution)) return false;
    // The pair marks the erase removed from the other rows.
    for (const [sol, alt, altOf] of undo.marks) {
        if (alt) sol._symAlt = alt; else delete sol._symAlt;
        if (altOf) sol._symAltOf = altOf; else delete sol._symAltOf;
    }
    solutions.splice(Math.min(undo.index, solutions.length), 0, undo.solution);
    displayedSolutions = listedSolutions();
    ui.reportButton.disabled = false;
    const hbReport = document.getElementById('hb-report');
    if (hbReport) hbReport.disabled = false;
    if (ui.solutionsLed.classList.contains('gray')) ui.solutionsLed.className = 'led-indicator green';
    updateSolutionsTable();
    applySolutionSelection(undo.solution);
    updateAllMarkers();
    if (typeof refreshWorkspaceStatus === 'function') refreshWorkspaceStatus();
    showStatus('Solution restored.', 'success', 3000);
    return true;
};
document.addEventListener('keydown', (e) => {
    if (!lastErased || !(e.ctrlKey || e.metaKey) || e.shiftKey || String(e.key).toLowerCase() !== 'z') return;
    const el = e.target;
    // In a field Ctrl+Z belongs to the field.
    if (el && (el.tagName === 'INPUT' || el.tagName === 'TEXTAREA' || el.tagName === 'SELECT' || el.isContentEditable)) return;
    // Nor behind a dialog: the restore also SELECTS the solution, and Explore
    // Space Group, Convert, Refine and Test Space Group act on the selected
    // one, so a Ctrl+Z on a button of the open dialog moved its target.
    if (document.querySelector('dialog[open], #mc-overlay.open, #sg-overlay.open, #save-menu-overlay.open, ' +
                               '#unload-overlay.open, #notice-overlay.open')) return;
    if (undoErase()) e.preventDefault();
});
document.getElementById('ctx-erase').addEventListener('click', () => {
    const target = ctxTargetSolution();
    if (target) {
        // Remove from main list by identity, not by rendered row index.
        const k = solutions.indexOf(target);
        // Before anything is changed: what Undo needs to put back.
        const marksBefore = solutions.map(sol => [sol, sol._symAlt, sol._symAltOf]);
        if (k > -1) solutions.splice(k, 1);
        lastErased = k > -1 ? { solution: target, index: k, list: solutions, marks: marksBefore.filter(m => m[0] !== target) } : null;
        // Its partner in a sieve pair (js/indexing/solutions.js) no longer has
        // a second description listed: drop the mark that names it.
        if (target._symAlt || target._symAltOf) {
            const same = (x) => x.system === target.system && x.a === target.a && x.m20 === target.m20;
            for (const s of solutions) for (const f of ['_symAlt', '_symAltOf']) {
                if (!s[f]) continue;
                s[f] = s[f].filter(x => !same(x));
                if (!s[f].length) delete s[f];
            }
        }

        // Re-sync displayed list
        displayedSolutions = listedSolutions();

        if (selectedSolution === target) {
            applySolutionSelection(null);
        }

        ui.reportButton.disabled = (solutions.length === 0);
        const hbReport = document.getElementById('hb-report');
        if (hbReport) hbReport.disabled = (solutions.length === 0);
        if (solutions.length === 0) {
            ui.solutionsLed.className = 'led-indicator gray';
        }

        updateSolutionsTable();
        updateAllMarkers(); // Clear blue lines if we deleted the selected one
        if (typeof refreshWorkspaceStatus === 'function') refreshWorkspaceStatus();
        ctxMenuTargetIndex = -1;
        if (lastErased) {
            const what = `${target.system} cell, V ${Number(target.volume || 0).toFixed(0)} \u00C5\u00B3, M20 ${Number(target.m20 || 0).toFixed(1)}`;
            showStatus(`Erased the ${what}.`, 'info', 12000, { label: 'Undo (Ctrl+Z)', run: undoErase });
        }
    }
});
