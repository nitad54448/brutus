// js/dialogs/refine-mc.js
// Refine MC dialog: Monte-Carlo polishing of one cell.
//
// Classic script, loaded in order by index.html (see the list there); its
// top-level names are shared with the other app scripts.

// 3c. Action: Refine MC
// Least squares converges to the nearest minimum of the RESIDUAL, but M20 is
// not the residual: a cell a few tenths of a percent away can index more
// lines and score considerably higher. This runs a symmetry-constrained
// stochastic search around the selected cell (and around the next best ones,
// if the user asks for more than one) and keeps only cells that beat their
// parent's M20. Zero is a search dimension whenever "Refine Zero" is on.
let mcRunning = false;
let mcStopRequested = false;   // set by Stop / Esc during a run: finish the current restart, keep the best so far
// The solution the dialog was opened on. Captured at open, as Space Group MC
// does: re-resolving the clicked ROW at Apply time picked up a different cell
// whenever the table had been re-rendered in between (a run still filling it,
// a re-sort), so the title and the refined cell disagreed.
let mcParent = null;
const mcOverlay = document.getElementById('mc-overlay');
const mcMsg = document.getElementById('mc-msg');
const mcApplyBtn = document.getElementById('mc-apply');
const mcCancelBtn = document.getElementById('mc-cancel');
let mcReturnFocus = null;
const closeMcModal = () => {
    // During a run the same gesture (the Cancel button, now Stop, or Esc) asks it to
    // stop; the dialog closes or reports once the current restart has ended.
    if (mcRunning) { mcStopRequested = true; mcMsg.textContent = 'Stopping after the current run...'; return; }
    mcOverlay.classList.remove('open');
    if (mcReturnFocus?.isConnected && mcReturnFocus.getClientRects().length) mcReturnFocus.focus();
    if (document.activeElement !== mcReturnFocus || mcOverlay.contains(document.activeElement))
        document.querySelector('#solution-menu > summary').focus();
};
document.getElementById('ctx-mc').addEventListener('click', () => {
    const parent = ctxTargetSolution();
    if (!parent) return;
    if (typeof monteCarloRefineCell !== 'function') {
        showStatus('Monte-Carlo refinement is unavailable (crystallography scripts not loaded).', 'error', 5000);
        return;
    }
    if (!parent.system || typeof MC_NPAR === 'undefined' || !MC_NPAR[parent.system]) {
        showStatus('This solution has no crystal system the MC can constrain.', 'error', 4000);
        return;
    }
    mcParent = parent;

    document.getElementById('mc-title').textContent =
        `Refine - ${parent.system}, a=${parent.a.toFixed(4)}` +
        (parent.b ? `, b=${parent.b.toFixed(4)}` : '') +
        (parent.c ? `, c=${parent.c.toFixed(4)}` : '');
    mcMsg.textContent = '';
    mcMsg.classList.remove('info');
    ['mc-iterations', 'mc-restarts']
        .forEach(id => document.getElementById(id).classList.remove('invalid'));
    mcApplyBtn.disabled = false;
    mcApplyBtn.textContent = 'Apply';
    mcReturnFocus = document.activeElement;
    mcOverlay.classList.add('open');
    contextMenu.style.display = 'none';
    document.getElementById('mc-iterations').focus();
});
// Clear the error highlight as soon as the user starts fixing a field.
['mc-iterations', 'mc-restarts'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('input', () => el.classList.remove('invalid'));
});
document.getElementById('mc-cancel').addEventListener('click', closeMcModal);
// A click outside closes the dialog, but does not stop a run: that takes Stop or Esc.
mcOverlay.addEventListener('click', (e) => { if (e.target === mcOverlay && !mcRunning) closeMcModal(); });
document.addEventListener('keydown', (e) => {
    if (!mcOverlay.classList.contains('open')) return;
    if (e.key === 'Escape' && mcOverlay.classList.contains('open')) closeMcModal();
    if (e.key === 'Tab') {
        const controls = [...mcOverlay.querySelectorAll('input, button')].filter(el => !el.disabled);
        const first = controls[0], last = controls[controls.length - 1];
        if (e.shiftKey && document.activeElement === first) { e.preventDefault(); last.focus(); }
        else if (!e.shiftKey && document.activeElement === last) { e.preventDefault(); first.focus(); }
    }
});
document.addEventListener('focusin', e => {
    if (mcOverlay.classList.contains('open') && !mcOverlay.contains(e.target))
        document.getElementById('mc-iterations').focus();
});
mcApplyBtn.addEventListener('click', () => {
    if (mcRunning) return;
    const parent = mcParent;
    if (!parent) { closeMcModal(); return; }

    // --- read and validate the three parameters -------------------------
    const mcInputIds = ['mc-iterations', 'mc-restarts'];
    mcInputIds.forEach(id => document.getElementById(id).classList.remove('invalid'));
    const readInt = (id, label) => {
        const el = document.getElementById(id);
        const lo = Number(el.min), hi = Number(el.max);
        const raw = el.value.trim();
        const v = Math.trunc(Number(raw));
        let error = null;
        if (raw === '' || !isFinite(v)) error = `${label} must be a number.`;
        else if (v < lo || v > hi) error = `${label} must be between ${lo} and ${hi}.`;
        if (error) { el.classList.add('invalid'); return { error }; }
        return { value: v };
    };
    const rIt  = readInt('mc-iterations', 'Iterations');
    const rRes = readInt('mc-restarts', 'Restarts');
    for (const r of [rIt, rRes]) {
        if (r.error) { mcMsg.classList.remove('info'); mcMsg.textContent = r.error; return; }
    }
    const nIterations = rIt.value, nRestarts = rRes.value;

    const wl = getWavelength();
    const te = getTthError();
    const tMin = parseFloat(ui.tthMinSlider.value);
    const tMax = parseFloat(ui.tthMaxSlider.value);
    const imp = getImpurityPeaks();
    const rz = !!(ui.refineZeroCheckbox && ui.refineZeroCheckbox.checked);
    // Ka2-suspect peaks are left out of the refinement and the figures of
    // merit, exactly as indexing leaves them out: the parent's M20 was computed
    // without them, so including them made the comparison below meaningless,
    // and two or more of them in the first 20 lines (more than the impurity
    // allowance) zeroed M20 for every trial cell. The absence analysis still
    // sees them, as soft evidence, as it does after indexing.
    const inRange = pickedPeaks.filter(p => p.tth >= tMin && p.tth <= tMax);
    const pk = inRange.filter(p => !p.ka2Suspect);
    const minReq = BRUTUS_LIMITS.search.minIndexed[parent.system];
    if (pk.length < minReq) {
        mcMsg.classList.remove('info');
        mcMsg.textContent = `Not enough peaks in the 2-theta range (need at least ${minReq} for ${parent.system}).`;
        return;
    }
    if (!isFinite(wl) || wl <= 0) {
        mcMsg.classList.remove('info');
        mcMsg.textContent = 'Invalid wavelength.';
        return;
    }
    // A cell outside the search limits cannot be refined at all (every trial is
    // rejected), which used to be reported as "no improvement, try more
    // iterations". A cell from Convert, three or four times the volume of its
    // parent, gets here easily.
    if (typeof cellWithinPhysicalLimits === 'function' && !cellWithinPhysicalLimits(parent, { max_volume: getMaxVolume() })) {
        mcMsg.classList.remove('info');
        mcMsg.textContent = `This cell (V = ${Number(parent.volume || 0).toFixed(1)} Å³) is outside the search limits ` +
            `(Max Volume ${getMaxVolume()} Å³, or an axis or angle out of range), so it cannot be refined. Raise Max Volume on the Indexing tab.`;
        return;
    }

    // --- build the state object the MC expects --------------------------
    // Same shape refineAndTestSolution uses in the worker, so the tolerances
    // and figures of merit come out identical to the rest of the program.
    let mcState;
    try {
        // Ka1 lines (p.lambda) are mapped to this wavelength inside
        // getSortedPeaks; d_min follows from the mapped maximum.
        const sorted = getSortedPeaks(pk, wl);
        const d_min = wl / (2 * Math.sin(sorted.tth_max_deg * Math.PI / 360));
        if (!isFinite(d_min) || d_min <= 0) throw new Error('bad d_min');
        mcState = {
            q_obs: sorted.q_obs,
            original_indices: sorted.original_indices,
            tth_obs_rad: sorted.tth_obs_rad,
            peaks_sorted_by_q: sorted.peaks_sorted_by_q,
            N_FOR_M20: BRUTUS_LIMITS.search.meritPeaks,
            q_max: 1 / (d_min * d_min),
            d_min: d_min,
            foundSolutions: [],
            foundSolutionMap: new Map()
        };
    } catch (err) {
        mcMsg.classList.remove('info');
        mcMsg.textContent = 'Could not prepare peak list: ' + (err.message || 'unknown');
        return;
    }

    const mcData = {
        peaks: pk, wavelength: wl, tth_error: te,
        max_volume: getMaxVolume(),
        impurity_peaks: imp, refineZero: rz
    };

    // --- run --------------------------------------------------------------
    // One restart per timer tick, with the seeds and the selection rule of
    // monteCarloRefineCell, so the result is the one the single blocking call
    // gave. The page used to freeze for the whole refinement (twenty restarts
    // of twenty thousand steps is a long time to look at a dead window), with
    // no progress and no way out. Between restarts the dialog now says where
    // it is, and Stop (the Cancel button, or Esc) ends the run and keeps the
    // best cell found so far.
    mcRunning = true;
    mcStopRequested = false;
    mcApplyBtn.disabled = true;
    mcApplyBtn.textContent = 'Running...';
    mcCancelBtn.textContent = 'Stop';
    mcMsg.classList.add('info');
    mcMsg.textContent = `Refining: run 1 of ${nRestarts} (${nIterations} iterations each)...`;

    let best = null, bestM20 = -Infinity, bestMAll = -Infinity, failure = null, runsDone = 0;
    const better = (cand) => {
        const m = isFinite(cand.m20) ? cand.m20 : -Infinity, ma = isFinite(cand.m_all) ? cand.m_all : -Infinity;
        if (m > bestM20 + 1e-9 || (Math.abs(m - bestM20) <= 1e-9 && ma > bestMAll + 1e-9)) { best = cand; bestM20 = m; bestMAll = ma; }
    };
    const finish = () => {
        const stopped = mcStopRequested && runsDone < nRestarts;
        mcRunning = false;
        mcStopRequested = false;
        mcApplyBtn.disabled = false;
        mcApplyBtn.textContent = 'Apply';
        mcCancelBtn.textContent = 'Cancel';
        const res = best;

        if (failure) {
            mcMsg.classList.remove('info');
            mcMsg.textContent = 'Refinement failed: ' + failure;
            return;
        }
        // The baseline is the parent's M20 recomputed on the CURRENT peaks
        // (res.mcFrom.m20): parent.m20 dates from indexing, and peak edits
        // since then would make the comparison and the report meaningless.
        const baseM20 = res && res.mcFrom && isFinite(res.mcFrom.m20) ? res.mcFrom.m20 : (parent.m20 || 0);
        if (!res || !isFinite(res.m20) || res.m20 <= baseM20) {
            mcMsg.classList.remove('info');
            mcMsg.textContent = stopped
                ? `Stopped after ${runsDone} of ${nRestarts} runs: no improvement on this cell's M20 so far.`
                : `No improvement on this cell's M20 for the current peak list. ` +
                  `Try more iterations or restarts.`;
            return;
        }

        // The MC is deterministic (fixed seeds): run again on the same cell and
        // peaks it finds the same child, and each Apply used to list it once
        // more. An identical cell already in the list is selected instead.
        const sameCell = (s) => s.system === res.system && (s.lattice || 'P') === (res.lattice || 'P') &&
            ['a', 'b', 'c', 'alpha', 'beta', 'gamma', 'zero_correction'].every(k => {
                const x = Number(s[k] ?? 0), y = Number(res[k] ?? 0);
                return Math.abs(x - y) <= 1e-6 * Math.max(1, Math.abs(y));
            });
        const already = solutions.find(s => s !== parent && sameCell(s));
        if (already) {
            closeMcModal();
            if (typeof applySolutionSelection === 'function') applySolutionSelection(already);
            showStatus(`This refined cell is already listed (M20 ${Number(already.m20 || 0).toFixed(2)}): ` +
                       'it has been selected, not added again.', 'info', 6000);
            return;
        }

        res._fitContext = `refine-mc:${Date.now()}`;
        try {
            res.analysis = analyzeSystematicAbsences(res, inRange, spaceGroupData, wl, te, tMax, imp, tMin);
        } catch (err) { res.analysis = null; }

        // Place the refined cell immediately above its parent rather than at
        // the end of the list. The two are meant to be read together -- the
        // whole point is comparing the child against the cell it came from --
        // and appending would strand it wherever the ledger happens to end.
        // A higher M20 also means the default ranking would put it above the
        // parent anyway, so this matches where a re-sort would land it.
        const parentIdx = solutions.indexOf(parent);
        if (parentIdx >= 0) solutions.splice(parentIdx, 0, res);
        else solutions.push(res);
        displayedSolutions = listedSolutions();
        updateSolutionsTable();
        updateAllMarkers();
        closeMcModal();
        showStatus(
            `MC refined: M20 ${baseM20.toFixed(2)} -> ${res.m20.toFixed(2)}` +
            (stopped ? ` (stopped after ${runsDone} of ${nRestarts} runs)` : ''),
            'success', 8000);
    };
    const runOne = (r) => {
        if (mcStopRequested || r >= nRestarts) { finish(); return; }
        try {
            const cand = monteCarloRefineCell(parent, mcData, mcState, { iterations: nIterations, restarts: 1, seed: 12345 + r * 7919 });
            if (cand) better(cand);
        } catch (err) {
            failure = err && err.message ? err.message : 'unknown error';
            console.warn('MC refinement failed:', err);
            finish();
            return;
        }
        runsDone = r + 1;
        if (runsDone < nRestarts && !mcStopRequested) {
            mcMsg.textContent = `Refining: run ${runsDone + 1} of ${nRestarts}` +
                (best ? ` \u2014 best M20 so far ${bestM20.toFixed(2)}` : '') + '...';
        }
        setTimeout(() => runOne(r + 1), 16);  // one frame: the page repaints, and a Stop can arrive
    };
    setTimeout(() => runOne(0), 0);
});
