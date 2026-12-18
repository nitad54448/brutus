// js/crystallography/refine.js
// Candidate refinement (refineAndTestSolution) and the CPU cubic / tetragonal / hexagonal searches.
//
// Part of the crystallography code (formerly worker-logic.js). The same files
// run on the main thread (index.html) and in both workers, which load them
// through manifest.js, so nothing here may touch the DOM.

// --- CORE REFINEMENT AND ANALYSIS FUNCTION ---
function refineAndTestSolution( initialParams, data, state, postMessage_func ) {
    const { wavelength, tth_error, max_volume, impurity_peaks, refineZero } = data;
    const { q_obs, original_indices, tth_obs_rad, peaks_sorted_by_q, N_FOR_M20, min_m20, q_max, d_min, foundSolutions, foundSolutionMap } = state;

    // --- Single exit function ---
    // Only a real solution is ever posted.
    // The M(20) this call reached for the cell it refined (0 when it never got
    // that far). The R-lattice probe below reads it from its recursive call.
    let refinedM20 = 0, rTwinM20 = -1;
    const exitFunction = (payload = null) => {
        if (payload) {
            postMessage_func({ type: 'solution', payload: payload });
        }
        return refinedM20;
    };

    // --- Rejection accounting -------------------------------------------
    const diag = state.diag;
    const bump = (k) => { if (diag) diag[k] = (diag[k] || 0) + 1; };
    if (diag) diag.trials = (diag.trials || 0) + 1;

    if (!initialParams || !initialParams.system) {
        bump('badParams');
        return exitFunction();
    }
    
    const { system } = initialParams;

    const limits = getPhysicalLimits(data);
    const min_lp_check = limits.minAxis, max_lp_check = limits.maxAxis;
    const axes_to_check = [initialParams.a, initialParams.b ?? initialParams.a, initialParams.c ?? initialParams.a];
    const angles_to_check = [initialParams.alpha ?? 90, initialParams.beta ?? 90, initialParams.gamma ?? 90];

    // Explicitly validate both linear dimensions and angles against NaN/Infinity and physical limits
    if (axes_to_check.some(p => !isFinite(p) || p < min_lp_check || p > max_lp_check) ||
        angles_to_check.some(a => !isFinite(a) || a < limits.minAngle || a > limits.maxAngle)) {
        bump('axisRange');
        return exitFunction(); 
    }
    
    const initial_cell_volume = getVolume(initialParams);
    // !(vol >= 20) safely catches NaN, 0, and negative volumes
    if (!(initial_cell_volume >= limits.minVolume) || !(initial_cell_volume <= max_volume) || !isFinite(initial_cell_volume)) {
        if (isFinite(initial_cell_volume)) {
            if (initial_cell_volume > max_volume) {
                bump('volumeTooLarge');
                if (diag) diag.volOverMin = Math.min(diag.volOverMin ?? Infinity, initial_cell_volume);
            } else {
                bump('volumeTooSmall');
            }
        } else {
            bump('volumeInvalid');
        }
        return exitFunction();
    }
    if (diag) {
        diag.volPassed = (diag.volPassed || 0) + 1;
        diag.volMin = Math.min(diag.volMin ?? Infinity, initial_cell_volume);
        diag.volMax = Math.max(diag.volMax ?? -Infinity, initial_cell_volume);
    }

    const local_get_q_tolerance = (idx) => get_q_tolerance(idx, tth_obs_rad, wavelength, tth_error);
    const min_indexed = BRUTUS_LIMITS.search.minIndexed;
    let final_solution_to_post = null;
    const n_20 = Math.min(N_FOR_M20, peaks_sorted_by_q.length);
    const n_all = peaks_sorted_by_q.length;
    const all_possible_reflections = generateHKL_for_worker(initialParams, q_max, d_min, wavelength);
    
    if (all_possible_reflections.length === 0) {
        bump('noReflections');
        return exitFunction();
    }

    // --- REFINEMENT LOGIC ---
    {
        // `quiet`: a trial of the zero scan below, or round 2; their failures
        // are expected (round 1 stands) and must not inflate the diagnostics
        // that explain an empty run. `reflections`: the line list to pair
        // with, the starting cell's unless round 2 passes its own.
        const pair_and_fit = (zero_corr_deg, quiet = false, reflections = all_possible_reflections) => {
            const cands = [];
            for (let i = 0; i < n_all; i++) {
                const original_idx = original_indices[i];
                let q_to_match;
                if (Math.abs(zero_corr_deg) > 1e-9) {
                    const corrected_tth_rad = tth_obs_rad[original_idx] - zero_corr_deg * RAD;
                    if (!(corrected_tth_rad > 0 && corrected_tth_rad < Math.PI)) continue;
                    q_to_match = (4 * Math.sin(corrected_tth_rad / 2) ** 2) / (wavelength ** 2);
                } else {
                    q_to_match = q_obs[i];
                }
                const tolerance = local_get_q_tolerance(original_idx);
                let best_match_idx = -1, min_diff = Infinity;
                let low = 0, high = reflections.length - 1;
                while (low <= high) { let mid = Math.floor((low + high) / 2); if (reflections[mid].q < q_to_match) low = mid + 1; else high = mid - 1; }
                for (let j = Math.max(0, high - 1); j <= Math.min(reflections.length - 1, low + 1); j++) {
                    const diff = Math.abs(reflections[j].q - q_to_match);
                    if (diff < min_diff) { min_diff = diff; best_match_idx = j; }
                }
                if (best_match_idx !== -1 && min_diff < tolerance) {
                    cands.push({ i, original_idx, best_match_idx, min_diff, q_to_match });
                }
            }
            // Closest peak wins a contested reflection.
            cands.sort((a, b) => a.min_diff - b.min_diff);
            const used = new Set();
            const claimed = [];
            for (const c of cands) {
                if (used.has(c.best_match_idx)) continue;
                used.add(c.best_match_idx);
                claimed.push(c);
            }
            claimed.sort((a, b) => a.i - b.i);
            const indexed_pairs = [];
            const peak_indices = [];
            for (const c of claimed) {
                const { h, k, l } = reflections[c.best_match_idx];
                indexed_pairs.push({ q_obs: q_obs[c.i], q_corr: c.q_to_match, hkl: [h, k, l] });
                peak_indices.push(c.original_idx);
            }

            if (diag) diag.bestIndexed = Math.max(diag.bestIndexed || 0, indexed_pairs.length);
            if (indexed_pairs.length < min_indexed[system]) { if (!quiet) bump('tooFewIndexed'); return null; }

            const M = indexed_pairs.map(p => getLSDesignRow(p.hkl, system));
            // The zero is a fitted column only while that leaves at least one
            // degree of freedom. Triclinic with exactly 7 pairs would be 7
            // unknowns on 7 equations: an exact fit, M(20) in the millions and
            // no standard deviations. There the zero is HELD at the trial
            // offset instead (the rule mcLeastSquaresPolish and the swap search
            // already follow), and the cell is fitted to the corrected q.
            const fitZero = refineZero && indexed_pairs.length > M[0].length + 1;
            const q_vec = indexed_pairs.map(p => fitZero ? p.q_obs : p.q_corr);
            if (fitZero) {
                M.forEach((row, i) => {
                    const tth_rad = tth_obs_rad[peak_indices[i]];
                    row.push((2 / (wavelength ** 2)) * Math.sin(tth_rad));
                });
            }
            const tth_rads_for_rows = peak_indices.map(idx => tth_obs_rad[idx]);
            const ls_weights = ls_weights_for_2theta(tth_rads_for_rows);

            const fit = solveLeastSquares(M, q_vec, ls_weights);
            if (!fit || !fit.solution) { if (!quiet) bump('fitFailed'); return null; }
            // Callers read the zero as the last element of the solution.
            if (refineZero && !fitZero) fit.solution = [...fit.solution, zero_corr_deg * RAD];
            return { fit, indexed_pairs, peak_indices };
        };

        // Round 1. With the zero refined, matching at zero = 0 can index
        // nothing when the true offset exceeds the 2θ error, and the cell was
        // dropped before its zero was ever fitted. Then try trial offsets
        // (steps of the 2θ error, up to zeroScanMaxDeg) and keep the one
        // indexing the most peaks; round 2 re-pairs at its fitted zero.
        //
        // The scan also runs when zero = 0 pairs only PART of the list. On a
        // dense pattern a correct cell with a real offset still finds the
        // minimum number of chance matches at zero = 0; that used to count as
        // success, the scan was skipped, the zero was fitted on a wrong
        // pairing and the cell came out with M(20) = 0.
        let result = pair_and_fit(0, refineZero);
        if (refineZero && (!result || result.indexed_pairs.length < n_all - impurity_peaks)) {
            const { zeroScanMaxDeg, zeroScanMinStepDeg } = BRUTUS_LIMITS.search;
            const step = Math.max(tth_error, zeroScanMinStepDeg);
            for (let z = step; z <= zeroScanMaxDeg + 1e-9; z += step) {
                for (const trial of [z, -z]) {
                    const r = pair_and_fit(trial, true);
                    if (r && (!result || r.indexed_pairs.length > result.indexed_pairs.length)) result = r;
                }
            }
            if (!result) pair_and_fit(0);   // record the zero-offset failure reason once
        }
        // Round 2 (only when refining zero): re-pair using the round-1 estimate.
        // It is kept only if it pairs at least as many peaks: a poor first
        // zero re-paired fewer lines and still replaced round 1.
        //
        // The peaks corrected by the round-1 zero are paired first with the
        // lines of the round-1 CELL, the one that zero was fitted with. Paired
        // only with the starting cell's lines, as they were, the starting
        // cell's error was still in the matching: on synthetic orthorhombic
        // and monoclinic patterns from cells 0.8 % off, round 2 lost lines and
        // far fewer cells were found. That pairing is kept only if its cell
        // would pass the M(20) threshold: a round-1 cell with one axis off can
        // pair its own lines with more peaks, wrongly, and the cell was then
        // rejected where the starting lines gave a good one. Otherwise (and
        // when the round-1 cell has no lines) round 2 is what it was: the
        // starting cell's lines.
        const lineCell = (solution) => {
            const cell = extractCellFromFit(solution, system);
            if (cell && system === 'hexagonal' && initialParams.lattice === 'R') cell.lattice = 'R';
            return cell;
        };
        // The M(20) the cell of a fit is judged by below (first n_20 peaks,
        // corrected by its zero); -Infinity when that cell would be refused.
        const m20OfFit = (fit) => {
            const cell = lineCell(fit.solution);
            if (!cell || !cellWithinPhysicalLimits(cell, data)) return -Infinity;
            const z = fit.solution[fit.solution.length - 1] * DEG;
            if (!(Math.abs(z) <= BRUTUS_LIMITS.monteCarlo.polishZeroMax)) return -Infinity;
            const corrected = [];
            for (let i = 0; i < n_20; i++) {
                const p = peaks_sorted_by_q[i];
                const t = Math.min(180 - 1e-4, Math.max(1e-4, p.tth - z));
                corrected.push({ ...p, q: (4 * Math.sin(t * RAD / 2) ** 2) / (wavelength ** 2), tth: t });
            }
            const { m20 } = calculateFiguresOfMerit(generateQArray_for_worker(cell, q_max, wavelength), corrected,
                                                    impurity_peaks, local_get_q_tolerance, wavelength);
            return Number.isFinite(m20) ? m20 : -Infinity;
        };
        if (result && refineZero) {
            const z1_deg = result.fit.solution[result.fit.solution.length - 1] * DEG;
            if (Math.abs(z1_deg) > 1e-4) {
                const pairsBefore = result.indexed_pairs.length;
                const ownCell = lineCell(result.fit.solution);
                const ownLines = ownCell ? generateHKL_for_worker(ownCell, q_max, d_min, wavelength) : null;
                const byOwnLines = ownLines && ownLines.length ? pair_and_fit(z1_deg, true, ownLines) : null;
                if (byOwnLines && byOwnLines.indexed_pairs.length >= pairsBefore && m20OfFit(byOwnLines.fit) > min_m20) {
                    result = byOwnLines;
                } else {
                    const result2 = pair_and_fit(z1_deg, true);
                    if (result2 && result2.indexed_pairs.length >= pairsBefore) result = result2;
                }
            }
        }

        // A fitted zero beyond the bound Refine MC applies (polishZeroMax) is a
        // lattice misfit absorbed by the zero column, not a misalignment.
        if (result && refineZero) {
            const z_deg = result.fit.solution[result.fit.solution.length - 1] * DEG;
            if (!(Math.abs(z_deg) <= BRUTUS_LIMITS.monteCarlo.polishZeroMax)) {
                bump('zeroOutOfRange');
                return exitFunction();
            }
        }

        if (result) {
            const fitResult_with_zero_final = result.fit;
            const refined_cell = extractCellFromFit(fitResult_with_zero_final.solution, system);

            if (!refined_cell) bump('extractFailed');
            if (refined_cell) {
                if (!cellWithinPhysicalLimits(refined_cell, data)) {
                    bump('refinedOutOfRange');
                    return exitFunction();
                }
                if (refineZero) {
                    refined_cell.zero_correction = fitResult_with_zero_final.solution[fitResult_with_zero_final.solution.length - 1] * DEG;
                }
                if (system === 'hexagonal' && initialParams.lattice === 'R') refined_cell.lattice = 'R';
                refined_cell.volume = getVolume(refined_cell);
                
                const q_calc_sorted_refined = generateQArray_for_worker(refined_cell, q_max, wavelength);
                
                const peaks_for_merit_20_refined = [];
                for (let i = 0; i < n_20; i++) {
                    const original_peak = peaks_sorted_by_q[i];
                    const corrected_tth_deg = Math.min(180 - 1e-4, Math.max(1e-4, original_peak.tth - (refined_cell.zero_correction || 0)));
                    const corrected_tth_rad = corrected_tth_deg * RAD;
                    const corrected_q = (4 * Math.sin(corrected_tth_rad / 2)**2) / (wavelength**2);
                    peaks_for_merit_20_refined.push({ ...original_peak, q: corrected_q, tth: corrected_tth_deg });
                }
                
                const { m20: final_m20, fN: final_fN_20 } = calculateFiguresOfMerit(q_calc_sorted_refined, peaks_for_merit_20_refined, impurity_peaks, local_get_q_tolerance, wavelength);
                
                if (diag && isFinite(final_m20)) {
                    diag.bestM20 = Math.max(diag.bestM20 ?? -Infinity, final_m20);
                    diag.refined = (diag.refined || 0) + 1;
                }
                refinedM20 = isFinite(final_m20) ? final_m20 : 0;
                if (final_m20 <= min_m20) bump('lowM20');

                const peaks_for_merit_all_refined = [];
                for (let i = 0; i < n_all; i++) {
                    const original_peak = peaks_sorted_by_q[i]; const corrected_tth_deg = Math.min(180 - 1e-4, Math.max(1e-4, original_peak.tth - (refined_cell.zero_correction || 0)));
                    const corrected_tth_rad = corrected_tth_deg * RAD; const corrected_q = (4 * Math.sin(corrected_tth_rad / 2)**2) / (wavelength**2);
                    peaks_for_merit_all_refined.push({ ...original_peak, q: corrected_q, tth: corrected_tth_deg });
                }

                // --- R-lattice probe (hexagonal cells only) -------------------
                if (system === 'hexagonal' && refined_cell.lattice !== 'R' && final_m20 > 0) {
                    const q_R = generateQArray_for_worker({ ...refined_cell, lattice: 'R' }, q_max, wavelength);
                    if (q_R.length > 0 &&
                        countIndexedPeaks(q_R, peaks_for_merit_20_refined, local_get_q_tolerance) ===
                            countIndexedPeaks(q_calc_sorted_refined, peaks_for_merit_20_refined, local_get_q_tolerance) &&
                        countIndexedPeaks(q_R, peaks_for_merit_all_refined, local_get_q_tolerance) ===
                            countIndexedPeaks(q_calc_sorted_refined, peaks_for_merit_all_refined, local_get_q_tolerance)) {
                        if (diag) diag.rLatticeProbes = (diag.rLatticeProbes || 0) + 1;
                        rTwinM20 = refineAndTestSolution({ a: refined_cell.a, c: refined_cell.c, system: 'hexagonal', lattice: 'R' },
                                              data, state, postMessage_func);
                    }
                }

                // When the R description scores at least as well, this primitive
                // twin is the same lattice, less well described: it is not posted.
                // Relying on the two sharing a solution key was not enough -- on
                // noisy data they refine to cells that differ in the 4th decimal,
                // both were listed, and the P twin then survived the final sieve
                // beside the cubic cell its R twin had merged into.
                if (final_m20 > min_m20 && !(rTwinM20 >= final_m20)) {
                    const { m20: final_m_all, fN: final_fN_all } = calculateFiguresOfMerit(q_calc_sorted_refined, peaks_for_merit_all_refined, impurity_peaks, local_get_q_tolerance, wavelength);
                    
                    refined_cell.m20 = final_m20; refined_cell.fN_20 = final_fN_20; refined_cell.n_20 = n_20;
                    refined_cell.m_all = final_m_all; refined_cell.fN_all = final_fN_all; refined_cell.n_all = n_all;
                    // How many of those lines the cell indexes: what M and F do not say.
                    refined_cell.idx_20 = countIndexedPeaks(q_calc_sorted_refined, peaks_for_merit_20_refined, local_get_q_tolerance);
                    refined_cell.idx_all = countIndexedPeaks(q_calc_sorted_refined, peaks_for_merit_all_refined, local_get_q_tolerance);
                    refined_cell.errors = propagateErrors(system, fitResult_with_zero_final, refined_cell);
                    final_solution_to_post = refined_cell;
                }
            }
        }
    }
    
    // 4. --- POST THE SOLUTION ---
    if (final_solution_to_post) {
        const key = getSolutionKey(final_solution_to_post);
        if (!key) {
            return exitFunction(final_solution_to_post);
        }
        const existing = foundSolutionMap.get(key);
        
        if (!existing || final_solution_to_post.m20 > existing.m20) {
            if (existing) { 
                foundSolutions[existing.index] = final_solution_to_post; 
            } else { 
                foundSolutions.push(final_solution_to_post); 
            }
            foundSolutionMap.set(key, { 
                m20: final_solution_to_post.m20, 
                index: existing ? existing.index : foundSolutions.length - 1 
            });
            
            return exitFunction(final_solution_to_post);
        }
    }

    // 5. --- FINAL EXIT ---
    return exitFunction();
}
// --- cpu index, with status, hmax changed to 40 for cubic
function indexCubic(data, state, postMessage_func) {
    const { peaks } = data; const { q_obs, refineAndTestSolution } = state;
    const h_max = BRUTUS_LIMITS.hkl.cpuCubicH;
    const peak_depth = Math.min(peaks.length, BRUTUS_LIMITS.search.cpuPeakDepth);
    // Only h²+k²+l² enters the cubic solve. Several triples have the same
    // norm, so evaluating each of those triples repeats the identical fit.
    const norms = new Set();
    for (let h = 1; h <= h_max; h++) {
        for (let k = 0; k <= h; k++) {
            for (let l = 0; l <= k; l++) norms.add(h * h + k * k + l * l);
        }
    }
    const totalTrialsToRun = peak_depth * norms.size;
    let totalTrialsCompleted = 0;
        
    let trialsBatch = 0; let lastReportTime = performance.now();
    for (let i = 0; i < peak_depth; i++) {
        for (const norm of norms) {
            refineAndTestSolution({ a: Math.sqrt(norm / q_obs[i]), system: 'cubic' });
            trialsBatch++; 

            if (trialsBatch % BRUTUS_LIMITS.search.progressTrials === 0 && performance.now() - lastReportTime >= BRUTUS_LIMITS.search.progressIntervalMs) {
                postMessage_func({ type: 'trials_completed_batch', payload: trialsBatch }); 
                totalTrialsCompleted += trialsBatch;
                const progress = (totalTrialsCompleted / totalTrialsToRun) * 80;
                postMessage_func({ type: 'progress', payload: progress });
                trialsBatch = 0; 
                lastReportTime = performance.now();
            }
        }
    }
    if (trialsBatch > 0) postMessage_func({ type: 'trials_completed_batch', payload: trialsBatch });
}
function indexTetragonalOrHexagonal(data, state, postMessage_func, system) {
    const { peaks } = data; const { q_obs, refineAndTestSolution } = state;
    const { minAxis: min_lp, maxAxis: max_lp } = getPhysicalLimits(data);
    const max_hkl = BRUTUS_LIMITS.hkl.highSymH;
    const i_depth = Math.min(BRUTUS_LIMITS.search.cpuPeakDepth, peaks.length), j_depth = i_depth;
    const hkls = []; for (let h = 0; h <= max_hkl; h++) for (let k = 0; k <= h; k++) for (let l = 0; l <= max_hkl; l++) { if (!h && !k && !l) continue; hkls.push([h,k,l]); }

    const totalPeakCombos = i_depth * (i_depth - 1) / 2;
    const totalTrialsToRun = totalPeakCombos * hkls.length * hkls.length;
    let totalTrialsCompleted = 0;

    let trialsBatch = 0; let lastReportTime = performance.now();

    for (let i = 0; i < i_depth; i++) {
        for (let j = i + 1; j < j_depth; j++) {
            for (const hkl1 of hkls) {
                const l1 = hkl1[2]; const S1 = system === 'tetragonal' ? hkl1[0] * hkl1[0] + hkl1[1] * hkl1[1] : hkl1[0] * hkl1[0] + hkl1[0] * hkl1[1] + hkl1[1] * hkl1[1];
                for (const hkl2 of hkls) {
                    const l2 = hkl2[2]; const S2 = system === 'tetragonal' ? hkl2[0] * hkl2[0] + hkl2[1] * hkl2[1] : hkl2[0] * hkl2[0] + hkl2[0] * hkl2[1] + hkl2[1] * hkl2[1];
                    
                    trialsBatch++; 

                    if (trialsBatch % BRUTUS_LIMITS.search.progressTrials === 0 && performance.now() - lastReportTime >= BRUTUS_LIMITS.search.progressIntervalMs) {
                        postMessage_func({ type: 'trials_completed_batch', payload: trialsBatch }); 
                        totalTrialsCompleted += trialsBatch;
                        const progress = (totalTrialsCompleted / totalTrialsToRun) * 80;
                        postMessage_func({ type: 'progress', payload: progress });
                        trialsBatch = 0; 
                        lastReportTime = performance.now();
                    }

                    const det = S1 * l2 * l2 - S2 * l1 * l1;
                    if (Math.abs(det) < 1e-6) continue;
                    const a_term_inv = (q_obs[i] * l2 * l2 - q_obs[j] * l1 * l1) / det, c_term_inv = (q_obs[j] * S1 - q_obs[i] * S2) / det;
                   
                    if (a_term_inv > 0 && c_term_inv > 0) {
                        const a = system === 'tetragonal' ? 1 / Math.sqrt(a_term_inv) : Math.sqrt(4 / (3 * a_term_inv));
                        const c = 1 / Math.sqrt(c_term_inv);
                        if (a < min_lp || a > max_lp || c < min_lp || c > max_lp || (a != a) || (c != c)) {
                            continue;
                        }
                        refineAndTestSolution({ a: a, c: c, system });
                    }
                }
            }
        }
    }
    if (trialsBatch > 0) postMessage_func({ type: 'trials_completed_batch', payload: trialsBatch });
}
