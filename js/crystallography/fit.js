// js/crystallography/fit.js
// Tolerances, weights, figures of merit, least squares, error propagation and peak sorting.
//
// Part of the crystallography code (formerly worker-logic.js). The same files
// run on the main thread (index.html) and in both workers, which load them
// through manifest.js, so nothing here may touch the DOM.

// Returns a tolerance in A^-2, i.e. on 1/d^2, matching q_obs / q_calc.
// It is NOT a tolerance on the scattering vector or on 2-theta.
const get_q_tolerance = (original_peak_index, tth_obs_rad, wavelength, tth_error) => {
    const theta_rad = tth_obs_rad[original_peak_index] / 2.0;
    const d_theta_rad = tth_error * Math.PI / 360;
    const tolerance = ((8 * Math.sin(theta_rad) * Math.cos(theta_rad)) / (wavelength**2)) * d_theta_rad;
    return tolerance + 1e-9; // Add epsilon to prevent division by zero
};
/**
 * Statistically correct least-squares weights for q-space cell refinement.
 */
const ls_weights_for_2theta = (tth_rad_array) => {
    const n = tth_rad_array.length;
    const w = new Array(n);
    const minSin2 = Math.sin(178 * Math.PI / 180);
    const minSin2Sq = minSin2 * minSin2;
    for (let i = 0; i < n; i++) {
        const s = Math.sin(tth_rad_array[i]);
        const s2 = s * s;
        w[i] = 1.0 / Math.max(s2, minSin2Sq);
    }
    return w;
};
const binarySearchClosest = (arr, target) => {
    const n = arr.length;
    if (n === 0 || !isFinite(target)) return 0; 
    if (target <= arr[0]) return 0;
    if (target >= arr[n - 1]) return n - 1;
    
    let low = 0, high = n - 1;
    while (low <= high) {
        let mid = (low + high) >> 1;
        if (arr[mid] < target) low = mid + 1;
        else high = mid - 1;
    }
    return (low >= n) ? high : ((arr[low] - target) < (target - arr[high]) ? low : high);
};
const countLE = (arr, target) => {
    let lo = 0, hi = arr.length;
    while (lo < hi) {
        const mid = (lo + hi) >> 1;
        if (arr[mid] <= target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
};
const countIndexedPeaks = (q_calc_sorted, peaks, get_q_tolerance_func) => {
    if (!q_calc_sorted || q_calc_sorted.length === 0) return 0;
    let n = 0;
    for (const p of peaks) {
        const q_c = q_calc_sorted[binarySearchClosest(q_calc_sorted, p.q)];
        if (Math.abs(p.q - q_c) < get_q_tolerance_func(p.original_index)) n++;
    }
    return n;
};
const calculateFiguresOfMerit = (q_calc_sorted, peaks_for_merit, impurity_peaks, get_q_tolerance_func, wavelength) => {
    if (!q_calc_sorted || q_calc_sorted.length === 0) return { m20: 0, fN: 0 };
    const N = peaks_for_merit.length; if (N === 0) return { m20: 0, fN: 0 };
    let N_indexed = 0, sum_delta_q = 0, sum_delta_tth = 0;
    let q_line_of_last = -Infinity;   // calculated line that indexes the N-th peak, if any
    const q_n = peaks_for_merit[N - 1].q; const tth_n_deg = peaks_for_merit[N - 1].tth;
    for (let i = 0; i < N; i++) {
        const obs_peak = peaks_for_merit[i]; const q_o = obs_peak.q; const tth_o_deg = obs_peak.tth;
        const tolerance_q = get_q_tolerance_func(obs_peak.original_index);
        const closest_q_calc_idx = binarySearchClosest(q_calc_sorted, q_o);
        const q_c = q_calc_sorted[closest_q_calc_idx];
        const diff_q = Math.abs(q_o - q_c);
        if (diff_q < tolerance_q) {
            N_indexed++; sum_delta_q += diff_q;
            if (i === N - 1) q_line_of_last = q_c;
            const sinThetaSq_c = (q_c * wavelength**2) / 4;
            if (sinThetaSq_c >= 0 && sinThetaSq_c <= 1) {
                const tth_c_rad = 2 * Math.asin(Math.sqrt(sinThetaSq_c));
                const tth_c_deg = tth_c_rad * DEG;
                sum_delta_tth += Math.abs(tth_o_deg - tth_c_deg);
            }
        }
    }
    if (N - N_indexed > impurity_peaks || N_indexed === 0) return { m20: 0, fN: 0 };
    const avg_delta_q = sum_delta_q / N_indexed;
    // N_calc: the calculated lines up to the N-th observed line, INCLUDING the
    // line that indexes it. Cutting at the observed q alone left that line out
    // whenever the peak sat a little below it, so N_calc could be smaller than
    // the number of indexed peaks and M changed by 1/N_calc with the SIGN of
    // the last peak's error. One limit serves M(N) and F(N).
    const q_limit = Math.max(q_n, q_line_of_last) * (1 + 1e-9);
    const N_calc_M = countLE(q_calc_sorted, q_limit);
    // An exact fit is the best fit, not a failed one. Keep the score finite
    // because downstream ranking deliberately rejects non-finite merits.
    const mN = N_calc_M > 0 ? q_n / (2 * Math.max(avg_delta_q, BRUTUS_LIMITS.meritResidualFloor) * N_calc_M) : 0;
    const avg_delta_tth = sum_delta_tth / N_indexed;
    const N_calc_FN = N_calc_M;
    // Smith & Snyder: F_N = (1/<|Δ2θ|>) · N / N_poss, N = ALL observed lines
    // considered (not just the indexed ones), as other programs report it.
    const fN = N_calc_FN > 0 ? N / (Math.max(avg_delta_tth, BRUTUS_LIMITS.meritResidualFloor) * N_calc_FN) : 0;
    return { m20: mN, fN: fN };
};
const solveLeastSquares = (M, q_vec, weights) => {
    const num_eq = M.length, num_params = M[0].length;
    if (num_eq < num_params) return null;
    
    const w = weights || Array(num_eq).fill(1);
    
    const MTWM = Array(num_params).fill(0).map(() => Array(num_params).fill(0));
    for (let i = 0; i < num_params; i++) {
        for (let j = 0; j < num_params; j++) {
            let sum = 0; 
            for (let k = 0; k < num_eq; k++) { 
                sum += M[k][i] * w[k] * M[k][j]; 
            } 
            MTWM[i][j] = sum;
        }
    }
    
    const MTWq = Array(num_params).fill(0);
    for (let i = 0; i < num_params; i++) {
        let sum = 0; 
        for (let k = 0; k < num_eq; k++) { 
            sum += M[k][i] * w[k] * q_vec[k]; 
        } 
        MTWq[i] = sum;
    }
    
    const L = choleskyDecomposition(MTWM); 
    if (!L) return null;
    
    const x = choleskySolve(L, MTWq); 
    if (!x) return null;
    
    const q_calc = M.map(row => row.reduce((s, v, j) => s + v * x[j], 0));
    const SSR = q_vec.reduce((sum, q_o, i) => sum + w[i] * (q_o - q_calc[i]) ** 2, 0);
    let sumW = 0; for (let k = 0; k < num_eq; k++) sumW += w[k];
    const wrms = Math.sqrt(SSR / Math.max(sumW, 1e-30));

    const df = num_eq - num_params;
    if (df <= 0) return { solution: x, covarianceMatrix: null, ssr: SSR, df, wrms };

    const MTWM_inv = choleskyInvert(L);
    if (!MTWM_inv) return { solution: x, covarianceMatrix: null, ssr: SSR, df, wrms };

    const V = MTWM_inv.map(row => row.map(el => el * (SSR / df)));

    return { solution: x, covarianceMatrix: V, ssr: SSR, df, wrms };
};
const propagateCellErrorsNumerically = (params, V, toVec, names) => {
    const n = params.length;
    const vals = params.slice();
    const base = toVec(vals);
    if (!base) return {};
    const J = names.map(() => new Array(n).fill(0));
    // The step is relative to the parameter's SCALE, not to the parameter: an
    // off-diagonal term that is merely tiny (beta 1e-10 deg from 90) gave a
    // step below the precision of the cell it moves, and a zero esd.
    let scale = 0;
    for (const v of vals) if (Number.isFinite(v)) scale = Math.max(scale, Math.abs(v));
    for (let j = 0; j < n; j++) {
        const original = vals[j];
        const step = (Math.max(Math.abs(original), scale) * BRUTUS_LIMITS.derivativeRelativeStep) || BRUTUS_LIMITS.derivativeAbsoluteStep;
        vals[j] = original + step;
        const forward = toVec(vals);
        vals[j] = original - step;
        const backward = toVec(vals);
        vals[j] = original;
        if (!forward || !backward) return {};
        for (let i = 0; i < names.length; i++) J[i][j] = (forward[i] - backward[i]) / (2 * step);
    }
    const out = {};
    for (let i = 0; i < names.length; i++) {
        let variance = 0;
        for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) variance += J[i][j] * V[j][k] * J[i][k];
        out[names[i]] = Math.sqrt(Math.max(0, variance));
    }
    return out;
};
const propagateErrors = (system, fitResult, cell) => {
    if (!fitResult || !fitResult.covarianceMatrix) return {};
    const V = fitResult.covarianceMatrix;
    const errors = {};
    const num_params = V.length;

    try {
        switch (system) {
            case 'cubic': 
                errors.s_a = 0.5 * cell.a**3 * Math.sqrt(Math.abs(V[0][0])); 
                break;
            case 'tetragonal': 
            case 'hexagonal':
                errors.s_a = 0.5 * cell.a**3 * Math.sqrt(Math.abs(V[0][0]));
                errors.s_c = 0.5 * cell.c**3 * Math.sqrt(Math.abs(V[1][1]));
                break;
            case 'orthorhombic':
                errors.s_a = 0.5 * cell.a**3 * Math.sqrt(Math.abs(V[0][0]));
                errors.s_b = 0.5 * cell.b**3 * Math.sqrt(Math.abs(V[1][1]));
                errors.s_c = 0.5 * cell.c**3 * Math.sqrt(Math.abs(V[2][2]));
                break;
            case 'monoclinic': {
                const toVec = (p) => {
                    const m = monoclinicFromParams(p);
                    return m ? [m.a, m.b, m.c, m.beta] : null;
                };
                Object.assign(errors, propagateCellErrorsNumerically(
                    fitResult.solution.slice(0, 4), V, toVec, ['s_a', 's_b', 's_c', 's_beta']));
                break;
            }
            case 'triclinic': {
                const toVec = (p) => {
                    const c = extractCellFromFit(p, 'triclinic');
                    return c ? [c.a, c.b, c.c, c.alpha, c.beta, c.gamma] : null;
                };
                Object.assign(errors, propagateCellErrorsNumerically(
                    fitResult.solution.slice(0, 6), V, toVec,
                    ['s_a', 's_b', 's_c', 's_alpha', 's_beta', 's_gamma']));
                break;
            }
        }
        
        const cell_param_count = { cubic: 1, tetragonal: 2, hexagonal: 2, orthorhombic: 3, monoclinic: 4, triclinic: 6 };
        // Volume, every system: a Jacobian of V(fitted cell parameters) with
        // the full covariance, so the correlations between a, c and beta are
        // carried (combining the separate esds would lose them). V is the
        // volume as reported: an R lattice keeps its hexagonal cell.
        const nCell = cell_param_count[system];
        if (nCell && num_params >= nCell && fitResult.solution && fitResult.solution.length >= nCell) {
            const toVolume = (p) => {
                let v = NaN;
                if (system === 'monoclinic') {
                    const m = monoclinicFromParams(p);
                    if (m) v = m.a * m.b * m.c * m.sinBeta;
                } else {
                    const c = extractCellFromFit(p, system);
                    if (c) v = getVolume(c);
                }
                return Number.isFinite(v) && v > 0 ? [v] : null;
            };
            Object.assign(errors, propagateCellErrorsNumerically(fitResult.solution.slice(0, nCell), V, toVolume, ['s_V']));
        }
        if (num_params > cell_param_count[system]) {
            errors.s_zero = Math.sqrt(Math.abs(V[num_params - 1][num_params - 1])) * DEG; 
        }

    } catch (e) { console.error("Error during propagation:", e); }
    
    return errors;
};
// Monoclinic a, b, c and beta from the fitted reciprocal parameters
// (A = a*^2, B = b*^2, C = c*^2, D = 2a*c* cos beta*), for the uncertainty
// propagation above. Not extractCellFromFit: its limit of 150 degrees on beta
// is a search bound, and the finite-difference steps of a cell refined just
// below it crossed the limit, so every standard deviation of the cell, s_V
// included, was lost. Nor is beta folded into [90, 180) here: the fold has a
// cusp at 90 degrees and would erase its derivative. a and c do not depend on
// the fold (sin^2 is the same).
const monoclinicFromParams = (p) => {
    const [A, B, C, D] = p;
    if (!(A > 0 && B > 0 && C > 0)) return null;
    const cosBeta = -D / (2 * Math.sqrt(A * C));
    if (!(Math.abs(cosBeta) < 1)) return null;
    const sinSq = 1 - cosBeta * cosBeta;
    if (!(sinSq > 1e-6)) return null;
    return { a: 1 / Math.sqrt(A * sinSq), b: 1 / Math.sqrt(B), c: 1 / Math.sqrt(C * sinSq),
             beta: Math.acos(cosBeta) * DEG, sinBeta: Math.sqrt(sinSq) };
};
const hkl_search_list_cache = {};
const get_hkl_search_list = (system) => {
    if (hkl_search_list_cache[system]) return hkl_search_list_cache[system];
    const hkls = []; 
    const max_mono = BRUTUS_LIMITS.hkl.monoclinic, max_tri = BRUTUS_LIMITS.hkl.triclinic;

    if (system === 'monoclinic') {
        const max_h = max_mono;
        for (let h = 0; h <= max_h; h++) {
            for (let k = 0; k <= max_h; k++) {
                for (let l = -max_h; l <= max_h; l++) {
                    if (h === 0 && k === 0 && l === 0) continue;
                    if (h === 0 && l < 0) continue;
                    hkls.push([h, k, l]);
                }
            }
        }
        const max_axial_mono = BRUTUS_LIMITS.hkl.monoclinicAxial;
        for (let n = max_h + 1; n <= max_axial_mono; n++) {
            hkls.push([n, 0, 0]);
            hkls.push([0, n, 0]);
            hkls.push([0, 0, n]);
        }
    } else if (system === 'triclinic') {
        for (let h = -max_tri; h <= max_tri; h++) for (let k = -max_tri; k <= max_tri; k++) for (let l = 0; l <= max_tri; l++) {
            if (h === 0 && k === 0 && l === 0) continue; if (l === 0 && k < 0) continue; if (l === 0 && k === 0 && h <= 0) continue; hkls.push([h, k, l]);
        }
    } else if (system === 'orthorhombic') {
        const max_h = BRUTUS_LIMITS.hkl.orthorhombic;
        for (let h = 0; h <= max_h; h++)
            for (let k = 0; k <= max_h; k++)
                for (let l = 0; l <= max_h; l++)
                    if (!(h===0 && k===0 && l===0))
                        hkls.push([h,k,l]);
    } else if (system === 'tetragonal' || system === 'hexagonal') {
        const hex = system === 'hexagonal';
        const max_h = BRUTUS_LIMITS.hkl.highSymH, max_l = BRUTUS_LIMITS.hkl.highSymL, max_S = BRUTUS_LIMITS.hkl.highSymS;
        const seen = new Set();
        for (let h = 0; h <= max_h; h++) for (let k = 0; k <= h; k++) {
            const S = hex ? h * h + h * k + k * k : h * h + k * k;
            if (S > max_S) continue;
            for (let l = 0; l <= max_l; l++) {
                if (h === 0 && k === 0 && l === 0) continue;
                const key = `${S},${l}`;
                if (seen.has(key)) continue;
                seen.add(key);
                hkls.push([h, k, l]);
            }
        }
        const sKey = (t) => (hex ? (4 / 3) * (t[0] * t[0] + t[0] * t[1] + t[1] * t[1])
                                 : t[0] * t[0] + t[1] * t[1]) + t[2] * t[2];
        hkls.sort((a, b) => sKey(a) - sKey(b));
        return hkl_search_list_cache[system] = hkls;
    } else if (system === 'cubic') {
        const max_h = BRUTUS_LIMITS.hkl.cubicH, max_N = BRUTUS_LIMITS.hkl.cubicN;
        const seen = new Set();
        for (let h = 0; h <= max_h; h++) for (let k = 0; k <= h; k++) for (let l = 0; l <= k; l++) {
            const N = h * h + k * k + l * l;
            if (N === 0 || N > max_N || seen.has(N)) continue;
            seen.add(N);
            hkls.push([h, k, l]);
        }
    }

    hkls.sort((a,b) => (a[0]*a[0]+a[1]*a[1]+a[2]*a[2])-(b[0]*b[0]+b[1]*b[1]+b[2]*b[2]));

    return hkl_search_list_cache[system] = hkls;
};
function peakTthAtWavelength(p, wavelength) {
    const lam = p && p.lambda;
    if (!(lam > 0) || !(wavelength > 0) || lam === wavelength || !Number.isFinite(p.tth)) return p ? p.tth : NaN;
    const s = Math.sin(p.tth * RAD / 2) * wavelength / lam;
    return (s > 0 && s < 1) ? 2 * Math.asin(s) * DEG : p.tth;
}
function peaksAtWavelength(peaks, wavelength) {
    return (peaks || []).map(p => {
        const t = peakTthAtWavelength(p, wavelength);
        if (!p || t === p.tth) return p;
        const { lambda, ...rest } = p;
        return { ...rest, tth: t, tthObs: p.tth, lambdaObs: lambda };
    });
}
function getSortedPeaks(peaks, wavelength) {
    const atWl = peaksAtWavelength(peaks, wavelength);
    // A peak that STILL carries its own wavelength here could not be mapped:
    // sin(theta) * wavelength / lambda >= 1 (above ~175 deg for a Ka1 line
    // against the Ka mean). Its 1/d^2 is beyond what this wavelength reaches,
    // so no calculated line can ever match it. It is left out of the fit
    // rather than counted against every cell as an unindexed line.
    // original_index still addresses atWl, so tth_obs_rad keeps every peak.
    const unmappable = (p) => p && p.lambda > 0 && p.lambda !== wavelength;
    const peaks_sorted_by_q = atWl.map((p, i) => {
        const q = (4 * Math.sin(p.tth * RAD / 2)**2) / (wavelength**2);
        return {...p, original_index: i, q: q};
    }).filter(p => !unmappable(p)).sort((a,b) => a.q - b.q);
    const q_obs = new Float64Array(peaks_sorted_by_q.map(p => p.q));
    const original_indices = peaks_sorted_by_q.map(p => p.original_index);
    const tth_obs_rad = new Float64Array(atWl.map(p => p.tth * RAD));
    let tth_max_deg = -Infinity;
    for (const p of peaks_sorted_by_q) if (p.tth > tth_max_deg) tth_max_deg = p.tth;
    return { q_obs, original_indices, tth_obs_rad, peaks_sorted_by_q, tth_max_deg };
}
