// js/crystallography/niggli.js
// Niggli reduction and equivalent cells.
//
// Part of the crystallography code (formerly worker-logic.js). The same files
// run on the main thread (index.html) and in both workers, which load them
// through manifest.js, so nothing here may touch the DOM.

// --- SPACE GROUP / NIGGLI FUNCTIONS ---
function cellToBasis(a, b, c, alpha, beta, gamma) {
  const ca = Math.cos(alpha * RAD), cb = Math.cos(beta * RAD), cg = Math.cos(gamma * RAD), sg = Math.sin(gamma * RAD);
  const ax = a, ay = 0, az = 0; const bx = b * cg, by = b * sg, bz = 0;
  const cx = c * cb; const cy = c * (ca - cb * cg) / sg;
  const cz2 = c * c - cx * cx - cy * cy; const cz = cz2 > 0 ? Math.sqrt(cz2) : 0;
  return [[ax, bx, cx], [ay, by, cy], [az, bz, cz]];
}
function basisToCell(B) {
  const a = Math.hypot(B[0][0], B[1][0], B[2][0]); const b = Math.hypot(B[0][1], B[1][1], B[2][1]); const c = Math.hypot(B[0][2], B[1][2], B[2][2]);
  const dot_ab = B[0][0] * B[0][1] + B[1][0] * B[1][1] + B[2][0] * B[2][1];
  const dot_ac = B[0][0] * B[0][2] + B[1][0] * B[1][2] + B[2][0] * B[2][2];
  const dot_bc = B[0][1] * B[0][2] + B[1][1] * B[1][2] + B[2][1] * B[2][2];
  const clamp01 = v => Math.max(-1, Math.min(1, v));
  const alpha = Math.acos(clamp01(dot_bc / (b * c))) * DEG; const beta = Math.acos(clamp01(dot_ac / (a * c))) * DEG; const gamma = Math.acos(clamp01(dot_ab / (a * b))) * DEG;
  return { a, b, c, alpha, beta, gamma };
}
function basisToMetric(B) {
  const v = (i, j) => B[0][i] * B[0][j] + B[1][i] * B[1][j] + B[2][i] * B[2][j];
  const G = [[v(0, 0), v(0, 1), v(0, 2)], [v(1, 0), v(1, 1), v(1, 2)], [v(2, 0), v(2, 1), v(2, 2)]];
  const A = G[0][0], Bm = G[1][1], C = G[2][2]; const zeta = 2 * G[0][1]; const eta = 2 * G[0][2]; const xi = 2 * G[1][2];
  return { G, A, B: Bm, C, xi, eta, zeta };
}
function rightMul(B, C) {
  const out = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let r = 0; r < 3; r++) { for (let j = 0; j < 3; j++) { out[r][j] = B[r][0] * C[0][j] + B[r][1] * C[1][j] + B[r][2] * C[2][j]; } }
  return out;
}
function matMul3(M, C) {
  const out = [[0, 0, 0], [0, 0, 0], [0, 0, 0]];
  for (let i = 0; i < 3; i++) { for (let j = 0; j < 3; j++) { out[i][j] = M[i][0] * C[0][j] + M[i][1] * C[1][j] + M[i][2] * C[2][j]; } }
  return out;
}
function I3() { return [[1, 0, 0], [0, 1, 0], [0, 0, 1]]; }
const primitiveTransformByCentering = { P: [[1,0,0],[0,1,0],[0,0,1]], A: [[1, 0, 0], [0, 0.5, -0.5], [0, 0.5, 0.5]], B: [[0.5, 0, -0.5], [0, 1, 0], [0.5, 0, 0.5]], C: [[0.5, -0.5, 0], [0.5, 0.5, 0], [0, 0, 1]], I: [[-0.5,  0.5,  0.5], [ 0.5, -0.5,  0.5], [ 0.5,  0.5, -0.5]], F: [[0, 0.5, 0.5], [0.5, 0, 0.5], [0.5, 0.5, 0]], R: [[ 2/3, -1/3, -1/3], [ 1/3,  1/3, -2/3], [ 1/3,  1/3,  1/3]], };
// ==========================================
// 1. THE ADAPTER
// ==========================================
function reduceToNiggliCell(sol, opts) {
    const a = sol.a, b = sol.b || sol.a, c = sol.c || sol.a;
    const alpha = sol.alpha ?? 90;
    const beta = sol.beta ?? 90;
    const gamma = sol.gamma ?? (sol.system === 'hexagonal' ? 120 : 90);
    const centering = opts && opts.centering ? opts.centering : 'P';
    return niggliReduceFromCell({ a, b, c, alpha, beta, gamma, centering }, opts);
}
// ==========================================
// 2. THE ENGINE (Robust Krivy-Gruber)
// ==========================================
function niggliReduceFromCell(cell, opts = {}) {
    const { a, b, c, alpha, beta, gamma, centering = 'P' } = cell;
    const maxIter = opts.maxIterations || BRUTUS_LIMITS.niggli.maxIterations;
    let eps = opts.eps || BRUTUS_LIMITS.niggli.initialEpsilon;

    // A cell with no volume (NaN or non-positive edges, coplanar axes) has no
    // reduced cell. It used to come back `converged: true` with NaN or zero
    // edges (a coplanar one ran the full iteration budget first); it is now
    // returned unchanged and marked unconverged, which callers already check.
    // Relative to abc: coplanar axes leave a volume of rounding dust, not 0.
    const valid = [a, b, c, alpha, beta, gamma].every(Number.isFinite) && a > 0 && b > 0 && c > 0 &&
        getVolumeTriclinic({ a, b, c, alpha, beta, gamma }) > 1e-6 * a * b * c;
    if (!valid) {
        const B0 = cellToBasis(a, b, c, alpha, beta, gamma);
        return { cell: { a, b, c, alpha, beta, gamma }, transform: I3(), basis: B0,
                 metric: basisToMetric(B0).G, iterations: 0, converged: false };
    }

    let B = cellToBasis(a, b, c, alpha, beta, gamma);
    let T = I3(); 

    let centeringKey = 'P';
    if (centering) {
        const str = String(centering).toUpperCase();
        const priority = ['F', 'I', 'R', 'A', 'B', 'C', 'P'];
        for (const cType of priority) {
            if (str.includes(`(${cType})`) || str.startsWith(cType) || str === cType) {
                centeringKey = cType;
                break;
            }
        }
    }

    const Cp = primitiveTransformByCentering[centeringKey];
    if (Cp && centeringKey !== 'P') {
        B = rightMul(B, Cp);
        T = matMul3(T, Cp);
    }

    let A, Bm, C_val, xi, eta, zeta;
    const updateMetric = () => {
        const dot = (i, j) => B[0][i]*B[0][j] + B[1][i]*B[1][j] + B[2][i]*B[2][j];
        A = dot(0,0); Bm = dot(1,1); C_val = dot(2,2);
        xi = 2 * dot(1,2); eta = 2 * dot(0,2); zeta = 2 * dot(0,1);
    };
    updateMetric();

    let iterations = 0;
    let changed = true;
    let converged = false;

    const applyTrans = (M) => {
        B = rightMul(B, M);
        T = matMul3(T, M);
        updateMetric();
        changed = true;
    };

    while (changed && iterations < maxIter) {
        changed = false;
        iterations++;

        if (iterations > BRUTUS_LIMITS.niggli.relaxAfter) eps = BRUTUS_LIMITS.niggli.relaxedEpsilon;
        if (iterations > BRUTUS_LIMITS.niggli.relaxAgainAfter) eps = BRUTUS_LIMITS.niggli.finalEpsilon;

        // Step 1: Sort A <= B <= C (strictly preserving determinant = +1)
        if (A > Bm + eps || (Math.abs(A - Bm) <= eps && Math.abs(xi) > Math.abs(eta) + eps)) {
            applyTrans([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]); 
            continue;
        }
        if (Bm > C_val + eps || (Math.abs(Bm - C_val) <= eps && Math.abs(eta) > Math.abs(zeta) + eps)) {
            applyTrans([[-1, 0, 0], [0, 0, -1], [0, -1, 0]]); 
            continue;
        }

        // Step 2: Sign Adjustment (Force strictly valid Type I or Type II)
        let s_xi = xi > eps ? 1 : (xi < -eps ? -1 : 0);
        let s_eta = eta > eps ? 1 : (eta < -eps ? -1 : 0);
        let s_zeta = zeta > eps ? 1 : (zeta < -eps ? -1 : 0);
        
        const allPositive = (s_xi > 0 && s_eta > 0 && s_zeta > 0);
        const allNonPositive = (s_xi <= 0 && s_eta <= 0 && s_zeta <= 0);
        
        if (!allPositive && !allNonPositive) {
            if (s_xi < 0 && s_eta < 0 && s_zeta > 0) { applyTrans([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]); continue; }
            if (s_xi < 0 && s_eta > 0 && s_zeta < 0) { applyTrans([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]); continue; }
            if (s_xi > 0 && s_eta < 0 && s_zeta < 0) { applyTrans([[1, 0, 0], [0, -1, 0], [0, 0, -1]]); continue; }
            
            if (s_xi > 0 && s_eta > 0 && s_zeta <= 0) { applyTrans([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]); continue; }
            if (s_xi > 0 && s_eta <= 0 && s_zeta > 0) { applyTrans([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]); continue; }
            if (s_xi <= 0 && s_eta > 0 && s_zeta > 0) { applyTrans([[1, 0, 0], [0, -1, 0], [0, 0, -1]]); continue; }
            
            if (s_xi > 0 && s_eta <= 0 && s_zeta === 0) { applyTrans([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]); continue; }
            if (s_xi > 0 && s_eta === 0 && s_zeta < 0)  { applyTrans([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]); continue; }
            if (s_eta > 0 && s_xi <= 0 && s_zeta === 0) { applyTrans([[1, 0, 0], [0, -1, 0], [0, 0, -1]]); continue; }
            if (s_eta > 0 && s_xi === 0 && s_zeta < 0)  { applyTrans([[-1, 0, 0], [0, -1, 0], [0, 0, 1]]); continue; }
            if (s_zeta > 0 && s_xi === 0 && s_eta <= 0) { applyTrans([[-1, 0, 0], [0, 1, 0], [0, 0, -1]]); continue; }
            if (s_zeta > 0 && s_eta === 0 && s_xi < 0)  { applyTrans([[1, 0, 0], [0, -1, 0], [0, 0, -1]]); continue; }
        }

        // Step 3: Reduction
        if (Math.abs(xi) > Bm + eps || (Math.abs(xi - Bm) <= eps && 2*eta < zeta - eps) || (Math.abs(xi + Bm) <= eps && zeta < -eps)) {
            const s = Math.sign(xi) || 1; applyTrans([[1,0,0],[0,1,-s],[0,0,1]]); continue;
        }
        if (Math.abs(eta) > A + eps || (Math.abs(eta - A) <= eps && 2*xi < zeta - eps) || (Math.abs(eta + A) <= eps && zeta < -eps)) {
            const s = Math.sign(eta) || 1; applyTrans([[1,0,-s],[0,1,0],[0,0,1]]); continue;
        }
        if (Math.abs(zeta) > A + eps || (Math.abs(zeta - A) <= eps && 2*xi < eta - eps) || (Math.abs(zeta + A) <= eps && eta < -eps)) {
            const s = Math.sign(zeta) || 1; applyTrans([[1,-s,0],[0,1,0],[0,0,1]]); continue;
        }

        // Step 4: Body Diagonal 
        if ((xi + eta + zeta + A + Bm) < -eps || (Math.abs(xi + eta + zeta + A + Bm) <= eps && 2*(A + eta) + zeta > eps)) {
             applyTrans([[1, 0, 1], [0, 1, 1], [0, 0, 1]]); continue;
        }
    }
    // The loop ends either with nothing left to change (reduced) or out of
    // iterations with a change still pending. A reduction that finished on
    // its last allowed iteration was reported unconverged.
    converged = !changed;

    const finalCell = basisToCell(B);
    const cleanAngle = (ang) => Math.abs(ang - 90) < 1e-10 ? 90 : ang;
    finalCell.alpha = cleanAngle(finalCell.alpha);
    finalCell.beta = cleanAngle(finalCell.beta);
    finalCell.gamma = cleanAngle(finalCell.gamma);

    const finalMetric = basisToMetric(B);
    return {
        cell: finalCell,
        transform: T,
        basis: B,
        metric: finalMetric.G,
        iterations: iterations,
        converged: converged
    };
}
function generateEquivalentCells(niggliCell, N_ignored, originalSystem = null) {
    const results = { primitiveCells: [], centeredCells: {} };
    if (!niggliCell || typeof niggliCell !== 'object' || !niggliCell.a) { console.error("Invalid Niggli cell provided."); return results; }
    const minAngle = BRUTUS_LIMITS.niggli.minEquivalentAngle, maxAngle = BRUTUS_LIMITS.niggli.maxEquivalentAngle;
    // A loose symmetry guess must never choose the geometric volume formula.
    const niggliVolume = getVolumeTriclinic(niggliCell);
    results.primitiveCells.push({ ...niggliCell, description: "Reduced Cell (Niggli, centering not applied)", centering: 'P', volume: niggliVolume });
    if (originalSystem) {
        const niggliBasis = cellToBasis(niggliCell.a, niggliCell.b, niggliCell.c, niggliCell.alpha, niggliCell.beta, niggliCell.gamma);
        const primitiveToCenteredTransforms = { 'I': [[0,1,1],[1,0,1],[1,1,0]], 'F': [[-1,1,1],[1,-1,1],[1,1,-1]], 'A': [[1,0,0],[0,1,-1],[0,1,1]], 'B': [[1,0,1],[0,1,0],[-1,0,1]], 'C': [[1,-1,0],[1,1,0],[0,0,1]], 'R': [[1,0,1],[-1,1,1],[0,-1,1]] };
        const validBravaisCenterings = { 'cubic': ['P', 'I', 'F'], 'tetragonal': ['P', 'I'], 'orthorhombic': ['P', 'I', 'F', 'A', 'B', 'C'], 'hexagonal': ['P', 'R'], 'monoclinic': ['P', 'A', 'B', 'C', 'I'], 'triclinic': ['P'] };
        const allowedCenterings = validBravaisCenterings[originalSystem] || ['P'];
        for (const [centeringType, transform] of Object.entries(primitiveToCenteredTransforms)) {
            if (allowedCenterings.includes(centeringType) && centeringType !== 'P') {
                try {
                    const centeredBasis = rightMul(niggliBasis, transform); const centeredCellParams = basisToCell(centeredBasis);
                    if (Object.values(centeredCellParams).every(v => isFinite(v) && v > -1e-6) && [centeredCellParams.alpha, centeredCellParams.beta, centeredCellParams.gamma].every(a => a >= minAngle && a <= maxAngle)) {
                        const systemGuess = getSymmetry(centeredCellParams.a, centeredCellParams.b, centeredCellParams.c, centeredCellParams.alpha, centeredCellParams.beta, centeredCellParams.gamma);
                        const systemAllowed = (centeringType === 'I' && ['cubic', 'tetragonal', 'orthorhombic', 'monoclinic'].includes(systemGuess)) || (centeringType === 'F' && ['cubic', 'orthorhombic'].includes(systemGuess)) || (['A','B','C'].includes(centeringType) && ['orthorhombic', 'monoclinic'].includes(systemGuess)) || (centeringType === 'R' && ['hexagonal', 'trigonal'].includes(systemGuess));
                        if (systemAllowed) { const centeredVolume = getVolumeTriclinic(centeredCellParams); results.centeredCells[centeringType] = { ...centeredCellParams, system: systemGuess, centering: centeringType, volume: centeredVolume, description: `Conventional ${centeringType}-centered` }; }
                    }
                } catch (error) { console.error(`Error transforming to ${centeringType}-centered cell:`, error); }
            }
        }
    }
    return results;
}
