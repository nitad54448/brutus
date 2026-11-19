/* A cell carried to another space group by a change of basis (P, p), as in International Tables A, 1.5:
 *
 *   (a', b', c') = (a, b, c) P        p: the new origin in the old basis
 *   G' = P^T G P
 *   (W', w') = (P^-1 W P,  P^-1 (W p + w - p))
 *
 * P is row-major, its COLUMNS are the new basis vectors in the old basis ("a+b,-a+b,c": columns (1,1,0), (-1,1,0), (0,0,1)).
 * Brutus has a cell and no atoms, so only the basis, the operators and the metric are handled here: finding the changes of
 * basis that relate two groups, and the cell they give. */
(function (root) {
  'use strict';
  var I3 = [1, 0, 0, 0, 1, 0, 0, 0, 1];

  function det3(m) { return m[0] * (m[4] * m[8] - m[5] * m[7]) - m[1] * (m[3] * m[8] - m[5] * m[6]) + m[2] * (m[3] * m[7] - m[4] * m[6]); }
  function inv3(m) {
    var d = det3(m);
    if (Math.abs(d) < 1e-12) return null;
    return [(m[4] * m[8] - m[5] * m[7]) / d, (m[2] * m[7] - m[1] * m[8]) / d, (m[1] * m[5] - m[2] * m[4]) / d,
            (m[5] * m[6] - m[3] * m[8]) / d, (m[0] * m[8] - m[2] * m[6]) / d, (m[2] * m[3] - m[0] * m[5]) / d,
            (m[3] * m[7] - m[4] * m[6]) / d, (m[1] * m[6] - m[0] * m[7]) / d, (m[0] * m[4] - m[1] * m[3]) / d];
  }
  function mul3(a, b) { var o = new Array(9); for (var i = 0; i < 3; i++) for (var j = 0; j < 3; j++) o[i * 3 + j] = a[i * 3] * b[j] + a[i * 3 + 1] * b[3 + j] + a[i * 3 + 2] * b[6 + j]; return o; }
  function mulv(m, v) { return [m[0] * v[0] + m[1] * v[1] + m[2] * v[2], m[3] * v[0] + m[4] * v[1] + m[5] * v[2], m[6] * v[0] + m[7] * v[1] + m[8] * v[2]]; }
  function transpose(m) { return [m[0], m[3], m[6], m[1], m[4], m[7], m[2], m[5], m[8]]; }
  function clean(v) { var r = Math.round(v); return Math.abs(v - r) < 1e-9 ? r : v; }
  function wrap(v) { v -= Math.floor(v); if (v > 1 - 1e-9) v = 0; return Math.abs(v) < 1e-12 ? 0 : v; }
  function isInt(v) { return Math.abs(v - Math.round(v)) < 1e-6; }

  // ---------------------------------------------------------------- metric
  function metric(c) {
    var r = Math.PI / 180, ca = Math.cos(c.alpha * r), cb = Math.cos(c.beta * r), cg = Math.cos(c.gamma * r);
    return [c.a * c.a, c.a * c.b * cg, c.a * c.c * cb, c.a * c.b * cg, c.b * c.b, c.b * c.c * ca, c.a * c.c * cb, c.b * c.c * ca, c.c * c.c];
  }
  function cellFromMetric(G) {
    var a = Math.sqrt(G[0]), b = Math.sqrt(G[4]), c = Math.sqrt(G[8]), d = 180 / Math.PI;
    return { a: a, b: b, c: c, alpha: Math.acos(Math.max(-1, Math.min(1, G[5] / (b * c)))) * d, beta: Math.acos(Math.max(-1, Math.min(1, G[2] / (a * c)))) * d, gamma: Math.acos(Math.max(-1, Math.min(1, G[1] / (a * b)))) * d };
  }
  function transformCell(cell, P) { return cellFromMetric(mul3(mul3(transpose(P), metric(cell)), P)); }

  function fracText(v) {
    var neg = v < 0, a = Math.abs(v);
    for (var d = 1; d <= 24; d++) { var n = Math.round(a * d); if (Math.abs(a * d - n) < 1e-6) return (neg ? '-' : '') + (d === 1 ? String(n) : n + '/' + d); }
    return String(+v.toFixed(6));
  }
  function formatBasis(P) {
    return [0, 1, 2].map(function (j) {
      var s = '';
      for (var i = 0; i < 3; i++) {
        var c = P[i * 3 + j];
        if (Math.abs(c) < 1e-9) continue;
        var t = Math.abs(Math.abs(c) - 1) < 1e-9 ? '' : fracText(Math.abs(c));
        s += (c < 0 ? '-' : s ? '+' : '') + t + 'abc'.charAt(i);
      }
      return s || '0';
    }).join(',');
  }
  function formatShift(p) { return p.map(fracText).join(','); }

  // ---------------------------------------------------------------- operators
  function opToNew(op, P, p, Pi) {
    Pi = Pi || inv3(P);
    var W = op.r, Wn = mul3(mul3(Pi, W), P).map(clean), Wp = mulv(W, p), w = op.t;
    var t = mulv(Pi, [Wp[0] + w[0] - p[0], Wp[1] + w[1] - p[1], Wp[2] + w[2] - p[2]]).map(wrap);
    return { r: Wn, t: t };
  }
  function opToOld(op, P, p, Pi) {
    Pi = Pi || inv3(P);
    var Wo = mul3(mul3(P, op.r), Pi).map(clean), Pw = mulv(P, op.t), Wp = mulv(Wo, p);
    return { r: Wo, t: [Pw[0] + p[0] - Wp[0], Pw[1] + p[1] - Wp[1], Pw[2] + p[2] - Wp[2]].map(wrap) };
  }
  function rotKey(r) { return r.map(function (v) { return Math.round(v); }).join(','); }
  function intRot(r) { return r.every(isInt); }
  // the translations of a group by rotation, for membership tests
  function index(ops) {
    var m = new Map();
    ops.forEach(function (o) { var k = rotKey(o.r); if (!m.has(k)) m.set(k, []); m.get(k).push(o.t); });
    return m;
  }
  function member(op, idx) {
    if (!intRot(op.r)) return false;
    var ts = idx.get(rotKey(op.r));
    if (!ts) return false;
    return ts.some(function (t) { return isInt(op.t[0] - t[0]) && isInt(op.t[1] - t[1]) && isInt(op.t[2] - t[2]); });
  }

  // ---------------------------------------------------------------- finding a transformation
  var unimodular = null;
  function candidates() {
    if (unimodular) return unimodular;
    unimodular = [];
    var v = [-1, 0, 1], m = new Array(9);
    (function rec(i) {
      if (i === 9) { if (Math.abs(det3(m) - 1) < 1e-9) unimodular.push(m.slice()); return; }
      for (var k = 0; k < 3; k++) { m[i] = v[k]; rec(i + 1); }
    })(0);
    unimodular.sort(function (a, b) { return offDiagonal(a) - offDiagonal(b); });
    return unimodular;
  }
  function offDiagonal(P) { var n = 0; for (var i = 0; i < 9; i++) if (Math.abs(P[i] - I3[i]) > 1e-9) n++; return n; }
  function metricMisfit(cell, normalise) {
    if (!normalise) return 0;
    var n = normalise(cell);
    if (!n) return Infinity;
    return Math.max(Math.abs(n.a - cell.a) / cell.a, Math.abs(n.b - cell.b) / cell.b, Math.abs(n.c - cell.c) / cell.c,
                    Math.abs(n.alpha - cell.alpha) / 90, Math.abs(n.beta - cell.beta) / 90, Math.abs(n.gamma - cell.gamma) / 90);
  }
  var shiftCache = null;
  function shiftList() {
    if (shiftCache) return shiftCache;
    shiftCache = [];
    // eighths and twelfths, which the index-3 klassengleiche subgroups need
    var seen = {};
    [8, 12].forEach(function (n) {
      for (var i = 0; i < n; i++) for (var j = 0; j < n; j++) for (var k = 0; k < n; k++) {
        var key = [i / n, j / n, k / n].map(function (v) { return Math.round(v * 24); }).join(',');
        if (!seen[key]) { seen[key] = 1; shiftCache.push([i / n, j / n, k / n]); }
      }
    });
    shiftCache.sort(function (a, b) { return shiftSize(a) - shiftSize(b); });
    return shiftCache;
  }
  function findTransforms(fromOps, toOps, cell, opts) {
    opts = opts || {};
    var maxMisfit = opts.maxMisfit != null ? opts.maxMisfit : BRUTUS_LIMITS.conversion.maxMisfit, limit = opts.limit || BRUTUS_LIMITS.conversion.resultLimit, out = [];
    var oldIdx = index(fromOps), newIdx = index(toOps), oldRot = new Set(fromOps.map(function (o) { return rotKey(o.r); })), newRot = new Set(toOps.map(function (o) { return rotKey(o.r); }));
    var shifts = shiftList();
    var unit = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
    var oldLattice = unit.concat(oldIdx.get(rotKey(I3)) || []), newLattice = unit.concat(newIdx.get(rotKey(I3)) || []);
    var oldCache = new Map(), newCache = new Map();
    // The rotation test runs for every candidate matrix against every target
    // setting tried, thousands of times per subgroup named: inverses are kept
    // with the matrix list, each distinct rotation is tested once, and a
    // rotation is compared as a number, not as a string built for the purpose.
    var matrices = opts.matrices || candidates(), inverses = inverseList(matrices);
    var oldCodes = new Set(), newCodes = new Set(), fromRot = [], toRot = [];
    fromOps.forEach(function (o) { var c = rotCode(o.r); if (!oldCodes.has(c)) { oldCodes.add(c); fromRot.push(o.r); } });
    toOps.forEach(function (o) { var c = rotCode(o.r); if (!newCodes.has(c)) { newCodes.add(c); toRot.push(o.r); } });
    matrices.forEach(function (P, mi) {
      if (opts.firstHit && out.length) return;
      var Pi = inverses[mi];
      if (!Pi) return;
      var sub = conjugatesAllIn(P, toRot, Pi, oldCodes);
      var sup = conjugatesAllIn(Pi, fromRot, P, newCodes);
      // The LATTICES must be related too, not only the operators modulo
      // integers. The new group is a subgroup of the old one only if its basis
      // vectors (the columns of P) are lattice translations of the old group;
      // it is a supergroup only if the old basis vectors (the columns of
      // P^-1) are lattice translations of the new one. Without this test a
      // half-volume cell passed as the "same" group, and such cells, being
      // more compact, filled the rows shown ahead of the real change of axes.
      sub = sub && latticeColumns(P, oldIdx);
      sup = sup && latticeColumns(Pi, newIdx);
      if (!sub && !sup) return;
      var newCell = transformCell(cell, P), misfit = metricMisfit(newCell, opts.normalise);
      if (!(misfit <= maxMisfit)) return;
      // A supergroup has symmetry the old group does not: the CELL must have
      // it too. (A triclinic cell with angles 80/85/95 was offered P2_1/c.)
      if (sup && !metricInvariant(newCell, toOps)) { sup = false; if (!sub) return; }
      // Everything that does not depend on the origin shift is computed once
      // per matrix, not once per shift (about 2000 of them):
      //   old-basis image of a new operator:  (P W' P^-1,  P w' + p - (P W' P^-1) p)
      //   new-basis image of an old operator: (P^-1 W P,   P^-1 W p + P^-1 w - P^-1 p)
      var subOps = sub ? toOps.map(function (o) {
        var Wo = mul3(mul3(P, o.r), Pi).map(clean);
        return { r: Wo, ts: intRot(Wo) ? oldIdx.get(rotKey(Wo)) : null, Pw: mulv(P, o.t) };
      }) : null;
      var supOps = sup ? fromOps.map(function (o) {
        var Wn = mul3(mul3(Pi, o.r), P).map(clean);
        return { r: Wn, ts: intRot(Wn) ? newIdx.get(rotKey(Wn)) : null, PiW: mul3(Pi, o.r), Piw: mulv(Pi, o.t) };
      }) : null;
      if (subOps && subOps.some(function (e) { return !e.ts; })) subOps = null;
      if (supOps && supOps.some(function (e) { return !e.ts; })) supOps = null;
      // Before trying some two thousand origin shifts: a test no shift can
      // change. An operator (W, w) moved to the origin p becomes
      // (W, w + (I - W) p), and S = I + W + ... + W^(n-1) annihilates (I - W),
      // so S w is the same at every origin (it is the screw or glide part,
      // n times). The image can only be an operator (W, t) of the other group
      // if S (w - t) lies in S applied to that group's lattice. This is what
      // tells 2 from 2_1 and a mirror from a glide, and it rejects a setting
      // of the same point group at once instead of after the whole search.
      if (subOps && !subOps.every(function (e) { return screwPartMatches(e.r, e.Pw, e.ts, oldLattice, oldCache); })) subOps = null;
      if (supOps && !supOps.every(function (e) { return screwPartMatches(e.r, e.Piw, e.ts, newLattice, newCache); })) supOps = null;
      if (!subOps && !supOps) return;
      var hasT = function (ts, t) { return ts.some(function (u) { return isInt(t[0] - u[0]) && isInt(t[1] - u[1]) && isInt(t[2] - u[2]); }); };
      for (var s = 0; s < shifts.length; s++) {
        var p = shifts[s];
        var okSub = !!subOps && subOps.every(function (e) {
          var Wp = mulv(e.r, p);
          return hasT(e.ts, [e.Pw[0] + p[0] - Wp[0], e.Pw[1] + p[1] - Wp[1], e.Pw[2] + p[2] - Wp[2]]);
        });
        var Pip = supOps ? mulv(Pi, p) : null;
        var okSup = !!supOps && supOps.every(function (e) {
          var q = mulv(e.PiW, p);
          return hasT(e.ts, [q[0] + e.Piw[0] - Pip[0], q[1] + e.Piw[1] - Pip[1], q[2] + e.Piw[2] - Pip[2]]);
        });
        if (okSub || okSup) {
          out.push({ P: P, p: p.map(function (v) { return v > 0.5 + 1e-9 ? v - 1 : v; }), relation: okSub && okSup ? 'same' : okSub ? 'subgroup' : 'supergroup', misfit: misfit, volume: Math.abs(Math.log(Math.abs(det3(P)))), changed: offDiagonal(P), shift: shiftSize(p), compact: compactness(newCell), cell: newCell });
          break;
        }
      }
    });
    var rank = { same: 0, subgroup: 1, supergroup: 2 };
    // The relation first (the same group in other axes before a subgroup or a
    // supergroup), then the change of volume (none before a doubling or a
    // halving); only then compactness and the rest.
    out.sort(function (a, b) { return (Math.round(a.misfit * 1e4) - Math.round(b.misfit * 1e4)) || (rank[a.relation] - rank[b.relation]) || (Math.round(a.volume * 1e3) - Math.round(b.volume * 1e3)) || ((a.changed > 0) - (b.changed > 0)) || (Math.round(a.compact * 1e3) - Math.round(b.compact * 1e3)) || (acute(a.cell) - acute(b.cell)) || (a.changed - b.changed) || (a.shift - b.shift) || (rank[a.relation] - rank[b.relation]); });
    return out.slice(0, limit);
  }
  // ---- the rotation test, without allocation ------------------------------
  var inverseCache = new WeakMap();
  function inverseList(matrices) {
    var hit = inverseCache.get(matrices);
    if (hit) return hit;
    hit = matrices.map(function (P) { var Pi = inv3(P); return Pi ? Pi.map(clean) : null; });
    inverseCache.set(matrices, hit);
    return hit;
  }
  // An integer matrix as one number (entries -3..3), as its text key beyond
  // that, null when it is not an integer matrix at all.
  function rotCode(r) {
    var code = 0;
    for (var i = 0; i < 9; i++) {
      var v = r[i], n = Math.round(v);
      if (Math.abs(v - n) > 1e-6) return null;
      if (n < -3 || n > 3) return rotKey(r);
      code = code * 7 + (n + 3);
    }
    return code;
  }
  var conjTmp = new Array(9), conjOut = new Array(9);
  // Is A r B, for every rotation r of the list, a rotation of the code set?
  function conjugatesAllIn(A, rots, B, codes) {
    for (var k = 0; k < rots.length; k++) {
      var r = rots[k], i, j;
      for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) conjTmp[i * 3 + j] = A[i * 3] * r[j] + A[i * 3 + 1] * r[3 + j] + A[i * 3 + 2] * r[6 + j];
      for (i = 0; i < 3; i++) for (j = 0; j < 3; j++) conjOut[i * 3 + j] = conjTmp[i * 3] * B[j] + conjTmp[i * 3 + 1] * B[3 + j] + conjTmp[i * 3 + 2] * B[6 + j];
      var code = rotCode(conjOut);
      if (code === null || !codes.has(code)) return false;
    }
    return true;
  }
  // ---- the origin-independent part of an operator ------------------------
  // Everything is done in integers (units of 1/144, which holds every product
  // of a centring matrix and a translation of the tables). A value that is not
  // such a multiple makes the test undecided, and undecided means "go on to
  // the exact search": the test may only ever reject what cannot match.
  var SCREW_SCALE = 144;
  function scaledInt(v) {
    var out = [0, 0, 0];
    for (var i = 0; i < 3; i++) {
      var x = v[i] * SCREW_SCALE, r = Math.round(x);
      if (Math.abs(x - r) > 1e-6) return null;
      out[i] = r;
    }
    return out;
  }
  // S = I + W + ... + W^(n-1), n the order of the rotation part.
  function orbitSum(W) {
    var S = I3.slice(), M = W.slice();
    for (var n = 1; n < 12; n++) {
      var isI = true;
      for (var i = 0; i < 9; i++) if (Math.abs(M[i] - I3[i]) > 1e-9) { isI = false; break; }
      if (isI) return S.map(clean);
      for (var j = 0; j < 9; j++) S[j] += M[j];
      M = mul3(M, W);
    }
    return null;
  }
  // Integer generators -> one pivot vector per coordinate (a Hermite form).
  function latticePivots(gens) {
    var g = gens.map(function (v) { return v.slice(); }), piv = [null, null, null];
    for (var r = 0; r < 3; r++) {
      var cur = null;
      for (var i = 0; i < g.length; i++) {
        var v = g[i];
        if (!v || v[r] === 0) continue;
        if (!cur) { cur = v; g[i] = null; continue; }
        while (v[r] !== 0) {
          var q = Math.trunc(cur[r] / v[r]);
          var rem = [cur[0] - q * v[0], cur[1] - q * v[1], cur[2] - q * v[2]];
          cur = v; v = rem;
        }
        g[i] = v;
      }
      piv[r] = cur;
    }
    return piv;
  }
  function inPivotLattice(piv, v) {
    v = v.slice();
    for (var r = 0; r < 3; r++) {
      if (v[r] === 0) continue;
      var p = piv[r];
      if (!p || v[r] % p[r] !== 0) return false;
      var q = v[r] / p[r];
      v[0] -= q * p[0]; v[1] -= q * p[1]; v[2] -= q * p[2];
    }
    return true;
  }
  // Can (W, w) become one of the operators (W, t), t in ts, at SOME origin?
  // false only when it certainly cannot.
  function screwPartMatches(W, w, ts, lattice, cache) {
    var key = rotKey(W), entry = cache.get(key);
    if (entry === undefined) {
      var S = orbitSum(W), gens = null;
      if (S) {
        gens = lattice.map(function (g) { return scaledInt(mulv(S, g)); });
        if (gens.some(function (g) { return !g; })) gens = null;
      }
      entry = gens ? { S: S, piv: latticePivots(gens) } : null;
      cache.set(key, entry);
    }
    if (!entry) return true;
    for (var i = 0; i < ts.length; i++) {
      var v = scaledInt(mulv(entry.S, [w[0] - ts[i][0], w[1] - ts[i][1], w[2] - ts[i][2]]));
      if (!v || inPivotLattice(entry.piv, v)) return true;
    }
    return false;
  }
  // A fingerprint of a group that no change of axes or origin alters: for
  // each distinct rotation part its trace, its determinant, and whether the
  // group holds an operator with that rotation and no screw or glide part
  // (one that fixes a point). Two settings of one group have the same
  // fingerprint, so a target whose fingerprint differs cannot be a name for a
  // subgroup, and need not be searched. null when it cannot be decided.
  function signature(ops) {
    var idx = index(ops), lattice = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].concat(idx.get(rotKey(I3)) || []);
    var cache = new Map(), parts = [], seen = new Set(), undecided = false;
    ops.forEach(function (o) {
      var key = rotKey(o.r);
      if (seen.has(key) || undecided) return;
      seen.add(key);
      var S = orbitSum(o.r);
      if (!S) { undecided = true; return; }
      var gens = lattice.map(function (g) { return scaledInt(mulv(S, g)); });
      if (gens.some(function (g) { return !g; })) { undecided = true; return; }
      var piv = latticePivots(gens), fixesPoint = false, ts = idx.get(key);
      for (var i = 0; i < ts.length; i++) {
        var v = scaledInt(mulv(S, ts[i]));
        if (!v) { undecided = true; return; }
        if (inPivotLattice(piv, v)) { fixesPoint = true; break; }
      }
      var r = o.r, trace = Math.round(r[0] + r[4] + r[8]), det = Math.round(det3(r));
      parts.push(trace + ',' + det + ',' + (fixesPoint ? 1 : 0));
    });
    return undecided ? null : parts.sort().join(';');
  }
  // Is every column of M a lattice translation of the group indexed by idx
  // (an identity-rotation operator: an integer vector, or one of the centring
  // translations)? A group listed without its identity is taken as primitive.
  function latticeColumns(M, idx) {
    var ts = idx.get(rotKey(I3)) || [[0, 0, 0]];
    for (var j = 0; j < 3; j++) {
      var col = [M[j], M[3 + j], M[6 + j]];
      if (!ts.some(function (t) { return isInt(col[0] - t[0]) && isInt(col[1] - t[1]) && isInt(col[2] - t[2]); })) return false;
    }
    return true;
  }
  // Do the rotations of `ops` leave the metric of `cell` unchanged, within the
  // conversion tolerances?
  function metricInvariant(cell, ops) {
    var G = metric(cell), lim = BRUTUS_LIMITS.conversion, seen = {};
    for (var i = 0; i < ops.length; i++) {
      var k = rotKey(ops[i].r);
      if (seen[k]) continue;
      seen[k] = 1;
      var c = cellFromMetric(mul3(mul3(transpose(ops[i].r), G), ops[i].r));
      if (Math.abs(c.a - cell.a) > lim.axisRelativeTolerance * cell.a || Math.abs(c.b - cell.b) > lim.axisRelativeTolerance * cell.b ||
          Math.abs(c.c - cell.c) > lim.axisRelativeTolerance * cell.c || Math.abs(c.alpha - cell.alpha) > lim.angleToleranceDeg ||
          Math.abs(c.beta - cell.beta) > lim.angleToleranceDeg || Math.abs(c.gamma - cell.gamma) > lim.angleToleranceDeg) return false;
    }
    return true;
  }
  function shiftSize(p) { return p.reduce(function (s, v) { var w = v - Math.floor(v); return s + Math.min(w, 1 - w); }, 0); }
  function acute(c) { return (c.alpha < 89.999) + (c.beta < 89.999) + (c.gamma < 89.999); }
  function compactness(c) { return (c.a + c.b + c.c) / Math.cbrt(Math.max(1e-9, c.a * c.b * c.c)) + (Math.abs(c.alpha - 90) + Math.abs(c.beta - 90) + Math.abs(c.gamma - 90)) / 90; }

  var api = { inv3: inv3, mul3: mul3, mulv: mulv, transformCell: transformCell, formatBasis: formatBasis, formatShift: formatShift, findTransforms: findTransforms, candidates: candidates, signature: signature };
  root.SGConvert = api;
  if (typeof module !== 'undefined' && module.exports) module.exports = api;
})(typeof globalThis !== 'undefined' ? globalThis : this);
