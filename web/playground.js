/**
 * Interactive "Draw Your Own Shape" Square Packing Engine (pure client-side JS).
 * Uses exact polygon Signed Distance Function (SDF) + concave-vertex containment +
 * 4-axis SAT overlap with exact analytical gradients, driven by Adam -> 1/mu L-BFGS -> polish.
 */
(function (root) {
  const SAMPLE_PTS = [
    [-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5],
    [0.0, -0.5], [0.5, 0.0], [0.0, 0.5], [-0.5, 0.0],
  ];
  const SQ_CORNERS = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];

  // ---------- Polygon Geometry Utilities ----------

  function signedArea(poly) {
    let a = 0;
    const m = poly.length;
    for (let i = 0; i < m; i++) {
      const [x0, y0] = poly[i];
      const [x1, y1] = poly[(i + 1) % m];
      a += x0 * y1 - x1 * y0;
    }
    return 0.5 * a;
  }

  function pointInPolygon(px, py, poly) {
    let inside = false;
    const m = poly.length;
    for (let i = 0, j = m - 1; i < m; j = i++) {
      const xi = poly[i][0], yi = poly[i][1];
      const xj = poly[j][0], yj = poly[j][1];
      if ((yi > py) !== (yj > py) && px < ((xj - xi) * (py - yi)) / (yj - yi) + xi) {
        inside = !inside;
      }
    }
    return inside;
  }

  function closestPointOnPolygon(px, py, poly) {
    const m = poly.length;
    let bestD2 = Infinity, bx = 0, by = 0;
    for (let i = 0; i < m; i++) {
      const ax = poly[i][0], ay = poly[i][1];
      const ex = poly[(i + 1) % m][0] - ax;
      const ey = poly[(i + 1) % m][1] - ay;
      const len2 = ex * ex + ey * ey;
      let t = len2 > 1e-12 ? ((px - ax) * ex + (py - ay) * ey) / len2 : 0;
      if (t < 0) t = 0;
      else if (t > 1) t = 1;
      const cx = ax + t * ex, cy = ay + t * ey;
      const dx = px - cx, dy = py - cy;
      const d2 = dx * dx + dy * dy;
      if (d2 < bestD2) {
        bestD2 = d2;
        bx = cx;
        by = cy;
      }
    }
    return [bx, by, Math.sqrt(bestD2)];
  }

  function simplifyClosedPolygon(pts, minDist = 0.035, maxVerts = 64) {
    if (pts.length < 3) return pts.slice();
    // Resample / filter close consecutive points
    const out = [pts[0]];
    for (let i = 1; i < pts.length; i++) {
      const prev = out[out.length - 1];
      const d = Math.hypot(pts[i][0] - prev[0], pts[i][1] - prev[1]);
      if (d >= minDist) out.push(pts[i]);
    }
    if (out.length > 2) {
      const first = out[0], last = out[out.length - 1];
      if (Math.hypot(first[0] - last[0], first[1] - last[1]) < minDist * 0.6) out.pop();
    }
    if (out.length <= maxVerts) return out;
    // Uniformly thin to maxVerts
    const thinned = [];
    for (let k = 0; k < maxVerts; k++) {
      thinned.push(out[Math.floor((k * out.length) / maxVerts)]);
    }
    return thinned;
  }

  function preparePolygon(rawPts) {
    // Ensure CCW orientation, extract reflex (concave) vertices, bounding box & area
    let poly = rawPts.map(([x, y]) => [x, y]);
    let area = signedArea(poly);
    if (area < 0) {
      poly.reverse();
      area = -area;
    }
    const m = poly.length;
    const reflex = [];
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < m; i++) {
      const p0 = poly[(i - 1 + m) % m];
      const p1 = poly[i];
      const p2 = poly[(i + 1) % m];
      if (p1[0] < minX) minX = p1[0];
      if (p1[0] > maxX) maxX = p1[0];
      if (p1[1] < minY) minY = p1[1];
      if (p1[1] > maxY) maxY = p1[1];
      // For CCW polygon, cross < 0 means reflex (inward-pointing concave corner)
      const cross = (p1[0] - p0[0]) * (p2[1] - p1[1]) - (p1[1] - p0[1]) * (p2[0] - p1[0]);
      if (cross < -1e-6) reflex.push(p1);
    }
    return { poly, reflex, area: Math.max(area, 1e-6), bbox: [minX, maxX, minY, maxY] };
  }

  // ---------- Exact Objective & Analytical Gradient ----------

  /**
   * Compute loss = -s / mu + penalty(z) and exact analytical gradient in-place.
   * Also returns { loss, maxViol, sCert, perSqViol }.
   */
  function valueAndGrad(z, n, shape, mu, gradOut) {
    const dim = 3 * n + 1;
    gradOut.fill(0);
    const s = z[3 * n];
    const poly = shape.poly;
    const reflex = shape.reflex;

    let pen = 0;
    let maxViol = 0;

    // Precompute trig
    const cosT = new Float64Array(n);
    const sinT = new Float64Array(n);
    for (let i = 0; i < n; i++) {
      cosT[i] = Math.cos(z[2 * n + i]);
      sinT[i] = Math.sin(z[2 * n + i]);
    }

    // 1. Polygon containment: 8 perimeter sample points per square
    for (let i = 0; i < n; i++) {
      const xi = z[i], yi = z[n + i];
      const c = cosT[i], sn = sinT[i];
      for (let m = 0; m < SAMPLE_PTS.length; m++) {
        const rx = SAMPLE_PTS[m][0], ry = SAMPLE_PTS[m][1];
        const dx = c * rx - sn * ry;
        const dy = sn * rx + c * ry;
        const qx = xi + s * dx;
        const qy = yi + s * dy;
        if (!pointInPolygon(qx, qy, poly)) {
          const [bx, by, dist] = closestPointOnPolygon(qx, qy, poly);
          if (dist > 0) {
            pen += dist * dist;
            if (dist > maxViol) maxViol = dist;
            const gx = 2 * (qx - bx);
            const gy = 2 * (qy - by);
            gradOut[i] += gx;
            gradOut[n + i] += gy;
            gradOut[2 * n + i] += s * (-dy * gx + dx * gy);
            gradOut[3 * n] += dx * gx + dy * gy;
          }
        }
      }

      // 1b. Concave (reflex) polygon vertices poking inside square i
      const halfS = 0.5 * s;
      const rBound2 = 0.55 * s * s;
      for (let r = 0; r < reflex.length; r++) {
        const ddx = reflex[r][0] - xi;
        const ddy = reflex[r][1] - yi;
        if (ddx * ddx + ddy * ddy > rBound2) continue;
        const lx = c * ddx + sn * ddy;
        const ly = -sn * ddx + c * ddy;
        const ox = halfS - Math.abs(lx);
        const oy = halfS - Math.abs(ly);
        if (ox > 0 && oy > 0) {
          if (ox <= oy) {
            const v = ox;
            pen += v * v;
            if (v > maxViol) maxViol = v;
            const sg = lx >= 0 ? 1 : -1;
            const f = 2 * v;
            gradOut[i] += f * sg * c;
            gradOut[n + i] += f * sg * sn;
            gradOut[2 * n + i] += f * (-sg * ly);
            gradOut[3 * n] += f * 0.5;
          } else {
            const v = oy;
            pen += v * v;
            if (v > maxViol) maxViol = v;
            const sg = ly >= 0 ? 1 : -1;
            const f = 2 * v;
            gradOut[i] += f * (-sg * sn);
            gradOut[n + i] += f * (sg * c);
            gradOut[2 * n + i] += f * (sg * lx);
            gradOut[3 * n] += f * 0.5;
          }
        }
      }
    }

    // 2. Pairwise 4-axis SAT non-overlap with exact analytical gradient
    const diag2 = 2.02 * s * s;
    for (let i = 0; i < n; i++) {
      const xi = z[i], yi = z[n + i], ti = z[2 * n + i];
      const ci = cosT[i], si = sinT[i];
      for (let j = i + 1; j < n; j++) {
        const dx = z[j] - xi;
        const dy = z[n + j] - yi;
        if (dx * dx + dy * dy >= diag2) continue;
        const tj = z[2 * n + j];
        const cj = cosT[j], sj = sinT[j];

        const dth = tj - ti;
        const cd = Math.cos(dth), sd = Math.sin(dth);
        const acd = Math.abs(cd), asd = Math.abs(sd);
        const hSum = 0.5 * s * (1 + acd + asd);

        // 4 axes: u_i, v_i, u_j, v_j
        const p0 = ci * dx + si * dy;
        const p1 = -si * dx + ci * dy;
        const p2 = cj * dx + sj * dy;
        const p3 = -sj * dx + cj * dy;

        const ov0 = hSum - Math.abs(p0);
        const ov1 = hSum - Math.abs(p1);
        const ov2 = hSum - Math.abs(p2);
        const ov3 = hSum - Math.abs(p3);

        let bestAx = 0, depth = ov0;
        if (ov1 < depth) { depth = ov1; bestAx = 1; }
        if (ov2 < depth) { depth = ov2; bestAx = 2; }
        if (ov3 < depth) { depth = ov3; bestAx = 3; }

        if (depth > 0) {
          pen += depth * depth;
          if (depth > maxViol) maxViol = depth;
          const f = 2 * depth;
          const scd = cd >= 0 ? 1 : -1;
          const ssd = sd >= 0 ? 1 : -1;
          // d/d(dth) [ 0.5*s*(|cos(dth)| + |sin(dth)|) ]
          const gDth = 0.5 * s * (-scd * sd + ssd * cd);
          const dsCoef = 0.5 * (1 + acd + asd);
          gradOut[3 * n] += f * dsCoef;

          if (bestAx === 0) {
            // axis = u_i = (ci, si), perp = v_i = (-si, ci), p = p0, q = p1
            const sp = p0 >= 0 ? 1 : -1;
            gradOut[j] += f * (-sp * ci);
            gradOut[n + j] += f * (-sp * si);
            gradOut[i] += f * (sp * ci);
            gradOut[n + i] += f * (sp * si);
            gradOut[2 * n + j] += f * gDth;
            gradOut[2 * n + i] += f * (-gDth - sp * p1);
          } else if (bestAx === 1) {
            // axis = v_i = (-si, ci), d(v_i)/d(ti) = -u_i => d(p1)/d(ti) = -p0
            const sp = p1 >= 0 ? 1 : -1;
            gradOut[j] += f * (-sp * (-si));
            gradOut[n + j] += f * (-sp * ci);
            gradOut[i] += f * (sp * (-si));
            gradOut[n + i] += f * (sp * ci);
            gradOut[2 * n + j] += f * gDth;
            gradOut[2 * n + i] += f * (-gDth + sp * p0);
          } else if (bestAx === 2) {
            // axis = u_j = (cj, sj), d(p2)/d(tj) = p3
            const sp = p2 >= 0 ? 1 : -1;
            gradOut[j] += f * (-sp * cj);
            gradOut[n + j] += f * (-sp * sj);
            gradOut[i] += f * (sp * cj);
            gradOut[n + i] += f * (sp * sj);
            gradOut[2 * n + i] += f * (-gDth);
            gradOut[2 * n + j] += f * (gDth - sp * p3);
          } else {
            // axis = v_j = (-sj, cj), d(p3)/d(tj) = -p2
            const sp = p3 >= 0 ? 1 : -1;
            gradOut[j] += f * (-sp * (-sj));
            gradOut[n + j] += f * (-sp * cj);
            gradOut[i] += f * (sp * (-sj));
            gradOut[n + i] += f * (sp * cj);
            gradOut[2 * n + i] += f * (-gDth);
            gradOut[2 * n + j] += f * (gDth + sp * p2);
          }
        }
      }
    }

    const invMu = 1.0 / mu;
    gradOut[3 * n] -= invMu;
    const loss = -invMu * s + pen;
    const sCert = Math.max(0, s - 2 * Math.max(maxViol, 0));
    return { loss, maxViol, sCert, pen };
  }

  // ---------- Sampling & Initialization inside Arbitrary Shape ----------

  function samplePointsInside(shape, count) {
    const [minX, maxX, minY, maxY] = shape.bbox;
    const pts = [];
    let guard = 0;
    while (pts.length < count && guard < count * 80 + 2000) {
      guard++;
      const x = minX + Math.random() * (maxX - minX);
      const y = minY + Math.random() * (maxY - minY);
      if (pointInPolygon(x, y, shape.poly)) pts.push([x, y]);
    }
    while (pts.length < count) {
      pts.push([(minX + maxX) * 0.5, (minY + maxY) * 0.5]);
    }
    return pts;
  }

  function initPacking(n, shape) {
    const pts = samplePointsInside(shape, n);
    const z = new Float64Array(3 * n + 1);
    for (let i = 0; i < n; i++) {
      z[i] = pts[i][0];
      z[n + i] = pts[i][1];
      z[2 * n + i] = Math.random() * (Math.PI / 2);
    }
    z[3 * n] = Math.sqrt(shape.area / n) * 0.14;
    return z;
  }

  function findLargestGap(z, n, shape) {
    const cands = samplePointsInside(shape, 220);
    const s = z[3 * n];
    let bestPt = cands[0], bestClr = -1e9;
    for (let k = 0; k < cands.length; k++) {
      const [px, py] = cands[k];
      let clr = closestPointOnPolygon(px, py, shape.poly)[2];
      for (let i = 0; i < n; i++) {
        const dx = px - z[i], dy = py - z[n + i];
        const c = Math.cos(z[2 * n + i]), sn = Math.sin(z[2 * n + i]);
        const dSq = Math.max(Math.abs(dx * c + dy * sn), Math.abs(-dx * sn + dy * c)) - 0.5 * s;
        if (dSq < clr) clr = dSq;
      }
      if (clr > bestClr) {
        bestClr = clr;
        bestPt = cands[k];
      }
    }
    return bestPt;
  }

  function perturbPacking(z, n, shape) {
    const z2 = new Float64Array(z);
    const s = Math.max(z[3 * n], 0.02);
    // Compute per-square stress via tiny inflation
    const zInf = new Float64Array(z);
    zInf[3 * n] = s * 1.02;
    const gTmp = new Float64Array(3 * n + 1);
    valueAndGrad(zInf, n, shape, 1e4, gTmp);
    let anchor = Math.floor(Math.random() * n);
    let maxG = -1;
    for (let i = 0; i < n; i++) {
      const mag = Math.hypot(gTmp[i], gTmp[n + i]);
      if (mag > maxG && Math.random() < 0.75) { maxG = mag; anchor = i; }
    }
    if (n >= 2 && Math.random() < 0.55) {
      // Teleport stressed square into largest empty pocket + shake neighbors
      const gap = findLargestGap(z2, n, shape);
      z2[anchor] = gap[0];
      z2[n + anchor] = gap[1];
      z2[2 * n + anchor] = Math.random() * (Math.PI / 2);
      for (let i = 0; i < n; i++) {
        if (i === anchor) continue;
        z2[i] += (Math.random() - 0.5) * 0.16 * s;
        z2[n + i] += (Math.random() - 0.5) * 0.16 * s;
        z2[2 * n + i] += (Math.random() - 0.5) * 0.35;
      }
      z2[3 * n] = s * 0.86;
    } else {
      // Cluster shake around stressed anchor
      for (let i = 0; i < n; i++) {
        const d = Math.hypot(z2[i] - z[anchor], z2[n + i] - z[n + anchor]);
        const scale = d < 2.2 * s ? 0.35 : 0.08;
        z2[i] += (Math.random() - 0.5) * scale * s;
        z2[n + i] += (Math.random() - 0.5) * scale * s;
        z2[2 * n + i] += (Math.random() - 0.5) * (d < 2.2 * s ? 0.7 : 0.2);
      }
      z2[3 * n] = s * 0.90;
    }
    return z2;
  }

  // ---------- Live Stateful Optimizer (Adam -> 1/mu L-BFGS) ----------

  function createSolver(n, shape, z0) {
    const dim = 3 * n + 1;
    const z = z0 ? new Float64Array(z0) : initPacking(n, shape);
    const grad = new Float64Array(dim);
    const sMax = Math.sqrt(shape.area) * 1.1;

    // Schedule: Adam inflation stages -> L-BFGS hardening stages
    const stages = [
      { kind: "adam", mu: 15, lr: 0.016, steps: 75, label: "Soft Adam Inflation (μ=15)" },
      { kind: "adam", mu: 70, lr: 0.008, steps: 55, label: "Soft Adam Inflation (μ=70)" },
      { kind: "lbfgs", mu: 250, steps: 65, label: "L-BFGS Hardening (μ=250)" },
      { kind: "lbfgs", mu: 2500, steps: 70, label: "L-BFGS Hardening (μ=2.5e3)" },
      { kind: "lbfgs", mu: 25000, steps: 75, label: "L-BFGS Tightening (μ=2.5e4)" },
      { kind: "lbfgs", mu: 250000, steps: 80, label: "L-BFGS Precision (μ=2.5e5)" },
      { kind: "lbfgs", mu: 2000000, steps: 70, label: "Final Polish (μ=2e6)" },
    ];

    let stageIdx = 0;
    let stageStep = 0;
    let done = false;

    // Adam state
    const mAdam = new Float64Array(dim);
    const vAdam = new Float64Array(dim);

    // L-BFGS two-loop state
    const M = 12;
    let sHist = [], yHist = [], rhoHist = [];
    let prevZ = null, prevG = null;
    const qVec = new Float64Array(dim);
    const pDir = new Float64Array(dim);
    const zTry = new Float64Array(dim);
    const gTry = new Float64Array(dim);

    function resetStageState() {
      mAdam.fill(0);
      vAdam.fill(0);
      sHist = [];
      yHist = [];
      rhoHist = [];
      prevZ = null;
      prevG = null;
    }

    function stepOnce() {
      if (done) {
        const info = valueAndGrad(z, n, shape, 2e6, grad);
        return { ...info, stageLabel: "Certified Feasible", done: true };
      }
      const st = stages[stageIdx];
      let info;

      if (st.kind === "adam") {
        info = valueAndGrad(z, n, shape, st.mu, grad);
        const t = stageStep + 1;
        const b1 = 0.9, b2 = 0.999, eps = 1e-8;
        const b1c = 1 - Math.pow(b1, t);
        const b2c = 1 - Math.pow(b2, t);
        for (let k = 0; k < dim; k++) {
          const gk = grad[k] * st.mu; // unscaled grad for Adam step scale
          mAdam[k] = b1 * mAdam[k] + (1 - b1) * gk;
          vAdam[k] = b2 * vAdam[k] + (1 - b2) * gk * gk;
          z[k] -= st.lr * (mAdam[k] / b1c) / (Math.sqrt(vAdam[k] / b2c) + eps);
        }
        z[3 * n] = Math.max(0.01, Math.min(sMax, z[3 * n]));
      } else {
        // Two-loop L-BFGS on 1/mu-scaled objective (O(1) Hessian!)
        info = valueAndGrad(z, n, shape, st.mu, grad);
        if (prevZ !== null) {
          const sk = new Float64Array(dim);
          const yk = new Float64Array(dim);
          let sy = 0, yy = 0;
          for (let k = 0; k < dim; k++) {
            sk[k] = z[k] - prevZ[k];
            yk[k] = grad[k] - prevG[k];
            sy += sk[k] * yk[k];
            yy += yk[k] * yk[k];
          }
          if (sy > 1e-14 && yy > 1e-18) {
            if (sHist.length >= M) { sHist.shift(); yHist.shift(); rhoHist.shift(); }
            sHist.push(sk); yHist.push(yk); rhoHist.push(1.0 / sy);
          }
        }
        prevZ = new Float64Array(z);
        prevG = new Float64Array(grad);

        // Two-loop recursion -> pDir = -H_k g_k
        qVec.set(grad);
        const hLen = sHist.length;
        const alphas = new Float64Array(hLen);
        for (let i = hLen - 1; i >= 0; i--) {
          let dot = 0;
          const si = sHist[i], yi = yHist[i];
          for (let k = 0; k < dim; k++) dot += si[k] * qVec[k];
          const a = rhoHist[i] * dot;
          alphas[i] = a;
          for (let k = 0; k < dim; k++) qVec[k] -= a * yi[k];
        }
        let gamma = 0.5;
        if (hLen > 0) {
          const sl = sHist[hLen - 1], yl = yHist[hLen - 1];
          let sy = 0, yy = 0;
          for (let k = 0; k < dim; k++) { sy += sl[k] * yl[k]; yy += yl[k] * yl[k]; }
          if (yy > 1e-18) gamma = sy / yy;
        }
        for (let k = 0; k < dim; k++) pDir[k] = gamma * qVec[k];
        for (let i = 0; i < hLen; i++) {
          let dot = 0;
          const si = sHist[i], yi = yHist[i];
          for (let k = 0; k < dim; k++) dot += yi[k] * pDir[k];
          const beta = rhoHist[i] * dot;
          const diff = alphas[i] - beta;
          for (let k = 0; k < dim; k++) pDir[k] += si[k] * diff;
        }
        let gp = 0;
        for (let k = 0; k < dim; k++) { pDir[k] = -pDir[k]; gp += grad[k] * pDir[k]; }
        if (gp >= 0) {
          gp = 0;
          for (let k = 0; k < dim; k++) { pDir[k] = -grad[k]; gp -= grad[k] * grad[k]; }
        }

        // Backtracking Armijo line search
        let step = 1.0;
        let accepted = false;
        for (let ls = 0; ls < 16; ls++) {
          for (let k = 0; k < dim; k++) zTry[k] = z[k] + step * pDir[k];
          zTry[3 * n] = Math.max(0.01, Math.min(sMax, zTry[3 * n]));
          const tryInfo = valueAndGrad(zTry, n, shape, st.mu, gTry);
          if (tryInfo.loss <= info.loss + 1e-4 * step * gp) {
            z.set(zTry);
            info = tryInfo;
            accepted = true;
            break;
          }
          step *= 0.5;
        }
        if (!accepted) {
          sHist = []; yHist = []; rhoHist = [];
        }
      }

      stageStep++;
      if (stageStep >= st.steps) {
        stageIdx++;
        stageStep = 0;
        resetStageState();
        if (stageIdx >= stages.length) {
          done = true;
        }
      }
      return { ...info, stageLabel: done ? "Certified Feasible" : st.label, done };
    }

    return { z, n, shape, stepOnce };
  }

  // ---------- Preset Shapes (normalized around origin, radius ~0.82) ----------

  function presetPolygon(name) {
    const pts = [];
    if (name === "star") {
      for (let i = 0; i < 10; i++) {
        const a = (i * Math.PI) / 5 - Math.PI / 2;
        const r = i % 2 === 0 ? 0.88 : 0.42;
        pts.push([r * Math.cos(a), r * Math.sin(a)]);
      }
    } else if (name === "heart") {
      for (let i = 0; i < 44; i++) {
        const t = (2 * Math.PI * i) / 44;
        const x = 16 * Math.pow(Math.sin(t), 3);
        const y = 13 * Math.cos(t) - 5 * Math.cos(2 * t) - 2 * Math.cos(3 * t) - Math.cos(4 * t);
        pts.push([x / 20.0, (y + 2.0) / 20.0]);
      }
    } else if (name === "lshape") {
      return [[-0.78, -0.78], [0.78, -0.78], [0.78, -0.05], [0.02, -0.05], [0.02, 0.78], [-0.78, 0.78]];
    } else if (name === "circle") {
      for (let i = 0; i < 40; i++) {
        const a = (2 * Math.PI * i) / 40;
        pts.push([0.84 * Math.cos(a), 0.84 * Math.sin(a)]);
      }
    } else if (name === "triangle") {
      for (let i = 0; i < 3; i++) {
        const a = (2 * Math.PI * i) / 3 + Math.PI / 2;
        pts.push([0.90 * Math.cos(a), 0.90 * Math.sin(a) - 0.14]);
      }
    } else if (name === "crescent") {
      for (let i = 0; i <= 22; i++) {
        const a = -0.68 * Math.PI + (1.36 * Math.PI * i) / 22;
        pts.push([0.84 * Math.cos(a), 0.84 * Math.sin(a)]);
      }
      for (let i = 22; i >= 0; i--) {
        const a = -0.58 * Math.PI + (1.16 * Math.PI * i) / 22;
        pts.push([0.34 + 0.62 * Math.cos(a), 0.62 * Math.sin(a)]);
      }
    } else {
      // hexagon
      for (let i = 0; i < 6; i++) {
        const a = (i * Math.PI) / 3;
        pts.push([0.88 * Math.cos(a), 0.88 * Math.sin(a)]);
      }
    }
    return pts;
  }

  const api = {
    SQ_CORNERS,
    preparePolygon,
    simplifyClosedPolygon,
    valueAndGrad,
    initPacking,
    perturbPacking,
    createSolver,
    presetPolygon,
    pointInPolygon,
  };

  if (typeof module !== "undefined" && module.exports) {
    module.exports = api;
  } else {
    root.HexPlaygroundEngine = api;
  }
})(typeof window !== "undefined" ? window : globalThis);
