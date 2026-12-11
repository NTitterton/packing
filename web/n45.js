(() => {
  "use strict";

  const APO = Math.sqrt(3) / 2;
  const HEX_AREA_UNIT = 1.5 * Math.sqrt(3);
  const HEX_VERTS = Array.from({ length: 6 }, (_, k) => {
    const a = (k * Math.PI) / 3;
    return [Math.cos(a), Math.sin(a)];
  });
  const NORMALS = Array.from({ length: 6 }, (_, k) => {
    const a = ((30 + 60 * k) * Math.PI) / 180;
    return [Math.cos(a), Math.sin(a)];
  });

  // Strictly periodic pi/2 orientation palette (matches app.js & playground-ui.js)
  function orientColor(theta) {
    const a = 4 * theta;
    const h = ((Math.atan2(Math.sin(a), Math.cos(a)) / (2 * Math.PI)) * 360 + 360) % 360;
    // Map hue into cool cyan-blue-violet-amber-emerald palette
    const hue = (195 + h * 0.48) % 360;
    return `hsl(${hue.toFixed(1)}, 74%, 58%)`;
  }

  // Color ramp helpers returning [r, g, b]
  function lerp3(c1, c2, t) {
    const u = Math.max(0, Math.min(1, t));
    return [
      Math.round(c1[0] + (c2[0] - c1[0]) * u),
      Math.round(c1[1] + (c2[1] - c1[1]) * u),
      Math.round(c1[2] + (c2[2] - c1[2]) * u),
    ];
  }

  // Multi-island topographic ramp: deep emerald trench -> teal -> indigo -> slate ridge
  const TOPO_STOPS = [
    [0.00, [10, 110, 82]],
    [0.18, [14, 92, 110]],
    [0.42, [22, 54, 98]],
    [0.70, [30, 41, 76]],
    [1.00, [19, 25, 42]],
  ];

  // Exact 135-D log10(E) ramp: deep emerald/cyan zero-energy basin -> indigo -> magenta -> fiery orange/red barrier
  const SLICE_STOPS = [
    [0.00, [16, 185, 129]],
    [0.18, [14, 116, 144]],
    [0.40, [37, 50, 112]],
    [0.62, [126, 34, 110]],
    [0.82, [217, 70, 56]],
    [1.00, [251, 191, 36]],
  ];

  function sampleRamp(stops, t) {
    const u = Math.max(0, Math.min(1, t));
    for (let i = 0; i < stops.length - 1; i++) {
      if (u <= stops[i + 1][0]) {
        const local = (u - stops[i][0]) / (stops[i + 1][0] - stops[i][0] + 1e-12);
        return lerp3(stops[i][1], stops[i + 1][1], local);
      }
    }
    return stops[stops.length - 1][1];
  }

  // Exact SAT overlap + wall containment check for 45 squares (for live morph inspection!)
  function evaluatePacking(q, n, s) {
    const x = q.slice(0, n);
    const y = q.slice(n, 2 * n);
    const t = q.slice(2 * n, 3 * n);
    const cs = new Float64Array(n);
    const sn = new Float64Array(n);
    const sqStress = new Float64Array(n);
    let totE = 0;
    let maxV = 0;

    for (let i = 0; i < n; i++) {
      cs[i] = Math.cos(t[i]);
      sn[i] = Math.sin(t[i]);
      const ux = cs[i], uy = sn[i];
      const vx = -sn[i], vy = cs[i];
      for (let k = 0; k < 6; k++) {
        const nx = NORMALS[k][0], ny = NORMALS[k][1];
        const ext = 0.5 * s * (Math.abs(ux * nx + uy * ny) + Math.abs(vx * nx + vy * ny));
        const viol = x[i] * nx + y[i] * ny + ext - APO;
        if (viol > 0) {
          totE += viol * viol;
          sqStress[i] += viol;
          if (viol > maxV) maxV = viol;
        }
      }
    }

    for (let i = 0; i < n; i++) {
      const uix = cs[i], uiy = sn[i], vix = -sn[i], viy = cs[i];
      for (let j = i + 1; j < n; j++) {
        const dx = x[j] - x[i], dy = y[j] - y[i];
        // Quick bounding circle rejection (sqrt(2)*s)
        if (dx * dx + dy * dy > 2.02 * s * s) continue;
        const ujx = cs[j], ujy = sn[j], vjx = -sn[j], vjy = cs[j];
        const axes = [
          [uix, uiy],
          [vix, viy],
          [ujx, ujy],
          [vjx, vjy],
        ];
        let minOv = 1e9;
        for (let a = 0; a < 4; a++) {
          const ax = axes[a][0], ay = axes[a][1];
          const hi = 0.5 * s * (Math.abs(ax * uix + ay * uiy) + Math.abs(ax * vix + ay * viy));
          const hj = 0.5 * s * (Math.abs(ax * ujx + ay * ujy) + Math.abs(ax * vjx + ay * vjy));
          const ov = hi + hj - Math.abs(ax * dx + ay * dy);
          if (ov < minOv) minOv = ov;
        }
        if (minOv > 0) {
          totE += minOv * minOv;
          sqStress[i] += minOv;
          sqStress[j] += minOv;
          if (minOv > maxV) maxV = minOv;
        }
      }
    }
    return { totE, maxV, sqStress };
  }

  // Draw a 45-square packing inside the regular hexagon on basinCanvas
  function drawPacking(canvas, q, n, s, mode, stressArr) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#080d1a";
    ctx.fillRect(0, 0, W, H);

    const cx = W / 2, cy = H / 2;
    const scale = Math.min(W, H) * 0.44;
    const toX = (px) => cx + px * scale;
    const toY = (py) => cy - py * scale;

    // Hexagon fill + crisp border
    ctx.beginPath();
    HEX_VERTS.forEach(([vx, vy], idx) => {
      if (idx === 0) ctx.moveTo(toX(vx), toY(vy));
      else ctx.lineTo(toX(vx), toY(vy));
    });
    ctx.closePath();
    ctx.fillStyle = "#0e172a";
    ctx.fill();
    ctx.strokeStyle = "rgba(148, 163, 184, 0.55)";
    ctx.lineWidth = 2.2;
    ctx.stroke();

    // Compute subtle inflated stress if stressArr not provided and mode==='stress'
    let st = stressArr;
    if (mode === "stress" && !st) {
      st = evaluatePacking(q, n, s * 1.008).sqStress;
    }
    let maxSt = 1e-6;
    if (st) {
      for (let i = 0; i < n; i++) if (st[i] > maxSt) maxSt = st[i];
    }

    const half = 0.5 * s * scale;
    for (let i = 0; i < n; i++) {
      const px = toX(q[i]);
      const py = toY(q[n + i]);
      const th = q[2 * n + i];
      const sv = st ? st[i] : 0;

      ctx.save();
      ctx.translate(px, py);
      ctx.rotate(-th);

      if (mode === "classic") {
        ctx.fillStyle = "rgba(96, 165, 250, 0.82)";
        ctx.strokeStyle = "rgba(15, 23, 42, 0.9)";
      } else if (mode === "stress") {
        const frac = Math.min(1, sv / maxSt);
        if (sv > 1e-5) {
          const [r, g, b] = lerp3([56, 189, 248], [244, 63, 94], Math.pow(frac, 0.55));
          ctx.fillStyle = `rgba(${r},${g},${b},0.88)`;
          ctx.strokeStyle = frac > 0.35 ? "rgba(254, 205, 211, 0.95)" : "rgba(15, 23, 42, 0.9)";
        } else {
          ctx.fillStyle = "rgba(30, 58, 95, 0.72)";
          ctx.strokeStyle = "rgba(148, 163, 184, 0.45)";
        }
      } else {
        ctx.fillStyle = orientColor(th);
        ctx.strokeStyle = "rgba(8, 13, 26, 0.85)";
      }

      ctx.lineWidth = 1.4;
      ctx.fillRect(-half, -half, 2 * half, 2 * half);
      ctx.strokeRect(-half, -half, 2 * half, 2 * half);

      // Even in orientation mode, subtly outline severe collisions during live slice morphing!
      if (mode !== "stress" && stressArr && sv > 0.002) {
        ctx.strokeStyle = "rgba(244, 63, 94, 0.95)";
        ctx.lineWidth = 2.2;
        ctx.strokeRect(-half, -half, 2 * half, 2 * half);
      }
      ctx.restore();
    }
  }

  // Render an offscreen 2D scalar grid into an HTMLCanvasElement + crisp marching-squares isolines
  function buildFieldCanvas(grid, W, H, vMin, vMax, stops, levels) {
    const rows = grid.length;
    const cols = grid[0].length;
    const small = document.createElement("canvas");
    small.width = cols;
    small.height = rows;
    const sctx = small.getContext("2d");
    const img = sctx.createImageData(cols, rows);
    for (let r = 0; r < rows; r++) {
      // Invert y so row 0 is at bottom
      const gr = rows - 1 - r;
      for (let c = 0; c < cols; c++) {
        const val = grid[gr][c];
        const t = (val - vMin) / (vMax - vMin + 1e-12);
        const [R, G, B] = sampleRamp(stops, t);
        const p = (r * cols + c) * 4;
        img.data[p] = R;
        img.data[p + 1] = G;
        img.data[p + 2] = B;
        img.data[p + 3] = 255;
      }
    }
    sctx.putImageData(img, 0, 0);

    const out = document.createElement("canvas");
    out.width = W;
    out.height = H;
    const ctx = out.getContext("2d");
    ctx.imageSmoothingEnabled = true;
    ctx.drawImage(small, 0, 0, W, H);

    // Draw clean contour isolines via cell edge crossings
    ctx.strokeStyle = "rgba(226, 232, 240, 0.14)";
    ctx.lineWidth = 1;
    const dx = W / (cols - 1);
    const dy = H / (rows - 1);
    for (const lv of levels) {
      ctx.beginPath();
      for (let r = 0; r < rows - 1; r++) {
        const y0 = H - r * dy;
        const y1 = H - (r + 1) * dy;
        for (let c = 0; c < cols - 1; c++) {
          const x0 = c * dx;
          const x1 = (c + 1) * dx;
          const v00 = grid[r][c] - lv;
          const v10 = grid[r][c + 1] - lv;
          const v11 = grid[r + 1][c + 1] - lv;
          const v01 = grid[r + 1][c] - lv;
          const pts = [];
          if ((v00 < 0) !== (v10 < 0)) pts.push([x0 + (dx * (-v00)) / (v10 - v00), y0]);
          if ((v10 < 0) !== (v11 < 0)) pts.push([x1, y0 - (dy * (-v10)) / (v11 - v10)]);
          if ((v01 < 0) !== (v11 < 0)) pts.push([x0 + (dx * (-v01)) / (v11 - v01), y1]);
          if ((v00 < 0) !== (v01 < 0)) pts.push([x0, y0 - (dy * (-v00)) / (v01 - v00)]);
          if (pts.length >= 2) {
            ctx.moveTo(pts[0][0], pts[0][1]);
            ctx.lineTo(pts[1][0], pts[1][1]);
          }
        }
      }
      ctx.stroke();
    }
    return out;
  }

  function drawProgressionChart(canvas, bestInvs, sota) {
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    ctx.fillStyle = "#080d1a";
    ctx.fillRect(0, 0, W, H);

    const bars = [
      { label: "Cold Mirror", val: 4.545383, color: "#f97316", tag: "Cold Island" },
      { label: "Cold 2-Dom", val: 4.543403, color: "#06b6d4", tag: "Cold Island" },
      { label: "Cold Neighb", val: 4.542244, color: "#84cc16", tag: "Cold Island" },
      { label: "Cold C3", val: 4.541588, color: "#a855f7", tag: "Cold Island" },
      { label: "Cold Wall", val: 4.541038, color: "#ec4899", tag: "Cold Island" },
      { label: "Cold Rand", val: 4.540200, color: "#f59e0b", tag: "Cold Island" },
      { label: "Baseline", val: 4.532096, color: "#64748b", tag: "4-min Gym" },
      { label: "LNS 36g", val: 4.531564, color: "#38bdf8", tag: "Stage 1" },
      { label: "7-Island", val: 4.531442, color: "#0ea5e9", tag: "Stage 2" },
      { label: "Fixed-s PT", val: bestInvs, color: "#10b981", tag: "Stage 3" },
    ];

    const padL = 70, padR = 30, padT = 30, padB = 54;
    const plotW = W - padL - padR;
    const plotH = H - padT - padB;
    const yMin = Math.min(sota - 0.0012, bestInvs - 0.0008);
    const yMax = 4.5475;
    const toY = (v) => padT + plotH - ((v - yMin) / (yMax - yMin)) * plotH;

    // Subtle horizontal grid
    ctx.strokeStyle = "rgba(148,163,184,0.12)";
    ctx.lineWidth = 1;
    ctx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillStyle = "#94a3b8";
    ctx.textAlign = "right";
    for (let v = 4.530; v <= 4.546; v += 0.004) {
      const y = toY(v);
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(W - padR, y);
      ctx.stroke();
      ctx.fillText(v.toFixed(3), padL - 10, y + 4);
    }

    // Cold-inflation glass ceiling shaded band (4.540 - 4.5455)
    const yCeilTop = toY(4.5456);
    const yCeilBot = toY(4.5400);
    ctx.fillStyle = "rgba(245, 158, 11, 0.07)";
    ctx.fillRect(padL, yCeilTop, plotW * 0.62, yCeilBot - yCeilTop);
    ctx.fillStyle = "rgba(251, 191, 36, 0.72)";
    ctx.textAlign = "left";
    ctx.font = "11px system-ui, sans-serif";
    ctx.fillText("Fast-inflation glass ceiling (~4.540–4.545)", padL + 8, yCeilTop + 14);

    // SOTA dashed gold line
    const ySota = toY(sota);
    ctx.save();
    ctx.setLineDash([6, 5]);
    ctx.strokeStyle = "#f59e0b";
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(padL, ySota);
    ctx.lineTo(W - padR, ySota);
    ctx.stroke();
    ctx.restore();
    ctx.fillStyle = "#fbbf24";
    ctx.textAlign = "right";
    ctx.font = "600 12px ui-monospace, SFMono-Regular, Menlo, monospace";
    ctx.fillText(`Friedman SOTA = ${sota.toFixed(5)}`, W - padR - 4, ySota - 7);

    // Draw bars/lollipops showing gap above SOTA
    const step = plotW / bars.length;
    bars.forEach((b, i) => {
      const cx = padL + (i + 0.5) * step;
      const y = toY(b.val);
      const bw = Math.min(48, step * 0.52);

      // Bar from SOTA line to bar value
      const top = Math.min(y, ySota);
      const h = Math.max(3, Math.abs(ySota - y));
      ctx.fillStyle = b.color + "cc";
      ctx.fillRect(cx - bw / 2, top, bw, h);
      ctx.strokeStyle = b.color;
      ctx.lineWidth = 1.5;
      ctx.strokeRect(cx - bw / 2, top, bw, h);

      // Value label
      ctx.fillStyle = "#e2e8f0";
      ctx.textAlign = "center";
      ctx.font = "600 11px ui-monospace, SFMono-Regular, Menlo, monospace";
      ctx.fillText(b.val.toFixed(4), cx, Math.min(y, ySota) - 7);

      // X axis label
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "600 11px system-ui, sans-serif";
      ctx.fillText(b.label, cx, H - 28);
      ctx.fillStyle = "#64748b";
      ctx.font = "10px system-ui, sans-serif";
      ctx.fillText(b.tag, cx, H - 13);
    });
  }

  async function init() {
    if (typeof window.renderMathInElement === "function") {
      window.renderMathInElement(document.body, {
        delimiters: [
          { left: "$$", right: "$$", display: true },
          { left: "$", right: "$", display: false },
        ],
        throwOnError: false,
      });
    }

    const res = await fetch("data/n45_landscape.json");
    const data = await res.json();
    const n = data.n;
    const sota = data.sota;
    const islandColor = Object.fromEntries(data.islands.map((x) => [x.key, x.color]));
    const islandLabel = Object.fromEntries(data.islands.map((x) => [x.key, x.label]));

    // Populate Hero KPIs
    const gapPct = ((data.best_invs - sota) / sota) * 100;
    const gapAbs = data.best_invs - sota;
    document.getElementById("n45BestInvs").textContent = data.best_invs.toFixed(6);
    document.getElementById("n45BestRatio").textContent = `${(data.best_ratio * 100).toFixed(2)}% density (vs 84.43%)`;
    const gapEl = document.getElementById("n45Gap");
    if (gapAbs < 0) {
      gapEl.textContent = `NEW SOTA (${gapPct.toFixed(3)}%)`;
      gapEl.className = "kpi-value accent-emerald";
      document.getElementById("n45GapAbs").textContent = `Beats Friedman by ${Math.abs(gapAbs).toFixed(5)}!`;
    } else {
      gapEl.textContent = `+${gapPct.toFixed(3)}%`;
      document.getElementById("n45GapAbs").textContent = `only ${gapAbs.toFixed(5)} from world record`;
    }
    document.getElementById("n45BasinCount").textContent = String(data.basins.length);

    // Draw progression chart
    drawProgressionChart(document.getElementById("progressCanvas"), data.best_invs, sota);

    // State
    let currentView = "map"; // "map" | "slice"
    let packMode = "orient"; // "orient" | "stress" | "classic"
    let selectedBasin = data.basins[0];
    let hiddenIslands = new Set();
    let animId = null;

    // Slice cursor state (in u,v plane coordinates)
    const anchors = data.slice.anchors;
    let sliceU = anchors[0].u;
    let sliceV = anchors[0].v;

    const lCanvas = document.getElementById("landscapeCanvas");
    const bCanvas = document.getElementById("basinCanvas");
    const lctx = lCanvas.getContext("2d");

    // Pre-render offscreen topographic map & exact 135-D slice heatmaps
    const topoMin = Math.min(data.best_invs, 4.530);
    const topoMax = 4.562;
    const topoLevels = [];
    for (let v = 4.532; v <= 4.560; v += 0.0025) topoLevels.push(v);
    const topoBg = buildFieldCanvas(data.topo.z, lCanvas.width, lCanvas.height, topoMin, topoMax, TOPO_STOPS, topoLevels);

    const sliceMin = -5.9;
    const sliceMax = -0.65;
    const sliceLevels = [-5.2, -4.4, -3.6, -2.8, -2.1, -1.6, -1.2, -0.9];
    const sliceBg = buildFieldCanvas(data.slice.logE, lCanvas.width, lCanvas.height, sliceMin, sliceMax, SLICE_STOPS, sliceLevels);

    // Build island legend pills
    const pillsEl = document.getElementById("islandPills");
    data.islands.forEach((isl) => {
      const cnt = data.basins.filter((b) => b.island === isl.key).length;
      if (cnt === 0) return;
      const btn = document.createElement("button");
      btn.className = "island-pill active";
      btn.dataset.island = isl.key;
      btn.innerHTML = `<span class="pill-dot" style="background:${isl.color}"></span>${isl.label} <span class="pill-cnt">${cnt}</span>`;
      btn.addEventListener("click", () => {
        if (hiddenIslands.has(isl.key)) {
          hiddenIslands.delete(isl.key);
          btn.classList.add("active");
        } else {
          hiddenIslands.add(isl.key);
          btn.classList.remove("active");
        }
        renderLandscape();
      });
      pillsEl.appendChild(btn);
    });

    function mapToPx(u, v) {
      const xs = data.topo.xs, ys = data.topo.ys;
      const xMin = xs[0], xMax = xs[xs.length - 1];
      const yMin = ys[0], yMax = ys[ys.length - 1];
      return [
        ((u - xMin) / (xMax - xMin)) * lCanvas.width,
        (1 - (v - yMin) / (yMax - yMin)) * lCanvas.height,
      ];
    }

    function sliceToPx(u, v) {
      const us = data.slice.us, vs = data.slice.vs;
      const uMin = us[0], uMax = us[us.length - 1];
      const vMin = vs[0], vMax = vs[vs.length - 1];
      return [
        ((u - uMin) / (uMax - uMin)) * lCanvas.width,
        (1 - (v - vMin) / (vMax - vMin)) * lCanvas.height,
      ];
    }

    function pxToSlice(px, py) {
      const us = data.slice.us, vs = data.slice.vs;
      const uMin = us[0], uMax = us[us.length - 1];
      const vMin = vs[0], vMax = vs[vs.length - 1];
      return [
        uMin + (px / lCanvas.width) * (uMax - uMin),
        vMin + (1 - py / lCanvas.height) * (vMax - vMin),
      ];
    }

    function updateInspectorFromBasin(b) {
      selectedBasin = b;
      const q = b.z.slice(0, 3 * n);
      drawPacking(bCanvas, q, n, b.s, packMode, null);
      document.getElementById("rightCanvasTitle").textContent = `Basin #${b.id} · ${b.label}`;
      document.getElementById("inspIsland").textContent = islandLabel[b.island] || b.label;
      document.getElementById("inspInvs").textContent = b.invs.toFixed(6);
      document.getElementById("inspRatio").textContent = `${(b.ratio * 100).toFixed(2)}%`;
      document.getElementById("inspExtraLabel").textContent = "vs. Friedman SOTA";
      const gp = ((b.invs - sota) / sota) * 100;
      document.getElementById("inspExtra").textContent = `${gp >= 0 ? "+" : ""}${gp.toFixed(3)}%`;
    }

    function updateInspectorFromSlice(u, v) {
      sliceU = u;
      sliceV = v;
      const pA = anchors[0];
      const Tinv = data.slice.T_inv;
      const du = u - pA.u, dv = v - pA.v;
      const alpha = Tinv[0][0] * du + Tinv[0][1] * dv;
      const beta = Tinv[1][0] * du + Tinv[1][1] * dv;
      const wA = 1 - alpha - beta;

      const qA = anchors[0].q, qB = anchors[1].q, qC = anchors[2].q;
      const q = new Float64Array(3 * n);
      for (let i = 0; i < 3 * n; i++) {
        q[i] = wA * qA[i] + alpha * qB[i] + beta * qC[i];
      }
      const ev = evaluatePacking(q, n, data.slice.s_eval);
      drawPacking(bCanvas, q, n, data.slice.s_eval, packMode, ev.sqStress);

      document.getElementById("rightCanvasTitle").textContent = `Live 135-D Morph (α=${alpha.toFixed(2)}, β=${beta.toFixed(2)})`;
      document.getElementById("inspIsland").textContent = `A:${(wA * 100).toFixed(0)}% · B:${(alpha * 100).toFixed(0)}% · C:${(beta * 100).toFixed(0)}%`;
      document.getElementById("inspInvs").textContent = `${sota.toFixed(5)} (locked)`;
      document.getElementById("inspRatio").textContent = `E = ${ev.totE.toExponential(2)}`;
      document.getElementById("inspExtraLabel").textContent = "Max SAT Violation";
      document.getElementById("inspExtra").textContent = ev.maxV < 1e-4 ? `${ev.maxV.toExponential(1)} (tight!)` : ev.maxV.toFixed(4);
    }

    function renderLandscape() {
      const W = lCanvas.width, H = lCanvas.height;
      lctx.clearRect(0, 0, W, H);

      if (currentView === "map") {
        lctx.drawImage(topoBg, 0, 0);

        // Draw subtle island centroid labels
        const byIsl = {};
        data.basins.forEach((b) => {
          if (hiddenIslands.has(b.island)) return;
          (byIsl[b.island] ||= []).push(b);
        });

        // Draw points
        data.basins.forEach((b) => {
          if (hiddenIslands.has(b.island)) return;
          const [px, py] = mapToPx(b.u, b.v);
          const col = islandColor[b.island] || "#38bdf8";
          const isBest = b.id === 0;
          const isSel = selectedBasin && b.id === selectedBasin.id;
          const r = isBest ? 8.5 : Math.max(4.2, 7.2 - (b.invs - 4.530) * 140);

          if (isBest) {
            lctx.beginPath();
            lctx.arc(px, py, 16, 0, Math.PI * 2);
            lctx.fillStyle = "rgba(16, 185, 129, 0.22)";
            lctx.fill();
            lctx.strokeStyle = "rgba(16, 185, 129, 0.9)";
            lctx.lineWidth = 2;
            lctx.stroke();
          }

          lctx.beginPath();
          lctx.arc(px, py, r, 0, Math.PI * 2);
          lctx.fillStyle = col;
          lctx.fill();
          lctx.strokeStyle = isSel ? "#ffffff" : "rgba(8, 13, 26, 0.85)";
          lctx.lineWidth = isSel ? 2.6 : 1.3;
          lctx.stroke();

          if (isSel) {
            lctx.beginPath();
            lctx.arc(px, py, r + 5, 0, Math.PI * 2);
            lctx.strokeStyle = "rgba(255, 255, 255, 0.85)";
            lctx.lineWidth = 1.5;
            lctx.stroke();
          }
        });

        // Draw crisp centroid badges for visible islands
        lctx.font = "600 11px system-ui, sans-serif";
        lctx.textAlign = "center";
        Object.entries(byIsl).forEach(([key, arr]) => {
          const mu = arr.reduce((a, b) => a + b.u, 0) / arr.length;
          const mv = arr.reduce((a, b) => a + b.v, 0) / arr.length;
          const [px, py] = mapToPx(mu, mv);
          const txt = key === "fixed_s_pt" ? "Fixed-s PT Trench" : (islandLabel[key] || key).replace(/^Cold /, "");
          const tw = lctx.measureText(txt).width + 12;
          const by = Math.max(18, Math.min(H - 18, py - 18));
          lctx.fillStyle = "rgba(8, 13, 26, 0.78)";
          lctx.strokeStyle = islandColor[key] + "aa";
          lctx.lineWidth = 1;
          lctx.beginPath();
          lctx.roundRect(px - tw / 2, by - 10, tw, 19, 5);
          lctx.fill();
          lctx.stroke();
          lctx.fillStyle = "#f1f5f9";
          lctx.fillText(txt, px, by + 3);
        });

        // Axis caption
        lctx.fillStyle = "rgba(148, 163, 184, 0.7)";
        lctx.font = "11px ui-monospace, SFMono-Regular, Menlo, monospace";
        lctx.textAlign = "left";
        lctx.fillText(`MDS 2D variance explained: ${(data.mds_var_explained * 100).toFixed(1)}% · exact D₆ Hungarian distance`, 12, H - 10);
      } else {
        // Exact 135-D Energy Slice view
        lctx.drawImage(sliceBg, 0, 0);

        // Connect anchors A, B, C with dashed barrier lines
        const pts = anchors.map((a) => sliceToPx(a.u, a.v));
        lctx.save();
        lctx.setLineDash([5, 5]);
        lctx.strokeStyle = "rgba(226, 232, 240, 0.45)";
        lctx.lineWidth = 1.4;
        lctx.beginPath();
        lctx.moveTo(pts[0][0], pts[0][1]);
        lctx.lineTo(pts[1][0], pts[1][1]);
        lctx.lineTo(pts[2][0], pts[2][1]);
        lctx.closePath();
        lctx.stroke();
        lctx.restore();

        // Draw anchor markers
        anchors.forEach((a, idx) => {
          const [px, py] = pts[idx];
          const col = islandColor[a.island] || "#10b981";
          lctx.beginPath();
          lctx.arc(px, py, 9, 0, Math.PI * 2);
          lctx.fillStyle = col;
          lctx.fill();
          lctx.strokeStyle = "#ffffff";
          lctx.lineWidth = 2.2;
          lctx.stroke();

          const lbl = `${a.name} (${a.invs.toFixed(4)})`;
          lctx.font = "600 11.5px system-ui, sans-serif";
          const tw = lctx.measureText(lbl).width + 14;
          const bx = Math.max(tw / 2 + 8, Math.min(W - tw / 2 - 8, px));
          const by = idx === 2 ? py - 22 : py + 24;
          lctx.fillStyle = "rgba(8, 13, 26, 0.85)";
          lctx.strokeStyle = col;
          lctx.lineWidth = 1.2;
          lctx.beginPath();
          lctx.roundRect(bx - tw / 2, by - 10, tw, 20, 6);
          lctx.fill();
          lctx.stroke();
          lctx.fillStyle = "#f8fafc";
          lctx.textAlign = "center";
          lctx.fillText(lbl, bx, by + 4);
        });

        // Draw live cursor orb
        const [cx, cy] = sliceToPx(sliceU, sliceV);
        lctx.beginPath();
        lctx.arc(cx, cy, 11, 0, Math.PI * 2);
        lctx.fillStyle = "rgba(255, 255, 255, 0.22)";
        lctx.fill();
        lctx.strokeStyle = "#ffffff";
        lctx.lineWidth = 2.2;
        lctx.stroke();
        lctx.beginPath();
        lctx.arc(cx, cy, 3.5, 0, Math.PI * 2);
        lctx.fillStyle = "#ffffff";
        lctx.fill();
      }
    }

    function setView(view) {
      if (animId) {
        cancelAnimationFrame(animId);
        animId = null;
      }
      currentView = view;
      document.getElementById("tabMap").classList.toggle("active", view === "map");
      document.getElementById("tabSlice").classList.toggle("active", view === "slice");
      document.getElementById("mapActions").classList.toggle("hidden", view !== "map");
      document.getElementById("sliceActions").classList.toggle("hidden", view !== "slice");
      pillsEl.classList.toggle("hidden", view !== "map");

      const cbGrad = document.getElementById("colorbarGrad");
      if (view === "map") {
        document.getElementById("leftCanvasTitle").textContent = "Multi-Island Topographic Map (D₆ Optimal Transport MDS)";
        document.getElementById("leftCanvasHint").textContent = "Hover or click any basin to inspect";
        document.getElementById("cbMin").textContent = `${topoMin.toFixed(3)} (Deep Trench)`;
        document.getElementById("cbMax").textContent = `${topoMax.toFixed(3)}+ (Energy Ridge)`;
        cbGrad.className = "colorbar-grad colorbar-topo";
        updateInspectorFromBasin(selectedBasin);
      } else {
        document.getElementById("leftCanvasTitle").textContent = "Exact 135-D Overlap Energy Slice at SOTA s = 1/4.52942";
        document.getElementById("leftCanvasHint").textContent = "Drag anywhere to morph all 45 squares across the energy barrier";
        document.getElementById("cbMin").textContent = "E ≈ 10⁻⁶ (Feasible Basin)";
        document.getElementById("cbMax").textContent = "E ≈ 0.2 (Overlap Mountain)";
        cbGrad.className = "colorbar-grad colorbar-slice";
        updateInspectorFromSlice(sliceU, sliceV);
      }
      renderLandscape();
    }

    // Pointer interaction on landscapeCanvas
    let isDragging = false;
    function handlePointer(e, isClick) {
      const rect = lCanvas.getBoundingClientRect();
      const px = ((e.clientX - rect.left) / rect.width) * lCanvas.width;
      const py = ((e.clientY - rect.top) / rect.height) * lCanvas.height;

      if (currentView === "map") {
        let best = null, bestD2 = 28 * 28;
        for (const b of data.basins) {
          if (hiddenIslands.has(b.island)) continue;
          const [bx, by] = mapToPx(b.u, b.v);
          const d2 = (bx - px) ** 2 + (by - py) ** 2;
          if (d2 < bestD2) {
            bestD2 = d2;
            best = b;
          }
        }
        if (best && (isClick || best.id !== selectedBasin.id)) {
          updateInspectorFromBasin(best);
          renderLandscape();
        }
      } else {
        if (isDragging || isClick) {
          const [u, v] = pxToSlice(px, py);
          updateInspectorFromSlice(u, v);
          renderLandscape();
        }
      }
    }

    lCanvas.addEventListener("pointerdown", (e) => {
      if (animId) { cancelAnimationFrame(animId); animId = null; }
      isDragging = true;
      lCanvas.setPointerCapture(e.pointerId);
      handlePointer(e, true);
    });
    lCanvas.addEventListener("pointermove", (e) => {
      if (currentView === "map" || isDragging) handlePointer(e, false);
    });
    lCanvas.addEventListener("pointerup", () => { isDragging = false; });

    // Tabs & Packing Color Mode buttons
    document.getElementById("tabMap").addEventListener("click", () => setView("map"));
    document.getElementById("tabSlice").addEventListener("click", () => setView("slice"));
    document.querySelectorAll("[data-pmode]").forEach((btn) => {
      btn.addEventListener("click", () => {
        packMode = btn.dataset.pmode;
        document.querySelectorAll("[data-pmode]").forEach((b) => b.classList.toggle("active", b === btn));
        if (currentView === "map") updateInspectorFromBasin(selectedBasin);
        else updateInspectorFromSlice(sliceU, sliceV);
      });
    });

    // Map quick action buttons
    document.getElementById("btnSelectBest").addEventListener("click", () => {
      updateInspectorFromBasin(data.basins[0]);
      renderLandscape();
    });
    document.getElementById("btnSelectC3").addEventListener("click", () => {
      const c3 = data.basins.filter((b) => b.island === "cold_c3_vortex").sort((a, b) => a.invs - b.invs)[0];
      if (c3) { updateInspectorFromBasin(c3); renderLandscape(); }
    });
    document.getElementById("btnTourIslands").addEventListener("click", () => {
      if (animId) { cancelAnimationFrame(animId); animId = null; }
      const stops = data.islands
        .map((isl) => data.basins.filter((b) => b.island === isl.key).sort((a, b) => a.invs - b.invs)[0])
        .filter(Boolean);
      let idx = 0;
      let last = 0;
      function step(ts) {
        if (ts - last > 1400) {
          updateInspectorFromBasin(stops[idx]);
          renderLandscape();
          idx++;
          last = ts;
        }
        if (idx < stops.length) animId = requestAnimationFrame(step);
        else animId = null;
      }
      animId = requestAnimationFrame(step);
    });

    // Slice barrier walk animations
    function animateWalk(a0, a1) {
      if (animId) { cancelAnimationFrame(animId); animId = null; }
      const t0 = performance.now();
      const dur = 4200;
      function frame(now) {
        const raw = Math.min(1, (now - t0) / dur);
        // Smooth ease-in-out
        const t = raw < 0.5 ? 2 * raw * raw : 1 - Math.pow(-2 * raw + 2, 2) / 2;
        const u = a0.u + (a1.u - a0.u) * t;
        const v = a0.v + (a1.v - a0.v) * t;
        updateInspectorFromSlice(u, v);
        renderLandscape();
        if (raw < 1) animId = requestAnimationFrame(frame);
        else animId = null;
      }
      animId = requestAnimationFrame(frame);
    }

    document.getElementById("btnWalkAB").addEventListener("click", () => animateWalk(anchors[0], anchors[1]));
    document.getElementById("btnWalkAC").addEventListener("click", () => animateWalk(anchors[0], anchors[2]));
    document.getElementById("btnJumpA").addEventListener("click", () => {
      if (animId) { cancelAnimationFrame(animId); animId = null; }
      updateInspectorFromSlice(anchors[0].u, anchors[0].v);
      renderLandscape();
    });

    setView("map");
  }

  document.addEventListener("DOMContentLoaded", () => {
    init().catch((err) => console.error("n45 init failed:", err));
  });
})();
