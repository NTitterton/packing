(() => {
  "use strict";

  const CORNERS = [
    [-1, -1, -1], [-1, -1,  1], [-1,  1, -1], [-1,  1,  1],
    [ 1, -1, -1], [ 1, -1,  1], [ 1,  1, -1], [ 1,  1,  1],
  ];
  // 6 faces with outward-facing CCW vertex indices
  const FACES = [
    [0, 2, 3, 1], // -x
    [4, 5, 7, 6], // +x
    [0, 1, 5, 4], // -y
    [2, 6, 7, 3], // +y
    [0, 4, 6, 2], // -z
    [1, 3, 7, 5], // +z
  ];

  let PACKINGS = [];
  let byN = new Map();
  let curN = 1;

  // Camera state
  let yaw = 0.62;
  let pitch = 0.42;
  let zoom = 1.0;
  let autoSpin = true;
  let showSphere = true;
  let colorByOrient = true;
  let explode = 0.0;
  let opacity = 0.92;
  let dragging = false;
  let lastX = 0, lastY = 0;

  const canvas = document.getElementById("cubeCanvas");
  const ctx = canvas.getContext("2d");
  const chartCanvas = document.getElementById("cDensityChart");
  const chartCtx = chartCanvas.getContext("2d");

  function quatToMat(w, x, y, z) {
    const inv = 1 / Math.hypot(w, x, y, z || 0, 1e-12);
    w *= inv; x *= inv; y *= inv; z *= inv;
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ];
  }

  // Color a cube smoothly by its SO(3) orientation (mod octahedral symmetry) or index
  function cubeHue(R, idx, n) {
    if (!colorByOrient) return (205 + (idx * 37) % 140) % 360;
    // Octahedral-invariant fingerprint: sorted max |axis projections| onto world axes
    const vals = [
      Math.max(Math.abs(R[0][0]), Math.abs(R[0][1]), Math.abs(R[0][2])),
      Math.max(Math.abs(R[1][0]), Math.abs(R[1][1]), Math.abs(R[1][2])),
      Math.max(Math.abs(R[2][0]), Math.abs(R[2][1]), Math.abs(R[2][2])),
    ];
    // Axis-aligned cubes -> cool cyan/blue (~202); tilted -> teal/emerald/amber/violet
    const align = (vals[0] + vals[1] + vals[2] - 1.732) / (3 - 1.732);
    const tilt = Math.max(0, Math.min(1, 1 - align));
    // Also distinguish rotation angle in XY plane
    const az = Math.atan2(R[1][0], R[0][0]);
    const h = (205 + tilt * 155 + Math.abs(Math.sin(2 * az)) * 35) % 360;
    return h;
  }

  function rotCamera(p) {
    const cy = Math.cos(yaw), sy = Math.sin(yaw);
    const cp = Math.cos(pitch), sp = Math.sin(pitch);
    const x1 = cy * p[0] + sy * p[2];
    const z1 = -sy * p[0] + cy * p[2];
    const y2 = cp * p[1] - sp * z1;
    const z2 = sp * p[1] + cp * z1;
    return [x1, y2, z2];
  }

  function project(p, W, H, scale) {
    const camDist = 3.6 / zoom;
    const persp = camDist / (camDist - p[2]);
    return [W * 0.5 + p[0] * scale * persp, H * 0.5 - p[1] * scale * persp, p[2], persp];
  }

  function drawSphereWireframe(W, H, scale, backHalf) {
    ctx.save();
    const rings = [-0.6, -0.3, 0, 0.3, 0.6];
    const segs = 64;
    ctx.lineWidth = 1;

    // Latitude rings
    for (const lat of rings) {
      const r = Math.sqrt(Math.max(0, 1 - lat * lat));
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        const p = rotCamera([r * Math.cos(a), lat, r * Math.sin(a)]);
        const ok = backHalf ? p[2] < 0.02 : p[2] >= -0.02;
        const pr = project(p, W, H, scale);
        if (ok) {
          if (!started) { ctx.moveTo(pr[0], pr[1]); started = true; }
          else ctx.lineTo(pr[0], pr[1]);
        } else {
          started = false;
        }
      }
      ctx.strokeStyle = backHalf ? "rgba(148,163,184,0.12)" : "rgba(148,163,184,0.22)";
      ctx.stroke();
    }

    // Longitude meridians
    for (let m = 0; m < 6; m++) {
      const phi = (m / 6) * Math.PI;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      ctx.beginPath();
      let started = false;
      for (let i = 0; i <= segs; i++) {
        const a = (i / segs) * Math.PI * 2;
        const p = rotCamera([Math.cos(a) * cp, Math.sin(a), Math.cos(a) * sp]);
        const ok = backHalf ? p[2] < 0.02 : p[2] >= -0.02;
        const pr = project(p, W, H, scale);
        if (ok) {
          if (!started) { ctx.moveTo(pr[0], pr[1]); started = true; }
          else ctx.lineTo(pr[0], pr[1]);
        } else {
          started = false;
        }
      }
      ctx.strokeStyle = backHalf ? "rgba(148,163,184,0.10)" : "rgba(148,163,184,0.18)";
      ctx.stroke();
    }

    // Outer glass silhouette rim
    if (!backHalf) {
      const camDist = 3.6 / zoom;
      const rimR = scale * (camDist / Math.sqrt(Math.max(0.5, camDist * camDist - 1.0)));
      const grad = ctx.createRadialGradient(
        W * 0.5 - rimR * 0.32, H * 0.5 - rimR * 0.34, rimR * 0.08,
        W * 0.5, H * 0.5, rimR
      );
      grad.addColorStop(0, "rgba(255,255,255,0.06)");
      grad.addColorStop(0.84, "rgba(56,189,248,0.03)");
      grad.addColorStop(1, "rgba(56,189,248,0.16)");
      ctx.beginPath();
      ctx.arc(W * 0.5, H * 0.5, rimR, 0, Math.PI * 2);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.lineWidth = 1.6;
      ctx.strokeStyle = "rgba(148, 210, 255, 0.45)";
      ctx.stroke();
    }
    ctx.restore();
  }

  function render() {
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const scale = Math.min(W, H) * 0.39;

    const p = byN.get(curN);
    if (!p) return;

    if (showSphere) drawSphereWireframe(W, H, scale, true);

    const n = p.n;
    const z = p.z;
    const s = p.s;
    const half = 0.5 * s;

    // Key & rim light directions in camera space
    const L1 = [0.48, 0.72, 0.50];
    const L2 = [-0.65, -0.35, 0.67];
    const polys = [];

    for (let i = 0; i < n; i++) {
      const cx = z[3 * i] * (1 + explode * 0.75);
      const cy = z[3 * i + 1] * (1 + explode * 0.75);
      const cz = z[3 * i + 2] * (1 + explode * 0.75);
      const R = quatToMat(z[3 * n + 4 * i], z[3 * n + 4 * i + 1], z[3 * n + 4 * i + 2], z[3 * n + 4 * i + 3]);
      const hue = cubeHue(R, i, n);

      // Transform 8 corners to camera space
      const vertsCam = new Array(8);
      const vertsProj = new Array(8);
      for (let k = 0; k < 8; k++) {
        const sx = CORNERS[k][0] * half;
        const sy = CORNERS[k][1] * half;
        const sz = CORNERS[k][2] * half;
        const wx = cx + R[0][0] * sx + R[0][1] * sy + R[0][2] * sz;
        const wy = cy + R[1][0] * sx + R[1][1] * sy + R[1][2] * sz;
        const wz = cz + R[2][0] * sx + R[2][1] * sy + R[2][2] * sz;
        const vc = rotCamera([wx, wy, wz]);
        vertsCam[k] = vc;
        vertsProj[k] = project(vc, W, H, scale);
      }

      for (let f = 0; f < 6; f++) {
        const idx = FACES[f];
        const a = vertsCam[idx[0]], b = vertsCam[idx[1]], c = vertsCam[idx[2]], d = vertsCam[idx[3]];
        // Face normal in camera space
        const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]];
        const e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
        let nx = e1[1] * e2[2] - e1[2] * e2[1];
        let ny = e1[2] * e2[0] - e1[0] * e2[2];
        let nz = e1[0] * e2[1] - e1[1] * e2[0];
        const nl = Math.hypot(nx, ny, nz) || 1;
        nx /= nl; ny /= nl; nz /= nl;

        // Backface cull when nearly opaque
        const fc = [(a[0] + b[0] + c[0] + d[0]) * 0.25, (a[1] + b[1] + c[1] + d[1]) * 0.25, (a[2] + b[2] + c[2] + d[2]) * 0.25];
        const camDist = 3.6 / zoom;
        const vx = -fc[0], vy = -fc[1], vz = camDist - fc[2];
        if (opacity >= 0.85 && nx * vx + ny * vy + nz * vz < 0) continue;

        const diff1 = Math.max(0, nx * L1[0] + ny * L1[1] + nz * L1[2]);
        const diff2 = Math.max(0, nx * L2[0] + ny * L2[1] + nz * L2[2]);
        const light = 0.28 + 0.56 * diff1 + 0.22 * diff2;

        polys.push({
          pts: [vertsProj[idx[0]], vertsProj[idx[1]], vertsProj[idx[2]], vertsProj[idx[3]]],
          depth: fc[2],
          hue,
          light,
        });
      }
    }

    // Painter's sort back-to-front
    polys.sort((p1, p2) => p1.depth - p2.depth);

    for (const poly of polys) {
      const lPct = Math.round(Math.min(78, Math.max(22, poly.light * 64)));
      ctx.beginPath();
      ctx.moveTo(poly.pts[0][0], poly.pts[0][1]);
      ctx.lineTo(poly.pts[1][0], poly.pts[1][1]);
      ctx.lineTo(poly.pts[2][0], poly.pts[2][1]);
      ctx.lineTo(poly.pts[3][0], poly.pts[3][1]);
      ctx.closePath();
      ctx.fillStyle = `hsla(${poly.hue.toFixed(0)}, 68%, ${lPct}%, ${opacity})`;
      ctx.fill();
      ctx.lineWidth = 1.05;
      ctx.strokeStyle = `rgba(11, 17, 32, ${Math.min(0.85, opacity + 0.1)})`;
      ctx.stroke();
    }

    if (showSphere) drawSphereWireframe(W, H, scale, false);
  }

  function tick() {
    if (autoSpin && !dragging) yaw += 0.0055;
    render();
    requestAnimationFrame(tick);
  }

  function drawChart() {
    const W = chartCanvas.width, H = chartCanvas.height;
    const pad = { l: 58, r: 24, t: 24, b: 40 };
    chartCtx.clearRect(0, 0, W, H);
    if (!PACKINGS.length) return;

    const maxN = Math.max(...PACKINGS.map(p => p.n), 5);
    const maxR = Math.min(85, Math.ceil(Math.max(...PACKINGS.map(p => p.ratio * 100)) / 10) * 10 + 5);
    const minR = 20;
    const xOf = n => pad.l + ((n - 1) / Math.max(1, maxN - 1)) * (W - pad.l - pad.r);
    const yOf = r => H - pad.b - ((r - minR) / (maxR - minR)) * (H - pad.t - pad.b);

    // Grid
    chartCtx.strokeStyle = "rgba(148,163,184,0.14)";
    chartCtx.fillStyle = "#94a3b8";
    chartCtx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let pct = 20; pct <= maxR; pct += 10) {
      const y = yOf(pct);
      chartCtx.beginPath();
      chartCtx.moveTo(pad.l, y);
      chartCtx.lineTo(W - pad.r, y);
      chartCtx.stroke();
      chartCtx.fillText(`${pct}%`, 12, y + 4);
    }

    // Curve
    chartCtx.beginPath();
    PACKINGS.forEach((p, idx) => {
      const x = xOf(p.n), y = yOf(p.ratio * 100);
      if (idx === 0) chartCtx.moveTo(x, y);
      else chartCtx.lineTo(x, y);
    });
    chartCtx.strokeStyle = "#38bdf8";
    chartCtx.lineWidth = 2.4;
    chartCtx.stroke();

    // Points
    for (const p of PACKINGS) {
      const x = xOf(p.n), y = yOf(p.ratio * 100);
      const isCur = p.n === curN;
      chartCtx.beginPath();
      chartCtx.arc(x, y, isCur ? 6.5 : 4, 0, Math.PI * 2);
      chartCtx.fillStyle = isCur ? "#f59e0b" : "#34d399";
      chartCtx.fill();
      if (isCur) {
        chartCtx.strokeStyle = "#fff";
        chartCtx.lineWidth = 2;
        chartCtx.stroke();
      }
    }

    // X labels
    const step = maxN <= 12 ? 1 : maxN <= 24 ? 2 : 5;
    for (let n = 1; n <= maxN; n += step) {
      chartCtx.fillStyle = "#94a3b8";
      chartCtx.fillText(String(n), xOf(n) - 4, H - 14);
    }
  }

  function selectN(n) {
    if (!byN.has(n)) return;
    curN = n;
    const p = byN.get(n);
    document.getElementById("cNSelect").value = String(n);
    document.getElementById("cTitle").textContent = `n = ${n} ${n === 1 ? "cube" : "cubes"}`;
    document.getElementById("cMethod").textContent = p.method || "cube3d";
    document.getElementById("cRadius").textContent = p.radius.toFixed(6);
    document.getElementById("cDiameter").textContent = p.diameter.toFixed(6);
    document.getElementById("cVolume").textContent = p.volume.toFixed(4);
    document.getElementById("cRatio").textContent = `${(p.ratio * 100).toFixed(2)}%`;
    document.getElementById("cSide").textContent = p.s.toFixed(8);
    document.getElementById("cViol").textContent = p.violation <= 0 ? "0.00 (strict)" : p.violation.toExponential(1);

    document.querySelectorAll("#cTableBody tr").forEach(tr => {
      tr.classList.toggle("active-row", Number(tr.dataset.n) === n);
    });
    drawChart();
  }

  function populateUI() {
    const sel = document.getElementById("cNSelect");
    sel.innerHTML = "";
    for (const p of PACKINGS) {
      const opt = document.createElement("option");
      opt.value = String(p.n);
      opt.textContent = `${p.n}  (R=${p.radius.toFixed(4)}, ${(p.ratio * 100).toFixed(1)}%)`;
      sel.appendChild(opt);
    }

    // KPIs
    document.getElementById("cKpiCount").textContent = String(PACKINGS.length);
    document.getElementById("cKpiRange").textContent = `n = ${PACKINGS[0].n} to ${PACKINGS[PACKINGS.length - 1].n}`;
    const peak = PACKINGS.reduce((a, b) => (b.ratio > a.ratio ? b : a), PACKINGS[0]);
    document.getElementById("cKpiPeak").textContent = `${(peak.ratio * 100).toFixed(2)}%`;
    document.getElementById("cKpiPeakN").textContent = `at n = ${peak.n} (R = ${peak.radius.toFixed(4)})`;

    // Quick jump pills
    const pills = document.getElementById("cQuickPills");
    pills.innerHTML = "";
    const candidates = [1, 2, 3, 4, 5, 6, 8, 12, 16, 20, 24, 27, 32].filter(k => byN.has(k));
    for (const k of candidates) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-pill";
      btn.textContent = `n=${k}`;
      btn.addEventListener("click", () => selectN(k));
      pills.appendChild(btn);
    }

    // Table
    const tb = document.getElementById("cTableBody");
    tb.innerHTML = "";
    for (const p of PACKINGS) {
      const tr = document.createElement("tr");
      tr.dataset.n = String(p.n);
      tr.style.cursor = "pointer";
      tr.innerHTML = `
        <td><strong>${p.n}</strong></td>
        <td class="mono">${p.radius.toFixed(6)}</td>
        <td class="mono">${p.diameter.toFixed(6)}</td>
        <td class="mono">${p.volume.toFixed(4)}</td>
        <td class="mono accent-emerald">${(p.ratio * 100).toFixed(2)}%</td>
        <td><span class="method-tag">${p.method || "cube3d"}</span></td>
      `;
      tr.addEventListener("click", () => {
        selectN(p.n);
        document.getElementById("viewer").scrollIntoView({ behavior: "smooth" });
      });
      tb.appendChild(tr);
    }

    selectN(byN.has(6) ? 6 : PACKINGS[PACKINGS.length - 1].n);
  }

  // Event bindings
  canvas.addEventListener("pointerdown", e => {
    dragging = true;
    lastX = e.clientX;
    lastY = e.clientY;
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor = "grabbing";
  });
  canvas.addEventListener("pointermove", e => {
    if (!dragging) return;
    yaw += (e.clientX - lastX) * 0.008;
    pitch = Math.max(-1.45, Math.min(1.45, pitch + (e.clientY - lastY) * 0.008));
    lastX = e.clientX;
    lastY = e.clientY;
  });
  canvas.addEventListener("pointerup", () => {
    dragging = false;
    canvas.style.cursor = "grab";
  });
  canvas.addEventListener("wheel", e => {
    e.preventDefault();
    zoom = Math.max(0.55, Math.min(2.4, zoom * (e.deltaY > 0 ? 0.92 : 1.08)));
  }, { passive: false });

  document.getElementById("cNSelect").addEventListener("change", e => selectN(Number(e.target.value)));
  document.getElementById("cPrevN").addEventListener("click", () => {
    const idx = PACKINGS.findIndex(p => p.n === curN);
    if (idx > 0) selectN(PACKINGS[idx - 1].n);
  });
  document.getElementById("cNextN").addEventListener("click", () => {
    const idx = PACKINGS.findIndex(p => p.n === curN);
    if (idx >= 0 && idx < PACKINGS.length - 1) selectN(PACKINGS[idx + 1].n);
  });
  document.getElementById("cAutoSpin").addEventListener("change", e => { autoSpin = e.target.checked; });
  document.getElementById("cShowSphere").addEventListener("change", e => { showSphere = e.target.checked; });
  document.getElementById("cColorOrient").addEventListener("change", e => { colorByOrient = e.target.checked; });
  document.getElementById("cExplode").addEventListener("input", e => { explode = Number(e.target.value); });
  document.getElementById("cOpacity").addEventListener("input", e => { opacity = Number(e.target.value); });
  document.getElementById("cResetView").addEventListener("click", () => {
    yaw = 0.62; pitch = 0.42; zoom = 1.0; explode = 0;
    document.getElementById("cExplode").value = "0";
  });

  chartCanvas.addEventListener("click", e => {
    if (!PACKINGS.length) return;
    const rect = chartCanvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * chartCanvas.width;
    const maxN = Math.max(...PACKINGS.map(p => p.n), 5);
    const padL = 58, padR = 24;
    const frac = (x - padL) / (chartCanvas.width - padL - padR);
    const approxN = Math.round(1 + frac * (maxN - 1));
    let best = PACKINGS[0], bd = Infinity;
    for (const p of PACKINGS) {
      const d = Math.abs(p.n - approxN);
      if (d < bd) { bd = d; best = p; }
    }
    selectN(best.n);
  });

  if (typeof renderMathInElement === "function") {
    renderMathInElement(document.body, {
      delimiters: [
        { left: "$$", right: "$$", display: true },
        { left: "$", right: "$", display: false },
      ],
    });
  }

  fetch("data/cubes.json")
    .then(r => r.json())
    .then(data => {
      PACKINGS = (data.packings || []).sort((a, b) => a.n - b.n);
      byN = new Map(PACKINGS.map(p => [p.n, p]));
      if (PACKINGS.length) populateUI();
      requestAnimationFrame(tick);
    })
    .catch(err => {
      document.getElementById("cKpiRange").textContent = "Failed to load data/cubes.json";
      console.error(err);
    });
})();
