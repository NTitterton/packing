(() => {
  "use strict";

  const KAPPA = 1 / (2 * Math.sin(Math.PI / 5));
  const TWO_PI_5 = (2 * Math.PI) / 5;
  const VERT_OFF = [0, 1, 2, 3, 4].map(k => (2 * Math.PI * k) / 5);

  let PACKINGS = [];
  let byN = new Map();
  let curN = 1;

  let viewRot = 0;
  let colorByAngle = true;
  let showContacts = false;
  let showIdx = false;
  let dragging = false;
  let dragStartAngle = 0;
  let rotAtStart = 0;

  const canvas = document.getElementById("pentCanvas");
  const ctx = canvas.getContext("2d");
  const chartCanvas = document.getElementById("pDensityChart");
  const chartCtx = chartCanvas.getContext("2d");

  function pentHue(theta) {
    const f = (((theta % TWO_PI_5) + TWO_PI_5) % TWO_PI_5) / TWO_PI_5;
    // Map [0, 1) around a vibrant cyan -> indigo -> rose -> amber cycle so 36-deg (f+0.5) pairs contrast cleanly!
    return (195 + f * 360) % 360;
  }

  function render() {
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);
    const p = byN.get(curN);
    if (!p) return;

    const cx = W * 0.5, cy = H * 0.5;
    const Rpx = Math.min(W, H) * 0.44;
    const n = p.n;
    const z = p.z;
    const a = p.a;
    const rp = KAPPA * a;
    const cr = Math.cos(viewRot), sr = Math.sin(viewRot);

    // Subtle enclosing circle glow
    const bgGrad = ctx.createRadialGradient(cx, cy, Rpx * 0.1, cx, cy, Rpx);
    bgGrad.addColorStop(0, "rgba(56, 189, 248, 0.04)");
    bgGrad.addColorStop(1, "rgba(56, 189, 248, 0.10)");
    ctx.beginPath();
    ctx.arc(cx, cy, Rpx, 0, Math.PI * 2);
    ctx.fillStyle = bgGrad;
    ctx.fill();

    const centers = [];
    const rimHits = [];

    for (let i = 0; i < n; i++) {
      const x0 = z[i], y0 = z[n + i], th0 = z[2 * n + i];
      const rx = cr * x0 - sr * y0;
      const ry = sr * x0 + cr * y0;
      const th = th0 + viewRot;
      centers.push([rx, ry]);

      ctx.beginPath();
      for (let k = 0; k < 5; k++) {
        const ang = th + VERT_OFF[k];
        const vx = rx + rp * Math.cos(ang);
        const vy = ry + rp * Math.sin(ang);
        const px = cx + vx * Rpx;
        const py = cy - vy * Rpx;
        if (k === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
        if (showContacts && Math.hypot(vx, vy) > 0.996) {
          rimHits.push([px, py]);
        }
      }
      ctx.closePath();

      if (colorByAngle) {
        const h = pentHue(th0);
        ctx.fillStyle = `hsla(${h.toFixed(0)}, 68%, 54%, 0.86)`;
      } else {
        ctx.fillStyle = "rgba(56, 189, 248, 0.78)";
      }
      ctx.fill();
      ctx.lineWidth = n > 30 ? 1.1 : 1.5;
      ctx.strokeStyle = "#0b1120";
      ctx.stroke();

      if (showIdx) {
        ctx.fillStyle = "#0b1120";
        ctx.font = `700 ${Math.max(9, Math.min(13, Math.round(rp * Rpx * 0.48)))}px ui-monospace, Menlo, monospace`;
        ctx.textAlign = "center";
        ctx.textBaseline = "middle";
        ctx.fillText(String(i + 1), cx + rx * Rpx, cy - ry * Rpx);
      }
    }

    // Optional contact graph overlay
    if (showContacts) {
      const maxTouchD = 2.02 * rp;
      ctx.strokeStyle = "rgba(52, 211, 153, 0.55)";
      ctx.lineWidth = 1.4;
      for (let i = 0; i < n; i++) {
        for (let j = i + 1; j < n; j++) {
          const d = Math.hypot(centers[j][0] - centers[i][0], centers[j][1] - centers[i][1]);
          if (d <= maxTouchD) {
            ctx.beginPath();
            ctx.moveTo(cx + centers[i][0] * Rpx, cy - centers[i][1] * Rpx);
            ctx.lineTo(cx + centers[j][0] * Rpx, cy - centers[j][1] * Rpx);
            ctx.stroke();
          }
        }
      }
      ctx.fillStyle = "#f59e0b";
      for (const [px, py] of rimHits) {
        ctx.beginPath();
        ctx.arc(px, py, 3.6, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    // Crisp outer circle boundary
    ctx.beginPath();
    ctx.arc(cx, cy, Rpx, 0, Math.PI * 2);
    ctx.lineWidth = 2.2;
    ctx.strokeStyle = "rgba(186, 230, 253, 0.85)";
    ctx.stroke();
  }

  function drawChart() {
    const W = chartCanvas.width, H = chartCanvas.height;
    const pad = { l: 58, r: 24, t: 24, b: 40 };
    chartCtx.clearRect(0, 0, W, H);
    if (!PACKINGS.length) return;

    const maxN = Math.max(...PACKINGS.map(p => p.n), 10);
    const minR = 45, maxR = 96;
    const xOf = n => pad.l + ((n - 1) / Math.max(1, maxN - 1)) * (W - pad.l - pad.r);
    const yOf = r => H - pad.b - ((r - minR) / (maxR - minR)) * (H - pad.t - pad.b);

    chartCtx.strokeStyle = "rgba(148,163,184,0.14)";
    chartCtx.fillStyle = "#94a3b8";
    chartCtx.font = "12px ui-monospace, SFMono-Regular, Menlo, monospace";
    for (let pct = 50; pct <= 90; pct += 10) {
      const y = yOf(pct);
      chartCtx.beginPath();
      chartCtx.moveTo(pad.l, y);
      chartCtx.lineTo(W - pad.r, y);
      chartCtx.stroke();
      chartCtx.fillText(`${pct}%`, 12, y + 4);
    }

    // 92.13% infinite Ice-Ray density ceiling
    const yInf = yOf(92.131);
    chartCtx.save();
    chartCtx.setLineDash([6, 5]);
    chartCtx.strokeStyle = "rgba(245, 158, 11, 0.7)";
    chartCtx.lineWidth = 1.5;
    chartCtx.beginPath();
    chartCtx.moveTo(pad.l, yInf);
    chartCtx.lineTo(W - pad.r, yInf);
    chartCtx.stroke();
    chartCtx.restore();
    chartCtx.fillStyle = "#fbbf24";
    chartCtx.fillText("92.13% Ice-Ray ceiling", W - pad.r - 165, yInf - 6);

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

    for (const p of PACKINGS) {
      const x = xOf(p.n), y = yOf(p.ratio * 100);
      const isCur = p.n === curN;
      const isBeat = p.friedman && p.radius < p.friedman;
      chartCtx.beginPath();
      chartCtx.arc(x, y, isCur ? 6.5 : 4, 0, Math.PI * 2);
      chartCtx.fillStyle = isCur ? "#f59e0b" : isBeat ? "#a855f7" : "#34d399";
      chartCtx.fill();
      if (isCur) {
        chartCtx.strokeStyle = "#fff";
        chartCtx.lineWidth = 2;
        chartCtx.stroke();
      }
    }

    const step = maxN <= 12 ? 1 : maxN <= 25 ? 2 : 5;
    for (let n = 1; n <= maxN; n += step) {
      chartCtx.fillStyle = "#94a3b8";
      chartCtx.fillText(String(n), xOf(n) - 4, H - 14);
    }
  }

  function formatGap(p) {
    if (!p.friedman) return { text: "—", cls: "" };
    const pct = ((p.radius - p.friedman) / p.friedman) * 100;
    if (p.radius < p.friedman - 1e-6) return { text: `${pct.toFixed(4)}% (NEW SOTA!)`, cls: "accent-emerald" };
    if (pct <= 0.001) return { text: `${pct >= 0 ? "+" : ""}${pct.toFixed(4)}% (SOTA tie)`, cls: "accent-emerald" };
    if (pct <= 0.05) return { text: `+${pct.toFixed(4)}%`, cls: "accent-gold" };
    return { text: `+${pct.toFixed(4)}%`, cls: "" };
  }

  function selectN(n) {
    if (!byN.has(n)) return;
    curN = n;
    const p = byN.get(n);
    document.getElementById("pNSelect").value = String(n);
    document.getElementById("pTitle").textContent = `n = ${n} ${n === 1 ? "pentagon" : "pentagons"}`;
    document.getElementById("pMethod").textContent = p.method || "pent2d";
    document.getElementById("pRadius").textContent = p.radius.toFixed(6);
    document.getElementById("pSota").textContent = p.friedman_label || "—";
    const g = formatGap(p);
    const gapEl = document.getElementById("pGap");
    gapEl.textContent = g.text;
    gapEl.className = g.cls;
    document.getElementById("pRatio").textContent = `${(p.ratio * 100).toFixed(2)}%`;
    document.getElementById("pArea").textContent = p.circle_area.toFixed(4);
    document.getElementById("pSide").textContent = p.a.toFixed(8);
    document.getElementById("pViol").textContent = p.lp_max_ov <= 0 ? "0.00 (LP strict)" : p.lp_max_ov.toExponential(1);

    document.getElementById("pDlPng").href = `results/pent-in-circle/${n}.png`;
    document.getElementById("pDlJson").href = `results/pent-in-circle/${n}.json`;

    document.querySelectorAll("#pTableBody tr").forEach(tr => {
      tr.classList.toggle("active-row", Number(tr.dataset.n) === n);
    });
    render();
    drawChart();
  }

  function populateUI() {
    const sel = document.getElementById("pNSelect");
    sel.innerHTML = "";
    for (const p of PACKINGS) {
      const opt = document.createElement("option");
      opt.value = String(p.n);
      opt.textContent = `${p.n}  (r=${p.radius.toFixed(4)}, ${(p.ratio * 100).toFixed(1)}%)`;
      sel.appendChild(opt);
    }

    document.getElementById("pKpiCount").textContent = String(PACKINGS.length);
    document.getElementById("pKpiRange").textContent = `n = ${PACKINGS[0].n} to ${PACKINGS[PACKINGS.length - 1].n}`;
    const peak = PACKINGS.reduce((a, b) => (b.ratio > a.ratio ? b : a), PACKINGS[0]);
    document.getElementById("pKpiPeak").textContent = `${(peak.ratio * 100).toFixed(2)}%`;
    document.getElementById("pKpiPeakN").textContent = `at n = ${peak.n} (Ice-Ray limit: 92.13%)`;

    const withSota = PACKINGS.filter(p => p.friedman);
    const close = withSota.filter(p => ((p.radius - p.friedman) / p.friedman) * 100 <= 0.05).length;
    document.getElementById("pKpiSota").textContent = withSota.length ? `${close} / ${withSota.length}` : "—";

    const pills = document.getElementById("pQuickPills");
    pills.innerHTML = "";
    const candidates = [3, 6, 7, 10, 13, 19, 24, 30, 35, 40, 45, 50].filter(k => byN.has(k));
    for (const k of candidates) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-pill";
      btn.textContent = `n=${k}`;
      btn.addEventListener("click", () => selectN(k));
      pills.appendChild(btn);
    }

    const tb = document.getElementById("pTableBody");
    tb.innerHTML = "";
    for (const p of PACKINGS) {
      const g = formatGap(p);
      const tr = document.createElement("tr");
      tr.dataset.n = String(p.n);
      tr.style.cursor = "pointer";
      tr.innerHTML = `
        <td><strong>${p.n}</strong></td>
        <td class="mono">${p.radius.toFixed(6)}</td>
        <td class="mono accent-gold">${p.friedman_label || "—"}</td>
        <td class="mono ${g.cls}">${g.text}</td>
        <td class="mono accent-emerald">${(p.ratio * 100).toFixed(2)}%</td>
        <td><span class="method-tag">${p.method || "pent2d"}</span></td>
        <td><a href="results/pent-in-circle/${p.n}.png" target="_blank" rel="noopener">PNG</a></td>
      `;
      tr.addEventListener("click", () => {
        selectN(p.n);
        document.getElementById("explorer").scrollIntoView({ behavior: "smooth" });
      });
      tb.appendChild(tr);
    }

    selectN(byN.has(7) ? 7 : PACKINGS[PACKINGS.length - 1].n);
  }

  // Drag to rotate circle
  function pointerAngle(e) {
    const rect = canvas.getBoundingClientRect();
    const x = e.clientX - rect.left - rect.width * 0.5;
    const y = e.clientY - rect.top - rect.height * 0.5;
    return Math.atan2(-y, x);
  }
  canvas.addEventListener("pointerdown", e => {
    dragging = true;
    dragStartAngle = pointerAngle(e);
    rotAtStart = viewRot;
    canvas.setPointerCapture(e.pointerId);
    canvas.style.cursor = "grabbing";
  });
  canvas.addEventListener("pointermove", e => {
    if (!dragging) return;
    viewRot = rotAtStart + (pointerAngle(e) - dragStartAngle);
    render();
  });
  canvas.addEventListener("pointerup", () => {
    dragging = false;
    canvas.style.cursor = "grab";
  });

  document.getElementById("pNSelect").addEventListener("change", e => selectN(Number(e.target.value)));
  document.getElementById("pPrevN").addEventListener("click", () => {
    const idx = PACKINGS.findIndex(p => p.n === curN);
    if (idx > 0) selectN(PACKINGS[idx - 1].n);
  });
  document.getElementById("pNextN").addEventListener("click", () => {
    const idx = PACKINGS.findIndex(p => p.n === curN);
    if (idx >= 0 && idx < PACKINGS.length - 1) selectN(PACKINGS[idx + 1].n);
  });
  document.getElementById("pColorOrient").addEventListener("change", e => { colorByAngle = e.target.checked; render(); });
  document.getElementById("pShowContacts").addEventListener("change", e => { showContacts = e.target.checked; render(); });
  document.getElementById("pShowIdx").addEventListener("change", e => { showIdx = e.target.checked; render(); });

  chartCanvas.addEventListener("click", e => {
    if (!PACKINGS.length) return;
    const rect = chartCanvas.getBoundingClientRect();
    const x = ((e.clientX - rect.left) / rect.width) * chartCanvas.width;
    const maxN = Math.max(...PACKINGS.map(p => p.n), 10);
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

  fetch("data/pentagons.json")
    .then(r => r.json())
    .then(data => {
      PACKINGS = (data.packings || []).sort((a, b) => a.n - b.n);
      byN = new Map(PACKINGS.map(p => [p.n, p]));
      if (PACKINGS.length) populateUI();
    })
    .catch(err => {
      document.getElementById("pKpiRange").textContent = "Failed to load data/pentagons.json";
      console.error(err);
    });
})();
