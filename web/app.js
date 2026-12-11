(() => {
  const APO = Math.sqrt(3) / 2;
  const NORMALS = Array.from({ length: 6 }, (_, k) => {
    const a = ((30 + 60 * k) * Math.PI) / 180;
    return [Math.cos(a), Math.sin(a)];
  });
  const HEX_VERTS = Array.from({ length: 6 }, (_, k) => {
    const a = (60 * k * Math.PI) / 180;
    return [Math.cos(a), Math.sin(a)];
  });
  const SQ_UNIT = [[-0.5, -0.5], [0.5, -0.5], [0.5, 0.5], [-0.5, 0.5]];

  let packings = [];
  let curIdx = 0;
  let renderMode = "orient";
  let chartPoints = [];

  const el = (id) => document.getElementById(id);

  function orientColor(theta) {
    // Strictly periodic in 4*theta (period pi/2) so 0 deg == 90 deg with zero color seam
    const a = 4 * theta;
    const hue = ((208 + 40 * Math.cos(a) + 25 * Math.sin(a)) % 360 + 360) % 360;
    const light = 55 + 5 * Math.cos(a);
    return `hsla(${hue.toFixed(1)}, 70%, ${light.toFixed(1)}%, 0.89)`;
  }

  function stressColor(v, vmax) {
    const t = Math.min(1, Math.max(0, v / Math.max(vmax, 1e-6)));
    const hue = 215 * (1 - t) + 12 * t;
    const light = 46 + 14 * t;
    return `hsla(${hue.toFixed(1)}, 78%, ${light.toFixed(1)}%, 0.90)`;
  }

  function computeStressAndContacts(p) {
    const n = p.n;
    const z = p.z;
    const s = p.s;
    const sInf = s * 1.012;
    const stress = new Float64Array(n);
    const contacts = [];

    const cx = z.slice(0, n);
    const cy = z.slice(n, 2 * n);
    const th = z.slice(2 * n, 3 * n);
    const u = [];
    const v = [];
    for (let i = 0; i < n; i++) {
      const c = Math.cos(th[i]), sn = Math.sin(th[i]);
      u.push([c, sn]);
      v.push([-sn, c]);
      // Wall checks
      for (let k = 0; k < 6; k++) {
        const nx = NORMALS[k][0], ny = NORMALS[k][1];
        const cd = cx[i] * nx + cy[i] * ny;
        const ext = 0.5 * sInf * (Math.abs(u[i][0] * nx + u[i][1] * ny) + Math.abs(v[i][0] * nx + v[i][1] * ny));
        const viol = cd + ext - APO;
        if (viol > 0) stress[i] += viol;
        const ext0 = (ext / sInf) * s;
        if (cd + ext0 - APO > -0.004 * s) {
          // Farthest corner along normal k
          let bestDot = -1e9, bx = cx[i], by = cy[i];
          for (const [sx, sy] of SQ_UNIT) {
            const px = cx[i] + s * (c * sx - sn * sy);
            const py = cy[i] + s * (sn * sx + c * sy);
            const d = px * nx + py * ny;
            if (d > bestDot) { bestDot = d; bx = px; by = py; }
          }
          contacts.push([bx, by]);
        }
      }
    }

    for (let i = 0; i < n; i++) {
      for (let j = i + 1; j < n; j++) {
        const dx = cx[j] - cx[i], dy = cy[j] - cy[i];
        if (dx * dx + dy * dy > 2.15 * sInf * sInf) continue;
        const axes = [u[i], v[i], u[j], v[j]];
        let minOvInf = 1e9, minOv0 = 1e9;
        for (const [ax, ay] of axes) {
          const hi1 = Math.abs(ax * u[i][0] + ay * u[i][1]) + Math.abs(ax * v[i][0] + ay * v[i][1]);
          const hj1 = Math.abs(ax * u[j][0] + ay * u[j][1]) + Math.abs(ax * v[j][0] + ay * v[j][1]);
          const proj = Math.abs(ax * dx + ay * dy);
          const ovInf = 0.5 * sInf * (hi1 + hj1) - proj;
          const ov0 = 0.5 * s * (hi1 + hj1) - proj;
          if (ovInf < minOvInf) minOvInf = ovInf;
          if (ov0 < minOv0) minOv0 = ov0;
        }
        if (minOvInf > 0) {
          stress[i] += minOvInf;
          stress[j] += minOvInf;
        }
        if (minOv0 > -0.005 * s) {
          contacts.push([0.5 * (cx[i] + cx[j]), 0.5 * (cy[i] + cy[j])]);
        }
      }
    }
    let vmax = 0;
    for (let i = 0; i < n; i++) if (stress[i] > vmax) vmax = stress[i];
    return { stress, vmax, contacts };
  }

  function drawPacking(p) {
    const canvas = el("hexCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const scale = Math.min(W, H) * 0.455;
    const ox = W * 0.5, oy = H * 0.5;
    const toX = (x) => ox + x * scale;
    const toY = (y) => oy - y * scale;

    // Hexagon fill + stroke
    ctx.beginPath();
    HEX_VERTS.forEach(([hx, hy], idx) => {
      if (idx === 0) ctx.moveTo(toX(hx), toY(hy));
      else ctx.lineTo(toX(hx), toY(hy));
    });
    ctx.closePath();
    ctx.fillStyle = "#0d162c";
    ctx.fill();

    const n = p.n, z = p.z, s = p.s;
    const stressData = renderMode === "stress" ? computeStressAndContacts(p) : null;

    for (let i = 0; i < n; i++) {
      const cx = z[i], cy = z[n + i], t = z[2 * n + i];
      const c = Math.cos(t), sn = Math.sin(t);
      ctx.beginPath();
      SQ_UNIT.forEach(([sx, sy], k) => {
        const px = cx + s * (c * sx - sn * sy);
        const py = cy + s * (sn * sx + c * sy);
        if (k === 0) ctx.moveTo(toX(px), toY(py));
        else ctx.lineTo(toX(px), toY(py));
      });
      ctx.closePath();

      if (renderMode === "classic") ctx.fillStyle = "rgba(96, 165, 250, 0.84)";
      else if (renderMode === "orient") ctx.fillStyle = orientColor(t);
      else ctx.fillStyle = stressColor(stressData.stress[i], stressData.vmax);
      ctx.fill();

      ctx.lineWidth = Math.max(0.85, 1.8 - n * 0.011);
      ctx.strokeStyle = "rgba(241, 245, 249, 0.85)";
      ctx.stroke();
    }

    // Contact pins in Force Chains mode
    if (stressData) {
      for (const [px, py] of stressData.contacts) {
        ctx.beginPath();
        ctx.arc(toX(px), toY(py), Math.max(2.6, 5.0 - n * 0.025), 0, Math.PI * 2);
        ctx.fillStyle = "#fbbf24";
        ctx.fill();
        ctx.lineWidth = 1;
        ctx.strokeStyle = "#090e1a";
        ctx.stroke();
      }
    }

    // Crisp outer hexagon border
    ctx.beginPath();
    HEX_VERTS.forEach(([hx, hy], idx) => {
      if (idx === 0) ctx.moveTo(toX(hx), toY(hy));
      else ctx.lineTo(toX(hx), toY(hy));
    });
    ctx.closePath();
    ctx.lineWidth = 2.6;
    ctx.strokeStyle = "#e2e8f0";
    ctx.stroke();
  }

  function drawDensityChart() {
    const canvas = el("densityCanvas");
    const ctx = canvas.getContext("2d");
    const W = canvas.width, H = canvas.height;
    ctx.clearRect(0, 0, W, H);

    const pad = { l: 46, r: 18, t: 18, b: 32 };
    const pw = W - pad.l - pad.r;
    const ph = H - pad.t - pad.b;

    const maxN = Math.max(...packings.map((p) => p.n), 10);
    const minR = 0.58, maxR = 0.92;
    const xOf = (n) => pad.l + (n / maxN) * pw;
    const yOf = (r) => pad.t + ph - ((r - minR) / (maxR - minR)) * ph;

    // Grid lines
    ctx.strokeStyle = "#1c2b4a";
    ctx.lineWidth = 1;
    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px ui-monospace, Menlo, monospace";
    for (const pct of [60, 70, 80, 90]) {
      const y = yOf(pct / 100);
      ctx.beginPath(); ctx.moveTo(pad.l, y); ctx.lineTo(W - pad.r, y); ctx.stroke();
      ctx.textAlign = "right";
      ctx.fillText(`${pct}%`, pad.l - 7, y + 4);
    }
    ctx.textAlign = "center";
    const step = maxN > 70 ? 20 : 10;
    for (let tick = step; tick <= maxN; tick += step) {
      const x = xOf(tick);
      ctx.beginPath(); ctx.moveTo(x, pad.t); ctx.lineTo(x, H - pad.b); ctx.stroke();
      ctx.fillText(String(tick), x, H - 10);
    }

    // Line
    ctx.beginPath();
    packings.forEach((p, i) => {
      const x = xOf(p.n), y = yOf(p.ratio);
      if (i === 0) ctx.moveTo(x, y);
      else ctx.lineTo(x, y);
    });
    ctx.strokeStyle = "#38bdf8";
    ctx.lineWidth = 2;
    ctx.stroke();

    // Points
    chartPoints = [];
    packings.forEach((p, idx) => {
      const x = xOf(p.n), y = yOf(p.ratio);
      chartPoints.push({ x, y, idx });
      const active = idx === curIdx;
      ctx.beginPath();
      ctx.arc(x, y, active ? 6 : 2.7, 0, Math.PI * 2);
      ctx.fillStyle = active ? "#fbbf24" : "#60a5fa";
      ctx.fill();
      if (active) {
        ctx.lineWidth = 2;
        ctx.strokeStyle = "#ffffff";
        ctx.stroke();
      }
    });
  }

  function selectIndex(idx, scrollToExplorer = false) {
    if (!packings.length) return;
    curIdx = (idx + packings.length) % packings.length;
    const p = packings[curIdx];
    el("nSlider").value = String(curIdx);
    el("curNBadge").textContent = `n = ${p.n}`;
    el("stHexSide").textContent = p.hex_side.toFixed(6);
    el("stRatio").textContent = `${(p.ratio * 100).toFixed(2)}%`;
    el("stArea").textContent = p.hex_area.toFixed(4);
    el("stSide").textContent = p.s.toFixed(7);
    if (p.friedman != null) {
      el("stFriedman").textContent = p.friedman.toFixed(5) + "+";
      const gapPct = ((p.hex_side - p.friedman) / p.friedman) * 100;
      const gapEl = el("stGap");
      if (gapPct <= 0.015) {
        gapEl.textContent = `MATCH (${gapPct >= 0 ? "+" : ""}${gapPct.toFixed(3)}%)`;
        gapEl.style.color = "#34d399";
      } else {
        gapEl.textContent = `+${(p.hex_side - p.friedman).toFixed(5)} (+${gapPct.toFixed(2)}%)`;
        gapEl.style.color = gapPct < 0.15 ? "#fbbf24" : "#cbd5e1";
      }
    } else {
      el("stFriedman").textContent = "Beyond table (n > 50)";
      el("stGap").textContent = "—";
      el("stGap").style.color = "#94a3b8";
    }
    el("stMethod").textContent = `Method: ${p.method}`;
    el("dlPng").href = `results/${p.n}.png`;
    el("dlJson").href = `results/${p.n}.json`;

    document.querySelectorAll(".quick-picks button").forEach((b) => {
      b.classList.toggle("active", Number(b.dataset.n) === p.n);
    });
    document.querySelectorAll(".thumb-card").forEach((c) => {
      c.classList.toggle("active", Number(c.dataset.idx) === curIdx);
    });

    drawPacking(p);
    drawDensityChart();
    if (scrollToExplorer) {
      el("explorer").scrollIntoView({ behavior: "smooth", block: "start" });
    }
  }

  function renderGalleryAndTable() {
    const grid = el("galleryGrid");
    const tbody = el("tableBody");
    const fragG = document.createDocumentFragment();
    const fragT = document.createDocumentFragment();

    packings.forEach((p, idx) => {
      const isMatch = p.friedman != null && ((p.hex_side - p.friedman) / p.friedman) * 100 <= 0.05;
      const card = document.createElement("div");
      card.className = "thumb-card";
      card.dataset.idx = String(idx);
      card.innerHTML = `
        <div class="thumb-head">
          <span class="thumb-n">n = ${p.n}</span>
          <span class="thumb-r">${(p.ratio * 100).toFixed(1)}%</span>
        </div>
        <img src="results/${p.n}.png" alt="Packing of ${p.n} squares in a regular hexagon" loading="lazy">
        <div class="thumb-foot">
          <span>1/s=${p.hex_side.toFixed(4)}</span>
          ${isMatch ? '<span class="sota-tag">SOTA</span>' : ""}
        </div>
      `;
      card.addEventListener("click", () => selectIndex(idx, true));
      fragG.appendChild(card);

      const tr = document.createElement("tr");
      const gapStr =
        p.friedman == null
          ? "—"
          : ((p.hex_side - p.friedman) / p.friedman) * 100 <= 0.015
          ? "MATCH"
          : `+${(((p.hex_side - p.friedman) / p.friedman) * 100).toFixed(2)}%`;
      tr.innerHTML = `
        <td><strong>${p.n}</strong></td>
        <td>${p.hex_side.toFixed(6)}</td>
        <td>${p.friedman != null ? p.friedman.toFixed(5) + "+" : "—"}</td>
        <td style="color:${gapStr === "MATCH" ? "#34d399" : "#94a3b8"}">${gapStr}</td>
        <td>${p.hex_area.toFixed(4)}</td>
        <td style="color:#34d399">${(p.ratio * 100).toFixed(2)}%</td>
        <td>${p.s.toFixed(7)}</td>
        <td><a href="results/${p.n}.png" target="_blank" rel="noopener">PNG</a></td>
      `;
      tr.addEventListener("click", (e) => {
        if (e.target.tagName !== "A") selectIndex(idx, true);
      });
      fragT.appendChild(tr);
    });

    grid.appendChild(fragG);
    tbody.appendChild(fragT);
  }

  function wireControls() {
    // Video chapters
    const vid = el("demoVideo");
    const chapBtns = Array.from(document.querySelectorAll(".chap-btn"));
    chapBtns.forEach((btn) => {
      btn.addEventListener("click", () => {
        vid.currentTime = Number(btn.dataset.t);
        vid.play().catch(() => {});
      });
    });
    vid.addEventListener("timeupdate", () => {
      const t = vid.currentTime;
      let activeIdx = 0;
      chapBtns.forEach((b, i) => {
        if (t >= Number(b.dataset.t)) activeIdx = i;
      });
      chapBtns.forEach((b, i) => b.classList.toggle("active", i === activeIdx));
    });

    // Mode buttons
    document.querySelectorAll(".canvas-toolbar .pill-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        renderMode = btn.dataset.mode;
        document.querySelectorAll(".canvas-toolbar .pill-btn").forEach((b) => b.classList.toggle("active", b === btn));
        drawPacking(packings[curIdx]);
      });
    });

    el("btnPrev").addEventListener("click", () => selectIndex(curIdx - 1));
    el("btnNext").addEventListener("click", () => selectIndex(curIdx + 1));
    el("nSlider").addEventListener("input", (e) => selectIndex(Number(e.target.value)));

    // Density chart click
    el("densityCanvas").addEventListener("click", (e) => {
      const rect = e.target.getBoundingClientRect();
      const x = ((e.clientX - rect.left) / rect.width) * e.target.width;
      const y = ((e.clientY - rect.top) / rect.height) * e.target.height;
      let best = curIdx, bestD = 1e9;
      for (const pt of chartPoints) {
        const d = Math.hypot(pt.x - x, pt.y - y);
        if (d < bestD) { bestD = d; best = pt.idx; }
      }
      selectIndex(best);
    });

    // Gallery / Table toggle
    el("viewGridBtn").addEventListener("click", () => {
      el("viewGridBtn").classList.add("active");
      el("viewTableBtn").classList.remove("active");
      el("galleryGrid").classList.remove("hidden");
      el("tableWrap").classList.add("hidden");
    });
    el("viewTableBtn").addEventListener("click", () => {
      el("viewTableBtn").classList.add("active");
      el("viewGridBtn").classList.remove("active");
      el("tableWrap").classList.remove("hidden");
      el("galleryGrid").classList.add("hidden");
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
    wireControls();
    const res = await fetch("data/packings.json");
    const data = await res.json();
    packings = data.packings;

    // Populate KPIs
    const ns = packings.map((p) => p.n);
    const maxContig = (() => {
      let k = 0;
      for (const n of ns) if (n === k + 1) k = n;
      return k;
    })();
    el("kpiCount").textContent = String(packings.length);
    el("kpiRange").textContent = ns[ns.length - 1] > maxContig
      ? `n = 1–${maxContig} + preview n = ${ns[ns.length - 1]}`
      : `n = 1–${maxContig}`;

    let peak = packings[0];
    let sotaNear = 0, sotaTotal = 0;
    for (const p of packings) {
      if (p.ratio > peak.ratio) peak = p;
      if (p.friedman != null) {
        sotaTotal++;
        if (((p.hex_side - p.friedman) / p.friedman) * 100 <= 0.05) sotaNear++;
      }
    }
    el("kpiPeak").textContent = `${(peak.ratio * 100).toFixed(2)}%`;
    el("kpiPeakN").textContent = `at n = ${peak.n} (1/s = ${peak.hex_side.toFixed(4)})`;
    el("kpiSota").textContent = `${sotaNear} / ${sotaTotal}`;

    el("nSlider").max = String(packings.length - 1);

    // Quick-pick iconic magic numbers & >90% giants
    const picks = [7, 12, 19, 27, 33, 37, 45, 48, 60, 82, 90, 100];
    const qp = el("quickPicks");
    for (const targetN of picks) {
      const idx = packings.findIndex((p) => p.n === targetN);
      if (idx === -1) continue;
      const b = document.createElement("button");
      b.textContent = `n=${targetN}`;
      b.dataset.n = String(targetN);
      b.addEventListener("click", () => selectIndex(idx));
      qp.appendChild(b);
    }

    renderGalleryAndTable();
    const idx27 = packings.findIndex((p) => p.n === 27);
    selectIndex(idx27 >= 0 ? idx27 : 0);
  }

  init().catch((err) => console.error("Failed to initialize Hexpack:", err));
})();
