/**
 * Interactive UI controller for the "Draw Your Own Shape" Live Packing Playground.
 */
(() => {
  const E = window.HexPlaygroundEngine;
  if (!E) return;

  const el = (id) => document.getElementById(id);
  const canvas = el("drawCanvas");
  if (!canvas) return;
  const ctx = canvas.getContext("2d");

  let shape = null;       // prepared polygon { poly, reflex, area, bbox }
  let rawStroke = [];     // world coords while dragging
  let isDrawing = false;
  let numSquares = 12;
  let colorMode = "orient";

  let solver = null;
  let animId = null;
  let bestZ = null;
  let bestRatio = 0;
  let bestSCert = 0;
  let curZ = null;
  let curInfo = null;
  let hopCount = 0;

  // World coordinate space [-1.05, 1.05] mapped to canvas
  function getTransform() {
    const W = canvas.width, H = canvas.height;
    const scale = Math.min(W, H) * 0.455;
    const ox = W * 0.5, oy = H * 0.5;
    return {
      scale, ox, oy,
      toCanvas: (x, y) => [ox + x * scale, oy - y * scale],
      toWorld: (cx, cy) => [(cx - ox) / scale, (oy - cy) / scale],
    };
  }

  function orientColor(theta) {
    const a = 4 * theta;
    const hue = ((208 + 40 * Math.cos(a) + 25 * Math.sin(a)) % 360 + 360) % 360;
    const light = 55 + 5 * Math.cos(a);
    return `hsla(${hue.toFixed(1)}, 70%, ${light.toFixed(1)}%, 0.88)`;
  }

  function drawScene() {
    const W = canvas.width, H = canvas.height;
    const tr = getTransform();
    ctx.clearRect(0, 0, W, H);

    // Subtle background dot grid
    ctx.fillStyle = "rgba(148, 163, 184, 0.11)";
    const step = 34;
    for (let gx = step; gx < W; gx += step) {
      for (let gy = step; gy < H; gy += step) {
        ctx.fillRect(gx, gy, 1.5, 1.5);
      }
    }

    // Active stroke while user is drawing
    if (isDrawing && rawStroke.length > 1) {
      ctx.beginPath();
      rawStroke.forEach(([x, y], idx) => {
        const [cx, cy] = tr.toCanvas(x, y);
        if (idx === 0) ctx.moveTo(cx, cy);
        else ctx.lineTo(cx, cy);
      });
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 3;
      ctx.stroke();

      // Dashed preview closing segment
      const [fx, fy] = tr.toCanvas(rawStroke[0][0], rawStroke[0][1]);
      const last = rawStroke[rawStroke.length - 1];
      const [lx, ly] = tr.toCanvas(last[0], last[1]);
      ctx.save();
      ctx.setLineDash([6, 6]);
      ctx.beginPath();
      ctx.moveTo(lx, ly);
      ctx.lineTo(fx, fy);
      ctx.strokeStyle = "rgba(56, 189, 248, 0.55)";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.restore();

      ctx.beginPath();
      ctx.arc(fx, fy, 5.5, 0, Math.PI * 2);
      ctx.fillStyle = "#34d399";
      ctx.fill();
      return;
    }

    if (!shape) {
      ctx.fillStyle = "#94a3b8";
      ctx.font = "600 17px -apple-system, BlinkMacSystemFont, sans-serif";
      ctx.textAlign = "center";
      ctx.fillText("Click & drag to draw any closed shape — or pick a preset below", W * 0.5, H * 0.5);
      return;
    }

    // Draw closed container polygon fill
    ctx.beginPath();
    shape.poly.forEach(([x, y], idx) => {
      const [cx, cy] = tr.toCanvas(x, y);
      if (idx === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.closePath();
    ctx.fillStyle = "#0e172e";
    ctx.fill();

    // Draw squares
    if (curZ) {
      const n = (curZ.length - 1) / 3;
      const s = curInfo && curInfo.done ? curInfo.sCert : curZ[3 * n];
      const showViol = curInfo && curInfo.maxViol > 1e-3;
      for (let i = 0; i < n; i++) {
        const cx = curZ[i], cy = curZ[n + i], th = curZ[2 * n + i];
        const c = Math.cos(th), sn = Math.sin(th);
        ctx.beginPath();
        E.SQ_CORNERS.forEach(([sx, sy], k) => {
          const px = cx + s * (c * sx - sn * sy);
          const py = cy + s * (sn * sx + c * sy);
          const [qx, qy] = tr.toCanvas(px, py);
          if (k === 0) ctx.moveTo(qx, qy);
          else ctx.lineTo(qx, qy);
        });
        ctx.closePath();

        if (colorMode === "classic") ctx.fillStyle = "rgba(96, 165, 250, 0.85)";
        else if (colorMode === "overlap") {
          ctx.fillStyle = showViol ? "rgba(251, 113, 133, 0.78)" : "rgba(52, 211, 153, 0.84)";
        } else {
          ctx.fillStyle = orientColor(th);
        }
        ctx.fill();
        ctx.lineWidth = Math.max(0.9, 1.8 - n * 0.02);
        ctx.strokeStyle = "rgba(248, 250, 252, 0.88)";
        ctx.stroke();
      }
    }

    // Crisp outer border of drawn polygon
    ctx.beginPath();
    shape.poly.forEach(([x, y], idx) => {
      const [cx, cy] = tr.toCanvas(x, y);
      if (idx === 0) ctx.moveTo(cx, cy);
      else ctx.lineTo(cx, cy);
    });
    ctx.closePath();
    ctx.lineWidth = 2.6;
    ctx.strokeStyle = "#e2e8f0";
    ctx.stroke();
  }

  function updateHUD(info) {
    if (!shape || !info) return;
    const sUse = info.done ? info.sCert : Math.max(0, curZ[3 * numSquares]);
    const ratioCur = (numSquares * info.sCert * info.sCert) / shape.area;
    if (info.sCert > bestSCert && info.maxViol < 5e-4) {
      bestSCert = info.sCert;
      bestRatio = ratioCur;
      bestZ = new Float64Array(curZ);
    }
    el("pgRatio").textContent = `${(Math.min(ratioCur, 1) * 100).toFixed(2)}%`;
    el("pgBest").textContent = bestRatio > 0 ? `${(bestRatio * 100).toFixed(2)}%` : "—";
    el("pgViol").textContent = info.maxViol <= 1e-6 ? "0.00" : info.maxViol.toExponential(1);
    el("pgViol").style.color = info.maxViol <= 1e-4 ? "#34d399" : info.maxViol <= 1e-2 ? "#fbbf24" : "#fb7185";
    el("pgUnitArea").textContent = sUse > 1e-4 ? (shape.area / (sUse * sUse)).toFixed(2) : "—";
    el("pgPhase").textContent = info.stageLabel + (hopCount > 0 ? ` · hop #${hopCount}` : "");
    el("pgShapeMeta").textContent = `${shape.poly.length} vertices · ${shape.reflex.length} concave corners`;
  }

  function stopAnim() {
    if (animId !== null) {
      cancelAnimationFrame(animId);
      animId = null;
    }
  }

  function startSolve(z0 = null, resetBest = true) {
    if (!shape) return;
    stopAnim();
    if (resetBest) {
      bestZ = null;
      bestRatio = 0;
      bestSCert = 0;
      hopCount = 0;
    }
    solver = E.createSolver(numSquares, shape, z0);
    curZ = solver.z;

    function tick() {
      // Run 5 optimizer steps per 60fps animation frame (~1.6s smooth full solve!)
      let info;
      for (let s = 0; s < 5; s++) {
        info = solver.stepOnce();
        if (info.done) break;
      }
      curInfo = info;
      updateHUD(info);
      drawScene();
      if (!info.done) {
        animId = requestAnimationFrame(tick);
      } else {
        // Snap display to best known if hop didn't beat previous best
        if (bestZ && bestSCert > info.sCert + 1e-5) {
          curZ = new Float64Array(bestZ);
          curInfo = { ...info, sCert: bestSCert, maxViol: 0, stageLabel: "Kept Previous Best (Feasible)" };
          updateHUD(curInfo);
          drawScene();
        }
        animId = null;
      }
    }
    animId = requestAnimationFrame(tick);
  }

  function runDeepSearch() {
    if (!shape) return;
    stopAnim();
    el("pgPhase").textContent = "Running 8 starts + 8 basin hops…";
    setTimeout(() => {
      let bS = bestSCert, bZ = bestZ ? new Float64Array(bestZ) : null;
      for (let r = 0; r < 8; r++) {
        const sol = E.createSolver(numSquares, shape);
        let res;
        for (let i = 0; i < 600; i++) { res = sol.stepOnce(); if (res.done) break; }
        if (res.sCert > bS) { bS = res.sCert; bZ = new Float64Array(sol.z); }
      }
      for (let h = 0; h < 8; h++) {
        if (!bZ) break;
        const sol = E.createSolver(numSquares, shape, E.perturbPacking(bZ, numSquares, shape));
        let res;
        for (let i = 0; i < 600; i++) { res = sol.stepOnce(); if (res.done) break; }
        if (res.sCert > bS) { bS = res.sCert; bZ = new Float64Array(sol.z); }
      }
      if (bZ) {
        bestSCert = bS;
        bestZ = bZ;
        bestRatio = (numSquares * bS * bS) / shape.area;
        curZ = new Float64Array(bZ);
        curInfo = { sCert: bS, maxViol: 0, done: true, stageLabel: "Deep Search Best (16 runs · Feasible)" };
        hopCount += 8;
        updateHUD(curInfo);
        drawScene();
      }
    }, 16);
  }

  function loadPreset(name) {
    shape = E.preparePolygon(E.presetPolygon(name));
    document.querySelectorAll(".preset-btn").forEach((b) => {
      b.classList.toggle("active", b.dataset.preset === name);
    });
    startSolve(null, true);
  }

  // Pointer drawing handlers (works with both mouse and touch!)
  function pointerWorld(evt) {
    const rect = canvas.getBoundingClientRect();
    const cx = ((evt.clientX - rect.left) / rect.width) * canvas.width;
    const cy = ((evt.clientY - rect.top) / rect.height) * canvas.height;
    return getTransform().toWorld(cx, cy);
  }

  canvas.addEventListener("pointerdown", (e) => {
    canvas.setPointerCapture(e.pointerId);
    stopAnim();
    isDrawing = true;
    rawStroke = [pointerWorld(e)];
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    drawScene();
  });

  canvas.addEventListener("pointermove", (e) => {
    if (!isDrawing) return;
    const pt = pointerWorld(e);
    const prev = rawStroke[rawStroke.length - 1];
    if (Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) >= 0.022) {
      rawStroke.push(pt);
      drawScene();
    }
  });

  function finishStroke() {
    if (!isDrawing) return;
    isDrawing = false;
    const cleaned = E.simplifyClosedPolygon(rawStroke, 0.04, 60);
    if (cleaned.length >= 3) {
      const candidate = E.preparePolygon(cleaned);
      if (candidate.area > 0.04) {
        shape = candidate;
        startSolve(null, true);
        return;
      }
    }
    drawScene();
  }

  canvas.addEventListener("pointerup", finishStroke);
  canvas.addEventListener("pointercancel", finishStroke);

  // Controls
  const nSlider = el("pgNSlider");
  nSlider.addEventListener("input", () => {
    numSquares = Number(nSlider.value);
    el("pgNVal").textContent = String(numSquares);
  });
  nSlider.addEventListener("change", () => {
    if (shape) startSolve(null, true);
  });

  el("pgPackBtn").addEventListener("click", () => startSolve(null, true));
  el("pgHopBtn").addEventListener("click", () => {
    if (!shape) return;
    const base = bestZ || curZ;
    if (!base) { startSolve(null, true); return; }
    hopCount++;
    startSolve(E.perturbPacking(base, numSquares, shape), false);
  });
  el("pgDeepBtn").addEventListener("click", runDeepSearch);
  el("pgClearBtn").addEventListener("click", () => {
    stopAnim();
    shape = null;
    curZ = null;
    bestZ = null;
    bestRatio = 0;
    bestSCert = 0;
    rawStroke = [];
    el("pgPhase").textContent = "Draw a closed shape on the canvas";
    el("pgRatio").textContent = "—";
    el("pgBest").textContent = "—";
    el("pgViol").textContent = "—";
    el("pgUnitArea").textContent = "—";
    document.querySelectorAll(".preset-btn").forEach((b) => b.classList.remove("active"));
    drawScene();
  });

  document.querySelectorAll(".preset-btn").forEach((btn) => {
    btn.addEventListener("click", () => loadPreset(btn.dataset.preset));
  });

  document.querySelectorAll(".pg-mode-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      colorMode = btn.dataset.pgmode;
      document.querySelectorAll(".pg-mode-btn").forEach((b) => b.classList.toggle("active", b === btn));
      drawScene();
    });
  });

  // Start with a fun non-convex 5-pointed star preset packed live!
  loadPreset("star");
})();
