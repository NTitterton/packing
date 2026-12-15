(() => {
  "use strict";

  const CORNERS = [
    [-1, -1, -1], [-1, -1,  1], [-1,  1, -1], [-1,  1,  1],
    [ 1, -1, -1], [ 1, -1,  1], [ 1,  1, -1], [ 1,  1,  1],
  ];
  // 6 outward-facing CCW faces + their local outward normals
  const FACES = [
    { idx: [0, 1, 3, 2], n: [-1,  0,  0] },
    { idx: [4, 6, 7, 5], n: [ 1,  0,  0] },
    { idx: [0, 4, 5, 1], n: [ 0, -1,  0] },
    { idx: [2, 3, 7, 6], n: [ 0,  1,  0] },
    { idx: [0, 2, 6, 4], n: [ 0,  0, -1] },
    { idx: [1, 5, 7, 3], n: [ 0,  0,  1] },
  ];
  const EDGES = [
    [0,1],[1,3],[3,2],[2,0],
    [4,5],[5,7],[7,6],[6,4],
    [0,4],[1,5],[2,6],[3,7],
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
  let opacity = 0.96;
  let dragging = false;
  let lastX = 0, lastY = 0;

  const canvas = document.getElementById("cubeCanvas");
  const gl = canvas.getContext("webgl", { antialias: true, alpha: true, preserveDrawingBuffer: false });
  const chartCanvas = document.getElementById("cDensityChart");
  const chartCtx = chartCanvas.getContext("2d");

  // --- Linear algebra helpers ---
  function quatToMat(w, x, y, z) {
    const inv = 1 / Math.hypot(w, x, y, z || 0, 1e-12);
    w *= inv; x *= inv; y *= inv; z *= inv;
    return [
      [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
      [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
      [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ];
  }

  function hslToRgb(hDeg, sPct, lPct) {
    const h = (((hDeg % 360) + 360) % 360) / 360;
    const s = sPct / 100;
    const l = lPct / 100;
    const c = (1 - Math.abs(2 * l - 1)) * s;
    const x = c * (1 - Math.abs(((h * 6) % 2) - 1));
    const m = l - c / 2;
    const sector = Math.floor(h * 6) % 6;
    let r = 0, g = 0, b = 0;
    if (sector === 0) { r = c; g = x; }
    else if (sector === 1) { r = x; g = c; }
    else if (sector === 2) { g = c; b = x; }
    else if (sector === 3) { g = x; b = c; }
    else if (sector === 4) { r = x; b = c; }
    else { r = c; b = x; }
    return [r + m, g + m, b + m];
  }

  function cubeRgb(R, idx) {
    if (!colorByOrient) {
      return hslToRgb((205 + idx * 37) % 360, 70, 56);
    }
    const vals = [
      Math.max(Math.abs(R[0][0]), Math.abs(R[0][1]), Math.abs(R[0][2])),
      Math.max(Math.abs(R[1][0]), Math.abs(R[1][1]), Math.abs(R[1][2])),
      Math.max(Math.abs(R[2][0]), Math.abs(R[2][1]), Math.abs(R[2][2])),
    ];
    const align = (vals[0] + vals[1] + vals[2] - 1.73205) / (3 - 1.73205);
    const tilt = Math.max(0, Math.min(1, 1 - align));
    const az = Math.atan2(R[1][0], R[0][0]);
    const hue = (205 + tilt * 155 + Math.abs(Math.sin(2 * az)) * 35) % 360;
    return hslToRgb(hue, 72, 56);
  }

  function mat4Mul(a, b) {
    const out = new Float32Array(16);
    for (let col = 0; col < 4; col++) {
      for (let row = 0; row < 4; row++) {
        out[col * 4 + row] =
          a[0 * 4 + row] * b[col * 4 + 0] +
          a[1 * 4 + row] * b[col * 4 + 1] +
          a[2 * 4 + row] * b[col * 4 + 2] +
          a[3 * 4 + row] * b[col * 4 + 3];
      }
    }
    return out;
  }

  function mat4Perspective(fovRad, aspect, near, far) {
    const f = 1 / Math.tan(fovRad / 2);
    const nf = 1 / (near - far);
    return new Float32Array([
      f / aspect, 0, 0, 0,
      0, f, 0, 0,
      0, 0, (far + near) * nf, -1,
      0, 0, 2 * far * near * nf, 0,
    ]);
  }

  function mat4View(yawA, pitchA, dist) {
    const cy = Math.cos(yawA), sy = Math.sin(yawA);
    const cp = Math.cos(pitchA), sp = Math.sin(pitchA);
    // Rotate world by Ry(yaw) then Rx(pitch), then translate z by -dist
    const ry = new Float32Array([
       cy, 0, -sy, 0,
        0, 1,   0, 0,
       sy, 0,  cy, 0,
        0, 0,   0, 1,
    ]);
    const rx = new Float32Array([
      1,   0,  0, 0,
      0,  cp, sp, 0,
      0, -sp, cp, 0,
      0,   0,  0, 1,
    ]);
    const tr = new Float32Array([
      1, 0, 0, 0,
      0, 1, 0, 0,
      0, 0, 1, 0,
      0, 0, -dist, 1,
    ]);
    return mat4Mul(tr, mat4Mul(rx, ry));
  }

  // --- WebGL setup ---
  let progCube = null;
  let progLine = null;
  let progGlass = null;
  let bufTriPos, bufTriNorm, bufTriCol, triCount = 0;
  let bufEdgePos, edgeCount = 0;
  let bufSphereWire, sphereWireCount = 0;
  let bufGlassPos, bufGlassNorm, glassCount = 0;

  function compileShader(type, src) {
    const sh = gl.createShader(type);
    gl.shaderSource(sh, src);
    gl.compileShader(sh);
    if (!gl.getShaderParameter(sh, gl.COMPILE_STATUS)) {
      console.error(gl.getShaderInfoLog(sh));
    }
    return sh;
  }

  function createProgram(vsSrc, fsSrc) {
    const p = gl.createProgram();
    gl.attachShader(p, compileShader(gl.VERTEX_SHADER, vsSrc));
    gl.attachShader(p, compileShader(gl.FRAGMENT_SHADER, fsSrc));
    gl.linkProgram(p);
    if (!gl.getProgramParameter(p, gl.LINK_STATUS)) {
      console.error(gl.getProgramInfoLog(p));
    }
    return p;
  }

  function buildSphereGeometry() {
    // 1. Latitude & longitude wireframe lines on unit sphere
    const lines = [];
    const segs = 72;
    for (const lat of [-0.6, -0.3, 0, 0.3, 0.6]) {
      const r = Math.sqrt(Math.max(0, 1 - lat * lat));
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2;
        const a1 = ((i + 1) / segs) * Math.PI * 2;
        lines.push(r * Math.cos(a0), lat, r * Math.sin(a0));
        lines.push(r * Math.cos(a1), lat, r * Math.sin(a1));
      }
    }
    for (let m = 0; m < 6; m++) {
      const phi = (m / 6) * Math.PI;
      const cp = Math.cos(phi), sp = Math.sin(phi);
      for (let i = 0; i < segs; i++) {
        const a0 = (i / segs) * Math.PI * 2;
        const a1 = ((i + 1) / segs) * Math.PI * 2;
        lines.push(Math.cos(a0) * cp, Math.sin(a0), Math.cos(a0) * sp);
        lines.push(Math.cos(a1) * cp, Math.sin(a1), Math.cos(a1) * sp);
      }
    }
    bufSphereWire = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bufSphereWire);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(lines), gl.STATIC_DRAW);
    sphereWireCount = lines.length / 3;

    // 2. Smooth UV sphere for translucent Fresnel glass shell
    const gPos = [];
    const gNorm = [];
    const stacks = 28, slices = 48;
    const rad = 1.003;
    for (let i = 0; i < stacks; i++) {
      const th0 = (i / stacks) * Math.PI;
      const th1 = ((i + 1) / stacks) * Math.PI;
      for (let j = 0; j < slices; j++) {
        const ph0 = (j / slices) * Math.PI * 2;
        const ph1 = ((j + 1) / slices) * Math.PI * 2;
        const pt = (th, ph) => [
          Math.sin(th) * Math.cos(ph),
          Math.cos(th),
          Math.sin(th) * Math.sin(ph),
        ];
        const p00 = pt(th0, ph0), p10 = pt(th1, ph0), p11 = pt(th1, ph1), p01 = pt(th0, ph1);
        for (const v of [p00, p11, p10, p00, p01, p11]) {
          gPos.push(v[0] * rad, v[1] * rad, v[2] * rad);
          gNorm.push(v[0], v[1], v[2]);
        }
      }
    }
    bufGlassPos = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bufGlassPos);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gPos), gl.STATIC_DRAW);
    bufGlassNorm = gl.createBuffer();
    gl.bindBuffer(gl.ARRAY_BUFFER, bufGlassNorm);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(gNorm), gl.STATIC_DRAW);
    glassCount = gPos.length / 3;
  }

  function initGL() {
    if (!gl) return;
    progCube = createProgram(
      `attribute vec3 aPos;
       attribute vec3 aNorm;
       attribute vec3 aCol;
       uniform mat4 uView;
       uniform mat4 uProj;
       varying vec3 vNormCam;
       varying vec3 vCol;
       void main() {
         vec4 pCam = uView * vec4(aPos, 1.0);
         vNormCam = mat3(uView) * aNorm;
         vCol = aCol;
         gl_Position = uProj * pCam;
       }`,
      `precision mediump float;
       varying vec3 vNormCam;
       varying vec3 vCol;
       uniform float uAlpha;
       void main() {
         vec3 N = normalize(vNormCam);
         if (!gl_FrontFacing) N = -N;
         vec3 L1 = normalize(vec3(0.48, 0.72, 0.62));
         vec3 L2 = normalize(vec3(-0.65, -0.35, 0.55));
         float d1 = max(0.0, dot(N, L1));
         float d2 = max(0.0, dot(N, L2));
         float spec = pow(max(0.0, dot(N, normalize(L1 + vec3(0.0, 0.0, 1.0)))), 24.0) * 0.18;
         vec3 lit = vCol * (0.36 + 0.58 * d1 + 0.22 * d2) + vec3(spec);
         gl_FragColor = vec4(lit, uAlpha);
       }`
    );

    progLine = createProgram(
      `attribute vec3 aPos;
       uniform mat4 uView;
       uniform mat4 uProj;
       void main() {
         gl_Position = uProj * uView * vec4(aPos, 1.0);
       }`,
      `precision mediump float;
       uniform vec4 uColor;
       void main() {
         gl_FragColor = uColor;
       }`
    );

    progGlass = createProgram(
      `attribute vec3 aPos;
       attribute vec3 aNorm;
       uniform mat4 uView;
       uniform mat4 uProj;
       varying vec3 vNormCam;
       varying vec3 vPosCam;
       void main() {
         vec4 pCam = uView * vec4(aPos, 1.0);
         vPosCam = pCam.xyz;
         vNormCam = mat3(uView) * aNorm;
         gl_Position = uProj * pCam;
       }`,
      `precision mediump float;
       varying vec3 vNormCam;
       varying vec3 vPosCam;
       void main() {
         vec3 N = normalize(vNormCam);
         vec3 V = normalize(-vPosCam);
         float ndv = abs(dot(N, V));
         float fresnel = pow(1.0 - ndv, 2.8);
         float alpha = 0.03 + 0.34 * fresnel;
         vec3 col = mix(vec3(0.22, 0.74, 0.97), vec3(0.75, 0.91, 1.0), fresnel);
         gl_FragColor = vec4(col, alpha);
       }`
    );

    bufTriPos = gl.createBuffer();
    bufTriNorm = gl.createBuffer();
    bufTriCol = gl.createBuffer();
    bufEdgePos = gl.createBuffer();
    buildSphereGeometry();
  }

  function rebuildMesh() {
    if (!gl) return;
    const p = byN.get(curN);
    if (!p) return;
    const n = p.n;
    const z = p.z;
    const half = 0.5 * p.s;

    const triPos = [];
    const triNorm = [];
    const triCol = [];
    const edgePos = [];

    for (let i = 0; i < n; i++) {
      const cx = z[3 * i] * (1 + explode * 0.75);
      const cy = z[3 * i + 1] * (1 + explode * 0.75);
      const cz = z[3 * i + 2] * (1 + explode * 0.75);
      const R = quatToMat(z[3 * n + 4 * i], z[3 * n + 4 * i + 1], z[3 * n + 4 * i + 2], z[3 * n + 4 * i + 3]);
      const rgb = cubeRgb(R, i);

      const verts = new Array(8);
      for (let k = 0; k < 8; k++) {
        const sx = CORNERS[k][0] * half;
        const sy = CORNERS[k][1] * half;
        const sz = CORNERS[k][2] * half;
        verts[k] = [
          cx + R[0][0] * sx + R[0][1] * sy + R[0][2] * sz,
          cy + R[1][0] * sx + R[1][1] * sy + R[1][2] * sz,
          cz + R[2][0] * sx + R[2][1] * sy + R[2][2] * sz,
        ];
      }

      for (const face of FACES) {
        const ln = face.n;
        const wn = [
          R[0][0] * ln[0] + R[0][1] * ln[1] + R[0][2] * ln[2],
          R[1][0] * ln[0] + R[1][1] * ln[1] + R[1][2] * ln[2],
          R[2][0] * ln[0] + R[2][1] * ln[1] + R[2][2] * ln[2],
        ];
        const [a, b, c, d] = face.idx;
        for (const vi of [a, b, c, a, c, d]) {
          const v = verts[vi];
          triPos.push(v[0], v[1], v[2]);
          triNorm.push(wn[0], wn[1], wn[2]);
          triCol.push(rgb[0], rgb[1], rgb[2]);
        }
      }

      for (const [e0, e1] of EDGES) {
        const v0 = verts[e0], v1 = verts[e1];
        edgePos.push(v0[0], v0[1], v0[2], v1[0], v1[1], v1[2]);
      }
    }

    gl.bindBuffer(gl.ARRAY_BUFFER, bufTriPos);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(triPos), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufTriNorm);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(triNorm), gl.DYNAMIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufTriCol);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(triCol), gl.DYNAMIC_DRAW);
    triCount = triPos.length / 3;

    gl.bindBuffer(gl.ARRAY_BUFFER, bufEdgePos);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(edgePos), gl.DYNAMIC_DRAW);
    edgeCount = edgePos.length / 3;
  }

  function render() {
    if (!gl || !triCount) return;
    gl.viewport(0, 0, canvas.width, canvas.height);
    gl.clearColor(0, 0, 0, 0);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

    const aspect = canvas.width / canvas.height;
    const proj = mat4Perspective(0.68, aspect, 0.1, 30.0);
    const view = mat4View(yaw, pitch, 3.65 / zoom);

    gl.enable(gl.DEPTH_TEST);
    gl.depthFunc(gl.LEQUAL);
    gl.enable(gl.BLEND);
    gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);

    // 1. Solid shaded cubes with hardware Z-buffer + polygon offset so crisp edges never Z-fight
    gl.useProgram(progCube);
    gl.uniformMatrix4fv(gl.getUniformLocation(progCube, "uView"), false, view);
    gl.uniformMatrix4fv(gl.getUniformLocation(progCube, "uProj"), false, proj);
    gl.uniform1f(gl.getUniformLocation(progCube, "uAlpha"), opacity);

    const aPos = gl.getAttribLocation(progCube, "aPos");
    const aNorm = gl.getAttribLocation(progCube, "aNorm");
    const aCol = gl.getAttribLocation(progCube, "aCol");

    gl.bindBuffer(gl.ARRAY_BUFFER, bufTriPos);
    gl.enableVertexAttribArray(aPos);
    gl.vertexAttribPointer(aPos, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, bufTriNorm);
    gl.enableVertexAttribArray(aNorm);
    gl.vertexAttribPointer(aNorm, 3, gl.FLOAT, false, 0, 0);

    gl.bindBuffer(gl.ARRAY_BUFFER, bufTriCol);
    gl.enableVertexAttribArray(aCol);
    gl.vertexAttribPointer(aCol, 3, gl.FLOAT, false, 0, 0);

    gl.enable(gl.POLYGON_OFFSET_FILL);
    gl.polygonOffset(1.0, 1.0);
    gl.depthMask(true);
    gl.enable(gl.CULL_FACE);
    gl.cullFace(gl.BACK);
    gl.drawArrays(gl.TRIANGLES, 0, triCount);
    gl.disable(gl.POLYGON_OFFSET_FILL);
    gl.disable(gl.CULL_FACE);

    gl.disableVertexAttribArray(aNorm);
    gl.disableVertexAttribArray(aCol);

    // 2. Crisp dark cube edges (tested against cube Z-buffer!)
    gl.useProgram(progLine);
    gl.uniformMatrix4fv(gl.getUniformLocation(progLine, "uView"), false, view);
    gl.uniformMatrix4fv(gl.getUniformLocation(progLine, "uProj"), false, proj);
    const lPos = gl.getAttribLocation(progLine, "aPos");
    gl.enableVertexAttribArray(lPos);
    gl.bindBuffer(gl.ARRAY_BUFFER, bufEdgePos);
    gl.vertexAttribPointer(lPos, 3, gl.FLOAT, false, 0, 0);
    gl.uniform4f(gl.getUniformLocation(progLine, "uColor"), 0.04, 0.07, 0.13, 0.92);
    gl.drawArrays(gl.LINES, 0, edgeCount);

    // 3. Glass sphere wireframe + Fresnel shell (depth-tested, no depth write!)
    if (showSphere) {
      gl.depthMask(false);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufSphereWire);
      gl.vertexAttribPointer(lPos, 3, gl.FLOAT, false, 0, 0);
      gl.uniform4f(gl.getUniformLocation(progLine, "uColor"), 0.58, 0.72, 0.88, 0.22);
      gl.drawArrays(gl.LINES, 0, sphereWireCount);

      gl.useProgram(progGlass);
      gl.uniformMatrix4fv(gl.getUniformLocation(progGlass, "uView"), false, view);
      gl.uniformMatrix4fv(gl.getUniformLocation(progGlass, "uProj"), false, proj);
      const gPosLoc = gl.getAttribLocation(progGlass, "aPos");
      const gNormLoc = gl.getAttribLocation(progGlass, "aNorm");
      gl.bindBuffer(gl.ARRAY_BUFFER, bufGlassPos);
      gl.enableVertexAttribArray(gPosLoc);
      gl.vertexAttribPointer(gPosLoc, 3, gl.FLOAT, false, 0, 0);
      gl.bindBuffer(gl.ARRAY_BUFFER, bufGlassNorm);
      gl.enableVertexAttribArray(gNormLoc);
      gl.vertexAttribPointer(gNormLoc, 3, gl.FLOAT, false, 0, 0);
      gl.enable(gl.CULL_FACE);
      gl.cullFace(gl.BACK);
      gl.drawArrays(gl.TRIANGLES, 0, glassCount);
      gl.disable(gl.CULL_FACE);
      gl.disableVertexAttribArray(gNormLoc);
      gl.depthMask(true);
    }
  }

  function tick() {
    if (autoSpin && !dragging) yaw += 0.006;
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
    const noteEl = document.getElementById("cNote");
    if (noteEl) {
      if (p.note) {
        noteEl.textContent = p.note;
        noteEl.style.display = "block";
      } else {
        noteEl.style.display = "none";
      }
    }
    document.getElementById("cRadius").textContent = p.radius.toFixed(6);
    document.getElementById("cDiameter").textContent = p.diameter.toFixed(6);
    document.getElementById("cVolume").textContent = p.volume.toFixed(4);
    document.getElementById("cRatio").textContent = `${(p.ratio * 100).toFixed(2)}%`;
    document.getElementById("cSide").textContent = p.s.toFixed(8);
    document.getElementById("cViol").textContent = p.violation <= 0 ? "0.00 (strict)" : p.violation.toExponential(1);

    document.querySelectorAll("#cTableBody tr").forEach(tr => {
      tr.classList.toggle("active-row", Number(tr.dataset.n) === n);
    });
    rebuildMesh();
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

    document.getElementById("cKpiCount").textContent = String(PACKINGS.length);
    document.getElementById("cKpiRange").textContent = `n = ${PACKINGS[0].n} to ${PACKINGS[PACKINGS.length - 1].n}`;
    const peak = PACKINGS.reduce((a, b) => (b.ratio > a.ratio ? b : a), PACKINGS[0]);
    document.getElementById("cKpiPeak").textContent = `${(peak.ratio * 100).toFixed(2)}%`;
    document.getElementById("cKpiPeakN").textContent = `at n = ${peak.n} (R = ${peak.radius.toFixed(4)})`;

    const pills = document.getElementById("cQuickPills");
    pills.innerHTML = "";
    const candidates = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 13, 16, 20, 24, 27, 32, 36].filter(k => byN.has(k));
    for (const k of candidates) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "quick-pill";
      btn.textContent = `n=${k}`;
      btn.addEventListener("click", () => selectN(k));
      pills.appendChild(btn);
    }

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

    selectN(byN.has(8) ? 8 : PACKINGS[PACKINGS.length - 1].n);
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
  document.getElementById("cColorOrient").addEventListener("change", e => { colorByOrient = e.target.checked; rebuildMesh(); });
  document.getElementById("cExplode").addEventListener("input", e => { explode = Number(e.target.value); rebuildMesh(); });
  document.getElementById("cOpacity").addEventListener("input", e => { opacity = Number(e.target.value); });
  document.getElementById("cResetView").addEventListener("click", () => {
    yaw = 0.62; pitch = 0.42; zoom = 1.0; explode = 0;
    document.getElementById("cExplode").value = "0";
    rebuildMesh();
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

  initGL();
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
