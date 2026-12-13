# hexpack

Search for dense packings of `n` congruent squares (free rotation) in a regular hexagon of side `1`, covering **`n = 1–100`** with strict numerical feasibility (`max violation ≤ 1e-12`).

Goal: maximize the square side `s` (equivalently, minimize the unit-square hexagon side `1/s` and maximize the packing ratio `n / hex_area`).

🌐 **Live interactive atlas, explainer video, and Draw-Your-Own-Shape packer:** **[packing.nicktitterton.com](https://packing.nicktitterton.com)**  
🔬 **Deep-dive loss-landscape explorer & SOTA hunt (`n = 45`):** **[packing.nicktitterton.com/n45.html](https://packing.nicktitterton.com/n45.html)**

## Highlights
- **Complete certified atlas for `n = 1–100`** (all verified strictly non-overlapping via `certify()`).
- **6 packings above 90% density**, peaking at **`n = 82` (`91.04%`, `1/s = 5.887985`)**, with asymptotic behavior `1 - Θ(n^{-1/2})` governed by perimeter waste.
- **SOTA benchmarks (`n ≤ 50` vs. Erich Friedman's archive):** **45 / 50 (`90%`)** within `0.05%` of known SOTA (**21 / 50** exact ties, including `n = 20, 24, 33, 37, 48`), with every `n ≤ 50` within `0.17%` and `n = 45` within `+0.0093%` (`4.529842` vs `4.52942`).
- **Interactive web site (`web/`, `scripts/build_site.py`, `scripts/render_video.py`):**
  - 2m14s 1080p animated STIX-LaTeX explainer video (`web/video/hexpack_n27.mp4`).
  - Browser-native **Draw Your Own Shape** polygon SDF packer (`web/playground.js`).
  - Exact `D_6` Hungarian optimal-transport 2D MDS basin map & 135-D SAT energy slices for `n = 45` (`web/n45.html`).

## Method
- **Variables & Differentiable Geometry (`hexpack/core.py`):** center `(x_i, y_i)` and angle `θ_i` of each square plus common side `s`. Pairwise overlap is measured by exact 4-axis SAT penetration depth; hexagon containment by support-function violation on the 6 edge normals. JAX provides exact gradients and `vmap` GPU parallelism.
- **Stage 0 — Multi-Start Inflation & Basin-Hopping (`run.py`, `hop.py`, `gpu_search.py`, `hexpack/sym.py`):**
  - Smooth inflation minimizing `-s + μ · penalty` via L-BFGS / Adam as `μ` ramps `10 → 1e10`, plus reduced symmetry-subspace optimization (`C6`, `C3`, `C2`, `D1v`, `D1h`, `D2`) and circle-to-square homotopy.
- **4-Stage SOTA Pipeline (`sweep_sota_4.py`, `crystallize_sota.py`, `anneal_sota.py`, `surgery_45.py`):**
  1. **Slow Tetratic Crystallization + Constructive Blueprints:** grows low-defect multi-domain crystals from scratch by slowly ramping `s` under a soft-core potential (`640+` GPU chains) alongside constructive row/strip/vortex & `C2`/`C3`/`C6`/`D1`/`D2` symmetry blueprints.
  2. **Hybrid Fixed-`s` GPU Parallel Tempering:** locks `s` slightly tighter than the current record (`~0.8%` squeeze) and runs a 640-chain replica-exchange temperature ladder with block slides, angle flips, vacancy teleports, and periodic GPU + `float64` SciPy Augmented Lagrangian unlocks.
  3. **Cold-Start Fixed-`s` GPU Parallel Tempering:** runs a second independent 640-chain PT ladder seeded purely from Stage 1's fresh crystals and blueprints to escape incumbent topological traps.
  4. **Phase 3 Surgical Bottleneck Polish:** identifies the highest-stress bottleneck squares and local clusters in the champion packing, performs targeted sub-cluster melts/rotations/re-packings, and finishes with exact `float64` Augmented Lagrangian polishing (`alm_polish`).
- **Strict Certification:** every saved `s` is shrunk by `2 × max_violation` so the final geometry is numerically strictly feasible (`violation ≤ 1e-12`).
- **Sanity checks:** `n = 1 → 3 - √3 ≈ 1.26795`, `n = 3 → √3 - 1 ≈ 0.73205`, `n = 25 → 1/(2√3)`, `n = 27 → 6/(9 + 7√3)`.

## Usage
```bash
python3 -m venv .venv && .venv/bin/pip install numpy scipy jax matplotlib optax
.venv/bin/python run.py 11 --seeds 200                                 # CPU random multi-start search
.venv/bin/python hop.py 6-20 --walkers 24 --steps 40                   # CPU basin-hopping search
.venv/bin/python gpu_search.py 21-35 --sym-batch 1536 --gens 14        # GPU symmetry + basin-hopping + ALM
.venv/bin/python sweep_sota_4.py 58 --ultra-sym --chains 640           # Full 4-stage GPU SOTA pipeline
.venv/bin/python polish_all.py --iters 24                              # Augmented Lagrangian polish on results/*.json
.venv/bin/python report.py --redraw                                    # Redraw PNGs & rebuild README.md
.venv/bin/python scripts/build_site.py                                 # Build static site in dist/
```
