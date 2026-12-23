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

## 2D Regular Pentagons in a Circle (`results/pent-in-circle/`)

Interactive 2D explorer: **[packing.nicktitterton.com/pentagons.html](https://packing.nicktitterton.com/pentagons.html)**

| n | pentagon side a | circle radius (1/a) | Friedman SOTA | area density | method | picture |
|---:|---:|---:|---:|---:|---|:---:|
| 1 | 1.17557050 | 0.850651 | 0.85065+ | 75.68% | `exact_closed_form` | ![n=1 pentagons in circle](results/pent-in-circle/1.png) |
| 2 | 0.64983939 | 1.538842 | 1.53884+ | 46.25% | `pent_phase1` | ![n=2 pentagons in circle](results/pent-in-circle/2.png) |
| 3 | 0.61803399 | 1.618034 | 1.61803+ | 62.75% | `pent_hybrid_pt` | ![n=3 pentagons in circle](results/pent-in-circle/3.png) |
| 4 | 0.54653306 | 1.829715 | 1.82971+ | 65.43% | `pent_hybrid_pt` | ![n=4 pentagons in circle](results/pent-in-circle/4.png) |
| 5 | 0.49195279 | 2.032715 | 2.03271+ | 66.27% | `pent_phase1` | ![n=5 pentagons in circle](results/pent-in-circle/5.png) |
| 6 | 0.44902798 | 2.227033 | 2.22703+ | 66.25% | `pent_phase1` | ![n=6 pentagons in circle](results/pent-in-circle/6.png) |
| 7 | 0.43578494 | 2.294710 | 2.29470+ | 72.80% | `pent_hybrid_pt` | ![n=7 pentagons in circle](results/pent-in-circle/7.png) |
| 8 | 0.40301777 | 2.481280 | 2.48128+ | 71.16% | `pent_hybrid_pt` | ![n=8 pentagons in circle](results/pent-in-circle/8.png) |
| 9 | 0.37013782 | 2.701696 | 2.70169+ | 67.53% | `pent_phase1` | ![n=9 pentagons in circle](results/pent-in-circle/9.png) |
| 10 | 0.35743908 | 2.797680 | 2.79767+ | 69.97% | `pent_phase1` | ![n=10 pentagons in circle](results/pent-in-circle/10.png) |
| 11 | 0.34462209 | 2.901729 | 2.90171+ | 71.54% | `pent_hybrid_pt` | ![n=11 pentagons in circle](results/pent-in-circle/11.png) |
| 12 | 0.33133559 | 3.018088 | 3.01808+ | 72.15% | `pent_cold_pt` | ![n=12 pentagons in circle](results/pent-in-circle/12.png) |
| 13 | 0.32491460 | 3.077732 | 3.07768+ | 75.16% | `pent_hybrid_pt` | ![n=13 pentagons in circle](results/pent-in-circle/13.png) |
| 14 | 0.30923389 | 3.233798 | 3.23376+ | 73.32% | `pent_hybrid_pt` | ![n=14 pentagons in circle](results/pent-in-circle/14.png) |
| 15 | 0.29950120 | 3.338885 | 3.33877+ | 73.69% | `pent_hybrid_pt` | ![n=15 pentagons in circle](results/pent-in-circle/15.png) |
| 16 | 0.29098781 | 3.436570 | 3.43656+ | 74.19% | `pent_cold_pt` | ![n=16 pentagons in circle](results/pent-in-circle/16.png) |
| 17 | 0.28498601 | 3.508944 | 3.50888+ | 75.61% | `pent_hybrid_pt` | ![n=17 pentagons in circle](results/pent-in-circle/17.png) |
| 18 | 0.27653320 | 3.616202 | 3.61619+ | 75.38% | `pent_hybrid_pt` | ![n=18 pentagons in circle](results/pent-in-circle/18.png) |
| 19 | 0.27233708 | 3.671920 | 3.67189+ | 77.17% | `pent_hybrid_pt` | ![n=19 pentagons in circle](results/pent-in-circle/19.png) |
| 20 | 0.26311873 | 3.800566 | 3.80052+ | 75.83% | `pent_hybrid_pt` | ![n=20 pentagons in circle](results/pent-in-circle/20.png) |
| 21 | 0.25593614 | 3.907225 | 3.90693+ | 75.33% | `pent_hybrid_pt` | ![n=21 pentagons in circle](results/pent-in-circle/21.png) |
| 22 | 0.25013379 | 3.997860 | 3.99780+ | 75.38% | `pent_cold_pt` | ![n=22 pentagons in circle](results/pent-in-circle/22.png) |
| 23 | 0.24557218 | 4.072122 | 4.07193+ | 75.96% | `pent_hybrid_pt` | ![n=23 pentagons in circle](results/pent-in-circle/23.png) |
| 24 | 0.24247595 | 4.124120 | 4.12402+ | 77.28% | `pent_hybrid_pt` | ![n=24 pentagons in circle](results/pent-in-circle/24.png) |
| 25 | 0.23601140 | 4.237083 | 4.23685+ | 76.26% | `pent_cold_pt` | ![n=25 pentagons in circle](results/pent-in-circle/25.png) |
| 26 | 0.23279248 | 4.295671 | 4.29463+ | 77.16% | `pent_cold_pt` | ![n=26 pentagons in circle](results/pent-in-circle/26.png) |
| 27 | 0.22955575 | 4.356240 | 4.35567+ | 77.92% | `pent_cold_pt` | ![n=27 pentagons in circle](results/pent-in-circle/27.png) |
| 28 | 0.22407662 | 4.462759 | 4.46120+ | 76.99% | `pent_cold_pt` | ![n=28 pentagons in circle](results/pent-in-circle/28.png) |
| 29 | 0.22104274 | 4.524012 | 4.52357+ | 77.60% | `pent_cold_pt` | ![n=29 pentagons in circle](results/pent-in-circle/29.png) |
| 30 | 0.21761470 | 4.595278 | 4.59243+ | 77.80% | `pent_cold_pt` | ![n=30 pentagons in circle](results/pent-in-circle/30.png) |
| 31 | 0.21352151 | 4.683369 | 4.68222+ | 77.40% | `pent_cold_pt` | ![n=31 pentagons in circle](results/pent-in-circle/31.png) |
| 32 | 0.21071531 | 4.745740 | 4.74404+ | 77.81% | `pent_cold_pt` | ![n=32 pentagons in circle](results/pent-in-circle/32.png) |
| 33 | 0.20802194 | 4.807185 | 4.80575+ | 78.20% | `pent_hybrid_pt` | ![n=33 pentagons in circle](results/pent-in-circle/33.png) |
| 34 | 0.20532964 | 4.870217 | 4.86846+ | 78.50% | `pent_cold_pt` | ![n=34 pentagons in circle](results/pent-in-circle/34.png) |
| 35 | 0.20301394 | 4.925770 | 4.92490+ | 79.00% | `pent_cold_pt` | ![n=35 pentagons in circle](results/pent-in-circle/35.png) |
| 36 | 0.20019060 | 4.995239 | 4.99359+ | 79.01% | `pent_cold_pt` | ![n=36 pentagons in circle](results/pent-in-circle/36.png) |
| 37 | 0.19740385 | 5.065757 | 5.06453+ | 78.96% | `pent_hybrid_pt` | ![n=37 pentagons in circle](results/pent-in-circle/37.png) |
| 38 | 0.19434417 | 5.145511 | 5.14429+ | 78.60% | `pent_hybrid_pt` | ![n=38 pentagons in circle](results/pent-in-circle/38.png) |
| 39 | 0.19182669 | 5.213039 | 5.21035+ | 78.59% | `pent_cold_pt` | ![n=39 pentagons in circle](results/pent-in-circle/39.png) |
| 40 | 0.19002762 | 5.262393 | 5.26096+ | 79.10% | `pent_hybrid_pt` | ![n=40 pentagons in circle](results/pent-in-circle/40.png) |
| 41 | 0.18761025 | 5.330199 | 5.32725+ | 79.03% | `pent_cold_pt` | ![n=41 pentagons in circle](results/pent-in-circle/41.png) |
| 42 | 0.18538673 | 5.394129 | 5.39028+ | 79.05% | `pent_hybrid_pt` | ![n=42 pentagons in circle](results/pent-in-circle/42.png) |
| 43 | 0.18343976 | 5.451381 | 5.44947+ | 79.24% | `pent_cold_pt` | ![n=43 pentagons in circle](results/pent-in-circle/43.png) |
| 44 | 0.18146798 | 5.510614 | 5.50397+ | 79.35% | `pent_cold_pt` | ![n=44 pentagons in circle](results/pent-in-circle/44.png) |
| 45 | 0.17966376 | 5.565953 | 5.56274+ | 79.55% | `pent_cold_pt` | ![n=45 pentagons in circle](results/pent-in-circle/45.png) |
| 46 | 0.17785890 | 5.622435 | 5.61956+ | 79.69% | `pent_hybrid_pt` | ![n=46 pentagons in circle](results/pent-in-circle/46.png) |
| 47 | 0.17608636 | 5.679032 | 5.67785+ | 79.81% | `pent_hybrid_pt` | ![n=47 pentagons in circle](results/pent-in-circle/47.png) |
| 48 | 0.17414448 | 5.742358 | 5.73547+ | 79.72% | `pent_hybrid_pt` | ![n=48 pentagons in circle](results/pent-in-circle/48.png) |
| 49 | 0.17246896 | 5.798145 | 5.79341+ | 79.82% | `pent_cold_pt` | ![n=49 pentagons in circle](results/pent-in-circle/49.png) |
| 50 | 0.17097727 | 5.848731 | 5.84585+ | 80.05% | `pent_cold_pt` | ![n=50 pentagons in circle](results/pent-in-circle/50.png) |

## 3D Cubes in a Sphere (`results/cu-in-sphere/`)

Interactive 3D WebGL viewer: **[packing.nicktitterton.com/cubes.html](https://packing.nicktitterton.com/cubes.html)**

> **Notable exact crystals & manual intervention:**
> - **`n = 8` (`R = √761/16 ≈ 1.724139`):** Two interlocking axis-aligned 4-cube C-brackets beat the $2\times 2\times 2$ cube ($\sqrt{3} \approx 1.732051$).
> - **`n = 13` (`R = √14/2 ≈ 1.870829`, `47.40%`):** Exact pyritohedral ($T_h$) shell — 1 central cube + 12 outer cubes at cyclic permutations of $(0, \pm\tfrac{1}{2}, \pm 1)$.
> - **`n = 20` (`R = √19/2 ≈ 2.179449`, `manual_aligned_exact`):** *Manual intervention* — Spark's GPU PT found a `14 + 6` solution (`R = 2.179692`) whose bottom 6-cube cap sat in a flat rotational valley around the $y$-axis; manually rotating that cap to align with the other 14 cubes collapses it to the exact all-aligned cuboctahedral crystal (replacing the 3-cube central $\mathbb{Z}^3$ pillar with a shifted 4-cube pillar).

| n | cube side s | sphere radius (1/s) | sphere volume | volume density | method | animation |
|---:|---:|---:|---:|---:|---|:---:|
| 1 | 1.15470054 | 0.866025 | 2.7207 | 36.76% | `exact_closed_form` | ![n=1 cubes in sphere](results/cu-in-sphere/1.gif) |
| 2 | 0.81649658 | 1.224745 | 7.6953 | 25.99% | `cube3d_phase1` | ![n=2 cubes in sphere](results/cu-in-sphere/2.gif) |
| 3 | 0.72354501 | 1.382084 | 11.0584 | 27.13% | `cube3d_phase1` | ![n=3 cubes in sphere](results/cu-in-sphere/3.gif) |
| 4 | 0.67975314 | 1.471122 | 13.3363 | 29.99% | `cube3d_phase1` | ![n=4 cubes in sphere](results/cu-in-sphere/4.gif) |
| 5 | 0.64676167 | 1.546165 | 15.4830 | 32.29% | `cube3d_phase1` | ![n=5 cubes in sphere](results/cu-in-sphere/5.gif) |
| 6 | 0.61459163 | 1.627097 | 18.0438 | 33.25% | `cube3d_pt` | ![n=6 cubes in sphere](results/cu-in-sphere/6.gif) |
| 7 | 0.60302269 | 1.658312 | 19.1024 | 36.64% | `cube3d_pt` | ![n=7 cubes in sphere](results/cu-in-sphere/7.gif) |
| 8 | 0.57999955 | 1.724139 | 21.4687 | 37.26% | `cube3d_pt` | ![n=8 cubes in sphere](results/cu-in-sphere/8.gif) |
| 9 | 0.56455716 | 1.771300 | 23.2790 | 38.66% | `cube3d_pt` | ![n=9 cubes in sphere](results/cu-in-sphere/9.gif) |
| 10 | 0.55231253 | 1.810569 | 24.8619 | 40.22% | `cube3d_pt` | ![n=10 cubes in sphere](results/cu-in-sphere/10.gif) |
| 11 | 0.53452248 | 1.870829 | 27.4278 | 40.11% | `cube3d_pt` | ![n=11 cubes in sphere](results/cu-in-sphere/11.gif) |
| 12 | 0.53452248 | 1.870829 | 27.4278 | 43.75% | `cube3d_pt` | ![n=12 cubes in sphere](results/cu-in-sphere/12.gif) |
| 13 | 0.53452248 | 1.870829 | 27.4278 | 47.40% | `cube3d_pt` | ![n=13 cubes in sphere](results/cu-in-sphere/13.gif) |
| 14 | 0.50265212 | 1.989448 | 32.9827 | 42.45% | `cube3d_pt` | ![n=14 cubes in sphere](results/cu-in-sphere/14.gif) |
| 15 | 0.49187918 | 2.033020 | 35.1976 | 42.62% | `cube3d_pt` | ![n=15 cubes in sphere](results/cu-in-sphere/15.gif) |
| 16 | 0.48507125 | 2.061553 | 36.7005 | 43.60% | `cube3d_phase1` | ![n=16 cubes in sphere](results/cu-in-sphere/16.gif) |
| 17 | 0.47232811 | 2.117172 | 39.7518 | 42.77% | `cube3d_phase1` | ![n=17 cubes in sphere](results/cu-in-sphere/17.gif) |
| 18 | 0.47016880 | 2.126896 | 40.3021 | 44.66% | `cube3d_pt` | ![n=18 cubes in sphere](results/cu-in-sphere/18.gif) |
| 19 | 0.46488362 | 2.151076 | 41.6923 | 45.57% | `cube3d_pt` | ![n=19 cubes in sphere](results/cu-in-sphere/19.gif) |
| 20 | 0.45883147 | 2.179449 | 43.3640 | 46.12% | `manual_aligned_exact` | ![n=20 cubes in sphere](results/cu-in-sphere/20.gif) |
| 21 | 0.45256372 | 2.209634 | 45.1907 | 46.47% | `cube3d_pt` | ![n=21 cubes in sphere](results/cu-in-sphere/21.gif) |
| 22 | 0.44775692 | 2.233355 | 46.6618 | 47.15% | `cube3d_pt` | ![n=22 cubes in sphere](results/cu-in-sphere/22.gif) |
| 23 | 0.44264470 | 2.259148 | 48.2973 | 47.62% | `cube3d_pt` | ![n=23 cubes in sphere](results/cu-in-sphere/23.gif) |
| 24 | 0.43642586 | 2.291340 | 50.3915 | 47.63% | `cube3d_pt` | ![n=24 cubes in sphere](results/cu-in-sphere/24.gif) |
| 25 | 0.43457779 | 2.301084 | 51.0371 | 48.98% | `cube3d_pt` | ![n=25 cubes in sphere](results/cu-in-sphere/25.gif) |
| 26 | 0.42885289 | 2.331802 | 53.1084 | 48.96% | `cube3d_pt` | ![n=26 cubes in sphere](results/cu-in-sphere/26.gif) |
| 27 | 0.42275467 | 2.365438 | 55.4400 | 48.70% | `cube3d_pt` | ![n=27 cubes in sphere](results/cu-in-sphere/27.gif) |
| 28 | 0.41875507 | 2.388031 | 57.0438 | 49.09% | `cube3d_pt` | ![n=28 cubes in sphere](results/cu-in-sphere/28.gif) |
| 29 | 0.41502195 | 2.409511 | 58.5970 | 49.49% | `cube3d_pt` | ![n=29 cubes in sphere](results/cu-in-sphere/29.gif) |
| 30 | 0.41137538 | 2.430870 | 60.1691 | 49.86% | `cube3d_pt` | ![n=30 cubes in sphere](results/cu-in-sphere/30.gif) |
| 31 | 0.40970363 | 2.440789 | 60.9087 | 50.90% | `cube3d_pt` | ![n=31 cubes in sphere](results/cu-in-sphere/31.gif) |
| 32 | 0.40820831 | 2.449730 | 61.5805 | 51.96% | `cube3d_pt` | ![n=32 cubes in sphere](results/cu-in-sphere/32.gif) |
| 33 | 0.40173396 | 2.489210 | 64.6060 | 51.08% | `cube3d_pt` | ![n=33 cubes in sphere](results/cu-in-sphere/33.gif) |
| 34 | 0.39810177 | 2.511921 | 66.3906 | 51.21% | `cube3d_pt` | ![n=34 cubes in sphere](results/cu-in-sphere/34.gif) |
| 35 | 0.39531654 | 2.529618 | 67.8037 | 51.62% | `cube3d_pt` | ![n=35 cubes in sphere](results/cu-in-sphere/35.gif) |
| 36 | 0.39246932 | 2.547970 | 69.2901 | 51.96% | `cube3d_pt` | ![n=36 cubes in sphere](results/cu-in-sphere/36.gif) |

## 2D Squares in a Regular Hexagon (`results/sq-in-hex/`)

| n | square side s | hex side (1/s) | hex area | packing ratio (n/area) | picture |
|---:|---:|---:|---:|---:|:---:|
| 1 | 1.26794919 | 0.788675 | 1.616025 | 61.8802% | ![1](results/sq-in-hex/1.png) |
| 2 | 0.86602540 | 1.154701 | 3.464102 | 57.7350% | ![2](results/sq-in-hex/2.png) |
| 3 | 0.73205081 | 1.366025 | 4.848076 | 61.8802% | ![3](results/sq-in-hex/3.png) |
| 4 | 0.65803701 | 1.519671 | 6.000000 | 66.6667% | ![4](results/sq-in-hex/4.png) |
| 5 | 0.57735027 | 1.732051 | 7.794229 | 64.1500% | ![5](results/sq-in-hex/5.png) |
| 6 | 0.54887722 | 1.821901 | 8.623855 | 69.5745% | ![6](results/sq-in-hex/6.png) |
| 7 | 0.53728497 | 1.861210 | 9.000000 | 77.7778% | ![7](results/sq-in-hex/7.png) |
| 8 | 0.46428772 | 2.153837 | 12.052510 | 66.3762% | ![8](results/sq-in-hex/8.png) |
| 9 | 0.44801848 | 2.232051 | 12.943748 | 69.5316% | ![9](results/sq-in-hex/9.png) |
| 10 | 0.43301270 | 2.309401 | 13.856406 | 72.1688% | ![10](results/sq-in-hex/10.png) |
| 11 | 0.41503398 | 2.409441 | 15.082890 | 72.9303% | ![11](results/sq-in-hex/11.png) |
| 12 | 0.40926985 | 2.443376 | 15.510735 | 77.3658% | ![12](results/sq-in-hex/12.png) |
| 13 | 0.38878403 | 2.572122 | 17.188384 | 75.6325% | ![13](results/sq-in-hex/13.png) |
| 14 | 0.38149488 | 2.621267 | 17.851489 | 78.4248% | ![14](results/sq-in-hex/14.png) |
| 15 | 0.36315520 | 2.753644 | 19.700051 | 76.1419% | ![15](results/sq-in-hex/15.png) |
| 16 | 0.35460640 | 2.820028 | 20.661352 | 77.4393% | ![16](results/sq-in-hex/16.png) |
| 17 | 0.34811067 | 2.872650 | 21.439627 | 79.2924% | ![17](results/sq-in-hex/17.png) |
| 18 | 0.34233751 | 2.921094 | 22.168837 | 81.1951% | ![18](results/sq-in-hex/18.png) |
| 19 | 0.34070549 | 2.935086 | 22.381729 | 84.8907% | ![19](results/sq-in-hex/19.png) |
| 20 | 0.31633290 | 3.161227 | 25.963496 | 77.0312% | ![20](results/sq-in-hex/20.png) |
| 21 | 0.30913695 | 3.234812 | 27.186296 | 77.2448% | ![21](results/sq-in-hex/21.png) |
| 22 | 0.30168209 | 3.314748 | 28.546498 | 77.0672% | ![22](results/sq-in-hex/22.png) |
| 23 | 0.29725133 | 3.364157 | 29.403855 | 78.2210% | ![23](results/sq-in-hex/23.png) |
| 24 | 0.29387920 | 3.402759 | 30.082519 | 79.7806% | ![24](results/sq-in-hex/24.png) |
| 25 | 0.28867513 | 3.464102 | 31.176915 | 80.1875% | ![25](results/sq-in-hex/25.png) |
| 26 | 0.28620666 | 3.493979 | 31.717023 | 81.9749% | ![26](results/sq-in-hex/26.png) |
| 27 | 0.28403233 | 3.520726 | 32.204483 | 83.8393% | ![27](results/sq-in-hex/27.png) |
| 28 | 0.27625814 | 3.619803 | 34.042521 | 82.2501% | ![28](results/sq-in-hex/28.png) |
| 29 | 0.27289901 | 3.664359 | 34.885743 | 83.1285% | ![29](results/sq-in-hex/29.png) |
| 30 | 0.27059430 | 3.695569 | 35.482532 | 84.5486% | ![30](results/sq-in-hex/30.png) |
| 31 | 0.26437325 | 3.782531 | 37.172080 | 83.3959% | ![31](results/sq-in-hex/31.png) |
| 32 | 0.26026585 | 3.842225 | 38.354606 | 83.4320% | ![32](results/sq-in-hex/32.png) |
| 33 | 0.25864242 | 3.866342 | 38.837600 | 84.9692% | ![33](results/sq-in-hex/33.png) |
| 34 | 0.25518700 | 3.918695 | 39.896499 | 85.2205% | ![34](results/sq-in-hex/34.png) |
| 35 | 0.25112506 | 3.982080 | 41.197586 | 84.9564% | ![35](results/sq-in-hex/35.png) |
| 36 | 0.24872685 | 4.020475 | 41.995867 | 85.7227% | ![36](results/sq-in-hex/36.png) |
| 37 | 0.24743583 | 4.041452 | 42.435245 | 87.1917% | ![37](results/sq-in-hex/37.png) |
| 38 | 0.23912750 | 4.181869 | 45.435240 | 83.6355% | ![38](results/sq-in-hex/38.png) |
| 39 | 0.23535119 | 4.248969 | 46.904994 | 83.1468% | ![39](results/sq-in-hex/39.png) |
| 40 | 0.23246326 | 4.301755 | 48.077649 | 83.1987% | ![40](results/sq-in-hex/40.png) |
| 41 | 0.22948932 | 4.357501 | 49.331797 | 83.1107% | ![41](results/sq-in-hex/41.png) |
| 42 | 0.22753510 | 4.394926 | 50.182822 | 83.6940% | ![42](results/sq-in-hex/42.png) |
| 43 | 0.22560179 | 4.432589 | 51.046599 | 84.2368% | ![43](results/sq-in-hex/43.png) |
| 44 | 0.22346031 | 4.475068 | 52.029675 | 84.5671% | ![44](results/sq-in-hex/44.png) |
| 45 | 0.22075827 | 4.529842 | 53.311136 | 84.4101% | ![45](results/sq-in-hex/45.png) |
| 46 | 0.21875659 | 4.571291 | 54.291221 | 84.7282% | ![46](results/sq-in-hex/46.png) |
| 47 | 0.21797647 | 4.587651 | 54.680521 | 85.9538% | ![47](results/sq-in-hex/47.png) |
| 48 | 0.21748197 | 4.598082 | 54.929465 | 87.3848% | ![48](results/sq-in-hex/48.png) |
| 49 | 0.21421074 | 4.668300 | 56.619941 | 86.5419% | ![49](results/sq-in-hex/49.png) |
| 50 | 0.21243291 | 4.707369 | 57.571601 | 86.8484% | ![50](results/sq-in-hex/50.png) |
| 51 | 0.21038089 | 4.753283 | 58.700162 | 86.8822% | ![51](results/sq-in-hex/51.png) |
| 52 | 0.20968574 | 4.769041 | 59.090012 | 88.0013% | ![52](results/sq-in-hex/52.png) |
| 53 | 0.20649311 | 4.842777 | 60.931345 | 86.9831% | ![53](results/sq-in-hex/53.png) |
| 54 | 0.20550580 | 4.866043 | 61.518214 | 87.7789% | ![54](results/sq-in-hex/54.png) |
| 55 | 0.20341866 | 4.915970 | 62.787086 | 87.5976% | ![55](results/sq-in-hex/55.png) |
| 56 | 0.20213915 | 4.947087 | 63.584462 | 88.0718% | ![56](results/sq-in-hex/56.png) |
| 57 | 0.20096619 | 4.975961 | 64.328867 | 88.6072% | ![57](results/sq-in-hex/57.png) |
| 58 | 0.19835555 | 5.041452 | 66.033323 | 87.8344% | ![58](results/sq-in-hex/58.png) |
| 59 | 0.19615242 | 5.098076 | 67.524991 | 87.3751% | ![59](results/sq-in-hex/59.png) |
| 60 | 0.19615242 | 5.098076 | 67.524991 | 88.8560% | ![60](results/sq-in-hex/60.png) |
| 61 | 0.19422848 | 5.148576 | 68.869364 | 88.5735% | ![61](results/sq-in-hex/61.png) |
| 62 | 0.19226450 | 5.201168 | 70.283547 | 88.2141% | ![62](results/sq-in-hex/62.png) |
| 63 | 0.19001566 | 5.262724 | 71.957009 | 87.5523% | ![63](results/sq-in-hex/63.png) |
| 64 | 0.18673457 | 5.355195 | 74.507922 | 85.8969% | ![64](results/sq-in-hex/64.png) |
| 65 | 0.18617829 | 5.371196 | 74.953828 | 86.7201% | ![65](results/sq-in-hex/65.png) |
| 66 | 0.18397963 | 5.435384 | 76.756013 | 85.9867% | ![66](results/sq-in-hex/66.png) |
| 67 | 0.18293580 | 5.466399 | 77.634448 | 86.3019% | ![67](results/sq-in-hex/67.png) |
| 68 | 0.18188547 | 5.497965 | 78.533670 | 86.5871% | ![68](results/sq-in-hex/68.png) |
| 69 | 0.18077938 | 5.531604 | 79.497616 | 86.7951% | ![69](results/sq-in-hex/69.png) |
| 70 | 0.17967442 | 5.565623 | 80.478412 | 86.9798% | ![70](results/sq-in-hex/70.png) |
| 71 | 0.17811852 | 5.614239 | 81.890539 | 86.7011% | ![71](results/sq-in-hex/71.png) |
| 72 | 0.17762456 | 5.629852 | 82.346633 | 87.4353% | ![72](results/sq-in-hex/72.png) |
| 73 | 0.17619719 | 5.675460 | 83.686219 | 87.2306% | ![73](results/sq-in-hex/73.png) |
| 74 | 0.17618537 | 5.675840 | 83.697444 | 88.4137% | ![74](results/sq-in-hex/74.png) |
| 75 | 0.17590511 | 5.684883 | 83.964360 | 89.3236% | ![75](results/sq-in-hex/75.png) |
| 76 | 0.17396545 | 5.748268 | 85.847153 | 88.5294% | ![76](results/sq-in-hex/76.png) |
| 77 | 0.17230531 | 5.803652 | 87.509373 | 87.9906% | ![77](results/sq-in-hex/77.png) |
| 78 | 0.17127268 | 5.838643 | 88.567772 | 88.0682% | ![78](results/sq-in-hex/78.png) |
| 79 | 0.17067319 | 5.859151 | 89.191047 | 88.5739% | ![79](results/sq-in-hex/79.png) |
| 80 | 0.17034050 | 5.870594 | 89.539783 | 89.3458% | ![80](results/sq-in-hex/80.png) |
| 81 | 0.16999307 | 5.882593 | 89.906163 | 90.0939% | ![81](results/sq-in-hex/81.png) |
| 82 | 0.16983739 | 5.887985 | 90.071059 | 91.0392% | ![82](results/sq-in-hex/82.png) |
| 83 | 0.16818938 | 5.945678 | 91.844833 | 90.3698% | ![83](results/sq-in-hex/83.png) |
| 84 | 0.16725118 | 5.979031 | 92.878144 | 90.4411% | ![84](results/sq-in-hex/84.png) |
| 85 | 0.16566524 | 6.036269 | 94.664921 | 89.7904% | ![85](results/sq-in-hex/85.png) |
| 86 | 0.16391691 | 6.100652 | 96.695083 | 88.9394% | ![86](results/sq-in-hex/86.png) |
| 87 | 0.16262163 | 6.149243 | 98.241563 | 88.5572% | ![87](results/sq-in-hex/87.png) |
| 88 | 0.16202064 | 6.172053 | 98.971739 | 88.9143% | ![88](results/sq-in-hex/88.png) |
| 89 | 0.16192414 | 6.175732 | 99.089744 | 89.8176% | ![89](results/sq-in-hex/89.png) |
| 90 | 0.16186511 | 6.177984 | 99.162023 | 90.7606% | ![90](results/sq-in-hex/90.png) |
| 91 | 0.16003951 | 6.248457 | 101.437243 | 89.7106% | ![91](results/sq-in-hex/91.png) |
| 92 | 0.15961421 | 6.265106 | 101.978539 | 90.2151% | ![92](results/sq-in-hex/92.png) |
| 93 | 0.15763185 | 6.343896 | 104.559604 | 88.9445% | ![93](results/sq-in-hex/93.png) |
| 94 | 0.15664075 | 6.384035 | 105.886932 | 88.7739% | ![94](results/sq-in-hex/94.png) |
| 95 | 0.15630070 | 6.397924 | 106.348174 | 89.3292% | ![95](results/sq-in-hex/95.png) |
| 96 | 0.15519031 | 6.443701 | 107.875466 | 88.9915% | ![96](results/sq-in-hex/96.png) |
| 97 | 0.15430657 | 6.480606 | 109.114654 | 88.8973% | ![97](results/sq-in-hex/97.png) |
| 98 | 0.15339817 | 6.518983 | 110.410795 | 88.7594% | ![98](results/sq-in-hex/98.png) |
| 99 | 0.15254990 | 6.555232 | 111.642106 | 88.6762% | ![99](results/sq-in-hex/99.png) |
| 100 | 0.15234245 | 6.564159 | 111.946368 | 89.3285% | ![100](results/sq-in-hex/100.png) |
