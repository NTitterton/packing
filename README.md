# hexpack

Search for dense packings of `n` congruent squares (free rotation) in a regular hexagon of side 1.
Goal: maximize the square side `s` (equivalently, minimize the unit-square hexagon side `1/s` and maximize packing ratio `n / hex_area`).

## Method
- Variables: centre and angle of each square, plus the common side `s`.
- Overlap measured by SAT penetration depth (min over the 4 separating axes); hexagon containment by
  support-function violation on the 6 edge normals. Penalty is squared; JAX gives exact gradients.
- **Inflation from random starts (`run.py`)**: minimize `-s + mu * penalty` with L-BFGS, ramping `mu` 10 → 1e9.
  Low `mu` lets squares slide through each other, high `mu` hardens them into a jammed packing.
- **Basin-hopping (`hop.py`)**: parallel Metropolis walkers starting from the current best, `(n-1)` gap-insertions,
  `(n+1)` deletions, tilted square lattices, and symmetric (`C2`/`C3`/`C6`/mirror) seeds. Perturbation moves
  include local cluster shakes, global shakes, teleporting squares into the largest empty gaps, angle rotations,
  and swaps, with fast screening (`mu` up to 3e5) and high-precision polishing (`mu` up to 1e10).
- **GPU population basin-hopping + symmetry + ALM (`gpu_search.py`, `hexpack/sym.py`, `polish_all.py`)**:
  runs `jax.vmap` batches of 1,024–2,048 packings in parallel on CUDA GPUs (Adam inflation + `1/μ`-scaled
  backtracking L-BFGS + `float64` refinement), searches reduced symmetry subspaces (`C6`, `C3`, `C2`, `D1v`,
  `D1h`, `D2`) and circle-to-square rounding homotopy before lifting to unconstrained basin-hopping with
  stress-directed bottleneck kicks and geometric half-space crossover, and finishes with exact `float64`
  Augmented Lagrangian polishing (`alm_polish`).
- Reported `s` is shrunk by `2 * max violation` so it is numerically strictly feasible.
- Sanity: n=1 gives 3-√3 = 1.26795, n=3 gives √3-1 = 0.73205, n=25 gives 1/(2√3), n=27 gives 6/(9+7√3).

## Usage
```
python3 -m venv .venv && .venv/bin/pip install numpy scipy jax matplotlib optax
.venv/bin/python run.py 11 --seeds 200                              # random multi-start search
.venv/bin/python hop.py 6-20 --walkers 24 --steps 40                # CPU basin-hopping search
.venv/bin/python gpu_search.py 21-35 --sym-batch 1536 --gens 14     # GPU symmetry + basin-hopping + ALM
.venv/bin/python polish_all.py --iters 24                           # Augmented Lagrangian polish on results/*.json
.venv/bin/python report.py --redraw                                 # redraw PNGs & rebuild README
```

## Best results found

| n | square side s | hex side (1/s) | hex area | packing ratio (n/area) | picture |
|---:|---:|---:|---:|---:|:---:|
| 1 | 1.26794919 | 0.788675 | 1.616025 | 61.8802% | ![1](results/1.png) |
| 2 | 0.86602540 | 1.154701 | 3.464102 | 57.7350% | ![2](results/2.png) |
| 3 | 0.73205081 | 1.366025 | 4.848076 | 61.8802% | ![3](results/3.png) |
| 4 | 0.65803701 | 1.519671 | 6.000000 | 66.6667% | ![4](results/4.png) |
| 5 | 0.57735027 | 1.732051 | 7.794229 | 64.1500% | ![5](results/5.png) |
| 6 | 0.54887722 | 1.821901 | 8.623855 | 69.5745% | ![6](results/6.png) |
| 7 | 0.53728497 | 1.861210 | 9.000000 | 77.7778% | ![7](results/7.png) |
| 8 | 0.46428772 | 2.153837 | 12.052510 | 66.3762% | ![8](results/8.png) |
| 9 | 0.44801848 | 2.232051 | 12.943748 | 69.5316% | ![9](results/9.png) |
| 10 | 0.43301270 | 2.309401 | 13.856406 | 72.1688% | ![10](results/10.png) |
| 11 | 0.41503398 | 2.409441 | 15.082890 | 72.9303% | ![11](results/11.png) |
| 12 | 0.40926985 | 2.443376 | 15.510735 | 77.3658% | ![12](results/12.png) |
| 13 | 0.38878203 | 2.572135 | 17.188561 | 75.6317% | ![13](results/13.png) |
| 14 | 0.38149361 | 2.621276 | 17.851608 | 78.4243% | ![14](results/14.png) |
| 15 | 0.36315445 | 2.753649 | 19.700133 | 76.1416% | ![15](results/15.png) |
| 16 | 0.35460626 | 2.820029 | 20.661369 | 77.4392% | ![16](results/16.png) |
| 17 | 0.34811063 | 2.872650 | 21.439631 | 79.2924% | ![17](results/17.png) |
| 18 | 0.34233387 | 2.921125 | 22.169309 | 81.1933% | ![18](results/18.png) |
| 19 | 0.34070373 | 2.935101 | 22.381959 | 84.8898% | ![19](results/19.png) |
| 20 | 0.31632764 | 3.161279 | 25.964359 | 77.0287% | ![20](results/20.png) |
| 21 | 0.30913695 | 3.234812 | 27.186296 | 77.2448% | ![21](results/21.png) |
| 22 | 0.30133755 | 3.318538 | 28.611813 | 76.8913% | ![22](results/22.png) |
| 23 | 0.29678750 | 3.369414 | 29.495833 | 77.9771% | ![23](results/23.png) |
| 24 | 0.29280579 | 3.415233 | 30.303485 | 79.1988% | ![24](results/24.png) |
| 25 | 0.28867513 | 3.464102 | 31.176915 | 80.1875% | ![25](results/25.png) |
| 26 | 0.28620628 | 3.493983 | 31.717106 | 81.9747% | ![26](results/26.png) |
| 27 | 0.28403233 | 3.520726 | 32.204483 | 83.8393% | ![27](results/27.png) |
| 28 | 0.27625808 | 3.619804 | 34.042536 | 82.2500% | ![28](results/28.png) |
| 29 | 0.27287868 | 3.664632 | 34.890940 | 83.1161% | ![29](results/29.png) |
| 30 | 0.27037230 | 3.698604 | 35.540825 | 84.4100% | ![30](results/30.png) |
| 31 | 0.26437250 | 3.782542 | 37.172292 | 83.3954% | ![31](results/31.png) |
| 32 | 0.26002802 | 3.845739 | 38.424797 | 83.2796% | ![32](results/32.png) |
| 33 | 0.25862845 | 3.866551 | 38.841796 | 84.9600% | ![33](results/33.png) |
| 34 | 0.25503268 | 3.921066 | 39.944797 | 85.1175% | ![34](results/34.png) |
| 35 | 0.25043663 | 3.993026 | 41.424396 | 84.4913% | ![35](results/35.png) |
