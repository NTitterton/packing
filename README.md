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
- **GPU population basin-hopping + symmetry search (`gpu_search.py`, `hexpack/sym.py`)**: runs `jax.vmap`
  batches of 1,024–2,048 packings in parallel on CUDA GPUs (Adam inflation + scaled backtracking L-BFGS +
  `float64` refinement), searches reduced symmetry subspaces (`C6`, `C3`, `C2`, `D1v`, `D1h`, `D2`) before
  lifting to unconstrained basin-hopping, and finishes with single-process `float64` CPU polishing.
- Reported `s` is shrunk by `2 * max violation` so it is numerically strictly feasible.
- Sanity: n=1 gives 3-√3 = 1.26795, n=3 gives √3-1 = 0.73205.

## Usage
```
python3 -m venv .venv && .venv/bin/pip install numpy scipy jax matplotlib optax
.venv/bin/python run.py 11 --seeds 200                              # random multi-start search
.venv/bin/python hop.py 6-20 --walkers 24 --steps 40                # CPU basin-hopping search
.venv/bin/python gpu_search.py 21-30 --sym-batch 1024 --gens 12     # GPU symmetry + basin-hopping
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
| 6 | 0.54887722 | 1.821901 | 8.623856 | 69.5744% | ![6](results/6.png) |
| 7 | 0.53728497 | 1.861210 | 9.000000 | 77.7778% | ![7](results/7.png) |
| 8 | 0.46428769 | 2.153837 | 12.052511 | 66.3762% | ![8](results/8.png) |
| 9 | 0.44801848 | 2.232051 | 12.943748 | 69.5316% | ![9](results/9.png) |
| 10 | 0.43301270 | 2.309401 | 13.856406 | 72.1688% | ![10](results/10.png) |
| 11 | 0.41503398 | 2.409441 | 15.082890 | 72.9303% | ![11](results/11.png) |
| 12 | 0.40926985 | 2.443376 | 15.510735 | 77.3658% | ![12](results/12.png) |
| 13 | 0.38877523 | 2.572180 | 17.189162 | 75.6290% | ![13](results/13.png) |
| 14 | 0.38149353 | 2.621276 | 17.851616 | 78.4243% | ![14](results/14.png) |
| 15 | 0.36315220 | 2.753666 | 19.700377 | 76.1407% | ![15](results/15.png) |
| 16 | 0.35460625 | 2.820029 | 20.661370 | 77.4392% | ![16](results/16.png) |
| 17 | 0.34810951 | 2.872659 | 21.439770 | 79.2919% | ![17](results/17.png) |
| 18 | 0.34222278 | 2.922073 | 22.183704 | 81.1406% | ![18](results/18.png) |
| 19 | 0.34069938 | 2.935139 | 22.382531 | 84.8876% | ![19](results/19.png) |
| 20 | 0.31632762 | 3.161279 | 25.964362 | 77.0287% | ![20](results/20.png) |
| 21 | 0.30904951 | 3.235728 | 27.201683 | 77.2011% | ![21](results/21.png) |
| 22 | 0.30132143 | 3.318715 | 28.614874 | 76.8831% | ![22](results/22.png) |
| 23 | 0.29660267 | 3.371514 | 29.532606 | 77.8800% | ![23](results/23.png) |
| 24 | 0.29269698 | 3.416503 | 30.326019 | 79.1400% | ![24](results/24.png) |
| 25 | 0.28867513 | 3.464102 | 31.176915 | 80.1875% | ![25](results/25.png) |
| 26 | 0.28617316 | 3.494388 | 31.724448 | 81.9557% | ![26](results/26.png) |
| 27 | 0.28398660 | 3.521293 | 32.214856 | 83.8123% | ![27](results/27.png) |
| 28 | 0.27604061 | 3.622655 | 34.096196 | 82.1206% | ![28](results/28.png) |
| 29 | 0.27275136 | 3.666343 | 34.923523 | 83.0386% | ![29](results/29.png) |
| 30 | 0.27030220 | 3.699563 | 35.559260 | 84.3662% | ![30](results/30.png) |
