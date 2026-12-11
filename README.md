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
| 36 | 0.24872627 | 4.020484 | 41.996061 | 85.7223% | ![36](results/36.png) |
| 37 | 0.24743583 | 4.041452 | 42.435245 | 87.1917% | ![37](results/37.png) |
| 38 | 0.23901892 | 4.183769 | 45.476529 | 83.5596% | ![38](results/38.png) |
| 39 | 0.23503876 | 4.254617 | 47.029777 | 82.9262% | ![39](results/39.png) |
| 40 | 0.23219519 | 4.306721 | 48.188726 | 83.0070% | ![40](results/40.png) |
| 41 | 0.22900724 | 4.366674 | 49.539710 | 82.7619% | ![41](results/41.png) |
| 42 | 0.22646536 | 4.415686 | 50.658035 | 82.9089% | ![42](results/42.png) |
| 43 | 0.22466734 | 4.451025 | 51.472113 | 83.5404% | ![43](results/43.png) |
| 44 | 0.22221160 | 4.500215 | 52.616072 | 83.6246% | ![44](results/44.png) |
| 45 | 0.22064847 | 4.532096 | 53.364208 | 84.3262% | ![45](results/45.png) |
| 46 | 0.21814454 | 4.584117 | 54.596299 | 84.2548% | ![46](results/46.png) |
| 47 | 0.21797328 | 4.587718 | 54.682123 | 85.9513% | ![47](results/47.png) |
| 48 | 0.21747843 | 4.598157 | 54.931252 | 87.3820% | ![48](results/48.png) |
| 49 | 0.21396912 | 4.673572 | 56.747884 | 86.3468% | ![49](results/49.png) |
| 50 | 0.21184216 | 4.720496 | 57.893139 | 86.3660% | ![50](results/50.png) |
| 51 | 0.21038089 | 4.753283 | 58.700162 | 86.8822% | ![51](results/51.png) |
| 52 | 0.20968574 | 4.769041 | 59.090012 | 88.0013% | ![52](results/52.png) |
| 53 | 0.20649311 | 4.842777 | 60.931345 | 86.9831% | ![53](results/53.png) |
| 54 | 0.20550580 | 4.866043 | 61.518214 | 87.7789% | ![54](results/54.png) |
| 55 | 0.20341866 | 4.915970 | 62.787086 | 87.5976% | ![55](results/55.png) |
| 56 | 0.20213915 | 4.947087 | 63.584462 | 88.0718% | ![56](results/56.png) |
| 57 | 0.20096619 | 4.975961 | 64.328867 | 88.6072% | ![57](results/57.png) |
| 58 | 0.19749110 | 5.063519 | 66.612668 | 87.0705% | ![58](results/58.png) |
| 59 | 0.19615242 | 5.098076 | 67.524991 | 87.3751% | ![59](results/59.png) |
| 60 | 0.19615242 | 5.098076 | 67.524991 | 88.8560% | ![60](results/60.png) |
| 61 | 0.19418143 | 5.149823 | 68.902739 | 88.5306% | ![61](results/61.png) |
| 62 | 0.19226245 | 5.201224 | 70.285049 | 88.2122% | ![62](results/62.png) |
| 63 | 0.18998053 | 5.263697 | 71.983619 | 87.5199% | ![63](results/63.png) |
| 64 | 0.18670341 | 5.356089 | 74.532791 | 85.8682% | ![64](results/64.png) |
| 65 | 0.18522352 | 5.398882 | 75.728548 | 85.8329% | ![65](results/65.png) |
| 66 | 0.18388854 | 5.438077 | 76.832073 | 85.9016% | ![66](results/66.png) |
| 67 | 0.18288936 | 5.467786 | 77.673877 | 86.2581% | ![67](results/67.png) |
| 68 | 0.18182010 | 5.499942 | 78.590150 | 86.5248% | ![68](results/68.png) |
| 69 | 0.18069513 | 5.534183 | 79.571761 | 86.7142% | ![69](results/69.png) |
| 70 | 0.17956983 | 5.568864 | 80.572182 | 86.8786% | ![70](results/70.png) |
| 71 | 0.17810980 | 5.614514 | 81.898555 | 86.6926% | ![71](results/71.png) |
| 72 | 0.17665639 | 5.660707 | 83.251711 | 86.4847% | ![72](results/72.png) |
| 73 | 0.17612217 | 5.677877 | 83.757528 | 87.1563% | ![73](results/73.png) |
| 74 | 0.17614264 | 5.677217 | 83.738054 | 88.3708% | ![74](results/74.png) |
| 75 | 0.17587601 | 5.685824 | 83.992142 | 89.2941% | ![75](results/75.png) |
| 76 | 0.17384245 | 5.752335 | 85.968672 | 88.4043% | ![76](results/76.png) |
| 77 | 0.17194188 | 5.815919 | 87.879691 | 87.6198% | ![77](results/77.png) |
| 78 | 0.17123809 | 5.839822 | 88.603548 | 88.0326% | ![78](results/78.png) |
| 79 | 0.17065884 | 5.859644 | 89.206053 | 88.5590% | ![79](results/79.png) |
| 80 | 0.17016978 | 5.876484 | 89.719537 | 89.1668% | ![80](results/80.png) |
| 81 | 0.16994368 | 5.884302 | 89.958421 | 90.0416% | ![81](results/81.png) |
| 82 | 0.16966394 | 5.894004 | 90.255316 | 90.8534% | ![82](results/82.png) |
| 83 | 0.16810531 | 5.948652 | 91.936725 | 90.2795% | ![83](results/83.png) |
| 84 | 0.16717471 | 5.981766 | 92.963128 | 90.3584% | ![84](results/84.png) |
| 85 | 0.16561968 | 6.037930 | 94.717016 | 89.7410% | ![85](results/85.png) |
| 86 | 0.16382667 | 6.104012 | 96.801630 | 88.8415% | ![86](results/86.png) |
| 87 | 0.16253598 | 6.152484 | 98.345126 | 88.4640% | ![87](results/87.png) |
| 88 | 0.16193318 | 6.175387 | 99.078675 | 88.8183% | ![88](results/88.png) |
| 89 | 0.16179005 | 6.180850 | 99.254061 | 89.6689% | ![89](results/89.png) |
| 90 | 0.16167143 | 6.185385 | 99.399759 | 90.5435% | ![90](results/90.png) |
| 91 | 0.15978249 | 6.258508 | 101.763850 | 89.4227% | ![91](results/91.png) |
| 92 | 0.15934847 | 6.275554 | 102.318951 | 89.9149% | ![92](results/92.png) |
| 100 | 0.15133531 | 6.607843 | 113.441340 | 88.1513% | ![100](results/100.png) |
