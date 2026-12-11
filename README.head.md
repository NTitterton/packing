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
